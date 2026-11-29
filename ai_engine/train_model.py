import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# kalau ada GPU nvidia langsung kedetek
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Menggunakan device: {device}")

# Load Dataset yang sudah ada
X = np.load("ai_engine/data/X_telemetry.npy")  # (N, 12, 7)
y = np.load("ai_engine/data/y_labels.npy")     # (N,)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Normalisasi Fitur (StandardScaler per channel fitur)
num_train, seq_len, num_features = X_train.shape
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train.reshape(-1, num_features)).reshape(num_train, seq_len, num_features)
X_test_scaled = scaler.transform(X_test.reshape(-1, num_features)).reshape(X_test.shape[0], seq_len, num_features)

os.makedirs("ai_engine/artifacts", exist_ok=True)
joblib.dump(scaler, "ai_engine/artifacts/telemetry_scaler.pkl")

# BAGIAN A: BASELINE MODEL (Random Forest)
print("\n--- Melatih Baseline Model: Random Forest ---")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train_scaled.mean(axis=1), y_train)
rf_preds = rf_model.predict(X_test_scaled.mean(axis=1))
rf_acc = accuracy_score(y_test, rf_preds)
print(f"Akurasi Baseline (Random Forest): {rf_acc * 100:.2f}%")

# BAGIAN B: MAIN MODEL (1D-CNN + Bi-LSTM)
class CognitiveNet(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_classes=3):
        super(CognitiveNet, self).__init__()
        # 1D-CNN untuk mengekstrak pola mikro lokal antar time-steps
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)
        
        # Bidirectional LSTM untuk menangkap konteks sekuensial 60 detik
        self.lstm = nn.LSTM(
            input_size=32, hidden_size=hidden_dim, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.25
        )
        
        # Temporal Attention Layer
        self.attention = nn.Linear(hidden_dim * 2, 1)
        
        # Classifier Head
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x shape: (batch, seq_len, features) -> ubah ke (batch, features, seq_len) untuk Conv1d
        x = x.permute(0, 2, 1)
        x = self.dropout(self.relu(self.bn1(self.conv1(x))))
        
        # Kembalikan ke (batch, seq_len, channels) untuk LSTM
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim*2)
        
        # Attention weights
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, hidden_dim*2)
        
        out = self.fc(context)
        return out

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train_scaled), torch.tensor(y_train)),
    batch_size=64, shuffle=True
)
test_loader = DataLoader(
    TensorDataset(torch.tensor(X_test_scaled), torch.tensor(y_test)),
    batch_size=64, shuffle=False
)

model = CognitiveNet(input_dim=num_features, hidden_dim=64, num_classes=3).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

epochs = 25
history = {"train_loss": [], "val_acc": []}

print("\n--- Melatih Deep Learning Model: 1D-CNN + Bi-LSTM + Attention ---")
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    # Evaluasi per epoch
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            _, predicted = torch.max(outputs, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
            
    val_acc = correct / total
    avg_loss = total_loss / len(train_loader)
    history["train_loss"].append(avg_loss)
    history["val_acc"].append(val_acc)
    
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1:02d}/{epochs}] | Loss: {avg_loss:.4f} | Val Accuracy: {val_acc*100:.2f}%")

# Simpan Model PyTorch
torch.save(model.state_dict(), "ai_engine/artifacts/cognitive_bilstm.pt")

# Evaluasi Akhir & Visualisasi untuk Laporan PKM
model.eval()
all_preds = []
with torch.no_grad():
    for batch_X, _ in test_loader:
        outputs = model(batch_X.to(device))
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())

final_acc = accuracy_score(y_test, all_preds)
target_names = ["Deep Focus", "Cognitive Overload", "Attention Fragmentation"]

print("\n=== HASIL EVALUASI AKHIR (1D-CNN + Bi-LSTM) ===")
print(f"Akurasi Final: {final_acc * 100:.2f}% (Target AoL: >= 85.00%)")
print(classification_report(y_test, all_preds, target_names=target_names))

# Plot Confusion Matrix
cm = confusion_matrix(y_test, all_preds)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
plt.title(f"Confusion Matrix - CognitiveNet (Acc: {final_acc*100:.2f}%)")
plt.ylabel("Actual State")
plt.xlabel("Predicted State")
plt.tight_layout()
plt.savefig("ai_engine/artifacts/confusion_matrix.png", dpi=300)

# Plot Training Curve
fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(history["train_loss"], color="tab:red", label="Training Loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss", color="tab:red")
ax2 = ax1.twinx()
ax2.plot([a * 100 for a in history["val_acc"]], color="tab:blue", label="Validation Accuracy (%)")
ax2.set_ylabel("Accuracy (%)", color="tab:blue")
plt.title("Training Loss & Validation Accuracy Curve")
plt.tight_layout()
plt.savefig("ai_engine/artifacts/training_curve.png", dpi=300)

print("\nSemua artefak tersimpan di folder: ai_engine/artifacts/")