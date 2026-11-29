import re
import joblib
import numpy as np
import torch
import torch.nn as nn
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.nlp_engine import AdaptiveNLPEngine

# Definisi Arsitektur Model (Harus identik dengan saat training)
class CognitiveNet(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_classes=3):
        super(CognitiveNet, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)
        self.lstm = nn.LSTM(
            input_size=32, hidden_size=hidden_dim, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.25
        )
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.dropout(self.relu(self.bn1(self.conv1(x))))
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.fc(context)

app = FastAPI(title="CognitiveFlow AI API", version="1.0.0")

# Izinkan CORS untuk Next.js Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model PyTorch, Scaler, dan NLP Engine saat startup
device = torch.device("cpu")
scaler = joblib.load("ai_engine/artifacts/telemetry_scaler.pkl")
cognitive_model = CognitiveNet(input_dim=7, hidden_dim=64, num_classes=3).to(device)
cognitive_model.load_state_dict(torch.load("ai_engine/artifacts/cognitive_bilstm.pt", map_location=device))
cognitive_model.eval()

nlp_engine = AdaptiveNLPEngine()

CLASS_LABELS = ["Deep Focus", "Cognitive Overload", "Attention Fragmentation"]

# Helper: Rapikan struktur paragraf, heading sub-bab, dan pemenggalan kata dari PDF
def format_extracted_pdf_text(raw_text: str) -> str:
    if not raw_text:
        return ""

    text = raw_text

    # 1. Rapikan header tabel berulang (seperti "Komponen Sistem Teknologi Utama Analog Sederhana Peran dalam Proyek")
    text = re.sub(
        r"(Komponen Sistem\s+Teknologi Utama\s+Analog Sederhana\s+Peran dalam Proyek)\s*",
        r"\n\n## Ringkasan Komponen Sistem\n",
        text,
    )

    # 2. Pisahkan bagian bernomor utama (mis. "1. Gambaran Besar:", "3. Celah / Keterbatasan...", "4. Pertanyaan Antisipasi...")
    text = re.sub(
        r"\s+(\d+\.\s+(?:Gambaran Besar|Apa Saja Fitur|Celah\s*/\s*Keterbatasan|Pertanyaan Antisipasi|Tips Singkat)[^\n.]{0,75})",
        r"\n\n## \1\n",
        text,
    )
    text = re.sub(r"\s+(\d+\.\s+[A-Z][a-zA-Z\s/&()-]{4,65}[:?])", r"\n\n## \1\n", text)

    # 3. Pisahkan sesi Tanya Jawab (Q1: ... Jawaban: ...)
    text = re.sub(r"\s+(Q\d+\s*:)", r"\n\n## \1", text)
    text = re.sub(r"\s+(Jawaban\s*:)", r"\n\1", text)

    # 4. Pisahkan poin bernomor & sub-poin romawi (i., ii., iii., iv.)
    text = re.sub(r"(?<=[.?!])\s+(\d+\.\s+[A-Z])", r"\n\1", text)
    text = re.sub(r"(?<=[:.])\s+((?:i{1,3}|iv|v)\.\s+[A-Z])", r"\n• \1", text)

    # 5. Pisahkan sub-label fitur & bullet point
    text = re.sub(r"\s*([•◦▪▸►])\s*", r"\n• ", text)
    text = re.sub(
        r"\s+((?:Tampilan Website|Fitur Unggulan|Sensor Fokus|Otak AI Pendeteksi|Asisten Pengolah Bacaan|Fungsi|Performa|Poin Penting Privasi|Intisari|Peta Konsep|Kuis Interaktif|Ekstraksi PDF|Pembagian Peran|Urutan Demo|Tekankan Nilai Privasi|Sikap Calm)[^:\n]{0,50}:)",
        r"\n• \1",
        text,
    )

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    reconstructed: List[str] = []

    for line in lines:
        if line.startswith("## "):
            reconstructed.append(line)
            continue

        if line.startswith("• ") or re.match(r"^(\d+[\.\)]|Jawaban\s*:)", line):
            reconstructed.append(line)
            continue

        if (
            reconstructed
            and not reconstructed[-1].startswith("## ")
            and not reconstructed[-1].endswith((".", "!", "?"))
            and len(reconstructed[-1].split()) < 55
        ):
            reconstructed[-1] = f"{reconstructed[-1]} {line}"
        else:
            reconstructed.append(line)

    cleaned_text = "\n\n".join(reconstructed)
    cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text)
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text).strip()
    return cleaned_text
# Schema Request
class TelemetryStep(BaseModel):
    scroll_velocity: float
    scroll_jerk: float
    mouse_entropy: float
    tab_switch_count: float
    idle_duration: float
    eye_aspect_ratio: float
    head_yaw_deviation: float

class TelemetryWindowRequest(BaseModel):
    sequence: List[TelemetryStep]  # Diharapkan 12 langkah (atau akan di-pad otomatis)

class TextAdaptRequest(BaseModel):
    text: str
    max_chunks: Optional[int] = None

@app.get("/")
def health_check():
    return {"status": "online", "model": "1D-CNN + Bi-LSTM + Attention"}

@app.post("/api/predict-cognitive")
def predict_cognitive_state(payload: TelemetryWindowRequest):
    if not payload.sequence:
        raise HTTPException(status_code=400, detail="Sequence telemetri tidak boleh kosong.")

    raw_data = np.array([
        [
            step.scroll_velocity, step.scroll_jerk, step.mouse_entropy,
            step.tab_switch_count, step.idle_duration,
            step.eye_aspect_ratio, step.head_yaw_deviation
        ]
        for step in payload.sequence
    ], dtype=np.float32)

    # Jika sequence < 12 (misal baru mulai membaca < 60 detik), lakukan padding dengan duplikasi frame awal
    if len(raw_data) < 12:
        pad_count = 12 - len(raw_data)
        padding = np.repeat(raw_data[0:1], pad_count, axis=0)
        raw_data = np.vstack([padding, raw_data])
    elif len(raw_data) > 12:
        raw_data = raw_data[-12:]

    # Normalisasi menggunakan scaler hasil training
    scaled_data = scaler.transform(raw_data).reshape(1, 12, 7)
    tensor_input = torch.tensor(scaled_data, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = cognitive_model(tensor_input)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_LABELS[pred_idx]

    # Hitung Focus Index (0 - 100) berbobot
    focus_score = round(float(probs[0] * 100 + probs[1] * 35 + probs[2] * 10), 1)

    # Tentukan rekomendasi intervensi UI
    if pred_idx == 0:
        intervention = "NONE"
        message = "Konsentrasi optimal. Pertahankan ritme membaca."
    elif pred_idx == 1:
        intervention = "SIMPLIFY_AND_REST"
        message = "Terdeteksi kelelahan kognitif. Mengaktifkan ringkasan mikro untuk meringankan beban baca."
    else:
        intervention = "ACTIVATE_ZEN_AND_QUIZ"
        message = "Fragmentasi perhatian terdeteksi! Mengaktifkan Zen Mode, Concept Graph, dan Active Recall."

    return {
        "state_id": pred_idx,
        "state_label": pred_label,
        "focus_score": focus_score,
        "probabilities": {
            "Deep Focus": round(float(probs[0]), 4),
            "Cognitive Overload": round(float(probs[1]), 4),
            "Attention Fragmentation": round(float(probs[2]), 4)
        },
        "intervention": intervention,
        "message": message
    }

@app.post("/api/adapt-text")
def adapt_text(payload: TextAdaptRequest):
    if len(payload.text.strip()) < 30:
        raise HTTPException(status_code=400, detail="Teks terlalu pendek.")
    result = nlp_engine.generate_adaptive_content(payload.text, payload.max_chunks)
    return result

@app.post("/api/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Hanya mendukung file berformat PDF.")
    pdf_bytes = await file.read()
    raw_extracted = nlp_engine.extract_text_from_pdf(pdf_bytes)
    extracted_text = format_extracted_pdf_text(raw_extracted)
    if not extracted_text:
        raise HTTPException(status_code=422, detail="Gagal mengekstrak teks dari PDF.")
    # max_chunks=None memicu Dynamic Scaling otomatis sesuai jumlah halaman/kata PDF
    adapted = nlp_engine.generate_adaptive_content(extracted_text, max_chunks=None)
    return {
        "filename": file.filename,
        "raw_text": extracted_text,
        "word_count": len(extracted_text.split()),
        "adaptive_data": adapted
    }