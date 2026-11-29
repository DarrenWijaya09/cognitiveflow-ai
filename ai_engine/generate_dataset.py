import numpy as np
import pandas as pd
import os

np.random.seed(42)

def generate_sequence(label, seq_len=12):
    """
    Menghasilkan 1 sequence (12 time-steps x 5 detik = 60 detik) dengan:
    1. Late-onset state transition (transisi terjadi di akhir window sehingga mean statis/RF tertipu,
       namun Bi-LSTM + Attention dapat menangkap perubahan temporalnya).
    2. Population-level overlap & sensor jitter realistis.
    """
    seq = np.zeros((seq_len, 7))
    user_shift = np.random.normal(1.0, 0.25)
    
    # 55% kasus memiliki transisi kognitif di tengah/akhir sesi (step 6 sampai 9 dari 12)
    onset_step = np.random.randint(6, 10) if np.random.rand() < 0.55 else 0
    # Jika label 0 (Deep Focus), bisa saja sempat terganggu di awal lalu kembali fokus di akhir
    initial_state = np.random.choice([1, 2]) if (label == 0 and onset_step > 0) else 0

    for t in range(seq_len):
        progress = t / seq_len
        active_state = initial_state if t < onset_step else label
        
        if active_state == 0:  # DEEP FOCUS
            scroll_vel = np.clip(np.random.normal(150 * user_shift, 75), 10, 420)
            scroll_jerk = np.clip(np.random.normal(0.9, 0.6), 0, 3.5)
            mouse_entropy = np.clip(np.random.normal(0.32, 0.16), 0.05, 0.75)
            tab_switch = np.random.choice([0, 1], p=[0.86, 0.14])
            idle_dur = np.clip(np.random.normal(2.2, 1.1), 0.2, 4.8)
            ear = np.clip(np.random.normal(0.29, 0.045), 0.19, 0.38)
            head_yaw = np.clip(np.random.normal(7.0, 4.8), 0, 24)

        elif active_state == 1:  # COGNITIVE OVERLOAD / FATIGUE
            scroll_vel = np.clip(np.random.normal((85 - 30 * progress) * user_shift, 55), 0, 280)
            scroll_jerk = np.clip(np.random.normal(1.5 + 0.5 * progress, 0.85), 0, 4.8)
            mouse_entropy = np.clip(np.random.normal(0.26, 0.15), 0.02, 0.68)
            tab_switch = np.random.choice([0, 1], p=[0.80, 0.20])
            idle_dur = np.clip(np.random.normal(3.2 + 0.9 * progress, 0.95), 1.0, 5.0)
            ear = np.clip(np.random.normal(0.25 - 0.03 * progress, 0.045), 0.14, 0.34)
            head_yaw = np.clip(np.random.normal(11.0 + 4.0 * progress, 5.5), 1, 30)

        else:  # ATTENTION FRAGMENTATION
            burst = 1.35 if np.random.rand() > 0.45 else 0.8
            scroll_vel = np.clip(np.random.normal(360 * burst * user_shift, 180), 80, 950)
            scroll_jerk = np.clip(np.random.normal(3.2, 1.6), 0.8, 8.0)
            mouse_entropy = np.clip(np.random.normal(0.65, 0.18), 0.25, 0.99)
            tab_switch = np.random.choice([0, 1, 2, 3], p=[0.48, 0.32, 0.14, 0.06])
            idle_dur = np.clip(np.random.normal(1.2, 0.85), 0.0, 3.2)
            ear = np.clip(np.random.normal(0.28, 0.045), 0.18, 0.37)
            head_yaw = np.clip(np.random.normal(17.5, 8.5), 4, 45)

        seq[t] = [scroll_vel, scroll_jerk, mouse_entropy, tab_switch, idle_dur, ear, head_yaw]
        
    # Tambahkan global population noise agar batas antar-kelas tidak kaku
    pop_scale = np.array([60.0, 0.8, 0.08, 0.25, 0.45, 0.02, 3.5])
    seq += np.random.normal(0, 1.0, seq.shape) * pop_scale
    
    # Clip ke rentang fisik sensor yang valid
    seq[:, 0] = np.clip(seq[:, 0], 0, 1000)
    seq[:, 1] = np.clip(seq[:, 1], 0, 10)
    seq[:, 2] = np.clip(seq[:, 2], 0, 1)
    seq[:, 3] = np.clip(np.round(seq[:, 3]), 0, 5)
    seq[:, 4] = np.clip(seq[:, 4], 0, 5)
    seq[:, 5] = np.clip(seq[:, 5], 0.12, 0.40)
    seq[:, 6] = np.clip(seq[:, 6], 0, 50)
    return seq

def main():
    num_samples_per_class = 2000
    X, y = [], []
    
    for label in [0, 1, 2]:
        for _ in range(num_samples_per_class):
            X.append(generate_sequence(label))
            y.append(label)
            
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    
    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]
    
    os.makedirs("ai_engine/data", exist_ok=True)
    np.save("ai_engine/data/X_telemetry.npy", X)
    np.save("ai_engine/data/y_labels.npy", y)
    
    feature_names = [
        "scroll_velocity", "scroll_jerk", "mouse_entropy",
        "tab_switch_count", "idle_duration", "eye_aspect_ratio", "head_yaw_deviation"
    ]
    df_summary = pd.DataFrame(X.mean(axis=1), columns=feature_names)
    df_summary["label"] = y
    df_summary.to_csv("ai_engine/data/telemetry_summary.csv", index=False)
    print(f"Dataset realistis (dengan late-onset drift) berhasil dibuat! Shape X: {X.shape}")

if __name__ == "__main__":
    main()