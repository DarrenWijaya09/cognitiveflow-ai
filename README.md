# CognitiveFlow AI — Adaptive Digital Psychology Study Workspace

**CognitiveFlow AI** adalah ruang baca akademis adaptif berbasis _Multimodal Temporal Deep Learning_ (**1D-CNN + Bi-LSTM + Attention**) dan _Hierarchical Semantic NLP_ yang mendeteksi penurunan fokus (_Attention Fragmentation_ dan _Cognitive Overload_) secara _real-time_ serta menyesuaikan struktur bacaan secara otomatis.

---

## 1. Arsitektur Sistem & Spesifikasi Teknis

- **AI Behavioral Engine (`ai_engine/`):** Arsitektur _1D-CNN + Bidirectional LSTM + Temporal Attention_ (PyTorch) yang memproses _sliding window_ 12 langkah waktu (60 detik) dari 7 fitur perilaku dan visual (_scroll velocity_, _scroll jerk_, _mouse trajectory entropy_, _tab-switch count_, _idle duration_, _Eye Aspect Ratio_, dan _head pose deviation_). Akurasi validasi mencapai **99.50%** (dibandingkan _baseline_ Random Forest sebesar **82.00%**).
- **Backend & Adaptive NLP (`backend/`):** Server **FastAPI** berlatensi rendah yang terintegrasi dengan `PyMuPDF` untuk ekstraksi PDF serta `Sentence-Transformers (all-MiniLM-L6-v2)` untuk menyusun ringkasan hierarkis (_Micro-Chunks_), _Semantic Concept Graph_, dan bank soal _Active Recall_ secara dinamis.
- **Frontend Workspace (`frontend/`):** Antarmuka **Next.js (TypeScript) + Tailwind CSS** berkonsep _Spatial Ambient Canvas_ dengan dukungan _Edge Computer Vision_ lokal melalui **MediaPipe Face Landmarker** (100% berjalan di _browser_ tanpa mengirim video ke server demi menjaga privasi pengguna).

---

## 2. Prasyarat Instalasi

- **Python:** Versi 3.10 atau 3.11
- **Node.js:** Versi 18.x atau 20.x (beserta `npm`)
- **Browser:** Google Chrome, Microsoft Edge, atau Brave (disarankan untuk dukungan WebAssembly MediaPipe)

---

## 3. Langkah Instalasi & Menjalankan Aplikasi

### Langkah 1: Persiapan Environment & Backend (Terminal 1)

Buka terminal di direktori root proyek (`cognitiveflow-ai/`):

```bash
# 1. Buat dan aktifkan virtual environment (opsional namun disarankan)
python -m venv venv
venv\Scripts\activate  # Windows

# 2. Install seluruh pustaka Python yang dibutuhkan
pip install numpy pandas scikit-learn torch matplotlib seaborn joblib fastapi uvicorn python-multipart pymupdf sentence-transformers

# 3. (Opsional) Generate ulang dataset & latih model PyTorch
python ai_engine/generate_dataset.py
python ai_engine/train_model.py

# 4. Jalankan server Backend FastAPI pada port 8000
uvicorn backend.main:app --reload --port 8000
```
