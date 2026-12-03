# CognitiveFlow AI — Adaptive Digital Psychology Study Workspace

**CognitiveFlow AI** adalah ruang baca akademis adaptif berbasis *Multimodal Temporal Deep Learning* (**1D-CNN + Bi-LSTM + Attention**) dan *Hierarchical Semantic NLP* yang mendeteksi penurunan fokus (*Attention Fragmentation* dan *Cognitive Overload*) secara *real-time* serta menyesuaikan struktur bacaan secara otomatis.

---

## 1. Arsitektur Sistem & Spesifikasi Teknis

- **AI Behavioral Engine (`ai_engine/`):** Arsitektur *1D-CNN + Bidirectional LSTM + Temporal Attention* (PyTorch) yang memproses *sliding window* 12 langkah waktu (60 detik) dari 7 fitur perilaku dan visual (*scroll velocity*, *scroll jerk*, *mouse trajectory entropy*, *tab-switch count*, *idle duration*, *Eye Aspect Ratio*, dan *head pose deviation*). Akurasi validasi mencapai **99.50%** (dibandingkan *baseline* Random Forest sebesar **82.00%**).
- **Backend & Adaptive NLP (`backend/`):** Server **FastAPI** berlatensi rendah yang terintegrasi dengan `PyMuPDF` untuk ekstraksi PDF serta `Sentence-Transformers (all-MiniLM-L6-v2)` untuk menyusun ringkasan hierarkis (*Micro-Chunks*), *Semantic Concept Graph*, dan bank soal *Active Recall* secara dinamis.
- **Frontend Workspace (`frontend/`):** Antarmuka **Next.js (TypeScript) + Tailwind CSS** berkonsep *Spatial Ambient Canvas* dengan dukungan *Edge Computer Vision* lokal melalui **MediaPipe Face Landmarker** (100% berjalan di *browser* tanpa mengirim video ke server demi menjaga privasi pengguna).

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
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 2. Install seluruh pustaka Python yang dibutuhkan
pip install numpy pandas scikit-learn torch matplotlib seaborn joblib fastapi uvicorn python-multipart pymupdf sentence-transformers

# 3. (Opsional) Generate ulang dataset & latih model PyTorch
python ai_engine/generate_dataset.py
python ai_engine/train_model.py

# 4. Jalankan server Backend FastAPI pada port 8000
uvicorn backend.main:app --reload --port 8000