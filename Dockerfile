FROM python:3.10-slim

WORKDIR /app

# Install dependency sistem minimal
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install library Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Salin folder backend dan ai_engine beserta model .pt & .pkl
COPY backend ./backend
COPY ai_engine ./ai_engine

# Hugging Face Spaces menjalankan aplikasi pada port 7860
EXPOSE 7860

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]