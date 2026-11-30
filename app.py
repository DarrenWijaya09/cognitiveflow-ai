import gradio as gr
from backend.main import app as fastapi_app

# Antarmuka status minimal untuk Hugging Face Space
with gr.Blocks(title="CognitiveFlow AI Backend") as demo:
    gr.Markdown("## CognitiveFlow AI Backend Online")
    gr.Markdown("API FastAPI (`1D-CNN + Bi-LSTM + Attention` & `NLP Engine`) aktif berjalan di background.")

# Gabungkan Gradio ke FastAPI sehingga semua endpoint /api/* tetap berjalan normal
app = gr.mount_gradio_app(fastapi_app, demo, path="/")