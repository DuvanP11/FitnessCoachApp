"""
Fitness AI Coach — Gradio web app (Hugging Face Spaces entry point).

Captures webcam frames from the user's browser via HTTP polling (no WebRTC,
no UDP, no TURN). Each frame is sent to the server, processed with MediaPipe
Pose, and returned annotated. Claude AI generates periodic coaching feedback.
"""

from __future__ import annotations

import os
import threading
from typing import Optional, Tuple

import cv2
import gradio as gr
import numpy as np

from config import Config
from core.trainer import TrainingSession


# ---------------------------------------------------------------------------
# Singleton TrainingSession, lazily initialized on first frame so the app
# starts even if e.g. the Claude API key is missing.
# ---------------------------------------------------------------------------
_session_lock = threading.Lock()
_session: Optional[TrainingSession] = None
_init_error: Optional[str] = None


def _ensure_session() -> Optional[TrainingSession]:
    global _session, _init_error
    if _session is not None:
        return _session
    with _session_lock:
        if _session is not None:
            return _session
        try:
            _session = TrainingSession(Config())
            _init_error = None
        except Exception as exc:
            _init_error = f"{type(exc).__name__}: {exc}"
            _session = None
    return _session


# ---------------------------------------------------------------------------
# Frame processor — called by Gradio for each streamed webcam frame.
# Gradio gives us RGB ndarrays. OpenCV / MediaPipe want BGR.
# ---------------------------------------------------------------------------
def process_frame(frame: Optional[np.ndarray]):
    if frame is None:
        return None, "_Activa la cámara para empezar..._"

    session = _ensure_session()
    if session is None:
        return frame, (
            f"❌ **Error inicializando la sesión**\n\n`{_init_error or 'desconocido'}`\n\n"
            "Si dice algo de `CLAUDE_API_KEY`, configura el secreto en "
            "**Settings → Variables and secrets** del Space."
        )

    img_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    img_bgr = cv2.flip(img_bgr, 1)  # mirror — feels natural for a coach view

    try:
        processed_bgr, metrics = session.process_frame(img_bgr)
    except Exception as exc:
        return frame, f"⚠️ Error procesando frame: `{type(exc).__name__}: {exc}`"

    processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)

    metrics_md = (
        f"### 📊 Sesión\n"
        f"**Ejercicio:** {metrics.get('exercise', '—')}  \n"
        f"**Reps:** **{metrics.get('reps_completed', 0)}**  \n"
        f"**Duración:** {metrics.get('session_duration', 0)} s  \n\n"
        f"### 💬 Coach\n"
        f"_{metrics.get('feedback', 'Esperando feedback de la IA...')}_"
    )
    return processed_rgb, metrics_md


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def _has_api_key() -> bool:
    k = os.getenv("CLAUDE_API_KEY", "")
    return bool(k) and k != "YOUR_CLAUDE_API_KEY_HERE"


with gr.Blocks(title="Fitness AI Coach", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🏋️ Fitness AI Coach\n"
        "Coach personal con visión por computadora (**MediaPipe Pose**) y "
        "feedback de **Claude AI**. Activa la cámara y empieza a hacer sentadillas."
    )

    if not _has_api_key():
        gr.Markdown(
            "⚠️ **`CLAUDE_API_KEY` no está configurada.** En este Space ve a "
            "**Settings → Variables and secrets → New secret** y añádela. "
            "El esqueleto del pose se va a ver, pero no habrá feedback de IA."
        )

    with gr.Row():
        with gr.Column(scale=1):
            webcam = gr.Image(
                sources=["webcam"],
                streaming=True,
                type="numpy",
                label="📹 Cámara",
                mirror_webcam=False,  # we flip server-side already
            )
        with gr.Column(scale=1):
            output_img = gr.Image(
                label="🎯 Análisis (esqueleto + reps)",
                type="numpy",
                interactive=False,
            )
            metrics_box = gr.Markdown("_Esperando primer frame..._")

    gr.Markdown(
        "**Tips**: buena iluminación · cuerpo entero visible · cámara a 2-3 m. "
        "El FPS es bajo (~2/s) porque procesamos cada frame con MediaPipe + IA — es normal."
    )

    webcam.stream(
        fn=process_frame,
        inputs=webcam,
        outputs=[output_img, metrics_box],
        stream_every=0.5,         # 2 frames per second — enough for pose feedback
        show_progress="hidden",
        concurrency_limit=1,      # avoid piling up frames if processing lags
    )


if __name__ == "__main__":
    # On Hugging Face Spaces the SDK launches this automatically.
    # When run locally: `python app.py`
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
