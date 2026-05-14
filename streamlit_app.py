"""
Web entry point for the Fitness AI Coach.

Designed to be deployed on Render (or any container host) and to capture the
USER'S browser webcam via WebRTC. MediaPipe + Claude run server-side; only
video frames travel between browser and server.

Run locally with:
    streamlit run streamlit_app.py

Run on Render with start command:
    streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import RTCConfiguration, webrtc_streamer

from config import Config
from core.trainer import TrainingSession

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Fitness AI Coach",
    page_icon="🏋️",
    layout="wide",
)

st.title("🏋️ Fitness AI Coach")
st.caption("Coach personal con visión por computadora y feedback de IA. Activa la cámara y empieza.")

# ICE servers. Render free tier does NOT expose UDP publicly through its
# proxy, so plain STUN is not enough — we need a TURN server that relays
# media over TCP. We use Open Relay (Metered) free public TURN, falling
# back to UDP-only STUN if TURN is unreachable.
#
# If you switch to a paid host with proper UDP support, you can drop the
# TURN block and STUN-only will be much faster.
RTC_CONFIG = RTCConfiguration({
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {
            "urls": [
                "turn:openrelay.metered.ca:80",
                "turn:openrelay.metered.ca:443",
                "turn:openrelay.metered.ca:80?transport=tcp",
                "turn:openrelay.metered.ca:443?transport=tcp",
            ],
            "username": "openrelayproject",
            "credential": "openrelayproject",
        },
    ],
    "iceTransportPolicy": "all",  # try STUN first, fall back to TURN
})


# ---------------------------------------------------------------------------
# Shared state between the WebRTC worker thread and the Streamlit UI thread.
# Streamlit reruns the script top-to-bottom on every interaction, so we keep
# the TrainingSession + latest metrics in a singleton dict guarded by a lock.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _shared_state() -> Dict[str, Any]:
    return {
        "session": None,
        "metrics": {},
        "lock": threading.Lock(),
        "last_error": None,
    }


def _ensure_session() -> TrainingSession | None:
    """Lazily create the TrainingSession. Returns None on configuration error
    (e.g. missing API key) so the UI can show a friendly message."""
    state = _shared_state()
    with state["lock"]:
        if state["session"] is not None:
            return state["session"]
        try:
            cfg = Config()
            state["session"] = TrainingSession(cfg)
            state["last_error"] = None
        except Exception as exc:
            state["last_error"] = str(exc)
            state["session"] = None
        return state["session"]


# ---------------------------------------------------------------------------
# Sidebar: configuration + status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuración")

    api_key_set = bool(os.getenv("CLAUDE_API_KEY")) and os.getenv("CLAUDE_API_KEY") != "YOUR_CLAUDE_API_KEY_HERE"
    if api_key_set:
        st.success("Claude API key cargada ✓")
    else:
        st.error(
            "Falta CLAUDE_API_KEY. Configúrala como variable de entorno "
            "(en Render: Settings → Environment)."
        )

    st.markdown("**Modelo:** " + os.getenv("CLAUDE_MODEL_NAME", "claude-3-5-haiku-20241022"))
    st.markdown("**Pose model:** MediaPipe Pose")

    st.divider()
    st.markdown(
        "**Tips de uso**\n"
        "- Buena iluminación.\n"
        "- Cámara a 2-3 m, cuerpo entero visible.\n"
        "- En Render free, el FPS será bajo (~3-8). Normal."
    )


# ---------------------------------------------------------------------------
# Video frame callback (runs in a worker thread)
# ---------------------------------------------------------------------------
def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    img = frame.to_ndarray(format="bgr24")
    img = cv2.flip(img, 1)  # mirror

    session = _ensure_session()
    state = _shared_state()

    if session is None:
        # No session (e.g., no API key): just echo the mirrored frame.
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    try:
        processed, metrics = session.process_frame(img)
        with state["lock"]:
            state["metrics"] = metrics
    except Exception as exc:
        with state["lock"]:
            state["last_error"] = f"process_frame: {exc!r}"
        processed = img

    return av.VideoFrame.from_ndarray(processed, format="bgr24")


# ---------------------------------------------------------------------------
# Main layout: video on left, metrics on right
# ---------------------------------------------------------------------------
left, right = st.columns([3, 2])

with left:
    st.subheader("📹 Cámara")
    ctx = webrtc_streamer(
        key="fitness-coach",
        rtc_configuration=RTC_CONFIG,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with right:
    st.subheader("📊 Métricas")
    metrics_box   = st.empty()
    feedback_box  = st.empty()
    error_box     = st.empty()

    # Light polling loop so the right panel refreshes while the camera streams.
    # The loop yields to Streamlit's rerun mechanism via st.experimental_rerun
    # would be heavy; a simple time.sleep + re-render via session_state works.
    if ctx and ctx.state.playing:
        state = _shared_state()
        for _ in range(120):  # ~60 s max per script run, then user can interact
            with state["lock"]:
                m = dict(state["metrics"])
                err = state["last_error"]

            if m:
                metrics_box.markdown(
                    f"""
**Ejercicio:** {m.get('exercise', '—')}
**Reps:** {m.get('reps_completed', 0)}
**Duración:** {m.get('session_duration', 0)} s
"""
                )
                feedback_box.info(m.get("feedback") or "Esperando feedback de la IA...")
            else:
                metrics_box.markdown("_Esperando primer frame procesado..._")

            if err:
                error_box.warning(f"Aviso: {err}")
            else:
                error_box.empty()

            time.sleep(0.5)
    else:
        st.info("Inicia la cámara con el botón **START** para comenzar la sesión.")
