---
title: Fitness AI Coach
emoji: 🏋️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Personal AI fitness coach with pose detection and feedback
---

# Fitness AI Coach

Coach personal con visión por computadora (MediaPipe Pose) y feedback inteligente de Claude.

## Modos

| Modo | Entry point | Cuándo usarlo |
|---|---|---|
| **Web (Gradio)** | `app.py` | Deploy en Hugging Face Spaces. Captura webcam del navegador del usuario via HTTP. |
| **Desktop (OpenCV)** | `main.py` | Corre 100% local. Más FPS pero requiere webcam física y display. |

## Correr localmente

```bash
pip install -r requirements.txt

# Windows PowerShell:
$env:CLAUDE_API_KEY = "tu_clave_aqui"
python app.py
```

Abre http://localhost:7860.

## Deploy en Hugging Face Spaces

1. Cuenta gratuita en https://huggingface.co
2. **Spaces → New Space**:
   - **Name**: `fitness-ai-coach` (o el que quieras)
   - **SDK**: **Gradio**
   - **Hardware**: CPU basic (free)
   - **Visibility**: Public o Private (tu elección)
3. **Conectar el repo**: en la página del Space → **Settings** → **Repository → Linked GitHub repo** → enlaza `DuvanP11/FitnessCoachApp`. (O alternativamente clona el repo de HF y empuja desde tu máquina.)
4. **Añadir el secreto de la API key**: en **Settings → Variables and secrets → New secret**:
   - Name: `CLAUDE_API_KEY`
   - Value: `sk-ant-...`
5. **Build** automático al hacer push a `main`. Primer build toma 5-10 min (MediaPipe).
6. Cuando termine: URL `https://huggingface.co/spaces/TUUSUARIO/fitness-ai-coach`.

### Por qué HF Spaces y no Render

- Gradio captura webcam via HTTP simple → **sin WebRTC**, sin TURN, sin UDP.
- HF Spaces free tier tiene **16 GB RAM** (vs 512 MB de Render free) → MediaPipe carga cómodo.
- Sin sleep / cold start agresivo.

## Estructura

```
.
├── app.py               # Web entry (Gradio, para HF Spaces)
├── main.py              # Desktop entry (local con OpenCV)
├── config.py            # Settings; lee CLAUDE_API_KEY de env
├── ai/feedback.py       # Cliente de Claude
├── core/trainer.py      # Lógica de sesión, rep counter
├── vision/analyzer.py   # MediaPipe Pose
├── data/metrics.py      # Persistencia local
├── utils/drawing.py     # Helpers para anotar frames
└── requirements.txt     # Dependencias Python
```

## Notas de seguridad

- `CLAUDE_API_KEY` **siempre** como secret. Nunca commitearla.
- `.gitignore` excluye `__pycache__/`, `.env`, `.venv/`.
