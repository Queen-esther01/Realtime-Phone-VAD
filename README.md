# Twilio VAD

![Twilio VAD dashboard](linkedin-vad-capstone.jpg)

Capstone project: real-time voice activity detection on Twilio phone calls, streamed to a live dashboard.

Open the dashboard → get a 4-digit code → call the Twilio number → enter the code → speak. Silero VAD scores each audio chunk; speech events and a short recording show up in the UI (stick figure dances when you talk).

## Architecture

```
Phone ──► Twilio Voice ──► Media Streams (WebSocket)
                              │
                              ▼
                         FastAPI backend
                         (Silero VAD + session routing)
                              │
                              ▼
                         Dashboard (static HTML)
```

| Path | Role |
|------|------|
| `backend/` | FastAPI app: TwiML webhooks, WebSocket media ingest, VAD, per-code event routing |
| `frontend/` | Static dashboard (`public/index.html`), Firebase Hosting |

Both Twilio Media Streams and the browser dashboard connect to the same `/ws` endpoint. Dashboards get a session code; Twilio streams are promoted once media frames arrive and events are routed only to the matching code.

Calls are capped at **10 seconds** of streamed audio.

## Prerequisites

- Python **3.13+**
- [uv](https://docs.astral.sh/uv/)
- A Twilio number with Voice webhooks pointed at the backend
- (Optional) Firebase CLI to host the frontend

## Backend

```bash
cd backend
uv sync
uv run fastapi dev
```

Serves on `http://localhost:8000` by default (`stream:app`).

### Important endpoints

| Route | Purpose |
|-------|---------|
| `GET/POST /` | Twilio Voice webhook — gather 4-digit DTMF code |
| `POST /start` | Validate code, return TwiML `<Connect><Stream>` |
| `WS /ws` | Dashboard sessions + Twilio Media Streams |

Set `STREAM_WS_URL` in `backend/stream.py` to a publicly reachable `wss://…/ws` (Twilio cannot dial `localhost`). For local Twilio testing, tunnel with ngrok/cloudflared and update that URL (and your Twilio webhook URLs).

## Frontend

Static page — no `npm install`. For local use:

```bash
cd frontend
npx --yes serve public
# or: python3 -m http.server -d public 5500
```

On `http://` the page talks to `ws://localhost:8000/ws`. On `https://` it uses the production WebSocket (`wss://twilio-vad.fastapicloud.dev/ws`).

Deploy with Firebase Hosting:

```bash
cd frontend
firebase deploy --only hosting
```

## Typical flow

1. Open the dashboard and note the code.
2. Call the displayed number.
3. Enter the code on the keypad when prompted.
4. Speak within the 10-second window.
5. Watch speech events and the recording appear in the feed.

## Stack

- **Twilio** — Voice + Media Streams (μ-law → PCM)
- **FastAPI / Uvicorn** — HTTP + WebSockets
- **Silero VAD + PyTorch** — speech probability on 8 kHz / 256-sample frames
- **Firebase Hosting** — static frontend
