"""Twilio Media Streams + Silero VAD → live dashboard events.

Flow:
  1. Browser opens /ws → gets a 4-digit session code.
  2. Caller dials Twilio → enters that code (DTMF).
  3. /start validates the code and connects a Media Stream to /ws.
  4. Audio is VAD-scored; speech/info/recording events go only to that code's dashboard.
"""

from __future__ import annotations

import os
import audioop
import base64
import datetime
import json
import random
import time
import wave
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from silero_vad import load_silero_vad

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

STREAM_WS_URL = os.getenv("STREAM_WS_URL") or "wss://twilio-vad.fastapicloud.dev/ws"
SAMPLE_RATE = 8000
CHUNK_SAMPLES = 256  # Silero requirement at 8 kHz
SPEECH_THRESHOLD = 0.8
MAX_CALL_SECONDS = 10

# ---------------------------------------------------------------------------
# App + model (loaded once)
# ---------------------------------------------------------------------------

app = FastAPI(title="Twilio VAD")
vad_model = load_silero_vad()

# code → dashboard websocket; websocket → code (for cleanup)
sessions: dict[str, WebSocket] = {}
client_codes: dict[WebSocket, str] = {}

# ---------------------------------------------------------------------------
# Session registry
# ---------------------------------------------------------------------------


def allocate_code() -> str:
	while True:
		code = f"{random.randint(0, 9999):04d}"
		if code not in sessions:
			return code


def register_dashboard(ws: WebSocket, code: str) -> None:
	sessions[code] = ws
	client_codes[ws] = code


def unregister_client(ws: WebSocket) -> None:
	code = client_codes.pop(ws, None)
	if code is not None:
		sessions.pop(code, None)


async def send_to_code(code: str | None, event_type: str, message: str, **extra) -> None:
	"""Push a JSON event to the dashboard that owns this code only."""
	if not code:
		print(f"[route skip] no code for {event_type}: {message}", flush=True)
		return

	client = sessions.get(code)
	if client is None:
		print(f"[route miss] code={code} {event_type}: {message}", flush=True)
		return

	payload = {"type": event_type, "message": message, "code": code, **extra}
	print(f"[route → {code}] {event_type}: {message}", flush=True)
	try:
		await client.send_json(payload)
	except Exception:
		unregister_client(client)


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------


def open_wav(path: str) -> wave.Wave_write:
	wav = wave.open(path, "wb")
	wav.setnchannels(1)
	wav.setsampwidth(2)
	wav.setframerate(SAMPLE_RATE)
	return wav


def mulaw_to_pcm(mulaw_b64: str) -> bytes:
	return audioop.ulaw2lin(base64.b64decode(mulaw_b64), 2)


def pcm_to_float_tensor(pcm_bytes: bytes) -> torch.Tensor:
	"""16-bit mono PCM → float32 tensor in [-1, 1]."""
	pcm_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
	return torch.from_numpy(pcm_int16.astype(np.float32) / 32768.0)


def speech_probability(frame: torch.Tensor) -> float:
	return vad_model(frame, SAMPLE_RATE).item()


def recording_data_url(path: str) -> str:
	wav_bytes = Path(path).read_bytes()
	return "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode("ascii")


# ---------------------------------------------------------------------------
# TwiML helpers
# ---------------------------------------------------------------------------


def twiml(body: str) -> Response:
	return Response(
		content=f'<?xml version="1.0" encoding="UTF-8"?>\n<Response>{body}</Response>',
		media_type="text/xml",
	)


# ---------------------------------------------------------------------------
# Voice webhooks (Twilio HTTP)
# ---------------------------------------------------------------------------


@app.api_route("/", methods=["GET", "POST"])
def receive_call() -> Response:
	"""Prompt for the 4-digit dashboard code, then POST Digits to /start."""
	return twiml(
		"""
		<Gather input="dtmf" timeout="10" numDigits="4" action="/start" method="POST">
			<Say>Enter your four digit code.</Say>
		</Gather>
		<Say>We didn't receive any input. Goodbye!</Say>
		<Hangup/>
		"""
	)


@app.api_route("/start", methods=["POST"])
async def start_call(request: Request) -> Response:
	"""Validate DTMF code; on success connect Media Streams with that code."""
	form = await request.form()
	code = str(form.get("Digits") or "").strip()
	call_sid = form.get("CallSid")
	print(f"Code received: {code} (CallSid={call_sid})", flush=True)

	if code not in sessions:
		return twiml(
			"""
			<Say>Code is invalid, try again.</Say>
			<Hangup/>
			"""
		)

	return twiml(
		f"""
		<Say>Code validated. Start speaking now.</Say>
		<Connect>
			<Stream url="{STREAM_WS_URL}">
				<Parameter name="code" value="{code}" />
			</Stream>
		</Connect>
		<Say>The stream has ended. Goodbye.</Say>
		"""
	)


# ---------------------------------------------------------------------------
# Twilio Media Stream handler
# ---------------------------------------------------------------------------


class CallStream:
	"""One inbound Twilio Media Stream, routed to a single dashboard code."""

	def __init__(self, first_event: dict) -> None:
		self.has_seen_media = False
		self.message_count = 0
		self.call_start_time: float | None = None
		self.call_sid: str | None = None
		self.session_code = self._code_from_event(first_event)
		self.audio_buffer = np.array([], dtype=np.float32)

		label = self.session_code or "pending"
		self.wav_filename = f"vad_recording_{label}.wav"
		self.wav_file = open_wav(self.wav_filename)

	@staticmethod
	def _code_from_event(data: dict) -> str | None:
		params = (data.get("start") or {}).get("customParameters") or {}
		raw = params.get("code")
		return str(raw).strip() if raw else None

	def _rename_wav_if_needed(self) -> None:
		if not self.session_code or not self.wav_filename.endswith("pending.wav"):
			return
		self.wav_file.close()
		self.wav_filename = f"vad_recording_{self.session_code}.wav"
		self.wav_file = open_wav(self.wav_filename)

	async def process(self, data: dict) -> bool:
		"""Handle one Twilio event. Return False to stop the stream loop."""
		event = data.get("event")

		if event == "connected":
			pass

		elif event == "start":
			await self._on_start(data)

		elif event == "media":
			if not await self._on_media(data):
				return False

		elif event in ("closed", "stop"):
			await send_to_code(
				self.session_code,
				"info",
				"Twilio closed the stream",
				call_sid=self.call_sid,
			)
			return False

		self.message_count += 1
		return True

	async def _on_start(self, data: dict) -> None:
		self.call_start_time = time.time()
		start = data.get("start") or {}
		self.call_sid = start.get("callSid")

		code = self._code_from_event(data)
		if code:
			self.session_code = code
			self._rename_wav_if_needed()

		await send_to_code(
			self.session_code,
			"info",
			f"Call started (callSid={self.call_sid})",
			call_sid=self.call_sid,
		)

	async def _on_media(self, data: dict) -> bool:
		pcm_bytes = mulaw_to_pcm(data["media"]["payload"])

		if not self.has_seen_media:
			started = (
				datetime.datetime.fromtimestamp(self.call_start_time).isoformat(timespec="seconds")
				if self.call_start_time
				else "unknown"
			)
			await send_to_code(
				self.session_code,
				"info",
				f"First media — audio flowing (started {started})",
				call_sid=self.call_sid,
			)
			self.has_seen_media = True

		self.wav_file.writeframes(pcm_bytes)
		await self._run_vad(pcm_bytes)

		if self.call_start_time is not None:
			elapsed = time.time() - self.call_start_time
			if elapsed >= MAX_CALL_SECONDS:
				await send_to_code(
					self.session_code,
					"info",
					"Call time exceeded allocated time",
					call_sid=self.call_sid,
				)
				return False

		return True

	async def _run_vad(self, pcm_bytes: bytes) -> None:
		chunk = pcm_to_float_tensor(pcm_bytes).numpy()
		self.audio_buffer = np.concatenate([self.audio_buffer, chunk])

		while len(self.audio_buffer) >= CHUNK_SAMPLES:
			frame = torch.from_numpy(self.audio_buffer[:CHUNK_SAMPLES].copy())
			self.audio_buffer = self.audio_buffer[CHUNK_SAMPLES:]
			prob = speech_probability(frame)
			if prob > SPEECH_THRESHOLD:
				await send_to_code(
					self.session_code,
					"speech",
					f"Speech detected (prob={prob:.2f})",
					call_sid=self.call_sid,
					prob=prob,
				)

	async def finalize(self) -> None:
		self.wav_file.close()

		await send_to_code(
			self.session_code,
			"info",
			f"Stream complete. packets={self.message_count}",
			call_sid=self.call_sid,
		)

		if self.call_start_time is not None:
			duration = time.time() - self.call_start_time
			await send_to_code(
				self.session_code,
				"info",
				f"Call ended. duration={duration:.1f}s",
				call_sid=self.call_sid,
				duration=duration,
			)

		if self.message_count > 0 and self.session_code:
			await send_to_code(
				self.session_code,
				"recording",
				"Recording sent",
				recording=recording_data_url(self.wav_filename),
				message_count=self.message_count,
			)


async def handle_twilio_stream(ws: WebSocket, first_data: dict) -> None:
	stream = CallStream(first_data)
	try:
		keep_going = await stream.process(first_data)
		while keep_going:
			raw = await ws.receive_text()
			keep_going = await stream.process(json.loads(raw))
	except WebSocketDisconnect:
		await send_to_code(
			stream.session_code,
			"info",
			"Twilio websocket disconnected",
			call_sid=stream.call_sid,
		)
	except Exception as error:
		await send_to_code(
			stream.session_code,
			"error",
			f"An error occurred: {error}",
			call_sid=stream.call_sid,
		)
	finally:
		# Do not send_json on the Twilio socket — it is often already closed.
		await stream.finalize()


# ---------------------------------------------------------------------------
# Shared WebSocket: dashboard clients + Twilio Media Streams
# ---------------------------------------------------------------------------

TWILIO_EVENTS = frozenset({"connected", "start", "media", "closed", "stop"})


@app.websocket("/ws")
async def ws_client(ws: WebSocket) -> None:
	"""Dashboard gets a code on connect; Twilio frames promote the socket to a media handler."""
	await ws.accept()

	code = allocate_code()
	register_dashboard(ws, code)
	await ws.send_json({
		"type": "code",
		"message": f"Your code is {code}. Call the number and enter it.",
		"code": code,
	})
	print(f"!!! Dashboard connected code={code} (sessions={len(sessions)}) !!!", flush=True)

	try:
		while True:
			raw = await ws.receive_text()
			try:
				data = json.loads(raw)
			except json.JSONDecodeError:
				continue

			# First Twilio frame → this socket is media, not a dashboard
			if data.get("event") in TWILIO_EVENTS:
				unregister_client(ws)
				print(f"!!! Twilio ws promoted (sessions={len(sessions)}) !!!", flush=True)
				await handle_twilio_stream(ws, data)
				return
	except WebSocketDisconnect:
		print(f"Client disconnected code={client_codes.get(ws)}", flush=True)
	finally:
		unregister_client(ws)
