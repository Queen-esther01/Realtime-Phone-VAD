"""Twilio Media Streams + Silero VAD → live dashboard events.

Flow:
  1. Browser opens /ws → gets a 4-digit session code.
  2. Caller dials Twilio → enters that code (DTMF).
  3. /start validates the code and connects a Media Stream to /ws.
  4. Audio is VAD-scored; speech/info/recording events go only to that code's dashboard.
"""

from __future__ import annotations

import asyncio
import audioop
import base64
import datetime
import json
import os
import random
import tempfile
import time
import wave
import requests
from openai import AsyncOpenAI
from pathlib import Path
from urllib.parse import urlencode

import websockets
from websockets.asyncio.client import ClientConnection

import numpy as np
import torch
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from silero_vad import load_silero_vad

from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

STREAM_WS_URL = os.getenv("STREAM_WS_URL") or "wss://twilio-vad.fastapicloud.dev/ws"
SAMPLE_RATE = 8000
CHUNK_SAMPLES = 256  # Silero requirement at 8 kHz
SPEECH_THRESHOLD = 0.8
MAX_CALL_SECONDS = 20
# Keep recordings outside backend/ so fastapi dev's file watcher doesn't reload mid-call
RECORDINGS_DIR = Path(tempfile.gettempdir()) / "twilio_vad"
RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

def get_deepgram_api_key() -> str:
	api_key = os.getenv("DEEPGRAM_API_KEY")
	if not api_key:
		raise ValueError("DEEPGRAM_API_KEY is required")
	return api_key

# ---------------------------------------------------------------------------
# App + model (loaded once)
# ---------------------------------------------------------------------------

app = FastAPI(title="Twilio VAD")
vad_model = load_silero_vad()
openai_client = AsyncOpenAI(
	api_key=os.getenv("OPENAI_API_KEY"),
	base_url=os.getenv("OPENAI_BASE_URL"),
)

# code → dashboard websocket; websocket → code (for cleanup)
sessions: dict[str, WebSocket] = {}
client_codes: dict[WebSocket, str] = {}
# dashboard code → whether that session wants interim transcripts
session_interim: dict[str, bool] = {}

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
	session_interim.setdefault(code, False)


def unregister_client(ws: WebSocket) -> None:
	code = client_codes.pop(ws, None)
	if code is not None:
		sessions.pop(code, None)
		session_interim.pop(code, None)


def set_session_interim(ws: WebSocket, enabled: bool) -> None:
	code = client_codes.get(ws)
	if code is None:
		return
	session_interim[code] = bool(enabled)
	print(f"Interim preference code={code} show_interim={session_interim[code]}", flush=True)


def interim_for_code(code: str | None) -> bool:
	if not code:
		return False
	return session_interim.get(code, False)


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

def base64_to_mulaw(base64_str: str) -> bytes:
	return base64.b64decode(base64_str)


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
	print(f"Socket URL: {STREAM_WS_URL}", flush=True)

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
		<!-- <Say>The stream has ended. Goodbye.</Say> -->
		"""
	)


# ---------------------------------------------------------------------------
# Twilio Media Stream handler
# ---------------------------------------------------------------------------
# async def _send_to_llm(transcript: str) -> None:
# 	print(f"Sending transcript to LLM: {transcript}", flush=True)
# 	openai_client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url=os.getenv("DEEPSEEK_BASE_URL"))
# 	response = openai_client.responses.create(
# 		model=os.getenv("DEEPSEEK_MODEL"),
# 		input=[
# 			{"role": "system", "content": "You are a helpful assistant. Be concise and to the point."},
# 			{"role": "user", "content": transcript}
# 		],
# 		stream=True,
# 		# previous_response_id=self.conversation_id,
# 	)
# 	for chunk in response:
# 		if chunk.type == "response.output_text.delta":
# 			print(f"LLM response sentence: {chunk.delta}", flush=True)
# 		if chunk.type == "response.completed":
# 			print(f"LLM response completed: {chunk}", flush=True)
	# print(f"LLM response: {response}", flush=True)
# asyncio.create_task(_send_to_llm("Hello, how are you?"))

class CallStream:
	"""One inbound Twilio Media Stream, routed to a single dashboard code."""

	def __init__(self, first_event: dict) -> None:
		self.has_seen_media = False
		self.message_count = 0
		self.call_start_time: float | None = None
		self.call_sid: str | None = None
		self.session_code = self._code_from_event(first_event)
		self.audio_buffer = np.array([], dtype=np.float32)
		self.deepgram_ws: ClientConnection | None = None
		self._deepgram_reader: asyncio.Task | None = None
		self._llm_task: asyncio.Task | None = None
		self.show_interim = interim_for_code(self.session_code)
		self.transcript_buffer = ""
		self.llm_response_buffer = ""
		self.sentence_boundaries = ['.', '!', '?']
		self.maximum_buffer_size = 100
		self.conversation_id: str | None = None

		label = self.session_code or "pending"
		self.wav_filename = str(RECORDINGS_DIR / f"vad_recording_{label}.wav")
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
		self.wav_filename = str(RECORDINGS_DIR / f"vad_recording_{self.session_code}.wav")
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

		self.show_interim = interim_for_code(self.session_code)
		print(
			f"Connecting to deepgram with show_interim={self.show_interim} "
			f"code={self.session_code}",
			flush=True,
		)
		await self._connect_deepgram()

		await send_to_code(
			self.session_code,
			"info",
			f"Call started (callSid={self.call_sid})",
			call_sid=self.call_sid,
		)

	async def _on_media(self, data: dict) -> bool:
		pcm_bytes = mulaw_to_pcm(data["media"]["payload"])
		mulaw_bytes = base64_to_mulaw(data["media"]["payload"])

		if self.deepgram_ws is not None:
			await self.deepgram_ws.send(mulaw_bytes)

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
		# await self._run_vad(pcm_bytes)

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

	async def _connect_deepgram(self) -> None:
		"""Open one Deepgram listen socket for the life of this call."""
		if self.deepgram_ws is not None:
			return

		base_url = os.getenv("DEEPGRAM_STT_URL")
		api_key = os.getenv("DEEPGRAM_API_KEY")
		if not base_url or not api_key:
			raise ValueError("DEEPGRAM_STT_URL and DEEPGRAM_API_KEY are required")
		
		params = {
			"model": "nova-2",
			"encoding": "mulaw",
			"sample_rate": SAMPLE_RATE,
			"channels": 1,
			"punctuate": "true",
			"interim_results": "true" if self.show_interim else "false",
			"endpointing": 100,
			# "smart_format": "true",
		}
		if self.show_interim:
			params["utterance_end_ms"] = 1000

		query = urlencode(params)
		sep = "&" if "?" in base_url else "?"
		url = f"{base_url}{sep}{query}"
		
		self.deepgram_ws = await websockets.connect(
			url,
			additional_headers={"Authorization": f"Token {api_key}"},
		)
		self._deepgram_reader = asyncio.create_task(self._read_deepgram())
		print(f"Deepgram connected for code={self.session_code}", flush=True)

	async def _read_deepgram(self) -> None:
		"""Drain Deepgram responses so the socket stays healthy; forward finals to the dashboard."""
		assert self.deepgram_ws is not None
		try:
			async for message in self.deepgram_ws:
				if isinstance(message, bytes):
					continue
				payload = json.loads(message)
				# print(f"Deepgram message: {payload}", flush=True)
				if payload.get("type") != "Results" and payload.get("type") != "UtteranceEnd":
					continue
				if payload.get("type") == "UtteranceEnd":
					print(f"utterance end: {payload}", flush=True)
					await send_to_code(
						self.session_code,
						"utterance_end",
						f"User finished speaking",
						call_sid=self.call_sid,
					)
					continue
				alts = (payload.get("channel") or {}).get("alternatives") or []
				transcript = (alts[0].get("transcript") if alts else "") or ""
				if not transcript.strip():
					continue
				is_final = bool(payload.get("is_final"))
				# print(f"Deepgram transcript: {transcript} (is_final={is_final})", flush=True)
				if is_final:
					self.transcript_buffer += f" {transcript}"
					# print(f"Transcript buffer: {self.transcript_buffer}", flush=True)
				await send_to_code(
					self.session_code,
					f"transcript_{'final' if is_final else 'interim'}",
					transcript,
					call_sid=self.call_sid,
					is_final=is_final,
				)
				# send the transcript to the LLM
				speech_final = payload.get("speech_final")
				if speech_final and self.transcript_buffer:
					speech_final_at = time.time()
					transcript = self.transcript_buffer
					self.transcript_buffer = ""
					await self._cancel_llm()
					self._llm_task = asyncio.create_task(
						self._send_to_llm(transcript, speech_final_at=speech_final_at)
					)
				
		except asyncio.CancelledError:
			raise
		except Exception as error:
			print(f"Deepgram reader ended: {error}", flush=True)

	async def _close_deepgram(self) -> None:
		if self._deepgram_reader is not None:
			self._deepgram_reader.cancel()
			try:
				await self._deepgram_reader
			except asyncio.CancelledError:
				pass
			self._deepgram_reader = None

		if self.deepgram_ws is None:
			return
		try:
			await self.deepgram_ws.send(json.dumps({"type": "CloseStream"}))
		except Exception:
			pass
		try:
			await self.deepgram_ws.close()
		except Exception:
			pass
		self.deepgram_ws = None

	async def _emit_llm_buffer(self) -> None:
		"""Send whatever is buffered to TTS/dashboard, then clear. Empty buffer is a no-op."""
		text = self.llm_response_buffer
		if not text:
			return
		self.llm_response_buffer = ""
		print(f"LLM response sentence: {text}", flush=True)
		await send_to_code(
			self.session_code,
			"llm_response",
			f"LLM response sentence: {text}",
			call_sid=self.call_sid,
		)

	async def _cancel_llm(self) -> None:
		task = self._llm_task
		self._llm_task = None
		if task is None or task.done():
			return
		task.cancel()
		try:
			await task
		except asyncio.CancelledError:
			pass

	async def _send_to_llm(self, transcript: str, speech_final_at: float) -> None:
		print(f"Sending transcript to LLM: {transcript}", flush=True)
		model_input = [
			{"role": "system", "content": "You are a helpful assistant. Be concise and to the point."},
			{"role": "user", "content": transcript},
		]
		request_at = time.time()
		stream = await openai_client.responses.create(
			model=os.getenv("OPENAI_MODEL"),
			input=model_input if self.conversation_id is None else [{"role": "user", "content": transcript}],
			stream=True,
			reasoning={"effort": "none"},
			previous_response_id=self.conversation_id,
		)
		logged_first_token = False
		try:
			async for chunk in stream:
				if chunk.type == "response.output_text.delta":
					if not logged_first_token:
						logged_first_token = True
						now = time.time()
						model_ttft = now - request_at
						speech_to_token = now - speech_final_at
						cancel_s = request_at - speech_final_at
						print(f"First token: {chunk}")
						print(
							f"TTFT model={model_ttft:.3f}s "
							f"speech_to_token={speech_to_token:.3f}s "
							f"cancel={cancel_s:.3f}s",
							flush=True,
						)
						await send_to_code(
							self.session_code,
							"info",
							f"Time to first token: {model_ttft:.3f}s "
							f"(speech→token {speech_to_token:.3f}s, cancel {cancel_s:.3f}s)",
							call_sid=self.call_sid,
						)
					self.llm_response_buffer += chunk.delta
					hit_boundary = any(
						boundary in chunk.delta for boundary in self.sentence_boundaries
					)
					if hit_boundary or len(self.llm_response_buffer) >= self.maximum_buffer_size:
						# Early TTS: a sentence (or a full buffer) is ready.
						await self._emit_llm_buffer()
				if chunk.type == "response.completed":
					# Stream is done — leftover has no trailing .!? and is under max size.
					# Send it anyway so "Sure" / " at noon" is not dropped.
					await self._emit_llm_buffer()
					self.conversation_id = chunk.response.id
				# New finals arrived while we were still generating → barge-in.
				# Drop leftover (do not speak over the user).
				if self.transcript_buffer:
					self.llm_response_buffer = ""
					await send_to_code(
						self.session_code,
						"info",
						"User started speaking again, canceling current conversation",
						call_sid=self.call_sid,
					)
					break
		finally:
			await stream.close()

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
		await self._cancel_llm()
		await self._close_deepgram()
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

			# Get the stored wav file transcript
			# url = "https://api.deepgram.com/v1/listen"
			# api_key = get_deepgram_api_key()
			# headers = {"Authorization": f"Token {api_key}", "Content-Type": "application/octet-stream"}
			# response = requests.post(url, headers=headers, data=open(self.wav_filename, "rb").read())
			# print(f"Transcript: {response.json()}", flush=True)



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
DASHBOARD_EVENTS = frozenset({"toggle_interim"})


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
				if data.get("type") == "toggle_interim":
					set_session_interim(ws, bool(data.get("message")))
					continue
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
