# My capstone project: Raw Audio Stream Inspector

import base64
import json
import random
import time
import datetime
import wave
import numpy as np
import torch
import audioop as audioop
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, Response
from silero_vad import load_silero_vad, VADIterator

from twilio.twiml.voice_response import VoiceResponse

app = FastAPI()

# Load once — not on every Twilio media packet
allocated_time = 10
SAMPLE_RATE = 8000
CHUNK_SAMPLES = 256  # Silero requires 256 samples at 8 kHz

vad_model = load_silero_vad()


sessions: dict[str, WebSocket] = {}
# reverse lookup for cleanup
client_codes: dict[WebSocket, str] = {}

STREAM_WS_URL = "wss://twilio-vad.fastapicloud.dev/ws"


def allocate_code() -> str:
	"""Unique 4-digit code for a dashboard session."""
	while True:
		code = f"{random.randint(0, 9999):04d}"
		if code not in sessions:
			return code


def unregister_client(ws: WebSocket) -> None:
	code = client_codes.pop(ws, None)
	if code is not None:
		sessions.pop(code, None)


async def send_to_code(code: str | None, event_type: str, message: str, **extra):
	"""Push only to the dashboard that owns this code (not every open tab)."""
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

# receive a call and ask for a DTMF code
@app.api_route("/", methods=["GET", "POST"])
def receive_call():
	"""Ask for DTMF code, then POST Digits to /start."""
	twiml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
		<Response>
			<Gather input="dtmf" timeout="10" numDigits="4" action="/start" method="POST">
				<Say>Enter your four digit code.</Say>
			</Gather>
			<Say>We didn't receive any input. Goodbye!</Say>
			<Hangup/>
		</Response>"""
	return Response(content=twiml_content, media_type="text/xml")


# Send the DTMF code to the websocket & start the stream
@app.api_route("/start", methods=["POST"])
async def start_call(request: Request):
	"""Twilio posts Digits here after <Gather>. Must return TwiML, not plain text."""
	form = await request.form()
	code = str(form.get("Digits") or "").strip()
	call_sid = form.get("CallSid")
	print(f"Code received: {code} (CallSid={call_sid})", flush=True)

	if code not in sessions:
		twiml_content = """<?xml version="1.0" encoding="UTF-8"?>
			<Response>
				<Say>Code is invalid, try again.</Say>
				<Hangup/>
			</Response>"""
		return Response(content=twiml_content, media_type="text/xml")

	# Valid code — connect the media stream and pass code into the start event
	twiml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
		<Response>
			<Say>Code validated. Start speaking now.</Say>
			<Connect>
				<Stream url="{STREAM_WS_URL}">
					<Parameter name="code" value="{code}" />
				</Stream>
			</Connect>
			<Say>The stream has ended. Goodbye.</Say>
		</Response>"""
	return Response(content=twiml_content, media_type="text/xml")


def pcm_bytes_to_float_tensor(pcm_bytes: bytes) -> torch.Tensor:
	"""Twilio gives mono 16-bit PCM bytes — not a numpy array"""
	pcm_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
	pcm_float = pcm_int16.astype(np.float32) / 32768.0
	return torch.from_numpy(pcm_float)


def vad_detect_prob(audio: torch.Tensor, sampling_rate: int = SAMPLE_RATE) -> float:
	return vad_model(audio, sampling_rate).item()


async def handle_twilio_stream(ws: WebSocket, first_data: dict, first_raw: str) -> None:
	"""Process Twilio media; route events only to the dashboard that owns the DTMF code."""
	has_seen_media = False
	message_count = 0
	call_start_time = None
	call_sid = None
	session_code: str | None = None
	audio_buffer = np.array([], dtype=np.float32)

	# Prefer code from Stream <Parameter>; fall back if start already carried it
	params = (first_data.get("start") or {}).get("customParameters") or {}
	if params.get("code"):
		session_code = str(params["code"]).strip()

	wav_filename = f"vad_recording_{session_code or 'pending'}.wav"
	wav_file = wave.open(wav_filename, "wb")
	wav_file.setnchannels(1)
	wav_file.setsampwidth(2)
	wav_file.setframerate(SAMPLE_RATE)

	async def process(data: dict, raw: str):
		nonlocal has_seen_media, message_count, call_start_time, call_sid, session_code, audio_buffer, wav_filename, wav_file

		event = data.get("event")
		if event == "connected":
			# Usually no customParameters yet, wait for start
			pass
		elif event == "start":
			call_start_time = time.time()
			start = data.get("start") or {}
			call_sid = start.get("callSid")
			params = start.get("customParameters") or {}
			if params.get("code"):
				session_code = str(params["code"]).strip()
				# reopen wav with code in the name once we know it
				if wav_filename.endswith("pending.wav"):
					wav_file.close()
					wav_filename = f"vad_recording_{session_code}.wav"
					wav_file = wave.open(wav_filename, "wb")
					wav_file.setnchannels(1)
					wav_file.setsampwidth(2)
					wav_file.setframerate(SAMPLE_RATE)
			await send_to_code(
				session_code,
				"info",
				f"Call started (callSid={call_sid})",
				call_sid=call_sid,
			)
		elif event == "media":
			payload = data["media"]["payload"]
			mulaw_bytes = base64.b64decode(payload)
			pcm_bytes = audioop.ulaw2lin(mulaw_bytes, 2)

			if not has_seen_media:
				started = (
					datetime.datetime.fromtimestamp(call_start_time).isoformat(timespec="seconds")
					if call_start_time
					else "unknown"
				)
				await send_to_code(
					session_code,
					"info",
					f"First media — audio flowing (started {started})",
					call_sid=call_sid,
				)
				has_seen_media = True

			wav_file.writeframes(pcm_bytes)

			chunk = pcm_bytes_to_float_tensor(pcm_bytes).numpy()
			audio_buffer = np.concatenate([audio_buffer, chunk])
			while len(audio_buffer) >= CHUNK_SAMPLES:
				frame = torch.from_numpy(audio_buffer[:CHUNK_SAMPLES].copy())
				audio_buffer = audio_buffer[CHUNK_SAMPLES:]
				prob = vad_detect_prob(frame)
				if prob > 0.8:
					await send_to_code(
						session_code,
						"speech",
						f"Speech detected (prob={prob:.2f})",
						call_sid=call_sid,
						prob=prob,
					)

			# check if the call has exceeded the allocated time (added here to be sure start time is set)
			if call_start_time is not None:
				elapsed_time = time.time() - call_start_time
				if elapsed_time >= allocated_time:
					await send_to_code(
						session_code,
						"info",
						"Call time exceeded allocated time",
						call_sid=call_sid,
					)
					return False

		elif event in ("closed", "stop"):
			await send_to_code(session_code, "info", "Twilio closed the stream", call_sid=call_sid)
			return False

		message_count += 1
		return True

	try:
		keep_going = await process(first_data, first_raw)
		while keep_going:
			raw = await ws.receive_text()
			keep_going = await process(json.loads(raw), raw)

	except WebSocketDisconnect:
		await send_to_code(session_code, "info", "Twilio websocket disconnected", call_sid=call_sid)
	except Exception as error:
		await send_to_code(session_code, "error", f"An error occurred: {error}", call_sid=call_sid)
	finally:
		wav_file.close()
		# Do NOT send_json on the Twilio socket here — it is often already closed.
		await send_to_code(
			session_code,
			"info",
			f"Stream complete. packets={message_count}",
			call_sid=call_sid,
		)
		if call_start_time is not None:
			duration = time.time() - call_start_time
			await send_to_code(
				session_code,
				"info",
				f"Call ended. duration={duration:.1f}s",
				call_sid=call_sid,
				duration=duration,
			)

		# send the recording only to this caller's dashboard
		if message_count > 0 and session_code:
			with open(wav_filename, "rb") as f:
				wav_bytes = f.read()
			recording_data_url = "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode("ascii")
			await send_to_code(
				session_code,
				"recording",
				"Recording sent",
				recording=recording_data_url,
				message_count=message_count,
			)


@app.websocket("/ws")
async def ws_client(ws: WebSocket) -> None:
	"""
	Shared endpoint for Twilio Media Streams AND twilio_vad_webapp.

	- Frontend: on connect, get a random 4-digit code (stays in sessions).
	- Twilio: first JSON has event=connected|start|... → handle as media stream.
	"""
	await ws.accept()

	# Assume dashboard until Twilio frames arrive; mint a code for this page load.
	code = allocate_code()
	sessions[code] = ws
	client_codes[ws] = code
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

			# Twilio media stream messages — this socket is not a dashboard
			if data.get("event") in ("connected", "start", "media", "closed", "stop"):
				unregister_client(ws)
				print(f"!!! Twilio ws promoted (sessions={len(sessions)}) !!!", flush=True)
				await handle_twilio_stream(ws, data, raw)
				return

			# Ignore anything else from a dashboard client
	except WebSocketDisconnect:
		print(f"Client disconnected code={client_codes.get(ws)}", flush=True)
	finally:
		unregister_client(ws)

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8080)
