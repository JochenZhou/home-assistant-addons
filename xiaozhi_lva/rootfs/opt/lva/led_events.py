"""Mirror Linux Voice Assistant peripheral events to the speaker LEDs."""
import asyncio
import json
import logging
import os
import socket

import websockets

LVA_URI = os.environ.get("LVA_PERIPHERAL_URI", "ws://127.0.0.1:6055")
SPEAKER_HOST = os.environ.get("SPEAKER_HOST", "192.168.101.254")
LED_PORT = int(os.environ.get("SPEAKER_LED_PORT", "9010"))


def map_event(message):
    event = message.get("event")
    data = message.get("data") or {}
    if not isinstance(data, dict):
        data = {}
    if event == "snapshot":
        if data.get("muted"):
            return "muted"
        if data.get("ha_connected") is False:
            return "disconnected"
        state = str(data.get("state") or data.get("pipeline_state") or "")
        return {
            "wake_word": "wake",
            "wake_word_detected": "wake",
            "listening": "listening",
            "speech_detected": "listening",
            "thinking": "thinking",
            "tts": "speaking",
            "tts_speaking": "speaking",
            "idle": "idle",
            "pipeline_error": "error",
        }.get(state, "idle")
    if event == "muted":
        return "muted" if data.get("muted", True) else "idle"
    if event == "disconnected":
        return "disconnected"
    if event == "zeroconf":
        return "idle" if data.get("status") == "connected" else None
    # volume_muted is the speaker/HA volume, not the microphone switch.
    return {
        "wake_word_detected": "wake",
        "listening": "listening",
        "speech_detected": "listening",
        "thinking": "thinking",
        "tts_speaking": "speaking",
        "tts_finished": "idle",
        "idle": "idle",
        "pipeline_error": "error",
    }.get(event)


def set_speaker_state(state):
    """Send one short HTTP request to the speaker's local LED endpoint."""
    request = f"GET /state?name={state} HTTP/1.0\r\nHost: {SPEAKER_HOST}\r\n\r\n"
    with socket.create_connection((SPEAKER_HOST, LED_PORT), timeout=1.5) as conn:
        conn.sendall(request.encode("ascii"))
        conn.settimeout(1.5)
        conn.recv(256)


async def run():
    while True:
        try:
            async with websockets.connect(LVA_URI, open_timeout=5, close_timeout=2) as ws:
                logging.info("Connected to LVA peripheral API at %s", LVA_URI)
                async for raw in ws:
                    try:
                        state = map_event(json.loads(raw))
                    except (json.JSONDecodeError, AttributeError, TypeError) as exc:
                        logging.warning("Ignoring invalid LVA event: %s", exc)
                        continue
                    if state is None:
                        continue
                    try:
                        await asyncio.to_thread(set_speaker_state, state)
                        logging.info("Speaker LED state: %s", state)
                    except OSError as exc:
                        logging.warning("Speaker LED endpoint unavailable: %s", exc)
        except Exception as exc:
            logging.warning("LVA peripheral connection failed: %s; retrying", exc)
            await asyncio.sleep(3)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")
    asyncio.run(run())
