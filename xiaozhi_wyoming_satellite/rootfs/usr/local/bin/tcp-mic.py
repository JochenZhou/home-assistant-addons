#!/usr/bin/env python3
"""Select one S16_LE microphone channel and stream it as mono PCM."""
import os
import socket
import sys
import time

HOST = os.environ["SPEAKER_HOST"]
PORT = int(os.environ["MIC_PORT"])
CHANNELS = 8
CHANNEL_INDEX = int(os.environ.get("MIC_CHANNEL_INDEX", "0"))
FRAME_BYTES = CHANNELS * 2
if not 0 <= CHANNEL_INDEX < CHANNELS:
    raise ValueError(f"MIC_CHANNEL_INDEX must be 0..{CHANNELS - 1}")

while True:
    try:
        with socket.create_connection((HOST, PORT), timeout=10) as sock:
            sock.settimeout(30)
            pending = b""
            while True:
                data = sock.recv(65536)
                if not data:
                    raise ConnectionError("speaker closed microphone stream")
                data = pending + data
                complete = len(data) - (len(data) % FRAME_BYTES)
                if complete:
                    frames = memoryview(data)[:complete]
                    start = CHANNEL_INDEX * 2
                    mono = bytearray((complete // FRAME_BYTES) * 2)
                    mono[0::2] = frames[start:complete:FRAME_BYTES]
                    mono[1::2] = frames[start + 1:complete:FRAME_BYTES]
                    sys.stdout.buffer.write(mono)
                    sys.stdout.buffer.flush()
                pending = data[complete:]
    except Exception as exc:  # Reconnect after speaker or network restart.
        print(f"tcp-mic: {exc}", file=sys.stderr, flush=True)
        time.sleep(2)
