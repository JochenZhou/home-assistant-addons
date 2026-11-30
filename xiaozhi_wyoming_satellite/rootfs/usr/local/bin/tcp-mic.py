#!/usr/bin/env python3
"""Stream the Xiaozhi 8-channel microphone as raw PCM to stdout."""
import os
import socket
import sys
import time

HOST = os.environ["SPEAKER_HOST"]
PORT = int(os.environ["MIC_PORT"])

while True:
    try:
        with socket.create_connection((HOST, PORT), timeout=10) as sock:
            sock.settimeout(30)
            while True:
                data = sock.recv(65536)
                if not data:
                    raise ConnectionError("speaker closed microphone stream")
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
    except Exception as exc:  # Reconnect after speaker or network restart.
        print(f"tcp-mic: {exc}", file=sys.stderr, flush=True)
        time.sleep(2)
