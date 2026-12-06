#!/usr/bin/env python3
"""Forward raw PCM from stdin to the Xiaozhi speaker playback port."""
import os
import socket
import sys
import time

HOST = os.environ["SPEAKER_HOST"]
PORT = int(os.environ["SND_PORT"])

while True:
    try:
        with socket.create_connection((HOST, PORT), timeout=10) as sock:
            while True:
                data = sys.stdin.buffer.read(65536)
                if not data:
                    sys.exit(0)
                sock.sendall(data)
    except Exception as exc:  # Retry connection failures while playback is active.
        print(f"tcp-play: {exc}", file=sys.stderr, flush=True)
        time.sleep(2)
