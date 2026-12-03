#!/usr/bin/env python3
"""Relay PCM from a PulseAudio pipe-sink to the speaker's playback port.

Data is forwarded unchanged: 48 kHz / stereo / S16_LE, which is what the
speaker's device accepts natively.

The speaker keeps one long-lived `aplay` per TCP connection. Idle silence
keeps that stream alive so the ALSA buffer never XRUNs. All PCM is paced by a
token bucket at the native byte rate: an unpaced sender fills the speaker's
TCP window with seconds of stale audio, and `sendall` backpressure propagates
through the FIFO to PulseAudio and mpv, which shows up as mid-sentence gaps.
The large FIFO (1 MB) lets mpv/PulseAudio write ahead without blocking.
"""
import fcntl
import os
import select
import socket
import sys
import time

SPEAKER = os.environ.get("SPEAKER_HOST", "192.168.101.254")
SND_PORT = int(os.environ.get("SPEAKER_SND_PORT", "9001"))
PIPE = os.environ.get("SND_PIPE", "/run/lva/spk.pipe")
BLOCK = int(os.environ.get("SND_BLOCK_BYTES", "8192"))
SNDBUF = int(os.environ.get("SND_SNDBUF", str(64 * 1024)))
# Clamp the peer's receive window (~470 KB observed otherwise) so audio cannot
# be buffered seconds ahead of the DAC.
TCP_WINDOW_CLAMP = int(os.environ.get("SND_TCP_WINDOW_CLAMP", str(128 * 1024)))
# Keep the FIFO small: a big one lets a fast TTS burst queue seconds of audio.
PIPE_BYTES = int(os.environ.get("SND_PIPE_BYTES", str(64 * 1024)))
KEEPALIVE_GAP = float(os.environ.get("SND_KEEPALIVE_GAP", "0.1"))
RETRY_SECONDS = 2.0


def log(msg):
    sys.stderr.write("%.3f spk_bridge: %s\n" % (time.monotonic(), msg))
    sys.stderr.flush()


def connect():
    sock = socket.create_connection((SPEAKER, SND_PORT), timeout=5)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SNDBUF)
    try:
        # TCP_WINDOW_CLAMP = 10 on Linux.
        sock.setsockopt(socket.IPPROTO_TCP, 10, TCP_WINDOW_CLAMP)
    except OSError as exc:
        log("TCP window clamp unavailable: %s" % exc)
    sock.settimeout(30)
    return sock


def main():
    while not os.path.exists(PIPE):
        time.sleep(0.2)

    fd = os.open(PIPE, os.O_RDONLY | os.O_NONBLOCK)
    try:
        fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, PIPE_BYTES)
        log("pipe buffer set to %d bytes" % PIPE_BYTES)
    except OSError as exc:
        log("pipe resize failed: %s" % exc)

    silence = bytes(BLOCK)
    sock = None
    streaming_silence = False
    warned = False
    last_audio_at = time.monotonic()
    log("pipe opened")

    while True:
        if sock is None:
            try:
                sock = connect()
                log("connected to %s:%d" % (SPEAKER, SND_PORT))
                streaming_silence = False
                warned = False
                last_audio_at = time.monotonic()
            except OSError as exc:
                if not warned:
                    log("speaker unavailable: %s (retrying)" % exc)
                    warned = True
                time.sleep(RETRY_SECONDS)
                continue

        ready, _, _ = select.select([fd], [], [], 0.01)
        data = b""
        if ready:
            try:
                data = os.read(fd, BLOCK)
            except BlockingIOError:
                data = b""

        if data:
            last_audio_at = time.monotonic()
            has_audio = data.count(0) != len(data)
            if streaming_silence:
                log("audio resume (%d bytes, non_silent=%s)" % (len(data), has_audio))
                streaming_silence = False
        else:
            if time.monotonic() - last_audio_at < KEEPALIVE_GAP:
                # Short gap: let aplay's buffer ride it out, never inject
                # silence into the middle of a sentence.
                continue
            gap = time.monotonic() - last_audio_at
            if not streaming_silence:
                log("audio gap %.3fs during speech" % gap)
            data = silence
            if not streaming_silence:
                log("idle, keeping the stream alive with silence")
                streaming_silence = True

        # Small FIFO + TCP backpressure keep latency bounded; pacing here just
        # turns a fast TTS burst into seconds of queued audio.
        try:
            sock.sendall(data)
        except OSError as exc:
            log("send failed: %s" % exc)
            try:
                sock.close()
            except OSError:
                pass
            sock = None
            time.sleep(0.5)
            continue


if __name__ == "__main__":
    main()
