#!/usr/bin/env python3
"""Relay PCM from a PulseAudio pipe-sink to the speaker's playback port.

Hard invariant: this bridge must NEVER block PulseAudio.  If the speaker stops
draining its TCP socket (an aplay that has been running for many hours can
wedge in poll()), a blocking sendall would fill spk.pipe, block the
PulseAudio sink module, and that in turn stalls the pipe-source feeding the
microphone - wake word detection then dies even though capture itself is fine.

So: always drain spk.pipe into a bounded in-memory backlog, send with
non-blocking socket writes, and drop the oldest audio when the speaker cannot
keep up.  If the peer stops accepting data for SND_CONGESTION_TIMEOUT seconds,
drop the connection: the speaker's inetd forks a fresh aplay per connection,
which also resets a wedged ALSA playback stream.  Idle connections are rotated
periodically for the same reason.

Data is forwarded unchanged: 48 kHz / stereo / S16_LE.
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
NATIVE_BYTES_PER_SEC = 48000 * 2 * 2  # s16le stereo
SNDBUF = int(os.environ.get("SND_SNDBUF", str(64 * 1024)))
# Clamp the peer's receive window so audio cannot be buffered seconds ahead
# of the DAC.
TCP_WINDOW_CLAMP = int(os.environ.get("SND_TCP_WINDOW_CLAMP", str(128 * 1024)))
# Keep the FIFO small: a big one lets a fast TTS burst queue seconds of audio.
PIPE_BYTES = int(os.environ.get("SND_PIPE_BYTES", str(64 * 1024)))
KEEPALIVE_GAP = float(os.environ.get("SND_KEEPALIVE_GAP", "0.1"))
# 1 s of audio: enough to ride out scheduling jitter, small enough that a
# stale TTS burst does not add seconds of latency.
MAX_BACKLOG = int(os.environ.get("SND_MAX_BACKLOG", str(NATIVE_BYTES_PER_SEC)))
CONGESTION_TIMEOUT = float(os.environ.get("SND_CONGESTION_TIMEOUT", "5"))
ROTATE_SECONDS = float(os.environ.get("SND_ROTATE_SECONDS", str(6 * 3600)))
RETRY_SECONDS = 2.0
# Pacing for the idle keep-alive: one block every BLOCK / byte-rate seconds.
SILENCE_INTERVAL = BLOCK / float(NATIVE_BYTES_PER_SEC)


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
    sock.setblocking(False)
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
    backlog = bytearray()
    streaming_silence = False
    warned = False
    last_rx = time.monotonic()
    last_send_ok = last_rx
    connected_at = 0.0
    next_silence = 0.0
    dropped_log_at = 0.0
    log("pipe opened")

    while True:
        if sock is None:
            try:
                sock = connect()
                log("connected to %s:%d" % (SPEAKER, SND_PORT))
                backlog.clear()
                streaming_silence = False
                warned = False
                last_rx = time.monotonic()
                last_send_ok = last_rx
                connected_at = last_rx
                next_silence = 0.0
            except OSError as exc:
                if not warned:
                    log("speaker unavailable: %s (retrying)" % exc)
                    warned = True
                time.sleep(RETRY_SECONDS)
                continue

        # Drain the pipe completely, every iteration.  This is what keeps
        # PulseAudio (and therefore the mic path) alive when the speaker is
        # congested.
        got_data = False
        non_silent = False
        while True:
            try:
                data = os.read(fd, BLOCK)
            except BlockingIOError:
                break
            if not data:
                break
            got_data = True
            if data.count(0) != len(data):
                non_silent = True
            backlog += data
            last_rx = time.monotonic()

        if got_data and streaming_silence and non_silent:
            log("audio resume")
            streaming_silence = False

        # Bound memory and latency: drop the oldest audio.
        if len(backlog) > MAX_BACKLOG:
            drop = len(backlog) - MAX_BACKLOG
            del backlog[:drop]
            now = time.monotonic()
            if now - dropped_log_at > 5:
                log("speaker congested: dropped %d bytes (backlog %d)"
                    % (drop, len(backlog)))
                dropped_log_at = now

        # Idle keep-alive, paced at the native byte rate so a blocked socket
        # cannot make us queue silence faster than realtime.
        now = time.monotonic()
        if (not backlog and now - last_rx >= KEEPALIVE_GAP
                and now >= next_silence):
            backlog += silence
            next_silence = now + SILENCE_INTERVAL
            if not streaming_silence:
                log("idle, keeping the stream alive with silence")
                streaming_silence = True

        # Non-blocking send: never wait for the peer here.
        if backlog:
            try:
                sent = sock.send(backlog)
                if sent:
                    del backlog[:sent]
                    last_send_ok = time.monotonic()
            except BlockingIOError:
                pass
            except OSError as exc:
                log("send failed: %s" % exc)
                try:
                    sock.close()
                except OSError:
                    pass
                sock = None
                time.sleep(0.5)
                continue

        now = time.monotonic()
        # Peer stopped accepting data: reconnect.  inetd on the speaker forks
        # a new aplay, which resets the ALSA stream.
        if backlog and now - last_send_ok > CONGESTION_TIMEOUT:
            log("speaker not draining for %.1fs; reconnecting"
                % (now - last_send_ok))
            try:
                sock.close()
            except OSError:
                pass
            sock = None
            time.sleep(0.5)
            continue

        # Rotate idle connections before the speaker's long-running aplay can
        # reach the ALSA pointer range where it wedges.
        if not backlog and now - connected_at > ROTATE_SECONDS:
            log("rotating playback connection after %.1fh"
                % ((now - connected_at) / 3600.0))
            try:
                sock.close()
            except OSError:
                pass
            sock = None
            continue

        # Cheap wait; wakes as soon as more PCM is available.
        select.select([fd], [], [], 0.01)


if __name__ == "__main__":
    main()
