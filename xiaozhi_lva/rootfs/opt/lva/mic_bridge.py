#!/usr/bin/env python3
"""Pull raw 8-channel PCM from the speaker's TCP port and feed a mono
16 kHz stream to a PulseAudio pipe-source.

The speaker streams S16_LE / 16 kHz / 8 channels. Channel 0 carries the
usable signal; the rest are the other microphones of the array.

Writes to the pipe are non-blocking.  If PulseAudio stops draining the pipe
(its source got suspended, or the consumer died), blocking here would stop us
reading the speaker socket; the speaker's arecord would then fill its socket
and overrun, forcing the whole capture stream to be re-established.  Dropping
a little audio is much cheaper than that.
"""
import os
import socket
import sys
import time

SPEAKER = os.environ.get("SPEAKER_HOST", "192.168.101.254")
MIC_PORT = int(os.environ.get("SPEAKER_MIC_PORT", "9000"))
PIPE = os.environ.get("MIC_PIPE", "/run/lva/mic.pipe")

CHANNELS = int(os.environ.get("SPEAKER_CHANNELS", "8"))
WIDTH = 2
RATE = 16000
FRAME = CHANNELS * WIDTH
BLOCK_FRAMES = 1600  # 100 ms
SILENCE = bytes(BLOCK_FRAMES * WIDTH)

CHANNEL_INDEX = int(os.environ.get("SPEAKER_CHANNEL_INDEX", "0"))

# How long a single block may wait for pipe space before it is dropped.
WRITE_TIMEOUT = float(os.environ.get("MIC_WRITE_TIMEOUT", "0.5"))


class FifoBroken(Exception):
    """The read end of the pipe disappeared (PulseAudio restarted)."""


def log(msg):
    sys.stderr.write("mic_bridge: %s\n" % msg)
    sys.stderr.flush()


def open_fifo():
    while True:
        try:
            # ENXIO until PulseAudio opens the read end; retry quietly.
            return os.open(PIPE, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            log("open %s failed: %s" % (PIPE, exc))
            time.sleep(1)


def write_pcm(fd, data):
    """Best-effort non-blocking write.  Returns the number of bytes dropped."""
    view = memoryview(data)
    deadline = time.monotonic() + WRITE_TIMEOUT
    while view:
        try:
            written = os.write(fd, view)
            view = view[written:]
            deadline = time.monotonic() + WRITE_TIMEOUT
        except BlockingIOError:
            if time.monotonic() >= deadline:
                break
            time.sleep(0.005)
        except OSError as exc:
            raise FifoBroken(str(exc))
    return len(view)


def extract_channel(buf):
    """Slice one channel out of an interleaved 8ch S16_LE block."""
    out = bytearray()
    offset = CHANNEL_INDEX * WIDTH
    for i in range(offset, len(buf) - FRAME + offset + 1, FRAME):
        out += buf[i:i + WIDTH]
    return bytes(out)


def pump(sock, fd, stats):
    buf = b""
    timeouts = 0
    while True:
        try:
            chunk = sock.recv(16384)
            timeouts = 0
        except socket.timeout:
            # A half-open TCP connection (e.g. after a speaker reboot) never
            # returns EOF, so a bare timeout would keep us writing silence on
            # a dead socket forever.  The speaker streams continuously; three
            # consecutive 5 s gaps mean the peer is gone - force a reconnect.
            timeouts += 1
            stats["dropped"] += write_pcm(fd, SILENCE)
            if timeouts >= 3:
                raise ConnectionError("no mic data for 15s; reconnecting")
            continue
        if not chunk:
            raise ConnectionError("speaker closed the stream")
        buf += chunk
        usable = len(buf) - (len(buf) % FRAME)
        if usable:
            stats["dropped"] += write_pcm(fd, extract_channel(buf[:usable]))
            buf = buf[usable:]
            if stats["dropped"] and time.monotonic() - stats["logged"] > 5:
                log("pulse not draining: dropped %d bytes so far"
                    % stats["dropped"])
                stats["logged"] = time.monotonic()


def main():
    fd = open_fifo()
    stats = {"dropped": 0, "logged": time.monotonic()}
    while True:
        sock = None
        try:
            sock = socket.create_connection((SPEAKER, MIC_PORT), timeout=5)
            sock.settimeout(5)
            log("connected to %s:%d" % (SPEAKER, MIC_PORT))
            pump(sock, fd, stats)
        except FifoBroken as exc:
            log("pipe closed (%s); reopening" % exc)
            try:
                os.close(fd)
            except OSError:
                pass
            fd = open_fifo()
            stats["dropped"] = 0
        except Exception as exc:
            log("stream error: %s" % exc)
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        # keep the pipe alive so PulseAudio does not see EOF
        try:
            write_pcm(fd, SILENCE)
        except FifoBroken as exc:
            log("pipe closed (%s); reopening" % exc)
            try:
                os.close(fd)
            except OSError:
                pass
            fd = open_fifo()
            stats["dropped"] = 0
        time.sleep(1)


if __name__ == "__main__":
    main()
