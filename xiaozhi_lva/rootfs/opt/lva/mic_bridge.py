#!/usr/bin/env python3
"""Pull raw 8-channel PCM from the speaker's TCP port and feed a mono
16 kHz stream to a PulseAudio pipe-source.

The speaker streams S16_LE / 16 kHz / 8 channels. Channel 0 carries the
usable signal; the rest are the other microphones of the array.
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


def log(msg):
    sys.stderr.write("mic_bridge: %s\n" % msg)
    sys.stderr.flush()


def open_fifo():
    while True:
        try:
            return os.open(PIPE, os.O_WRONLY)
        except OSError as exc:
            log("open %s failed: %s" % (PIPE, exc))
            time.sleep(1)


def write_all(fd, data):
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def extract_channel(buf):
    """Slice one channel out of an interleaved 8ch S16_LE block."""
    out = bytearray()
    offset = CHANNEL_INDEX * WIDTH
    for i in range(offset, len(buf) - FRAME + offset + 1, FRAME):
        out += buf[i:i + WIDTH]
    return bytes(out)


def pump(sock, fd):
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
            write_all(fd, SILENCE)
            if timeouts >= 3:
                raise ConnectionError("no mic data for 15s; reconnecting")
            continue
        if not chunk:
            raise ConnectionError("speaker closed the stream")
        buf += chunk
        usable = len(buf) - (len(buf) % FRAME)
        if usable:
            write_all(fd, extract_channel(buf[:usable]))
            buf = buf[usable:]


def main():
    fd = open_fifo()
    while True:
        sock = None
        try:
            sock = socket.create_connection((SPEAKER, MIC_PORT), timeout=5)
            sock.settimeout(5)
            log("connected to %s:%d" % (SPEAKER, MIC_PORT))
            pump(sock, fd)
        except Exception as exc:
            log("stream error: %s" % exc)
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        # keep the pipe alive so PulseAudio does not see EOF
        write_all(fd, SILENCE)
        time.sleep(1)


if __name__ == "__main__":
    main()
