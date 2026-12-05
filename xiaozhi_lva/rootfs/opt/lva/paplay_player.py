"""PulseAudio/paplay drop-in replacement for LVA's LibMpvPlayer.

libmpv was measured to produce audible stutter on this setup while the exact
same PCM played through paplay (or straight to the speaker) was smooth. This
module keeps the LibMpvPlayer interface but decodes via ffmpeg and plays via
paplay into the existing xiaozhi_out pipe sink. ffmpeg decodes straight into
paplay's stdin so playback starts without waiting for a full WAV conversion.
"""
import logging
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time

try:
    from .state import PlayerState
except ImportError:  # standalone lint / direct import
    from enum import Enum, auto

    class PlayerState(Enum):
        IDLE = auto()
        LOADING = auto()
        PLAYING = auto()
        PAUSED = auto()
        STOPPING = auto()
        ERROR = auto()

_STREAM_NAME = "xiaozhi-lva-paplay"
_SINK = os.environ.get("LVA_PAPLAY_SINK", "xiaozhi_out")
_PULSE_SOCKET = os.environ.get("PULSE_SERVER", "unix:/run/lva/pulse.sock")


def _pulse_env():
    env = os.environ.copy()
    env["PULSE_SERVER"] = _PULSE_SOCKET
    return env


class LibMpvPlayer:
    def __init__(self, device=None, name="mpv"):
        self._log = logging.getLogger("PaplayPlayer[%s]" % name)
        self._name = name
        self._volume = 100.0
        self._duck_factor = 1.0
        self._lock = threading.Lock()
        self._proc = None
        self._decoder = None
        self._thread = None
        self._done = None
        self._state = PlayerState.IDLE
        self._tmpdir = None
        self._log.info("using paplay backend (sink=%s)", _SINK)

    # -- internal helpers -------------------------------------------------
    def _volume_raw(self):
        value = max(0.0, min(100.0, self._volume * self._duck_factor))
        return int(value * 655.36)

    def _paplay_volume(self):
        # paplay --volume is a 0-100 percentage, while LVA's volume model is
        # 0..1 (and pactl uses 0..65536).  Passing _volume_raw() here can make
        # paplay reject the argument and exit silently (stderr is hidden).
        value = self._volume * self._duck_factor
        if value <= 1.0:
            value *= 100.0
        return max(0, min(100, int(value)))

    def _apply_volume(self):
        if self._state != PlayerState.PLAYING:
            return
        try:
            out = subprocess.check_output(
                ["pactl", "list", "sink-inputs"], env=_pulse_env(), text=True, timeout=5
            )
            index = None
            for block in out.split("\n\n"):
                if _STREAM_NAME not in block:
                    continue
                for line in block.splitlines():
                    line = line.strip()
                    if line.startswith("#"):
                        index = line[1:].strip()
                        break
                if index:
                    break
            if index:
                subprocess.run(
                    ["pactl", "set-sink-input-volume", index, "%d" % self._volume_raw()],
                    env=_pulse_env(), timeout=5,
                )
        except Exception as exc:  # volume is best-effort
            self._log.debug("volume update failed: %s", exc)

    def _prepare(self, url):
        # Only fetch the source. Decoding is streamed into paplay by play(),
        # so playback starts while ffmpeg is still decoding (saves ~200 ms).
        self._tmpdir = tempfile.mkdtemp(prefix="lva-paplay-")
        source = os.path.join(self._tmpdir, "input")
        if url.startswith("http://") or url.startswith("https://"):
            subprocess.run(
                ["curl", "-fsSL", "--max-time", "20", "-o", source, url],
                check=True, timeout=25,
            )
        else:
            shutil.copyfile(url, source)
        return source

    def _wait(self, proc, decoder, done):
        rc = proc.wait()
        err = ""
        if proc.stderr:
            try:
                err = proc.stderr.read().decode(errors="replace").strip()
            except Exception:
                err = ""
        if rc:
            self._log.warning("paplay exited with status %s: %s", rc, err)
        if decoder and decoder.poll() is None:
            decoder.terminate()
            try:
                decoder.wait(timeout=2)
            except subprocess.TimeoutExpired:
                decoder.kill()
        with self._lock:
            if self._state != PlayerState.IDLE:
                self._state = PlayerState.IDLE
            self._proc = None
            self._decoder = None
        if self._tmpdir:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None
        if done:
            try:
                done()
            except Exception:
                self._log.exception("done_callback failed")

    # -- public interface -------------------------------------------------
    def play(self, url, done_callback=None, stop_first=False):
        started = time.monotonic()
        self.stop()
        self._state = PlayerState.LOADING
        self._done = done_callback
        try:
            source = self._prepare(url)
        except Exception as exc:
            self._log.error("Playback failed: %s", exc)
            self._state = PlayerState.ERROR
            if done_callback:
                done_callback()
            return
        fetched = time.monotonic()
        decoder = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", source, "-f", "s16le",
             "-ar", "48000", "-ac", "2", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        assert decoder.stdout is not None
        cmd = [
            "paplay", "--raw", "--format=s16le", "--rate=48000", "--channels=2",
            "--device=" + _SINK,
            "--stream-name=" + _STREAM_NAME,
            "--volume=%d" % self._paplay_volume(),
            "/dev/stdin",
        ]
        self._log.info("Playing via paplay: %s (fetch %.3fs)", url, fetched - started)
        try:
            self._proc = subprocess.Popen(
                cmd, stdin=decoder.stdout, env=_pulse_env(),
                stderr=subprocess.PIPE,
            )
            decoder.stdout.close()
            self._decoder = decoder
        except Exception as exc:
            self._log.error("Playback failed: %s", exc)
            decoder.kill()
            self._state = PlayerState.ERROR
            if done_callback:
                done_callback()
            return
        self._state = PlayerState.PLAYING
        self._log.info("paplay started %.3fs after request", time.monotonic() - started)
        self._thread = threading.Thread(
            target=self._wait, args=(self._proc, decoder, done_callback), daemon=True
        )
        self._thread.start()

    def stop(self, for_replacement=False):
        with self._lock:
            proc = self._proc
            decoder = self._decoder
            self._state = PlayerState.IDLE
            self._proc = None
            self._decoder = None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        if decoder and decoder.poll() is None:
            decoder.terminate()
            try:
                decoder.wait(timeout=2)
            except subprocess.TimeoutExpired:
                decoder.kill()
        if self._tmpdir:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def pause(self):
        if self._proc and self._proc.poll() is None:
            self._proc.send_signal(signal.SIGSTOP)
            self._state = PlayerState.PAUSED

    def resume(self):
        if self._proc and self._proc.poll() is None:
            self._proc.send_signal(signal.SIGCONT)
            self._state = PlayerState.PLAYING

    def state(self):
        return self._state

    def set_volume(self, volume):
        self._volume = float(volume)
        self._apply_volume()

    def duck(self, factor):
        self._duck_factor = float(factor)
        self._apply_volume()

    def unduck(self):
        self._duck_factor = 1.0
        self._apply_volume()
