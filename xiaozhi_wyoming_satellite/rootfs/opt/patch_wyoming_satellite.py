#!/usr/bin/env python3
"""Patch wyoming-satellite 1.0.0 so an STT error re-arms the wake word.

Upstream WakeStreamingSatellite.event_from_server only stops streaming and
sends a new Detect event for RunSatellite/Transcript.  When HA answers with
an Error event (e.g. stt-no-text-recognized), is_streaming stays True, mic
chunks keep going to the closed HA writer and nothing reaches openWakeWord:
the satellite can never wake again until restarted.
"""
from pathlib import Path
import inspect
import wyoming_satellite

path = Path(inspect.getfile(wyoming_satellite)).parent / "satellite.py"
src = path.read_text()

old = "if RunSatellite.is_type(event.type) or Transcript.is_type(event.type):"
new = """if (
            RunSatellite.is_type(event.type)
            or Transcript.is_type(event.type)
            or Error.is_type(event.type)
        ):"""

if old in src:
    path.write_text(src.replace(old, new, 1))
    print("patched wyoming_satellite.satellite for Error events")
elif new in src:
    print("wyoming_satellite.satellite already patched")
else:
    raise SystemExit("ERROR: satellite.py anchor not found")
