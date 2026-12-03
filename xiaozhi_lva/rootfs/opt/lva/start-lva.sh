#!/bin/sh
# Start Linux Voice Assistant on a plain Debian host (no container).
# Wires the Xiaozhi speaker's TCP audio into PulseAudio pipes.
#
# Order matters: PulseAudio creates the FIFOs itself (module-pipe-*),
# so the bridges must start after the socket exists.
set -e

BASE=${BASE:-/opt/lva}
RUN=${RUN:-/run/lva}
LOG=${LOG:-$BASE/logs}
SPEAKER_HOST=${SPEAKER_HOST:-192.168.101.254}

mkdir -p "$RUN" "$LOG"
rm -f "$RUN/mic.pipe" "$RUN/spk.pipe" "$RUN/pulse.sock"
chown pulse:pulse "$RUN" 2>/dev/null || true
chmod 777 "$RUN"

pkill -f 'mic_bridge[.]py' 2>/dev/null || true
pkill -f 'spk_bridge[.]py' 2>/dev/null || true
pkill -f 'linux_voice_assistan[t]' 2>/dev/null || true
pkill -x pulseaudio 2>/dev/null || true
sleep 1

setsid nohup pulseaudio --system \
    --disallow-exit --exit-idle-time=-1 --disallow-module-loading=0 \
    --use-pid-file=no -n \
    --resample-method=speex-float-10 \
    --load="module-native-protocol-unix auth-anonymous=1 socket=$RUN/pulse.sock" \
    --load="module-pipe-source source_name=xiaozhi_in file=$RUN/mic.pipe format=s16le rate=16000 channels=1" \
    --load="module-pipe-sink sink_name=xiaozhi_out file=$RUN/spk.pipe format=s16le rate=48000 channels=2" \
    >>"$LOG/pulse.log" 2>&1 &

i=0
while [ $i -lt 50 ]; do
    [ -S "$RUN/pulse.sock" ] && [ -p "$RUN/mic.pipe" ] && [ -p "$RUN/spk.pipe" ] && break
    i=$((i + 1))
    sleep 0.2
done

if [ ! -S "$RUN/pulse.sock" ]; then
    echo "pulse.sock not created, see $LOG/pulse.log" >&2
    tail -20 "$LOG/pulse.log" >&2
    exit 1
fi

chmod 666 "$RUN/mic.pipe" "$RUN/spk.pipe" 2>/dev/null || true

SPEAKER_HOST=$SPEAKER_HOST setsid nohup "$BASE/venv/bin/python" "$BASE/mic_bridge.py" >>"$LOG/mic.log" 2>&1 &
SPEAKER_HOST=$SPEAKER_HOST setsid nohup "$BASE/venv/bin/python" "$BASE/spk_bridge.py" >>"$LOG/spk.log" 2>&1 &

sleep 1

export PULSE_SERVER="unix:$RUN/pulse.sock"
exec "$BASE/venv/bin/python" -m linux_voice_assistant "$@"
