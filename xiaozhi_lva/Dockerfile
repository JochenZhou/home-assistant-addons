ARG BUILD_FROM=ghcr.io/home-assistant/amd64-base-debian:bookworm
FROM ${BUILD_FROM}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    LVA_VERSION=1.0.0 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    SPEAKER_HOST=192.168.101.254

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        python3 \
        python3-venv \
        python3-pip \
        pulseaudio \
        pulseaudio-utils \
        libpulse0 \
        libasound2 \
        libmpv2 \
        ffmpeg \
        curl \
        ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Linux Voice Assistant is not published on PyPI - install from source.
# gh-proxy is used because the tarball is fetched from GitHub during build.
ARG LVA_TARBALL=https://gh-proxy.com/https://github.com/OHF-Voice/linux-voice-assistant/archive/refs/heads/main.tar.gz

RUN mkdir -p /opt/lva \
 && curl -fsSL --retry 3 "$LVA_TARBALL" -o /tmp/lva.tar.gz \
 && tar xzf /tmp/lva.tar.gz -C /tmp \
 && mv /tmp/linux-voice-assistant-* /opt/lva/src \
 && python3 -m venv /opt/lva/venv \
 && SETUPTOOLS_SCM_PRETEND_VERSION=${LVA_VERSION} \
        /opt/lva/venv/bin/pip install --no-cache-dir -i "${PIP_INDEX_URL}" /opt/lva/src \
 && SITE=$(/opt/lva/venv/bin/python -c 'import site; print(site.getsitepackages()[0])') \
 && cp -a /opt/lva/src/wakewords/. "${SITE}/wakewords/" \
 && cp -a /opt/lva/src/sounds/. "${SITE}/sounds/" \
 && rm -rf /tmp/lva.tar.gz /tmp/linux-voice-assistant-*

# Re-encode the built-in sounds for this speaker: 48 kHz stereo, -6 dB peak
# (the analog stage clips near full scale) and 10 ms fades so nothing clicks.
# No head padding: LVA only starts listening after the file ends, so a silent
# lead-in is heard as lag.  Do not add a tail pad: the source cue already
# contains a natural 257 ms ending, and extra padding delays the listening phase.
RUN SITE=$(/opt/lva/venv/bin/python -c 'import site; print(site.getsitepackages()[0])') \
 && cd "${SITE}/sounds" \
 && for f in *.flac *.wav; do \
        [ -e "$f" ] || continue; \
        ffmpeg -y -v error -i "$f" \
            -af "volume=-6dB,afade=t=in:st=0:d=0.01,areverse,afade=t=in:st=0:d=0.01,areverse" \
            -ar 48000 -ac 2 -c:a flac "${f%.*}.tmp.flac" \
        && mv "${f%.*}.tmp.flac" "${f%.*}.flac"; \
    done

# 0.8 s of mpv audio buffer is too tight for this PulseAudio setup: the sink
# underruns mid-sentence and the listener hears a word split in two.
RUN sed -i 's/^_AUDIO_BUFFER_SECS = 0.8/_AUDIO_BUFFER_SECS = 2.0/' \
        /opt/lva/venv/lib/python3.11/site-packages/linux_voice_assistant/player/libmpv.py

# Fail fast when a TTS URL stalls (default is 60s) and keep ytdl_hook out of the way.
RUN mkdir -p /root/.config/mpv \
 && printf '%s\n' \
        'network-timeout=15' \
        'ytdl=no' \
        'audio-display=no' \
        'audio-samplerate=48000' \
        'audio-channels=stereo' \
        'audio-format=s16' \
        'audio-resample-filter-size=64' \
        > /root/.config/mpv/mpv.conf

COPY rootfs /

# libmpv was measured to stutter on this setup while paplay with identical
# PCM was smooth. Replace the player backend at image build time.
COPY rootfs/opt/lva/paplay_player.py \
        /opt/lva/venv/lib/python3.11/site-packages/linux_voice_assistant/player/libmpv.py

RUN chmod +x /opt/lva/start-lva.sh /opt/lva/mic_bridge.py /opt/lva/spk_bridge.py \
 && chmod +x /opt/lva/led_events.py /etc/services.d/lva/run /etc/services.d/led-events/run
