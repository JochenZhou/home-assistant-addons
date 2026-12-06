ARG BUILD_FROM=ghcr.io/home-assistant/amd64-base-debian:bookworm
FROM ${BUILD_FROM}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      python3 \
      python3-pip \
      ca-certificates \
      tzdata \
 && rm -rf /var/lib/apt/lists/*

# The satellite package provides the Wyoming protocol server and wake/TTS event handling.
RUN pip3 install --no-cache-dir --break-system-packages \
      wyoming-satellite==1.0.0 \
      wyoming==1.4.1 \
      zeroconf==0.88.0 \
      pyring-buffer==1.0.0

COPY rootfs /

# wyoming-satellite 1.0.0 stays in streaming mode after an STT Error event,
# which silently drops mic audio and prevents further wake detections.
RUN python3 /opt/patch_wyoming_satellite.py \
 && chmod +x /usr/local/bin/tcp-mic.py /usr/local/bin/tcp-play.py /usr/local/bin/led-state.py \
 && chmod +x /etc/services.d/wyoming/run
