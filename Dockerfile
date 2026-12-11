FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

WORKDIR /

RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget curl ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Current torch stack, pinned as one matching set (torch/torchvision/torchaudio).
RUN pip install --no-cache-dir \
    torch==2.10.0+cu128 torchvision==0.25.0+cu128 torchaudio==2.10.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128

# ComfyUI pinned (Wan2.2 nodes are in core: WanImageToVideo,
# ModelSamplingSD3, CreateVideo / SaveVideo).
ARG COMFYUI_VERSION=v0.46.0
RUN git clone https://github.com/Comfy-Org/ComfyUI.git /comfyui \
    && cd /comfyui && git checkout ${COMFYUI_VERSION} \
    && pip install --no-cache-dir -r /comfyui/requirements.txt

COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt

# Bake only the public models (~7GB: umt5 encoder + wan_2.1_vae) into the
# image. The DaSiWa High+Low pair (~29GB) lives in a gated HF repo, so it
# is downloaded at worker init using the HF_TOKEN endpoint env var instead
# of baking a token (or the gated files) into the image.
COPY download_models.sh /download_models.sh
RUN chmod +x /download_models.sh && /bin/bash /download_models.sh public

COPY handler.py /handler.py

CMD ["python", "-u", "/handler.py"]
