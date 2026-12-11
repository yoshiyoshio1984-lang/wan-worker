#!/bin/bash
# Downloads model files for the DaSiWa WAN 2.2 I2V 14B Lightspeed
# (Distilled FP8 v10) workflow. Idempotent: existing files are skipped.
#
# Usage:
#   download_models.sh public   Build time: bake only the public files
#                               (umt5 encoder 6.74GB + wan_2.1_vae 0.25GB).
#   download_models.sh gated    Worker init: download the gated DaSiWa
#                               High+Low pair (~29GB total) using the
#                               HF_TOKEN env var. The creator's HF repo is
#                               gated, so the token must belong to an
#                               account that agreed to the repo terms.
#                               The token is only sent as an Authorization
#                               header; it is never baked into the image.
set -e

MODE="${1:-public}"
M=/comfyui/models
mkdir -p "$M/diffusion_models" "$M/text_encoders" "$M/vae"

dl_public() {
  # $1 = url, $2 = destination
  if [ -s "$2" ]; then
    echo "Already present: $2"
    return
  fi
  echo "Downloading $2"
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

dl_gated() {
  # $1 = url, $2 = destination
  if [ -s "$2" ]; then
    echo "Already present: $2"
    return
  fi
  if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN env var is not set. The DaSiWa model repo" \
         "(darksidewalker/DaSiWa-WAN2.2-I2V) is gated; set HF_TOKEN in" \
         "the endpoint environment variables to a token from an account" \
         "that agreed to the repo terms." >&2
    exit 1
  fi
  echo "Downloading $2"
  if ! curl -fL --retry 3 -H "Authorization: Bearer $HF_TOKEN" \
       -o "$2.part" "$1"; then
    rm -f "$2.part"
    echo "ERROR: DaSiWa download failed (see curl error above; HTTP 401" \
         "means HF_TOKEN is invalid or its account has not agreed to" \
         "the gated repo terms at" \
         "https://huggingface.co/darksidewalker/DaSiWa-WAN2.2-I2V)." >&2
    exit 1
  fi
  mv "$2.part" "$2"
}

case "$MODE" in
  public)
    # UMT5-XXL text encoder, FP8 scaled, 6.74GB (Comfy-Org Wan repackaged)
    dl_public "https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
       "$M/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"

    # Wan 2.1 VAE, 0.25GB (Wan2.2 A14B uses the 2.1 VAE, not wan2.2_vae)
    dl_public "https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan_2.1_vae.safetensors" \
       "$M/vae/wan_2.1_vae.safetensors"
    ;;
  gated)
    # DaSiWa Distilled FP8 v10 "BoundBite" High, 14.53GB
    # Creator's official HF repo (private personal use; do not re-host).
    dl_gated "https://huggingface.co/darksidewalker/DaSiWa-WAN2.2-I2V/resolve/main/Distilled/FP8/v10/DasiwaWAN22I2V14BLightspeed_boundbiteHighV10.safetensors" \
       "$M/diffusion_models/DasiwaWAN22I2V14BLightspeed_boundbiteHighV10.safetensors"

    # DaSiWa Distilled FP8 v10 "BoundBite" Low, 14.53GB
    dl_gated "https://huggingface.co/darksidewalker/DaSiWa-WAN2.2-I2V/resolve/main/Distilled/FP8/v10/DasiwaWAN22I2V14BLightspeed_boundbiteLowV10.safetensors" \
       "$M/diffusion_models/DasiwaWAN22I2V14BLightspeed_boundbiteLowV10.safetensors"
    ;;
  *)
    echo "ERROR: unknown mode '$MODE' (expected 'public' or 'gated')" >&2
    exit 1
    ;;
esac

echo "Models ready ($MODE)."
