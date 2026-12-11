"""
RunPod serverless worker: DaSiWa WAN 2.2 I2V 14B Lightspeed (Distilled FP8
v10 "BoundBite", High+Low pair) via ComfyUI core nodes only.

Drop-in replacement for the old wan-worker repo contents (broken TI2V-5B
diffusers worker), so the existing endpoint and the app's Wan tab keep
working with the same JSON contract:
  Input (job["input"]):
    prompt          str, required
    image_base64    str, optional - start frame; I2V when given, T2V when absent
    negative_prompt str, optional (inert at CFG 1, still encoded)
    width           int, optional - default 832 (rounded to a multiple of 16)
    height          int, optional - default 480 (rounded to a multiple of 16)
    num_frames      int, optional - default 81 (rounded to 4k+1)
    frame_rate/fps  float, optional - default 16 (values >16 are converted
                    to 16fps keeping the same duration, e.g. 121@24 -> 81@16)
    num_inference_steps int, optional - clamped to 2..8, default 4
                    (distilled model; the app's old 30-step default is clamped)
    guidance_scale  float, optional - IGNORED, CFG is forced to 1.0
                    (author: CFG > 1 disables the distillation)
    seed            int, optional - default random
  Output:
    {"video_base64": str, "width": int, "height": int, "fps": 16,
     "num_frames": int, "seed": int,
     "model": "darksidewalker/DaSiWa-WAN2.2-I2V v10 FP8",
     "has_audio": false, "mode": "wan-i2v" | "wan-t2v"}

Models (see download_models.sh):
  - Baked into the image (~7GB): umt5_xxl_fp8_e4m3fn_scaled text encoder,
    6.74GB, and wan_2.1_vae, 0.25GB (both public, Comfy-Org/Wan-2.2;
    A14B uses the Wan 2.1 VAE).
  - Downloaded at worker init (~29GB): DaSiWa Distilled FP8 v10 High +
    Low, 14.53GB each. The creator's HF repo is gated, so the endpoint
    needs an HF_TOKEN env var from an account that agreed to the repo
    terms; without it (or on 401) init fails with a clear log message.
    Files already on disk are skipped, so warm workers don't re-download.
Workflow: UNETLoader x2 -> ModelSamplingSD3 (shift 5) -> WanImageToVideo
-> KSamplerAdvanced high (steps 0..N/2, add_noise enable,
return_with_leftover_noise enable) -> KSamplerAdvanced low (steps N/2..N,
add_noise disable, return_with_leftover_noise disable) -> VAEDecodeTiled
-> CreateVideo -> SaveVideo. Sampler euler, scheduler linear_quadratic,
CFG 1.0 (author's recommended distilled settings).
Recommended GPU: 24GB band. ComfyUI offloads the idle expert/encoder to
CPU RAM; only one 14.5GB FP8 UNet is resident at a time.
Silent output (Wan has no audio).
"""

import base64
import glob
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

import runpod

COMFYUI_DIR = "/comfyui"
COMFYUI_URL = "http://127.0.0.1:8188"
INPUT_DIR = os.path.join(COMFYUI_DIR, "input")
OUTPUT_DIR = os.path.join(COMFYUI_DIR, "output")

HIGH_NAME = "DasiwaWAN22I2V14BLightspeed_boundbiteHighV10.safetensors"
LOW_NAME = "DasiwaWAN22I2V14BLightspeed_boundbiteLowV10.safetensors"
ENCODER_NAME = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE_NAME = "wan_2.1_vae.safetensors"
MODEL_LABEL = "darksidewalker/DaSiWa-WAN2.2-I2V v10 FP8"

DEFAULT_WIDTH = 832
DEFAULT_HEIGHT = 480
DEFAULT_FRAMES = 81
DEFAULT_FPS = 16.0
DEFAULT_STEPS = 4
CFG = 1.0
SHIFT = 5.0
DEFAULT_NEGATIVE = ""
JOB_TIMEOUT_SEC = 1200


def log(*args):
    print(*args, flush=True)


# ------------------------------------------------------------------- init

def download_models():
    # Public encoder/VAE are baked into the image; only the gated DaSiWa
    # pair is fetched here, using the HF_TOKEN endpoint env var.
    diffusion_dir = os.path.join(COMFYUI_DIR, "models", "diffusion_models")
    missing = []
    for name in (HIGH_NAME, LOW_NAME):
        path = os.path.join(diffusion_dir, name)
        if not (os.path.exists(path) and os.path.getsize(path) > 0):
            missing.append(name)
    if not missing:
        log("DaSiWa models already present, skipping download.")
        return
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            "HF_TOKEN env var is not set. The DaSiWa model repo "
            "(darksidewalker/DaSiWa-WAN2.2-I2V) is gated; set HF_TOKEN in "
            "the endpoint environment variables to a token from an account "
            "that agreed to the repo terms.")
    log(f"Downloading gated DaSiWa models {missing} (~29GB) ...")
    try:
        subprocess.run(["/bin/bash", "/download_models.sh", "gated"],
                       check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "DaSiWa model download failed (see log above; HTTP 401 means "
            "HF_TOKEN is invalid or its account has not agreed to the "
            "gated repo terms).") from e
    log("Models ready.")


def start_comfyui():
    proc = subprocess.Popen(
        [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188",
         "--disable-auto-launch"],
        cwd=COMFYUI_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def _pump():
        for line in proc.stdout:
            print("[comfyui]", line.rstrip(), flush=True)

    threading.Thread(target=_pump, daemon=True).start()

    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(COMFYUI_URL + "/system_stats", timeout=5) as r:
                if r.status == 200:
                    log("ComfyUI is ready.")
                    return proc
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("ComfyUI did not become ready within 600s")


# ------------------------------------------------------------------- helpers

def save_input_image(b64, name):
    raw = base64.b64decode(b64)
    path = os.path.join(INPUT_DIR, name)
    with open(path, "wb") as f:
        f.write(raw)
    return name


def build_workflow(prompt_text, negative_text, image_name,
                   width, height, num_frames, fps, steps, seed):
    split = steps // 2
    wf = {}
    # Files are already FP8-scaled; weight_dtype "default" avoids a re-cast.
    wf["1"] = {"class_type": "UNETLoader",
               "inputs": {"unet_name": HIGH_NAME, "weight_dtype": "default"}}
    wf["2"] = {"class_type": "UNETLoader",
               "inputs": {"unet_name": LOW_NAME, "weight_dtype": "default"}}
    wf["3"] = {"class_type": "ModelSamplingSD3",
               "inputs": {"model": ["1", 0], "shift": SHIFT}}
    wf["4"] = {"class_type": "ModelSamplingSD3",
               "inputs": {"model": ["2", 0], "shift": SHIFT}}
    wf["5"] = {"class_type": "CLIPLoader",
               "inputs": {"clip_name": ENCODER_NAME, "type": "wan",
                          "device": "default"}}
    wf["6"] = {"class_type": "VAELoader",
               "inputs": {"vae_name": VAE_NAME}}
    wf["7"] = {"class_type": "CLIPTextEncode",
               "inputs": {"clip": ["5", 0], "text": prompt_text}}
    wf["8"] = {"class_type": "CLIPTextEncode",
               "inputs": {"clip": ["5", 0], "text": negative_text}}
    i2v_inputs = {"positive": ["7", 0], "negative": ["8", 0],
                  "vae": ["6", 0], "width": width, "height": height,
                  "length": num_frames, "batch_size": 1}
    if image_name:
        wf["9"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
        # WanImageToVideo center-crops/upscales start_image itself.
        i2v_inputs["start_image"] = ["9", 0]
    wf["10"] = {"class_type": "WanImageToVideo", "inputs": i2v_inputs}
    wf["11"] = {"class_type": "KSamplerAdvanced",
                "inputs": {"model": ["3", 0], "add_noise": "enable",
                           "noise_seed": seed, "steps": steps, "cfg": CFG,
                           "sampler_name": "euler",
                           "scheduler": "linear_quadratic",
                           "positive": ["10", 0], "negative": ["10", 1],
                           "latent_image": ["10", 2],
                           "start_at_step": 0, "end_at_step": split,
                           "return_with_leftover_noise": "enable"}}
    wf["12"] = {"class_type": "KSamplerAdvanced",
                "inputs": {"model": ["4", 0], "add_noise": "disable",
                           "noise_seed": seed, "steps": steps, "cfg": CFG,
                           "sampler_name": "euler",
                           "scheduler": "linear_quadratic",
                           "positive": ["10", 0], "negative": ["10", 1],
                           "latent_image": ["11", 0],
                           "start_at_step": split, "end_at_step": steps,
                           "return_with_leftover_noise": "disable"}}
    # Tiled decode keeps peak VRAM down on 24GB at portrait sizes.
    wf["13"] = {"class_type": "VAEDecodeTiled",
                "inputs": {"samples": ["12", 0], "vae": ["6", 0],
                           "tile_size": 512, "overlap": 64,
                           "temporal_size": 64, "temporal_overlap": 8}}
    wf["14"] = {"class_type": "CreateVideo",
                "inputs": {"images": ["13", 0], "fps": float(fps)}}
    wf["15"] = {"class_type": "SaveVideo",
                "inputs": {"video": ["14", 0], "filename_prefix": "dasiwa",
                           "format": "mp4", "codec": "h264"}}
    return wf


def run_workflow(workflow):
    started = time.time()
    client_id = uuid.uuid4().hex
    payload = json.dumps({"prompt": workflow, "client_id": client_id}).encode()
    req = urllib.request.Request(COMFYUI_URL + "/prompt", data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.loads(r.read())
    except urllib.error.HTTPError as e:
        # ComfyUI's 400 body names the failing node/input; keep it visible
        # instead of surfacing a bare "Bad Request".
        body = e.read().decode("utf-8", "replace")[:2000]
        raise RuntimeError(f"ComfyUI /prompt HTTP {e.code}: {body}")
    if resp.get("node_errors"):
        raise RuntimeError(f"Workflow validation errors: {resp['node_errors']}")
    prompt_id = resp["prompt_id"]
    log(f"Queued ComfyUI prompt {prompt_id}")

    deadline = time.time() + JOB_TIMEOUT_SEC
    while time.time() < deadline:
        time.sleep(2)
        with urllib.request.urlopen(
                COMFYUI_URL + f"/history/{prompt_id}", timeout=30) as r:
            history = json.loads(r.read())
        if prompt_id not in history:
            continue
        entry = history[prompt_id]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            msgs = [m for m in status.get("messages", [])
                    if m and m[0] == "execution_error"]
            raise RuntimeError(f"ComfyUI execution error: {msgs}")
        if status.get("completed"):
            # SaveVideo's history format varies by version; scanning the
            # output dir for the newest mp4 with our prefix is robust.
            files = glob.glob(os.path.join(OUTPUT_DIR, "**", "dasiwa*.mp4"),
                              recursive=True)
            files = [f for f in files if os.path.getmtime(f) >= started - 5]
            if not files:
                raise RuntimeError("Workflow completed but produced no video file")
            newest = max(files, key=os.path.getmtime)
            with open(newest, "rb") as f:
                return f.read()
    raise RuntimeError(f"Workflow timed out after {JOB_TIMEOUT_SEC}s")


# ------------------------------------------------------------------- handler

def handler(job):
    job_input = job.get("input", {}) or {}

    prompt = (job_input.get("prompt") or "").strip()
    if not prompt:
        return {"error": "prompt is required"}
    negative = job_input.get("negative_prompt") or DEFAULT_NEGATIVE
    image_b64 = job_input.get("image_base64")

    width = int(job_input.get("width", DEFAULT_WIDTH))
    height = int(job_input.get("height", DEFAULT_HEIGHT))
    width = max(16, (width // 16) * 16)
    height = max(16, (height // 16) * 16)
    num_frames = int(job_input.get("num_frames", DEFAULT_FRAMES))
    fps = float(job_input.get("frame_rate", job_input.get("fps", DEFAULT_FPS)))
    if fps > DEFAULT_FPS:
        # App may still send LTX-style 121 frames @24fps; keep the duration,
        # generate at Wan's native 16fps (121@24 -> 81@16, both ~5s).
        num_frames = int(round(num_frames / fps * DEFAULT_FPS))
        fps = DEFAULT_FPS
    num_frames = ((max(5, num_frames) - 1) // 4) * 4 + 1
    # Distilled model: 4 steps recommended, up to ~8 usable. Clamp so the
    # app's old 30-step default cannot ruin a generation.
    steps = int(job_input.get("num_inference_steps", DEFAULT_STEPS))
    steps = max(2, min(8, steps))
    if steps % 2:
        steps += 1
    seed_in = job_input.get("seed", -1)
    if seed_in is None or int(seed_in) < 0:
        seed = random.randint(0, 2**31 - 1)
    else:
        seed = int(seed_in)

    job_tag = uuid.uuid4().hex[:8]
    image_name = None
    try:
        if image_b64:
            image_name = save_input_image(image_b64, f"{job_tag}_start.png")
        workflow = build_workflow(prompt, negative, image_name,
                                  width, height, num_frames, fps,
                                  steps, seed)
        video_bytes = run_workflow(workflow)
    finally:
        if image_name:
            try:
                os.remove(os.path.join(INPUT_DIR, image_name))
            except OSError:
                pass

    return {
        "video_base64": base64.b64encode(video_bytes).decode(),
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": num_frames,
        "seed": seed,
        "model": MODEL_LABEL,
        "has_audio": False,
        "mode": "wan-i2v" if image_name else "wan-t2v",
    }


download_models()
start_comfyui()
print("Model loaded.", flush=True)
runpod.serverless.start({"handler": handler})
