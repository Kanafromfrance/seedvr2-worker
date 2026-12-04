#!/bin/bash
# Banc de vitesse upscale 1080P : 3 variantes sur la même vidéo. Résultats servis sur :8000/$TOKEN/
W=/workspace/www/$TOKEN; mkdir -p $W /workspace/in /workspace/models/SEEDVR2; cd /workspace
log(){ echo "$(date +%T) $*" >> $W/log.txt; }
echo setup > $W/status
(cd /workspace/www && python -m http.server 8000 >/dev/null 2>&1 &)
log start
curl -sfL -o /workspace/in/test.mp4 "$VIDEO_URL"
for f in seedvr2_ema_3b_fp8_e4m3fn.safetensors ema_vae_fp16.safetensors; do curl -sfL -o /workspace/models/SEEDVR2/$f "$MODEL_BASE$f" & done
(apt-get update -qq && apt-get install -y -qq ffmpeg) > /dev/null 2>&1
git clone -q --depth 1 https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler sv
grep -viE '^(torch|torchvision)([<>=].*)?$' sv/requirements.txt > req.txt
pip install -q -r req.txt spandrel > /dev/null 2>&1
curl -sfL -o /workspace/rg.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
wait
nvidia-smi --query-gpu=name,memory.total --format=csv >> $W/log.txt
log "setup ok"
echo running > $W/status
cd /workspace
B="--cuda_device 0 --resolution 1080 --max_resolution 1920 --temporal_overlap 3 --video_backend ffmpeg"
t=$(date +%s); python sv/inference_cli.py in/test.mp4 --output /workspace/o1/ $B --vae_encode_tiled --vae_decode_tiled --batch_size 21 > $W/v1.log 2>&1; log "V1 seedvr2 tuiles : $(( $(date +%s)-t )) s"; cp o1/*.mp4 $W/v1.mp4
t=$(date +%s); python sv/inference_cli.py in/test.mp4 --output /workspace/o2/ $B --batch_size 45 > $W/v2.log 2>&1; log "V2 seedvr2 sans tuiles b45 : $(( $(date +%s)-t )) s"; cp o2/*.mp4 $W/v2.mp4
cat > rg.py <<'PY'
import subprocess, torch, numpy as np, spandrel, sys
m = spandrel.ModelLoader().load_from_file("/workspace/rg.pth").model.cuda().half().eval()
W, H = 480, 854
probe = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,r_frame_rate","-of","csv=p=0","in/test.mp4"]).decode().strip().split(",")
W, H, fps = int(probe[0]), int(probe[1]), probe[2]
dec = subprocess.Popen(["ffmpeg","-v","error","-i","in/test.mp4","-f","rawvideo","-pix_fmt","rgb24","-"], stdout=subprocess.PIPE)
enc = subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W*4}x{H*4}","-r",fps,"-i","-","-vf","scale=1080:1920:flags=lanczos",
                        "-c:v","libx264","-preset","fast","-crf","17","-pix_fmt","yuv420p","/workspace/v3.mp4"], stdin=subprocess.PIPE)
n = W*H*3; buf = []
def flush():
    x = torch.from_numpy(np.stack(buf)).cuda().permute(0,3,1,2).half()/255
    with torch.no_grad(): y = m(x)
    enc.stdin.write((y.clamp(0,1)*255).byte().permute(0,2,3,1).cpu().numpy().tobytes()); buf.clear()
while True:
    b = dec.stdout.read(n)
    if len(b) < n: break
    buf.append(np.frombuffer(b, np.uint8).reshape(H, W, 3))
    if len(buf) == 8: flush()
if buf: flush()
enc.stdin.close(); enc.wait()
PY
t=$(date +%s); python rg.py > $W/v3.log 2>&1; log "V3 realesrgan general x4v3 : $(( $(date +%s)-t )) s"; cp /workspace/v3.mp4 $W/v3.mp4
echo done > $W/status
sleep infinity
