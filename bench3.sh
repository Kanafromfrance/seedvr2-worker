#!/bin/bash
W=/workspace/www/$TOKEN; mkdir -p $W /workspace/in; cd /opt/sv
log(){ echo "$(date +%T) $*" >> $W/log.txt; }
echo setup > $W/status; (cd /workspace/www && python -m http.server 8000 >/dev/null 2>&1 &)
log start; curl -sfL -o /workspace/in/test.mp4 "$VIDEO_URL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> $W/log.txt
(pip install -q spandrel >/dev/null 2>&1; curl -sfL -o /workspace/rg.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth) &
echo running > $W/status
B="--cuda_device 0 --max_resolution 1920 --temporal_overlap 3 --video_backend ffmpeg --vae_encode_tiled --vae_decode_tiled"
run(){ n=$1; shift; t=$(date +%s); python inference_cli.py /workspace/in/test.mp4 --output /workspace/o$n/ $B "$@" > $W/v$n.log 2>&1; log "V$n ($*) : $(( $(date +%s)-t )) s"; cp /workspace/o$n/*.mp4 $W/v$n.mp4 2>/dev/null; }
run 1 --resolution 1080 --batch_size 21
run 2 --resolution 1080 --batch_size 21 --tensor_offload_device none --color_correction none
run 3 --resolution 720 --batch_size 21 --tensor_offload_device none --color_correction none
wait
cat > /workspace/rg.py <<'PY'
import subprocess, torch, numpy as np, spandrel
m = spandrel.ModelLoader().load_from_file("/workspace/rg.pth").model.cuda().half().eval()
src = "/workspace/in/test.mp4"
W, H, fps = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,r_frame_rate","-of","csv=p=0",src]).decode().strip().split(",")
W, H = int(W), int(H)
dec = subprocess.Popen(["ffmpeg","-v","error","-i",src,"-f","rawvideo","-pix_fmt","rgb24","-"], stdout=subprocess.PIPE)
enc = subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W*4}x{H*4}","-r",fps,"-i","-","-vf","scale=1080:1920:flags=lanczos","-c:v","libx264","-preset","fast","-crf","17","-pix_fmt","yuv420p","/workspace/v4.mp4"], stdin=subprocess.PIPE)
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
t=$(date +%s); python /workspace/rg.py > $W/v4.log 2>&1; log "V4 realesrgan : $(( $(date +%s)-t )) s"; cp /workspace/v4.mp4 $W/v4.mp4
echo done > $W/status; sleep infinity
