#!/bin/bash
# Banc de vitesse avec l'image prête : rien à installer. Résultats sur :8000/$TOKEN/
W=/workspace/www/$TOKEN; mkdir -p $W /workspace/in; cd /opt/sv
log(){ echo "$(date +%T) $*" >> $W/log.txt; }
echo setup > $W/status; (cd /workspace/www && python -m http.server 8000 >/dev/null 2>&1 &)
log start; curl -sfL -o /workspace/in/test.mp4 "$VIDEO_URL"; log "video ok"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> $W/log.txt
echo running > $W/status
B="--cuda_device 0 --resolution 1080 --max_resolution 1920 --temporal_overlap 3 --video_backend ffmpeg"
run(){ n=$1; shift; t=$(date +%s); python inference_cli.py /workspace/in/test.mp4 --output /workspace/o$n/ $B "$@" > $W/v$n.log 2>&1; log "V$n ($*) : $(( $(date +%s)-t )) s"; cp /workspace/o$n/*.mp4 $W/v$n.mp4 2>/dev/null; }
run 1 --vae_encode_tiled --vae_decode_tiled --batch_size 21
run 2 --batch_size 21
run 3 --batch_size 45
run 4 --vae_decode_tiled --batch_size 45
echo done > $W/status; sleep infinity
