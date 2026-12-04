#!/bin/bash
# Mode « pod » : même protocole que l'ancien script (TOKEN, INPUTS, statut + journal servis sur le port 8000).
W=/workspace/www/$TOKEN; mkdir -p $W /workspace/in /workspace/out; cd /opt/sv
log(){ echo "$(date +%T) $*" >> $W/log.txt; }
echo setup > $W/status
(cd /workspace/www && python -m http.server 8000 >/dev/null 2>&1 &)
log start
python - <<'PY'
import json, os, urllib.request
for it in json.loads(os.environ["INPUTS"]):
    urllib.request.urlretrieve(it["url"], "/workspace/in/" + it["name"])
PY
log "inputs ok: $(ls /workspace/in | wc -l)"
nvidia-smi --query-gpu=name,memory.total --format=csv >> $W/log.txt 2>&1
if ! python -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)"; then
  log "ERREUR: pas de GPU CUDA"; echo error > $W/status; sleep infinity
fi
log "install ok"
echo running > $W/status
COMMON=${SV_ARGS:-"--cuda_device 0 --output /workspace/out/ --resolution 1080 --max_resolution 1920 --temporal_overlap 3 --video_backend ffmpeg --vae_encode_tiled --vae_decode_tiled"}
python inference_cli.py /workspace/in/ $COMMON ${SV_BATCH:-"--batch_size 21 --cache_dit --cache_vae"} > $W/infer.log 2>&1
log "inference exit $?"
for f in /workspace/in/*.mp4; do
  b=$(basename "$f" .mp4); ls /workspace/out/ | grep -q "^$b" && continue
  log "2e passe $b"
  python inference_cli.py "$f" $COMMON --batch_size 9 --blocks_to_swap 16 >> $W/infer.log 2>&1
done
for f in /workspace/out/*; do cp "$f" $W/; done
ls $W | grep -c mp4 | xargs -I{} log "sorties: {}"
for f in /workspace/out/*; do log "Output saved $(basename $f)"; done
echo done > $W/status
sleep infinity
