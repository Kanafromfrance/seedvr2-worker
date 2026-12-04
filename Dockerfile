# Image SeedVR2 prête à l'emploi pour le cockpit (upscale 1080P) : rien à installer ni télécharger au démarrage.
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update -qq && apt-get install -y -qq ffmpeg && rm -rf /var/lib/apt/lists/*
ARG SV_COMMIT=f7362118d67db1045f4374428a0f5c814c7d0b7a
RUN git clone https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler /opt/sv && cd /opt/sv && git checkout $SV_COMMIT \
 && grep -viE '^(torch|torchvision)([<>=].*)?$' requirements.txt > /tmp/req.txt \
 && pip install --no-cache-dir -q -r /tmp/req.txt runpod requests spandrel \
 && python -c "import torch; print(torch.__version__)"
# modèles copiés dans l'image (le CLI les cherche dans ./models/SEEDVR2)
COPY models/ /opt/sv/models/SEEDVR2/
RUN curl -sfL -o /opt/rg.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth && test -s /opt/rg.pth
COPY run_pod.sh handler.py esrgan.py /opt/
RUN chmod +x /opt/run_pod.sh
WORKDIR /opt/sv
CMD ["/opt/run_pod.sh"]
