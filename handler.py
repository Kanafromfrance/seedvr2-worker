"""Mode serverless Runpod : 1 job = 1 vidéo. input = {url, upload_url, args?} -> envoie le 1080P en PUT sur upload_url."""
import os, subprocess, time, urllib.request
import runpod

DEFAULT = ("--cuda_device 0 --resolution 1080 --max_resolution 1920 --temporal_overlap 3 --video_backend ffmpeg "
           "--vae_encode_tiled --vae_decode_tiled --batch_size 21")


def handler(job):
    inp = job["input"]
    t0 = time.time()
    d = f"/tmp/j{job['id']}"
    os.makedirs(d + "/out", exist_ok=True)
    src = d + "/in.mp4"
    urllib.request.urlretrieve(inp["url"], src)
    if inp.get("mode", "esrgan") == "esrgan":   # Paul 04/12 : Real-ESRGAN retenu (rapide, quelques centimes)
        r = subprocess.run(["python", "/opt/esrgan.py", src, d + "/out/out.mp4"], capture_output=True, text=True)
    else:
        args = (inp.get("args") or DEFAULT).split()
        r = subprocess.run(["python", "inference_cli.py", src, "--output", d + "/out/"] + args, cwd="/opt/sv",
                           capture_output=True, text=True)
    outs = [f for f in os.listdir(d + "/out") if f.endswith(".mp4")]
    if not outs:
        return {"error": (r.stdout + r.stderr)[-1500:]}
    out = os.path.join(d, "out", outs[0])
    req = urllib.request.Request(inp["upload_url"], data=open(out, "rb").read(), method="PUT",
                                 headers={"Content-Type": "video/mp4"})
    urllib.request.urlopen(req, timeout=600).read()
    return {"ok": True, "seconds": round(time.time() - t0, 1), "bytes": os.path.getsize(out)}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
