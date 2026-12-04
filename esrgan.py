"""Upscale léger Real-ESRGAN (realesr-general-x4v3) : 480P -> x4 -> 1080x1920 (lanczos). Usage : esrgan.py in.mp4 out.mp4"""
import subprocess, sys
import numpy as np, torch, spandrel
src, dst = sys.argv[1], sys.argv[2]
m = spandrel.ModelLoader().load_from_file("/opt/rg.pth").model.cuda().half().eval()
W, H, fps = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                     "stream=width,height,r_frame_rate", "-of", "csv=p=0", src]).decode().strip().split(",")[:3]
W, H = int(W), int(H)
tw, th = (1080, 1920) if H >= W else (1920, 1080)
dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W*4}x{H*4}", "-r", fps,
                        "-i", "-", "-i", src, "-map", "0:v", "-map", "1:a?", "-vf", f"scale={tw}:{th}:flags=lanczos",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", dst],
                       stdin=subprocess.PIPE)
n, buf = W * H * 3, []
def flush():
    x = torch.from_numpy(np.stack(buf)).cuda().permute(0, 3, 1, 2).half() / 255
    with torch.no_grad():
        y = m(x)
    enc.stdin.write((y.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy().tobytes())
    buf.clear()
while True:
    b = dec.stdout.read(n)
    if len(b) < n:
        break
    buf.append(np.frombuffer(b, np.uint8).reshape(H, W, 3))
    if len(buf) == 8:
        flush()
if buf:
    flush()
enc.stdin.close()
sys.exit(enc.wait())
