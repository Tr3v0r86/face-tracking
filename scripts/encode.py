"""
Face-stabilized photo sequence pipeline — Phase 2.
Reads aligned frames from aligned/, encodes crossfade mp4 via ffmpeg/libx264.
Output is IG-compatible (1080x1920, yuv420p, faststart).
"""
import cv2
import os
import subprocess
import numpy as np
from pathlib import Path

WORKSPACE = Path(os.environ.get("WORKSPACE", Path(__file__).parent.parent))
ALIGNED = WORKSPACE / "aligned"
OUTPUT_MP4 = WORKSPACE / "output.mp4"

OUT_W, OUT_H = 1080, 1920
FPS = 30
SOLO_FRAMES = 4   # frames each photo holds alone (~0.13s)
FADE_FRAMES = 4   # blended frames between neighbors (~0.13s)
BOOKEND_FRAMES = 18  # extra solo on first + last (~0.6s each)


def main():
    paths = sorted(ALIGNED.glob("*.jpg"))
    if not paths:
        raise SystemExit(f"no aligned frames in {ALIGNED}")
    n = len(paths)
    print(f"{n} aligned frames")

    total = n * SOLO_FRAMES + (n - 1) * FADE_FRAMES + 2 * BOOKEND_FRAMES
    print(f"total frames {total} @ {FPS}fps = {total/FPS:.2f}s")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{OUT_W}x{OUT_H}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(OUTPUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(frame):
        proc.stdin.write(frame.tobytes())

    imgs = [cv2.imread(str(p)) for p in paths]

    written = 0
    for i in range(n):
        solo = SOLO_FRAMES + (BOOKEND_FRAMES if i == 0 or i == n - 1 else 0)
        for _ in range(solo):
            write(imgs[i])
            written += 1
        if i < n - 1:
            a = imgs[i].astype(np.float32)
            b = imgs[i + 1].astype(np.float32)
            for j in range(FADE_FRAMES):
                alpha = (j + 1) / (FADE_FRAMES + 1)
                blend = ((1 - alpha) * a + alpha * b).astype(np.uint8)
                write(blend)
                written += 1
        if i % 10 == 0:
            print(f"  photo {i+1}/{n}  frames {written}")

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {proc.returncode}")
    print(f"DONE: {OUTPUT_MP4}")


if __name__ == "__main__":
    main()
