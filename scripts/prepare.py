"""
Face-stabilized photo sequence pipeline — Phase 1.
Detect landmarks, warp + crop all photos to fixed face anchor, build preview grid + GIF.
Run from repo root or set WORKSPACE env var to override working directory.
"""
import cv2
import json
import os
import sys
import numpy as np
from pathlib import Path
from PIL import Image

WORKSPACE = Path(os.environ.get("WORKSPACE", Path(__file__).parent.parent))
EXTRACT = WORKSPACE / "extracted"
ALIGNED = WORKSPACE / "aligned"
LANDMARKS_JSON = WORKSPACE / "landmarks.json"
GRID_PNG = WORKSPACE / "alignment_grid.png"
PREVIEW_GIF = WORKSPACE / "preview.gif"
YUNET_MODEL = WORKSPACE / "face_detection_yunet_2023mar.onnx"

OUT_W, OUT_H = 1080, 1920
ANCHOR_X, ANCHOR_Y = 540, 600

# YuNet detection input scale. Larger = catches smaller faces but slower.
DETECT_W = 1280


def list_photos():
    files = list(EXTRACT.glob("*.jpg")) + list(EXTRACT.glob("*.png"))
    files.sort(key=lambda p: p.name)
    return files


def detect_landmarks(files):
    """
    YuNet returns per-face row:
      [x, y, w, h, x_re, y_re, x_le, y_le, x_nose, y_nose, x_rmc, y_rmc, x_lmc, y_lmc, score]
    'right_eye' / 'left_eye' = subject's right / left (camera-mirrored).
    """
    detector = cv2.FaceDetectorYN.create(
        str(YUNET_MODEL), "", (DETECT_W, DETECT_W),
        score_threshold=0.6, nms_threshold=0.3, top_k=5000,
    )
    results = []
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            print(f"[{i+1}/{len(files)}] FAIL load {f.name}")
            results.append(None)
            continue
        h, w = img.shape[:2]
        scale = DETECT_W / max(w, h)
        small = cv2.resize(img, (int(w * scale), int(h * scale)))
        sh, sw = small.shape[:2]
        detector.setInputSize((sw, sh))
        _, faces = detector.detect(small)
        if faces is None or len(faces) == 0:
            print(f"[{i+1}/{len(files)}] NO FACE {f.name}")
            results.append(None)
            continue
        # Pick face with largest bbox
        faces = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)
        face = faces[0]
        # Rescale keypoints back to full-res coords
        inv = 1.0 / scale
        right_eye  = [float(face[4]  * inv), float(face[5]  * inv)]
        left_eye   = [float(face[6]  * inv), float(face[7]  * inv)]
        nose       = [float(face[8]  * inv), float(face[9]  * inv)]
        results.append({
            "file": f.name,
            "w": w, "h": h,
            # Naming kept for downstream code: 'left_iris' = camera-left point.
            # YuNet's "right_eye" (subject's right) is on camera-left side.
            "left_iris":  right_eye,
            "right_iris": left_eye,
            "nose_tip":   nose,
            "score":      float(face[14]),
        })
        print(f"[{i+1}/{len(files)}] OK {f.name}  score={face[14]:.2f}")
    return results


def compute_target(ref):
    fc = np.array([
        (ref["left_iris"][0] + ref["right_iris"][0]) / 2,
        (ref["left_iris"][1] + ref["right_iris"][1]) / 2,
    ])
    offset = np.array([ANCHOR_X, ANCHOR_Y]) - fc
    return {
        "left_iris":  np.array(ref["left_iris"])  + offset,
        "right_iris": np.array(ref["right_iris"]) + offset,
        "nose_tip":   np.array(ref["nose_tip"])   + offset,
    }


def warp_image(file_path, lm, target):
    src = np.array([lm["left_iris"], lm["right_iris"], lm["nose_tip"]], dtype=np.float32)
    dst = np.array([target["left_iris"], target["right_iris"], target["nose_tip"]], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        return None
    img = cv2.imread(str(file_path))
    return cv2.warpAffine(
        img, M, (OUT_W, OUT_H),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )


def build_grid(aligned_paths, target, out_path):
    cols = 8
    rows = (len(aligned_paths) + cols - 1) // cols
    tw, th = 270, 480
    grid = np.full((rows * th, cols * tw, 3), 32, dtype=np.uint8)
    for i, p in enumerate(aligned_paths):
        img = cv2.imread(str(p))
        thumb = cv2.resize(img, (tw, th))
        for pt in (target["left_iris"], target["right_iris"], target["nose_tip"]):
            tx = int(pt[0] * tw / OUT_W)
            ty = int(pt[1] * th / OUT_H)
            cv2.circle(thumb, (tx, ty), 4, (0, 0, 255), -1)
        cv2.putText(thumb, str(i), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        r, c = i // cols, i % cols
        grid[r*th:(r+1)*th, c*tw:(c+1)*tw] = thumb
    cv2.imwrite(str(out_path), grid)


def build_gif(aligned_paths, out_path):
    gw, gh = 360, 640
    frames = []
    for p in aligned_paths:
        img = cv2.imread(str(p))
        small = cv2.resize(img, (gw, gh))
        frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=200, loop=0, optimize=True,
    )


def main():
    files = list_photos()
    print(f"{len(files)} photos found")

    if LANDMARKS_JSON.exists() and "--rerun" not in sys.argv:
        print(f"loading cached landmarks {LANDMARKS_JSON.name}")
        landmarks = json.loads(LANDMARKS_JSON.read_text())
    else:
        landmarks = detect_landmarks(files)
        LANDMARKS_JSON.write_text(json.dumps(landmarks, indent=2))
        print(f"saved {LANDMARKS_JSON.name}")

    valid = [(f, lm) for f, lm in zip(files, landmarks) if lm is not None]
    print(f"{len(valid)}/{len(files)} faces detected")
    missed = [f.name for f, lm in zip(files, landmarks) if lm is None]
    if missed:
        print("MISSED:")
        for m in missed:
            print(f"  {m}")

    ref_idx = len(valid) // 2
    ref_file, ref_lm = valid[ref_idx]
    print(f"ref idx {ref_idx}: {ref_file.name}")
    target = compute_target(ref_lm)

    ALIGNED.mkdir(exist_ok=True)
    for old in ALIGNED.glob("*.jpg"):
        old.unlink()
    aligned_paths = []
    for i, (f, lm) in enumerate(valid):
        out = warp_image(f, lm, target)
        if out is None:
            print(f"[{i+1}/{len(valid)}] WARP FAIL {f.name}")
            continue
        out_path = ALIGNED / f"{i:03d}_{f.stem}.jpg"
        cv2.imwrite(str(out_path), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        aligned_paths.append(out_path)
        print(f"[{i+1}/{len(valid)}] aligned {f.name}")

    print(f"building grid {GRID_PNG.name}")
    build_grid(aligned_paths, target, GRID_PNG)
    print(f"building gif {PREVIEW_GIF.name}")
    build_gif(aligned_paths, PREVIEW_GIF)

    print()
    print("DONE phase 1.")
    print(f"  grid: {GRID_PNG}")
    print(f"  gif:  {PREVIEW_GIF}")
    print(f"  ref:  {ref_file.name}")
    print("Review, then run encode.py.")


if __name__ == "__main__":
    main()
