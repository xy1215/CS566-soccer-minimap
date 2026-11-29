"""Detect people with YOLO and link them with ByteTrack (Ultralytics) on SoccerNet-GSR clips.

Saves one array per clip with rows (frame index, track id, x1, y1, x2, y2, confidence)
in image pixels; calibration is applied later in eval_tracking.py.

Usage (inside .venv):
    python detect_track.py --clips SNGS-046 SNGS-079 --out tracks
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/SoccerNetGS/valid"))
    parser.add_argument("--out", type=Path, default=Path("tracks"))
    parser.add_argument("--model", default="third_party/yolo/yolo11m.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.1, help="ByteTrack also uses low-score boxes")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    for clip in args.clips:
        out = args.out / f"{clip}.npy"
        if out.exists():
            continue
        model = YOLO(args.model)  # fresh model per clip so ByteTrack state does not carry over
        paths = sorted((args.data / clip / "img1").glob("*.jpg"))
        rows = []
        for t, path in enumerate(paths):
            result = model.track(str(path), persist=True, tracker="bytetrack.yaml", classes=[0],
                                 conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
            boxes = result.boxes
            if boxes.id is None:
                continue
            for tid, xyxy, conf in zip(boxes.id.cpu().numpy(), boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
                rows.append([t, tid, *xyxy, conf])
        np.save(out, np.array(rows, dtype=np.float64).reshape(-1, 7))
        print(f"{clip}: {len(rows)} boxes, {len({r[1] for r in rows})} track ids", flush=True)


if __name__ == "__main__":
    main()
