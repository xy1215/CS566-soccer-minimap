"""Time each stage of the online pipeline on one clip (CUDA, Apple MPS or CPU).

Stages per frame: reading the image, the optical-flow step (corners + LK + RANSAC),
the calibrator networks, the calibrator's geometric fit (PnL refinement) and our
correction step. Prints milliseconds per frame and the resulting frame rates.

Usage (inside .venv):
    python benchmark.py --seq-dir data/SoccerNetGS/valid/SNGS-095 --frames 200
"""
import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F

import compare
import flow_drift as fd
import run_calibrator as rc


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seq-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--weights-dir", type=Path, default=Path("third_party/weights"))
    parser.add_argument("--out", type=Path, default=None, help="optional JSON file for the results")
    args = parser.parse_args()

    device = rc.best_device()
    torch.backends.cudnn.benchmark = True
    model, model_l = rc.load_models(args.weights_dir, device)
    resize = T.Resize(rc.NET_SIZE)
    paths, people, _ = fd.load_labels(args.seq_dir)
    paths = paths[:args.frames + 1]
    h, w = cv2.imread(str(paths[0])).shape[:2]
    cam = rc.FramebyFrameCalib(iwidth=w, iheight=h, denormalize=True)
    grid = compare.image_grid(w, h)

    times = {k: [] for k in ("read", "flow", "networks", "calib_fit", "correction")}
    prev_gray, H = None, None
    for t, path in enumerate(paths):
        t_start = time.perf_counter()
        frame = cv2.imread(str(path))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t_read = time.perf_counter()

        F_t = None
        if prev_gray is not None:
            F_t, _, _ = fd.frame_motion(prev_gray, gray, fd.player_mask(gray.shape, people[t - 1]))
        t_flow = time.perf_counter()

        x = resize(F.to_tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).unsqueeze(0)).to(device)
        with torch.no_grad():
            heat, heat_l = model(x), model_l(x)
        kp = rc.coords_to_dict(rc.get_keypoints_from_heatmap_batch_maxpool(heat[:, :-1]), threshold=0.3434)[0]
        lines = rc.coords_to_dict(rc.get_keypoints_from_heatmap_batch_maxpool_l(heat_l[:, :-1]), threshold=0.7867)[0]
        sync(device)
        t_net = time.perf_counter()

        kp, lines = rc.complete_keypoints(kp, lines, w=rc.NET_SIZE[1], h=rc.NET_SIZE[0], normalize=True)
        cam.update(kp, lines)
        result = cam.heuristic_voting(refine_lines=True)
        H_pf = None
        if result is not None:
            H_pf = np.linalg.inv(rc.projection_from_cam_params(result)[:, [0, 1, 3]])
        t_fit = time.perf_counter()

        # correction step: predict with flow, compare with the per-frame estimate, blend
        if H is None:
            H = H_pf
        elif F_t is not None:
            H = compare.normalize(H @ np.linalg.inv(F_t))
            if H_pf is not None and compare.disagreement_px(H, H_pf, grid) < 15:
                H = compare.normalize(0.8 * H + 0.2 * compare.normalize(H_pf))
        t_corr = time.perf_counter()

        if t >= 5:  # skip warm-up frames
            for k, (a, b) in zip(times, ((t_start, t_read), (t_read, t_flow), (t_flow, t_net),
                                         (t_net, t_fit), (t_fit, t_corr))):
                times[k].append(1000 * (b - a))
        prev_gray = gray

    ms = {k: float(np.mean(v)) for k, v in times.items()}
    per_frame = ms["read"] + ms["networks"] + ms["calib_fit"]
    ours = per_frame + ms["flow"] + ms["correction"]
    machine = f"{platform.platform()} | {platform.processor() or platform.machine()} | device {device}"
    if device.startswith("cuda"):
        machine += f" ({torch.cuda.get_device_name(0)})"
    print(f"{machine}\n{len(times['read'])} frames of {args.seq_dir.name} at {w}x{h}\n")
    for k, v in ms.items():
        print(f"  {k:10s} {v:7.1f} ms/frame")
    print(f"\n  per-frame calibration only : {per_frame:7.1f} ms/frame = {1000 / per_frame:5.1f} fps")
    print(f"  ours (calibrator every frame): {ours:7.1f} ms/frame = {1000 / ours:5.1f} fps")
    print(f"  flow + correction only     : {ms['read'] + ms['flow'] + ms['correction']:7.1f} ms/frame")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(machine=machine, clip=args.seq_dir.name, frames=len(times["read"]),
                                            ms_per_frame=ms), indent=2))


if __name__ == "__main__":
    main()
