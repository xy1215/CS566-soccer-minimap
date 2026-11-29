"""Run the PnLCalib per-frame calibrator on one SoccerNet-GSR clip and cache the results.

For every frame this stores the image->pitch homography (ground plane of the
PnLCalib camera, in the GSR pitch frame), the calibrator's keypoint reprojection
error and the number of detected keypoints/lines. Frames where calibration fails
get a NaN homography.

Usage (inside .venv):
    python run_calibrator.py --seq-dir data/SoccerNetGS/valid/SNGS-033 --out calib/SNGS-033.npz
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F
import yaml

PNL_DIR = Path(__file__).resolve().parent / "third_party" / "PnLCalib"
sys.path.insert(0, str(PNL_DIR))

from model.cls_hrnet import get_cls_net  # noqa: E402
from model.cls_hrnet_l import get_cls_net as get_cls_net_l  # noqa: E402
from utils.utils_calib import FramebyFrameCalib  # noqa: E402
from utils.utils_heatmap import (complete_keypoints, coords_to_dict,  # noqa: E402
                                 get_keypoints_from_heatmap_batch_maxpool,
                                 get_keypoints_from_heatmap_batch_maxpool_l)

NET_SIZE = (540, 960)  # PnLCalib runs its networks at 960 x 540


def projection_from_cam_params(params):
    """3x4 projection matrix from PnLCalib camera parameters (same as its inference.py)."""
    cam = params["cam_params"]
    K = np.array([[cam["x_focal_length"], 0, cam["principal_point"][0]],
                  [0, cam["y_focal_length"], cam["principal_point"][1]],
                  [0, 0, 1]])
    It = np.eye(4)[:-1]
    It[:, -1] = -np.array(cam["position_meters"])
    return K @ (np.array(cam["rotation_matrix"]) @ It)


def best_device():
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():  # Apple silicon
        return "mps"
    return "cpu"


def load_models(weights_dir, device):
    models = []
    for cfg_name, weights, builder in (("hrnetv2_w48.yaml", "SV_kp", get_cls_net),
                                       ("hrnetv2_w48_l.yaml", "SV_lines", get_cls_net_l)):
        cfg = yaml.safe_load(open(PNL_DIR / "config" / cfg_name))
        model = builder(cfg)
        model.load_state_dict(torch.load(weights_dir / weights, map_location=device))
        models.append(model.to(device).eval())
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seq-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, default=Path("third_party/weights"))
    parser.add_argument("--no-refine", action="store_true", help="skip the PnL line refinement")
    parser.add_argument("--kp-threshold", type=float, default=0.3434)  # PnLCalib defaults
    parser.add_argument("--line-threshold", type=float, default=0.7867)
    # batch 8 needs > 12 GB at 960x540 and spills into shared memory on a 12 GB card
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    device = best_device()
    torch.backends.cudnn.benchmark = True
    model, model_l = load_models(args.weights_dir, device)
    resize = T.Resize(NET_SIZE)

    paths = sorted((args.seq_dir / "img1").glob("*.jpg"))[:args.max_frames]
    height, width = cv2.imread(str(paths[0])).shape[:2]
    cam = FramebyFrameCalib(iwidth=width, iheight=height, denormalize=True)

    n = len(paths)
    H = np.full((n, 3, 3), np.nan)
    P_all = np.full((n, 3, 4), np.nan)
    rep_err = np.full(n, np.nan)
    n_kp = np.zeros(n, int)
    n_lines = np.zeros(n, int)

    t0 = time.perf_counter()
    for start in range(0, n, args.batch):
        batch_paths = paths[start:start + args.batch]
        frames = [F.to_tensor(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)) for p in batch_paths]
        x = resize(torch.stack(frames)).to(device)
        with torch.no_grad():
            heat, heat_l = model(x), model_l(x)
        kp_dicts = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(heat[:, :-1]),
                                  threshold=args.kp_threshold)
        line_dicts = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(heat_l[:, :-1]),
                                    threshold=args.line_threshold)
        for i, (kp, lines) in enumerate(zip(kp_dicts, line_dicts)):
            t = start + i
            kp, lines = complete_keypoints(kp, lines, w=NET_SIZE[1], h=NET_SIZE[0], normalize=True)
            n_kp[t], n_lines[t] = len(kp), len(lines)
            cam.update(kp, lines)
            result = cam.heuristic_voting(refine_lines=not args.no_refine)
            if result is None:
                continue
            P = projection_from_cam_params(result)
            # ground plane z = 0: columns x, y and the translation give pitch -> image
            H_pitch2img = P[:, [0, 1, 3]]
            P_all[t] = P
            H[t] = np.linalg.inv(H_pitch2img)
            H[t] /= H[t][2, 2]
            rep_err[t] = result["rep_err"]
        done = min(start + args.batch, n)
        if done % 100 < args.batch or done == n:
            rate = done / (time.perf_counter() - t0)
            print(f"{args.seq_dir.name}: {done}/{n} frames, {rate:.1f} fps, "
                  f"failed so far {int(np.isnan(rep_err[:done]).sum())}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, H=H, P=P_all, rep_err=rep_err, n_kp=n_kp, n_lines=n_lines,
             frames=np.array([p.name for p in paths]))
    print(f"saved {args.out} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
