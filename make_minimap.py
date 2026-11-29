"""Side-by-side minimap demo video: per-frame calibration vs ours.

Top: broadcast frame with the pitch model projected by both versions.
Bottom: top-down minimaps. Filled dots are ground-truth player boxes projected with
each version's homography; hollow circles are the annotated pitch positions.

Usage (after compare.py):
    python make_minimap.py --clip SNGS-033 --out demo/SNGS-033_minimap.mp4
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import flow_drift as fd

SCALE = 4.4  # minimap pixels per meter
MARGIN = 6  # meters shown outside the touchlines
MAP_W = int((2 * fd.HALF_LENGTH + 2 * MARGIN) * SCALE)
MAP_H = int((2 * fd.HALF_WIDTH + 2 * MARGIN) * SCALE)
TEAM_COLORS = {"left": (60, 60, 230), "right": (230, 140, 40), None: (200, 200, 200)}  # BGR
VERSION_COLORS = {"per_frame": (0, 0, 255), "ours": (255, 200, 0)}


def to_map(xy):
    return np.stack([(xy[:, 0] + fd.HALF_LENGTH + MARGIN) * SCALE,
                     (xy[:, 1] + fd.HALF_WIDTH + MARGIN) * SCALE], axis=1)


def blank_map(title, color):
    img = np.full((MAP_H, MAP_W, 3), (40, 110, 40), np.uint8)
    for poly in fd.PITCH_MODEL:
        pts = to_map(poly).astype(np.int32)
        cv2.polylines(img, [pts], False, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return img


def load_teams(seq_dir):
    data = json.loads((seq_dir / "Labels-GameState.json").read_text())
    images = sorted(data["images"], key=lambda im: im["file_name"])
    index = {im["image_id"]: i for i, im in enumerate(images)}
    teams = {}
    for a in data["annotations"]:
        if a["supercategory"] == "object" and a.get("attributes"):
            teams[(index[a["image_id"]], a["track_id"])] = a["attributes"].get("team")
    return teams


def draw_players(img, H, people, teams, t):
    gt = to_map(people[:, 5:7])
    pred = to_map(fd.apply_h(H, fd.feet(people))[0]) if not np.isnan(H).any() else None
    for i, row in enumerate(people):
        color = TEAM_COLORS.get(teams.get((t, int(row[0]))), TEAM_COLORS[None])
        cv2.circle(img, tuple(int(v) for v in gt[i]), 6, color, 1, cv2.LINE_AA)
        if pred is not None and np.isfinite(pred[i]).all() and (np.abs(pred[i]) < 1e5).all():
            cv2.circle(img, tuple(int(v) for v in pred[i]), 4, color, -1, cv2.LINE_AA)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clip", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/SoccerNetGS/valid"))
    parser.add_argument("--homographies", type=Path, default=Path("results_compare"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    seq_dir = args.data / args.clip
    paths, people, _ = fd.load_labels(seq_dir)
    teams = load_teams(seq_dir)
    hs = np.load(args.homographies / f"{args.clip}_homographies.npz")
    t0 = int(hs["t0"])

    frame_w = 2 * MAP_W
    frame_h = int(frame_w * 9 / 16)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = args.out.with_suffix(".mp4v.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 25, (frame_w, frame_h + MAP_H))
    for t in range(t0, len(paths)):
        frame = cv2.imread(str(paths[t]))
        for v, color in VERSION_COLORS.items():
            if not np.isnan(hs[v][t]).any():
                fd.draw_pitch(frame, hs[v][t], color, 3)
        frame = cv2.resize(frame, (frame_w, frame_h))
        cv2.putText(frame, f"{args.clip}  t = {(t - t0) / 25:4.1f} s   red: per-frame   cyan: ours",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        maps = [draw_players(blank_map(title, VERSION_COLORS[v]), hs[v][t], people[t], teams, t)
                for v, title in (("per_frame", "per-frame calibration"), ("ours", "ours (flow + correction)"))]
        writer.write(np.vstack([frame, np.hstack(maps)]))
    writer.release()

    # re-encode to H.264 so slides and browsers can play it
    import subprocess
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(raw),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(args.out)], check=True)
    raw.unlink()
    print(f"saved {args.out} ({len(paths) - t0} frames)")


if __name__ == "__main__":
    main()
