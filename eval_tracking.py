"""End-to-end tracking metrics on the pitch: YOLO + ByteTrack tracks placed with each calibration.

The bottom-middle of every tracked box is projected onto the pitch with a version's homography;
boxes that land more than --margin meters outside the touchlines (mostly spectators) are dropped.
Tracks are matched to the ground-truth players by pitch distance with similarity
max(0, 1 - d / --tau), and scored with HOTA and IDF1 from TrackEval. "label_fit" places the
tracks with a homography fitted to each frame's ground-truth players, as a reference for what
detection and tracking can reach with a near-perfect calibration.

Usage (inside .venv, after detect_track.py and compare.py):
    python eval_tracking.py --set heldout --clips SNGS-046 SNGS-079 SNGS-085 SNGS-095
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import flow_drift as fd
from compare import VERSIONS

# TrackEval still uses the np.float / np.int aliases that NumPy 2 removed
for _name, _type in (("float", float), ("int", int)):
    if not hasattr(np, _name):
        setattr(np, _name, _type)
from trackeval.metrics import HOTA, Identity  # noqa: E402


def sequence_data(H_seq, tracks, people, tau, margin):
    gt_ids, trk_ids, sims = [], [], []
    for t in range(len(people)):
        gt = people[t]
        gt_ids.append(gt[:, 0].astype(int))
        rows = tracks[tracks[:, 0] == t]
        H = H_seq[t] if H_seq is not None else fd.fit_image_to_pitch(gt)
        if H is None or np.isnan(H).any() or len(rows) == 0:
            trk_ids.append(np.zeros(0, int))
            sims.append(np.zeros((len(gt), 0)))
            continue
        foot = np.stack([(rows[:, 2] + rows[:, 4]) / 2, rows[:, 5]], axis=1)
        pitch, _ = fd.apply_h(H, foot)
        keep = (np.abs(pitch[:, 0]) <= fd.HALF_LENGTH + margin) & (np.abs(pitch[:, 1]) <= fd.HALF_WIDTH + margin)
        pitch, ids = pitch[keep], rows[keep, 1].astype(int)
        d = np.linalg.norm(gt[:, None, 5:7] - pitch[None, :, :], axis=2)
        trk_ids.append(ids)
        sims.append(np.clip(1 - d / tau, 0, None))

    # TrackEval wants ids numbered 0..N-1
    def remap(id_lists):
        uniq = {v: i for i, v in enumerate(sorted({int(x) for ids in id_lists for x in ids}))}
        return [np.array([uniq[int(x)] for x in ids], int) for ids in id_lists], len(uniq)

    gt_ids, n_gt = remap(gt_ids)
    trk_ids, n_trk = remap(trk_ids)
    return dict(num_timesteps=len(people), num_gt_ids=n_gt, num_tracker_ids=n_trk,
                num_gt_dets=sum(len(x) for x in gt_ids), num_tracker_dets=sum(len(x) for x in trk_ids),
                gt_ids=gt_ids, tracker_ids=trk_ids, similarity_scores=sims)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", required=True, help="results_compare subfolder, e.g. heldout")
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/SoccerNetGS/valid"))
    parser.add_argument("--tracks", type=Path, default=Path("tracks"))
    parser.add_argument("--results", type=Path, default=Path("results_compare"))
    parser.add_argument("--tau", type=float, default=5.0, help="meters at which similarity reaches 0")
    parser.add_argument("--margin", type=float, default=5.0)
    args = parser.parse_args()

    hota, ident = HOTA(), Identity({"PRINT_CONFIG": False})
    per_version = {v: {"hota": {}, "id": {}} for v in VERSIONS + ["label_fit"]}
    rows_out = []
    for clip in args.clips:
        _, people, _ = fd.load_labels(args.data / clip)
        tracks = np.load(args.tracks / f"{clip}.npy")
        hs = np.load(args.results / args.set / f"{clip}_homographies.npz")
        for v in per_version:
            data = sequence_data(hs[v] if v != "label_fit" else None, tracks, people, args.tau, args.margin)
            h, i = hota.eval_sequence(data), ident.eval_sequence(data)
            per_version[v]["hota"][clip], per_version[v]["id"][clip] = h, i
            rows_out.append(dict(clip=clip, version=v, HOTA=float(h["HOTA"].mean()), DetA=float(h["DetA"].mean()),
                                 AssA=float(h["AssA"].mean()), IDF1=float(i["IDF1"])))

    out = args.results / args.set / "tracking.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"{args.set}: {len(args.clips)} clips, similarity max(0, 1 - d / {args.tau:g} m)\n")
    print("| placement | HOTA | DetA | AssA | IDF1 |\n|---|---|---|---|---|")
    for v, res in per_version.items():
        h = hota.combine_sequences(res["hota"])
        i = ident.combine_sequences(res["id"])
        print(f"| {v} | {100 * h['HOTA'].mean():.1f} | {100 * h['DetA'].mean():.1f} | "
              f"{100 * h['AssA'].mean():.1f} | {100 * i['IDF1']:.1f} |")


if __name__ == "__main__":
    main()
