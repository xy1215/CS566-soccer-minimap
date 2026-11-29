"""Download a SoccerNet-GSR split clip by clip and cache everything compare.py needs.

For every labelled clip: extract it from the split zip on Hugging Face (only that clip),
run the per-frame calibrator (GPU, one clip at a time) and compute the optical-flow cache
(CPU, in parallel). Finished steps are skipped, so the script can be restarted.

Usage (inside .venv):
    python prepare_split.py --split test
"""
import argparse
import queue
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from huggingface_hub import HfFileSystem


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def labelled_clips(z):
    return sorted({n.split("/")[0] for n in z.namelist() if n.endswith("/Labels-GameState.json")})


def downloader(split, data_dir, clips, out_q):
    z = zipfile.ZipFile(HfFileSystem().open(f"datasets/SoccerNet/SN-GSR-2024/{split}.zip", "rb", block_size=2 ** 24))
    names = z.namelist()
    for clip in clips:
        if not (data_dir / clip / "Labels-GameState.json").exists() or \
                len(list((data_dir / clip / "img1").glob("*.jpg"))) < 750:
            for n in names:
                if n.startswith(clip + "/") and not n.endswith("/"):
                    z.extract(n, data_dir)
            log(f"{clip}: downloaded")
        out_q.put(clip)
    out_q.put(None)


def flow_cache(data_dir, clip, cache):
    import compare
    import flow_drift as fd
    paths, people, _ = fd.load_labels(data_dir / clip)
    compare.flow_motions(data_dir / clip, paths, people, cache)
    return clip


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", default="test")
    parser.add_argument("--data", type=Path, default=Path("data/SoccerNetGS"))
    parser.add_argument("--calib", type=Path, default=Path("calib"))
    parser.add_argument("--flow-cache", type=Path, default=Path("flow_cache"))
    parser.add_argument("--clips", nargs="*", default=None, help="only these clips (default: all labelled)")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    data_dir = args.data / args.split
    z = zipfile.ZipFile(HfFileSystem().open(f"datasets/SoccerNet/SN-GSR-2024/{args.split}.zip", "rb"))
    clips = [c for c in labelled_clips(z) if args.clips is None or c in args.clips]
    log(f"{args.split}: {len(clips)} labelled clips")
    if args.download_only:
        q = queue.Queue()
        downloader(args.split, data_dir, clips, q)
        return

    q = queue.Queue(maxsize=2)  # stay at most two clips ahead of the GPU
    threading.Thread(target=downloader, args=(args.split, data_dir, clips, q), daemon=True).start()
    pool = ProcessPoolExecutor(max_workers=3)
    flow_jobs = []
    while (clip := q.get()) is not None:
        cache = args.flow_cache / f"{clip}.npz"
        if not cache.exists():
            flow_jobs.append(pool.submit(flow_cache, data_dir, clip, cache))
        calib = args.calib / f"{clip}.npz"
        if not calib.exists():
            result = subprocess.run([sys.executable, "run_calibrator.py", "--seq-dir", str(data_dir / clip),
                                     "--out", str(calib)], capture_output=True, text=True)
            status = result.stdout.strip().splitlines()[-1] if result.returncode == 0 else result.stderr[-500:]
            log(f"{clip}: calibrator {'ok' if result.returncode == 0 else 'FAILED'}: {status}")
    for job in flow_jobs:
        try:
            log(f"{job.result()}: flow cached")
        except Exception as e:  # keep going; the clip is reported and can be rerun
            log(f"flow FAILED: {e!r}")
    log("done")


if __name__ == "__main__":
    main()
