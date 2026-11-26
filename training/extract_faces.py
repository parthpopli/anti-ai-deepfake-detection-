"""Step 1 of video training: turn raw videos into cached face crops + a manifest.

    python training/extract_faces.py --data-root /content/data --out /content/faces

Every video (.mp4/.avi/.mov/.mkv) found under --data-root is labelled from its
folder path: a path containing one of --real-keywords (default: "original",
"real") is REAL, anything else is FAKE. Check the printed per-folder counts!

Output:
    <out>/<video_id>/00.jpg ... 15.jpg   face crops (224x224)
    <out>/manifest.csv                   video_id,label,group,split,source,frames

The split is grouped by identity (first token of the file name, e.g. "000" in
FaceForensics "000_003.mp4", "id0" in Celeb-DF) so the same person never
appears in both train and validation/test.
"""

import argparse
import csv
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import random
import re
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "backend"))

from face_utils import FaceDetector, extract_face_crops  # noqa: E402

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
LABELS = {"fake": 0, "real": 1}

_detector = None
_settings = {}


def _init_worker(settings):
    global _detector, _settings
    cv2.setNumThreads(1)
    _detector = FaceDetector()
    _settings = settings


def _process(item):
    video_path, video_id = item
    out_dir = Path(_settings["out"]) / video_id
    existing = sorted(out_dir.glob("*.jpg")) if out_dir.exists() else []
    if len(existing) >= _settings["min_frames"]:
        return video_id, len(existing)

    try:
        crops = extract_face_crops(str(video_path), _settings["num_frames"], _detector)
    except Exception as error:
        print(f"skip {video_path}: {error}", flush=True)
        return video_id, 0

    if len(crops) < _settings["min_frames"]:
        return video_id, 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for index, crop in enumerate(crops):
        cv2.imwrite(str(out_dir / f"{index:02d}.jpg"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    return video_id, len(crops)


def find_videos(data_root: Path, real_keywords, max_per_source: int, seed: int):
    by_source = {}
    for path in data_root.rglob("*"):
        if path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
            continue
        relative = path.relative_to(data_root)
        parent_parts = [p.lower() for p in relative.parts[:-1]]
        is_real = any(k in part for part in parent_parts for k in real_keywords)
        source = "/".join(relative.parts[:-1]) or "."
        by_source.setdefault(source, []).append((path, "real" if is_real else "fake"))

    rng = random.Random(seed)
    videos = []
    print("\nVideos found per folder:")
    for source, items in sorted(by_source.items()):
        items.sort()
        if max_per_source and items[0][1] == "fake" and len(items) > max_per_source:
            items = rng.sample(items, max_per_source)
        print(f"  {items[0][1].upper():4s}  {len(items):6d}  {source}")
        videos.extend((path, label, source) for path, label in items)
    return videos


def identity_group(path: Path) -> str:
    return re.split(r"[_\-\s]", path.stem)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--real-keywords", nargs="+", default=["original", "real"])
    parser.add_argument("--max-per-source", type=int, default=0,
                        help="cap videos per FAKE folder (0 = all). Real folders are always kept whole. "
                             "FF++ has 1 real vs ~6 fake folders, so ~200 balances it")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    videos = find_videos(args.data_root, [k.lower() for k in args.real_keywords],
                         args.max_per_source, args.seed)
    if not videos:
        raise SystemExit(f"No videos found under {args.data_root}")

    counts = Counter(label for _, label, _ in videos)
    print(f"\nTotal: {counts['real']} real, {counts['fake']} fake")

    # Grouped split by identity
    groups = sorted({identity_group(p) for p, _, _ in videos})
    random.Random(args.seed).shuffle(groups)
    n_test = int(len(groups) * args.test_fraction)
    n_val = int(len(groups) * args.val_fraction)
    split_of = {g: "test" for g in groups[:n_test]}
    split_of.update({g: "val" for g in groups[n_test:n_test + n_val]})

    rows, jobs = [], []
    for path, label, source in videos:
        video_id = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{source}__{path.stem}")
        group = identity_group(path)
        rows.append({"video_id": video_id, "label": LABELS[label], "group": group,
                     "split": split_of.get(group, "train"), "source": source})
        jobs.append((path, video_id))

    args.out.mkdir(parents=True, exist_ok=True)
    settings = {"out": str(args.out), "num_frames": args.num_frames, "min_frames": args.min_frames}

    frames_per_video = {}
    with Pool(args.workers, initializer=_init_worker, initargs=(settings,)) as pool:
        for done, (video_id, n) in enumerate(pool.imap_unordered(_process, jobs, chunksize=4), 1):
            frames_per_video[video_id] = n
            if done % 100 == 0 or done == len(jobs):
                print(f"processed {done}/{len(jobs)}", flush=True)

    kept = [dict(r, frames=frames_per_video.get(r["video_id"], 0)) for r in rows]
    kept = [r for r in kept if r["frames"] > 0]

    with (args.out / "manifest.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["video_id", "label", "group", "split", "source", "frames"])
        writer.writeheader()
        writer.writerows(kept)

    print(f"\nKept {len(kept)}/{len(rows)} videos")
    for split in ("train", "val", "test"):
        c = Counter(r["label"] for r in kept if r["split"] == split)
        print(f"  {split:5s}: {c[1]} real, {c[0]} fake")
    print("Manifest:", args.out / "manifest.csv")


if __name__ == "__main__":
    main()
