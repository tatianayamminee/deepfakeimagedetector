"""Experiment: generators our models never saw during training (FLUX images, Sora and Veo 3 videos).

    python experiments/new_generators.py     write data_flux/ and data_video_new/ in the same layout as data/

Then, with train.py:
    python train.py evaluate --name image_ensemble --data data_flux        the image model on FLUX, as it is
    python train.py evaluate --name video_detector --data data_video_new   the video model on Sora / Veo 3, as it is
    python train.py train --data data+data_flux --init detector ...        retrain with the new generator added

data_flux/        FLUX.1-dev images made from MS COCO captions (bitmind/MS-COCO-unique___FLUX.1-dev, one shard);
                  the real photos of its test split are the 1,000 MS COCO test photos of data/.
data_video_new/   frames of 100 Sora, 100 Veo 3 and 100 real (MSVD) clips sampled from ComGenVid
                  (OmerXYZ/comgenvid, CVPR 2026); 4 frames per clip, split by clip. 300 more real clips go to
                  the train split only: the main video set has few different real videos.
Both are test sets first: the train splits are only used for the retraining experiment.
"""
import json
import random
import shutil
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from train import DATA, SEED, _save_resized  # noqa: E402  (same resizing and JPEG quality as the main datasets)
from video import read_frames  # noqa: E402

FLUX, VIDEO_NEW = ROOT / "data_flux", ROOT / "data_video_new"
FLUX_REPO, FLUX_SHARD = "bitmind/MS-COCO-unique___FLUX.1-dev", "data/train-00000-of-00023.parquet"
VIDEO_REPO = "OmerXYZ/comgenvid"
VIDEO_SOURCES = {"Sora": "sora", "VEO3": "veo3", "MSVD": "real"}  # name in ComGenVid -> our file-name prefix
CLIPS_PER_SOURCE, EXTRA_REAL_TRAIN_CLIPS, FRAMES_PER_CLIP = 100, 300, 4
FLUX_IMAGES = {"train": 1400, "val": 100, "test": 1000}  # train: as many as each generator of data/ has
SPLITS = {"train": 0.5, "val": 0.1, "test": 0.4}  # of the clips of each video source


def fetch(repo, name, path):
    """Download one file of a Hugging Face dataset unless it is already there."""
    if not path.exists() or path.stat().st_size == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(name)}"
        urllib.request.urlretrieve(url, path)
    return path


def split_of(position, total):
    """train / val / test for item number `position` of `total`, following SPLITS."""
    share, start = position / total, 0.0
    for split, size in SPLITS.items():
        start += size
        if share < start:
            return split
    return "test"


def prepare_flux():
    import pyarrow.parquet as pq
    shard = fetch(FLUX_REPO, FLUX_SHARD, FLUX / "_download" / Path(FLUX_SHARD).name)
    wanted = [split for split, n in FLUX_IMAGES.items() for _ in range(n)]  # the first rows of the shard, in order
    for split in FLUX_IMAGES:
        (FLUX / split / "fake").mkdir(parents=True, exist_ok=True)
        (FLUX / split / "real").mkdir(parents=True, exist_ok=True)
    jobs = []
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=["image"]):
        for image in batch.column("image").to_pylist():
            if len(jobs) < len(wanted):
                jobs.append((image["bytes"], FLUX / wanted[len(jobs)] / "fake" / f"flux_{len(jobs) + 1:05d}.jpg", 256))
        if len(jobs) == len(wanted):
            break
    with ThreadPoolExecutor() as pool:
        list(pool.map(_save_resized, jobs))
    for photo in sorted((DATA / "test" / "real").glob("*.jpg")):  # the real side of the test: photos never trained on
        shutil.copy(photo, FLUX / "test" / "real" / photo.name)
    info = {"source": f"https://huggingface.co/datasets/{FLUX_REPO}", "generators": {"flux": "FLUX.1-dev"},
            "real_images": "test split only: the 1,000 MS COCO test photos of data/",
            "preprocessing": "short side resized to 256 px, JPEG quality 92 (same as data/)",
            "per_split": {split: {"flux": n} for split, n in FLUX_IMAGES.items()}}
    (FLUX / "dataset_info.json").write_text(json.dumps(info, indent=2))
    print(f"data_flux: {FLUX_IMAGES} FLUX images, {len(list((FLUX / 'test' / 'real').glob('*.jpg')))} real test photos")


def sampled_clips(rows):
    """The clips we use, the same every time: (ComGenVid row, our file name, split)."""
    rng, chosen = random.Random(SEED), []
    for name, key in VIDEO_SOURCES.items():
        pool = sorted((r for r in rows if r["source_model"] == name and 3 <= r["duration_seconds"] <= 20),
                      key=lambda r: r["file_name"])
        picked = rng.sample(pool, CLIPS_PER_SOURCE)
        chosen += [(clip, f"{name.lower()}_{k:03d}", split_of(k, CLIPS_PER_SOURCE)) for k, clip in enumerate(picked)]
        if key == "real":  # extra real clips, for training only
            names = {clip["file_name"] for clip in picked}
            extra = rng.sample([r for r in pool if r["file_name"] not in names], EXTRA_REAL_TRAIN_CLIPS)
            chosen += [(clip, f"{name.lower()}_{CLIPS_PER_SOURCE + k:03d}", "train") for k, clip in enumerate(extra)]
    return chosen


def prepare_video():
    cache = VIDEO_NEW / "_download"
    rows = [json.loads(line) for line in fetch(VIDEO_REPO, "metadata.jsonl", cache / "comgenvid_metadata.jsonl").open()]
    counts = {}
    for clip, stem, split in sampled_clips(rows):
        key = VIDEO_SOURCES[clip["source_model"]]
        video = fetch(VIDEO_REPO, clip["file_name"], cache / "comgenvid" / f"{stem}.mp4")
        folder = VIDEO_NEW / split / ("real" if key == "real" else "fake")
        folder.mkdir(parents=True, exist_ok=True)
        try:
            frames, _ = read_frames(video, FRAMES_PER_CLIP, short_side=256)
        except ValueError:
            continue  # a file that cannot be decoded is skipped
        for j, frame in enumerate(frames):
            frame.save(folder / f"{key}_{stem.split('_')[1]}_{j}.jpg", "JPEG", quality=92)
        counts[f"{split} {key} clips"] = counts.get(f"{split} {key} clips", 0) + 1
    info = {"source": f"https://huggingface.co/datasets/{VIDEO_REPO}",
            "paper": "Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods (CVPR 2026)",
            "generators": {"sora": "Sora", "veo3": "Veo 3"}, "real_videos": "MSVD clips",
            "preprocessing": f"{FRAMES_PER_CLIP} evenly spaced frames per clip, short side 256 px, JPEG quality 92",
            "split": f"by clip; {EXTRA_REAL_TRAIN_CLIPS} extra real clips in the train split only",
            "per_split": dict(sorted(counts.items()))}
    (VIDEO_NEW / "dataset_info.json").write_text(json.dumps(info, indent=2))
    print(f"data_video_new: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    prepare_flux()
    prepare_video()
