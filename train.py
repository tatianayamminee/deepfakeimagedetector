"""
train.py - reproduce the whole project.

Images:
    python train.py prepare      download Defactify and build the compact dataset in data/
    python train.py train        transfer learning + augmentation  -> models/detector.pt
    python train.py evaluate     test metrics, robustness, cost    -> results/detector/
    python train.py compare      table + chart of the runs tested on data/ (add --data data_video for video)
    python train.py ensemble --name image_ensemble --members detector mobilenet_v3_small resnet50
                                 combine trained runs: their votes are averaged -> models/image_ensemble.pt

Video (the same model, trained on frames of real and AI-generated clips):
    python train.py prepare-video                                  download DeepAction, write frames to data_video/
    python train.py evaluate --name detector --data data_video     the image model on video frames, as it is
    python train.py train --data data_video+data --name video_detector --init detector \
                          --head-epochs 1 --epochs 5 --lr 3e-4     video frames + the image set, from the image model

Extra runs for the report:
    python train.py train --name detector_seed2 --seed 2          the same run with another random seed; `compare`
                                                                   then reports the mean and spread over the seeds
    python train.py train --name distilled --teacher image_ensemble   one small network that learns from the ensemble
    python train.py train --no-aug --name no_aug
    python train.py train --model mobilenet_v3_small --name mobilenet_v3_small
    python train.py train --model efficientnet_b0 --name efficientnet_b0
"""
import argparse
import io
import json
import os
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from detector import BACKBONES, IMG_SIZE, DeepfakeDetector, eval_transform, load_detector, train_transform
from video import read_frames

ROOT = Path(__file__).resolve().parent
DATA, VIDEO_DATA = ROOT / "data", ROOT / "data_video"  # image dataset, video-frame dataset
MODELS, RESULTS, EXAMPLES = ROOT / "models", ROOT / "results", ROOT / "examples"
SEED = 490
SOURCE_LOSS_WEIGHT = 0.3  # weight of the auxiliary "which generator" loss

# Fixed degradations used to measure robustness on the test set.
ROBUSTNESS_TESTS = {
    "clean": {},
    "JPEG 70": {"jpeg": 70},
    "JPEG 40": {"jpeg": 40},
    "blur": {"blur": 1.0},
    "half size": {"scale": 0.5},
    "feed (half size + JPEG 50)": {"scale": 0.5, "jpeg": 50},
}


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================================= 1. image dataset
HF_REPO = "Rajarshi-Roy-research/Defactify_Image_Dataset"
IMAGE_SOURCES = {"sd21": "Stable Diffusion 2.1", "sdxl": "SDXL", "sd3": "Stable Diffusion 3",
                 "dalle3": "DALL-E 3", "midjourney": "Midjourney v6"}  # file-name prefix -> display name
HF_SHARDS = {"train": 7, "validation": 2}
# Images kept per split as (real, AI-generated); AI images are split evenly over the 5 generators.
SPLIT_SIZES = {"train": (7000, 7000), "val": (500, 500), "test": (1000, 1000)}
N_EXAMPLE_PAIRS = 6


def _save_resized(job):
    image_bytes, path, short_side = job
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    scale = short_side / min(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    img.save(path, "JPEG", quality=92)


def download_shards(cache):
    """Fetch the Defactify train / validation parquet files, skipping any already on disk."""
    from huggingface_hub import hf_hub_download
    shards = {}
    for split, n in HF_SHARDS.items():
        names = [f"data/{split}-{i:05d}-of-{n:05d}.parquet" for i in range(n)]
        shards[split] = [str(cache / name) if (cache / name).exists() else
                         hf_hub_download(HF_REPO, name, repo_type="dataset", local_dir=cache) for name in names]
    return shards


def prepare(args):
    """Download the public Defactify dataset and write a small balanced copy to data/."""
    import pyarrow.parquet as pq

    rng = random.Random(SEED)
    shards = download_shards(DATA / "_download")

    def read_index(files):
        """(file, row, source id, caption) for every row; source id 0 = real, 1..5 = generator."""
        rows = []
        for f in files:
            table = pq.read_table(f, columns=["Label_B", "Caption"]).to_pydict()
            rows += [(f, i, b, c) for i, (b, c) in enumerate(zip(table["Label_B"], table["Caption"]))]
        return rows

    def sample(rows, n_real, n_fake, taken=()):
        """Pick n_real real rows and n_fake AI rows (balanced over generators)."""
        by_source = defaultdict(list)
        for row in rows:
            if row[:2] not in taken:
                by_source[row[2]].append(row)
        picked = []
        for source, group in sorted(by_source.items()):
            rng.shuffle(group)
            picked += group[:n_real if source == 0 else n_fake // len(IMAGE_SOURCES)]
        return picked

    train_rows, heldout_rows = read_index(shards["train"]), read_index(shards["validation"])
    selection = {"train": sample(train_rows, *SPLIT_SIZES["train"])}
    selection["val"] = sample(heldout_rows, *SPLIT_SIZES["val"])
    val_keys = {row[:2] for row in selection["val"]}
    selection["test"] = sample(heldout_rows, *SPLIT_SIZES["test"], taken=val_keys)

    # Demo pairs: the same caption as a real photo and as an AI image, never seen in train / val.
    by_caption = defaultdict(dict)
    for row in heldout_rows:
        if row[:2] not in val_keys:
            by_caption[row[3]][row[2]] = row
    pairs = [(c, v) for c, v in sorted(by_caption.items()) if 0 in v and len(v) > 1]
    rng.shuffle(pairs)
    example_rows, used = {}, defaultdict(int)
    for k, (caption, versions) in enumerate(pairs[:N_EXAMPLE_PAIRS], start=1):
        source = min((s for s in versions if s != 0), key=lambda s: (used[s], s))  # cover every generator
        used[source] += 1
        fake = versions[source]
        example_rows[versions[0][:2]] = EXAMPLES / f"pair{k}_real.jpg"
        example_rows[fake[:2]] = EXAMPLES / f"pair{k}_{list(IMAGE_SOURCES)[fake[2] - 1]}.jpg"

    # Map every selected (file, row) to its output path, then extract in one pass per shard.
    targets = defaultdict(list)
    counts = {}
    for split, rows in selection.items():
        counter = defaultdict(int)
        for f, i, source, _ in rows:
            key = "real" if source == 0 else list(IMAGE_SOURCES)[source - 1]
            counter[key] += 1
            folder = DATA / split / ("real" if source == 0 else "fake")
            targets[(f, i)].append((folder / f"{key}_{counter[key]:05d}.jpg", 256))
        counts[split] = dict(counter)
    for key, path in example_rows.items():
        targets[key].append((path, 512))
    for paths in targets.values():
        for path, _ in paths:
            path.parent.mkdir(parents=True, exist_ok=True)

    done = 0
    with ThreadPoolExecutor() as pool:
        for f in shards["train"] + shards["validation"]:
            row = 0
            for batch in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["Image"]):
                jobs = []
                for image in batch.column("Image").to_pylist():
                    jobs += [(image["bytes"], p, s) for p, s in targets.get((f, row), [])]
                    row += 1
                list(pool.map(_save_resized, jobs))
                done += len(jobs)
            print(f"  {Path(f).name}: {done} images written", flush=True)

    info = {"source": f"https://huggingface.co/datasets/{HF_REPO}",
            "paper": "A Comprehensive Dataset for Human vs. AI Generated Image Detection (Defactify)",
            "real_images": "MS COCO photographs", "generators": IMAGE_SOURCES, "seed": SEED,
            "preprocessing": "short side resized to 256 px, JPEG quality 92 (identical for both classes)",
            "images_per_split": counts}
    (DATA / "dataset_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(counts, indent=2))
    print(f"Dataset ready in {DATA}. The raw download in {DATA / '_download'} can be deleted.")


# ============================================================================= 2. video dataset
VIDEO_REPO = "faridlab/deepaction_v1"  # 100 everyday actions: one real video each + clips from six generators
VIDEO_FOLDERS = {"Pexels": "real", "BDAnimateDiffLightning": "animatediff", "CogVideoX5B": "cogvideox",
                 "RunwayML": "runway", "StableDiffusion": "svd", "Veo": "veo", "VideoPoet": "videopoet"}
VIDEO_SOURCES = {"animatediff": "AnimateDiff", "cogvideox": "CogVideoX", "runway": "Runway",
                 "svd": "Stable Video Diffusion", "veo": "Veo", "videopoet": "VideoPoet"}
VIDEO_PATTERNS = ([f"{folder}/*/*.mp4" for folder in VIDEO_FOLDERS if folder != "RunwayML"]
                  + ["RunwayML/*/a.mp4", "RunwayML/*/b.mp4"])  # Runway clips are large: two per action
FRAMES_PER_GENERATOR = 20  # frames kept per action from each generator; the real video gives as many as all six
ACTION_SPLIT = {"train": 70, "val": 10, "test": 20}  # actions per split: no action or real video is shared
N_EXAMPLE_VIDEOS = 3  # demo pairs: a real and an AI clip of the same (test) action


def _save_frames(job):
    """Write evenly spaced frames of one video. AI clip: <generator>_<action><clip>_<frame>.jpg.
    Real video: cut into 4-frame segments, real_<action>s<segment>_<frame>.jpg."""
    video, folder, key, action, n = job
    frames, _ = read_frames(video, n, short_side=256)
    for j, frame in enumerate(frames):
        stem = f"real_{action}s{j // 4:02d}_{j % 4}" if key == "real" else f"{key}_{action}{video.stem}_{j:02d}"
        frame.save(folder / f"{stem}.jpg", "JPEG", quality=92)
    return len(frames)


def _save_example_clip(video, path, seconds=4, short_side=480):
    """Write the middle `seconds` of a video as a small H.264 clip for the demo."""
    import cv2
    source = cv2.VideoCapture(str(video))
    fps, total = source.get(cv2.CAP_PROP_FPS) or 25.0, int(source.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(total, int(seconds * fps))
    source.set(cv2.CAP_PROP_POS_FRAMES, max(0, (total - n) // 2))
    writer = None
    for _ in range(n):
        ok, frame = source.read()
        if not ok:
            break
        scale = min(1.0, short_side / min(frame.shape[:2]))
        size = (int(frame.shape[1] * scale) // 2 * 2, int(frame.shape[0] * scale) // 2 * 2)
        if writer is None:
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
            if not writer.isOpened():  # no H.264 encoder (e.g. on Colab): MPEG-4 still works for the detector
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    if writer is None:
        raise SystemExit(f"Cannot read video: {video}")
    writer.release()


def video_action_split(cache):
    """{action: "train" / "val" / "test"}, the fixed split of the DeepAction actions (seeded)."""
    actions = sorted(d.name for d in (cache / "Pexels").iterdir() if d.is_dir())
    random.Random(SEED).shuffle(actions)
    split_of, first = {}, 0
    for split, n in ACTION_SPLIT.items():
        split_of.update({action: split for action in actions[first:first + n]})
        first += n
    return split_of


def prepare_video(args):
    """Download DeepAction and write balanced video frames to data_video/ (same layout as data/)."""
    import shutil
    cache = VIDEO_DATA / "_download"
    if not (cache / ".complete").exists():
        from huggingface_hub import snapshot_download
        snapshot_download(VIDEO_REPO, repo_type="dataset", local_dir=cache, allow_patterns=VIDEO_PATTERNS)
        (cache / ".complete").touch()

    split_of = video_action_split(cache)
    actions = list(split_of)

    jobs, counts = [], defaultdict(lambda: defaultdict(int))
    for folder, key in VIDEO_FOLDERS.items():
        for action, split in split_of.items():
            clips = sorted((cache / folder / action).glob("*.mp4"))
            frames = FRAMES_PER_GENERATOR * (len(VIDEO_SOURCES) if key == "real" else 1)
            for k, clip in enumerate(clips):
                n = frames // len(clips) + (k < frames % len(clips))
                out = VIDEO_DATA / split / ("real" if key == "real" else "fake")
                out.mkdir(parents=True, exist_ok=True)
                jobs.append((clip, out, key, action, n))
                counts[split][f"{key} clips"] += 1
    with ThreadPoolExecutor(8) as pool:
        for job, written in zip(jobs, pool.map(_save_frames, jobs)):
            counts[job[1].parent.name][f"{job[2]} frames"] += written

    # Demo examples from test actions: the real video and one AI clip, a different generator each time.
    test_actions = [a for a in actions if split_of.get(a) == "test"]
    clips = EXAMPLES / "videos"
    clips.mkdir(parents=True, exist_ok=True)
    for k, (action, folder) in enumerate(zip(test_actions, ["Veo", "RunwayML", "CogVideoX5B"][:N_EXAMPLE_VIDEOS]), 1):
        if (cache / folder / action / "a.mp4").exists():
            _save_example_clip(cache / "Pexels" / action / "a.mp4", clips / f"video{k}_real.mp4")
            shutil.copy(cache / folder / action / "a.mp4", clips / f"video{k}_{VIDEO_FOLDERS[folder]}.mp4")

    info = {"source": f"https://huggingface.co/datasets/{VIDEO_REPO}",
            "paper": "Human Action CLIPS: Detecting AI-generated Human Motion (Bohacek and Farid, 2024)",
            "real_videos": "Pexels stock videos, one per action", "generators": VIDEO_SOURCES, "seed": SEED,
            "preprocessing": "evenly spaced frames, short side resized to 256 px, JPEG quality 92",
            "split": "by action, so no action and no real video is shared between train, val and test",
            "per_split": {split: dict(sorted(c.items())) for split, c in counts.items()}}
    (VIDEO_DATA / "dataset_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info["per_split"], indent=2))
    print(f"Video frames ready in {VIDEO_DATA}. The raw download in {cache} can be deleted.")


# ============================================================================= 3. loading
def read_sources(data):
    """The generators of a dataset folder, or of several joined with "+": {file-name prefix: display name}."""
    sources = {}
    for folder in data.split("+"):
        info = ROOT / folder / "dataset_info.json"
        if not info.exists():
            raise SystemExit(f"{info} not found. Run:  python train.py prepare  (or prepare-video)")
        sources.update(json.loads(info.read_text())["generators"])
    return sources


class RealFakeFolder(Dataset):
    """<data>/<split>/real/*.jpg and <data>/<split>/fake/<generator>_*.jpg
    Video frames are named <generator>_<clip>_<frame>.jpg: frames of one clip share a clip number."""

    def __init__(self, roots, transform, source_keys):
        self.transform = transform
        self.items, clips = [], {}
        for root in roots:
            for label, folder in enumerate(["real", "fake"]):
                for path in sorted((root / folder).glob("*.jpg")):
                    key, clip = path.stem.split("_")[:2]
                    clip = clips.setdefault((root, key, clip), len(clips))  # a single image is its own clip
                    self.items.append((path, label, source_keys.index(key) if label else -1, clip))
        if not self.items:
            raise SystemExit(f"No images in {roots}. Run:  python train.py prepare  (or prepare-video)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, source, clip = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label, source, clip


def numpy_collate(batch):
    """Collate to NumPy arrays: batches then travel from the workers by value. (Torch's shared-memory
    tensors make every worker take 5 s to shut down on macOS.)"""
    return tuple(np.stack([np.asarray(item) for item in column]) for column in zip(*batch))


def make_loader(data, split, transform, args, shuffle=False, batch_size=None):
    """data: one dataset folder, or several joined with "+" (their images are pooled)."""
    roots = [ROOT / folder / split for folder in data.split("+")]
    dataset = RealFakeFolder(roots, transform, list(read_sources(data)))
    return DataLoader(dataset, batch_size=batch_size or args.batch_size, shuffle=shuffle, drop_last=shuffle,
                      num_workers=args.workers, persistent_workers=args.workers > 0, collate_fn=numpy_collate)


# ============================================================================= 4. training
def run_epoch(model, loader, device, optimizer=None, scheduler=None, scaler=None, teacher=None):
    """One pass over a loader; trains if an optimizer is given. Returns (mean loss, accuracy).
    With a teacher (distillation), the model also learns to give the teacher's probability on each image."""
    training = optimizer is not None
    model.train(training)
    if training and not next(model.features.parameters()).requires_grad:
        model.features.eval()  # frozen backbone: keep its BatchNorm statistics untouched
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels, sources, _ in loader:
        images, labels, sources = [torch.from_numpy(a).to(device) for a in (images, labels, sources)]
        is_fake = labels == 1
        with torch.set_grad_enabled(training), torch.autocast("cuda", enabled=device.type == "cuda"):
            fake_logit, source_logits = model(images)
            loss = F.binary_cross_entropy_with_logits(fake_logit.float(), labels.float())
            if teacher is not None and training:
                with torch.no_grad():
                    soft_labels = torch.sigmoid(teacher(images)[0].float())
                loss = 0.5 * loss + 0.5 * F.binary_cross_entropy_with_logits(fake_logit.float(), soft_labels)
            if is_fake.any():
                loss = loss + SOURCE_LOSS_WEIGHT * F.cross_entropy(source_logits[is_fake].float(), sources[is_fake])
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler:
                scheduler.step()
        total_loss += loss.item() * len(labels)
        correct += ((fake_logit > 0) == is_fake).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


def train(args):
    set_seed(args.seed)
    device = pick_device()
    name = args.name
    out_dir = RESULTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    augment = not args.no_aug
    args.data = args.data or "data"
    primary = args.data.split("+")[0]  # with several datasets: train on all, validate and test on the first
    print(f"Run '{name}': {args.model} on {args.data}, augmentation={'on' if augment else 'off'}, device={device}")

    train_loader = make_loader(args.data, "train", train_transform(augment), args, shuffle=True)
    val_loader = make_loader(primary, "val", eval_transform(), args)
    sources = read_sources(args.data)
    model = DeepfakeDetector(args.model, sources, pretrained=True)
    if args.init:  # start from the backbone of an earlier run (e.g. the image detector) instead of plain ImageNet
        state = torch.load(MODELS / f"{args.init}.pt", map_location="cpu", weights_only=True)["state_dict"]
        model.features.load_state_dict({k[9:]: v for k, v in state.items() if k.startswith("features.")})
        print(f"  backbone initialised from models/{args.init}.pt")
    model = model.to(device)
    teacher = load_detector(MODELS / f"{args.teacher}.pt", device) if args.teacher else None
    if teacher:
        print(f"  distillation: learning from models/{args.teacher}.pt as well as from the labels")

    # Transfer learning in two phases: (1) heads only on frozen ImageNet features, (2) fine-tune everything.
    phases = [("heads only", args.head_epochs, 1e-3, True), ("fine-tune", args.epochs, args.lr, False)]
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")  # mixed precision on Colab GPUs
    history, best_acc, start = [], 0.0, time.time()
    for phase, epochs, lr, frozen in phases:
        model.freeze_backbone(frozen)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * len(train_loader),
                                                        pct_start=0.15)
        for _ in range(epochs):
            t0 = time.time()
            train_loss, train_acc = run_epoch(model, train_loader, device, optimizer, scheduler, scaler, teacher)
            val_loss, val_acc = run_epoch(model, val_loader, device)
            history.append({"epoch": len(history) + 1, "phase": phase, "train_loss": train_loss,
                            "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc,
                            "seconds": time.time() - t0})
            h = history[-1]
            print(f"  epoch {h['epoch']:2d} [{phase:10s}] train loss {h['train_loss']:.3f} acc {h['train_acc']:.3f} | "
                  f"val loss {h['val_loss']:.3f} acc {h['val_acc']:.3f} | {h['seconds']:.0f}s", flush=True)
            if val_acc >= best_acc:
                best_acc = val_acc
                torch.save({"state_dict": model.state_dict(), "backbone": args.model, "sources": sources,
                            "data": args.data, "init": args.init or "imagenet", "augment": augment,
                            "epoch": h["epoch"], "val_acc": best_acc}, MODELS / f"{name}.pt")
    minutes = (time.time() - start) / 60
    (out_dir / "history.json").write_text(json.dumps({"train_minutes": minutes, "device": str(device),
                                                       "seed": args.seed, "epochs": history}, indent=2))
    print(f"Best validation accuracy {best_acc:.4f} in {minutes:.1f} min -> {MODELS / f'{name}.pt'}")
    del train_loader, val_loader
    calibrate(name, args, device)
    args.data = primary
    evaluate(args)


# ============================================================================= 5. evaluation
class RobustnessViews:
    """Applies each degradation to the same image and stacks the results: [degradations, 3, H, W]."""

    def __init__(self, degradations):
        self.views = [eval_transform(**degradation) for degradation in degradations]

    def __call__(self, img):
        return torch.stack([view(img) for view in self.views])


@torch.no_grad()
def predict(model, data, split, degradations, args, device):
    """Returns labels [N], generator ids [N], clip numbers [N], P(AI) under each degradation
    [N, degradations], and the predicted generator on the first view [N]."""
    loader = make_loader(data, split, RobustnessViews(degradations), args, batch_size=max(8, args.batch_size // 4))
    out = defaultdict(list)
    for views, labels, sources, clips in loader:
        fake_logit, source_logits = model(torch.from_numpy(views).flatten(0, 1).to(device))
        out["p_fake"].append(torch.sigmoid(fake_logit).view(len(labels), -1).cpu().numpy())
        out["source_pred"].append(source_logits.view(len(labels), views.shape[1], -1)[:, 0].argmax(1).cpu().numpy())
        out["label"].append(labels)
        out["source"].append(sources)
        out["clip"].append(clips)
    return {k: np.concatenate(v) for k, v in out.items()}


def calibrate(name, args, device):
    """Find the decision threshold that is best on the validation set, then shift the output bias of the
    saved model so that this threshold becomes 0.5 (the rest of the code can keep using 0.5)."""
    path = MODELS / f"{name}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    out = predict(load_detector(path, device), checkpoint["data"].split("+")[0], "val", [{}], args, device)
    p, y = out["p_fake"][:, 0], out["label"]
    grid = np.linspace(0.05, 0.95, 91)
    accuracy = np.array([((p >= t) == y).mean() for t in grid])
    best = grid[accuracy == accuracy.max()]
    threshold = float(best[np.abs(best - 0.5).argmin()])  # among equally good thresholds, the closest to 0.5
    checkpoint["state_dict"]["fake_head.bias"] -= float(np.log(threshold / (1 - threshold)))
    checkpoint["calibration_threshold"] = threshold
    torch.save(checkpoint, path)
    print(f"Calibration on the validation set: threshold {threshold:.2f} moved to 0.50 "
          f"(validation accuracy {accuracy.max():.4f})")


def measure_cost(model):
    """Parameters, weight size, GFLOPs (multiply-accumulates per image) and single-image CPU latency."""
    model = model.cpu().eval()
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    params = sum(p.numel() for p in model.parameters())
    macs = [0]

    def count(layer, _, out):
        if isinstance(layer, torch.nn.Conv2d):
            macs[0] += out.numel() * (layer.in_channels // layer.groups) * layer.kernel_size[0] * layer.kernel_size[1]
        else:
            macs[0] += out.numel() * layer.in_features

    hooks = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    with torch.no_grad():
        model(x)
        for hook in hooks:
            hook.remove()
        for _ in range(10):
            model(x)
        t0 = time.perf_counter()
        for _ in range(50):
            model(x)
    return {"params_millions": params / 1e6, "size_mb": params * 4 / 1e6, "gflops": macs[0] / 1e9,
            "cpu_ms_per_image": (time.perf_counter() - t0) / 50 * 1000}


def confidence_interval(correct, rounds=2000):
    """95% bootstrap interval of an accuracy: the test items are redrawn with replacement many times."""
    rng = np.random.default_rng(SEED)
    means = rng.choice(np.asarray(correct, dtype=np.float32), (rounds, len(correct))).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def evaluate(args):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = pick_device()
    checkpoint = torch.load(MODELS / f"{args.name}.pt", map_location="cpu", weights_only=True)
    primary = checkpoint["data"].split("+")[0]
    args.data = args.data or primary  # --data tests the model on another dataset than its own
    name = args.name if args.data == primary else f"{args.name}_on_{args.data}"
    out_dir = RESULTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_detector(MODELS / f"{args.name}.pt", device)
    generators = read_sources(args.data)
    model_keys, data_keys = np.array(list(checkpoint["sources"])), np.array(list(generators))
    known_generators = set(data_keys) <= set(model_keys)  # can the model name this dataset's generators?

    clean = predict(model, args.data, "test", list(ROBUSTNESS_TESTS.values()), args, device)
    y, p = clean["label"], clean["p_fake"][:, 0]  # column 0 = the clean, undegraded test
    robustness = {test: float(((clean["p_fake"][:, k] >= 0.5) == y).mean()) for k, test in enumerate(ROBUSTNESS_TESTS)}
    pred = (p >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary")
    cm = confusion_matrix(y, pred)
    fake = y == 1
    per_class = {"Real": float((pred[~fake] == 0).mean())}
    for i, label in enumerate(generators.values()):
        if (clean["source"] == i).any():
            per_class[label] = float(pred[clean["source"] == i].mean())

    clip_level = None  # video frames: also score whole clips, averaging the frames of each clip
    if len(np.unique(clean["clip"])) < len(y):
        ids = np.unique(clean["clip"])
        clip_p = np.array([p[clean["clip"] == c].mean() for c in ids])
        clip_y = np.array([y[clean["clip"] == c][0] for c in ids])
        clip_level = {"clips": int(len(ids)), "accuracy": float(((clip_p >= 0.5) == clip_y).mean()),
                      "accuracy_ci95": confidence_interval((clip_p >= 0.5) == clip_y),
                      "roc_auc": float(roc_auc_score(clip_y, clip_p)),
                      "real_correct": float((clip_p[clip_y == 0] < 0.5).mean()),
                      "ai_correct": float((clip_p[clip_y == 1] >= 0.5).mean())}
        # The application does not average the frames: it counts the ones that look AI (video.verdict_text) and has a
        # third verdict, "partly AI". The same clips under that rule; "partly AI" counts as flagged.
        from video import AI_SHARE, PARTLY_SHARE
        share = np.array([(p[clean["clip"] == c] >= 0.5).mean() for c in ids])
        verdict = np.where(share >= AI_SHARE, 2, np.where(share >= PARTLY_SHARE, 1, 0))
        called = lambda kind: {name: float((verdict[clip_y == kind] == k).mean())
                               for k, name in enumerate(("real", "partly_ai", "ai"))}
        clip_level["app_rule"] = {"accuracy": float(((verdict > 0) == clip_y).mean()),
                                  "accuracy_ci95": confidence_interval((verdict > 0) == clip_y),
                                  "real_clips_called": called(0), "ai_clips_called": called(1)}

    history_file = out_dir / "history.json"
    history = json.loads(history_file.read_text()) if history_file.exists() else None
    metrics = {
        "name": name, "data": args.data, "trained_on": checkpoint["data"], "backbone": checkpoint["backbone"],
        "initialised_from": checkpoint.get("init", "imagenet"), "augmentation": checkpoint["augment"],
        "calibration_threshold": checkpoint.get("calibration_threshold"), "test_images": int(len(y)),
        "accuracy": float((pred == y).mean()), "accuracy_ci95": confidence_interval(pred == y),
        "precision": float(precision), "recall": float(recall),
        "f1": float(f1), "roc_auc": float(roc_auc_score(y, p)),
        "confusion_matrix": {"real_as_real": int(cm[0, 0]), "real_as_ai": int(cm[0, 1]),
                             "ai_as_real": int(cm[1, 0]), "ai_as_ai": int(cm[1, 1])},
        "correct_by_class": per_class, "clip_level": clip_level,
        "generator_identification_accuracy":
            float((model_keys[clean["source_pred"][fake]] == data_keys[clean["source"][fake]]).mean())
            if known_generators else None,
        "robustness_accuracy": robustness,
        "cost": {**measure_cost(model), "train_minutes": history["train_minutes"] if history else None,
                 "train_device": history["device"] if history else None},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- figures
    fig, ax = plt.subplots(2, 2, figsize=(12, 9.5))
    ax[0, 0].imshow(cm, cmap="Blues")
    for (r, c), value in np.ndenumerate(cm):
        ax[0, 0].text(c, r, value, ha="center", va="center", fontsize=16,
                      color="white" if value > cm.max() / 2 else "black")
    ax[0, 0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Real", "AI"], yticklabels=["Real", "AI"],
                 xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix (accuracy {metrics['accuracy']:.1%})")
    fpr, tpr, _ = roc_curve(y, p)
    ax[0, 1].plot(fpr, tpr, lw=2)
    ax[0, 1].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax[0, 1].set(xlabel="False positive rate", ylabel="True positive rate",
                 title=f"ROC curve (AUC {metrics['roc_auc']:.3f})")
    for axis, values, title, colour in [(ax[1, 0], per_class, "Correctly classified, by image source", "#3b7dd8"),
                                        (ax[1, 1], robustness, "Accuracy under feed-style degradation", "#2a9d8f")]:
        bars = axis.barh(list(values)[::-1], [v * 100 for v in values.values()][::-1], color=colour)
        axis.bar_label(bars, fmt="%.1f%%", padding=3)
        axis.set(xlim=(0, 112), xlabel="%", title=title)
    fig.suptitle(f"{name}: {checkpoint['backbone']} tested on {args.data}, "
                 f"augmentation {'on' if checkpoint['augment'] else 'off'}")
    fig.tight_layout()
    fig.savefig(out_dir / "evaluation.png", dpi=150)
    plt.close(fig)

    if history:
        epochs = history["epochs"]
        xs = [e["epoch"] for e in epochs]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for axis, key, title in [(ax[0], "loss", "Loss"), (ax[1], "acc", "Accuracy")]:
            axis.plot(xs, [e[f"train_{key}"] for e in epochs], "o-", label="train")
            axis.plot(xs, [e[f"val_{key}"] for e in epochs], "o-", label="validation")
            unfreeze = sum(e["phase"] == "heads only" for e in epochs) + 0.5
            axis.axvline(unfreeze, color="gray", ls="--", lw=1)
            axis.set(xlabel="Epoch", title=f"{title}  (dashed line: backbone unfrozen)")
            axis.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "training_curves.png", dpi=150)
        plt.close(fig)

    print(f"\nTest results for '{name}' ({metrics['test_images']} images)")
    low, high = metrics["accuracy_ci95"]
    print(f"  accuracy {metrics['accuracy']:.4f} (95% interval {low:.4f}-{high:.4f}) | precision {precision:.4f} | "
          f"recall {recall:.4f} | F1 {f1:.4f} | AUC {metrics['roc_auc']:.4f}")
    print("  correct by class: " + ", ".join(f"{k} {v:.1%}" for k, v in per_class.items()))
    if clip_level:
        print(f"  whole clips ({clip_level['clips']}): accuracy {clip_level['accuracy']:.4f} "
              f"(95% interval {clip_level['accuracy_ci95'][0]:.4f}-{clip_level['accuracy_ci95'][1]:.4f}) | "
              f"AUC {clip_level['roc_auc']:.4f} | real correct {clip_level['real_correct']:.1%} | "
              f"AI correct {clip_level['ai_correct']:.1%}")
        rule = clip_level["app_rule"]
        print(f"  whole clips, the application's rule (counting frames): accuracy {rule['accuracy']:.4f} | real clips "
              f"called real {rule['real_clips_called']['real']:.1%}, partly AI {rule['real_clips_called']['partly_ai']:.1%}, "
              f"AI {rule['real_clips_called']['ai']:.1%} | AI clips called AI {rule['ai_clips_called']['ai']:.1%}, "
              f"partly AI {rule['ai_clips_called']['partly_ai']:.1%}, real {rule['ai_clips_called']['real']:.1%}")
    if known_generators:
        print(f"  generator identification accuracy: {metrics['generator_identification_accuracy']:.1%}")
    print("  robustness: " + ", ".join(f"{k} {v:.1%}" for k, v in robustness.items()))
    c = metrics["cost"]
    print(f"  cost: {c['params_millions']:.2f} M params, {c['size_mb']:.1f} MB, "
          f"{c['gflops']:.2f} GFLOPs, {c['cpu_ms_per_image']:.1f} ms/image on CPU")
    print(f"  saved to {out_dir}")


# ============================================================================= 6. comparison
def compare(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = args.data or "data"  # compare the runs that were tested on this dataset
    runs = [json.loads(f.read_text()) for f in sorted(RESULTS.glob("*/metrics.json"))]
    runs = [m for m in runs if m.get("data", "data") == data]
    if not runs:
        raise SystemExit(f"No results on {data} yet. Run:  python train.py train")
    out = RESULTS / ("comparison" if data == "data" else f"comparison_{data}")
    feed = list(ROBUSTNESS_TESTS)[-1]
    repeats = defaultdict(list)  # a run named <name>_seed<k> is the run <name> repeated with another random seed
    for m in runs:
        repeats[re.sub(r"_seed\d+$", "", m["name"])].append(m["accuracy"])
    runs = [m for m in runs if not re.search(r"_seed\d+$", m["name"])]
    lines = ["| Run | Trained on | Backbone | Augmentation | Accuracy | Over seeds | AUC | Clip accuracy | Feed accuracy | Params (M) | GFLOPs | CPU ms/img | Train min |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in runs:
        c = m["cost"]
        clips = f"{m['clip_level']['accuracy']:.2%}" if m.get("clip_level") else "-"
        seeds = repeats[m["name"]]
        spread = f"{np.mean(seeds):.2%} ± {np.std(seeds, ddof=1):.2%} ({len(seeds)} runs)" if len(seeds) > 1 else "-"
        lines.append(f"| {m['name']} | {m.get('trained_on', 'data')} | {m['backbone']} | "
                     f"{'yes' if m['augmentation'] else 'no'} | "
                     f"{m['accuracy']:.2%} | {spread} | {m['roc_auc']:.4f} | {clips} | {m['robustness_accuracy'][feed]:.2%} | "
                     f"{c['params_millions']:.2f} | {c['gflops']:.2f} | {c['cpu_ms_per_image']:.1f} | "
                     f"{c['train_minutes'] or float('nan'):.1f} |")
    table = "\n".join(lines)
    out.with_suffix(".md").write_text(f"# Runs tested on {data}\n\n'Feed accuracy' = test accuracy after {feed}. "
                                      f"'Clip accuracy' = whole video clips, frame scores averaged. "
                                      f"'Over seeds' = mean ± standard deviation of the accuracy when the run is "
                                      f"repeated with other random seeds.\n\n{table}\n")
    print(table)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for m in runs:
        ax[0].scatter(m["cost"]["gflops"], m["accuracy"] * 100, s=90)
        ax[0].annotate(m["name"], (m["cost"]["gflops"], m["accuracy"] * 100),
                       textcoords="offset points", xytext=(7, 5), fontsize=9)
    ax[0].set(xlabel="Compute per image (GFLOPs)", ylabel="Test accuracy (%)", title="Accuracy vs computational cost")
    ax[0].margins(0.25)
    tests = list(ROBUSTNESS_TESTS)
    width = 0.8 / len(runs)
    for k, m in enumerate(runs):
        ax[1].bar(np.arange(len(tests)) + k * width, [m["robustness_accuracy"][t] * 100 for t in tests], width,
                  label=m["name"])
    ax[1].set_xticks(np.arange(len(tests)) + 0.4 - width / 2, [t.replace(" (", "\n(") for t in tests], fontsize=8)
    ax[1].set(ylabel="Test accuracy (%)", title="Robustness to feed-style degradation", ylim=(40, 112))
    ax[1].legend(fontsize=8, loc="upper center", ncol=len(runs))
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print(f"Saved {out.with_suffix('.md')} and {out.with_suffix('.png')}")


# ============================================================================= 7. ensembles
def ensemble(args):
    """Combine runs that are already trained (their logits are averaged) into models/<name>.pt and test it."""
    members = [torch.load(MODELS / f"{name}.pt", map_location="cpu", weights_only=True) for name in args.members]
    first = members[0]
    torch.save({"members": args.members, "backbone": "vote of " + " + ".join(m["backbone"] for m in members),
                "sources": first["sources"], "data": first["data"], "augment": first["augment"], "init": "ensemble"},
               MODELS / f"{args.name}.pt")
    print(f"Ensemble '{args.name}' = " + " + ".join(args.members))
    evaluate(args)


# ============================================================================= command line
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "prepare-video", "train", "evaluate", "compare", "ensemble"])
    parser.add_argument("--members", nargs="+", help="for the ensemble command: the trained runs to combine")
    parser.add_argument("--model", default="mobilenet_v3_large", choices=list(BACKBONES))
    parser.add_argument("--name", default="detector", help="run name: models/<name>.pt and results/<name>/")
    parser.add_argument("--data", help="dataset folder: data (images, default) or data_video (video frames); "
                                       "join several with + to train on all and validate / test on the first")
    parser.add_argument("--init", help="start from the backbone of this earlier run instead of plain ImageNet")
    parser.add_argument("--teacher", help="distillation: also learn from the scores of this trained run "
                                          "(for example the ensemble), to get its accuracy in one small network")
    parser.add_argument("--no-aug", action="store_true", help="train without data augmentation (ablation)")
    parser.add_argument("--head-epochs", type=int, default=2, help="epochs with the backbone frozen")
    parser.add_argument("--epochs", type=int, default=8, help="fine-tuning epochs")
    parser.add_argument("--lr", type=float, default=5e-4, help="peak fine-tuning learning rate")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed of the training run")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    args = parser.parse_args()
    {"prepare": prepare, "prepare-video": prepare_video, "train": train, "evaluate": evaluate,
     "compare": compare, "ensemble": ensemble}[args.command](args)


if __name__ == "__main__":
    main()
