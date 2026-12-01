"""
compare_existing.py - test EXISTING published detectors (state of the art, from GitHub) next to our models.

Images - NPR, "Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake
Detection" (Tan et al., CVPR 2024), https://github.com/chuangchuangtan/NPR-DeepfakeDetection
    AI generators build images by "up-sampling" (making a small image bigger), which leaves a tiny repeating
    pattern between neighbouring pixels. NPR looks only at that pixel-level pattern.

Video - D3, "Training-Free AI-Generated Video Detection Using Second-Order Features" (Zheng et al., ICCV 2025),
https://github.com/Zig-HS/D3
    D3 trains nothing. It passes 16 frames through a pretrained video encoder (X-CLIP) and measures how
    irregularly the frame features change over time; AI videos move too smoothly, real ones are more irregular.

    python compare_existing.py                  NPR vs our image model on the 12 example images
    python compare_existing.py --test           same on the 2,000 test images (needs data/)
    python compare_existing.py --video          D3 vs our video model on the example clips
    python compare_existing.py --video --test   same on the unseen test videos (needs data_video/_download)

The --test runs write results/existing_vs_ours(.json/.png) and results/existing_vs_ours_video(.json/.png).
The code of both detectors is downloaded into external/ by scripts/setup_sota_image.sh and setup_sota_video.sh.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from detector import analyze, eval_transform, image_model_file, load_detector
from video import video_model_file, video_seconds

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
NPR_DIR, NPR_URL = ROOT / "external" / "NPR-DeepfakeDetection", "https://github.com/chuangchuangtan/NPR-DeepfakeDetection"
D3_DIR, D3_URL = ROOT / "external" / "D3", "https://github.com/Zig-HS/D3"
NPR, D3, OURS = "NPR (CVPR 2024)", "D3 (ICCV 2025)", "Ours"


def clone(url, folder):
    if not folder.exists():
        folder.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", url, str(folder)], check=True)


# ============================================================================= images: NPR
def load_npr():
    """Download the NPR code + weights from GitHub (once) and build the model."""
    clone(NPR_URL, NPR_DIR)
    sys.path.insert(0, str(NPR_DIR))
    from networks.resnet import resnet50  # NPR's own model code
    model = resnet50(num_classes=1)
    state = torch.load(NPR_DIR / "NPR.pth", map_location="cpu")
    state = state.get("model", state)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return model.eval()


# NPR's own test settings: resize to 256 x 256, ImageNet normalisation.
NPR_INPUT = T.Compose([T.Resize((256, 256)), T.ToTensor(),
                       T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def npr_probability(npr, image):
    """NPR's probability that a PIL image is AI-generated."""
    with torch.no_grad():
        return torch.sigmoid(npr(NPR_INPUT(image.convert("RGB"))[None])).item()


def compare_images(use_test):
    if use_test:
        files = [(p, "real") for p in sorted((ROOT / "data" / "test" / "real").glob("*"))]
        files += [(p, "AI") for p in sorted((ROOT / "data" / "test" / "fake").glob("*"))]
        if not files:
            raise SystemExit("data/test is empty: run  python train.py prepare  first.")
    else:
        files = [(p, "real" if "_real" in p.name else "AI") for p in sorted((ROOT / "examples").glob("*.jpg"))]

    npr, ours = load_npr(), load_detector(image_model_file())
    rows = []
    for path, truth in files:
        image = Image.open(path).convert("RGB")
        start = time.perf_counter()
        p_npr = npr_probability(npr, image)
        ms_npr = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        p_ours = analyze(ours, image, heatmap=False)["p_fake"]
        ms_ours = (time.perf_counter() - start) * 1000
        rows.append({"image": path.name, "truth": truth, "npr": p_npr, "ours": p_ours, "ms_npr": ms_npr, "ms_ours": ms_ours})
        if not use_test:
            print(f"  {path.name:22s} truth {truth:4s} | NPR says {'AI  ' if p_npr >= 0.5 else 'real'} ({p_npr:6.1%}) | "
                  f"ours says {'AI  ' if p_ours >= 0.5 else 'real'} ({p_ours:6.1%})")

    def score(key):
        correct = [(r[key] >= 0.5) == (r["truth"] == "AI") for r in rows]
        real = [c for c, r in zip(correct, rows) if r["truth"] == "real"]
        fake = [c for c, r in zip(correct, rows) if r["truth"] == "AI"]
        return {"accuracy": sum(correct) / len(rows), "real_correct": sum(real) / len(real),
                "ai_caught": sum(fake) / len(fake)}

    median = lambda xs: sorted(xs)[len(xs) // 2]
    summary = {
        "images": len(rows), "set": "2,000 test images" if use_test else "12 example images",
        NPR: {**score("npr"), "params_millions": sum(p.numel() for p in npr.parameters()) / 1e6,
              "file_mb": (NPR_DIR / "NPR.pth").stat().st_size / 1e6,
              "cpu_ms_per_image": median([r["ms_npr"] for r in rows]),
              "trained_on": "ProGAN images (4 classes), PNG files"},
        OURS: {**score("ours"), "params_millions": sum(p.numel() for p in ours.parameters()) / 1e6,
               "file_mb": sum(p.numel() for p in ours.parameters()) * 4 / 1e6,
               "cpu_ms_per_image": median([r["ms_ours"] for r in rows]),
               "trained_on": "Defactify (MS COCO + 5 diffusion generators), JPEG + augmentation",
               "model": image_model_file().stem},
    }
    if use_test:  # the 12 examples are only printed; the test run is the result that is kept
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "existing_vs_ours.json").write_text(json.dumps({"summary": summary}, indent=1))
        plot(summary, [NPR, OURS], RESULTS / "existing_vs_ours.png",
             [("accuracy", "Accuracy"), ("real_correct", "Real photos\ncorrectly called real"), ("ai_caught", "AI images caught")])
    for name in (NPR, OURS):
        s = summary[name]
        print(f"{name:26s} accuracy {s['accuracy']:6.1%}  real correct {s['real_correct']:6.1%}  "
              f"AI caught {s['ai_caught']:6.1%}  {s['params_millions']:.1f} M params  {s['cpu_ms_per_image']:.0f} ms")


# ============================================================================= video: D3
D3_FPS, D3_FRAMES = 8, 16  # D3's own protocol: frames taken at 8 per second, the first 16 (two seconds) are used


def load_d3(device="cpu"):
    """Download the D3 code from GitHub (once) and build its model with its default encoder (X-CLIP)."""
    clone(D3_URL, D3_DIR)
    sys.path.insert(0, str(D3_DIR))
    from models import D3_model  # D3's own model code
    return D3_model(encoder_type="XCLIP-16", loss_type="l2").to(device).eval()


def d3_check(d3, path, start=0.0):
    """Run D3 on one clip exactly as its authors do. Returns (score, 4 of the frames it looked at).
    The higher the score, the more irregular the motion, the more "real".
    With d3=None only the frames are extracted (the score is NaN): used to re-test our model on D3's frames."""
    if not shutil.which("ffmpeg"):
        raise SystemExit("D3 extracts frames with ffmpeg. Install it first (Mac: brew install ffmpeg).")
    with tempfile.TemporaryDirectory() as folder:
        # D3's own extraction (utils/video2frame.py): 3 seconds at 8 frames per second, saved as JPEG files
        subprocess.run(["ffmpeg", "-loglevel", "quiet", "-y", "-ss", f"{start:.3f}", "-t", "3", "-i", str(path),
                        "-vf", f"fps={D3_FPS}", f"{folder}/%d.jpg"], check=True)
        files = sorted(Path(folder).glob("*.jpg"), key=lambda f: int(f.stem))[:D3_FRAMES]
        if len(files) < 8:
            raise ValueError("D3 needs at least one second of video.")
        seen = [Image.open(files[i]).convert("RGB") for i in np.linspace(0, len(files) - 1, 4).round().astype(int)]
        if d3 is None:
            return float("nan"), seen
        from data.datasets import read_video, set_preprocessing  # D3's own loading and preprocessing
        frames = read_video(folder, set_preprocessing(None, None))  # first 16 frames, centre crop, 224 x 224
    with torch.no_grad():
        score = d3(frames[None].float().to(next(d3.parameters()).device))[2].item()
    return score, seen


def d3_threshold():
    """Scores below this are called AI. Chosen on the validation videos by the last --video --test run."""
    saved = RESULTS / "existing_vs_ours_video.json"
    return json.loads(saved.read_text())["summary"][D3]["threshold"] if saved.exists() else None


def ours_on_frames(ours, frames):
    """Our video model on the same clip: average probability over the 4 frames."""
    batch = torch.stack([eval_transform()(frame) for frame in frames])
    with torch.no_grad():
        return torch.sigmoid(ours(batch.to(next(ours.parameters()).device))[0]).mean().item()


def test_video_windows(split):
    """[(video file, start time, label, source)] for the DeepAction actions of one split: every AI clip from
    its start, and 30 windows spread over each (long) real video."""
    from train import VIDEO_DATA, VIDEO_FOLDERS, video_action_split
    cache = VIDEO_DATA / "_download"
    if not (cache / "Pexels").exists():
        raise SystemExit("data_video/_download is missing: run  python train.py prepare-video  first.")
    items = []
    for action, action_split in video_action_split(cache).items():
        if action_split != split:
            continue
        for folder, key in VIDEO_FOLDERS.items():
            for clip in sorted((cache / folder / action).glob("*.mp4")):
                if key == "real":
                    last = max(0.0, video_seconds(clip) - D3_FRAMES / D3_FPS)
                    items += [(clip, float(s), 0, "real") for s in np.linspace(0, last, 30)]
                else:
                    items.append((clip, 0.0, 1, key))
    return items


def score_windows(items, d3, ours, label):
    """D3 score and our probability for every window. Returns (d3 scores, our probabilities, seconds per window)."""
    d3_scores, our_probs, timing = np.full(len(items), np.nan), np.full(len(items), np.nan), [0.0, 0.0]
    for i, (clip, start, _, _) in enumerate(items):
        try:
            t0 = time.perf_counter()
            d3_scores[i], frames = d3_check(d3, clip, start)
            t1 = time.perf_counter()
            our_probs[i] = ours_on_frames(ours, frames)
            timing[0] += t1 - t0
            timing[1] += time.perf_counter() - t1
        except ValueError:
            pass  # clip shorter than one second
        if (i + 1) % 100 == 0 or i + 1 == len(items):
            print(f"  {label}: {i + 1}/{len(items)} clips", flush=True)
    return d3_scores, our_probs, [t / len(items) for t in timing]


def compare_videos(use_test, reuse_d3=False):
    from sklearn.metrics import roc_auc_score
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    ours = load_detector(video_model_file(), device)
    saved = RESULTS / "existing_vs_ours_video.json"
    if reuse_d3 and use_test and saved.exists():
        # D3 does not depend on our model: keep its saved results and re-test only our model, on D3's frames
        summary = json.loads(saved.read_text())["summary"]
        test = test_video_windows("test")
        _, probs, (_, seconds) = score_windows(test, None, ours, "test")
        keep = ~np.isnan(probs)
        y, pred = np.array([label for _, _, label, _ in test])[keep], probs[keep] >= 0.5
        source = np.array([s for _, _, _, s in test])[keep]
        summary[OURS] = {"accuracy": float((pred == y).mean()), "real_correct": float((~pred[y == 0]).mean()),
                         "ai_caught": float(pred[y == 1].mean()), "roc_auc": float(roc_auc_score(y, probs[keep])),
                         "ai_caught_by_generator": {k: float(pred[source == k].mean()) for k in sorted(set(source) - {"real"})},
                         "seconds_per_clip": seconds, "params_millions": sum(p.numel() for p in ours.parameters()) / 1e6,
                         "trained_on": summary[OURS]["trained_on"]}
        return save_video_summary(summary)
    d3 = load_d3(device)

    if not use_test:  # example clips: print what each detector says
        threshold = d3_threshold()
        for clip in sorted((ROOT / "examples" / "videos").glob("*.mp4")):
            score, frames = d3_check(d3, clip)
            p_ours = ours_on_frames(ours, frames)
            d3_says = "no threshold yet" if threshold is None else "AI  " if score < threshold else "real"
            print(f"  {clip.name:22s} | D3 score {score:.4f} -> {d3_says} | ours says "
                  f"{'AI  ' if p_ours >= 0.5 else 'real'} ({p_ours:6.1%})")
        print("(first two seconds of each clip; D3 calls a clip AI when its score is below "
              f"{'the threshold' if threshold is None else f'{threshold:.4f}'})")
        return

    # D3 gives a score, not a decision: its threshold is chosen on the validation videos, then used on the test videos.
    val = test_video_windows("val")
    val_d3, _, _ = score_windows(val, d3, ours, "validation")
    val_y = np.array([label for _, _, label, _ in val])
    keep = ~np.isnan(val_d3)
    candidates = np.unique(val_d3[keep])
    threshold = float(candidates[np.argmax([((val_d3[keep] < t) == val_y[keep]).mean() for t in candidates])])

    test = test_video_windows("test")
    test_d3, test_ours, (s_d3, s_ours) = score_windows(test, d3, ours, "test")
    keep = ~np.isnan(test_d3)
    y = np.array([label for _, _, label, _ in test])[keep]
    source = np.array([s for _, _, _, s in test])[keep]
    decisions = {D3: test_d3[keep] < threshold, OURS: test_ours[keep] >= 0.5}
    ai_scores = {D3: -test_d3[keep], OURS: test_ours[keep]}

    def score(name):
        pred = decisions[name]
        return {"accuracy": float((pred == y).mean()), "real_correct": float((~pred[y == 0]).mean()),
                "ai_caught": float(pred[y == 1].mean()), "roc_auc": float(roc_auc_score(y, ai_scores[name])),
                "ai_caught_by_generator": {k: float(pred[source == k].mean()) for k in sorted(set(source) - {"real"})}}

    summary = {
        "clips": int(keep.sum()), "set": f"{int(keep.sum())} test clips (20 unseen actions)",
        D3: {**score(D3), "threshold": threshold, "seconds_per_clip": s_d3,
             "params_millions": sum(p.numel() for p in d3.parameters()) / 1e6,
             "trained_on": "nothing (training-free); X-CLIP encoder pretrained on Kinetics-400"},
        OURS: {**score(OURS), "seconds_per_clip": s_ours,
               "params_millions": sum(p.numel() for p in ours.parameters()) / 1e6,
               "trained_on": "DeepAction video frames (70 other actions) + Defactify images"},
    }
    save_video_summary(summary)


def save_video_summary(summary):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "existing_vs_ours_video.json").write_text(json.dumps({"summary": summary}, indent=1))
    plot(summary, [D3, OURS], RESULTS / "existing_vs_ours_video.png",
         [("accuracy", "Accuracy"), ("real_correct", "Real clips\ncorrectly called real"), ("ai_caught", "AI clips caught")])
    for name in (D3, OURS):
        s = summary[name]
        print(f"{name:26s} accuracy {s['accuracy']:6.1%}  real correct {s['real_correct']:6.1%}  AI caught "
              f"{s['ai_caught']:6.1%}  AUC {s['roc_auc']:.3f}  {s['params_millions']:.1f} M params  "
              f"{s['seconds_per_clip'] * 1000:.0f} ms per clip")
        print("   AI caught by generator: " + ", ".join(f"{k} {v:.0%}" for k, v in s["ai_caught_by_generator"].items()))


# ============================================================================= figure
def plot(summary, names, path, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
    width = 0.36
    for i, (name, colour) in enumerate(zip(names, ["#9aa5b1", "#2f6fdf"])):
        values = [summary[name][k] for k, _ in metrics]
        bars = ax.bar([x + (i - 0.5) * width for x in range(len(metrics))], values, width, label=name, color=colour)
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in values], padding=2, fontsize=9)
    ax.set_xticks(range(len(metrics)), [label for _, label in metrics])
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title(f"Existing detector vs ours, on the same {summary['set']}")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", action="store_true", help="compare the video detectors (D3 vs ours)")
    parser.add_argument("--test", action="store_true", help="use the test set instead of the examples")
    parser.add_argument("--reuse-d3", action="store_true", help="with --video --test: keep D3's saved results and "
                        "re-test only our video model (after it was retrained)")
    args = parser.parse_args()
    compare_videos(args.test, args.reuse_d3) if args.video else compare_images(args.test)
