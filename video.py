"""
video.py - check a video, not only a single picture.

A video is a series of pictures (frames). This file:
  1. takes frames from the video (by default one frame per second, at least 8),
  2. runs the detector on each frame,
  3. counts how many frames look AI-generated and gives one verdict for the whole video:
       60% or more of the frames look AI  -> AI-GENERATED
       20% to 60%                         -> PARTLY AI-GENERATED (some segments look fake)
       less than 20%                      -> REAL VIDEO
     (counting frames instead of averaging means a video that is only partly fake is still caught),
  4. draws a graph of "% AI" over time, so you can see WHERE in the video it looks fake.

    python video.py my_video.mp4                 check one video from the command line
    python video.py my_video.mp4 --every 0.5     two frames per second

It uses the video model (models/video_detector.pt, trained on frames of real and AI-generated videos). If that
file is missing it falls back to the image model. The same function is used by the "Video" tab of app.py.

Limitation: each frame is checked on its own, so problems BETWEEN frames (flicker, a face that changes) are not
seen. We tested adding motion with a GRU (an RNN) that reads the sequence of frames, and it did not improve the
result on this data (experiments/motion_gru.py).

The main test score judges a clip by the AVERAGE score of its frames. The counting rule above is tested on the
same clips too: `python train.py evaluate --name video_detector` reports both.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from detector import analyze, eval_transform, first_model, load_detector

ROOT = Path(__file__).resolve().parent
UNCERTAIN_BAND = 0.15  # same rule as app.py: 35-65% is "uncertain"
AI_SHARE, PARTLY_SHARE = 0.6, 0.2  # share of AI-looking frames for the two video verdicts


def video_model_file():
    """The final video model: the newest one that has been trained, otherwise the image model."""
    return first_model("video_detector", "detector")


def read_frames(path, n=16, short_side=256):
    """n evenly spaced frames of a video as PIL images (shrunk to `short_side`), with their times in seconds."""
    import cv2
    video = cv2.VideoCapture(str(path))
    total, fps = int(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.get(cv2.CAP_PROP_FPS) or 25.0
    if total <= 0:
        raise ValueError(f"This file could not be read as a video: {Path(path).name}")
    wanted = sorted({int(i) for i in np.linspace(0, total - 1, n + 2)[1:-1]})  # skip the very first / last frame
    frames, times = [], []

    def keep(ok, frame, index):
        if ok:
            scale = short_side / min(frame.shape[:2])
            if scale < 1:  # shrink at once: a 4K frame takes 25 MB, the model only needs 256 pixels
                size = (round(frame.shape[1] * scale), round(frame.shape[0] * scale))
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1])))  # BGR -> RGB
            times.append(index / fps)

    if total < 30 * len(wanted):  # many frames of a short video: one pass is much faster than seeking
        for index in range(wanted[-1] + 1):
            if not video.grab():
                break
            if index in wanted:
                keep(*video.retrieve(), index)
    else:  # a few frames of a long video: jump to each one
        for index in wanted:
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            keep(*video.read(), index)
    video.release()
    if not frames:
        raise ValueError(f"No picture could be read from this video: {Path(path).name}")
    return frames, times


def video_seconds(path):
    import cv2
    video = cv2.VideoCapture(str(path))
    seconds = video.get(cv2.CAP_PROP_FRAME_COUNT) / (video.get(cv2.CAP_PROP_FPS) or 25.0)
    video.release()
    return seconds


def analyze_video(model, path, every_seconds=1.0, max_frames=60):
    """
    Returns {"p_fake": average probability over the frames,
             "share_ai": share of frames with probability >= 50%,
             "verdict": "AI-GENERATED" / "PARTLY AI-GENERATED" / "REAL VIDEO",
             "times": [seconds], "scores": [probability per frame],
             "sources": {generator name: probability, averaged over the frames},
             "most_suspicious": (time, heat-map of the frame with the highest score),
             "plot": PIL image of the score-over-time graph}.
    """
    n = int(min(max_frames, max(8, round(video_seconds(path) / every_seconds))))
    frames, times = read_frames(path, n)
    device = next(model.parameters()).device
    with torch.no_grad():
        fake_logit, source_logits = model(torch.stack([eval_transform()(f) for f in frames]).to(device))
    scores = torch.sigmoid(fake_logit).cpu().tolist()
    source_probs = torch.softmax(source_logits, dim=1).mean(dim=0).tolist()
    p_fake = sum(scores) / len(scores)
    share_ai = sum(s >= 0.5 for s in scores) / len(scores)
    worst = max(range(len(scores)), key=scores.__getitem__)
    return {"p_fake": p_fake, "share_ai": share_ai, "verdict": verdict_text(share_ai),
            "times": times, "scores": scores, "sources": dict(zip(model.sources.values(), source_probs)),
            "most_suspicious": (times[worst], analyze(model, frames[worst])["heatmap"]),
            "plot": score_plot(times, scores, p_fake)}


def verdict_text(share_ai):
    if share_ai >= AI_SHARE:
        return "AI-GENERATED"
    if share_ai >= PARTLY_SHARE:
        return "PARTLY AI-GENERATED"
    return "REAL VIDEO"


def score_plot(times, scores, p_fake):
    """Line graph: probability of being AI-generated for each checked frame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, ax = plt.subplots(figsize=(8, 3), dpi=110)
    ax.axhspan(0.5 - UNCERTAIN_BAND, 0.5 + UNCERTAIN_BAND, color="#f2c94c", alpha=0.25, label="uncertain zone")
    ax.plot(times, scores, marker="o", color="#c0392b" if p_fake >= 0.5 else "#17804d", lw=2)
    ax.axhline(p_fake, ls="--", color="#555", lw=1, label=f"average = {p_fake:.0%}")
    ax.set(ylim=(-0.02, 1.02), xlabel="time in the video (seconds)", ylabel="probability AI",
           title="Each dot = one frame checked by the detector")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check whether a video is AI-generated, frame by frame.")
    parser.add_argument("video")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between two checked frames")
    parser.add_argument("--model", default=str(video_model_file()))
    args = parser.parse_args()
    result = analyze_video(load_detector(args.model), args.video, args.every)
    for t, s in zip(result["times"], result["scores"]):
        print(f"  t = {t:5.1f} s   probability AI = {s:6.1%}")
    print(f"Verdict: {result['verdict']}  ({result['share_ai']:.0%} of {len(result['scores'])} frames look AI, "
          f"average probability {result['p_fake']:.1%})")
    out = Path(args.video).with_suffix(".scores.png")
    result["plot"].save(out)
    print(f"Graph saved to {out}")
