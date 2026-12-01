"""
experiments/motion_gru.py - does adding motion (a GRU, an RNN) improve our frame-only video model?

For every clip: 16 frames at 8 per second (two seconds).
  frames only : our video model's fake logit on each frame, averaged                  (what the application uses)
  motion only : a GRU over the frame features of the IMAGE model (which never saw these videos) and their changes
  fused       : logistic regression on the two, fitted on the validation clips

    python experiments/motion_gru.py        needs data_video/_download; writes results/motion_experiment.txt

Result on the 1,040 test clips: frames only 90.9%, motion only 87.7%, fused 89.4%. Motion did not help, so the
application keeps the frame-only model.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from compare_existing import test_video_windows  # noqa: E402  (clip list of a split: file, start, label, source)
from detector import eval_transform, load_detector  # noqa: E402

CACHE = PROJECT / "data_video"  # extracted features are cached here (not committed)
FRAMES, FPS = 16, 8


def read_windows(path, starts):
    """For each start time: 16 frames at 8 per second (RGB PIL, short side 256), in one pass through the video."""
    import cv2
    video = cv2.VideoCapture(str(path))
    fps, total = video.get(cv2.CAP_PROP_FPS) or 25.0, int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = {}
    for w, start in enumerate(starts):
        for k in range(FRAMES):
            index = min(total - 1, round((start + k / FPS) * fps))
            wanted.setdefault(index, []).append((w, k))
    windows = [[None] * FRAMES for _ in starts]
    for index in range(max(wanted) + 1):
        if not video.grab():
            break
        if index in wanted:
            ok, frame = video.retrieve()
            if ok:
                scale = 256 / min(frame.shape[:2])
                if scale < 1:
                    frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
                                       interpolation=cv2.INTER_AREA)
                image = Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]))
                for w, k in wanted[index]:
                    windows[w][k] = image
    video.release()
    for frames in windows:  # a frame that could not be read repeats the previous one
        for k in range(FRAMES):
            if frames[k] is None:
                frames[k] = frames[k - 1] if k and frames[k - 1] is not None else next(f for f in frames if f is not None)
    return windows


@torch.no_grad()
def extract(split, image_model, video_model, device):
    cache = CACHE / f"motion_features_{split}.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        return data["features"], data["frame_logits"], data["labels"], data["sources"]
    items = test_video_windows(split)
    by_file = {}
    for i, (clip, start, _, _) in enumerate(items):
        by_file.setdefault(clip, []).append((i, start))
    features = np.zeros((len(items), FRAMES, 960), dtype=np.float16)
    frame_logits = np.zeros((len(items), FRAMES), dtype=np.float32)
    transform = eval_transform()

    def load(entry):
        clip, entries = entry
        windows = read_windows(clip, [s for _, s in entries])
        return [(i, torch.stack([transform(f) for f in frames])) for (i, _), frames in zip(entries, windows)]

    t0, done = time.time(), 0
    with ThreadPoolExecutor(6) as pool:
        for loaded in pool.map(load, by_file.items()):
            for i, batch in loaded:
                batch = batch.to(device)
                features[i] = image_model.features(batch).mean(dim=(2, 3)).cpu().numpy()
                frame_logits[i] = video_model(batch)[0].cpu().numpy()
            done += 1
            if done % 200 == 0 or done == len(by_file):
                print(f"  {split}: {done}/{len(by_file)} videos, {time.time() - t0:.0f}s", flush=True)
    labels = np.array([label for _, _, label, _ in items])
    sources = np.array([s for _, _, _, s in items])
    np.savez(cache, features=features, frame_logits=frame_logits, labels=labels, sources=sources)
    return features, frame_logits, labels, sources


class MotionHead(nn.Module):
    """A GRU (an RNN) that reads the frame features of a clip and how they change from frame to frame."""

    def __init__(self, features=960, hidden=64):
        super().__init__()
        self.reduce = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * features, 128), nn.ReLU())
        self.gru = nn.GRU(128, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, f):
        change = torch.diff(f, dim=1, prepend=f[:, :1])
        h, _ = self.gru(self.reduce(torch.cat([f, change], dim=2)))
        return self.out(h.mean(dim=1)).squeeze(1)


def accuracy_auc(score, y):
    from sklearn.metrics import roc_auc_score
    return float(((score >= 0) == y).mean()), float(roc_auc_score(y, score))


if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    image_model = load_detector(PROJECT / "models" / "detector.pt", device)
    video_model = load_detector(PROJECT / "models" / "video_detector.pt", device)
    data = {split: extract(split, image_model, video_model, device) for split in ("val", "test", "train")}

    torch.manual_seed(490)
    f_train, _, y_train, _ = data["train"]
    f_val, logit_val, y_val, _ = data["val"]
    f_test, logit_test, y_test, src_test = data["test"]
    as_tensor = lambda a: torch.from_numpy(a.astype(np.float32))
    x_train, t_train = as_tensor(f_train), as_tensor(y_train)
    x_val, x_test = as_tensor(f_val), as_tensor(f_test)

    head = MotionHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    best_auc, best_state = 0, None
    for epoch in range(40):
        head.train()
        order = torch.randperm(len(x_train))
        for i in range(0, len(order), 64):
            idx = order[i:i + 64]
            loss = nn.functional.binary_cross_entropy_with_logits(head(x_train[idx]), t_train[idx])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        head.eval()
        with torch.no_grad():
            acc, auc = accuracy_auc(head(x_val).numpy(), y_val)
        if auc > best_auc:
            best_auc, best_state = auc, {k: v.clone() for k, v in head.state_dict().items()}
        if epoch % 5 == 4:
            print(f"  epoch {epoch + 1:2d}: validation accuracy {acc:.3f}, AUC {auc:.3f}", flush=True)
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        motion_val, motion_test = head(x_val).numpy(), head(x_test).numpy()
    frame_val, frame_test = logit_val.mean(axis=1), logit_test.mean(axis=1)

    from sklearn.linear_model import LogisticRegression
    fuse = LogisticRegression().fit(np.stack([frame_val, motion_val], axis=1), y_val)
    fused_test = fuse.decision_function(np.stack([frame_test, motion_test], axis=1))
    # the single streams get their own threshold from validation as well, so the comparison is fair
    shift = lambda val, y: LogisticRegression().fit(val[:, None], y)
    calibrated = {"frames only (what we have)": shift(frame_val, y_val).decision_function(frame_test[:, None]),
                  "motion only (GRU)": shift(motion_val, y_val).decision_function(motion_test[:, None]),
                  "frames + motion (fused)": fused_test}
    report = [f"Test clips: {len(y_test)} ({int((y_test == 0).sum())} real, {int((y_test == 1).sum())} AI), "
              f"16 frames at 8 per second each"]
    for name, score in calibrated.items():
        acc, auc = accuracy_auc(score, y_test)
        pred = score >= 0
        per = ", ".join(f"{k} {pred[src_test == k].mean():.0%}" for k in sorted(set(src_test) - {"real"}))
        report.append(f"{name:28s} accuracy {acc:.3f}  AUC {auc:.4f}  real correct {(~pred[y_test == 0]).mean():.1%}  "
                      f"AI caught {pred[y_test == 1].mean():.1%}")
        report.append(f"     AI caught by generator: {per}")
    print("\n".join(report))
    (PROJECT / "results" / "motion_experiment.txt").write_text("\n".join(report) + "\n")
