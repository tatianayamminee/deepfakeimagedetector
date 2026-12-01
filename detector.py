"""
detector.py - the shared core of the project (used by train.py and app.py).

    DeepfakeDetector   pretrained backbone + two small heads
                         fake head   : real photo (0) vs AI-generated (1)
                         source head : which generator the image most resembles
    train_transform    preprocessing + "social-feed" data augmentation
    eval_transform     preprocessing only (optionally with a fixed degradation)
    Ensemble           several trained detectors voting together
    load_detector      rebuild a trained model (or an ensemble) from a checkpoint
    analyze            one image -> probability, likely generator, Grad-CAM heat-map
    explain            the same decision one step at a time (the live "Learn" screen of the app)

Videos are handled in video.py, which runs this model on the frames of a video.
"""
import io
import random
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision import models
from torchvision import transforms as T

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics
MODELS = Path(__file__).resolve().parent / "models"


def first_model(*names):
    """The first of these runs that has been trained, as a file in models/ (the last name is the fallback)."""
    files = [MODELS / f"{name}.pt" for name in names]
    return next((f for f in files if f.exists()), files[-1])


def image_model_file():
    """The final image model: the newest vote of several networks, otherwise the single MobileNet."""
    return first_model("image_ensemble_v2", "image_ensemble", "detector")

def _resnet50(weights=None):
    """ResNet-50 with its convolutional part exposed as `.features`, like the other backbones."""
    net = models.resnet50(weights=weights)
    net.features = nn.Sequential(*list(net.children())[:-2])  # everything before pooling and the classifier
    return net


class _PatchMap(nn.Module):
    """A vision transformer whose output is arranged as a feature map [B, C, H, W], like a CNN's."""

    def __init__(self, vit):
        super().__init__()
        self.vit = vit

    def forward(self, x):
        tokens = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens:]  # drop the class token
        side = int(tokens.shape[1] ** 0.5)
        return tokens.transpose(1, 2).reshape(len(x), -1, side, side)


def _dinov2_small(weights=None):
    """DINOv2 ViT-S/14 (Oquab et al., 2023): a foundation model pretrained on 142 M images without labels."""
    import timm
    vit = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=weights is not None, img_size=IMG_SIZE)
    return SimpleNamespace(features=_PatchMap(vit))


# Backbones: name -> (constructor, channels of the last feature map). The first four are light CNNs;
# ResNet-50 and ConvNeXt-Tiny are about 20 times heavier; DINOv2 is a foundation-model vision transformer.
BACKBONES = {
    "mobilenet_v3_small": (models.mobilenet_v3_small, 576),
    "mobilenet_v3_large": (models.mobilenet_v3_large, 960),
    "mobilenet_v2": (models.mobilenet_v2, 1280),
    "efficientnet_b0": (models.efficientnet_b0, 1280),
    "resnet50": (_resnet50, 2048),
    "convnext_tiny": (models.convnext_tiny, 768),
    "dinov2_small": (_dinov2_small, 384),
}


# ----------------------------------------------------------------------------- model
class DeepfakeDetector(nn.Module):
    """Pretrained convolutional features -> global average pool -> two linear heads."""

    def __init__(self, backbone, sources, pretrained=True):
        """sources: the generators of the training set, {file-name prefix: display name}."""
        super().__init__()
        build, channels = BACKBONES[backbone]
        self.backbone_name, self.sources = backbone, dict(sources)
        self.features = build(weights="DEFAULT" if pretrained else None).features
        self.dropout = nn.Dropout(0.2)
        self.fake_head = nn.Linear(channels, 1)
        self.source_head = nn.Linear(channels, len(self.sources))

    def heads(self, feature_map):
        pooled = self.dropout(feature_map.mean(dim=(2, 3)))
        return self.fake_head(pooled).squeeze(1), self.source_head(pooled)

    def forward(self, x):
        """Returns (fake logit [B], generator logits [B, number of generators])."""
        return self.heads(self.features(x))

    def freeze_backbone(self, frozen=True):
        for p in self.features.parameters():
            p.requires_grad = not frozen


class Ensemble(nn.Module):
    """Several trained detectors that vote: their logits are averaged. Used like a single DeepfakeDetector.
    The heat-map (features / heads) comes from the first member."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.backbone_name, self.sources = "ensemble", members[0].sources
        self.features, self.heads = members[0].features, members[0].heads

    def forward(self, x):
        outputs = [member(x) for member in self.members]
        return (torch.stack([fake for fake, _ in outputs]).mean(dim=0),
                torch.stack([source for _, source in outputs]).mean(dim=0))


# ----------------------------------------------------------------------------- transforms
def degrade(img, scale=None, blur=None, jpeg=None):
    """What a social feed does to a picture: shrink it, soften it, re-compress it."""
    if scale:
        w, h = img.size
        small = img.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.BILINEAR)
        img = small.resize((w, h), Image.BICUBIC)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    if jpeg:
        buffer = io.BytesIO()
        img.save(buffer, "JPEG", quality=int(jpeg))
        img = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    return img


class FeedAugment:
    """Random version of `degrade`, applied during training."""

    def __call__(self, img):
        return degrade(
            img,
            scale=random.uniform(0.4, 0.9) if random.random() < 0.3 else None,
            blur=random.uniform(0.3, 1.5) if random.random() < 0.2 else None,
            jpeg=random.randint(30, 95) if random.random() < 0.5 else None,
        )


def eval_transform(**degradation):
    """Resize + centre crop. Pass scale= / blur= / jpeg= to test robustness."""
    steps = [T.Resize(256), T.CenterCrop(IMG_SIZE)]
    if degradation:
        steps.append(partial(degrade, **degradation))
    return T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])


def train_transform(augment=True):
    if not augment:
        return eval_transform()
    return T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.3, 1.0), ratio=(3 / 4, 4 / 3)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2, 0.02),
        FeedAugment(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


# ----------------------------------------------------------------------------- inference
def load_detector(path="models/detector.pt", device="cpu"):
    """Rebuild a trained model. An ensemble file only lists its members, which are loaded from the same folder."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if "members" in checkpoint:
        return Ensemble([load_detector(Path(path).with_name(f"{name}.pt"), device) for name in checkpoint["members"]])
    model = DeepfakeDetector(checkpoint["backbone"], checkpoint["sources"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def _prepare(image):
    """What the network is given: the picture resized and cropped to 224 x 224, and the function that turns such a
    picture into the network's input tensor."""
    crop = T.Compose([T.Resize(256), T.CenterCrop(IMG_SIZE)])(image.convert("RGB"))
    return crop, lambda picture: T.Normalize(MEAN, STD)(T.ToTensor()(picture)).unsqueeze(0)


def _grad_cam(model, x, towards_fake):
    """Grad-CAM on the last feature map (of the first network of a vote): each feature channel is weighted by how
    much it supports the verdict. Returns the map on the network's own coarse grid [h, w], the feature maps
    [channels, h, w] and how much each channel contributed [channels]."""
    feature_map = model.features(x)
    fake_logit = model.heads(feature_map)[0]
    verdict_score = fake_logit if towards_fake else -fake_logit
    gradient = torch.autograd.grad(verdict_score.sum(), feature_map)[0]
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    weighted = (weights * feature_map)[0]
    return F.relu(weighted.sum(dim=0)).detach().cpu(), feature_map[0].detach().cpu(), weighted.mean(dim=(1, 2)).detach().cpu()


def _stretch(cam):
    """The coarse map stretched smoothly to the image size, scaled to [0, 1]."""
    cam = F.interpolate(cam[None, None], size=IMG_SIZE, mode="bilinear", align_corners=False)[0, 0]
    return (cam / (cam.max() + 1e-8)).numpy()


def analyze(model, image, heatmap=True):
    """
    Classify one PIL image.

    Returns {"p_fake": probability the image is AI-generated,
             "sources": {generator name: probability},
             "heatmap": PIL image showing the regions behind the verdict (Grad-CAM)}.
    """
    device = next(model.parameters()).device
    crop, to_input = _prepare(image)
    x = to_input(crop).to(device)

    with torch.no_grad():
        fake_logit, source_logits = model(x)
    p_fake = torch.sigmoid(fake_logit).item()
    source_probs = torch.softmax(source_logits, dim=1)[0].tolist()
    result = {"p_fake": p_fake, "sources": dict(zip(model.sources.values(), source_probs)), "heatmap": None}
    if heatmap:
        result["heatmap"] = _overlay(crop, _stretch(_grad_cam(model, x, p_fake >= 0.5)[0]))
    return result


def explain(model, image):
    """
    analyze() one step at a time, for the live "Learn" screen of the app. A generator: before each step it yields
    (name of the step about to run, results so far), and at the end ("done", all results). The results are those of
    analyze() plus:
        "crop"       what the network is given (224 x 224)
        "votes"      {network name: its own probability of AI}, filled in network by network
        "channels"   the 4 feature maps that pushed most towards the verdict, as one 2 x 2 picture
        "coarse"     the Grad-CAM map on the network's own grid;   "grid": the side of that grid
        "smooth"     the same map stretched to the image size
        "damaged"    the picture after half size + JPEG 50;   "p_damaged": the probability of AI on it
    """
    from matplotlib import colormaps
    device = next(model.parameters()).device
    r = {"votes": {}}

    def picture(values, colours):  # a small map shown with visible cells
        values = (values - values.min()) / (values.max() - values.min() + 1e-8)
        pixels = (colormaps[colours](values.numpy())[..., :3] * 255).astype(np.uint8)
        return Image.fromarray(pixels).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)

    yield "crop", r
    r["crop"], to_input = _prepare(image)
    x = to_input(r["crop"]).to(device)

    outputs = []
    for member in getattr(model, "members", [model]):  # each network of the vote, one after the other
        yield f"vote:{member.backbone_name}", r
        with torch.no_grad():
            outputs.append(member(x))
        r["votes"][member.backbone_name] = torch.sigmoid(outputs[-1][0]).item()

    yield "verdict", r  # the vote: the networks' scores are averaged, exactly as Ensemble.forward does
    r["p_fake"] = torch.sigmoid(torch.stack([fake for fake, _ in outputs]).mean(dim=0)).item()
    source_logits = torch.stack([source for _, source in outputs]).mean(dim=0)
    r["sources"] = dict(zip(model.sources.values(), torch.softmax(source_logits, dim=1)[0].tolist()))

    yield "channels", r
    cam, feature_map, contribution = _grad_cam(model, x, r["p_fake"] >= 0.5)
    r["channels"] = Image.new("RGB", (2 * IMG_SIZE + 6, 2 * IMG_SIZE + 6), "white")
    for k, channel in enumerate(torch.topk(contribution, 4).indices):
        r["channels"].paste(picture(feature_map[channel], "viridis"), ((k % 2) * (IMG_SIZE + 6), (k // 2) * (IMG_SIZE + 6)))

    yield "coarse", r
    r["coarse"], r["grid"] = picture(cam, "jet"), cam.shape[0]

    yield "smooth", r
    smooth = _stretch(cam)
    r["smooth"] = picture(torch.from_numpy(smooth), "jet")

    yield "heatmap", r
    r["heatmap"] = _overlay(r["crop"], smooth)

    yield "damaged", r
    r["damaged"] = degrade(r["crop"], scale=0.5, jpeg=50)

    yield "check", r
    with torch.no_grad():
        r["p_damaged"] = torch.sigmoid(model(to_input(r["damaged"]).to(device))[0]).item()
    yield "done", r


def _overlay(image, cam, strength=0.5):
    """Blend a [0, 1] heat-map over an image (blue = ignored, red = decisive)."""
    from matplotlib import colormaps
    colour = colormaps["jet"](cam)[..., :3]
    base = np.asarray(image, dtype=np.float32) / 255.0
    alpha = strength * cam[..., None]
    blended = (1 - alpha) * base + alpha * colour
    return Image.fromarray((blended * 255).astype(np.uint8)).resize((2 * IMG_SIZE, 2 * IMG_SIZE), Image.BICUBIC)
