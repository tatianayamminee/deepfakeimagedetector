"""
app.py - the demo screens.

    One image                  our image detector: is this image real or AI-generated?
    Learn                      how the detector decides, step by step, on an image you upload
    Two images                 our image detector: two images side by side
    Video                      our video detector: frames are checked one by one (see video.py)
    State of the art: images   NPR (CVPR 2024, from GitHub) next to our image model
    State of the art: video    D3 (ICCV 2025, from GitHub) next to our video model

    python app.py                     our application: images and video in one website, http://127.0.0.1:7860
    python app.py --show all          our application plus the two state-of-the-art screens, as tabs
    python app.py --show sota-video   one screen only: one-image, image, video, learn, sota-image or sota-video
    python app.py --share             also create a public link, and show its QR code on this computer so that
                                      people can open the demo on their phones (also needed on Colab)

The scripts in scripts/ start them (demo_ours.sh, demo_sota_image.sh, demo_sota_video.sh).
"""
import argparse
import base64
import io
import json
import time
import webbrowser
from pathlib import Path

import gradio as gr

from detector import analyze, explain, image_model_file, load_detector
from video import analyze_video, video_model_file, video_seconds

try:  # iPhones often store photos as HEIC files; with this library they open like any other picture
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
MODEL_FILE = image_model_file()
if not MODEL_FILE.exists():
    raise SystemExit("models/detector.pt not found. Train it first:  python train.py train")
# The models are small enough for the CPU to be fast enough in a live demo.
MODEL = load_detector(MODEL_FILE, device="cpu")
VIDEO_MODEL = load_detector(video_model_file(), device="cpu")
EXISTING = {}  # the state-of-the-art models, loaded the first time their screen is used
PUBLIC_URL = None  # the public link of the demo, set when the app is started with --share

UNCERTAIN_BAND = 0.15  # probabilities within 50% +/- this are reported as "uncertain"

CSS = """
.verdict {border-radius: 14px; padding: 16px 18px; font-family: system-ui, sans-serif;}
.summary .bars {margin-top: 6px;}
.verdict, .verdict * {color: #fff !important;}
.verdict.real {background: #17804d;} .verdict.fake {background: #c0392b;} .verdict.unsure {background: #b7791f;}
.verdict .who {font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; opacity: .9;}
.verdict .tag {font-size: 26px; font-weight: 800; letter-spacing: .5px;}
.verdict .pct {font-size: 15px; margin-top: 2px; opacity: .95;}
.verdict .bar {height: 8px; border-radius: 4px; background: rgba(255,255,255,.3); margin: 10px 0 8px;}
.verdict .bar div {height: 100%; border-radius: 4px; background: #fff;}
.verdict .meta {font-size: 14px; opacity: .95;}
.summary {text-align: center; font-size: 20px; font-weight: 700; padding: 12px; border-radius: 12px;
          border: 2px solid var(--border-color-primary);}
.empty {text-align: center; opacity: .6; padding: 22px;}
.flow {display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 6px 0 2px;}
.flow div {border: 2px solid var(--border-color-primary); border-radius: 10px; padding: 8px 12px; font-weight: 600;}
.flow span {font-size: 20px; opacity: .6;}
.bars .row {display: grid; grid-template-columns: 150px 1fr 56px; align-items: center; gap: 10px; margin: 6px 0;}
.bars .track {height: 12px; border-radius: 6px; background: var(--border-color-primary);}
.bars .track div {height: 100%; border-radius: 6px;}
.bars b {text-align: right;}
.phone {display: flex; flex-wrap: wrap; align-items: center; gap: 28px; padding: 4px;}
.phone img {width: 300px; height: 300px; background: #fff; padding: 8px; border-radius: 12px;}
.phone b {display: block; font-size: 28px; margin-bottom: 10px;}
.phone span {font-size: 22px; font-family: ui-monospace, monospace; word-break: break-all;}
"""


# ----------------------------------------------------------------------------- shared
def card(style, tag, line, fill, meta="", who=""):
    """One coloured verdict card. style: real / fake / unsure; fill: 0..1 for the bar."""
    return (f'<div class="verdict {style}">' + (f'<div class="who">{who}</div>' if who else "")
            + f'<div class="tag">{tag}</div><div class="pct">{line}</div>'
            f'<div class="bar"><div style="width:{fill * 100:.1f}%"></div></div><div class="meta">{meta}</div></div>')


def generator_line(sources):
    generator, share = max(sources.items(), key=lambda kv: kv[1])
    return (f"Looks most like <b>{generator}</b> ({share:.0%} match)" if share >= 0.5 else
            f"No clear generator fingerprint (closest: {generator}, {share:.0%})")


def image_card(p, sources=None, who=""):
    """Card for one image from its probability of being AI-generated."""
    if p is None:
        return '<div class="empty">No image</div>'
    is_fake = p >= 0.5
    if abs(p - 0.5) < UNCERTAIN_BAND:
        style, tag = "unsure", f"UNCERTAIN (leaning {'AI' if is_fake else 'real'})"
    else:
        style, tag = ("fake", "AI-GENERATED") if is_fake else ("real", "REAL PHOTO")
    meta = generator_line(sources) if is_fake and sources else "" if not sources else "No generator fingerprint found."
    return card(style, tag, f"Probability of being AI-generated: <b>{p:.1%}</b>", p, meta, who)


def video_card(r, who=""):
    """Card for one video analysed by video.analyze_video."""
    style = {"AI-GENERATED": "fake", "PARTLY AI-GENERATED": "unsure", "REAL VIDEO": "real"}[r["verdict"]]
    line = (f'<b>{r["share_ai"]:.0%}</b> of the {len(r["scores"])} checked frames look AI-generated '
            f'(average probability {r["p_fake"]:.1%})')
    meta = generator_line(r["sources"]) if r["share_ai"] >= 0.2 else "No generator fingerprint found."
    return card(style, r["verdict"], line, r["share_ai"], meta, who)


def network_name(backbone):
    """mobilenet_v3_large -> MobileNetV3-Large, dinov2_small -> DINOv2 ViT-S, ..."""
    return backbone.replace("dinov2_small", "DINOv2 ViT-S").replace("resnet50", "ResNet-50") \
        .replace("mobilenet_v", "MobileNetV").replace("efficientnet_b", "EfficientNet-B") \
        .replace("_large", "-Large").replace("_small", "-Small")


def model_facts(run, unit):
    """One line of test-set facts, read from the last evaluation of a run."""
    metrics_file = ROOT / "results" / run / "metrics.json"
    if not metrics_file.exists():
        return ""
    m = json.loads(metrics_file.read_text())
    backbone = network_name(m["backbone"])
    score = (f"{m['clip_level']['accuracy']:.1%} of {m['clip_level']['clips']} unseen clips correct"
             if m.get("clip_level") else f"test accuracy {m['accuracy']:.1%} on {m['test_images']} unseen {unit}")
    return (f"Model: {backbone} ({m['cost']['params_millions']:.1f} M parameters, "
            f"{m['cost']['cpu_ms_per_image']:.0f} ms per frame on CPU) &nbsp;|&nbsp; {score}")


def example_pairs():
    """examples/pairN_real.jpg + examples/pairN_<generator>.jpg, alternating which side is real."""
    pairs = []
    for k, real in enumerate(sorted((ROOT / "examples").glob("pair*_real.jpg"))):
        fake = next(p for p in real.parent.glob(real.name.split("_")[0] + "_*.jpg") if p != real)
        pairs.append([str(real), str(fake)] if k % 2 == 0 else [str(fake), str(real)])
    return pairs


def example_clips():
    return [str(p) for p in sorted((ROOT / "examples" / "videos").glob("*.mp4"))]


# ----------------------------------------------------------------------------- our image detector
IMAGE_NOTE = ("Heat-map colours: red = regions that weighed most in the verdict, blue = ignored.  \n"
              "Trained on real MS COCO photos and images from Stable Diffusion 2.1, SDXL, Stable Diffusion 3, "
              "DALL-E 3 and Midjourney v6. Images from other generators, or heavily edited ones, can fool it.")


def check_one(image):
    if image is None:
        raise gr.Error("Add an image first.")
    r = analyze(MODEL, image)
    return image_card(r["p_fake"], r["sources"]), r["heatmap"]


def one_image_screen():
    gr.Markdown("Upload one image. The detector says whether it is a real photo or AI-generated, names the "
                "generator it resembles, and shows where it looked.")
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Image", sources=["upload", "clipboard"], height=380)
            button = gr.Button("Check the image", variant="primary", size="lg")
        with gr.Column():
            card = gr.HTML()
            heat = gr.Image(label="Heat-map: where the model looked", interactive=False, height=380)
    button.click(check_one, image, [card, heat])
    examples = sorted(str(p) for p in (ROOT / "examples").glob("pair*.jpg"))
    if examples:
        gr.Examples(examples, image, [card, heat], fn=check_one, run_on_click=True, cache_examples=False,
                    label="Example images from the unseen test data (real photos and AI images, mixed)")
    gr.Markdown(IMAGE_NOTE)


def summary_line(a, b):
    """One sentence comparing the two images."""
    if a is None or b is None:
        return ""
    fake_a, fake_b = a["p_fake"] >= 0.5, b["p_fake"] >= 0.5
    if fake_a and fake_b:
        text = "Both images look AI-generated."
    elif not fake_a and not fake_b:
        text = "Both images look like real photos."
    else:
        text = f"Image {'A' if fake_a else 'B'} is the AI-generated one; image {'B' if fake_a else 'A'} is the real photo."
    return f'<div class="summary">{text}</div>'


def check(image_a, image_b):
    if image_a is None and image_b is None:
        raise gr.Error("Add at least one image first.")
    a, b = [analyze(MODEL, image) if image is not None else None for image in (image_a, image_b)]
    cards = [image_card(r and r["p_fake"], r and r["sources"]) for r in (a, b)]
    return summary_line(a, b), cards[0], a and a["heatmap"], cards[1], b and b["heatmap"]


def images_screen():
    gr.Markdown("Place two images side by side. The detector says which one is a real photo and which one was "
                "AI-generated, names the generator it resembles, and shows where it looked.")
    with gr.Row():
        image_a = gr.Image(type="pil", label="Image A", sources=["upload", "clipboard"], height=340)
        image_b = gr.Image(type="pil", label="Image B", sources=["upload", "clipboard"], height=340)
    button = gr.Button("Check both images", variant="primary", size="lg")
    summary = gr.HTML()
    with gr.Row():
        with gr.Column():
            card_a = gr.HTML()
            heat_a = gr.Image(label="Heat-map A: where the model looked", interactive=False, height=340)
        with gr.Column():
            card_b = gr.HTML()
            heat_b = gr.Image(label="Heat-map B: where the model looked", interactive=False, height=340)
    outputs = [summary, card_a, heat_a, card_b, heat_b]
    button.click(check, [image_a, image_b], outputs)
    if example_pairs():
        gr.Examples(example_pairs(), [image_a, image_b], outputs, fn=check, run_on_click=True, cache_examples=False,
                    label="Example pairs from the unseen test data: the same scene as a real photo and as an AI image")
    gr.Markdown(IMAGE_NOTE)


# ----------------------------------------------------------------------------- our video detector
def check_video(path, every_seconds):
    if path is None:
        raise gr.Error("Upload a video first.")
    try:
        r = analyze_video(VIDEO_MODEL, path, every_seconds)
    except ValueError as error:
        raise gr.Error(str(error))
    return video_card(r), r["plot"], r["most_suspicious"][1]


def video_screen():
    gr.Markdown("A video is a series of pictures. The detector checks one frame every few seconds, then counts "
                "how many frames look AI-generated: 60% or more = AI-generated, 20-60% = partly AI-generated, "
                "less than 20% = real.")
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Video", sources=["upload"], height=320)
            every = gr.Slider(0.25, 3.0, value=1.0, step=0.25, label="Seconds between two checked frames")
            button = gr.Button("Check the video", variant="primary", size="lg")
        with gr.Column():
            verdict = gr.HTML()
            plot = gr.Image(show_label=False, interactive=False)
            heat = gr.Image(label="Heat-map of the most suspicious frame", interactive=False, height=300)
    button.click(check_video, [video, every], [verdict, plot, heat])
    if example_clips():
        gr.Examples([[clip, 1.0] for clip in example_clips()], [video, every], [verdict, plot, heat], fn=check_video,
                    run_on_click=True, cache_examples=False,
                    label="Demo clips: three made from the example photos (real, AI, half real / half AI) and "
                          "three pairs from unseen test actions (a real video and an AI video of the same action)")
    gr.Markdown("Trained on frames of real stock videos and of clips from AnimateDiff, CogVideoX, Runway, Stable "
                "Video Diffusion, Veo and VideoPoet, together with the image dataset. Limitation: each frame is "
                "checked on its own, so errors *between* frames (flicker, a face that changes) are not seen, and it "
                "was not trained on face-swap deepfakes.")


# ----------------------------------------------------------------------------- learn: how the detector decides
TECHNIQUES = """### The 9 techniques in this detector
1. **Transfer learning**: both networks start from weights learned on millions of ordinary photos, then are fine-tuned on real and AI images.
2. **Data augmentation**: in training every image is randomly cropped, flipped, re-coloured, shrunk, blurred and JPEG-compressed, so the detector survives social media.
3. **A convolutional network** (MobileNetV3-Large): small and fast.
4. **A vision transformer** (DINOv2 ViT-S): pretrained on 142 million images without labels.
5. **Voting**: the two networks each give a score and the scores are averaged.
6. **Two heads**: one answers *real or AI*, the other names the generator.
7. **Threshold calibration**: the point where "real" becomes "AI" is set on validation images.
8. **Grad-CAM**: the heat-map that shows where the network looked.
9. **Video as frames**: one frame per second is checked, and the share of AI frames gives the verdict.

Tested but not kept: a bigger convolutional network (ResNet-50) and a recurrent network (GRU) reading the motion between frames."""


def bars(rows, colour):
    """Horizontal bars for [(label, value between 0 and 1)]."""
    return '<div class="bars">' + "".join(
        f'<div class="row"><span>{label}</span><div class="track"><div style="width:{value * 100:.1f}%;'
        f'background:{colour}"></div></div><b>{value:.1%}</b></div>' for label, value in rows) + "</div>"


LEARN_PAUSE = 0.9  # seconds each step stays on screen before the next one starts
LEARN_STEPS = {"crop": "Cutting the image to a 224 x 224 square",
               "vote": "{network} is looking at the square",
               "verdict": "The vote: averaging the scores of the networks",
               "channels": "Heat-map: finding the internal maps that weighed most",
               "coarse": "Heat-map: adding them up on the network's own grid",
               "smooth": "Heat-map: stretching the grid to the image size",
               "heatmap": "Heat-map: laying it over the image",
               "damaged": "Damaging the image the way social media does",
               "check": "Checking the damaged image again",
               "done": "Done"}


def learn(image):
    """Runs the detector one step at a time and shows each result as soon as it exists."""
    if image is None:
        raise gr.Error("Add an image first.")
    steps = len(LEARN_STEPS) + len(getattr(MODEL, "members", [MODEL])) - 2  # every network of the vote is one step
    for number, (step, r) in enumerate(explain(MODEL, image), start=1):
        name, _, network = step.partition(":")
        doing = LEARN_STEPS[name].format(network=network_name(network))
        done = name == "done"
        status = (f'<div class="summary">{"" if done else f"Step {number} of {steps}: "}{doing}{"." if done else " ..."}'
                  f'<div class="bars"><div class="track"><div style="width:{min(number, steps) / steps * 100:.0f}%;'
                  f'background:#5b5bd6"></div></div></div></div>')
        votes = bars([(network_name(n), p) for n, p in r["votes"].items()], "#c0392b") if r["votes"] else ""
        generators = ""  # the generator only means something when the verdict is AI
        if "sources" in r:
            generators = (bars(sorted(r["sources"].items(), key=lambda kv: -kv[1]), "#5b5bd6") if r["p_fake"] >= 0.5 else
                          '<div class="empty">Not used here: the verdict is "real".</div>')
        verdict = image_card(r["p_fake"], r["sources"]) if "p_fake" in r else ""
        damaged = ""
        if "p_damaged" in r:
            change = (r["p_damaged"] - r["p_fake"]) * 100
            damaged = (f'<div class="summary">After the damage the probability of AI is <b>{r["p_damaged"]:.1%}</b> (before: '
                       f'{r["p_fake"]:.1%}' + (", no change" if abs(change) < 0.05 else f", a change of {change:+.1f} points") + ").</div>")
        grid = f' ({r["grid"]} x {r["grid"]})' if "grid" in r else ""
        yield (status, r.get("crop"), votes, verdict, generators, r.get("channels"),
               gr.update(value=r.get("coarse"), label=f"3b. The network's own grid{grid}"),
               r.get("smooth"), r.get("heatmap"), r.get("damaged"), damaged)
        if not done:
            time.sleep(LEARN_PAUSE)


def learn_screen():
    gr.HTML('<div class="flow"><div>Your image</div><span>&rarr;</span><div>224 x 224 square</div><span>&rarr;</span>'
            '<div>Network 1: MobileNetV3</div><span>+</span><div>Network 2: DINOv2</div><span>&rarr;</span>'
            '<div>Vote</div><span>&rarr;</span><div>Verdict, generator, heat-map</div></div>')
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Image", sources=["upload", "clipboard"], height=170)
            button = gr.Button("Run step by step", variant="primary")
        crop = gr.Image(label="1. The 224 x 224 square", interactive=False, height=225)
        with gr.Column():
            gr.Markdown("**2. What each network says, and the vote**")
            votes = gr.HTML()
            verdict = gr.HTML()
        with gr.Column():
            gr.Markdown("**Which generator it resembles**")
            generators = gr.HTML()
    status = gr.HTML()
    with gr.Row():
        channels = gr.Image(label="3a. Internal maps", interactive=False, height=180)
        coarse = gr.Image(label="3b. The network's own grid", interactive=False, height=180)
        smooth = gr.Image(label="3c. Stretched", interactive=False, height=180)
        heat = gr.Image(label="3d. Over the image", interactive=False, height=180)
        damaged = gr.Image(label="4. Half size + JPEG 50", interactive=False, height=180)
    damaged_text = gr.HTML()
    outputs = [status, crop, votes, verdict, generators, channels, coarse, smooth, heat, damaged, damaged_text]
    button.click(learn, image, outputs)
    examples = sorted(str(p) for p in (ROOT / "examples").glob("pair*.jpg"))
    if examples:
        gr.Examples(examples, image, outputs, fn=learn, run_on_click=True, cache_examples=False,
                    label="Example images from the unseen test data")
    gr.Markdown("""### What you are seeing
1. **Preparing the image.** The image is resized and its centre is cut to a 224 x 224 square. That square is all the networks see.
2. **Two networks, then a vote.** Each network turns the square into a probability of being AI-generated. The two scores are averaged; above 50% the verdict is AI. A second output says which generator the image resembles most.
3. **The heat-map (Grad-CAM).** Inside the first network the image becomes 960 small maps, each reacting to one kind of pattern (3a shows the four that weighed most). The maps are added, each weighted by how much it pushed the verdict: that gives a coarse picture of where the evidence is (3b), which is stretched to the image size (3c) and laid over the image (3d). Red = weighed most, blue = ignored.
4. **What social media does.** Shared images are shrunk and re-compressed, which erases fine details. We trained with damaged copies (data augmentation), so the answer should hold: the square is reduced to half size, saved as a low-quality JPEG and checked again.

""" + TECHNIQUES + "\n\n### The models behind this app\n- Images. " + model_facts(MODEL_FILE.stem, "images")
                + "\n- Video. " + model_facts(video_model_file().stem, "frames"))


# ----------------------------------------------------------------------------- state of the art: images (NPR)
def check_existing_images(image_a, image_b):
    import compare_existing as existing
    if image_a is None and image_b is None:
        raise gr.Error("Add at least one image first.")
    if "npr" not in EXISTING:
        EXISTING["npr"] = existing.load_npr()
    cards = []
    for image in (image_a, image_b):
        cards.append(image_card(image and existing.npr_probability(EXISTING["npr"], image), who=existing.NPR))
        result = analyze(MODEL, image, heatmap=False) if image is not None else None
        cards.append(image_card(result and result["p_fake"], result and result["sources"], who="Our model"))
    return cards


def existing_images_screen():
    saved = ROOT / "results" / "existing_vs_ours.json"
    facts = ""
    if saved.exists():
        s = json.loads(saved.read_text())["summary"]
        npr, ours = s["NPR (CVPR 2024)"], s["Ours"]
        facts = (f"\n\nOn our {s['set']}: NPR is right on {npr['accuracy']:.1%} and catches {npr['ai_caught']:.1%} "
                 f"of the AI images; our model is right on {ours['accuracy']:.1%} and catches {ours['ai_caught']:.1%}.")
    gr.Markdown("**NPR** (Tan et al., CVPR 2024) is a published detector with public code and weights on GitHub. It "
                "looks at the pattern that up-sampling leaves between neighbouring pixels, and was trained on GAN "
                "images saved as PNG. Each image below is checked by NPR and by our model." + facts)
    with gr.Row():
        image_a = gr.Image(type="pil", label="Image A", sources=["upload", "clipboard"], height=320)
        image_b = gr.Image(type="pil", label="Image B", sources=["upload", "clipboard"], height=320)
    button = gr.Button("Check both images with NPR and with our model", variant="primary", size="lg")
    with gr.Row():
        with gr.Column():
            npr_a, ours_a = gr.HTML(), gr.HTML()
        with gr.Column():
            npr_b, ours_b = gr.HTML(), gr.HTML()
    outputs = [npr_a, ours_a, npr_b, ours_b]
    button.click(check_existing_images, [image_a, image_b], outputs)
    if example_pairs():
        gr.Examples(example_pairs(), [image_a, image_b], outputs, fn=check_existing_images, run_on_click=True,
                    cache_examples=False, label="Example pairs: a real photo and an AI image of the same scene")
    gr.Markdown("Why NPR misses them: these are JPEG files from diffusion models. JPEG compression erases the fine "
                "pixel pattern NPR relies on, and it never saw diffusion images. Our model was trained on recent "
                "generators with JPEG, blur and resize augmentation.")


# ----------------------------------------------------------------------------- state of the art: video (D3)
def check_existing_video(path):
    import compare_existing as existing
    if path is None:
        raise gr.Error("Upload a video first.")
    if "d3" not in EXISTING:
        EXISTING["d3"] = existing.load_d3()
    start = max(0.0, (video_seconds(path) - existing.D3_FRAMES / existing.D3_FPS) / 2)  # two seconds from the middle
    try:
        score, _ = existing.d3_check(EXISTING["d3"], path, start)
        ours = analyze_video(VIDEO_MODEL, path)
    except ValueError as error:
        raise gr.Error(str(error))
    threshold = existing.d3_threshold()
    if threshold is None:
        d3_card = card("unsure", "SCORE ONLY", f"D3 score: <b>{score:.4f}</b>", 0,
                       "No threshold yet: run  python compare_existing.py --video --test", existing.D3)
    else:
        is_fake = score < threshold
        d3_card = card("fake" if is_fake else "real", "AI-GENERATED" if is_fake else "REAL VIDEO",
                       f"D3 score: <b>{score:.4f}</b> (below {threshold:.4f} = AI-generated)", float(is_fake),
                       "Score = how irregularly the frame features change over time.", existing.D3)
    return d3_card, video_card(ours, who="Our model"), ours["plot"]


def existing_video_screen():
    saved = ROOT / "results" / "existing_vs_ours_video.json"
    facts = ""
    if saved.exists():
        s = json.loads(saved.read_text())["summary"]
        d3, ours = s["D3 (ICCV 2025)"], s["Ours"]
        facts = (f"\n\nOn our {s['set']}: D3 is right on {d3['accuracy']:.1%} (AUC {d3['roc_auc']:.2f}); "
                 f"our model is right on {ours['accuracy']:.1%} (AUC {ours['roc_auc']:.2f}).")
    gr.Markdown("**D3** (Zheng et al., ICCV 2025) is a published video detector with public code on GitHub. It trains "
                "nothing: it passes 16 frames through a pretrained video encoder (X-CLIP) and measures how irregularly "
                "the features change over time. AI videos tend to move too smoothly. The video below is checked by D3 "
                "and by our model." + facts)
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Video", sources=["upload"], height=320)
            button = gr.Button("Check the video with D3 and with our model", variant="primary", size="lg")
        with gr.Column():
            d3_card, ours_card = gr.HTML(), gr.HTML()
            plot = gr.Image(show_label=False, interactive=False)
    outputs = [d3_card, ours_card, plot]
    button.click(check_existing_video, [video], outputs)
    if example_clips():
        gr.Examples([[clip] for clip in example_clips()], [video], outputs, fn=check_existing_video, run_on_click=True,
                    cache_examples=False, label="Demo clips")
    gr.Markdown("D3 looks only at motion, so a still picture turned into a video, or a calm real scene, can mislead it. "
                "Our model looks at each frame, so it misses problems between frames. The two approaches fail in "
                "different places.")


# ----------------------------------------------------------------------------- the screens
def installed(folder):
    return (ROOT / "external" / folder).exists()


def missing(script):
    gr.Markdown(f"This detector is not downloaded yet. Run `bash scripts/{script}` first.")


SCREENS = {
    "one-image": ("One image", one_image_screen),
    "image": ("Two images", images_screen),
    "video": ("Video", video_screen),
    "learn": ("Learn: how it works", learn_screen),
    "sota-image": ("State of the art: images (NPR)", lambda: existing_images_screen()
                   if installed("NPR-DeepfakeDetection") else missing("setup_sota_image.sh")),
    "sota-video": ("State of the art: video (D3)", lambda: existing_video_screen()
                   if installed("D3") else missing("setup_sota_video.sh")),
}


GROUPS = {
    "ours": ("Real or AI? Deepfake detector for images and videos", ["one-image", "image", "video", "learn"]),  # our application
    "all": ("Real or AI? Our detector and the state of the art", list(SCREENS)),
}


def phone_block(request: gr.Request):
    """With --share: the QR code of the public link. Shown on the presenter's own screen only, not on the phones."""
    host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
    if not PUBLIC_URL or not host.startswith(("127.0.0.1", "localhost")):
        return gr.update(visible=False), ""
    import qrcode  # only needed with --share

    picture = io.BytesIO()
    qrcode.make(PUBLIC_URL, border=4).save(picture, format="PNG")  # 4 = the white margin scanners expect
    code = base64.b64encode(picture.getvalue()).decode()
    return gr.update(visible=True), (f'<div class="phone"><img src="data:image/png;base64,{code}" alt="QR code of the demo">'
                                     f'<div><b>Scan to try the detector on your phone</b><span>{PUBLIC_URL}</span></div></div>')


def build(show="ours"):
    with gr.Blocks(title="Real or AI? Deepfake detector") as demo:
        with gr.Accordion("Open this demo on your phone", visible=False) as phone_box:
            phone = gr.HTML()
        demo.load(phone_block, outputs=[phone_box, phone])
        if show in GROUPS:
            heading, screens = GROUPS[show]
            gr.Markdown(f"# {heading}\nCheck whether a picture or a video was AI-generated.")
            for key in screens:
                with gr.Tab(SCREENS[key][0]):
                    SCREENS[key][1]()
        else:
            title, screen = SCREENS[show]
            gr.Markdown(f"# Real or AI? {title}")
            screen()
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", default="ours", choices=[*GROUPS, *SCREENS], help="which screens to open")
    parser.add_argument("--share", action="store_true", help="create a public link and show its QR code")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab automatically")
    args = parser.parse_args()
    demo = build(args.show)
    _, local_url, PUBLIC_URL = demo.launch(share=args.share, server_port=args.port, css=CSS, theme=gr.themes.Soft(),
                                           prevent_thread_lock=True)
    # With a public link Gradio loads the page's scripts from a second server (Amazon). Turning the flag off again
    # keeps the link and serves everything from this app, so a phone has only one address to reach: when that second
    # server is slow or blocked, the page otherwise stays blank.
    demo.share = False
    if not args.no_browser:
        webbrowser.open(local_url)  # the local address: that page is the one that shows the QR code
    demo.block_thread()
