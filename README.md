# Real or AI? Detecting AI-generated images and videos

EECE 490/690, Introduction to Machine Learning, Project 18.

We test two published state-of-the-art detectors from GitHub on everyday images and videos, show where they fail,
and build two detectors of our own that close that gap: one for images and one for video. Ours are pretrained
networks fine-tuned with transfer learning and data augmentation. The image detector is a vote of two networks
(MobileNetV3-Large and DINOv2 ViT-S); the video detector is a single MobileNetV3-Large (3.0 M parameters). We then
stress-tested our own models: repeated runs, and generators they had never seen (FLUX, Sora, Veo 3).

## The demos

| # | Demo | Set up (once) | Open the demo |
|---|---|---|---|
| 1 | **Our application**: one website that checks images and videos | nothing | `bash scripts/demo_ours.sh` |
| 2 | State-of-the-art **image** detector: NPR (CVPR 2024), from GitHub | `bash scripts/setup_sota_image.sh` | `bash scripts/demo_sota_image.sh` |
| 3 | State-of-the-art **video** detector: D3 (ICCV 2025), from GitHub | `bash scripts/setup_sota_video.sh` | `bash scripts/demo_sota_video.sh` |

- `bash scripts/demo_ours.sh --share` also creates a public link and shows its QR code, so that an audience can
  open the demo on their phones (photos in iPhone and Android formats are accepted). The link works while the
  script keeps running on this computer and changes at every start, so a demo that is already running is left
  alone; add `--restart` to restart it.
- The two set-up scripts download the published code into `external/` (NPR: 48 MB; D3: 1 MB of code plus a 780 MB
  pretrained encoder, and it needs `ffmpeg`), then run it next to our model on the example files.
- Our application has four tabs: "One image" (is this image real or AI?), "Two images" (side by side), "Video", and
  "Learn: how it works", which runs the detector one step at a time on an image you upload: the 224 x 224 square it
  is given, what each network says, the vote, how the heat-map is built, and the score after social-media damage. It uses our image vote (two networks, 98 MB) and
  our video model (12 MB).
- Each demo script opens its own website in the browser, on its own port, so all three can be open at once. The two
  state-of-the-art screens show the published detector and our model on the same image or video.
- `python app.py --show all` opens everything in one window, as six tabs.
- On a new computer, `bash scripts/setup.sh` creates the Python environment first (the other scripts call it when
  needed). It needs Python 3.10 or newer.

## The gap we found, and how our models close it

Each published detector was run exactly as released, next to our model, on the same test data:

| | Published detector | Ours | Test data |
|---|---|---|---|
| **Images** | NPR: **49.4%** correct, catches 1.4% of the AI images | **97.9%** correct, catches 97.6% | 2,000 test images |
| **Video** | D3: **57.6%** correct, AUC 0.45, catches 0.5% of the AI clips | **82.5%** correct, AUC 0.95, catches 96.4% | 1,040 test clips |

**Why the published detectors fail here**

- **NPR** looks for the fine pixel pattern that up-sampling leaves in a generated image, and was trained on GAN
  images saved as PNG. Everyday images are JPEG files from diffusion models: compression erases that pattern, so NPR
  calls almost everything real.
- **D3** trains nothing and relies on one assumption: AI video changes too smoothly from frame to frame. On our clips
  that does not hold. Stable Video Diffusion clips are *more* irregular than real footage, and Runway and Veo clips
  are indistinguishable from it, so its score cannot separate the two classes (AUC 0.45 is no better than guessing).

**What we did differently**

- **Images:** we train on five recent diffusion generators, with a "feed" augmentation (JPEG re-compression, blur,
  down-scaling) so the model cannot rely on traces that disappear when a picture is shared. The ablation below
  shows what that buys: without it, accuracy on half-size images falls to 63%.
- **Video:** instead of assuming a rule about motion, the model learns what AI frames look like. It starts from our
  image model (transfer learning a second time) and is trained on video frames together with the image set, because
  there are only 70 real training videos. That last step raises the score on unseen clips from 87.8% to 91.1%.

**How to read these numbers.** NPR and D3 were used as published, without retraining, on data they had never seen.
Our models were trained on other images and clips from the same two datasets. So this shows that published detectors
do not transfer to new generators and everyday files, and that a light model adapted to them does. It does not show
that our method would beat them on their own benchmarks. For video, the 82.5% is measured on the frames D3 extracts
(re-compressed JPEG, first two seconds); with our own frame sampling our model reaches 91.1% on the same test videos.

## What we tested to improve further

| Idea | Why it might help | Result on the test set |
|---|---|---|
| **A stronger backbone: DINOv2 ViT-S** (a transformer pretrained on 142 M images without labels) | "Speed is not a problem, so why MobileNet?" | **97.2%** alone, against 95.9% for MobileNetV3-Large, and it loses less under JPEG compression (96.2% against 93.2% at JPEG 40) |
| **A vote of two networks** (MobileNetV3-Large + DINOv2) | Different networks make different mistakes | **97.9%** (95% interval 97.3% to 98.5%), AUC 0.997: the final image model |
| A vote of three CNNs (MobileNetV3-Large, MobileNetV3-Small, ResNet-50) | Same idea, our first version | 97.0% |
| A much bigger CNN (ResNet-50, 20 times the compute) | Bigger network | 94.3% against 95.9% for MobileNetV3-Large |
| Add motion: a GRU (an RNN) reading how the frame features change over time | D3 looks only at motion and our model only at frames; use both | 89.4% fused against 90.9% for frames alone (video) |

- **Better pretraining helps, a bigger CNN does not.** DINOv2 is the best single network; ResNet-50 is the worst.
- **Voting works.** The final image model is the vote of MobileNetV3-Large and DINOv2: 97.9% accuracy, and it names
  the right generator for 90.6% of the AI images. It costs 24.6 M parameters and about 57 ms per image on the laptop
  CPU, against 3.0 M and 40 ms for MobileNetV3-Large alone.
- **Motion adds nothing here.** A GRU on its own reaches 87.7%, so motion does carry information, but combined
  with the frame model it does not beat the frame model alone. `experiments/motion_gru.py` reproduces this
  (results in `results/motion_experiment.txt`).

## Stress tests on our own models

| Check | What we did | Result |
|---|---|---|
| Is it luck? | The two MobileNets trained three times each with different random seeds; a 95% confidence interval on every accuracy | MobileNetV3-Large 95.8% ± 0.4, MobileNetV3-Small 94.7% ± 0.6. Differences under about one point are not real differences |
| A new image generator (FLUX) | 1,000 FLUX.1-dev images the models never saw, with our 1,000 real test photos | MobileNetV3-Large catches 75% of them (94% on generators it knows); after adding 1,400 FLUX images to training: 88%. The final vote, never trained on FLUX, catches 83% |
| New video generators (Sora, Veo 3) | 40 Sora, 40 Veo 3 and 40 new real clips (ComGenVid) | The video model is right on 50% (guessing). After retraining with 100 of their clips: 74% |
| False alarms on real videos | Retrained the video model with 350 more real clips | Not solved: on the original test it flags 15% of the real clips (about one in seven), against 11% (one in nine) for the first video model, so the first video model stays in the app |

Our own detectors fail on generators they never saw, exactly like NPR and D3 fail on ours. A small sample of the new
generator repairs images well and video only partly, so a detector has to be updated all the time.
`experiments/new_generators.py` builds the two test sets (`data_flux/`, `data_video_new/`); the commands are under
"Reproduce everything".

## What is in this folder

| Path | Contents |
|---|---|
| `scripts/` | Set-up and demo scripts (see the table above) |
| `detector.py` | The model, the data augmentation, prediction and the Grad-CAM heat-map |
| `video.py` | Checking a video frame by frame: verdict and score-over-time graph |
| `train.py` | Dataset preparation (images and video), training, evaluation and comparison of runs |
| `compare_existing.py` | Runs the two published detectors (NPR, D3) next to our models |
| `app.py` | The demo screens |
| `experiments/motion_gru.py` | The motion experiment described above |
| `experiments/new_generators.py` | Builds the test sets of generators never seen: FLUX images, Sora and Veo 3 clips |
| `Deepfake_Detector_Colab.ipynb` | The whole project as one Colab notebook (contains the five files above) |
| `data/` | Image dataset: 17,000 images in `train/`, `val/`, `test/`, each with `real/` and `fake/` |
| `data_video/` | Video dataset: 23,900 video frames in the same layout |
| `data_flux/`, `data_video_new/` | Stress-test sets: FLUX images; frames of Sora, Veo 3 and real (MSVD) clips |
| `models/` | Trained weights. `image_ensemble_v2.pt` lists the two networks of the final image model (`detector.pt`, `dinov2_small.pt`); `video_detector.pt` is the video model. The other files are the runs of the experiments (`*_seed2/3`: repeated runs; `*_v2`: retrained with the new generators) |
| `results/` | Metrics (`metrics.json`) and figures for every run, the comparison tables, `existing_vs_ours*.png` |
| `examples/` | Six image pairs, and nine demo clips in `examples/videos/` |
| `report/` | The report and the presentation: handed in separately, not on GitHub |
| `external/` | The published detectors, downloaded by the set-up scripts (not part of our code) |
| `requirements.txt` | Python libraries |

`data/_download/` (3.6 GB), `data_video/_download/` (4.7 GB), `data_flux/_download/` (0.5 GB) and
`data_video_new/_download/` (4.5 GB) are the raw downloads the datasets were built from. They are not part of the
submission and can be deleted.

On GitHub the images in `data/`, `data_video/`, `data_flux/` and `data_video_new/` are left out because of their
size, and so is `external/`. `python train.py prepare`, `python train.py prepare-video` and the set-up scripts rebuild them.

## Other commands

```bash
python video.py examples/videos/demo_mixed.mp4   # check a video from the command line
python compare_existing.py --test                # NPR vs ours on the 2,000 test images
python compare_existing.py --video --test        # D3 vs ours on the unseen test videos
```

## Reproduce everything

Images:

```bash
python train.py prepare      # download Defactify (about 3.9 GB) and build data/
python train.py train        # train the image model -> models/detector.pt, results/detector/
python train.py train --no-aug --name no_aug                              # ablation: no augmentation
python train.py train --model mobilenet_v3_small --name mobilenet_v3_small # lighter backbone
python train.py train --model resnet50 --name resnet50                    # much heavier backbone
python train.py train --model dinov2_small --name dinov2_small --head-epochs 1 --epochs 6 --lr 3e-5   # stronger backbone
python train.py ensemble --name image_ensemble --members detector mobilenet_v3_small resnet50   # first vote (three CNNs)
python train.py ensemble --name image_ensemble_v2 --members detector dinov2_small               # the final image model
python train.py compare      # results/comparison.md and results/comparison.png
```

Video:

```bash
python train.py prepare-video                                # download DeepAction (about 4.7 GB), build data_video/
python train.py evaluate --name detector --data data_video   # the image model on video frames, as it is
python train.py train --data data_video+data --name video_detector --init detector --head-epochs 1 --epochs 5 --lr 3e-4
python train.py train --data data_video --name video_only --init detector --head-epochs 1 --epochs 5 --lr 3e-4
python train.py compare --data data_video                    # results/comparison_data_video.md / .png
```

Stress tests:

```bash
python train.py train --name detector_seed2 --seed 2      # repeated runs (also --seed 3, and the Small network)
python experiments/new_generators.py                       # FLUX images, Sora / Veo 3 / real clips (5 GB of downloads)
python train.py evaluate --name image_ensemble_v2 --data data_flux        # the final vote on FLUX, as it is
python train.py train --data data+data_flux --name detector_v2 --init detector --head-epochs 1 --epochs 4 --lr 3e-4
python train.py evaluate --name detector_v2 --data data_flux              # after retraining with FLUX
python train.py evaluate --name video_detector --data data_video_new      # the video model on Sora / Veo 3, as it is
python train.py train --data data_video+data_video_new+data --name video_detector_v2 --init detector --head-epochs 1 --epochs 5 --lr 3e-4
python train.py evaluate --name video_detector_v2 --data data_video_new   # after retraining
```

**On Colab:** upload `Deepfake_Detector_Colab.ipynb`, choose `Runtime -> Change runtime type -> T4 GPU`, then
`Runtime -> Run all`. The last cell prints a public link to the demo. The notebook has not been run on Colab from
start to finish yet.

## Design

**Image dataset.** [Defactify](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset): real
MS COCO photographs and images generated from the same captions by Stable Diffusion 2.1, SDXL, Stable Diffusion 3,
DALL-E 3 and Midjourney v6. `train.py prepare` keeps a balanced subset: 7,000 real + 7,000 AI images for training
(1,400 per generator), 500 + 500 for validation, 1,000 + 1,000 for testing. Every image, real or AI, is resized to a
256-pixel short side and saved as JPEG quality 92, so the file format cannot give the answer away.

**Model and transfer learning.** MobileNetV3-Large pretrained on ImageNet, followed by global average pooling and two
linear heads: one for *real vs AI*, one for *which generator*. Training has two phases: 2 epochs with the backbone
frozen (only the heads learn), then 8 epochs fine-tuning the whole network (AdamW, one-cycle learning rate). The
checkpoint with the best validation accuracy is kept, and its decision threshold is then calibrated on the
validation set (the output bias is shifted so that the best threshold sits at 50%).

**Data augmentation.** Random crop and flip, colour jitter, and a "feed" augmentation that imitates what social media
does to a picture: random down-scaling, Gaussian blur and JPEG re-compression.

**Evaluation.** 2,000 test images never used for training or model selection. The test is repeated with the images
degraded (JPEG, blur, half size) to measure robustness, and the cost of the model is measured (parameters, GFLOPs,
CPU time per image).

**Video.** [DeepAction](https://huggingface.co/datasets/faridlab/deepaction_v1) (Bohacek and Farid, 2024): 100
everyday actions. For each action there is one real stock video (Pexels) and clips generated from the same prompt by
six text-to-video models: AnimateDiff, CogVideoX, Runway, Stable Video Diffusion, Veo and VideoPoet.
`train.py prepare-video` writes evenly spaced frames: per action, 20 frames from each generator and 120 from the
real video, so both classes and all generators weigh the same. The split is by action (70 train, 10 validation,
20 test), so the test actions and their real videos are never seen in training. The video model is the same network
trained the same way, with two differences: its backbone starts from the image model instead of plain ImageNet
(transfer learning a second time, from images to video), and it is trained on the video frames together with the
image dataset. At test time the frame scores of a clip are averaged into one score for the clip. In the demo,
`video.py` checks one frame per second and counts the frames that look AI-generated: 60% or more gives
"AI-generated", 20 to 60% "partly AI-generated", less than 20% "real video", so a video that is only partly fake is
still flagged.

## Results on images

On the 2,000 test images:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Generator named correctly |
|---|---|---|---|---|---|---|
| MobileNetV3-Large (`detector`) | 95.9% | 97.4% | 94.3% | 95.8% | 0.992 | 84.9% |
| DINOv2 ViT-S (`dinov2_small`) | 97.2% | 96.7% | 97.8% | 97.3% | 0.997 | 89.5% |
| First vote: three CNNs (`image_ensemble`) | 97.0% | 97.9% | 96.1% | 97.0% | 0.996 | 91.7% |
| **Final: MobileNetV3-Large + DINOv2 vote** (`image_ensemble_v2`) | **97.9%** | 98.2% | 97.6% | 97.9% | 0.997 | 90.6% |

Final vote, correctly classified by source: real photos 98.2%, Stable Diffusion 2.1 95.0%, SDXL 99.5%,
Stable Diffusion 3 94.5%, DALL-E 3 100%, Midjourney v6 99.0%. After damage: JPEG 70 96.5%, JPEG 40 96.4%, blurred
92.1%, half size 89.5%, half size + JPEG 50 88.5%. The single MobileNetV3-Large trained in 12 minutes on a laptop
GPU (Apple M5); DINOv2 took about 1 hour. The next two tables are for the single MobileNetV3-Large.

**What augmentation buys.** Same model, same training, with and without augmentation:

| Test images | With augmentation | Without augmentation |
|---|---|---|
| Clean | 95.9% | 97.8% |
| JPEG quality 70 | 91.8% | 88.1% |
| JPEG quality 40 | 93.2% | 84.7% |
| Blurred | 88.9% | 72.5% |
| Half size | 86.3% | 63.4% |
| Half size + JPEG 50 | 87.2% | 81.8% |

Without augmentation the model scores 2 points higher on clean files but relies on fine pixel-level traces that
disappear when the image is blurred or shrunk. With augmentation it loses 2 points on clean files and gains 16 points
on blurred images and 23 points on half-size images. Images in a real feed are never clean, so the augmented model is
the final one.

**Accuracy against computational cost: is a bigger model better?** All three trained the same way, with augmentation:

| Backbone | Test accuracy | ROC AUC | Blurred | Half size + JPEG 50 | Parameters | GFLOPs | Weights | Training |
|---|---|---|---|---|---|---|---|---|
| MobileNetV3-Small | 95.1% | 0.991 | 89.2% | 85.4% | 0.93 M | 0.05 | 3.7 MB | 6 min |
| MobileNetV3-Large | 95.9% | 0.992 | 88.9% | 87.2% | 2.98 M | 0.21 | 11.9 MB | 12 min |
| ResNet-50 | 94.3% | 0.988 | 93.0% | 86.7% | 23.5 M | 4.09 | 94 MB | about 1 hour |
| DINOv2 ViT-S | **97.2%** | 0.997 | 92.4% | 87.5% | 21.6 M | 5.51 | 87 MB | about 1 hour |

ResNet-50 has 8 times the parameters and 20 times the arithmetic of MobileNetV3-Large, and it did not score higher
on the test set (94.3% against 95.9%). It is steadier on blurred images (93.0% against 88.9%). So on this task the
size of a CNN is not what limits accuracy. What does help is better pretraining: DINOv2, a transformer pretrained
on 142 million images without labels, reaches 97.2% with the same recipe. MobileNetV3-Large stays the low-cost
choice, small enough to run on a phone, and the final image model lets it vote with DINOv2 (97.9%). Two caveats:
ResNet-50 and DINOv2 were each trained once, with one setting; ResNet-50 used exactly the same
settings as the small models, and it might gain from a lower learning rate; and the laptop went to sleep during its
run, so its training time is estimated from the uninterrupted epochs. EfficientNet-B0 and ConvNeXt-Tiny are
supported by `--model` but were not trained.

## Results on video

Tested on the 20 unseen actions: 4,800 frames, grouped into 1,040 clips (440 AI clips and 600 short segments of the
real videos). A clip is judged by the average score of its frames.

| Model | Frame accuracy | Clip accuracy | Clip ROC AUC | Real clips correct | AI clips correct |
|---|---|---|---|---|---|
| Image model, no video training | 76.9% | 78.7% | 0.873 | 72.2% | 87.5% |
| Trained on video frames only | 87.1% | 87.8% | 0.964 | 80.7% | 97.5% |
| Trained on video frames + image set (final) | 90.1% | 91.1% | 0.974 | 88.8% | 94.1% |

- **The image model already transfers.** Without any video training it gets 78.7% of the clips right. It catches the
  older generators (Stable Video Diffusion 100% of frames, AnimateDiff 96%) and misses about a third of the frames
  from the most realistic ones (Runway 67%, Veo 66%).
- **Fine-tuning on video frames closes most of the gap.** With the final model the frames are detected at:
  AnimateDiff 98.0%, Stable Video Diffusion 98.2%, VideoPoet 96.2%, Runway 90.8%, Veo 84.5%, CogVideoX 83.8%; real
  frames 88.3%.
- **Adding the image set helps with real videos.** There are only 70 real training videos, and a model trained on
  them alone tends to memorise them: it calls 19% of unseen real clips AI. Training on the image set as well, which
  has 7,000 more real photos, cuts that to 11%.
- **Robust to degradation.** Frame accuracy stays between 86.1% and 90.4% under JPEG, blur and half-size tests.
- **The application's rule gives almost the same score.** The table judges a clip by the average score of its
  frames. The application counts the frames that look AI instead, and has a third verdict, "partly
  AI-generated". On the same 1,040 clips that rule is right on 90.4% (a "partly" verdict counts as flagged). It
  flags 96.8% of the AI clips (92.7% as AI, 4.1% as partly AI) and 14.3% of the real clips (11.0% as AI,
  3.3% as partly AI), against 94.1% and 11.2% with the average. `python train.py evaluate --name video_detector`
  prints both.

The video model names the right generator for 81.4% of the AI frames. Training took 18 minutes on the laptop.

Figures: `results/detector/training_curves.png`, `results/detector/evaluation.png`, `results/comparison.png`,
`results/video_detector/evaluation.png`, `results/comparison_data_video.png`, `results/dataset_samples.png`,
`results/augmentation_examples.png`.

## How the project meets the brief

| Requirement | Where |
|---|---|
| Transfer learning | ImageNet-pretrained backbone, frozen then fine-tuned; then image model to video model |
| Data augmentation | `train_transform` and `FeedAugment` in `detector.py`; ablation above |
| A fast, light architecture | MobileNetV3-Large, compared with MobileNetV3-Small, ResNet-50 and DINOv2 |
| How solid the results are | Repeated runs, confidence intervals, generators never seen (stress tests above) |
| Best results at the lowest computational cost | Accuracy / parameters / GFLOPs / latency table above |
| Runs on Colab | `Deepfake_Detector_Colab.ipynb` |
| Video | `prepare-video` and `--data data_video` in `train.py`, `video.py`, the Video screen in `app.py` |
| Comparison with the state of the art | `compare_existing.py`, `scripts/setup_sota_*.sh`, the gap table above |
| Deliverables | Code (five `.py` files, scripts, notebook), datasets (`data/`, `data_video/`), report and slides (handed in separately) |

## Limitations

- The image model knows five image generators and the video model six video generators. Content from other or newer
  generators, and heavily edited content, can fool them: the image vote catches 83% of FLUX images, and the video
  model is at chance on Sora and Veo 3 clips until it is retrained (see "Stress tests on our own models").
- About one real video clip in nine is flagged as AI, and retraining with more real clips did not fix it. With the
  application's frame-counting rule it is about one in seven (14.3%), because one suspicious frame out of four is
  already enough for "partly AI-generated".
- The real photos all come from MS COCO and the real videos from 100 Pexels stock videos; material from very
  different cameras, phones or with heavy filters may be misjudged.
- The video model judges each frame on its own. We tested adding motion with a GRU and it did not improve the
  result on this data (see "What we tested to improve further").
- It detects fully AI-generated videos. It was not trained on face-swap deepfakes, where a real video has only the
  face replaced.
- On heavily re-compressed frames the video model raises more false alarms: on the JPEG frames D3 extracts it
  calls 28% of real clips AI, against 11% with its own frame sampling.
- The comparison with NPR and D3 is on our test data only; see "How to read these numbers" above.
- The heat-map shows which regions weighed most in the verdict. It is an aid for discussion, not proof.
- The generator name is only meaningful for the generators in the datasets.
