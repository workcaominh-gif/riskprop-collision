# Two-frame + RiskProp-style training

The two-frame network (an image branch plus a motion branch on optical flow and a vehicle mask) trained with a RiskProp-style loss: only the collision frame and the first safe frame are labelled, and risk is made to spread back in time through two rules (each frame's logit is pulled to the next frame's, and risk should not fall over time). On the official Nexar test it scores AP 0.819 / AUC 0.812 (22.6 M parameters), below the same network trained with plain yes/no labels (0.868 / 0.878) in our runs. Full comparison: [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/).

## Demo

<!-- inline-videos -->
**Demo video** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/3f32f9be-a29b-4eb9-b062-4b04ddf98d4f


[Demo video, mp4](media/demo.mp4). Left: a Nexar clip (10 s). Right: this model's saved risk over time, its warning level (yellow line, 0.406) and danger level (red line, 0.589), the annotator's alert time and the marked collision. Only saved model outputs are drawn (`demo_data/clips.json`); nothing is predicted when you render. Re-render with `python scripts/render_demo.py --out media/demo.mp4`.

| Clip | Kind | Marked | First time at or above the warning level | Peak risk |
|---|---|---|---|---|
| 00665 | collision | collision marked at 8.0 s | 0.07 s | 0.87 |
| 01333 | normal driving | no collision | 0.63 s | 0.47 |
| 00546 | collision | collision marked at 8.0 s | 0.00 s | 0.72 |

These three clips come from our held-out split of Nexar's training videos (fixed seed, not hand-picked), not from the official test. Three clips illustrate behaviour; they are not a measurement. The warning and danger levels come from the comparison site's data file (`thresholds`, computed over 1,344 clips); how they were chosen is not documented in the source files, so treat them as illustrative (unverified). Clips are Nexar's, see NOTICE.md.

## Results

Official Nexar test, 1,344 clips, half ending just before a collision. One training run per model [1][2]. This model in bold; the other rows are the models of [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/), which has the full comparison and the interactive site.

| Rank | System | Params | Public mAP | Private mAP | All AP | All AUC | False alarms at 80% recall |
|---|---|---|---|---|---|---|---|
| 1 | BADAS-Open (V-JEPA 2 ViT-L), run by us | 331.6 M | 0.908 | 0.900 | 0.903 | 0.906 | 15.9% |
| 2 | ViT-S student distilled from BADAS-Open (ours) | 21.9 M | 0.893 | 0.886 | 0.891 | 0.903 | 15.2% |
| 3 | Two-frame (3rd place) + time horizons (ours) | 22.6 M | 0.878 | 0.885 | 0.882 | 0.880 | 19.6% |
| 4 | Two-frame, yes/no labels (ours) | 22.6 M | 0.855 | 0.879 | 0.868 | 0.878 | 18.5% |
| 5 | ViT-S, no teacher (ours) | 21.9 M | 0.848 | 0.855 | 0.857 | 0.867 | 23.5% |
| 6 | Two-frame features + GRU (ours) | 23.6 M | 0.823 | 0.853 | 0.844 | 0.863 | 22.5% |
| **7** | **Two-frame + RiskProp (ours)** | **22.6 M** | **0.805** | **0.816** | **0.819** | **0.812** | **31.1%** |
| 8 | X3D-S video network (ours) | 3.0 M | 0.709 | 0.809 | 0.771 | 0.775 | 41.8% |
| 9 | Naive: one frame (baseline) | 11.2 M | 0.737 | 0.750 | 0.740 | 0.770 | 40.2% |
| 10 | Time-to-collision rule | none | 0.612 | 0.604 | 0.593 | 0.591 | 100% |

Public and private mAP follow Nexar's own grouping; the 'All' columns pool every clip. Parameter counts and the false-alarm column are from [1].

Sources (paths in the private research repo these were extracted from):
1. `docs/BENCHMARK.md`, section 'Current result' (official Nexar test, 1,344 clips; one training run per model).
2. `webui/data/models.js` (the comparison site's per-model official numbers; every number for this model matches [1]).

## What worked / what failed

- Did not work as hoped: AP 0.819 against 0.868 for yes/no labels on the same network, and 31.1% false alarms at 80% recall against 18.5% [1][2]. It is a negative result for our implementation, not a verdict on RiskProp.
- Possible causes were not tested (unverified): our frame sampling (12 frames per clip, first and last always kept), the loss weights (1.5 and 1.1), a single seed.
- The idea is attractive because it needs only the collision time, not the annotators' alert time; the horizon model (two-frame-collision-horizons) also needs only the collision time and reaches 0.882.
- In the demo the saved risk reaches 0.87 on collision clip 00665 and 0.47 on the normal clip 01333 (warning level 0.41).

## How it works

```mermaid
flowchart LR
    C[clip: 12 frames, first and last always kept] --> TS[two-stream ResNet18: image, and flow + mask]
    TS --> Z[12 logits in time order]
    Z --> L1[BCE only at anchors: collision frame = 1, first frame = 0, normal clip = 0]
    Z --> L2[future-frame regularisation: logit pulled to the next frame's]
    Z --> L3[monotonic constraint: risk should not fall over time]
```

- Network (`fcw_lab.TwoStream`): image ResNet18 (ImageNet, frozen trunk, new 512-512 layer) sees the frame only where vehicles are; motion ResNet18 sees (flow magnitude, flow angle, vehicle mask); one linear head on the 1024 concatenated features gives one logit per frame.
- Loss (`fcw_lab.riskprop_loss`): BCE at anchors only; mean squared difference between each logit and the next frame's (detached), weight 1.5; adaptive monotonic hinge, weight 1.1, base margin 0.01.
- `train_riskprop`: batches of 8 clips, 12 frames each, AdamW, 15 epochs; a clip's first frame is a safe anchor unless the annotator's alert is within 0.5 s of it.
- Inputs per clip come from `fcw_lab.build_features`: frames at 10 fps, Farneback optical flow, YOLOv8m-seg vehicle masks.

## How to train

Needs the Nexar dataset (about 25 GB of training videos) and a GPU. Features (frames at 10 fps, flow, vehicle masks) are built once by `fcw_lab.build_features` (needs `ultralytics` and a YOLOv8m-seg weight file you supply).
```python
import sys; sys.path.insert(0, "src/fcw")
import fcw_lab as L, torch
clips = {p: L.load_clips(FEAT, p) for p in ("train", "val", "test")}
device = torch.device("cuda"); model = L.TwoStream().to(device)
L.train_riskprop(model, clips["train"], device, epochs=15)
scores = {k: L.smooth(v) for k, v in L.score_clips(model, clips["test"], device).items()}
```
Run in a Colab notebook originally; not re-run end to end after the copy (unverified).

## How to run

Commands below were run from a clean shell with Python 3.11 in a virtual environment that already had torch 2.15.0, numpy 2.4.6, opencv 5.1.0 and timm 1.0.31 (versions as in `requirements.txt`); nothing was downloaded for the check. Commands marked (unverified) were not run.

torchvision downloads the ResNet18 ImageNet weights (about 45 MB) on first use; the check here used the copy already in its cache.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke.py                              # model, RiskProp loss and one training step on synthetic features
python scripts/render_demo.py --out media/demo.mp4
```


## Checkpoints

No PyTorch weights of this model were found on the machine used to prepare this repo, and none appears in the cloud-drive checkpoint listing (searched by name). See `release/CHECKPOINTS.md` and `release/DRIVE_CHECKPOINTS_WANTED.txt`.

## Data and licences

Nexar Dashcam Collision Prediction dataset (Nexar Open Data License; citation in NOTICE.md). Other third-party code and models are listed in NOTICE.md. Our code is MIT (LICENSE).

## Limitations

- It scored below plain yes/no labels; we did not run the authors' code, so this says nothing certain about RiskProp itself.
- Needs vehicle masks and optical flow from separate tools; a missed vehicle removes image evidence.
- Scored at the last frame only; 31.1% false alarms at 80% recall.
- One seed; hyper-parameters were not tuned.

## Citation of work built on

- RiskProp (CVPR 2026), arXiv 2603.27165.
- Zwager, Two Frames Is All You Need (Nexar challenge 3rd place): the network design.
- Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
