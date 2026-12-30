# Visual Gate State Classifier

Classifying ticket gates as **open** or **closed**, with a reproducible comparison of a fine-tuned ResNet18, a compact CNN and a geometric baseline.

**Seven errors tell the same story.** On 20 owner-supplied crops, ResNet18 classified all 11 closed gates correctly and only 2 of 9 open gates. Its 65% accuracy is ten percentage points above always predicting closed. For an application that needs to find open gates, the more revealing number is **22% recall for the open class**.

| Actual state | Predicted open | Predicted closed |
|---|---:|---:|
| Open | 2 | 7 |
| Closed | 0 | 11 |

Read the heatmaps below alongside this table. In particular, compare the surroundings of the two correctly identified open gates with the seven misses.

This project explores what happens when models trained on small gate crops encounter photographs taken in a different environment. It is an experimental computer vision project, not a reliable access-control system. It classifies the supplied image or crop; it does not detect individual gates in a scene.

## Looking inside the model: Grad-CAM

Beyond training and comparing classifiers, the project investigates **which image regions contribute to a prediction**. The original research notebook implements Grad-CAM on the last ResNet18 residual block (`layer4[-1]`), using gradients of the predicted class score to weight its feature maps.

The figures were recomputed from the recovered ResNet18 weights using [gradcam.py](gradcam.py). Each title shows the public crop ID, true state and prediction. The gallery and figures use the same twenty authorized crops.

### Closed gates — inspecting successful predictions

![Grad-CAM analysis of all 11 closed owner-photo crops, with true and predicted labels](assets/gradcam/closed_gates.png)

All 11 closed crops are classified correctly. Strong activations appear around gate panels, their markings and nearby structures. This helps examine whether the model responds to the barrier itself or to surrounding visual cues.

### Open gates — understanding failure cases

![Grad-CAM analysis of all 9 open owner-photo crops, including seven incorrect closed predictions](assets/gradcam/open_gates.png)

Only 2 of these 9 open crops are classified correctly. Several incorrect predictions show strong activation near signs and side panels. **This suggests a possible reliance on contextual cues**, which would need controlled occlusion or counterfactual experiments to verify. The failure cases motivate collecting more varied scenes and evaluating across capture sessions.

Warmer regions contribute more strongly to the predicted class. Each map is normalized independently and overlaid on the same grayscale center crop used by the network. A heatmap cannot establish causation. To reproduce it with the original local checkpoint, run `python gradcam.py --weights models/resnet18_cv_best_fold_state.pth`.

[Figure provenance](results/gradcam_provenance.json) links the maps to their source crops by file hash.

## Results on owner photographs

| Method | Gate crops |
|---|---:|
| ResNet18 | 13/20 — 65% |
| SmallGateCNN | 6/20 — 30% |
| Symmetry/gap baseline | 11/20 — 55% |
| Always predict closed | 11/20 — 55% |

The 20 crops include 9 open and 11 closed gates. Several share similar surroundings. They were explored during development, so the results are descriptive.

The geometric baseline uses a maximum image side of 640 pixels, without tuning on these labels. It can abstain when no usable structure is found. Model softmax scores are uncalibrated. No model was retrained for this evaluation.

Open `results/gallery.html` for a portable gallery with an error filter. `results/photos_evaluation.json` includes predictions, confusion matrices, macro F1 and checkpoint hashes.

## Installation

Python 3.11 is used for local validation. From this folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip install -r requirements.txt
```

`requirements-cpu.txt` selects CPU builds of PyTorch and torchvision. For other hardware, install compatible builds separately.

## Image demo

**Trained checkpoints are not included in the public folder.** The original training data are private; the package does not assume permission to redistribute their derived checkpoints. A matching local checkpoint is required for neural inference. The gallery and recorded results can be inspected without it. No model is downloaded automatically.

```bash
python demo.py --image "PhotosInTheWild/open/gate_12.jpg" --weights models/resnet18_cv_best_fold_state.pth --output outputs/example
```

The command saves an annotated PNG and JSON class probabilities. `--crop LEFT TOP RIGHT BOTTOM` optionally selects one gate in displayed image coordinates. Image orientation is respected. The input must show a relevant gate: there is no out-of-distribution detector or automatic gate localization.

Both recovered architectures are recognized from their state dictionaries. The compact model has two convolutional blocks and global average pooling. The recovered models use the grayscale preprocessing from the research notebook, including tensor resize and center crop. Legacy RGB checkpoints containing model metadata remain supported.

## Reproduce the comparison

With both local checkpoints:

```bash
python evaluate_photos.py --photos PhotosInTheWild --weights models/resnet18_cv_best_fold_state.pth models/smallgatecnn_cv_best_fold_state.pth --geometry --output outputs/photos_evaluation.json
python gallery.py --photos PhotosInTheWild --results outputs/photos_evaluation.json --output outputs/gallery.html
```

The evaluator processes the authorized crops, uses CPU inference, and does not fit models or select thresholds. Exact checkpoint hashes are in the results file. Geometry can also run independently, without a trained checkpoint:

```bash
python geometry_gap.py --data-root PhotosInTheWild --output-root outputs/geometry --limit 1
```

That standalone geometry command preserves the source resolution; the comparison above explicitly uses 640 pixels. Results can differ with scale.

## Code and validation

- `model.py`: checkpoint loading, ResNet18/SmallGateCNN and deterministic preprocessing.
- `demo.py`: single-image inference with optional crop and visual output.
- `evaluate_photos.py`: crop evaluation without random resplitting.
- `gallery.py`: self-contained visual error report, with photo hash verification.
- `geometry_gap.py`: exploratory symmetry/gap baseline with an ambiguous outcome.
- `training.py`: reusable epoch and early-stopping helpers; this is not a complete training CLI.
- `evaluate.py`: legacy development evaluator; recovered CV checkpoints are explicitly rejected for reconstructed 70/15/15 partitions.

The training helper deep-copies the best epoch's weights, including when its accuracy is zero. This prevents subsequent epochs from changing the saved state. It does not repair previously exported checkpoints. The research notebook also contains a cell that can overwrite the chosen ResNet fold; checkpoint names alone therefore do not establish which selection procedure produced the saved artifact.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover equivalence with notebook preprocessing, checkpoint loading, pixel scaling, invalid inputs, best-epoch preservation and geometric abstention. They do not establish real-world model accuracy.

## Data and scope

The owner authorized these 20 gate crops from PhotosInTheWild. The [manifest](photos_manifest.json) records their public identifiers and file hashes. The photographs retain their own copyright.

The public folder excludes the private interview dataset, original notebooks with outputs, original task documents, trained weights and local environments. The photographs retain their original file contents and metadata. Code is distributed under MIT; the photographs remain copyright Pedro Gonzalez Contreras and are not covered by the code license.

The main next steps are collecting additional scenes, recording scene/device groups, retraining with persistent split manifests and evaluating on a genuinely unseen capture session. The current result is useful as a study of domain shift and failure analysis, not a claim of production readiness.

See [Guía en español](GUIA_ES.md) and [English guide](GUIDE_EN.md).
