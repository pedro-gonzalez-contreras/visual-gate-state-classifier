# Usage guide

## Inspect the results

Open `results/gallery.html` in a browser. It works offline and needs no model weights. Filter examples where at least one method makes an error.

The dataset contains 20 authorized gate crops. They were already explored during development. Treat this as a descriptive error analysis, not a fresh independent test. ResNet18 gets 13/20 crops correct but detects only 2/9 open gates. An always-closed baseline gets 11/20 correct.

## Run a prediction

Use Python 3.11 and install the requirements as described in the README. Neural inference requires a compatible local checkpoint; trained checkpoints are excluded from the public package.

```bash
python demo.py --image "PhotosInTheWild/open/gate_12.jpg" --weights models/resnet18_cv_best_fold_state.pth --output outputs/example
```

The command saves a PNG preview and a JSON prediction. Replace the checkpoint with `smallgatecnn_cv_best_fold_state.pth` to use the compact model. Architecture detection is automatic. The optional `--crop LEFT TOP RIGHT BOTTOM` rectangle uses pixels in the orientation-corrected image. Softmax scores are not calibrated confidence estimates.

## Evaluate both models

```bash
python evaluate_photos.py --photos PhotosInTheWild --weights models/resnet18_cv_best_fold_state.pth models/smallgatecnn_cv_best_fold_state.pth --geometry --output outputs/photos_evaluation.json
python gallery.py --photos PhotosInTheWild --results outputs/photos_evaluation.json --output outputs/gallery.html
```

This script performs inference without retraining or threshold selection. It evaluates gate crops. The geometric comparison uses a fixed maximum side of 640 pixels. The recovered neural checkpoints use grayscale notebook preprocessing.

## Publication boundary

Only `PhotosInTheWild` photographs are included with their owner's permission. `photos_manifest.json` records public crop IDs and hashes. The private training images, task documents, original notebooks and checkpoints are excluded. Code is MIT licensed; photographs retain their own copyright.

## Limitations

This is a classifier for a supplied gate image, not a gate detector. Backgrounds and different viewpoints cause substantial errors. Recovered weights are evaluated as they are: fixing best-epoch saving does not repair an existing checkpoint. Stronger claims require more scenes, persistent scene-level splits, correct retraining and a new evaluation session.
