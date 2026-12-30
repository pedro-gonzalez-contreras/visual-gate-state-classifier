# Usage guide

I cropped each photo to show one gate. If your photo contains several gates, use `--crop` to select one.

## Explore the results

Open `results/gallery.html` in a browser and filter for images where at least one method made a mistake. The gallery works offline without Python or model weights.

I'd start with `gate_14`. The gate is open, but ResNet18 gave it a 98% score for closed. Compare its [Grad-CAM overlay](assets/gradcam/open_gates.png) with `gate_12`, which the model classified correctly.

I used these 20 photos during development. I'd need photos from new locations to measure how well the models generalize.

## Run a prediction

Follow the [installation instructions](README.md#installation) with Python 3.11. Neural inference requires a compatible checkpoint. The weights are stored separately and aren't included in this repository.

```bash
python demo.py --image "PhotosInTheWild/open/gate_12.jpg" --weights models/resnet18_cv_best_fold_state.pth --output outputs/example
```

The command saves a PNG preview and a JSON prediction. Replace the checkpoint with `smallgatecnn_cv_best_fold_state.pth` to use the compact model. Architecture detection is automatic. The optional `--crop LEFT TOP RIGHT BOTTOM` rectangle uses pixels in the orientation-corrected image. Softmax scores are not calibrated confidence estimates.

## Evaluate both models

```bash
python evaluate_photos.py --photos PhotosInTheWild --weights models/resnet18_cv_best_fold_state.pth models/smallgatecnn_cv_best_fold_state.pth --geometry --output outputs/photos_evaluation.json
python gallery.py --photos PhotosInTheWild --results outputs/photos_evaluation.json --output outputs/gallery.html
```

For this comparison I limited the longest side to 640 pixels for the geometric method and used grayscale images for both networks. The evaluation keeps the weights and thresholds fixed.

## Try the geometric method without weights

```bash
python geometry_gap.py --data-root PhotosInTheWild --output-root outputs/geometry --limit 1
```

This command uses the original resolution. Results can vary with image scale.
