# Visual Gate State Classifier

[Guía en español](GUIA_ES.md) · [English guide](GUIDE_EN.md)

I wanted to see how well a classifier could tell whether a ticket gate was open from a single photo. I fine-tuned ResNet18, trained a smaller CNN and compared both with a geometric rule based on symmetry and the gap between the gate panels.

I took 20 photos and cropped each one to show a single gate. **ResNet18 correctly classified all 11 closed gates but missed 7 of the 9 open ones.** That gave me 65% accuracy and just 22% recall for open gates.

## What did ResNet18 pick up on?

I used [Grad-CAM](gradcam.py) to see which parts of each image contributed to the predicted class. I took the feature maps from the last residual block (`layer4[-1]`) and weighted them using the gradients of the predicted class score. Each overlay shows the grayscale crop the network saw. I normalized each heatmap separately, so the colors show relative importance within that image.

### Open gates

![Grad-CAM for nine open gates. ResNet18 identified gate_12 and gate_20 as open.](assets/gradcam/open_gates.png)

Compare [gate_12](PhotosInTheWild/open/gate_12.jpg) and [gate_14](PhotosInTheWild/open/gate_14.jpg). Both gates are open. ResNet18 gave the first a 73% score for open and the second a **98% score for closed**. These are softmax scores, so a high score can still accompany a wrong prediction.

In several of the mistakes, the heatmap highlights signs or side panels. To check how much those details influence the prediction, I'd mask them one at a time and measure the change in the open score.

### Closed gates

![Grad-CAM for the eleven closed gates, all classified correctly](assets/gradcam/closed_gates.png)

The maps highlight parts of the barriers as well as nearby structures. I wanted to check the correct predictions too, since the model could use the same background clues in both cases.

## How the methods compare

| Method | Open gates identified | Closed gates identified | Accuracy |
|---|---:|---:|---:|
| ResNet18 | 2/9 | 11/11 | 65% |
| SmallGateCNN | 6/9 | 0/11 | 30% |
| Symmetry and gap | 4/9 | 7/11 | 55% |
| Always predict closed | 0/9 | 11/11 | 55% |

The geometric rule matched the accuracy of always predicting closed. Looking at the individual images explains why. It picked up four open gates and got four closed gates wrong. The smaller CNN found the most open gates, but it classified every closed gate as open.

I used these photos during development, and several have similar backgrounds. To measure how well the models generalize, I'd keep all photos from each location together and reserve new locations for testing.

## Explore the results

After cloning the repository, open [results/gallery.html](results/gallery.html) in a browser. The gallery works offline and lets you filter for images where at least one method made a mistake. The [evaluation file](results/photos_evaluation.json) contains the predictions, confusion matrices and macro F1 scores.

## Installation

I tested the project with Python 3.11. Run these commands from the repository root.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip install -r requirements.txt
```

`requirements-cpu.txt` selects CPU builds of PyTorch and torchvision. For other hardware, install compatible builds separately.

## Try the geometric method

This example runs without trained weights.

```bash
python geometry_gap.py --data-root PhotosInTheWild --output-root outputs/geometry --limit 1
```

The script uses the source resolution and can return an ambiguous result if it can't find the gate structure. For the comparison above I limited the longest side to 640 pixels, which can change the result.

## Classify a photo

The neural models require a compatible checkpoint. I haven't included the weights in this repository. Use a photo of a single gate or select one with `--crop LEFT TOP RIGHT BOTTOM` in pixels after image orientation is applied.

```bash
python demo.py --image "PhotosInTheWild/open/gate_12.jpg" --weights models/resnet18_cv_best_fold_state.pth --output outputs/example
```

The script detects the architecture from the checkpoint and saves an annotated PNG and a JSON file with the class scores. For both networks I used grayscale images, resized and center-cropped in [model.py](model.py).

## Run the comparison

With both checkpoints available locally, run the following commands to evaluate the models on CPU and build the gallery. The evaluation uses fixed weights and thresholds.

```bash
python evaluate_photos.py --photos PhotosInTheWild --weights models/resnet18_cv_best_fold_state.pth models/smallgatecnn_cv_best_fold_state.pth --geometry --output outputs/photos_evaluation.json
python gallery.py --photos PhotosInTheWild --results outputs/photos_evaluation.json --output outputs/gallery.html
```

To regenerate the heatmaps, run `python gradcam.py --weights models/resnet18_cv_best_fold_state.pth`. The script checks the hashes of the checkpoint and photos against the recorded evaluation.

## Training and tests

I used two convolutional blocks and global average pooling for [SmallGateCNN](model.py). It has 19,714 parameters compared with 11,177,538 for ResNet18.

[training.py](training.py) contains the epoch and early stopping functions. I copy the best weights so later updates can't change the saved state. I can't verify which fold produced each saved checkpoint, so I report results for the specific checkpoints identified by their hashes. The older [split evaluator](evaluate.py) uses a reconstructed 70/15/15 split and rejects cross-validation checkpoints.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests cover preprocessing, checkpoint loading, pixel scaling, invalid inputs, best-epoch preservation and ambiguous geometric predictions.

## License

[MIT](LICENSE) applies to the code. Photographs © Pedro Gonzalez Contreras, all rights reserved.
