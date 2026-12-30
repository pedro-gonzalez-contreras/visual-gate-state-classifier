"""Reproduce the two Grad-CAM figures using a local ResNet18 checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from model import Model


def explain(net, tensor):
    features = []
    handle = net.layer4[-1].register_forward_hook(lambda m, args, value: features.append(value))
    try:
        logits = net(tensor[None])
        predicted = logits.argmax(1).item()
        gradient, = torch.autograd.grad(logits[0, predicted], features[0])
        weights = gradient.mean((2, 3), keepdim=True)
        heat = (weights * features[0]).sum(1, keepdim=True).relu()
        heat = torch.nn.functional.interpolate(heat, tensor.shape[-2:], mode="bilinear",
                                               align_corners=False)[0, 0].detach()
        return predicted, heat / heat.max().clamp_min(1e-12)
    finally:
        handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/gradcam"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    classifier = Model(args.weights, device="cpu")
    report = json.loads(Path("results/photos_evaluation.json").read_text())
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != report["models"]["resnet18"]["sha256"]:
        raise ValueError("Expected the ResNet18 checkpoint used in the published comparison")
    args.output.mkdir(parents=True, exist_ok=True)
    for label in ["closed", "open"]:
        rows = [r for r in report["images"] if r["label"] == label]
        fig, axes = plt.subplots((len(rows)+2)//3, 3, figsize=(10, 3.5*((len(rows)+2)//3)),
                                 layout="constrained")
        for ax in axes.flat:
            ax.axis("off")
        for ax, row in zip(axes.flat, rows):
            path = Path("PhotosInTheWild") / row["image"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Unexpected input")
            with Image.open(path) as im:
                tensor = classifier.preprocess(im)
            index, heat = explain(classifier.model, tensor)
            prediction = classifier.class_names[index]
            assert prediction == row["resnet18"]["label"]
            ax.imshow(tensor[0].numpy(), cmap="gray")
            ax.imshow(heat.numpy(), cmap="inferno", vmin=0, vmax=1, alpha=heat.numpy()*.8)
            ax.set_title(f"{path.stem}  |  {label}  →  {prediction}",
                         color="#07766c" if prediction == label else "#b33723")
        fig.savefig(args.output / f"{label}_gates.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()
