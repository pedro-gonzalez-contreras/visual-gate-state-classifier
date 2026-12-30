"""Gate-state classifiers with deterministic preprocessing and local checkpoints."""
from pathlib import Path
from typing import Sequence
import torch
from torch import nn
from PIL import Image, ImageOps
from torchvision import models, transforms
from torchvision.transforms import v2


class SmallGateCNN(nn.Module):
    """Two convolutional blocks and global average pooling."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.3), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class Model:
    """Load a trusted local checkpoint; never downloads or trains a model.

    Recovered fold checkpoints use grayscale notebook preprocessing. Legacy
    checkpoints with model metadata use the original RGB preprocessing unless
    explicitly overridden. Probability scores are softmax, not calibrated risk.
    """
    def __init__(self, weights_path, device=None, architecture='auto', grayscale=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.weights_path = Path(weights_path)
        checkpoint = torch.load(self.weights_path, map_location='cpu', weights_only=True)
        state = checkpoint.get('state_dict', checkpoint)
        self.class_names = list(checkpoint.get('class_names', ['closed', 'open']))
        if len(self.class_names) != 2 or set(self.class_names) != {'closed', 'open'}:
            raise ValueError('Checkpoint must declare exactly closed and open classes.')
        inferred = 'smallgatecnn' if 'features.0.weight' in state else 'resnet18' if 'conv1.weight' in state else None
        self.architecture = inferred if architecture == 'auto' else architecture
        if self.architecture == 'smallgatecnn':
            self.model = SmallGateCNN()
        elif self.architecture == 'resnet18':
            self.model = models.resnet18(weights=None)
            self.model.fc = nn.Sequential(nn.Dropout(.3), nn.Linear(self.model.fc.in_features, 2))
        else:
            raise ValueError('Unknown architecture; expected resnet18 or smallgatecnn.')
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.grayscale = bool(checkpoint.get('grayscale', 'model_name' not in checkpoint)) if grayscale is None else grayscale
        self.image_size = int(checkpoint.get('image_size', 224))
        mean = checkpoint.get('mean', [.485, .456, .406])
        std = checkpoint.get('std', [.229, .224, .225])
        if self.grayscale:
            # Match GateDataset (PIL L -> RGB) and the notebook's v2 tensor resize.
            self._transform = v2.Compose([v2.ToImage(), v2.Grayscale(num_output_channels=3),
                v2.ToDtype(torch.uint8, scale=True), v2.Resize((256, 256)), v2.CenterCrop(self.image_size),
                v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])
        else:
            self._transform = transforms.Compose([transforms.Resize((256, 256)),
                transforms.CenterCrop(self.image_size), transforms.ToTensor(), transforms.Normalize(mean, std)])

    def preprocess(self, image):
        image = image.convert('L').convert('RGB') if self.grayscale else image.convert('RGB')
        return self._transform(image)

    @torch.inference_mode()
    def predict_pil(self, images: Sequence[Image.Image]):
        if not images:
            return []
        batch = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        probabilities = self.model(batch).softmax(dim=1).cpu().tolist()
        return [{'label': self.class_names[max(range(2), key=lambda i: p[i])],
                 'probabilities': dict(zip(self.class_names, p))} for p in probabilities]

    def predict(self, images: Sequence[torch.Tensor]):
        converted = []
        for index, value in enumerate(images):
            if not isinstance(value, torch.Tensor):
                raise TypeError(f'Image {index} must be a tensor.')
            tensor = value.detach().cpu()
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0)
            if tensor.ndim != 3 or tensor.shape[0] not in (1, 3):
                raise ValueError('Expected C,H,W tensors with 1 or 3 channels.')
            if not tensor.numel() or not torch.isfinite(tensor).all():
                raise ValueError('Images must be nonempty and finite.')
            if tensor.min() < 0 or tensor.max() > 255:
                raise ValueError('Pixel range must be [0,1] or [0,255].')
            integer = not tensor.is_floating_point()
            tensor = tensor.float()
            if integer or tensor.max() > 1:
                tensor = tensor / 255
            converted.append(transforms.ToPILImage()(tensor))
        return [r['label'] for r in self.predict_pil(converted)]

    def predict_from_paths(self, paths):
        results = []
        for path in paths:
            with Image.open(path) as image:
                results.append(self.predict_pil([ImageOps.exif_transpose(image)])[0]['label'])
        return results
