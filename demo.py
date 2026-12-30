"""Classify a gate image and save an annotated preview plus JSON probabilities."""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image, ImageOps, ImageDraw
from model import Model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', required=True, type=Path)
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--crop', nargs=4, type=int, metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'),
                   help='Optional gate rectangle in displayed image pixels.')
    p.add_argument('--output', type=Path, default=Path('outputs/prediction'))
    args = p.parse_args()
    torch.set_num_threads(2)
    with Image.open(args.image) as original:
        image = ImageOps.exif_transpose(original).convert('RGB')
    if args.crop:
        left, top, right, bottom = args.crop
        if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
            p.error('Crop must lie inside the image and have positive dimensions.')
        image = image.crop(tuple(args.crop))
    classifier = Model(args.weights, device='cpu')
    result = classifier.predict_pil([image])[0]
    result.update({'architecture': classifier.architecture, 'image': args.image.name,
                   'crop': args.crop, 'note': 'Softmax scores are uncalibrated. Input should show one gate.'})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    preview = ImageOps.contain(image, (900, 900))
    canvas = Image.new('RGB', (max(460, preview.width), preview.height+56), 'white')
    canvas.paste(preview, (0, 56))
    ImageDraw.Draw(canvas).text((12, 14), f"{result['label'].upper()} | score {max(result['probabilities'].values()):.3f} | {classifier.architecture}", fill='black')
    canvas.save(args.output.with_suffix('.png'))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
