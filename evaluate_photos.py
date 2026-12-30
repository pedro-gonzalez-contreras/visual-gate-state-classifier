"""Compare recovered models on authorized gate crops."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from model import Model
from geometry_gap import analyse_image


def metrics(rows, method):
    truth = [r['label'] for r in rows]
    predictions = [r[method]['label'] for r in rows]
    return {'samples': len(rows), 'correct': sum(a == b for a,b in zip(truth, predictions)),
            'accuracy': float(accuracy_score(truth, predictions)),
            'macro_f1': float(f1_score(truth, predictions, labels=['closed','open'], average='macro', zero_division=0)),
            'abstentions': predictions.count('ambiguous'),
            'confusion_labels': ['closed', 'open', 'ambiguous'],
            'confusion_matrix': confusion_matrix(truth, predictions, labels=['closed','open','ambiguous']).tolist()}


def collect_photos(root):
    rows = []
    for view, suffix in [('crop', '')]:
        for label in ['closed', 'open']:
            folder = root / (label+suffix)
            if not folder.is_dir():
                raise ValueError(f'Missing folder: {folder}')
            paths = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in {'.jpg','.jpeg','.png'} and not p.name.startswith('._')]
            if not paths:
                raise ValueError(f'No images in {folder}')
            for path in paths:
                rows.append({'image': path.relative_to(root).as_posix(), 'view': view, 'label': label,
                             'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photos', type=Path, default=Path('PhotosInTheWild'))
    parser.add_argument('--weights', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('outputs/photos_evaluation.json'))
    parser.add_argument('--geometry', action='store_true', help='Also run the exploratory geometric baseline.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        rows = collect_photos(args.photos)
    except ValueError as exc:
        parser.error(str(exc))
    models = {}
    for weights in args.weights:
        model = Model(weights, device='cpu')
        key = model.architecture
        if key in models:
            parser.error(f'Provide at most one checkpoint per architecture ({key}).')
        models[key] = {'sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
                       'parameters': sum(p.numel() for p in model.model.parameters()),
                       'grayscale': model.grayscale}
        for row in rows:
            with Image.open(args.photos/row['image']) as image:
                row[key] = model.predict_pil([ImageOps.exif_transpose(image)])[0]
        print(f'Evaluated {key}: {len(rows)} views', flush=True)
    methods = list(models)
    if args.geometry:
        for row in rows:
            result = analyse_image(args.photos/row['image'], args.output.parent/'geometry', row['label'], save_visuals=False, max_side=640)
            row['geometry'] = {'label': result.decision, 'reason': result.reason}
        methods.append('geometry')
    results = {view: {method: metrics([r for r in rows if r['view']==view], method) for method in methods} for view in ['crop']}
    payload = {'protocol': 'Descriptive evaluation on owner photos already explored in development. One authorized gate crop per capture. No fitting or tuning in this script.',
               'geometry_max_side': 640 if args.geometry else None,
               'models': models, 'metrics': results, 'images': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
