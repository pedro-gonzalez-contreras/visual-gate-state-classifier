"""Local development evaluation. Reconstructed splits are not a new held-out test."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
from torchvision.transforms import ToTensor
from geometry_gap import analyse_image
from model import Model


def metrics(truth, predicted):
    return {'samples': len(truth), 'accuracy_including_abstentions': accuracy_score(truth, predicted),
            'abstentions': sum(p == 'ambiguous' for p in predicted),
            'confusion_labels': ['closed', 'open', 'ambiguous'],
            'confusion_matrix': confusion_matrix(truth, predicted, labels=['closed', 'open', 'ambiguous']).tolist(),
            'report': classification_report(truth, predicted, labels=['closed', 'open'],
                                             output_dict=True, zero_division=0)}


def split_memberships(labels, source):
    if source == 'personal':
        return {i: 'external' for i in range(len(labels))}
    train, other = train_test_split(np.arange(len(labels)), test_size=.3, stratify=labels, random_state=42)
    val, test = train_test_split(other, test_size=.5, stratify=np.array(labels)[other], random_state=42)
    return {int(i): name for name, ids in [('train', train), ('validation', val), ('test', test)] for i in ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--source', choices=['project', 'personal'], required=True,
                        help='Private original data or separately evaluated owner photographs.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    metadata = torch.load(args.weights, map_location='cpu', weights_only=True)
    if args.source == 'project' and 'model_name' not in metadata:
        parser.error('Reconstructed 70/15/15 partitions apply only to the legacy checkpoint. Use evaluate_photos.py for recovered cross-validation weights.')
    args.output = args.output or Path('outputs')/(args.source+'_evaluation.json')
    paths = [p for label in ['open', 'closed'] for p in sorted((args.data_root/label).glob('*.jpg'))]
    if not paths:
        parser.error('No open/closed JPG images found.')
    labels = [p.parent.name for p in paths]
    splits = split_memberships(labels, args.source)
    torch.set_num_threads(2)
    classifier = Model(args.weights, device=torch.device('cpu'))
    rows, pixels = [], []
    converter = ToTensor()
    for path in paths:
        with Image.open(path) as image:
            pixels.append(converter(image.convert('RGB')))
    predictions = []
    for start in range(0, len(paths), 16):
        predictions.extend(classifier.predict(pixels[start:start+16]))
    hashes = defaultdict(list)
    for i, path in enumerate(paths):
        geometry = analyse_image(path, args.output.parent/'visuals', labels[i], save_visuals=False)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        relative = path.relative_to(args.data_root).as_posix()
        hashes[digest].append(relative)
        rows.append({'image': relative, 'sha256': digest, 'label': labels[i],
                     'dataset_source': args.source, 'evaluation_partition': splits[i], 'resnet18': predictions[i],
                     'geometry': geometry.decision, 'geometry_reason': geometry.reason})
    results = {}
    partitions = ['all', 'train', 'validation', 'test'] if args.source == 'project' else ['external']
    for split in partitions:
        selected = rows if split == 'all' else [r for r in rows if r['evaluation_partition'] == split]
        results[split] = {method: metrics([r['label'] for r in selected], [r[method] for r in selected])
                          for method in ['resnet18', 'geometry']}
    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=True)
    protocol = ('Reconstructed notebook split: sorted open then closed, stratified 70/15/15, seed 42. Original membership was not saved; matching recorded metrics does not prove split provenance.'
                if args.source == 'project' else 'Separate owner-photo evaluation. No fitting, split selection or threshold tuning. Independence depends on how this model was trained and selected; the source flag alone does not establish it.')
    payload = {'status': 'Development evaluation; publication requires checking the data source.',
               'dataset_source': args.source, 'split_protocol': protocol,
               'class_counts': dict(Counter(labels)), 'exact_duplicates': [v for v in hashes.values() if len(v)>1],
               'weights_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest(),
               'checkpoint_recorded_metrics': {k:checkpoint.get(k) for k in ['best_val_acc', 'test_accuracy']},
               'versions': {'torch': torch.__version__, 'numpy': np.__version__, 'opencv': cv2.__version__},
               'metrics': results, 'images': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({split:{method:{'n': m['samples'], 'accuracy': m['accuracy_including_abstentions'],
                                    'abstentions':m['abstentions']} for method,m in methods.items()}
                      for split, methods in results.items()}, indent=2))


if __name__ == '__main__':
    main()
