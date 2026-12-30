"""Build a portable HTML gallery from an evaluation and its source photographs."""
import argparse
import base64
import hashlib
import html
import io
import json
from pathlib import Path
from PIL import Image, ImageOps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--photos', type=Path, default=Path('PhotosInTheWild'))
    p.add_argument('--results', type=Path, default=Path('results/photos_evaluation.json'))
    p.add_argument('--output', type=Path, default=Path('outputs/gallery.html'))
    a = p.parse_args()
    report = json.loads(a.results.read_text(encoding='utf-8'))
    methods = list(report['metrics']['crop'])
    cards = []
    for row in report['images']:
        path = (a.photos/row['image']).resolve()
        if not path.is_relative_to(a.photos.resolve()):
            raise ValueError('Image path escapes the photos folder.')
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Photo has changed since evaluation: {row["image"]}')
        with Image.open(path) as im:
            preview = ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'), (350,350))
            stream = io.BytesIO()
            preview.save(stream, format='JPEG', quality=82)
        encoded = base64.b64encode(stream.getvalue()).decode('ascii')
        descriptions = []
        for method in methods:
            predicted = row[method]['label']
            css = 'ok' if predicted == row['label'] else 'error'
            descriptions.append(f'<p class="{css}">{html.escape(method)}: <b>{html.escape(predicted)}</b></p>')
        wrong = any(row[m]['label'] != row['label'] for m in methods)
        cards.append(f'<article data-view="{row["view"]}" data-wrong="{str(wrong).lower()}"><img src="data:image/jpeg;base64,{encoded}" alt="Gate photograph"><h3>{html.escape(path.name)}</h3><p>Actual: <b>{row["label"]}</b> · {row["view"]}</p>{"".join(descriptions)}</article>')
    table = ''.join(f'<tr><td>{view}</td><td>{method}</td><td>{r["correct"]}/{r["samples"]}</td><td>{r["accuracy"]:.0%}</td></tr>' for view, values in report['metrics'].items() for method,r in values.items())
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gate state — photo evaluation</title><style>
body{font:16px system-ui;background:#f4f6fa;color:#17233a;max-width:1250px;margin:32px auto;padding:0 20px}
table{border-collapse:collapse;background:white}td,th{padding:9px 20px;border-bottom:1px solid #ddd;text-align:left}
nav{margin:24px 0;display:flex;gap:18px}select{font:inherit;padding:5px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:18px}
article{background:white;border-radius:12px;padding:14px;overflow:hidden}article img{width:100%;height:280px;object-fit:contain;background:#edf0f5}h3{font-size:13px;overflow-wrap:anywhere}.ok{color:#145c3d}.error{color:#b32929}p{line-height:1.5}article[hidden]{display:none}
</style><h1>Gate state: owner-photo evaluation</h1><p>One gate crop per capture. These examples were already explored during development; this is a descriptive comparison, not an independent test.</p>
<table><tr><th>View</th><th>Method</th><th>Correct</th><th>Accuracy</th></tr>''' + table + '''</table>
<nav><label><input id="errors" type="checkbox"> Only examples with an error</label></nav><section class="grid">''' + ''.join(cards) + '''</section>
<script>const errors=document.querySelector('#errors');function filter(){document.querySelectorAll('article').forEach(x=>x.hidden=(errors.checked&&x.dataset.wrong!=='true'))}errors.onchange=filter;filter();</script></html>'''
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(page, encoding='utf-8')
    print(a.output)


if __name__ == '__main__':
    main()
