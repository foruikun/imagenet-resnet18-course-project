"""Convert the downloaded, pinned ImageNet shards to WNID ImageFolder directories."""
import ast
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data' / 'imagenet-1k'
OUTPUT = ROOT / 'data' / 'imagenet-imagefolder'


def convert_shard(entry, wnids):
    source = SOURCE / entry['path']
    marker = OUTPUT / '.conversion' / (source.stem + '.json')
    if marker.exists():
        return json.loads(marker.read_text(encoding='utf-8'))
    with source.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != entry['sha256']:
            raise ValueError(f'Source shard checksum mismatch: {source.name}')
    split = 'val' if entry['split'] == 'validation' else 'train'
    counts = Counter()
    row_index = 0
    with pq.ParquetFile(source) as parquet:
        metadata = json.loads(parquet.schema_arrow.metadata[b'huggingface'])
        names = metadata['info']['features']['label']['names']
        if names != LABEL_NAMES:
            raise ValueError(f'Label order mismatch in {source.name}')
        for batch in parquet.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                label = row['label']
                if type(label) is not int or not 0 <= label < 1000:
                    raise ValueError(f'Invalid label in {source.name}')
                content = row['image']['bytes']
                with Image.open(io.BytesIO(content)) as image:
                    image.convert('RGB').load()
                target = OUTPUT / split / wnids[label] / f'{source.stem}_{row_index:06d}.JPEG'
                if not target.exists():
                    temporary = target.with_suffix('.tmp')
                    temporary.write_bytes(content)
                    temporary.replace(target)
                elif target.read_bytes() != content:
                    raise ValueError(f'Existing image differs: {target}')
                counts[label] += 1
                row_index += 1
    result = dict(source=entry['path'], source_sha256=entry['sha256'],
                  rows=row_index, counts=dict(counts), all_images_decoded=True)
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(json.dumps(result), encoding='utf-8')
    temporary.replace(marker)
    print(f'{source.name}: extracted and decoded {row_index} images', flush=True)
    return result


def main():
    global LABEL_NAMES
    manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf-8'))
    tree = ast.parse((SOURCE / 'classes.py').read_text(encoding='utf-8'))
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'IMAGENET2012_CLASSES'
                              for target in node.targets))
    mapping = ast.literal_eval(assignment.value.args[0])
    wnids = list(mapping)
    LABEL_NAMES = list(mapping.values())
    model = json.loads((Path(__file__).parent / 'model_config.json').read_text(encoding='utf-8'))
    if len(wnids) != 1000 or wnids != sorted(wnids):
        raise ValueError('Expected 1000 WNIDs in ImageFolder order')
    model_names = [model['id2label'][str(i)] for i in range(1000)]
    # The dataset disambiguates the construction crane from the bird as "crane2".
    model_names[517] = 'crane2' if model_names[517] == 'crane' else model_names[517]
    if LABEL_NAMES != model_names:
        raise ValueError('Dataset labels differ from the model configuration')
    (OUTPUT / '.conversion').mkdir(parents=True, exist_ok=True)
    for split in ('train', 'val'):
        for wnid in wnids:
            (OUTPUT / split / wnid).mkdir(parents=True, exist_ok=True)
    files = sorted(manifest['files'], key=lambda entry: (entry['split'] != 'validation', entry['index']))
    totals = {'train': Counter(), 'validation': Counter()}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for entry, result in zip(files, pool.map(lambda entry: convert_shard(entry, wnids), files)):
            totals[entry['split']].update({int(k): v for k, v in result['counts'].items()})
    if sum(totals['train'].values()) != 1281167 or min(totals['train'].values()) < 100:
        raise ValueError('Training inventory mismatch')
    if set(totals['validation']) != set(range(1000)) or set(totals['validation'].values()) != {50}:
        raise ValueError('Validation inventory mismatch')
    report = dict(source_repo=manifest['repo'], revision=manifest['revision'],
                  mapping_source='classes.py from the same pinned dataset revision',
                  class_to_idx={wnid: i for i, wnid in enumerate(wnids)},
                  counts={split: sum(counts.values()) for split, counts in totals.items()},
                  all_source_sha256_verified=True, all_images_decoded=True)
    (OUTPUT / 'conversion_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('COMPLETE', report['counts'], flush=True)


if __name__ == '__main__':
    main()
