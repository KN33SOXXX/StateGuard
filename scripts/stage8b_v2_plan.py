"""Derive two execution schedules without rewriting or re-ranking the frozen training split."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

from scripts.stage8b_manifest import freeze, manifest, require

SOURCE = {
    'oec_25': '99d68f42d8ff21ddbb7391f48868e7ffc4574e53c9834ffc110e9d2a868e3cbe',
    'train_ext_35': '9c296bdafe77b381a11b7bee808684e50e3623ff5bb9c155c4395a0b36a203d5',
    'train_89': '05724970eb75c7ebf806bc4260705aa0871ec3ab354d38f1b4bcb7d9be54e1ab',
}


def schedule(oec, extension):
    require(Counter(r['domain'] for r in oec) == dict(multi_apps=17, os=4, vs_code=2, thunderbird=1, vlc=1)
            and len(set(r['id'] for r in oec)) == 25, 'OEC roster changed')
    require(Counter(r['domain'] for r in extension) == dict(multi_apps=5, libreoffice_calc=14, libreoffice_impress=16)
            and len(set(r['id'] for r in extension)) == 35, 'Extension changed')
    pilot = []
    for domain in ('os', 'vs_code', 'vlc', 'multi_apps'):
        candidates = [r for r in oec if r['domain'] == domain]
        # Prefer a cross-app task without an Office dependency. Frozen order breaks ties.
        pilot.append(min(candidates, key=lambda r: any(a.startswith('libreoffice') for a in r['related_apps'])))
    rest = [r for r in oec if r not in pilot]
    return [pilot, rest[:10], rest[10:]], [[r for r in extension if r['domain'] == 'multi_apps']]


def derive(root):
    docs = {}
    for key, expected in SOURCE.items():
        raw = (root / 'manifests' / (key + '.json')).read_bytes()
        require(sha256(raw).hexdigest() == expected, 'Invalid source: ' + key)
        docs[key] = json.loads(raw)
    groups = schedule(docs['oec_25']['tasks'], docs['train_ext_35']['tasks'])
    plans = {}
    for name, parent, blocks in zip(('oec_plan', 'native_5'), ('oec_25', 'train_ext_35'), groups):
        rows = sum(blocks, [])
        ids = [[r['id'] for r in block] for block in blocks]
        require(set(sum(ids, [])) <= set(docs['train_89']['task_ids']), 'Outside training split')
        plans[name] = dict(manifest(name, rows, ids, docs[parent]), stage='8B-v2',
                           source_manifest=parent, source_sha256=SOURCE[parent])
    require(plans['oec_plan']['sorted_task_ids_sha256'] == docs['oec_25']['sorted_task_ids_sha256'],
            'OEC membership drift')
    return plans


def verify(root):
    plans = derive(root)
    for key, doc in plans.items():
        require(json.loads((root / 'manifests' / (key + '.json')).read_bytes()) == doc, 'Plan drift')
    return plans


if __name__ == '__main__':
    root = Path(os.environ['R8BV2_ROOT'])
    if root != Path(os.environ['SG_PAPER_ROOT']) / 'stage8b_v2_stagnation_oec' or root.resolve() != root:
        raise ValueError('Refuse to edit historical plans')
    for key, doc in derive(root).items():
        freeze(root / 'manifests' / (key + '.json'), doc)
    verify(root)
