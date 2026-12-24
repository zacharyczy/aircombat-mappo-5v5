"""Prepare a fresh run from BC or restore the submitted experiment for auditing."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / 'results_bc5'
OUT = ROOT / 'runs' / 'bc5'


def manifest():
    return json.loads((PUBLIC / 'manifest.json').read_text(encoding='utf-8'))


def checked(name):
    path = PUBLIC / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest()['sha256'][name]:
        raise ValueError(f'File does not match experiment manifest: {name}')
    return path


def prepare(full):
    if OUT.exists():
        raise SystemExit(f'Already exists: {OUT}. Use a fresh clone for another experiment.')
    OUT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='bc5-import-', dir=OUT.parent) as tmp:
        work = Path(tmp) / 'bc5'
        (work / 'bc').mkdir(parents=True)
        (work / 'bc/final.pt').write_bytes(checked('models/bc.pt').read_bytes())
        (work / 'bc/complete.json').write_text(
            json.dumps(manifest()['bc'], indent=2), encoding='utf-8')
        if full:
            with ZipFile(checked('records.zip')) as z:
                for member in z.infolist():
                    p = work / member.filename
                    if not p.resolve().is_relative_to(work.resolve()) or p.exists():
                        raise ValueError(member.filename)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(z.read(member))
            for tag, selection in manifest()['selection'].items():
                for step in {selection['best'], selection['last']}:
                    path = work / tag / 'checkpoints' / f'{step}.pt'
                    path.write_bytes(checked(f'models/{tag}_{step}.pt').read_bytes())
        work.rename(OUT)
    print('Loaded evaluation archive' if full else 'Ready for new training from BC', OUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['bc', 'archive'])
    prepare(parser.parse_args().mode == 'archive')
