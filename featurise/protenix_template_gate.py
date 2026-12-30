"""Check consumed Protenix/Mol template padding and class order on a supplied job.

The job must have a template on its first protein and another untemplated chain.
Only CPU features are produced. Seed and all supplied chemistry stay fixed.
"""
import argparse
import array
import copy
import json
import subprocess
from pathlib import Path

REMAP = list(range(21)) + [31, 21, 22, 23, 24, 26, 27, 28, 29, 25]


def load_job(raw):
    if isinstance(raw, list):
        if len(raw) != 1:
            raise ValueError(f'job JSON list must contain exactly one job, got {len(raw)}')
        raw = raw[0]
    if not isinstance(raw, dict):
        raise TypeError('job JSON must be an object or a single-element list of one object')
    sequences = raw.get('sequences')
    if not isinstance(sequences, list) or not sequences:
        raise ValueError('job must have a non-empty sequences list')
    first = sequences[0]
    if not isinstance(first, dict) or not isinstance(first.get('protein'), dict):
        raise TypeError('job first sequence entry must be a protein')
    protein = first['protein']
    first_id = protein.get('id')
    if isinstance(first_id, list) and len(first_id) != 1:
        raise ValueError('job first protein must be a single chain so other chains stay untemplated')
    templates = protein.get('templates')
    if not isinstance(templates, list) or not templates:
        raise ValueError('job first protein must have at least one template')
    other_chains = 0
    for entry in sequences[1:]:
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError('each sequence entry must be a single-key entity object')
        kind, body = next(iter(entry.items()))
        if not isinstance(body, dict):
            raise TypeError(f'sequence entry {kind} must be an object')
        ids = body.get('id')
        count_ids = len(ids) if isinstance(ids, list) else 1
        if count_ids < 1:
            raise ValueError(f'sequence entry {kind} must name at least one chain')
        if kind == 'protein' and body.get('templates'):
            raise ValueError('non-first chains must be untemplated so untemplated padding is checked')
        other_chains += count_ids
    if other_chains < 1:
        raise ValueError('job must have at least one other untemplated chain beyond the first protein')
    return raw


def build_variant(original, count):
    job = copy.deepcopy(original)
    chain = job['sequences'][0]['protein']
    chain['templates'] = chain['templates'][:1] * count
    return job


def read_export(path):
    idx = {p[1]: p[2:] for line in (path / 'model.idx').read_text().splitlines()
           if (p := line.split())}
    def read(name, code):
        offset, count = map(int, idx[name])
        if code == 'i':
            result = array.array('i')
        elif code == 'f':
            result = array.array('f')
        else:
            raise ValueError(f'unsupported array code: {code}')
        with (path / 'model.bin').open('rb') as f:
            f.seek(4 * offset)
            result.fromfile(f, count)
        return result
    return idx, read


def check_export(dest, family, count):
    idx, read = read_export(dest)
    n = int(idx['batch.tokens'][0])
    assert n > 0, (family, count, n)
    asym = read('batch.asymId', 'i')
    assert len(asym) == n, (family, count, len(asym), n)
    first_asym = asym[0]
    assert any(a != first_asym for a in asym), (family, count, 'expected at least two chains in batch.asymId')
    slot = 0
    first_slot_types = None
    for k in range(int(idx['template.passes'][0])):
        repeat = int(idx[f'template.{k}.repeat'][0])
        assert repeat > 0, (family, count, k, repeat)
        types = read(f'template.{k}.aatype', 'i')
        inds = read(f'template.{k}.featuresIdx', 'i')
        vals = read(f'template.{k}.featuresVal', 'f')
        width = int(idx[f'template.{k}.featuresK'][0])
        assert len(types) == n, (family, count, k, len(types), n)
        assert width > 0 and len(inds) == n * n * width and len(vals) == n * n * width, (
            family, count, k, width, len(inds), len(vals), n)
        for _ in range(repeat):
            for t in range(n):
                assert 0 <= types[t] < len(REMAP), (family, count, slot, t, types[t])
                if slot == 0 and (count == 0 or asym[t] != first_asym):
                    assert types[t] == 21, (family, count, slot, t, types[t])
                elif slot >= count or (slot > 0 and asym[t] != first_asym):
                    assert types[t] == 0, (family, count, slot, t, types[t])
            if slot < count:
                first_chain_types = [types[t] for t in range(n) if asym[t] == first_asym]
                assert any(tt != 21 for tt in first_chain_types), (
                    family, count, slot, 'active template slot has no aligned residues on first chain')
                if first_slot_types is None:
                    first_slot_types = first_chain_types
                else:
                    assert first_chain_types == first_slot_types, (
                        family, count, slot, first_chain_types, first_slot_types)
            for i in range(n):
                for j in range(n):
                    at = (i * n + j) * width
                    row = {}
                    for q in range(at, at + width):
                        col = inds[q]
                        if col < 0:
                            continue
                        assert col not in row, (family, count, slot, i, j, col)
                        row[col] = vals[q]
                    for start, token in ((40, j), (72, i)):
                        band = [(col - start, value) for col, value in row.items()
                                if start <= col < start + 32]
                        bad = [(offset, value) for offset, value in band
                               if value not in (0.0, 1.0)]
                        assert not bad, (family, count, slot, i, j, start, bad)
                        active = [offset for offset, value in band if value == 1.0]
                        assert active == [REMAP[types[token]]], (family, count, slot, i, j, active)
            slot += 1
    assert slot == 4, (family, count, slot)
    return {'family': family, 'real_templates': count, 'slots': slot, 'tokens': n}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True)
    parser.add_argument('--ccd', required=True)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    original = load_job(json.loads(args.job.read_text()))
    args.out.mkdir(parents=True, exist_ok=False)
    reports = []
    for family in ('protenix2', 'mol1'):
        for count in (0, 1, 2):
            job = build_variant(original, count)
            dest = args.out / f'{family}-{count}'
            dest.mkdir()
            path = dest / 'job.json'
            path.write_text(json.dumps(job))
            with (dest / 'export.log').open('w') as log:
                subprocess.run([args.binary, str(dest), f'--job={path}', f'--ccd={args.ccd}',
                                f'--family={family}', '--no-weights', '--seed=1'],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            reports.append(check_export(dest, family, count))
            (args.out / 'report.json').write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps(reports))


if __name__ == '__main__':
    main()
