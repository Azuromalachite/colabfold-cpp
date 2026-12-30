"""CPU gate for AF2/BioEmu model positions and authored output identities."""
import argparse
import copy
import json
from pathlib import Path
import struct
import subprocess


def _check(condition, message=""):
    if not condition:
        raise AssertionError(message)


def entries(path):
    binary = (path / 'model.bin').read_bytes()
    if len(binary) % 4 != 0:
        raise ValueError(f'model.bin byte length {len(binary)} is not a multiple of 4')
    total_words = len(binary) // 4
    result = {}
    for lineno, line in enumerate((path / 'model.idx').read_text().splitlines(), 1):
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f'malformed model.idx line {lineno}: {line!r}')
        kind, name, *v = parts
        if name in result:
            raise ValueError(f'duplicate model.idx key {name!r} at line {lineno}')
        if kind == 'm':
            if not v:
                raise ValueError(f'missing metadata value for {name!r} at line {lineno}')
            result[name] = (kind, tuple(v))
        elif kind in ('t', 'i'):
            if len(v) != 2:
                raise ValueError(f'malformed {kind!r} entry for {name!r} at line {lineno}')
            offset, size = int(v[0]), int(v[1])
            if offset < 0 or size < 0:
                raise ValueError(f'negative offset/size for {name!r} at line {lineno}: {offset}, {size}')
            if offset + size > total_words:
                raise ValueError(
                    f'out-of-bounds slice for {name!r} at line {lineno}: {offset} + {size} > {total_words}'
                )
            result[name] = (kind, binary[4 * offset:4 * (offset + size)])
        else:
            raise ValueError(f'unknown model.idx entry kind {kind!r} for {name!r} at line {lineno}')
    return result


def integers(e, key):
    kind, b = e[key]
    if kind != 'i':
        raise ValueError(f'expected integer entry for {key!r}, got {kind!r}')
    if len(b) % 4 != 0:
        raise ValueError(f'integer entry {key!r} byte length {len(b)} is not a multiple of 4')
    return struct.unpack('<' + 'i' * (len(b) // 4), b)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--featuriser-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--ccd', type=Path, required=True)
    parser.add_argument('--af2-weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    base = dict(name='numbering', modelSeeds=[7], dialect='alphafold3', version=1,
                sequences=[{'protein': {'id': 'LONGA', 'sequence': 'AGS', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
                           {'protein': {'id': 'LONGB', 'sequence': 'AG', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
                residueNumbering={'LONGA': [1, 2, 3], 'LONGB': [1, 2]},
                modelResidueNumbering={'LONGA': [1, 2, 3], 'LONGB': [1, 2]})
    rows = []
    for port in ['af2', 'bioemu2']:
        generated = {}
        for variant in ['dense', 'authored', 'gap']:
            job = copy.deepcopy(base)
            if variant != 'dense':
                job['residueNumbering'] = {'LONGA': [9, 15, 21], 'LONGB': [4, 7]}
            if variant == 'gap':
                job['modelResidueNumbering'] = {'LONGA': [1, 2, 6], 'LONGB': [1, 5]}
            if port == 'af2':
                for x in job['sequences']:
                    x['protein'].pop('unpairedMsa')
                    x['protein'].pop('pairedMsa')
            path = out / port / variant
            path.mkdir(parents=True)
            source = path / 'job.json'
            source.write_text(json.dumps(job))
            cmd = [str(args.featuriser_dir.resolve() / f'{port}-featurise'), str(path), f'--job={source}']
            if port == 'af2':
                cmd += [f'--weights={args.af2_weights.resolve()}', '--recycles=1']
            else:
                cmd += [f'--ccd={args.ccd.resolve()}']
            p = subprocess.run(cmd, text=True, capture_output=True)
            (path / 'log.txt').write_text(p.stdout + p.stderr)
            _check(p.returncode == 0, p.stderr)
            generated[variant] = entries(path)
            if port == 'bioemu2':
                identity = json.loads((path / 'confidence.template.json').read_text())
                expected = job['residueNumbering']['LONGA'] + job['residueNumbering']['LONGB']
                _check(identity['token_res_ids'] == expected, identity)
                _check(
                    len(identity['atoms']) == sum(
                        line.startswith(('ATOM', 'HETATM')) for line in (path / 'pdb.template').read_text().splitlines()
                    ),
                    'bioemu2 atom count mismatch',
                )
                _check(set(a[1] for a in identity['atoms']) == {'LONGA', 'LONGB'}, 'bioemu2 chain id mismatch')
            else:
                _check(
                    integers(generated[variant], 'output_residue_index') == tuple(
                        n - 1 for c in ['LONGA', 'LONGB'] for n in job['residueNumbering'][c]
                    ),
                    'af2 output_residue_index mismatch',
                )
        _check(generated['dense'].keys() == generated['authored'].keys(),
               (port, 'authored key mismatch', sorted(generated['dense'].keys() ^ generated['authored'].keys())))
        changed = [k for k in generated['dense'] if generated['dense'][k] != generated['authored'][k]]
        _check(changed == (['output_residue_index'] if port == 'af2' else []), changed)
        _check(generated['authored'].keys() == generated['gap'].keys(),
               (port, 'gap key mismatch', sorted(generated['authored'].keys() ^ generated['gap'].keys())))
        gaps = [k for k in generated['authored'] if generated['authored'][k] != generated['gap'][k]]
        _check(gaps == ['residue_index'], gaps)
        rows.append(dict(port=port, authored_changes=changed, gap_changes=gaps,
                         model_gap_positions=integers(generated['gap'], 'residue_index')))
    (out / 'report.json').write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
