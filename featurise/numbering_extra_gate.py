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


def expected_model_residue_index(port, job):
    chains = ('LONGA', 'LONGB')
    if port == 'af2':
        return tuple(n - 1 for c in chains for n in job['modelResidueNumbering'][c])
    # BioEmu2 preserves each chain's dense cumulative 0-based origin and applies only within-chain model gaps.
    expected = []
    origin = 0
    for c in chains:
        nums = job['modelResidueNumbering'][c]
        first = nums[0]
        expected.extend(origin + (n - first) for n in nums)
        origin += len(nums)
    return tuple(expected)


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
    pdb_letter = {'LONGA': 'A', 'LONGB': 'B'}
    rows = []
    for port in ['af2', 'bioemu2']:
        generated = {}
        for variant in ['dense', 'authored', 'gap']:
            job = copy.deepcopy(base)
            residue_numbering = {'LONGA': [1, 2, 3], 'LONGB': [1, 2]}
            model_numbering = {'LONGA': [1, 2, 3], 'LONGB': [1, 2]}
            if variant != 'dense':
                residue_numbering = {'LONGA': [9, 15, 21], 'LONGB': [4, 7]}
                job['residueNumbering'] = residue_numbering
            if variant == 'gap':
                model_numbering = {'LONGA': [1, 2, 6], 'LONGB': [1, 5]}
                job['modelResidueNumbering'] = model_numbering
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
            got_res = integers(generated[variant], 'residue_index')
            want_res = expected_model_residue_index(port, {'modelResidueNumbering': model_numbering})
            _check(got_res == want_res, (port, variant, 'residue_index mismatch', got_res, want_res))
            if port == 'bioemu2':
                identity = json.loads((path / 'confidence.template.json').read_text())
                expected_chain_res = [
                    (c, n) for c in ('LONGA', 'LONGB') for n in residue_numbering[c]
                ]
                expected_tokens = [n for _, n in expected_chain_res]
                _check(identity['token_res_ids'] == expected_tokens, identity)
                pdb_atom_lines = [
                    line for line in (path / 'pdb.template').read_text().splitlines()
                    if line.startswith(('ATOM  ', 'HETATM'))
                ]
                _check(len(pdb_atom_lines) > 0, 'bioemu2 pdb.template has no atom records')
                _check(len(identity['atoms']) == len(pdb_atom_lines), 'bioemu2 atom count mismatch')
                atom_residues = []
                for atom, line in zip(identity['atoms'], pdb_atom_lines):
                    _check(len(atom) >= 3, ('bioemu2 malformed atom metadata', atom))
                    chain_id, res_id = atom[1], atom[2]
                    _check(chain_id in pdb_letter, ('bioemu2 unexpected chain id', chain_id))
                    _check(len(line) >= 26, ('bioemu2 truncated pdb.template line', line))
                    _check(
                        line[21] == pdb_letter[chain_id],
                        ('bioemu2 pdb.template chain letter mismatch', chain_id, line[21], line),
                    )
                    pdb_res = int(line[22:26])
                    _check(
                        pdb_res == res_id,
                        ('bioemu2 pdb.template residue number mismatch', chain_id, res_id, pdb_res, line),
                    )
                    pair = (chain_id, res_id)
                    if not atom_residues or atom_residues[-1] != pair:
                        atom_residues.append(pair)
                _check(
                    atom_residues == expected_chain_res,
                    ('bioemu2 atom/pdb residue sequence mismatch', atom_residues, expected_chain_res),
                )
            else:
                _check(
                    integers(generated[variant], 'output_residue_index') == tuple(
                        n - 1 for c in ['LONGA', 'LONGB'] for n in residue_numbering[c]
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
