#!/usr/bin/env python3
"""CPU regression gate: authored labels must not change model features.

Supply a job with the chemistry, MSAs and templates to exercise. No weights are
needed for AF3-family exports; ESMFold2 needs --fold-bundle for CCD conformers.
Example: python featurise/numbering_gate.py --job input.json --ccd components.cif
"""

import argparse
import copy
import json
from pathlib import Path
import struct
import subprocess
import tempfile


def _check(condition, message=""):
    if not condition:
        raise AssertionError(message)


def entries(path):
    binary = (path / "model.bin").read_bytes()
    if len(binary) % 4 != 0:
        raise ValueError(f"model.bin byte length {len(binary)} is not a multiple of 4")
    total_words = len(binary) // 4
    result = {}
    for lineno, line in enumerate((path / "model.idx").read_text().splitlines(), 1):
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"malformed model.idx line {lineno}: {line!r}")
        kind, name, *values = parts
        if name in result:
            raise ValueError(f"duplicate model.idx key {name!r} at line {lineno}")
        if kind == "m":
            if not values:
                raise ValueError(f"missing metadata value for {name!r} at line {lineno}")
            result[name] = (kind, tuple(values))
        elif kind in ("t", "i"):
            if len(values) != 2:
                raise ValueError(f"malformed {kind!r} entry for {name!r} at line {lineno}")
            offset, size = int(values[0]), int(values[1])
            if offset < 0 or size < 0:
                raise ValueError(f"negative offset/size for {name!r} at line {lineno}: {offset}, {size}")
            if offset + size > total_words:
                raise ValueError(
                    f"out-of-bounds slice for {name!r} at line {lineno}: {offset} + {size} > {total_words}"
                )
            result[name] = (kind, binary[4 * offset:4 * (offset + size)])
        else:
            raise ValueError(f"unknown model.idx entry kind {kind!r} for {name!r} at line {lineno}")
    return result


def integers(features, name):
    kind, data = features[name]
    if kind != "i":
        raise ValueError(f"expected integer entry for {name!r}, got {kind!r}")
    if len(data) % 4 != 0:
        raise ValueError(f"integer entry {name!r} byte length {len(data)} is not a multiple of 4")
    return struct.unpack("<" + "i" * (len(data) // 4), data)


def _check_secondary_residue_indices(label, features, residue_key):
    primary = integers(features, residue_key)
    if "batch.features.residueIndex" in features:
        got = integers(features, "batch.features.residueIndex")
        _check(got == primary, (label, "batch.features.residueIndex mismatch", got, primary))
    sbatch_keys = [k for k in ("sbatch.residueIndex", "sbatch.features.residueIndex") if k in features]
    if sbatch_keys:
        _check("structural.parent" in features, (label, "sbatch residueIndex present without structural.parent"))
        parents = integers(features, "structural.parent")
        n_primary = len(primary)
        for idx, parent in enumerate(parents):
            _check(0 <= parent < n_primary, (label, "out-of-bounds structural.parent", idx, parent, n_primary))
        expected_sbatch = tuple(primary[p] for p in parents)
        for key in sbatch_keys:
            got = integers(features, key)
            _check(got == expected_sbatch, (label, f"{key} mismatch", got, expected_sbatch))


def esmfold2_gap_bonds(features, chain_ids, job):
    """The synthetic gap breaks only implicit protein links between residues 1 and 2."""
    declared = set()
    types = job.get("bondedAtomTypes") or []
    for k, (a, b) in enumerate(job.get("bondedAtomPairs") or []):
        if types and types[k] == "metalc":
            continue
        if a[0] == b[0] and {a[1], b[1]} == {1, 2}:
            declared.add(a[0])

    tokens = {}
    for t, (chain, pos, mol) in enumerate(zip(integers(features, "asym_id"), integers(features, "residue_index"),
                                              integers(features, "mol_type"))):
        if mol == 0 and pos in (0, 1):
            tokens.setdefault((chain, pos), []).append(t)
    restype = integers(features, "res_type")
    n = len(restype)
    kind, data = features["token_bonds"]
    expected = bytearray(data)
    for chain, name in enumerate(chain_ids):
        left, right = tokens.get((chain, 0)), tokens.get((chain, 1))
        if not left or not right or name in declared or 22 not in (restype[left[0]], restype[right[0]]):
            continue
        links = [(i, j) for i in left for j in right if struct.unpack_from("<f", data, 4 * (i * n + j))[0]]
        _check(len(links) == 1, (name, "expected one dense ESMFold2 backbone link", links))
        i, j = links[0]
        for index in (i * n + j, j * n + i):
            _check(struct.unpack_from("<f", data, 4 * index)[0] == 1, (name, i, j))
            struct.pack_into("<f", expected, 4 * index, 0)
    return kind, expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--ccd", type=Path, required=True)
    parser.add_argument("--featuriser-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--family", default="af3")
    parser.add_argument("--fold-bundle", type=Path)
    args = parser.parse_args(argv)
    source = json.loads(args.job.read_text())
    if isinstance(source, list):
        source, = source
    dense = {}
    for entry in source["sequences"]:
        kind, body = next(iter(entry.items()))
        if kind not in ("protein", "dna", "rna"):
            continue
        ids = body["id"] if isinstance(body["id"], list) else [body["id"]]
        for chain in ids:
            dense[chain] = list(range(1, len(body["sequence"]) + 1))
    _check(dense, "The gate needs at least one polymer chain")
    authored = {chain: [100 * (i + 1) + 3 * r for r in values]
                for i, (chain, values) in enumerate(dense.items())}
    _check(max(max(v) for v in authored.values()) <= 9999, "authored residue numbers exceed 9999")
    base = copy.deepcopy(source)
    base["residueNumbering"] = dense
    base["modelResidueNumbering"] = source.get("modelResidueNumbering") or dense
    renumbered = copy.deepcopy(base)
    renumbered["residueNumbering"] = authored

    with tempfile.TemporaryDirectory(prefix="numbering-gate-") as temporary:
        root = Path(temporary)

        def export(job, label):
            path = root / label
            path.mkdir()
            job_path = path / "job.json"
            job_path.write_text(json.dumps(job))
            port = "ef2" if args.fold_bundle else "af3"
            command = [str(args.featuriser_dir.resolve() / f"{port}-featurise"), str(path),
                       f"--job={job_path}", f"--ccd={args.ccd.resolve()}"]
            command += ([f"--weights={args.fold_bundle.resolve()}"] if args.fold_bundle
                        else ["--no-weights", f"--family={args.family}", "--seed=7"])
            completed = subprocess.run(command, capture_output=True, text=True)
            _check(completed.returncode == 0, completed.stdout + completed.stderr)
            return path, entries(path)

        original_path, original = export(base, "original")
        changed_path, changed = export(renumbered, "renumbered")
        _check(original.keys() == changed.keys(),
               f"Authored labels changed feature keys: {sorted(original.keys() ^ changed.keys())}")
        different = [name for name in original if original[name] != changed[name]]
        _check(not different, f"Authored labels changed model features: {different}")

        # PDB atom identity and every explicit LINK must follow the authored labels.
        def output_lines(path):
            return (path / ("pdb.template" if args.fold_bundle else "template.pdb")).read_text().splitlines()

        original_lines, changed_lines = output_lines(original_path), output_lines(changed_path)
        _check(len(original_lines) == len(changed_lines), "output template line count mismatch")
        # A record carries one character of chain, so pdb.h pdbText writes the job's own id when every id is a
        # single letter and the positional letter of the asym otherwise. Read the asym order the export wrote
        # rather than assuming the ids are A, B, C: for a job whose chains are H and L this keyed the whole
        # comparison on letters no record holds, and `if chain in labels` below then asserted nothing changed.
        ids = (original_path / "chain_ids.txt").read_text().split()
        positional = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        own = bool(ids) and all(len(chain) == 1 for chain in ids)
        letter = {chain: chain if own else positional[i % len(positional)] for i, chain in enumerate(ids)}
        labels = {letter[chain]: {old: new for old, new in zip(values, authored[chain])}
                  for chain, values in dense.items()}
        _check(len(labels) == len(dense), "Two polymer chains share an output chain letter")
        atoms = links = matched_polymer_atoms = 0
        seen_chains = set()
        for left, right in zip(original_lines, changed_lines):
            is_atom = left.startswith(("ATOM  ", "HETATM"))
            fields = [(21, 22, 26)] if is_atom else (
                [(21, 22, 26), (51, 52, 56)] if left.startswith("LINK  ") else [])
            expected = left
            for chain_at, start, stop in fields:
                _check(len(left) >= stop, ("truncated PDB record", left))
                chain, number = left[chain_at], int(left[start:stop])
                if chain in labels:
                    _check(number in labels[chain], ("unexpected residue number in PDB record", chain, number, left))
                    expected = expected[:start] + f"{labels[chain][number]:4d}" + expected[stop:]
                    if is_atom:
                        matched_polymer_atoms += 1
                        seen_chains.add(chain)
            _check(right == expected, (left, right, expected))
            atoms += is_atom
            links += left.startswith("LINK  ")
        _check(atoms, "expected at least one output atom")
        _check(matched_polymer_atoms > 0, "no polymer atoms matched expected chain letters")
        _check(
            seen_chains == set(labels),
            f"missing polymer chains in output template: {sorted(set(labels) - seen_chains)}",
        )

        # The default is dense sequence positions even with arbitrary output IDs.
        default = copy.deepcopy(renumbered)
        default.pop("modelResidueNumbering")
        _, default_features = export(default, "default")
        explicit_dense = copy.deepcopy(default)
        explicit_dense["modelResidueNumbering"] = dense
        _, dense_features = export(explicit_dense, "dense")
        _check(default_features == dense_features, "default model numbering differed from explicit dense")

        # A true missing segment survives as an explicit model-position gap.
        gap = copy.deepcopy(explicit_dense)
        gap["modelResidueNumbering"] = {c: [r if r == 1 else r + 4 for r in v] for c, v in dense.items()}
        _, gap_features = export(gap, "gap")
        # (model positions follow a token's OUTPUT chain: rosettafold3 regroups a residue bonded to a ligand into
        # the ligand's model unit, and the residue keeps its own chain's numbering)
        residue_key, chain_key = (("residue_index", "asym_id") if args.fold_bundle
                                  else ("batch.residueIndex",
                                        "batch.outputAsymId" if "batch.outputAsymId" in original else "batch.asymId"))
        zero = int(bool(args.fold_bundle))
        model_maps = [base["modelResidueNumbering"].get(c, values) for c, values in dense.items()]
        dense_res = integers(dense_features, residue_key)
        orig_res = integers(original, residue_key)
        orig_chain = integers(original, chain_key)
        _check(len(dense_res) == len(orig_res) == len(orig_chain), "token count mismatch against original")
        _check(len(dense_res) > 0, "expected at least one token")
        for sequence, position, chain in zip(dense_res, orig_res, orig_chain):
            _check(chain + zero >= 1, ("invalid chain index", chain, zero))
            if chain + zero <= len(dense):
                chain_map = model_maps[chain + zero - 1]
                _check(
                    1 <= sequence + zero <= len(chain_map),
                    ("invalid dense residue index", sequence, chain, len(chain_map), zero),
                )
                expected = chain_map[sequence + zero - 1] - zero
            else:
                expected = sequence
            _check(position == expected, (sequence, position, chain))
        gap_res = integers(gap_features, residue_key)
        gap_chain = integers(gap_features, chain_key)
        _check(len(dense_res) == len(gap_res) == len(gap_chain), "token count mismatch against gap")
        for before, after, chain in zip(dense_res, gap_res, gap_chain):
            _check(chain + zero >= 1, ("invalid gap chain index", chain, zero))
            if chain + zero <= len(dense):
                chain_map = model_maps[chain + zero - 1]
                _check(
                    1 <= before + zero <= len(chain_map),
                    ("invalid gap dense residue index", before, chain, len(chain_map), zero),
                )
                expected = before + (4 if before + zero > 1 else 0)
            else:
                expected = before
            _check(after == expected, (before, after, chain))
        for label, features in (("original", original), ("dense", dense_features), ("gap", gap_features)):
            _check_secondary_residue_indices(label, features, residue_key)
        allowed = {residue_key}
        if args.fold_bundle:
            expected_bonds = esmfold2_gap_bonds(dense_features, dense, source)
            _check(gap_features["token_bonds"] == expected_bonds, "Unexpected ESMFold2 bond change at model gap")
            allowed.add("token_bonds")
        else:
            allowed.update({"batch.features.residueIndex", "sbatch.residueIndex", "sbatch.features.residueIndex"})
        _check(gap_features.keys() == dense_features.keys(),
               f"Model positions changed feature keys: {sorted(gap_features.keys() ^ dense_features.keys())}")
        unexpected = [k for k in gap_features if gap_features[k] != dense_features[k] and k not in allowed]
        _check(not unexpected, f"Model positions changed sequence-addressed features: {unexpected}")
        print(json.dumps(dict(status="passed", features=len(original), output_atoms=atoms, output_links=links,
                              family=args.family, esmfold2=bool(args.fold_bundle))))


if __name__ == "__main__":
    main()
