"""CPU gate for AF2's independent template slots. Build the featurisers, then run this script."""
import argparse
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

from numbering_gate import entries, integers


def check_stack(features, empty, slots):
    """Compare every exported entry, including the MSA and each slot's atom37 bytes."""
    expected = empty.copy()
    if slots:
        expected["meta/templates"] = ("m", (str(len(slots)),))
        for key, kind in [("t/aatype", "i"), ("t/positions", "t"), ("t/mask", "t")]:
            expected[key] = (kind, b"".join(slot[key][1] for slot in slots))
    assert features.keys() == expected.keys(), features.keys() ^ expected.keys()
    for key in expected:
        assert features[key] == expected[key], key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path(__file__).with_name("af2-featurise"))
    binary = parser.parse_args().binary.absolute()  # preserve the multicall binary's symlink name
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # The host exporter reads only the model family, from the checkpoint's file name (an empty file serves).
        for model, checkpoint in [("monomer", "model_1_ptm"), ("multimer", "model_1_multimer_v3")]:
            (root / model).mkdir()
            (root / model / f"{checkpoint}.bin.zst").write_bytes(b"")
        names, records = [], []
        for k in range(4):
            path = root / f"{k}.cif"
            path.write_text("data_template\nloop_\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
                            "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
                            f"_atom_site.Cartn_y\n_atom_site.Cartn_z\nCA GLY A 1 1 2 3\nCA SER A 2 4 {5+k} 6\n#\n")
            names.append(f"{path}:A@0")
            records.append(dict(mmcif=path.read_text(), queryIndices=[0, 1], templateIndices=[0, 1]))

        def job(*chains, seed=0):
            sequences = [{"protein": {"id": chr(ord("A") + i), "sequence": "GS", "templates": templates}}
                         for i, templates in enumerate(chains)]
            path = root / "job.json"
            path.write_text(json.dumps(dict(name="slots", modelSeeds=[seed], dialect="alphafold3",
                                            version=1, sequences=sequences)))
            return f"--job={path}"

        def export(*args, model="monomer", reject=None):
            with tempfile.TemporaryDirectory(dir=root) as out:
                result = subprocess.run([binary, out, f"--weights={root / model}", "--recycles=0", *args],
                                        capture_output=True, text=True)
                if reject:
                    assert result.returncode and reject in result.stderr, result.stderr
                    assert not (Path(out) / "model.idx").exists()
                    return
                assert result.returncode == 0, result.stderr
                return entries(Path(out))

        seq = "--sequence=GS"
        empty = export(seq)
        assert not any(k.startswith("t/") or k == "meta/templates" for k in empty)
        assert export(job([])) == empty
        singles = [export(seq, f"--template={name}") for name in names]
        assert len({s["t/positions"][1] for s in singles}) == 4
        for n in range(1, 5):
            arg = "--template=" + ",".join(names[:n])
            check_stack(export(seq, arg), empty, singles[:n])
            check_stack(export(job(records[:n])), empty, singles[:n])
        # --defaults reserves four cluster rows for templates, even when only one slot is used.
        deep = root / "deep.a3m"
        deep.write_text(">query\nGSA\n" + "".join(f">{i}\n{a}{b}{c}\n"
                        for i, (a, b, c) in enumerate(itertools.product("ACDEFGHI", repeat=3))))
        msa = f"--a3m={deep}"
        for n in (0, 1, 4):
            flags = ["--sequence=GSA", msa]
            if n:
                flags.append("--template=" + ",".join(names[:n]))
            assert export(*flags, "--defaults") == export(*flags, f"--max-msa={508 if n else 512}")
            assert export(*flags, "--defaults", "--max-msa=512") == export(*flags)
        # Dropout carries the effective seed without changing any template or MSA feature.
        seeded = job(records, seed=71)
        for flags, seed in [([seq], 0), ([seeded], 71), ([seeded, "--seed=4294967295"], 4294967295)]:
            prepared = export(*flags, "--use-dropout")
            assert prepared.pop("meta/dropout_seed") == ("m", (str(seed),))
            assert prepared == export(*flags)
        export(seq, "--use-dropout", model="multimer", reject="monomer")
        for value in ["true", "false", ""]:
            export(seq, "--use-dropout=" + value, reject="takes no value")
        export(seq, "--use-dropout", "--seed", reject="seed")
        export(seq, "--use-dropout", "--seed=7", "--seed=8", reject="seed")
        for bad in [3.5, 4294967296]:
            export(job(records, seed=bad), "--use-dropout", reject="seed")
        for bad in ["", " ", "-1", "+7", "0x7", "7e0", "3.5", "4294967296", "nan"]:
            export(seq, "--use-dropout", "--seed=" + bad, reject="seed")

        check_stack(export(seq, f"--template={names[0]},{names[0]}"), empty, [singles[0]] * 2)
        export(seq, f"--template={names[0]}", f"--template={names[1]}", reject="--template")
        # Empty separators have always been skipped, including a trailing comma after a single template.
        assert export(seq, "--template=,") == empty
        assert export(seq, f"--template={names[0]},") == singles[0]
        check_stack(export(seq, f"--template={names[0]},,{names[1]}"), empty, singles[:2])
        export(seq, "--template=" + ",".join(names + names[:1]), reject="four")
        export(job(records + records[:1]), reject="four")
        # (the monomer guard above the slot check answers this one, and says so in its own words; "chain"
        #  belonged to the slot check it shadows, which a multimer still reaches)
        export(seq, f"--template={names[0]}+{names[1]}", reject="monomer takes one template part a slot")
        export(job(records[:2]), f"--template={names[0]}", reject="job")

        # An explicit mapping can cover a different subset of the same chain in every slot.
        partial = dict(records[1], queryIndices=[1], templateIndices=[0])
        mapped = export(job([partial]))
        assert integers(mapped, "t/aatype") == (21, 7)  # gap, Gly
        check_stack(export(job([records[0], partial])), empty, [singles[0], mapped])

        # Two parts in slot 0, only chain A in slot 1 (unequal template-list lengths).
        for pad, missing in [("zero", 0), ("gap", 21)]:
            def multi(*args):
                return export(*args, f"--template-pad={pad}", model="multimer")
            seq2 = "--sequence=GS:GS"
            both = names[0] + "+" + names[2].replace("@0", "@1")
            joined = multi(seq2, "--template=" + both)
            one = multi(seq2, "--template=" + names[1])
            assert integers(joined, "t/aatype") == (7, 15, 7, 15)
            assert integers(one, "t/aatype") == (7, 15, missing, missing)
            base = multi(seq2)
            check_stack(multi(seq2, "--template=" + both + "," + names[1]), base, [joined, one])
            check_stack(multi(job(records[:2], [records[2]])), base, [joined, one])
    print("AF2 template-slot gate passed")


if __name__ == "__main__":
    main()
