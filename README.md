# colabfold-cpp

The host C++ shared by the native ports, colabfold-cuda (NVIDIA) and colabfold-metal (Apple). Both carry this repository
as a git submodule at `cpp/`, pinned to a commit of this repository.

- `featurise/` - the featurisers: a job JSON in, each port's input out, for AlphaFold 3 and the models built on it
  (Boltz-2, Chai-1, Helico, HelixFold3, IntelliFold-2, Mol-1, Nucleo, OFold, OpenBind-0, OpenDDE, OpenDDE-v2, OpenFold3, Protenix-2, Protenix-v1, RoseTTAFold3), AlphaFold 2, ESMFold2 and
  BioEmu2, plus the weight fetcher and the MMseqs2 search client. Each featuriser is held to its model's own genuine
  featuriser, and byte for byte to LocalFold's JavaScript twin (`js/shared/` in sokrypton/localfold,
  from its colabfold-js submodule).
- `featurise/chem.h`, `canon_rank.h` - SMILES parsing, distance-geometry conformers and RDKit's canonical atom ranking,
  written without RDKit and gated against it.
- `relax/` - AlphaFold 2's amber relax, the procedure host-side; each port supplies the device half (`relax/README.md`).
- `rfd4p/` - RFdiffusion-style design inputs; `af3/`, `bioemu2/` - host sources shared by the ports' builds.

The featuriser's tables are this repository's, and data flows downstream only (af3-any-model, then the native ports,
then the web):
- `featurise/tables.inc` (conformers, the MSA alphabet, modified parents) and `featurise/dialects.inc` (every family's
  conventions, one column a family; `variants.h` overrides a few cells for a variant) are edited here.
  `python featurise/check_dialects.py <colabfold-jax checkout>` holds every row named after a `model_config.py`
  tuple to that tuple, importing it (colabfold-jax's own Python environment).
- `featurise/crosslinkers.inc` is generated from af3-any-model: `python -m alphafold3.common.crosslinks --export
  crosslinkers.json` there, then `python3 featurise/gen_crosslinkers.py crosslinkers.json <commit>` (`--check` to
  compare).
- `featurise/fetch.h` downloads every af3-any-model file from ONE revision (`AF3_ANY_MODEL_REVISION`), each file keeping
  the commit its bytes date from as its cache identity, so a re-pin downloads only what changed.
  `python3 featurise/check_blob_pins.py <featurise binary>` holds the table to Hugging Face (run it after moving either).
- `featurise dump-tables` prints every table as JSON, which is how a downstream copy (colabfold-js's) is held to these.

Build it through a port: `bash build.sh featurise` in colabfold-cuda or colabfold-metal (g++ -std=c++17 -O2
-ffp-contract=off, no other dependency).

For annotated inputs, AF3-family, ESMFold2, AF2 and BioEmu2 job JSON may carry two separate
chain-ID maps: `residueNumbering` controls authored output residue labels and
`modelResidueNumbering` controls model positional features. Each value is an
increasing list of positive residue numbers with one entry per sequence residue.
Without a model map, positions are dense sequence indices. Templates, alignments
and `bondedAtomPairs` always address sequence positions.

Run the CPU numbering regression with an annotated job containing the chemistry
and conditioning to exercise:

    python cpp/featurise/numbering_gate.py --job input.json --ccd components.cif --family af3

Use `--fold-bundle PATH` instead of `--family` for ESMFold2. The gate verifies all
numeric features, authored atom/LINK labels, dense defaults and explicit model gaps. AF2 and
BioEmu2 have a corresponding gate:

    python cpp/featurise/numbering_extra_gate.py --ccd components.cif --af2-weights /weights/model_1_ptm --out /tmp/numbering-check

AF2 exports `output_residue_index` separately from model positions. BioEmu2's
confidence template retains full chain/component/atom identities and declared
bonds for mmCIF output, without PDB's chain-ID or component-name truncation.



## JSON and annotated-CIF files

The common featurizer also handles LocalFold's path-based input and output
boundary, without Python or JAX dependencies:

```sh
featurise prepare-input --input=input.cif --out=prepared --family=alphafold3 --ccd=components.cif
featurise af3-featurise features --job=prepared/job.json --no-weights --family=af3 --ccd=components.cif --annotated-topology
# After native inference writes prediction_model.cif and its confidence files:
featurise finalize-output --input=prepared/job.json --out=prediction_model.cif --family=alphafold3
```

This example uses a structural CIF. Forward every string in the generated
`prepared/featurise-flags.json` as a separate featurizer argument: for this AF3
example it contains `--annotated-topology`, required by the private prepared job.
Ordinary JSON and JSON-mode CIFs do not emit that flag; AF2 preparation also emits
MSA file arguments.

The wheel's `cf-fetch` accepts the same `prepare-input` and `finalize-output`
commands. Preparation resolves file-backed MSAs, template CIFs and user CCDs
relative to the source file. Structural CIFs use the existing RFD4 CIF reader
and emit a private prepared job with authored topology. Optional `bondedAtomTypes`
and `bondedAtomOrders` keys are ColabFold JSON extensions supported by the shared
native reader; unmodified DeepMind AlphaFold 3 rejects these keys. Ordinary
untyped JSON does not gain them during preparation. JSON-mode CIFs carry
a complete JSON request in `_folding_input` (version 1); structural controls
supply MSAs, templates and supported constraints through that same category.
Coordinate annotations become sparse protein templates. AF2 accepts up to four
templates per protein chain, including any template generated from coordinate
annotations. A fifth template is rejected. ESMFold2 and BioEmu2 refuse
coordinate templates.

For a cropped protein, a structural chain control can carry the complete CCD
sequence and zero-based source indices of the retained residues.

```json
{"chains": {"A": {"proteinContext": {
  "residues": ["LYS", "ALA", "SEP", "GLY", "SER"], "indices": [1, 3]
}}}}
```

All ESMFold2 variants embed the full chain with ESM-C and Chai-1 does the same
with ESM2. The token map selects the rows for ALA and GLY in this example.
The indices must increase strictly and match the cropped chain's CCD names.
The optional `proteinContext` field is also accepted on a JSON `protein` entry.
Without this information the tower uses the visible residues. Author numbering
alone cannot identify missing residues.

Null search requests and template-hit search files require a separate search
pipeline and are refused here. Structural inputs also refuse residue insertion
codes and components with declared metal coordination (for example HEM, HEC,
SF4, FES, CLA and B12); ordinary JSON retains its existing CCD behavior.
All native entrypoints reject typed coordination
rather than reinterpreting it as covalent. Bond orders remain publication
metadata under each model's existing feature policy. Custom CCD stereo must
agree with complete, representable reference geometry. Publication retains
emitted atoms and coordinates, omits implicit backbone links, classifies
disulfides, and validates atom and bond identities before writing.

`--prepared=/path/to/prepared_input.cif` selects the published structural
reference path. File-backed controls are resolved before publication. For BioEmu2,
pass the bare flag `--physicality` to `bioemu2-featurise` to include expected
topology in the confidence template. Pass `--physicality=high_quality` to
`finalize-output` to write the vendor physicality report without changing
coordinates. The finalizer accepts the same four presets as LocalFold's checker: `no_filter`,
`no_violations`, `high_quality` and `high_quality_per_residue`.

CPU boundary regressions (no weights or GPU):

```sh
LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 featurise/folding_input_test.py
LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 featurise/protein_crop_test.py
LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 featurise/unknown_flags_test.py
c++ -std=c++17 -O2 -ffp-contract=off featurise/folding_output_test.cpp -o /tmp/folding_output_test -lz
/tmp/folding_output_test
c++ -std=c++17 -O2 -ffp-contract=off featurise/bioemu2_physicality_test.cpp -o /tmp/bioemu2_physicality_test
c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/bioemu2_crop_test.cpp -ldl -o /tmp/bioemu2_crop_test && /tmp/bioemu2_crop_test
c++ -std=c++17 -O2 featurise/run_flags_test.cpp -o /tmp/run_flags_test && /tmp/run_flags_test
c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/constraint_max_distance_test.cpp -ldl -o /tmp/constraint_max_distance_test && /tmp/constraint_max_distance_test
c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/mse_bond_endpoints_test.cpp -o /tmp/mse_bond_endpoints_test && /tmp/mse_bond_endpoints_test
c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/featurise_input_regressions_test.cpp -ldl -o /tmp/featurise_input_regressions_test && /tmp/featurise_input_regressions_test
c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/lone_pair_stereo_test.cpp -ldl -o /tmp/lone_pair_stereo_test && (cd featurise && /tmp/lone_pair_stereo_test)
c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/cip_stereo_test.cpp -ldl -o /tmp/cip_stereo_test && (cd featurise && /tmp/cip_stereo_test)
c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/mmcif_water_test.cpp -ldl -o /tmp/mmcif_water_test && /tmp/mmcif_water_test
c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/ofold_features_test.cpp -ldl -o /tmp/ofold_features_test && (cd featurise && /tmp/ofold_features_test)
node --js-float16array featurise/bioemu2_physicality_test.mjs /path/to/localfold/js /tmp/bioemu2_physicality_test
```

Boltz-2's affinity binder SMILES standardisation (`featurise/smiles_standardise.h`), held string for string to
genuine Boltz-2's `standardize()` over 11,560 SMILES (`featurise/smiles_standardise_corpus.py` regenerates the corpus
with Boltz installed; about four minutes):

```sh
c++ -std=c++17 -O2 -ffp-contract=off featurise/smiles_standardise_test.cpp -o /tmp/smiles_standardise_test -lz
/tmp/smiles_standardise_test featurise/fixtures/boltz2_standardise.tsv.gz
```

The Node command is a differential test against LocalFold's unchanged reference.
Node 22 needs `--js-float16array`; Node 26 and newer need no such flag. The native
production path does not require Node.

Boltz-2's `--affinity=<chain>` selects a ligand by its output chain id. The id must match exactly and name a single
ligand. Chains appended with `--ligands` or `--smiles` use their position in the full chain list (A, B, ..., AA).
This offline test checks binder selection in both passes.

```sh
c++ -std=c++17 -O2 -pthread featurise/boltz_affinity_chain_test.cpp -o boltz_affinity_chain_test
./boltz_affinity_chain_test
```

## RNA templates for Nucleo

With `--family=nucleo1` the native featuriser accepts up to four explicit
RNA structures. Use `--template=frame.cif:R@0` or add this top-level
block to a job.

```json
{
  "nucleo": {
    "templates": [
      {"path": "frame.cif", "chainMap": {"A": "R", "B": "S"}},
      {"path": "fragment.pdb", "chain": "X", "queryChain": 0, "residueMap": {"4": 10, "5": 12}}
    ]
  }
}
```

Each entry provides one frame. Use one file with both chains when their
relative placement is known. Separate entries contribute independent
frames. Job paths resolve from the job file. Inline `text` can replace
`path`. Job slots precede comma-separated command-line slots.

* `queryChain` counts polymer chains from zero. `chainMap` maps query chain
  IDs or indices to file chain IDs. An exact ID takes precedence even for
  numeric IDs. Use `chain_0` for the first chain when `0` names another chain.
  Letter keys are positional only if the job gives no chain IDs.
  Without a mapping, RNA chains match by
  ID, falling back to RNA chain order only when no IDs match.
* Query residues count from one. By default the file residue number is the
  query position minus `residueOffset` (zero if absent). A `residueMap`
  instead lists the specific query positions and their file numbers.
  `ranges` takes inclusive pairs of query positions, for example `[[3,8]]`.
  Each option may also be keyed by query chain. The reader reports how many
  ranges extend beyond the query and how many requested map entries lack
  a C1′ atom. Ordinary gaps in a partial structure stay masked.
* The first model supplies RNA ATOM C1′ coordinates (C1* as fallback).
  Missing positions have a zero mask. Non-RNA chains remain masked. An
  empty mapping fails before an alignment search. Protein templates and
  template searches are unsupported for this family.

A backend implementing Nucleo's RNA template stack reads `batch.rnaTemplates`
and `batch.rnaTemplate.K.coords` and `.mask` (three floats and one mask per
token). These fields are absent without templates. The backend needs a
bundle containing `rna_template_embedding` when any slot is present.
Run `python3 featurise/nucleo1_test.py` against a fresh host build.

## Working on it from a port

Initialize the port's submodules with `git submodule update --init --recursive`.
Create a branch inside `cpp/`, edit and commit the shared C++ there, and open a
pull request in colabfold-cpp. Merge that pull request upstream first. Then, in
each port, fetch and check out the merged colabfold-cpp main commit inside `cpp/`,
stage the updated gitlink with `git add cpp`, and submit that port's pin update
through its own pull request.

Each port's `dev/check_cpp.sh` verifies that the gitlink, checked-out `cpp/` and
upstream colabfold-cpp main agree and that the shared checkout is clean.

## Optional diffusion sample caps

An AF3 backend implementing `--max-parallel-samples=N` sets
`lf::standalone::AF3_SAMPLE_CAP = true` before entering the shared CLI. The help and
per-job allowlist then expose the option, including on batch lines and resident
requests. Backends that leave the capability unset retain their previous help and
refuse the option before fetching weights. This capability does not change sampling
settings or implement batching in the shared C++ code.

After building `standalone.o`, these CPU tests check capability-gated help and cold
flag forwarding, and the existing CIF/batch regression also checks a cap on a batch line:

```sh
c++ -std=c++17 -O1 -pthread featurise/standalone_sample_cap_test.cpp standalone.o -ldl -o /tmp/standalone_sample_cap_test
/tmp/standalone_sample_cap_test disabled
/tmp/standalone_sample_cap_test enabled
c++ -std=c++17 -O1 -ffp-contract=off -pthread featurise/standalone_cif_test.cpp standalone.o -ldl -o /tmp/standalone_cif_test
/tmp/standalone_cif_test
```

## Boltz-2 method conditioning

`--method=md` selects Boltz-2's MD conditioning on an input. Names are case-insensitive
and follow the method categories in Boltz-2's `boltz/data/const.py`, including
`x-ray diffraction`, `solution nmr` and `electron microscopy`. Other families refuse
this option. For example, prepare an MD-conditioned input without downloading weights:

```sh
featurise af3-featurise input --no-weights --family=boltz2 --sequence=ACDE --method=md
```

An explicit override is written using the existing `batch.method` metadata: MD is
0 and X-ray is 1. An absent option writes no new metadata, preserving the backend's
X-ray default and older inputs. Each batch line or resident request carries its own
method. Boltz-2's affinity refold always keeps its required `other` method (4), even
when its first prediction selected MD. These are structural samples with no physical
time intervals between them.

A backend sets `lf::standalone::BOLTZ2_METHOD = true` before entering the shared CLI
only when it consumes `batch.method` in its Boltz-2 embedding. Other backends hide
and refuse `--method`, including on batch lines and resident clients, so they cannot
silently return default-conditioned predictions for an MD request.

The CPU regression checks parsing, metadata-only feature changes, cyclic inputs,
affinity overrides, batch-line precedence, MD/X-ray/default/MD request transport,
and OFold cold/server-start paths plus refusals through its own exporter and resident client:

```sh
c++ -std=c++17 -O2 -ffp-contract=off -pthread -c featurise/standalone.cpp -o /tmp/method-standalone.o
c++ -std=c++17 -O1 -ffp-contract=off -pthread featurise/boltz_method_test.cpp /tmp/method-standalone.o -ldl -o /tmp/boltz_method_test
/tmp/boltz_method_test
/tmp/boltz_method_test unsupported-backend
```
