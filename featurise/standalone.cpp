// A port as one command - see standalone.h. Compiled by g++ with the featuriser's own flags (build.sh), so the
// input a standalone fold reads is byte for byte what cpp/featurise/<port>-featurise writes.
#include <sys/file.h>
#include <fcntl.h>
#include <signal.h>
#include <cerrno>
#include <cstring>
#include <chrono>
#include <climits>
#include <filesystem>
#include <fstream>
#include <mutex>
#include "run_defaults.h"
#include "boltz_method.h"
#include "standalone.h"
#include "standalone_api.h"
#include "folding_output.h"
#include "weights_dir.h"

namespace lf::standalone {

struct TempDirGuard {
  std::string dir;
  std::vector<std::string> files;
  ~TempDirGuard() {
    for (const auto& f : files) unlink(f.c_str());
    if (!dir.empty()) {
      const size_t slash = dir.rfind('/');
      const std::string parent = slash == std::string::npos ? dir : dir.substr(0, slash);
      std::error_code ec;
      std::filesystem::remove_all(parent, ec);
    }
  }
  void release() { dir.clear(); files.clear(); }
};

static const std::set<std::string>& cifDisallowedFlags() {
  static const std::set<std::string> s = {"sequence", "a3m", "paired-a3m", "pair-by", "search", "search-templates",
                                          "template", "template-search-chains", "kinds", "ligands", "smiles", "modify"};
  return s;
}

static bool normalizedJob(const std::vector<std::string>& flags, std::string* jobOut = nullptr) {
  Args a(flags);
  const std::string job = a.option("job");
  if (jobOut) *jobOut = job;
  return !job.empty() && (lf::input::isCifPath(job) || !a.option("prepared").empty());
}

static void checkNonCifFlags(const std::vector<std::string>& flags) {
  for (const auto& f : flags) {
    const std::string n = flagName(f);
    if (n == "max-template-date" || n == "prepared" || n == "physicality")
      throw std::runtime_error("--" + n + " requires a CIF --job or JSON --job with --prepared");
  }
}

static void checkOfoldCif(const std::string& model, bool cifInput, const std::vector<std::string>& flags) {
  if (model == "ofold" && (cifInput || !Args(flags).option("prepared").empty()))
    throw std::runtime_error("ofold reads an AlphaFold 3 JSON job (--job=<job.json>) or --sequence; a CIF job is not ported for it");
}

static void checkCifJobFlags(const std::vector<std::string>& flags, const std::string& out,
                             const std::string& port, const std::string& model) {
  checkOfoldCif(model, true, flags);
  if (!cifPath(lf::input::fs::path(out).filename().string()))
    throw std::runtime_error("a CIF --job writes a named .cif structure (--out=<name>.cif)");
  for (const auto& f : flags) {
    const std::string n = flagName(f);
    if (n == "out" && std::count_if(flags.begin(), flags.end(), [](const auto& v) { return flagName(v) == "out"; }) > 1)
      throw std::runtime_error("a CIF --job requires a single --out");
    if (cifDisallowedFlags().count(n))
      throw std::runtime_error("--" + n + " cannot be combined with a CIF --job (put controls inside folding_input)");
    if (n == "seeds" && port != "af3")
      throw std::runtime_error("--seeds is only supported for af3-family models");
    if (n == "physicality" && port != "bioemu2")
      throw std::runtime_error("--physicality is only supported for bioemu2");
    if (n == "embeddings-only")
      throw std::runtime_error("--embeddings-only writes no structure, and a CIF --job publishes one: fold the job, or give "
                               "its input as --sequence/--job=<json>");
  }
  Args a(flags);
  const std::string phys = a.option("physicality", "high_quality");
  if (phys != "high_quality" && phys != "no_violations" && phys != "high_quality_per_residue" && phys != "no_filter")
    throw std::runtime_error("Unsupported --physicality mode: " + phys);
}

// Normalize a CIF or explicitly --prepared JSON job inside `dir` (one process, shared CcdFile index) and return
// rewritten featuriser flags pointing at `dir/job.json`.
static std::vector<std::string> prepareCifInDir(const std::vector<std::string>& flags, const std::string& dir,
                                                const std::string& port, const std::string& model,
                                                const std::vector<std::string>& extra,
                                                std::vector<int>* seedsOut = nullptr) {
  Args raw(flags);
  const std::string job = raw.option("job");
  const std::string family = lf::input::canonicalFamily(port, model);
  std::vector<std::string> prepList = {"--family=" + family};
  for (const auto& f : flags) {
    const std::string n = flagName(f);
    if (n == "ccd" || n == "seed" || n == "seeds" || n == "max-template-date") prepList.push_back(f);
  }
  if (raw.option("ccd").empty()) {
    for (const auto& f : extra) if (flagName(f) == "ccd") prepList.push_back(f);
  }
  Args prepArgs(prepList);
  const std::string preparedOut = raw.option("prepared");
  auto info = lf::input::prepareToDir(job, dir, prepArgs, preparedOut);
  if (CONFIDENCE_OUTPUT && raw.option("confidence", "full") != "full" &&
      mkdir((dir + "/confidence").c_str(), 0700) != 0)
    throw std::runtime_error("cannot create private confidence directory: " + std::string(strerror(errno)));
  if (seedsOut) *seedsOut = info.seeds;
  std::vector<std::string> out;
  for (const auto& f : flags) {
    const std::string n = flagName(f);
    if (n == "job" || n == "max-template-date" || n == "physicality" || n == "prepared") continue;
    out.push_back(f);
  }
  out.push_back("--job=" + info.jobPath.string());
  for (const auto& f : info.flags) out.push_back(f);
  if (port == "bioemu2") out.push_back("--physicality");
  return out;
}

// the featuriser's command line: the input directory first (its positional, as cpp/featurise/<port>-featurise
// takes it), then the command's flags and the port's own
static std::function<Args(const std::string&)> withAll(const std::vector<std::string>& list, const std::vector<std::string>& extra) {
  std::vector<std::string> flags = list;
  for (auto& e : extra) flags.push_back(e);
  return [flags](const std::string& dir) {
    std::vector<std::string> l = {dir};
    l.insert(l.end(), flags.begin(), flags.end());
    return Args(l);
  };
}

// what each port takes: the short form with no arguments, the whole reference with --help (<port>/README.md says the
// same at more length)
static const char* AF3_HELP = R"({cmd} - AlphaFold 3 and the models built on it, natively: a job in, a structure out.

usage: {cmd} (--job=<job.json|input.cif> | --sequence=<SEQ>[:<SEQ>...]) [--model=<model>] [--out=<path>] [options]

  {cmd} --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --out=kras.pdb
  {cmd} --sequence=MKV...:GSH... --model=boltz2 --search --samples=5 --out=complex.cif

The weights are downloaded the first time, the input featurised in this process while the GPU starts, and the
fold writes the structure and its confidences.

MODELS (--model=)
  af3            AlphaFold 3 (default) - Google DeepMind's parameters, academic non-commercial use only: the
                 first download asks you to accept the terms, or pass --accept-model-terms=alphafold3
  boltz2  chai1  protenix2  protenix1  intellifold2  rosettafold3  opendde  openbind0  openfold3  mol1
                 (chai1 also downloads ESM2 3B, 2.5 GB)
  helixfold3     HelixFold3 (Baidu PaddleHelix) - academic non-commercial use only
  opendde_v2     OpenDDE-v2 (Aureka, OpenDDE-v2 Community License): free for research and internal use; running it
                 as a service for others needs prior notice to Aureka (ai@aureka.com)
  helico         Helico (Open-Athena, Apache-2.0): Protenix v1 conditioned on a residue contact map instead of an
                 alignment (--contacts=); takes no alignment and no template
  nucleo1        Nucleo (nucleo_post_casp, Apache-2.0): Protenix v1 retrained for RNA. Takes RNA alignments and
                 optional RNA templates with the corresponding weights. Reports ptm_rna. Use --weights=<dir>
  ofold          OFold (OTeam-AI4S, ofold-high, AGPL-3.0). Accepts a JSON job or --sequence

INPUT
  --job=<job.json|input.cif>
                           an AlphaFold 3 job JSON (either dialect) or an annotated input.cif (.cif/.cif.gz): proteins,
                           DNA, RNA, ligands (CCD or SMILES), ions, glycans, modified residues and bases, covalent
                           bonds, inline alignments and templates, userCCD, modelSeeds
  --prepared=<path>        normalize the JSON/CIF job, preserve its annotations and save its prepared CIF
  --max-template-date=DATE with a CIF --job, filter inline templates by release date (YYYY-MM-DD)
  --sequence=<A>:<B>       the chains, joined by ':'
  --kinds=protein,dna,rna  each chain's kind, in order (protein when absent)
  --ligands=GOL,ATP        ligands by CCD code
  --smiles='CCO|c1ccccc1'  ligands by SMILES, '|'-separated (the conformer is built here)
  --modify=SEP@3[@<chain>] modified residues or bases: CODE@position (1-based)[@chain (0-based)], comma-separated
  --cyclic-chains=0,1      Chai-1 experimental cyclic sequence offsets on these protein chains (0-based);
                           a job may instead carry "cyclicChains": ["PEP"] using its chain IDs
  --ccd=<components.cif>   read every CCD component from this local dictionary (wwPDB's components.cif, or .gz)
                           instead of fetching each from the RCSB; `fetch-weights ccd` downloads one into the weights
                           directory, which is then read by default
  --ccd-dir=<dir>          where components fetched from the RCSB are cached (default ~/.cache/localfold/ccd)
{boltz-method}
  --contacts=<file>        --model=helico's contact map: cf-mfold's contacts.json (its top L pairs) or text, a pair
                           a line, `i j` or `A:i B:j` [present|absent]; unlisted pairs unknown, |i-j| < 6 dropped
  --contacts-top=N         take the first N pairs of --contacts (a contacts.json: L, the residues)
  --contacts=mfold         predict the map from the sequence with cf-mfold (MarinFold, 8 realisations) and fold with it;
                           --mfold-weights=<dir> names its weights, --mfold=<binary> the binary, --mfold-ensemble=K,
                           --mfold-out=<file> keeps the predicted contacts.json

ALIGNMENT (none by default: single sequence)
  --search                 the protein chains' alignments from the ColabFold MMseqs2 server, paired for a
                           complex - SENDS YOUR SEQUENCES TO api.colabfold.com; kept as <out>.a3m
  --msa-server=<url>       the MMseqs2 server --search (and --search-templates) asks, in place of
                           https://api.colabfold.com - your own, for one
  --a3m=<a.a3m>[,<b.a3m>]  one alignment per protein chain
  --paired-a3m=<...>       a complex's paired rows
  --pair-by=species|taxid  ...or pair them from one --a3m a chain, as AlphaFold-Multimer does: rows from one
                           organism, labelled by a UniRef100 header's RepID mnemonic (species) or its TaxID
  --max-msa=1024           the rows a trunk pass reads, drawn afresh each pass (some models read more: af3/README.md)

TEMPLATES (up to four slots)
  --template=<file>:<chain>[@<query chain>]
                           a PDB or mmCIF chain aligned to a query chain (0-based); '+' joins parts into one
                           slot spanning chains (one structure placing several), '&' packs each chain's own
                           template into one slot as AlphaFold 3 does (chains masked from each other), ','
                           separates slots:
                           --template=1brs.pdb:A@0+1brs.pdb:D@1
                           --template='a.pdb:A@0&b.pdb:A@1'
  For nucleo1 only         --template=<file>[:<chain>][@<query chain>][#<lo>-<hi>], or job nucleo.templates
                           RNA C1' by residue number, no protein alignment or search. ',' separates slots.
  --no-span-chains         a '+'-joined slot's chains masked from each other, as '&' packs them (it speaks across
                           them by default: one structure's interface)
  --search-templates       each protein chain's best four hits from the MMseqs2 search
  --template-search-chains=0,1
                           with --search: each listed chain's best hit, every chain's in one slot

FOLD
  --out=<path>             fold.pdb by default; a .cif name writes mmCIF
{confidence}  --samples=N              diffusion samples per seed, ranked by AlphaFold 3's ranking score (1)
{sample-cap}
  --seed=N | --seeds=a,b   the job's modelSeeds, else 42
  --recycles=N             trunk recycles, N+1 passes - N for Chai-1 (3)
  --recycle-tolerance=<A>  stop recycling once the prediction moves less than this
  --steps=N                diffusion steps (200)
  --update=euler --schedule=karras
                           AlphaFold 3's own sampler: Euler's step on its rho-7 schedule. The default is the
                           exponential step x' = r^S x + (1 - r^S) D on noise levels even in log sigma, which
                           reaches 200 Euler steps' geometry at 25; --no-churn drops the noise
                           injection
  --native-sampler         the model's own package's sampler and alignment draw, where the command names none: --update=euler
                           --schedule=karras --msa-draw=pass, and Chai-1's --chai-second-order
  --af3-defaults           AlphaFold 3's own run settings: 10 recycles, 5 samples
  --msa-draw=slot|pass     the alignment rows a trunk pass reads: slot (default) - AlphaFold 3's draw, each
                           chain's gaps in a drawn row then filled from its own unused rows - or pass, AlphaFold
                           3's own, which leaves a chain with few homologs beside deep ones out of most passes
  --defaults               the model's own package's run settings where unset (run_defaults.h, every model):
                           AlphaFold 3 10 recycles and 5 samples, Boltz-2 3 and 1, Chai-1 3 passes and 5 with its
                           second-order sampler, Protenix-2 and -1, OpenDDE(-v2), Helico, Nucleo, OFold and RoseTTAFold3 10 passes and 5,
                           Mol-1 20 passes, IntelliFold-2 11, OpenBind-0 4 (5 samples), all 200 steps but
                           RoseTTAFold3's 50; ESMFold2 21 passes and 200 steps
{guidance}  --frames=<dir>           each intermediate result as it lands: contacts-PP-of-NN.u8 after every trunk
                           pass, frame-SSSS.pdb every diffusion step
  --save-distogram         <stem>_distogram.npy, the distogram head's probabilities
  --save-embeddings        the trunk's single and pair representations beside the fold
  --save-interchain-embeddings, --save-interchain-distogram
                           the pair representation and the distogram between chains only, a file a chain pair:
                           <stem>_pair_embeddings_<A>-<B>.npy (A-B and B-A) and <stem>_distogram_<A>-<B>.npy
  --embeddings-only        write the trunk's single and pair representations and stop (no diffusion)
  --load-pair-embedding=<npy>    skip the trunk and decode this pair representation (with --load-single-embedding)
  --load-single-embedding=<npy>  the trunk's single representation paired with --load-pair-embedding
  --affinity=<chain>       boltz2: that ligand's binding affinity as genuine Boltz-2 predicts it - a second pass over
                           the best sample cropped around the ligand (256 tokens; 5 recycles, 200 steps, 3 samples),
                           then Boltz-2's affinity head on the best-ipTM sample: <out>_affinity.json (log10 IC50 in
                           uM, the binder probability). On a resident server, each job's flag (--server=<dir>); in a
                           --batch, a line's, or the command's for every line that names none
  --fast-affinity          that second pass at the fold's own precision, not float32: about 2.4 times faster on an H100,
                           the values a few percent off (bench/affinity/README.md)
  --motif=<file>           each diffusion step's denoised estimate has these atoms put at these coordinates - lines
                           "<token> <atom> <x> <y> <z>" (a token 0-based, or -<asym id> for a whole chain, a ligand's
                           atoms found by name), at least three; the target is fitted rigidly onto the estimate's own
                           atoms first, so the motif keeps its shape and the fold chooses where it sits
  --motif-until=<A>        ...only while the step's noise level is above A, so the last steps are the model's own

{many}
OUTPUT (for --out=fold.pdb)
  fold.pdb                        the structure (the best sample), B-factors pLDDT
  fold_confidences.json           per-atom pLDDT, PAE, contact probabilities (AlphaFold 3's layout)
  fold_summary_confidences.json   pTM, ipTM, per-chain scores, has_clash, ranking_score
  fold_distogram.npy              with --save-distogram: the distogram head's probabilities (tokens x tokens x bins,
                                  float32), as AlphaFold 3's --save_distogram writes them
  fold_sample<k>.*, fold_ranking_scores.csv   with several samples or seeds
  fold.a3m                        the searched alignment

GPUS AND MEMORY
  --gpus=N|all             one fold across several GPUs (one process a GPU, the pair split between them) - one job
                           at a time: not with --batch, --serve, --frames, --save-* or --recycle-tolerance, nor chai1
                           or opendde
  --memory=<GB>            hold the fold to this much device memory (the big-input paths take over sooner)

DIAGNOSTICS
  --mem                    device memory in use at each phase, and the largest scratch buffers
  --stages                 each stage's time, the trunk's and the diffusion's
  --profile                the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's extras/CUPTI/lib64)

PRECISION
  --fp8                    request 8-bit kernels where available. On Ampere (CUDA compute capability 8.0 to 8.8)
                           this enables INT8 on supported paths. These cards otherwise use 16-bit kernels.
  --no-fp8                 on a card with FP8 tensor instructions (CUDA, compute capability 8.9 on), the fast path
                           without its FP8 GEMMs and attention - to match a fold made on a card without them

WEIGHTS
  --weights-dir=<dir>             where the weights are kept, and downloaded to when absent (default below)
  --weights=<dir>                 the model's af3-any-model checkpoint, already on disk: nothing fetched
  --esm-weights=<dir>             with --weights=: chai-1's ESM2 3B (lm/esm2), likewise
  --accept-model-terms=alphafold3  accept DeepMind's terms without the prompt

A refusal is one line, 'Error: ...', and a nonzero exit. More: af3/README.md.
)";

static const char* AF2_HELP = R"({cmd} - AlphaFold 2, monomer and multimer, natively: a job in, a structure out.

usage: {cmd} (--job=<job.json|input.cif> | --sequence=<SEQ>[:<SEQ>...]) [--model=<model>] [--out=<path>] [options]

  {cmd} --sequence=MKV... --search --out=fold.pdb
  {cmd} --sequence=<A>:<B> --model=model_1_multimer_v3 --search --out=complex.pdb

The weights are downloaded the first time, the input featurised in this process while the GPU starts, and the
fold prints a line per pass (pLDDT, pTM, ipTM, how far the structure moved) and writes the structure and its
confidences.

PROTEIN CHAINS ONLY: no ligands, nucleic acids, modified residues or covalent bonds - a job or flag carrying
one is refused, not folded without it (the af3 and ef2 binaries take them).

MODELS (--model=)
  model_1_ptm (default), model_2_ptm      the monomer, with a template embedder
  model_3_ptm, model_4_ptm, model_5_ptm   the monomer's template-free models
  model_1_multimer_v3 ... model_5_multimer_v3
  (model 1 of each is downloaded whole, 74 MB; models 2-5 as 43 MB differences on it)

INPUT
  --job=<job.json|input.cif>
                           an AlphaFold 3 job JSON or annotated input.cif whose sequences are all proteins
  --sequence=<A>:<B>       the chains, joined by ':'

ALIGNMENT (none by default: single sequence)
  --search                 from the ColabFold MMseqs2 server, paired for a complex - SENDS YOUR SEQUENCES TO
                           api.colabfold.com; kept as <out>.a3m
  --msa-server=<url>       the MMseqs2 server --search asks, in place of https://api.colabfold.com
  --a3m=<a.a3m>[,<b.a3m>]  one alignment per chain
  --paired-a3m=<...>       a complex's paired rows
  --pair-by=species|taxid  ...or pair them from one --a3m a chain, as AlphaFold-Multimer does: rows from one
                           organism, labelled by a UniRef100 header's RepID mnemonic (species) or its TaxID
  --max-msa=512            cluster centres
  --max-extra=1024         extra rows
  --seed=N                 seeds which rows are sampled (the first of the job's modelSeeds, else 0)

TEMPLATES (up to four independent slots)
  --template=<slot>[,<slot>...]
                           e.g. --template=closed.cif:A@0,open.cif:A@0 for two templates on query chain 0
                           each slot takes a PDB or mmCIF chain. '+' joins different query chains in a slot,
                           e.g. --template=1brs.pdb:A@0+1brs.pdb:D@1. Monomer models 3-5 are template-free.
  --job=<job.json>         each protein's nth inline template contributes to the nth slot
  --template-search-chains=0,1
                           with --search: the best hit for each listed chain contributes to the first slot

FOLD
  --out=<path>             fold.pdb by default
  --recycles=N             N+1 passes (3)
{dropout}  --tolerance=<A>          stop early once a pass moves the structure less than this
  --defaults               ColabFold 1.6.3's settings where unset: monomer 3 recycles, 512 rows (508 with a
                           template, models 1 and 2) and 5,120 extra; multimer v3 20 recycles stopping at 0.5 A, 508 rows and 2,048 extra
  --frames=<dir>           each pass as it lands: pass-PP-of-NN.pdb and .json, pae-PP-of-NN.u8,
                           contacts-PP-of-NN.u8
  --relax                  AlphaFold 2's amber relax on the fold: <stem>_relaxed.pdb beside it
  --save-distogram         <stem>_distogram.npy, the distogram head's probabilities
  --save-embeddings        the trunk's single and pair representations beside the fold

{many}
OUTPUT (for --out=fold.pdb)
  fold.pdb                        the structure, B-factors pLDDT
  fold_confidences.json           per-atom pLDDT, PAE, and (monomer models) contact probabilities
                                  (AlphaFold 3's layout)
  fold_summary_confidences.json   pTM, ipTM, mean pLDDT
  fold_distogram.npy              with --save-distogram: the distogram head's probabilities (tokens x tokens x bins,
                                  float32), as AlphaFold 3's --save_distogram writes them
  fold.a3m                        the searched alignment

DIAGNOSTICS
  --mem                    device memory in use at each phase, and the largest scratch buffers
  --profile                the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's extras/CUPTI/lib64)

PRECISION
  --no-fp8                 on a card with FP8 tensor instructions (CUDA, compute capability 8.9 on), the fast path
                           without its FP8 GEMMs and attention - to match a fold made on a card without them

WEIGHTS
  --weights-dir=<dir>             where the weights are kept, and downloaded to when absent (default below)
  --weights=<dir>                 the model's af3-any-model checkpoint, already on disk: nothing fetched

A refusal is one line, 'Error: ...', and a nonzero exit. More: af2/README.md.
)";

static const char* EF2_HELP = R"({cmd} - ESMFold2, natively: a sequence (or job) in, a structure out, no alignment needed.

usage: {cmd} (--job=<job.json|input.cif> | --sequence=<SEQ>[:<SEQ>...]) [--model=<model>] [--out=<path>] [options]

  {cmd} --sequence=MKV... --out=fold.pdb
  {cmd} --job=fixtures/af3-jobs/calmodulin_4calcium.json --model=ef2-fast-300m --out=cam.pdb

Its language model stands in for the alignment, so nothing leaves the machine. The weights are downloaded the
first time, the input featurised in this process while the GPU starts, and the fold writes the structure and
its confidences.

MODELS (--model=)
  ef2-fast-600m        ESMFold2 on ESM-C 600M (default), 129 MB + 224 MB
  ef2-fast-300m        its 300M sibling, 129 MB + 130 MB
  ef2-fast, ef2
                       the released checkpoints on ESM-C 6B, downloaded the first time (ef2/README.md)
  ef2.1-fast, ef2.1    their 2.1 releases: the same weights with a retrained confidence head, which no
                       longer over-reports pLDDT on disordered regions

INPUT
  --job=<job.json|input.cif>
                           an AlphaFold 3 job JSON or annotated input.cif: proteins, DNA, RNA, ligands (CCD or SMILES),
                           ions, modified residues, covalent bonds
  --sequence=<A>:<B>       the chains, joined by ':'
  --kinds=protein,dna,rna  each chain's kind, in order (protein when absent)
  --ligands=GOL,ATP        ligands by CCD code
  --smiles='CCO|c1ccccc1'  ligands by SMILES, '|'-separated
  --modify=SEP@3[@<chain>] modified residues: CODE@position (1-based)[@chain (0-based)], comma-separated
  --a3m=<a.a3m>[,<b.a3m>]  the released ef2-fast, ef2, ef2.1-fast and ef2.1 only; the fast 600M/300M read no alignment
  --ccd=<components.cif>   read CCD components from this local dictionary instead of the RCSB (as af3 does)
  --ccd-dir=<dir>          where components fetched from the RCSB are cached (default ~/.cache/localfold/ccd)
  (no templates)

FOLD
  --out=<path>             fold.pdb by default
  --seed=N                 the sampler's noise (the first of the job's modelSeeds, else 0)
{confidence}  --samples=N              diffusion samples from the one trunk, ranked by pTM (0.8 ipTM + 0.2 pTM for a complex);
                           the best is --out, each beside it as <out>_sample<k> (1)
  --steps=N                scheduled sampler steps: 200 (134 run, the levels above sigma 256 dropped) - what
                           biohub's own fold() runs
  --passes=N               the trunk's passes: 21 on the released ef2-fast, ef2, ef2.1-fast and ef2.1 (biohub's
                           own fold(), its num_loops 20); the checkpoint's recycles + 1, else 4, on the
                           experimental 600M and 300M models and under --oracle
  --defaults               biohub's own fold() settings where unset: 21 passes (its num_loops 20) - already
                           the default on the released models, so it changes nothing there
  --msa-draw=slot|native   slot (default): a drawn alignment row's all-gap chain segment filled from that chain's
                           own undrawn rows; native: biohub's row-for-row stack as drawn
  --update=exponential     the sampler's step x = r^S x + (1 - r^S) d (Blitz's) rather than Euler's;
                           --schedule=geometric spaces the levels evenly in log sigma;
                           --no-churn drops the noise injection (alternatives to the default sampler)
  --frames=<dir>           intermediate results as they land: contacts-00-of-01.u8 after the trunk,
                           frame-SSSS-NNNN.pdb every sampler step
  --inputs-window=128      the atom inputs' attention window, in atoms (biohub's 128); 0 attends densely
  --save-embeddings        the trunk's single inputs and pair representations beside the fold
  --embeddings-only        write the trunk's single inputs and pair representations and stop (no diffusion)
  --load-pair-embedding=<npy>    skip the language model and trunk and decode this pair representation

OUTPUT (for --out=fold.pdb)
  fold.pdb                        the structure, B-factors pLDDT
  fold_confidences.json           per-atom pLDDT, PAE, contact probabilities (AlphaFold 3's layout)
  fold_summary_confidences.json   pTM, ipTM, mean pLDDT
  fold_distogram.npy              with --save-distogram: the distogram head's probabilities (tokens x tokens x bins,
                                  float32), as AlphaFold 3's --save_distogram writes them

{many}
GPUS AND DIAGNOSTICS
  --gpus=N|all             the trunk across several GPUs (one process a GPU) - not with --batch or --frames
  --mem                    device memory in use at each phase, and the largest scratch buffers
  --profile                the trunk's busiest kernels, and the start-up's times (needs CUPTI)

PRECISION
  --no-fp8                 on a card with FP8 tensor instructions (CUDA, compute capability 8.9 on), the fast path
                           without its FP8 GEMMs and attention - to match a fold made on a card without them

WEIGHTS
  --weights-dir=<dir>             where the weights are kept, and downloaded to when absent (default below)
  --weights=<dir>                 the model's af3-any-model checkpoint, already on disk: nothing fetched
  --esmc-weights=<dir>            with --weights=: its ESM-C tower (lm/esmc*), likewise

A refusal is one line, 'Error: ...', and a nonzero exit. More: ef2/README.md.
)";

static const char* BIOEMU2_HELP = R"({cmd} - BioEmu2, natively: a sequence (or job) in, a structure or an ensemble out.

usage: {cmd} (--job=<job.json|input.cif> | --sequence=<SEQ>[:<SEQ>...]) [--out=<path>] [options]

  {cmd} --sequence=MKV... --out=fold.pdb
  {cmd} --job=fixtures/bioemu2/6mrr.json --mode=equilibrium --samples=10 --out=ens.pdb
  {cmd} --job=fixtures/bioemu2/6mrr.json --propagate-from=ens.pdb --lag-ns=1 --propagation-steps=5 --samples=2 --out=traj.pdb

microsoft/bioemu2-preview (MIT). The weights are downloaded the first time, the input featurised in this process
while the GPU starts, and every sample written. It has NO confidence head: the structures carry no pLDDT, and the
confidences file holds the distogram's contact probabilities alone.

INPUT
  --job=<job.json|input.cif>
                           an AlphaFold 3 job JSON or annotated input.cif: proteins, DNA, RNA, ligands (CCD or SMILES),
                           ions, modified residues, covalent bonds
  --sequence=<A>:<B>       protein chains, joined by ':'
  --a3m=<a.a3m>[,<b.a3m>]  an alignment: one merged over the protein chains, or one a protein chain
  --paired-a3m=<...>       ...and the paired rows of a complex, the same way
  --pair-by=species|taxid  ...or pair them from one --a3m a chain, as AlphaFold-Multimer does: rows from one
                           organism, labelled by a UniRef100 header's RepID mnemonic (species) or its TaxID
  --ccd=<components.cif>   read CCD components from this local dictionary instead of the RCSB
  --ccd-dir=<dir>          where components fetched from the RCSB are cached (default ~/.cache/localfold/ccd)
  (no templates and no search: bring an alignment with --a3m or in the job)

MODE
  --mode=structure         one most-likely structure a sample (default, except with --propagate-from)
  --mode=equilibrium       samples of the equilibrium ensemble
  --contacts=<file.json>   contact restraints (BioEmu2's Contact list; see bioemu2/README.md)
  --propagate-from=<pdb|cif> [--lag-ns=<ns>] [--propagation-steps=<k>]
                           a trajectory from a structure of this same input, k steps of the lag each
                           (lag 1 ns and 1 step by default)

FOLD
  --out=<path>             fold.pdb by default; sample k > 0 to <stem>_sample-<k>.pdb
  --samples=N              samples (5); a propagation runs N trajectories
  --steps=N                sampler steps (200)
  --seed=N                 the sampler's noise (the first of the job's modelSeeds, else 0)
  --passes=N               trunk passes (4)
  --defaults               the vendor CLI's settings where unset: 8 samples
  --sampler=edm            BioEmu2's plain EDM sampler (default); edm_gd steers each denoised estimate with its
                           physicality potentials (bond lengths and angles, clashes, chirality, planarity), edm_fk
                           adds Feynman-Kac resampling across the samples. Steered, the samples are its particles;
                           the bond-geometry tables are fetched from BioEmu2's repository the first time. edm_fkc
                           is the Feynman-Kac corrector, the potentials' gradient taken back through the denoiser
                           (slower: a reverse pass a particle a step). Not with a propagation.
  --potentials=<file.yaml> the steered samplers' potentials, in BioEmu2's own --potentials format (its defaults
                           when absent)

{many}
OUTPUT (for --out=fold.pdb)
  fold.pdb, fold_sample-<k>.pdb   the samples
  fold_confidences.json           the contact probabilities (AlphaFold 3's layout); pLDDT and PAE null
  fold_summary_confidences.json   the summary's fields, null: BioEmu2 has no confidence head

DIAGNOSTICS
  --mem                    device memory in use at each phase, and the largest scratch buffers

PRECISION
  --fp8                    on a card with FP8 tensor instructions (CUDA, compute capability 8.9 on), the trunk's
                           FP8 forms - off by default: about 1% faster, but every sample shares the trunk, so its
                           error shifts the whole ensemble (a population read off it, not one structure); --no-fp8,
                           the default, is still accepted

WEIGHTS
  --weights-dir=<dir>             where the weights are kept, and downloaded to when absent (default below)
  --weights=<dir>                 the model's af3-any-model checkpoint, already on disk: nothing fetched

A refusal is one line, 'Error: ...', and a nonzero exit. More: bioemu2/README.md.
)";

// the help, its own command named as it was run (./cf-af3 from a checkout, cf-af3 on the PATH from LocalFold's wheel)
struct PortSpec;
static const PortSpec& portSpec(const std::string& port);
static std::string manyFoldsHelp(const std::string& port);

static std::string helpFor(const std::string& port, const std::string& cmd) {
  std::string h = port == "af3" ? AF3_HELP : port == "af2" ? AF2_HELP : port == "bioemu2" ? BIOEMU2_HELP : EF2_HELP;
  if (port == "af3") {
    const std::string capMark = "{sample-cap}\n";
    h.replace(h.find(capMark), capMark.size(), AF3_SAMPLE_CAP ?
      "  --max-parallel-samples=N  optional positive cap on diffusion samples per GPU\n"
      "                           default: automatic batching; reuses the trunk and prepared denoiser\n" : "");
    const std::string methodMark = "{boltz-method}\n";
    h.replace(h.find(methodMark), methodMark.size(), BOLTZ2_METHOD ?
      "  --method=<name>          Boltz-2 only: md, 'x-ray diffraction' (default), 'solution nmr', etc.\n"
      "                           Sets the input's conditioning; MD samples have no physical time intervals.\n" : "");
  }
  if (port == "af2") h.replace(h.find("{dropout}"), 9, AF2_DROPOUT ?
    "  --use-dropout            monomer inference dropout (off). One --seed=N (uint32) seeds both MSA and dropout\n" : "");
  if (port == "af3" || port == "ef2") h.replace(h.find("{confidence}"), 12, CONFIDENCE_OUTPUT ?
    "  --confidence=full|summary|none  full (default), omit detailed JSON, or skip scoring and ranking\n"
    "                                  none requires one GPU, writes all samples with zero B-factors\n"
    "                                  and selects the first for --out\n" : "");
  // Built without LF_PHYS_GUIDE the flag is not accepted, so it is not offered either.
  if (port == "af3") h.replace(h.find("{guidance}"), 10, LF_PHYS_GUIDE ?
    "  --physical-guidance      boltz2 and protenix2 only: the inference-time guidance each ships, while sampling -\n"
    "                           forced contacts and pockets, inter-chain bonds, chirality, stereo bonds, steric\n"
    "                           overlap, and protenix2's pairwise distances. Off unless given, as it is upstream\n"
    "                           (Boltz-2's --use-potentials, Protenix's guidance.enable). NOT SCORED: no FoldBench\n"
    "                           run has yet shown that guided structures are better. Another model refuses it\n" : "");
  h.replace(h.find("{many}"), 6, manyFoldsHelp(port));
  for (size_t at = h.find("{cmd}"); at != std::string::npos; at = h.find("{cmd}", at + cmd.size())) h.replace(at, 5, cmd);
  return h;
}

static void usage(const std::string& port, const std::string& cmd, bool full) {
  std::string h = helpFor(port, cmd);
  if (full) {
    fputs(h.c_str(), stdout);
    printf("\nWithout --weights-dir the weights live under %s.\n", fetch::home().c_str());
    return;
  }
  // the short form: the help's first lines, up to the examples
  size_t cut = h.find("\n\n", h.find("usage:"));
  cut = h.find("\n\n", cut + 2);
  fprintf(stderr, "%s\n\nrun %s --help for every option\n", h.substr(0, cut).c_str(), cmd.c_str());
}

// the model's weights, by its --model name (fetch.h's one table), refused when it is another port's
// the CCD a run reads: the one it names (--ccd), else the dictionary `fetch-weights ccd` put beside the weights,
// else none (the RCSB, a component at a time)
static std::vector<std::string> ccdFlag(const Run& run) {
  if (!run.args.option("ccd").empty() || !fetch::exists(fetch::ccdPath(run.home))) return {};
  return {"--ccd=" + fetch::ccdPath(run.home)};
}

// the model's weights, by its --model name (fetch.h's one table) - its port checked by name FIRST, so a model asked
// of the wrong binary is refused before AlphaFold 3's terms prompt or a download
static fetch::ModelWeights weightsFor(const Run& run, const std::string& port) {
  std::string owner = fetch::portOf(run.model);
  if (owner != port) throw std::runtime_error(run.model + " is folded by the " + owner + " binary, not the " + port + " one");
  // --weights=<dir>: the model's checkpoint already on disk, nothing fetched (and the second model a port reads beside it
  // by its own flag: ESMFold2's ESM-C tower --esmc-weights=, chai-1's ESM2 --esm-weights=)
  if (const std::string given = run.args.option("weights"); !given.empty()) {
    if (!run.args.option("weights-dir").empty())
      throw std::runtime_error("--weights= names the weights, --weights-dir= where they are fetched: give one");
    fetch::ModelWeights w{port, {given}};
    // each port's second model by its own flag, and only that one: a flag the port does not read is refused by name
    const std::string own = port == "ef2" ? "esmc-weights" : port == "af3" ? "esm-weights" : "";
    for (const std::string second : {"esmc-weights", "esm-weights"}) {
      const std::string d = run.args.option(second);
      if (d.empty()) continue;
      if (second != own) throw std::runtime_error(port + " takes no --" + second + "=");
      w.dirs.push_back(d);
    }
    // (ESMFold2 from af3-any-model's checkpoint wants its tower beside it; a float32 export carries it,
    //  and a cold --load-pair-embedding fold skips the language model and trunk)
    const bool ef2BypassOnly = port == "ef2" && !run.args.option("load-pair-embedding").empty() &&
                               run.args.option("serve").empty() && run.args.option("batch").empty();
    if (port == "ef2" && w.dirs.size() < 2 && !isFloat32Export(given) && !ef2BypassOnly)
      throw std::runtime_error("--weights= for ESMFold2 wants its ESM-C tower beside it: --esmc-weights=<dir>");
    return w;
  }
  // (several GPUs, a process each: one fetches while the others wait on the lock, then find the weights there)
  struct LockGuard {
    int fd = -1;
    ~LockGuard() {
      if (fd >= 0) { flock(fd, LOCK_UN); close(fd); }
    }
  };
  LockGuard lock;
  lock.fd = mgRank() >= 0 ? open((run.home + "/.localfold-fetch.lock").c_str(), O_CREAT | O_RDWR, 0644) : -1;
  if (lock.fd >= 0) flock(lock.fd, LOCK_EX);
  fetch::ModelWeights w = fetch::model(run.home, run.model);
  return w;
}

// an input flag that the featuriser would misread is refused: it reads a flag's first value only, and a switch only when bare
static void checkInputFlags(const std::vector<std::string>& flags, bool batch = false) {
  std::map<std::string, std::string> seen;
  for (auto& a : flags) {
    const std::string n = flagName(a);
    if (n == "method" && !BOLTZ2_METHOD) throw std::runtime_error("--method is not supported by this backend");
    // These also reach the featuriser. A line override must not hide a duplicate or conflict on the command.
    if (batch && (n == "affinity" || n == "seed" || n == "seeds") && !seen.emplace(n, a).second)
      throw std::runtime_error("--" + n + " is given twice");
    if (batch && ((n == "seed" && seen.count("seeds")) || (n == "seeds" && seen.count("seed"))))
      throw std::runtime_error("Pass either --seed or --seeds, not both");
    if (!inputFlags().count(n)) continue;
    const bool isSwitch = n == "search" || n == "search-templates" || n == "no-span-chains" || n == "physical-guidance";
    const bool bare = a == "--" + n;
    if (isSwitch != bare) throw std::runtime_error("--" + n + (bare ? " takes a value: " + a + "=<...>" : " takes no value"));
    if (seen.emplace(n, a).first->second != a) throw std::runtime_error("--" + n + " is given twice, and only the first would be read (see --help)");
    if (n == "max-msa" || n == "max-extra") {
      const double v = jsFlagNumberOf(a.substr(n.size() + 3));
      const double minVal = n == "max-msa" ? 1.0 : 0.0;
      if (!jsIsInteger(v) || v < minVal || v > INT32_MAX)
        throw std::runtime_error(a + (n == "max-msa" ? ": want one whole number of rows >= 1"
                                                     : ": want one whole number of rows >= 0"));
    }
  }
}

// ---- each port: a fold, a batch of them in one process, or a resident server and the folds handed to it

// a --batch line as a shell splits it: words, with '...' and "..." each one word
static std::vector<std::string> shellWords(const std::string& line) {
  std::vector<std::string> words;
  std::string w;
  bool any = false;
  for (size_t i = 0; i < line.size(); ++i) {
    char c = line[i];
    if (c == '#' && !any) break;   // a comment starts a word, never inside one (SMILES C#N)
    if (c == '\'' || c == '"') {
      size_t end = line.find(c, i + 1);
      if (end == std::string::npos) throw std::runtime_error("an unclosed quote in: " + line);
      w += line.substr(i + 1, end - i - 1); i = end; any = true;
    } else if (c == ' ' || c == '\t') {
      if (any) { words.push_back(w); w.clear(); any = false; }
    } else { w += c; any = true; }
  }
  if (any) words.push_back(w);
  return words;
}

// a path as an absolute one: a resident server runs in another directory than the command that hands it a job
static std::string absolute(const std::string& path) {
  if (path.empty() || path[0] == '/') return path;
  char cwd[4096];
  if (!getcwd(cwd, sizeof cwd)) throw std::runtime_error("no working directory");
  return std::string(cwd) + "/" + path;
}

static int runFold(int (*fold)(int, char**), std::vector<std::string> a) {
  std::vector<char*> argv;
  for (auto& x : a) argv.push_back(x.data());
  argv.push_back(nullptr);
  return fold((int)a.size(), argv.data());
}

// what a run's flags are without the named ones
static std::vector<std::string> without(const std::vector<std::string>& flags, const std::set<std::string>& names) {
  std::vector<std::string> out;
  for (auto& f : flags) if (!names.count(flagName(f))) out.push_back(f);
  return out;
}

// ---- many folds, every port alike: --batch=<file>, --serve=<dir> and --server=<dir>
//
// Every port's binary keeps a resident server (--serve: af3/src/common.cuh's serveJobs - a job is <dir>/<id>.job, its
// input's directory then one flag a line, its output <id>.log and its status <id>.done), and all three are built on it:
// --batch starts one and hands it each line's input, featurised on a thread while the lines before it fold; --serve
// starts one for --server's commands to hand jobs to. Ports differ only in which flags a job takes (PortSpec), which
// is each server's own list.
struct PortSpec {
  std::string port;
  std::set<std::string> job;          // a line's own flags handed to its job: the fold's settings a server takes per job
  std::set<std::string> featureOnly;  // ...and a line's own flags its featuriser alone reads
  bool seedFromCif = false;           // a CIF job's first modelSeed becomes the job's --seed (a fold that takes it on argv)
  std::function<void(const Args&, const std::string&)> featurise;
  // the featuriser's flags a line's own add (BioEmu2: a steered sampler's tables)
  std::function<std::vector<std::string>(const Args&)> lineExtra = [](const Args&) { return std::vector<std::string>{}; };
};

// BioEmu2: its featuriser's flags (bioemu2_export.h) stay out of the fold's command line, which refuses what it does
// not know
static const std::set<std::string> BIOEMU2_INPUT = {"mode", "contacts", "propagate-from", "lag-ns", "propagation-steps"};

static ConfidenceMode outputMode(const Args& args) {
  ConfidenceMode mode;
  if (!parseConfidence(args.option("confidence", "full"), mode))
    throw std::runtime_error("expected --confidence=full|summary|none");
  return mode;
}

// Stage reduced-mode CIFs in the prepared job directory, including modes inherited from the server.
static void preparedConfidence(const Args& args, std::vector<std::string>& foldFlags) {
  if (CONFIDENCE_OUTPUT && outputMode(args) != ConfidenceMode::Full) {
    foldFlags = without(foldFlags, {"confidence"});
    foldFlags.push_back("--confidence=prepared-" + args.option("confidence"));
  }
}

static void checkConfidence(const std::vector<std::string>& flags, const std::string& port) {
  bool seen = false;
  for (const auto& f : flags) if (flagName(f) == "confidence") {
    ConfidenceMode mode;
    if (!CONFIDENCE_OUTPUT || (port != "af3" && port != "ef2") || seen ||
        f.size() <= 13 || !parseConfidence(f.substr(13), mode))
      throw std::runtime_error("expected one --confidence=full|summary|none on a supporting AF3 or EF2 backend");
    seen = true;
  }
}

static const PortSpec& portSpec(const std::string& port) {
  auto here = [](std::set<std::string> s) {
    if (!CONFIDENCE_OUTPUT) s.erase("confidence");
    if (!AF3_SAMPLE_CAP) s.erase("max-parallel-samples");
    return s;
  };
  static const PortSpec AF3 = {"af3",
      here({"seed", "seeds", "samples", "max-parallel-samples", "steps", "recycles", "sigma-max", "update", "schedule", "schedule-split", "no-churn",
       "step-scale", "multistep-below", "motif", "motif-until", "defaults", "af3-defaults", "native-sampler", "msa-draw", "recycle-tolerance",
       "save-embeddings", "embeddings-only", "pair-precision", "load-pair-embedding", "load-single-embedding",
       "save-distogram", "save-interchain-embeddings", "save-interchain-distogram", "chai-second-order", "frames",
       "affinity", "fast-affinity", "confidence"}),
      {}, false, featuriseAf3Into};
  // (an AF2 --seed is the featuriser's: it draws the alignment and writes the dropout seed into the input, as a cold fold)
  static const PortSpec AF2 = {"af2", here({"recycles", "tolerance", "use-dropout", "raw-confidences", "relax", "save-distogram",
                                            "frames"}),
                               {"seed"}, false, featuriseAf2Into};
  static const PortSpec EF2 = {"ef2", here({"seed", "steps", "samples", "passes", "defaults", "msa-draw", "update", "schedule", "no-churn",
                                            "frames", "inputs-window", "confidence-arrays", "distogram-logits", "lm-dropout",
                                            "lm-mask-rate", "msa-column-mask-rate", "msa-max-depth", "save-distogram",
                                            "save-embeddings", "embeddings-only", "load-pair-embedding", "confidence"}),
                               {}, true, featuriseEsmfold2Into};
  static const PortSpec BIOEMU2 = {"bioemu2",
      {"seed", "steps", "samples", "step-scale", "passes", "sampler", "potentials", "defaults", "frames"},
      {"mode", "propagate-from", "lag-ns", "propagation-steps"}, true, featuriseBioemu2Into,
      [](const Args& a) {
        const std::string sampler = a.option("sampler", "edm");
        return sampler == "edm_gd" || sampler == "edm_fk" || sampler == "edm_fkc" ? std::vector<std::string>{"--steering"}
                                                                                  : std::vector<std::string>{};
      }};
  return port == "af3" ? AF3 : port == "af2" ? AF2 : port == "bioemu2" ? BIOEMU2 : EF2;
}

// each line's input directory, made when its featurisation starts and removed once its fold is reported (empty until
// then); the server's last. Read by the featuriser's thread, the reporter and the exit, hence the lock
static std::vector<std::string> BATCH_DIRS;
static std::mutex BATCH_DIRS_MU;
static std::atomic<size_t> BATCH_RELEASED{0};   // lines reported and their directories removed
// lines featurised and not yet reported at most - the one folding and the next ones ready, so each line's featurisation
// still overlaps the folds before it while /dev/shm holds a few lines' features, not the whole batch's
static constexpr size_t BATCH_AHEAD = 3;
// the exit code in a job's .done ("<code>\n"); -1 for anything else: a file cut short by a full disk read as 0, a success
static int jobStatus(const std::string& path) {
  const std::string s = readFile(path);
  char* end = nullptr;
  const long code = strtol(s.c_str(), &end, 10);
  const bool whole = s.size() >= 2 && s.size() <= 12 && isdigit((unsigned char)s[s[0] == '-']) && end == s.c_str() + s.size() - 1 && *end == '\n';
  return whole && code >= INT_MIN && code <= INT_MAX ? (int)code : -1;
}
static bool removeBatchDir(const std::string& dir) {
  const size_t slash = dir.rfind('/');
  const std::string parent = slash == std::string::npos ? dir : dir.substr(0, slash);
  std::error_code ec;
  std::filesystem::remove_all(parent, ec);
  if (ec) return false;
  const bool gone = !std::filesystem::exists(parent, ec);
  return gone && !ec;
}
static std::atomic<int> BATCH_FAILED{0};
static std::atomic<bool> BATCH_REPORTED{false};
static const std::set<std::string>& readsInput(const std::string& port);

static std::string flagList(const std::set<std::string>& names) {
  std::string t;
  for (auto& n : names) t += (t.empty() ? "--" : ", --") + n;
  return t;
}
// a fold flag naming a path, made absolute: the server runs in its own working directory
static std::string absoluteFlag(const std::string& f) {
  const std::string n = flagName(f);
  const size_t eq = f.find('=');
  if ((n == "out" || n == "frames" || n == "motif" || n == "potentials" ||
       n == "load-pair-embedding" || n == "load-single-embedding") && eq != std::string::npos)
    return "--" + n + "=" + absolute(f.substr(eq + 1));
  return f;
}
// a featuriser's flags with the line's own added to the port's
static std::vector<std::string> plus(std::vector<std::string> a, const std::vector<std::string>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// the help's MANY FOLDS, from the port's own spec: which flags a --batch line may set
static std::string manyFoldsHelp(const std::string& port) {
  const PortSpec& p = portSpec(port);
  std::set<std::string> own = p.job;
  own.insert(p.featureOnly.begin(), p.featureOnly.end());
  const std::string pad(27, ' ');
  std::string list = pad + "a line may set its own (they win over the command's):";
  for (auto& n : own) {
    const std::string word = " --" + n;
    if (list.size() - list.rfind('\n') - 1 + word.size() > 118) list += "\n" + pad.substr(1);
    list += word;
  }
  return "MANY FOLDS\n"
         "  --batch=<file>           every line \"<out> <input flags> [its own settings]\" in this one process: the weights\n" +
         pad + "uploaded once, each fold after the first warm, each line featurised while the ones before it\n" +
         pad + "fold, the command's flags on every line. A line that fails is reported and the rest fold (exit 1)\n" +
         list + "\n" +
         pad + "  fold_1.pdb --job=a.json --seed=1\n" +
         pad + "  fold_2.pdb --sequence=MKTAYIAKQR --seed=2\n"
         "  --serve=<dir>            stay up with --model's weights resident, folding each job handed to <dir>\n"
         "  --server=<dir>           hand this fold to the {cmd} serving <dir> and wait for it: the featurisation and a\n" +
         pad + "warm fold, not the weights and CUDA's start (its model is the server's)\n";
}

// --batch=<file>: every line "<out> <input flags> [its own fold settings]" in ONE process - the weights uploaded once,
// every fold after the first warm, each line featurised on a thread while the ones before it fold. The command's fold
// flags start the server (each job's defaults) and its input flags reach every line after the line's own; a line's
// own fold settings go to its job and win. A line whose featurisation or fold fails is reported and the batch goes
// on; it exits 1 at the end if any did.
// the experimental ESMFold2 tier reads no alignment (it zeroes the alignment's features and has no MSA encoder): an --a3m
// there would be read by nothing, so it is refused rather than dropped
static bool readsNoAlignment(const std::string& port, const std::string& model) {
  return port == "ef2" && (model == "ef2-fast-600m" || model == "ef2-fast-300m");
}

static void checkInterchainExport(const std::string& flag, const PortSpec& p) {
  const std::string n = flagName(flag);
  if (n != "save-interchain-embeddings" && n != "save-interchain-distogram") return;
  if (!p.job.count(n)) throw std::runtime_error(flag + ": not supported by " + p.port);
  if (flag != "--" + n) throw std::runtime_error(flag + ": --" + n + " takes no value");
}

static void checkExportOptions(const Run& run, const PortSpec& p) {
  for (const auto& f : run.list) checkInterchainExport(f, p);
}

static int servedBatch(Run& run, const PortSpec& p, const std::vector<std::string>& serverArgs,
                       const std::vector<std::string>& extra, int (*fold)(int, char**), const char* argv0) {
  if (!run.args.option("prepared").empty())     // (the command's input flags reach every line: one file for all of them)
    throw std::runtime_error("--prepared names one file and --batch folds many: put it on the CIF line it belongs to");
  if (!run.args.option("out").empty()) throw std::runtime_error("--batch names each fold's output on its line: no --out");
  // (a fold's frames are files of fixed names in one folder: the command's would be every line's, each fold writing over
  // the last - and the server the command's flags start forgets it at each job, so it was ignored in silence)
  if (!run.args.option("frames").empty())
    throw std::runtime_error("--frames on --batch would stream every line's fold into one folder: put --frames=<dir> on the "
                             "lines it is for, a folder each");
  bool seenPairPrecision = false;
  for (const auto& f : run.list) {
    const std::string n = flagName(f);
    if (n == "load-pair-embedding" || n == "load-single-embedding") {
      if (!p.job.count(n)) throw std::runtime_error(f + ": not supported by " + p.port);
      throw std::runtime_error("--" + n + " on --batch belongs on each line: put it on the lines it is for");
    }
    if ((n == "embeddings-only" || n == "pair-precision" || n == "save-embeddings") && !p.job.count(n))
      throw std::runtime_error(f + ": not supported by " + p.port);
    if ((n == "embeddings-only" || n == "save-embeddings") && f != "--" + n)
      throw std::runtime_error(f + ": --" + n + " takes no value");
    if (n == "pair-precision") {
      if (seenPairPrecision) throw std::runtime_error("--pair-precision is given twice");
      seenPairPrecision = true;
      if (f.size() <= 17 || f[16] != '=') throw std::runtime_error("--pair-precision requires a value");
      const std::string val = f.substr(17);
      if (val != "fp32")
        throw std::runtime_error(f + ": expected --pair-precision=fp32");
    }
  }
  std::ifstream file(run.args.option("batch"));
  if (!file) throw std::runtime_error("cannot read " + run.args.option("batch"));
  struct Line { std::string out; std::vector<std::string> feat, job; bool cif = false; int number = 0; };   // (number: its line in the file)
  std::vector<Line> lines;
  const std::vector<std::string> command = without(run.list, {"batch"});
  const bool noAlignment = readsNoAlignment(p.port, run.model);
  std::set<std::string> own = p.job;
  own.insert(p.featureOnly.begin(), p.featureOnly.end());
  int number = 0;
  for (std::string text; std::getline(file, text);) {
    ++number;
    if (!text.empty() && text.back() == '\r') text.pop_back();
    std::vector<std::string> w = shellWords(text);
    if (w.empty() || w[0][0] == '#') continue;
    w.erase(std::find_if(w.begin() + 1, w.end(), [](const std::string& f) { return f[0] == '#'; }), w.end());   // (a comment)
    const std::string where = "--batch line " + std::to_string(number);
    if (w[0].compare(0, 2, "--") == 0) throw std::runtime_error(where + ": a line starts with its output's path, then its flags");
    Line l;
    l.number = number;
    l.out = absolute(w[0]);
    outputFolder(l.out);
    std::set<std::string> lineFlags;
    for (size_t i = 1; i < w.size(); ++i) {
      const std::string n = flagName(w[i]);
      if (inputFlags().count(n)) {
        if (!readsInput(p.port).count(n) || (n == "a3m" && noAlignment))
          throw std::runtime_error(where + ": " + run.model + " takes no --" + n);
      } else if (!own.count(n)) {
        throw std::runtime_error(where + ": " + w[i] + " is not a flag a line takes (its input's, and " + flagList(own) +
                                 "; the rest go on the command)");
      }
      checkInterchainExport(w[i], p);
      lineFlags.insert(n);
      l.feat.push_back(w[i]);
      if (p.job.count(n)) l.job.push_back(absoluteFlag(w[i]));
    }
    checkInputFlags(l.feat, true);
    for (const auto& f : l.feat) {
      if (flagName(f) != "use-dropout") continue;
      if (p.port != "af2" || !AF2_DROPOUT || f != "--use-dropout")
        throw std::runtime_error(where + ": " + f + ": use --use-dropout with a supporting AF2 monomer backend");
      if (run.model.find("multimer") != std::string::npos)
        throw std::runtime_error(where + ": --use-dropout is supported only for AF2 monomers");
    }
    const bool lineSetsSeed = p.port == "af3" && (lineFlags.count("seed") || lineFlags.count("seeds"));
    for (auto& f : command) {
      const std::string n = flagName(f);
      if (lineFlags.count(n) || (lineSetsSeed && (n == "seed" || n == "seeds"))) continue;
      l.feat.push_back(f);
    }
    // --affinity and per-job embedding flags on the command reach every line that does not override them
    if (!run.args.option("affinity").empty() && !lineFlags.count("affinity"))
      l.job.push_back("--affinity=" + run.args.option("affinity"));
    if (run.args.has("fast-affinity") && !lineFlags.count("fast-affinity")) l.job.push_back("--fast-affinity");
    // (a line that loads its embeddings has none to write: the command's export flags are for the others)
    const bool loads = lineFlags.count("load-pair-embedding") || lineFlags.count("load-single-embedding");
    if (!loads && run.args.has("embeddings-only") && p.job.count("embeddings-only") && !lineFlags.count("embeddings-only"))
      l.job.push_back("--embeddings-only");
    if (!loads && run.args.has("save-embeddings") && p.job.count("save-embeddings") && !lineFlags.count("save-embeddings"))
      l.job.push_back("--save-embeddings");
    if (!loads && !run.args.option("pair-precision").empty() && p.job.count("pair-precision") && !lineFlags.count("pair-precision"))
      l.job.push_back("--pair-precision=" + run.args.option("pair-precision"));
    l.cif = normalizedJob(l.feat);
    checkOfoldCif(run.model, l.cif, l.feat);
    if (l.cif) checkCifJobFlags(l.feat, l.out, p.port, run.model);
    else checkNonCifFlags(l.feat);
    lines.push_back(l);
  }
  if (lines.empty()) throw std::runtime_error("no folds in " + run.args.option("batch"));
  // A fold's extra files start with <stem>_. Reserve that prefix too, whatever the port writes.
  namespace fs = std::filesystem;
  std::map<std::string, const Line*> stems, framesDirs;
  auto conflict = [](const Line& a, const Line& b) {
    throw std::runtime_error("--batch output conflict between line " + std::to_string(a.number) + " (" + a.out +
                             ") and line " + std::to_string(b.number) + " (" + b.out + ")");
  };
  for (const auto& line : lines) {
    const fs::path path(line.out);
    std::string stem = (fs::weakly_canonical(path.parent_path()) / path.filename()).string();
    if (stem.size() > 4 && (stem.substr(stem.size() - 4) == ".pdb" || stem.substr(stem.size() - 4) == ".cif"))
      stem.resize(stem.size() - 4);
    auto [it, added] = stems.emplace(stem, &line);
    if (!added) conflict(*it->second, line);
    std::string frames;
    for (const auto& f : line.job)
      if (f.compare(0, 9, "--frames=") == 0) frames = f.substr(9);
    if (!frames.empty()) {
      std::string dir = fs::weakly_canonical(fs::path(frames)).lexically_normal().string();
      while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
      auto [fit, fadded] = framesDirs.emplace(dir, &line);
      if (!fadded)
        throw std::runtime_error("--batch --frames conflict between line " + std::to_string(fit->second->number) +
                                 " (" + fit->second->out + ") and line " + std::to_string(line.number) + " (" + line.out +
                                 "): both stream into " + dir);
    }
  }
  for (const auto& [stem, line] : stems) {
    for (auto i = stem.find('_', stem.rfind('/') + 1); i != std::string::npos; i = stem.find('_', i + 1)) {
      auto it = stems.find(stem.substr(0, i));
      if (it != stems.end()) conflict(*it->second, *line);
    }
  }
  FEATURISED = false;
  BATCH_FAILED = 0;
  BATCH_REPORTED = false;
  const std::string serve = tempDir();
  fetch::makeDirs(serve);
  OWN_QUEUE = serve;
  BATCH_RELEASED = 0;
  { std::lock_guard<std::mutex> hold(BATCH_DIRS_MU); BATCH_DIRS.assign(lines.size(), ""); BATCH_DIRS.push_back(serve); }
  // (the server sends each job's output to the job's log, through file descriptor 1: the logs are printed through a
  // copy of it taken now)
  int consoleFd = dup(1);
  if (consoleFd < 0)
    throw std::runtime_error(std::string("cannot duplicate stdout for --batch: ") + strerror(errno));
  FILE* console = fdopen(consoleFd, "w");
  if (!console) {
    const int err = errno;
    close(consoleFd);
    throw std::runtime_error(std::string("cannot open batch console stream: ") + strerror(err));
  }
  // (the server ends at the last job, every line reported by then; ending sooner it failed - starting up, say - and the
  // featuriser's thread may still be writing, so its directories stay, as a single fold's do)
  std::atexit([] {
    if (!BATCH_REPORTED) {
      fprintf(stderr, "Error: the fold stopped before every line of the batch was folded\n");
      fflush(stdout); fflush(stderr); _exit(1);
    }
    std::lock_guard<std::mutex> hold(BATCH_DIRS_MU);
    for (auto& d : BATCH_DIRS) if (!d.empty() && !removeBatchDir(d)) fprintf(stderr, "cannot remove %s\n", d.c_str());
    if (BATCH_FAILED) { fflush(stdout); fflush(stderr); _exit(1); }
  });
  const std::string model = run.model;
  const PortSpec* spec = &p;
  std::thread([lines, extra, serve, console, model, spec] {
    const PortSpec& p = *spec;
    std::thread reporter;
    std::vector<std::atomic<bool>> skipped(lines.size());      // (a line whose featurisation failed: no file marks it, which a full disk would refuse)
    // (a job the server never sees would leave the reporter, or the server itself, waiting for ever)
    auto hand = [console](const std::string& base, const std::string& text) {
      try {
        writeText(base + ".tmp", text);
        if (rename((base + ".tmp").c_str(), (base + ".job").c_str()) == 0) return;
      } catch (const std::exception&) {}
      fprintf(console, "Error: cannot write %s.job: %s\n", base.c_str(), strerror(errno)); fflush(console); fflush(stderr); _exit(1);
    };
    auto jobPath = [&serve](size_t k) { char id[16]; snprintf(id, sizeof id, "%06zu", k); return serve + "/" + id; };
    const std::string family = lf::input::canonicalFamily(p.port, model);
    reporter = std::thread([&] {
      for (size_t k = 0; k < lines.size(); ++k) {
        const std::string base = jobPath(k);
        // (a line never handed - its featurisation failed - has no job: the next one is waited for instead)
        while (!fetch::exists(base + ".done") && !skipped[k]) usleep(2000);
        // 🔴 EACH LINE'S INPUT IS REMOVED ONCE ITS FOLD IS REPORTED, NOT AT THE END: the batch kept every line's features
        // in /dev/shm until it exited - ~10 MB a line, a ligand screen of thousands filling it (reported by Anthropic) -
        // and the featuriser ran as far ahead of the folds as it liked (BATCH_AHEAD now). Nothing reads a line's
        // directory after this: the server is done with it (its .done is written after the fold has unloaded it), and
        // finalizeAll, the last reader, runs before this is called
        const std::string dir = [&] { std::lock_guard<std::mutex> hold(BATCH_DIRS_MU); return BATCH_DIRS[k]; }();
        auto release = [&] {
          const bool gone = dir.empty() || removeBatchDir(dir);      // (else the exit tries it again)
          if (!gone) { fprintf(console, "warning (line %d): cannot remove %s yet\n", lines[k].number, dir.c_str()); fflush(console); }
          if (gone) { std::lock_guard<std::mutex> hold(BATCH_DIRS_MU); BATCH_DIRS[k].clear(); }
          ++BATCH_RELEASED;
        };
        if (skipped[k]) { release(); continue; }
        if (fetch::exists(base + ".log")) fputs(readFile(base + ".log").c_str(), console);
        const int code = jobStatus(base + ".done");
        if (code != 0) { fprintf(console, "Error (line %d, %s): the fold exited %d\n", lines[k].number, lines[k].out.c_str(), code); ++BATCH_FAILED; }
        else if (lines[k].cif) {
          try {
            const Args args(lines[k].feat);
            lf::input::finalizeAll(dir + "/job.json", lines[k].out, family,
                                   args.option("physicality", "high_quality"), outputMode(args));
          } catch (const std::exception& e) { fprintf(console, "Error (line %d, %s): %s\n", lines[k].number, lines[k].out.c_str(), e.what()); ++BATCH_FAILED; }
        }
        fflush(console);
        unlink((base + ".log").c_str()); unlink((base + ".done").c_str());
        release();
      }
    });
    for (size_t k = 0; k < lines.size(); ++k) {
      while (k >= BATCH_RELEASED + BATCH_AHEAD) usleep(2000);
      const std::string base = jobPath(k);
      std::string dir;
      std::vector<std::string> job = lines[k].job;
      try {
        checkConfidence(job, p.port);
        dir = tempDir();
        { std::lock_guard<std::mutex> hold(BATCH_DIRS_MU); BATCH_DIRS[k] = dir; }
        const Args a(lines[k].feat);
        const std::vector<std::string> lineExtra = plus(extra, p.lineExtra(a));
        std::vector<std::string> flags = lines[k].feat;
        if (lines[k].cif) {
          std::vector<int> seeds;
          flags = prepareCifInDir(flags, dir, p.port, model, lineExtra, &seeds);
          preparedConfidence(a, job);
          if (p.seedFromCif && a.option("seed").empty() && !seeds.empty()) job.push_back("--seed=" + std::to_string(seeds[0]));
        }
        p.featurise(withAll(flags, lineExtra)(dir), dir);
        keepSearched(dir, lines[k].out);
      } catch (const std::exception& e) {
        fprintf(console, "Error (line %d, %s): %s\n", lines[k].number, lines[k].out.c_str(), e.what()); fflush(console);
        ++BATCH_FAILED;
        // (what it wrote goes now, not after the folds before it: they may need the space to finish)
        if (!dir.empty() && removeBatchDir(dir)) { std::lock_guard<std::mutex> hold(BATCH_DIRS_MU); BATCH_DIRS[k].clear(); }
        skipped[k] = true;
        continue;
      }
      std::string text = dir + "\n--out=" + lines[k].out + "\n";
      for (auto& f : job) text += f + "\n";
      hand(base, text);
    }
    reporter.join();
    FEATURISED = true;
    BATCH_REPORTED = true;
    hand(serve + "/zzzzzz", "quit\n");     // (after every job's: the server takes jobs in name order)
  }).detach();
  std::vector<std::string> a = {argv0, "-"};
  for (auto& f : serverArgs) a.push_back(f);
  a.push_back("--serve=" + serve);
  return runFold(fold, a);
}

// Check the caller's flags before AF2 adds its --defaults input limits.
static void prepareServeDir(const Run& run, const PortSpec& p) {
  for (auto& f : run.list) {
    const std::string n = flagName(f);
    if (inputFlags().count(n) || (p.port == "bioemu2" && BIOEMU2_INPUT.count(n)))
      throw std::runtime_error("--serve takes no input (--" + n + "): hand it jobs with cf-" + p.port + " --server=<dir> --job=...");
  }
  // (a server forgets its own --frames at each job, as it must: every job's frames in one folder would write over each
  // other - so it is refused here rather than ignored)
  if (!run.args.option("frames").empty())
    throw std::runtime_error("--frames is a job's, not a server's (every job's in one folder would write over each other): "
                             "give it to each job, cf-" + p.port + " --server=<dir> --frames=<dir>");
  for (const auto& f : run.list) {
    const std::string n = flagName(f);
    if (n == "load-pair-embedding" || n == "load-single-embedding" || n == "pair-precision" ||
        (p.port != "af3" && n == "save-embeddings") || (n == "embeddings-only" && !p.job.count(n))) {
      if (!p.job.count(n)) throw std::runtime_error(f + ": not supported by " + p.port);
      throw std::runtime_error("--" + n + " is a job's flag, not a server's: give it to each job with --server=<dir>");
    }
    if ((n == "embeddings-only" || n == "save-embeddings") && f != "--" + n)
      throw std::runtime_error(f + ": --" + n + " takes no value");
  }
  const std::string dir = run.args.option("serve");
  fetch::makeDirs(dir);
}

// Monomers 1 and 2 need --defaults itself to choose the depth per job, with or without templates.
static const std::set<std::string> AF2_FEATURE_DEFAULTS = {"recycles", "use-dropout", "seed", "defaults", "max-msa", "max-extra"};

// --serve=<dir>: stay up with this model's weights resident, folding each job handed to <dir> by --server=<dir>. Which
// port, model and process serve there, and the featuriser's flags for that model, are written there for those commands.
static int serveHere(Run& run, const PortSpec& p, const std::vector<std::string>& serverArgs,
                     const std::vector<std::string>& extra, int (*fold)(int, char**), const char* argv0) {
  if (p.port != "af2") prepareServeDir(run, p);   // AF2 checks the caller's flags before applying --defaults
  const std::string dir = run.args.option("serve");
  // (with what the server's own defaults need - a steered default sampler, its steering tables - since a client's command
  // need not name them)
  std::string featuriser;
  if (p.port == "af2")
    for (auto& f : run.list)
      if (AF2_FEATURE_DEFAULTS.count(flagName(f))) featuriser += f + "\n";
  // AF3's --seed seeds its featuriser's conformers as well as the fold (af3_export.h conformerSeed): a server's --seed,
  // which every job takes where it names none (af3.cu), reaches each job's featurisation too, as a cold fold's does
  if (p.port == "af3")
    for (auto& f : run.list)
      if (flagName(f) == "seed") featuriser += f + "\n";
  for (auto& f : plus(extra, p.lineExtra(run.args))) featuriser += f + "\n";
  writeText(dir + "/featurise", featuriser);
  std::string serverFlags;
  for (auto& f : run.list)
    if (flagName(f) == "embeddings-only" || flagName(f) == "confidence") serverFlags += f + "\n";
  const auto flagsPath = dir + "/flags";
  const auto status = lf::input::fs::symlink_status(flagsPath);
  if (lf::input::fs::exists(status) && !lf::input::fs::is_regular_file(status))
    throw std::runtime_error("expected a regular file " + flagsPath);
  writeText(flagsPath, serverFlags);
  writeText(dir + "/port", p.port + "\n");
  writeText(dir + "/model", run.model + "\n");
  writeText(dir + "/pid", std::to_string(getpid()) + "\n");
  std::vector<std::string> a = {argv0, "-"};
  for (auto& f : serverArgs) a.push_back(f);
  return runFold(fold, a);
}

static std::string firstLine(const std::string& path) {
  std::string s = readFile(path);
  s = s.substr(0, s.find('\n'));
  while (!s.empty() && isspace((unsigned char)s.back())) s.pop_back();
  return s;
}

// --server=<dir>: featurise here for the model a resident server holds (--serve=<dir>), hand it the job, wait for it,
// and say what it said - each fold then pays the featurisation and a warm fold, not the weights and CUDA's start
static int serverClient(Run& run, const PortSpec& p) {
  const std::string dir = run.args.option("server");
  const std::string start = "cf-" + p.port + " --serve=" + dir + " [--model=<model>]";
  if (!fetch::exists(dir + "/model") || !fetch::exists(dir + "/pid"))
    throw std::runtime_error("nothing serves at " + dir + " - start one with: " + start);
  // (a server started before the port was written there is cf-af3's: the only port that had one)
  const std::string port = fetch::exists(dir + "/port") ? firstLine(dir + "/port") : "af3";
  if (port != p.port) throw std::runtime_error(dir + " is served by cf-" + port + ", not cf-" + p.port);
  const std::string model = firstLine(dir + "/model");
  const int pid = atoi(readFile(dir + "/pid").c_str());
  auto alive = [pid] { return pid > 0 && kill(pid, 0) == 0; };
  if (!alive()) throw std::runtime_error("the cf-" + p.port + " that served " + dir + " has stopped - start one with " + start);
  if (!run.args.option("model").empty() && run.model != model)
    throw std::runtime_error(dir + " serves " + model + ", not " + run.model + " (one model a server)");
  if (!run.args.option("a3m").empty() && readsNoAlignment(p.port, model))
    throw std::runtime_error(model + " folds from the sequence alone (it reads no alignment): --a3m is for the released ef2-fast and ef2");
  const bool cifInput = normalizedJob(run.list);
  checkOfoldCif(model, cifInput, run.list);
  std::vector<std::string> baseFlags = without(run.list, {"server"}), seededJob;
  if (cifInput) {
    std::vector<std::string> checkFlags = run.list;
    if (fetch::exists(dir + "/flags")) {
      std::istringstream in(readFile(dir + "/flags"));
      for (std::string l; std::getline(in, l);) if (!l.empty()) {
        checkFlags.push_back(l);
        if (flagName(l) == "confidence" && p.job.count("confidence") && run.args.option("confidence").empty())
          baseFlags.push_back(l);
      }
    }
    checkCifJobFlags(checkFlags, run.out, p.port, model);
  } else {
    checkNonCifFlags(run.list);
  }
  if (p.port == "af2" && run.args.has("use-dropout") && model.find("multimer") != std::string::npos)
    throw std::runtime_error("--use-dropout is supported only for AF2 monomers");
  // the featuriser's flags for the server's model, as the server wrote them (an older cf-af3's: AlphaFold 3's own)
  const bool clientSetsSeed = std::any_of(run.list.begin(), run.list.end(), [&](const std::string& f) {
    const std::string fn = flagName(f);
    return fn == "seed" || (p.port == "af3" && fn == "seeds");
  });
  std::vector<std::string> extra;
  if (fetch::exists(dir + "/featurise")) {
    std::istringstream in(readFile(dir + "/featurise"));
    for (std::string l; std::getline(in, l);) {
      if (l.empty()) continue;
      // a server setting the client names itself is the client's: AF2's featuriser refuses a second --seed under dropout,
      // and AF3's --seed / --seeds override each other
      const std::string n = flagName(l);
      if ((n == "seed" || (p.port == "af3" && n == "seeds")) && clientSetsSeed) continue;
      if (AF2_FEATURE_DEFAULTS.count(n) &&
          std::any_of(run.list.begin(), run.list.end(), [&](const std::string& f) { return flagName(f) == n; }))
        continue;
      extra.push_back(l);
    }
  } else {
    extra = {"--no-weights", "--family=" + model};
    if (WIDE_TOKENS) extra.push_back("--wide-tokens");
  }
  for (auto& f : ccdFlag(run)) extra.push_back(f);
  extra = plus(extra, p.lineExtra(run.args));
  TempDirGuard guard;
  guard.dir = tempDir();
  const std::string& in = guard.dir;
  if (cifInput) {
    std::vector<int> seeds;
    baseFlags = prepareCifInDir(baseFlags, in, p.port, model, extra, &seeds);
    if (p.seedFromCif && run.args.option("seed").empty() && !seeds.empty()) seededJob.push_back("--seed=" + std::to_string(seeds[0]));
  }
  p.featurise(withAll(baseFlags, extra)(in), in);
  keepSearched(in, run.out);
  // the job: its input, then a flag a line - the command's fold flags (a server refuses by name one a job cannot set)
  std::string flags = in + "\n";
  bool out = false;
  auto jobFlags = plus(run.foldFlags(), seededJob);
  if (cifInput) preparedConfidence(Args(baseFlags), jobFlags);
  for (auto& f : jobFlags) {
    const std::string n = flagName(f);
    if (n == "server" || p.featureOnly.count(n)) continue;
    flags += absoluteFlag(f) + "\n";
    out |= n == "out";
  }
  if (!out) flags += "--out=" + absolute(run.out) + "\n";
  std::string id = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(getpid());
  std::string base = dir + "/" + id;
  guard.files = {base + ".tmp", base + ".log", base + ".done"};
  writeText(base + ".tmp", flags);
  if (rename((base + ".tmp").c_str(), (base + ".job").c_str()) != 0) throw std::runtime_error("cannot hand " + dir + " a job");
  while (!fetch::exists(base + ".done")) {
    if (!alive()) {
      if (fetch::exists(base + ".log")) fputs(readFile(base + ".log").c_str(), stdout);
      throw std::runtime_error("the cf-" + p.port + " serving " + dir + " stopped during this fold (its own output: " + dir +
                               "/server.log, if it was started with one)");
    }
    usleep(2000);
  }
  if (fetch::exists(base + ".log")) fputs(readFile(base + ".log").c_str(), stdout);
  fflush(stdout);
  const int code = jobStatus(base + ".done");
  if (code == 0 && cifInput)
    lf::input::finalizeAll(in + "/job.json", absolute(run.out), lf::input::canonicalFamily(p.port, model),
                           run.args.option("physicality", "high_quality"),
                           outputMode(Args(baseFlags)));
  return code;
}

// the many-folds modes, before a port fetches anything: --server (whose model is the server's), and the refusals
static void manyFoldsChecks(const Run& run) {
  const bool serve = !run.args.option("serve").empty(), batch = !run.args.option("batch").empty(),
             client = !run.args.option("server").empty();
  if ((serve ? 1 : 0) + (batch ? 1 : 0) + (client ? 1 : 0) > 1)
    throw std::runtime_error("--batch, --serve and --server are three ways to fold many jobs: one at a time");
}
// ...and after it has its fold's flags: --serve or --batch, else -1 (one fold)
static int manyFolds(Run& run, const PortSpec& p, const std::vector<std::string>& foldArgs,
                     const std::vector<std::string>& extra, int (*fold)(int, char**), const char* argv0) {
  if (!run.args.option("serve").empty()) return serveHere(run, p, without(foldArgs, {"out", "batch"}), extra, fold, argv0);
  // (--affinity and per-job embedding flags are each job's, never a server's: a batch hands the command's to each line - servedBatch)
  if (!run.args.option("batch").empty()) {
    std::set<std::string> jobOnly = {"out", "batch"};
    for (const char* k : {"affinity", "fast-affinity", "embeddings-only", "save-embeddings", "pair-precision",
                          "load-pair-embedding", "load-single-embedding"})
      if (p.job.count(k)) jobOnly.insert(k);
    return servedBatch(run, p, without(foldArgs, jobOnly), extra, fold, argv0);
  }
  return -1;
}

static int runSinglePort(Run& run, const std::string& port, bool cifInput,
                         const std::vector<std::string>& extra, std::vector<std::string> foldArgs,
                         int (*fold)(int, char**), const char* argv0,
                         const std::function<void(const Args&, const std::string&)>& featuriseFn,
                         const std::string& physicality = "high_quality") {
  const std::string model = run.model, outPath = run.out;
  const std::vector<std::string> list = run.list;
  if (cifInput) preparedConfidence(run.args, foldArgs);
  // A staged result only becomes visible after finalizeAll succeeds.
  const bool detach = cifInput && outputMode(run.args) != ConfidenceMode::Full && run.args.has("detach-output");
  if (detach) foldArgs = without(foldArgs, {"detach-output"});
  auto post = cifInput ? std::function<void(const std::string&)>(
      [outPath, port, detach, family = lf::input::canonicalFamily(port, model), physicality, mode = outputMode(run.args)](const std::string& dir) {
        lf::input::finalizeAll(dir + "/job.json", outPath, family, physicality, mode);
        if (detach) { printf("%s: done\n", port.c_str()); fflush(stdout); fflush(stderr); fclose(stdout); }
      }) : nullptr;
  // Ports whose GPU binary takes --seed on argv (not from job.json) need the CIF's
  // modelSeeds before fold() launches when the CLI did not pass --seed explicitly.
  if (cifInput && (port == "ef2" || port == "bioemu2") && run.args.option("seed").empty() && mgRank() <= 0) {
    TempDirGuard guard;
    guard.dir = tempDir();
    std::vector<int> seeds;
    auto preFlags = prepareCifInDir(list, guard.dir, port, model, extra, &seeds);
    if (!seeds.empty()) foldArgs.push_back("--seed=" + std::to_string(seeds[0]));
    const std::string preDir = guard.dir;
    guard.release();
    return featuriseAndFold(run, [preFlags, extra, featuriseFn](const std::string& dir) {
      featuriseFn(withAll(preFlags, extra)(dir), dir);
    }, foldArgs, fold, argv0, post, preDir);
  }
  return featuriseAndFold(run, [list, extra, cifInput, port, model, featuriseFn](const std::string& dir) {
    auto flags = cifInput ? prepareCifInDir(list, dir, port, model, extra) : list;
    featuriseFn(withAll(flags, extra)(dir), dir);
  }, foldArgs, fold, argv0, post);
}

static int af3(Run& run, int (*fold)(int, char**), const char* argv0) {
  manyFoldsChecks(run);
  const PortSpec& p = portSpec("af3");
  checkExportOptions(run, p);
  if (!run.args.option("server").empty()) return serverClient(run, p);
  // OFold has its own featuriser and no dialect row. Resolve a family only for an explicit override.
  if (std::any_of(run.list.begin(), run.list.end(),
                  [](const std::string& flag) { return flagName(flag) == "method"; }))
    boltzMethodOption(run.list, run.model == "ofold" ? "ofold" : familyFor(run.model).name);
  const bool many = !run.args.option("serve").empty() || !run.args.option("batch").empty();
  const bool cifInput = !many && normalizedJob(run.list);
  checkOfoldCif(run.model, cifInput, run.list);   // (before fetching: ofold_features.h)
  if (cifInput) checkCifJobFlags(run.list, run.out, "af3", run.model);
  else if (!many) checkNonCifFlags(run.list);
  fetch::ModelWeights w = weightsFor(run, "af3");
  std::vector<std::string> foldArgs = {"--weights=" + w.dirs[0], "--family=" + run.model};
  if (w.dirs.size() > 1) foldArgs.push_back("--esm-weights=" + w.dirs[1]);       // (chai-1's ESM2 3B)
  foldArgs.push_back("--fold");
  for (auto& f : without(run.foldFlags(), {"batch", "out"})) foldArgs.push_back(f);
  std::vector<std::string> extra = {"--no-weights", "--family=" + run.model};
  if (WIDE_TOKENS) extra.push_back("--wide-tokens");
  for (auto& f : ccdFlag(run)) extra.push_back(f);
  if (int code = manyFolds(run, p, foldArgs, extra, fold, argv0); code >= 0) return code;
  foldArgs.push_back("--out=" + run.out);
  return runSinglePort(run, "af3", cifInput, extra, foldArgs, fold, argv0, featuriseAf3Into);
}

bool inputMade() { return FEATURISED && mgRank() <= 0; }

std::string affinityFeaturise(const std::string& first, const std::string& coords, const std::string& binder) {
  return featuriseAffinityPass(first, coords, binder);
}

static int af2(Run& run, int (*fold)(int, char**), const char* argv0) {
  manyFoldsChecks(run);
  const PortSpec& p = portSpec("af2");
  checkExportOptions(run, p);
  if (!run.args.option("server").empty()) return serverClient(run, p);
  if (run.args.has("use-dropout") && run.model.find("multimer") != std::string::npos)
    throw std::runtime_error("--use-dropout is supported only for AF2 monomers");
  const bool many = !run.args.option("serve").empty() || !run.args.option("batch").empty();
  const bool cifInput = !many && normalizedJob(run.list);
  if (cifInput) checkCifJobFlags(run.list, run.out, "af2", run.model);
  else if (!many) checkNonCifFlags(run.list);
  fetch::ModelWeights w = weightsFor(run, "af2");
  if (!run.args.option("serve").empty()) prepareServeDir(run, p);
  // --defaults: ColabFold's own settings for this model where the command sets none (run_defaults.h af2RunSettings)
  if (run.args.has("defaults")) {
    Af2RunDefaults d;
    if (!af2RunSettings(run.model, d)) throw std::runtime_error("--defaults: no run settings recorded for " + run.model);
    auto& list = run.list;
    auto unset = [&](const char* n) { return run.args.option(n).empty(); };
    char tol[32]; snprintf(tol, sizeof tol, "%g", d.tolerance);
    if (unset("recycles")) list.push_back("--recycles=" + std::to_string(d.recycles));
    if (unset("tolerance") && d.tolerance > 0) list.push_back(std::string("--tolerance=") + tol);
    // Monomer 1/2: only the exporter knows which jobs in a batch carry templates.
    if (unset("max-msa") && run.model != "model_1_ptm" && run.model != "model_2_ptm")
      list.push_back("--max-msa=" + std::to_string(d.maxMsa));
    if (unset("max-extra")) list.push_back("--max-extra=" + std::to_string(d.maxExtra));
    run.args = Args(run.list);
  }
  std::string bundle = w.dirs[0];
  std::vector<std::string> foldArgs = {"--weights=" + bundle};
  std::string warm = many ? "" : af2WarmShape(run.args);
  if (!warm.empty()) foldArgs.push_back("--warm=" + warm);
  // The exporter resolves --seed (including the job's modelSeeds fallback) once for both the alignment and dropout.
  for (auto& f : run.foldFlags({"recycles"})) if (flagName(f) != "seed" && f != "--defaults") foldArgs.push_back(f);
  std::vector<std::string> extra = {"--weights=" + bundle};
  for (auto& f : ccdFlag(run)) extra.push_back(f);
  if (int code = manyFolds(run, p, foldArgs, extra, fold, argv0); code >= 0) return code;
  return runSinglePort(run, "af2", cifInput, extra, foldArgs, fold, argv0, featuriseAf2Into);
}

static int ef2(Run& run, int (*fold)(int, char**), const char* argv0) {
  manyFoldsChecks(run);
  const PortSpec& p = portSpec("ef2");
  checkExportOptions(run, p);
  if (!run.args.option("server").empty()) return serverClient(run, p);
  if (!run.args.option("a3m").empty() && readsNoAlignment("ef2", run.model))    // (before fetching)
    throw std::runtime_error(run.model + " folds from the sequence alone (it reads no alignment): --a3m is for the released ef2-fast and ef2");
  const bool many = !run.args.option("serve").empty() || !run.args.option("batch").empty();
  const bool cifInput = !many && normalizedJob(run.list);
  if (cifInput) checkCifJobFlags(run.list, run.out, "ef2", run.model);
  else if (!many) checkNonCifFlags(run.list);
  fetch::ModelWeights w = weightsFor(run, "ef2");
  const std::string trunk = w.dirs[0];
  // (the experimental tier zeroes the alignment's features and has no MSA encoder: an alignment there is read by
  // nothing, so it was refused above rather than dropped; the released ef2-fast reads its profile, ef2 also encodes it)
  std::vector<std::string> foldArgs = {"--weights=" + trunk};
  if (w.dirs.size() > 1) foldArgs.push_back("--esmc-weights=" + w.dirs[1]);   // (a float32 export carries its tower: none)
  std::string warm = many ? "" : ef2WarmShape(run.args);
  if (!warm.empty()) foldArgs.push_back("--warm=" + warm);
  for (auto& f : run.foldFlags()) foldArgs.push_back(f);
  std::vector<std::string> extra = {"--weights=" + trunk};
  for (auto& f : ccdFlag(run)) extra.push_back(f);
  if (int code = manyFolds(run, p, foldArgs, extra, fold, argv0); code >= 0) return code;
  return runSinglePort(run, "ef2", cifInput, extra, foldArgs, fold, argv0, featuriseEsmfold2Into);
}

static int bioemu2(Run& run, int (*fold)(int, char**), const char* argv0) {
  manyFoldsChecks(run);
  const PortSpec& p = portSpec("bioemu2");
  checkExportOptions(run, p);
  if (!run.args.option("server").empty()) return serverClient(run, p);
  const bool many = !run.args.option("serve").empty() || !run.args.option("batch").empty();
  const bool cifInput = !many && normalizedJob(run.list);
  if (cifInput) checkCifJobFlags(run.list, run.out, "bioemu2", run.model);
  else if (!many) checkNonCifFlags(run.list);
  fetch::ModelWeights w = weightsFor(run, "bioemu2");
  std::vector<std::string> foldArgs = {"--weights=" + w.dirs[0]};
  for (auto& f : run.foldFlags()) if (!BIOEMU2_INPUT.count(flagName(f))) foldArgs.push_back(f);
  std::vector<std::string> extra;
  for (auto& f : ccdFlag(run)) extra.push_back(f);
  if (int code = manyFolds(run, p, foldArgs, extra, fold, argv0); code >= 0) return code;
  // (a steered sampler reads the steering tables, which the featuriser writes only when asked)
  extra = plus(extra, p.lineExtra(run.args));
  return runSinglePort(run, "bioemu2", cifInput, extra, foldArgs, fold, argv0, featuriseBioemu2Into,
                       run.args.option("physicality", "high_quality"));
}

// the input flags each port's featuriser reads (cpp/featurise/<port>_export.h): any other input flag is refused by
// name rather than dropped - a template handed to ESMFold2 must not fold as though it were not there
static const std::set<std::string>& readsInput(const std::string& port) {
  static const std::set<std::string> AF3 = {"job", "sequence", "a3m", "paired-a3m", "pair-by", "search", "search-templates", "template",
                                            "template-search-chains", "kinds", "ligands", "smiles", "modify", "max-msa", "no-span-chains", "ccd", "method",
                                            "contacts", "contacts-top", "mfold", "mfold-weights", "mfold-ensemble", "mfold-out",
#if LF_PHYS_GUIDE
                                            "physical-guidance",
#endif
                                            "cyclic-chains", "max-template-date", "prepared"};   // (contacts: helico's alone - af3_export.h refuses the rest)
  static const std::set<std::string> AF2 = {"job", "sequence", "a3m", "paired-a3m", "pair-by", "search", "template", "template-search-chains",
                                            "max-msa", "max-extra", "msa-mask", "template-pad", "ccd", "max-template-date", "prepared"};
  static const std::set<std::string> EF2 = {"job", "sequence", "a3m", "kinds", "ligands", "smiles", "modify", "ccd", "max-msa", "prepared"};
  static const std::set<std::string> BIOEMU2 = {"job", "sequence", "a3m", "paired-a3m", "pair-by", "ccd", "max-msa", "contacts", "physicality", "prepared"};
  return port == "af3" ? AF3 : port == "af2" ? AF2 : port == "bioemu2" ? BIOEMU2 : EF2;
}

int main(const char* port, int argc, char** argv, int (*fold)(int, char**)) {
  std::string name = port;
  try {
    const std::string cmd = argc > 0 && argv[0] && *argv[0] ? argv[0] : name;
    if (argc < 2) { usage(name, cmd, false); return 1; }
    for (int i = 1; i < argc; ++i)
      if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { usage(name, cmd, true); return 0; }
    Run run(argc, argv, name == "af3" ? "af3" : name == "af2" ? "model_1_ptm" : name == "bioemu2" ? "bioemu2" : "ef2-fast-600m");
    checkInputFlags(run.list, !run.args.option("batch").empty());
    checkConfidence(run.list, name);
    for (auto& a : run.list) {
      std::string n = flagName(a);
      if (n == "max-parallel-samples" && (name != "af3" || !AF3_SAMPLE_CAP))
        throw std::runtime_error("--max-parallel-samples is not supported by this backend");
      if (n == "use-dropout" && (name != "af2" || !AF2_DROPOUT || a != "--use-dropout"))
        throw std::runtime_error(a + ": use --use-dropout with a supporting AF2 monomer backend");
      if (inputFlags().count(n) && !readsInput(name).count(n)) throw std::runtime_error(name + " takes no --" + n);
    }
    // (the ranks share one input directory - tempDir - and all but rank 0 leave after the first fold)
    if (mgRank() >= 0 && !run.args.option("batch").empty()) throw std::runtime_error("several GPUs fold one job at a time: no --batch");
    if (name == "af3") return af3(run, fold, argv[0]);
    if (name == "af2") return af2(run, fold, argv[0]);
    if (name == "bioemu2") return bioemu2(run, fold, argv[0]);
    return ef2(run, fold, argv[0]);
  } catch (const std::exception& e) {
    fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}

}  // namespace lf::standalone
