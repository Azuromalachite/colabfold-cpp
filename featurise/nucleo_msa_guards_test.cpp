// Standalone pure-CPU regression tests for Nucleo / Protenix MSA pairing, pxPairedFits, and empty --a3m guards:
//   1. nucleoSpeciesPairing excludes query row 0 during both detection and species-map construction.
//   2. pxPairedFits skips Stockholm '.' and normalizes protein ambiguity codes (B/Z/U/J/O), matching a3mQueryMatches.
//   3. Non-Nucleo coversAllChains with all-empty --a3m refuses with "A3M contains no sequences", while Nucleo
//      2+-protein empty --a3m + misfit --paired-a3m skips colabFoldChains("") and preserves existing invariants.
// c++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread featurise/nucleo_msa_guards_test.cpp -ldl -o /tmp/nucleo_msa_guards_test && /tmp/nucleo_msa_guards_test
#include "af3_export.h"
#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace lf;
namespace fs = std::filesystem;

static const Entries::E& findField(const Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) if (e.name == name) return e;
  throw std::runtime_error("missing field: " + name);
}

static Batch makeProteinBatch(const std::string& seqSpec, size_t nChains) {
  FeaturiseOptions o;
  o.chainKinds.assign(nChains, "protein");
  o.duplicateQueryRow = false;
  o.queryOnce = true;
  return featuriseProtein(seqSpec, o);
}

static void expectThrows(const std::vector<std::string>& argv, const std::string& needle) {
  bool threw = false;
  std::string msg;
  try {
    (void)exportAf3(Args(argv));
  } catch (const std::exception& e) {
    threw = true;
    msg = e.what();
  }
  if (!threw || msg.find(needle) == std::string::npos) {
    std::cerr << "Expected throw containing \"" << needle << "\", got "
              << (threw ? ("\"" + msg + "\"") : "no exception") << "\n";
    assert(false);
  }
}

int main() {
  // ---------------------------------------------------------------------------
  // 1. nucleoSpeciesPairing excludes query row r = 0
  // ---------------------------------------------------------------------------
  {
    const std::string seqA = "MKKVLLVA";
    const std::string seqB = "ACDEFGHI";

    // 1a. Both query headers share a UniProt species (HUMAN): query row {0, 0} must NOT be duplicated.
    {
      const std::string pairA =
          ">sp|P00001|A_HUMAN\n" + seqA + "\n"
          ">sp|P00002|A_ECOLI\nAKKVLLVA\n";
      const std::string pairB =
          ">sp|Q00001|B_HUMAN\n" + seqB + "\n"
          ">sp|Q00002|B_ECOLI\nWCDEFGHI\n";
      Batch b = makeProteinBatch(seqA + ":" + seqB, 2);
      const bool ok = applyProtenixMsa(b, {{seqA, "protein", pairA, ""}, {seqB, "protein", pairB, ""}}, true);
      assert(ok);
      assert(b.pairedRows == 2);
      assert(b.sequences == 2);
      // Row 0 = query (M=12 on A col 0, A=0 on B col 0); Row 1 = ECOLI (A=0 on A col 0, W=17 on B col 0).
      assert(b.msa[0] == 12 && b.msa[8] == 0);
      assert(b.msa[1 * b.tokens + 0] == 0 && b.msa[1 * b.tokens + 8] == 17);
    }

    // 1b. Chain A's UniProt query header shares HUMAN with Chain B's homolog row 1:
    //     Chain A's query row 0 must NOT pair with Chain B's homolog; Chain A's homolog row 1 pairs instead.
    {
      const std::string pairA =
          ">sp|P00001|A_HUMAN\n" + seqA + "\n"
          ">sp|P00002|A_HUMAN\nWKKVLLVA\n";
      const std::string pairB =
          ">query\n" + seqB + "\n"
          ">sp|Q00002|B_HUMAN\nYCDEFGHI\n";
      Batch b = makeProteinBatch(seqA + ":" + seqB, 2);
      const bool ok = applyProtenixMsa(b, {{seqA, "protein", pairA, ""}, {seqB, "protein", pairB, ""}}, true);
      assert(ok);
      assert(b.pairedRows == 2);
      assert(b.sequences == 2);
      // Row 1 must pair Chain A's homolog (W=17) with Chain B's homolog (Y=18), NOT Chain A's query (M=12).
      assert(b.msa[1 * b.tokens + 0] == 17 && b.msa[1 * b.tokens + 8] == 18);
    }

    // 1c. Only row 0 carries a UniProt header while homolog rows are non-UniProt:
    //     must NOT trigger nucleoSpeciesPairing and erase the row-aligned homolog.
    {
      const std::string pairA =
          ">sp|P00001|A_HUMAN\n" + seqA + "\n"
          ">hit1\nFKKVLLVA\n";
      const std::string pairB =
          ">query\n" + seqB + "\n"
          ">hit1\nHCDEFGHI\n";
      Batch b = makeProteinBatch(seqA + ":" + seqB, 2);
      const bool ok = applyProtenixMsa(b, {{seqA, "protein", pairA, ""}, {seqB, "protein", pairB, ""}}, true);
      assert(ok);
      assert(b.pairedRows == 2);
      assert(b.sequences == 2);
      // Row 1 keeps non-UniProt homolog (F=13 on A col 0, H=8 on B col 0).
      assert(b.msa[1 * b.tokens + 0] == 13 && b.msa[1 * b.tokens + 8] == 8);
    }

    // 1d. Positive control: unequal-depth species-tagged homologs with non-UniProt query headers still pair by species.
    {
      const std::string pairA =
          ">q\n" + seqA + "\n"
          ">sp|P00001|A_HUMAN\nAKKVLLVA\n"
          ">sp|P00003|A_MOUSE\nWKKVLLVA\n"
          ">sp|P00002|A_ECOLI\nFKKVLLVA\n";
      const std::string pairB =
          ">q\n" + seqB + "\n"
          ">sp|Q00002|B_ECOLI\nYCDEFGHI\n"
          ">sp|Q00001|B_HUMAN\nGCDEFGHI\n";
      Batch b = makeProteinBatch(seqA + ":" + seqB, 2);
      const bool ok = applyProtenixMsa(b, {{seqA, "protein", pairA, ""}, {seqB, "protein", pairB, ""}}, true);
      assert(ok);
      assert(b.pairedRows == 3);
      assert(b.sequences == 3);
      assert(b.msa[1 * b.tokens + 0] == 0 && b.msa[1 * b.tokens + 8] == 7);
      assert(b.msa[2 * b.tokens + 0] == 13 && b.msa[2 * b.tokens + 8] == 18);
    }
  }

  // ---------------------------------------------------------------------------
  // 2. pxPairedFits matches a3mQueryMatches on Stockholm '.' and B/Z/U/J/O
  // ---------------------------------------------------------------------------
  {
    // 2a. Stockholm '.' insertion-gap marker in query row and homolog row.
    const std::string seq = "MKKVLLVA";
    const std::string dotPaired = ">q\nMKKV.LLVA\n>h1\nAKKV.LLVA\n";
    assert(a3mQueryMatches(dotPaired, seq, false));
    assert(pxPairedFits(seq, dotPaired));
    {
      Batch b = makeProteinBatch(seq, 1);
      const bool ok = applyProtenixMsa(b, {{seq, "protein", dotPaired, ""}}, true);
      assert(ok);
      // Single protein Nucleo merges paired after unpaired -> query (paired) + query (unpaired) + homolog AKKVLLVA.
      assert(b.sequences == 3);
      assert(b.msa[2 * b.tokens + 0] == 0);
    }

    // 2b. Protein ambiguity normalization (B->D, Z->E, U->C, J/O->X) in both directions.
    const std::string canonSeq = "ACDEFXXA";
    const std::string ambigPaired = ">q\nAUBZFJOA\n>h1\nWUBZFJOA\n";
    assert(a3mQueryMatches(ambigPaired, canonSeq, false));
    assert(pxPairedFits(canonSeq, ambigPaired));
    {
      Batch b = makeProteinBatch(canonSeq, 1);
      const bool ok = applyProtenixMsa(b, {{canonSeq, "protein", ambigPaired, ""}}, true);
      assert(ok);
      assert(b.sequences == 3);
      assert(b.msa[2 * b.tokens + 0] == 17);  // W = 17
    }

    const std::string ambigQuery = "AUBZFJOA";
    const std::string canonPaired = ">q\nACDEFXXA\n>h1\nWCDEFXXA\n";
    assert(a3mQueryMatches(canonPaired, ambigQuery, false));
    assert(pxPairedFits(ambigQuery, canonPaired));

    // 2c. Negative controls: misfit query, ragged row, gapped query, and empty A3M remain rejected.
    assert(!pxPairedFits(seq, ">q\nACDEFGHI\n>h1\nWCDEFGHI\n"));
    assert(!pxPairedFits(seq, ">q\n" + seq + "\n>bad\nMKKVLLV\n"));
    assert(!pxPairedFits(seq, ">q\nMKKV-LVA\n>h1\nAKKVLLVA\n"));
    assert(!pxPairedFits(seq, ""));
  }

  // ---------------------------------------------------------------------------
  // 3. Empty --a3m guards in af3_export.h
  // ---------------------------------------------------------------------------
  {
    const fs::path dir = fs::temp_directory_path() / ("nucleo_msa_guards_" + std::to_string(getpid()));
    fs::remove_all(dir);
    assert(fs::create_directory(dir));
    struct Cleanup { fs::path d; ~Cleanup() { std::error_code ec; fs::remove_all(d, ec); } } cleanup{dir};

    auto writeFile = [&](const std::string& name, const std::string& text) {
      const fs::path p = dir / name;
      std::ofstream f(p, std::ios::binary);
      f << text;
      assert(f.good());
      return p.string();
    };

    const std::string emptyFile = writeFile("empty.a3m", "");
    const std::string wsFile = writeFile("ws.a3m", "  \n\t\n");
    const std::string misfitFile = writeFile("misfit.a3m", ">q\nWRONGSEQ\n>h1\nWRONGSEW\n");
    const std::string protFile = writeFile("prot.a3m", ">q\nMKKVLLVA\n>h1\nAKKVLLVA\n");

    // 3a. Non-Nucleo non-protein coversAllChains with empty --a3m must refuse with "A3M contains no sequences".
    for (const char* fam : {"protenix2", "alphafold3", "boltz2"}) {
      expectThrows({"out", "--no-weights", std::string("--family=") + fam,
                    "--sequence=GGCGUACU", "--kinds=rna", "--a3m=" + emptyFile},
                   "A3M contains no sequences");
      expectThrows({"out", "--no-weights", std::string("--family=") + fam,
                    "--sequence=GGCGUACU", "--kinds=rna", "--a3m=" + wsFile},
                   "A3M contains no sequences");
      expectThrows({"out", "--no-weights", std::string("--family=") + fam,
                    "--sequence=MKKVLLVA:GGCGUACU", "--kinds=protein,rna",
                    "--a3m=" + emptyFile + "," + emptyFile},
                   "A3M contains no sequences");
      expectThrows({"out", "--no-weights", std::string("--family=") + fam,
                    "--sequence=GGCGUACU:GGCGUACU", "--kinds=rna,rna",
                    "--a3m=" + emptyFile + "," + emptyFile},
                   "A3M contains no sequences");
    }

    // 3b. Nucleo 2+-protein with empty --a3m and misfit --paired-a3m skips colabFoldChains("") and succeeds cleanly.
    {
      const std::vector<std::string> prots = {"MKKVLLVA", "ACDEFGHI"};
      assert(colabFoldChains("", prots) == prots);

      for (const std::string& ef : {emptyFile, wsFile}) {
        const auto het = exportAf3(Args({"out", "--no-weights", "--family=nucleo1",
                                         "--sequence=MKKVLLVA:ACDEFGHI",
                                         "--a3m=" + ef, "--paired-a3m=" + misfitFile}));
        assert(std::stoi(findField(het.entries, "batch.sequences").value) == 1);

        const auto hom = exportAf3(Args({"out", "--no-weights", "--family=nucleo1",
                                         "--sequence=MKKVLLVA:MKKVLLVA",
                                         "--a3m=" + ef, "--paired-a3m=" + misfitFile}));
        assert(std::stoi(findField(hom.entries, "batch.sequences").value) == 2);
      }
    }

    // 3c. Positive controls: existing Nucleo, mixed single-empty, valid+empty per-chain, and Helico refusals stay intact.
    {
      const auto nucRna = exportAf3(Args({"out", "--no-weights", "--family=nucleo1",
                                          "--sequence=GGCGUACU", "--kinds=rna", "--a3m=" + emptyFile}));
      assert(std::stoi(findField(nucRna.entries, "batch.sequences").value) == 2);

      for (const char* fam : {"alphafold3", "protenix2"}) {
        const auto mixedSingle = exportAf3(Args({"out", "--no-weights", std::string("--family=") + fam,
                                                 "--sequence=MKKVLLVA:GGCGUACU", "--kinds=protein,rna",
                                                 "--a3m=" + emptyFile}));
        assert(std::stoi(findField(mixedSingle.entries, "batch.sequences").value) >= 1);
      }

      const auto mixedValid = exportAf3(Args({"out", "--no-weights", "--family=protenix2",
                                              "--sequence=MKKVLLVA:GGCGUACU", "--kinds=protein,rna",
                                              "--a3m=" + protFile + "," + emptyFile}));
      assert(std::stoi(findField(mixedValid.entries, "batch.sequences").value) == 3);

      expectThrows({"out", "--no-weights", "--family=helico",
                    "--sequence=GGCGUACU", "--kinds=rna", "--paired-a3m=" + emptyFile},
                   "reads no alignment");
    }
  }

  std::cout << "nucleo_msa_guards_test: all cases passed\n";
  return 0;
}
