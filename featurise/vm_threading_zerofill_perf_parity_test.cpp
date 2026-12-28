// Focused 0-ULP / byte-exact parity and edge-case test for PR A:
// - msa.h: af3MsaFromA3m large paired+unpaired sequential 8-thread path & RawByteBuf exact initial reserve
// - species_pairing.h: pairingParallelFor (pool & standalone affinity paths) & RawByteSlab exact initial reserve
// - af2_export.h: Af2RawPass::extraMsa RawWords (both extras > 0 and extras == 0) bit-exact vs makeA3mFeatures
// - af3_extras.h: OpenDDE addStructural OS-zeroed RawWords (both hasBonds=true and hasBonds=false)
// - bioemu2_export.h: tensor moves with --physicality enabled (residue_index retained for physicality::metadata)
#include "chem.h"
#include "af2_export.h"
#include "af3_export.h"
#include "af3_extras.h"
#include "bioemu2_export.h"
#include "species_pairing.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void testExactInitialReserve() {
  lf::detail::RawByteBuf b;
  b.reserve(100000);
  require(b.cap == 100000, "RawByteBuf initial reserve exact (no power-of-2 doubling)");
  b.setSize(100000);
  b.reserve(100001);
  require(b.cap == 200000, "RawByteBuf subsequent growth doubles");

  lf::pairing::detail::RawByteSlab s;
  s.reserve(100000);
  require(s.cap == 100000, "RawByteSlab initial reserve exact (no power-of-2 doubling)");
  s.setSize(100000);
  s.reserve(100001);
  require(s.cap == 200000, "RawByteSlab subsequent growth doubles");
}

void testMsaLargePairedUnpairedAndErrors() {
  auto makeBlock = [](size_t rows, size_t L, char c) {
    static const char AA[] = "ACDEFGHIKLMNPQRSTVWY";
    std::string s;
    s.reserve(rows * (L + 12));
    for (size_t r = 0; r < rows; ++r) {
      s += ">r" + std::to_string(r) + "\n";
      if (r == 0) {
        s.append(L, 'A');
      } else {
        std::string row(L, c);
        row[0] = AA[r % 20];
        row[1] = AA[(r / 20) % 20];
        row[2] = AA[(r / 400) % 20];
        s += row;
      }
      s.push_back('\n');
    }
    return s;
  };
  // Both > 512 KB to exercise the previously-contending paired+unpaired branch.
  lf::Alignment aln;
  aln.blocks = true;
  aln.hasPaired = true;
  aln.hasUnpaired = true;
  aln.paired = makeBlock(2200, 300, 'C');
  aln.unpaired = makeBlock(2200, 300, 'D');
  require(aln.paired.size() > 512 * 1024 && aln.unpaired.size() > 512 * 1024, "blocks > 512KB");
  auto m = lf::af3MsaFromA3m(aln, nullptr, 10000);
  require(m.msa.size() == 4399, "deduped query + paired + unpaired rows");
  require(m.msa[0][3] == 0 && m.msa[1][3] != m.msa[2200][3], "paired and unpaired row contents preserved");

  // Error in paired block throws cleanly.
  lf::Alignment bad = aln;
  bad.paired = ">q\nAAA\n>h1\nAAAA\n";
  bool threw = false;
  try { (void)lf::af3MsaFromA3m(bad, nullptr, 100); } catch (const std::runtime_error&) { threw = true; }
  require(threw, "mismatched paired block throws");
}

void testAf2RawExtraMsaParity() {
  // 1) extras == 0 (single-row A3M: extraMsa must be allocated zeroed and match makeA3mFeatures bit-for-bit).
  {
    std::string single = ">q\nACDEFGHIKLMNPQRSTVWY\n";
    lf::Af2Options o;
    o.recycles = 2;
    o.maxMsa = 16;
    o.maxExtra = 32;
    o.seed = 7;
    auto ref = lf::makeA3mFeatures(single, o);
    auto got = lf::makeA3mFeaturesRaw(single, o);
    require(got.passes.size() == ref.passes.size(), "single-row pass count");
    for (size_t k = 0; k < ref.passes.size(); ++k) {
      require(got.passes[k].extraMsa.size() == ref.passes[k].extraMsa.size(), "single-row extraMsa size");
      const int* gp = got.passes[k].extraMsa.asInt();
      for (size_t i = 0; i < ref.passes[k].extraMsa.size(); ++i) {
        require((float)gp[i] == ref.passes[k].extraMsa[i] && gp[i] == 0, "single-row extraMsa zeroed");
      }
    }
  }
  // 2) extras > 0 (multi-row A3M: extraMsa directly filled and bit-identical to makeA3mFeatures).
  {
    std::string a3m = ">q\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";
    static const char AA[] = "ACDEFGHIKLMNPQRSTVWY";
    for (int r = 1; r < 400; ++r) {
      a3m += ">h" + std::to_string(r) + "\n";
      for (int c = 0; c < 40; ++c) a3m.push_back((r + c) % 9 == 0 ? '-' : AA[(r * 3 + c * 5) % 20]);
      a3m.push_back('\n');
    }
    lf::Af2Options o;
    o.recycles = 2;
    o.maxMsa = 32;
    o.maxExtra = 128;
    o.seed = 19;
    auto ref = lf::makeA3mFeatures(a3m, o);
    auto got = lf::makeA3mFeaturesRaw(a3m, o);
    for (size_t k = 0; k < ref.passes.size(); ++k) {
      require(got.passes[k].extraMsa.size() == ref.passes[k].extraMsa.size(), "multi-row extraMsa size");
      const int* gp = got.passes[k].extraMsa.asInt();
      for (size_t i = 0; i < ref.passes[k].extraMsa.size(); ++i) {
        require((float)gp[i] == ref.passes[k].extraMsa[i], "multi-row extraMsa exact parity");
      }
    }
  }
}

void testOpenDdeZeroedStructuralParity() {
  // Test both small (calloc/scalar) and large (nTok=400 -> n=800, nn=640000 -> 2.56 MB mmap + AVX2 stream path).
  for (int nTok : {40, 400}) {
    for (bool hasBonds : {false, true}) {
      lf::Batch b;
    b.tokens = nTok;
    b.dense = 24;
    b.subsets = (nTok * 24 + 31) / 32;
    b.atomCount = nTok * 5;
    b.aatype.assign(nTok, 0);
    b.residueIndex.resize(nTok);
    b.tokenIndex.resize(nTok);
    b.asymId.assign(nTok, 1);
    b.entityId.assign(nTok, 1);
    b.symId.assign(nTok, 1);
    b.seqMask.assign(nTok, 1.0f);
    b.residueOfToken.resize(nTok);
    b.chainOfResidue.assign(nTok, 0);
    b.chainKinds = {"protein"};
    b.refPos.assign((size_t)nTok * 24 * 3, 0.0f);
    b.refMask.assign((size_t)nTok * 24, 0.0f);
    b.refElement.assign((size_t)nTok * 24, 0);
    b.refCharge.assign((size_t)nTok * 24, 0.0f);
    b.refAtomNameChars.assign((size_t)nTok * 24 * 4, 0);
    b.refSpaceUid.assign((size_t)nTok * 24, 0);
    b.hasBonds = hasBonds;
    if (hasBonds) {
      b.bondMatrix.assign((size_t)nTok * nTok, 0.0f);
      b.bondMatrix[0 * nTok + 0] = 1.0f;  // verifies bm[0] = 0.0f override
      b.bondMatrix[2 * nTok + 5] = 1.0f;
      b.bondMatrix[5 * nTok + 2] = 1.0f;
    }
    static const char* kAtoms[5] = {"N", "CA", "C", "O", "CB"};
    for (int i = 0; i < nTok; ++i) {
      b.residueIndex[i] = i;
      b.tokenIndex[i] = i + 1;
      b.residueOfToken[i] = i;
      for (int a = 0; a < 5; ++a) {
        int idx = i * 24 + a;
        b.refMask[idx] = 1.0f;
        b.refElement[idx] = (a == 0 ? 7 : a == 3 ? 8 : 6);
        b.refPos[idx * 3] = (float)i * 3.8f + (float)a;
        b.refSpaceUid[idx] = i + 1;
        for (int c = 0; kAtoms[a][c] && c < 4; ++c)
          b.refAtomNameChars[idx * 4 + c] = (int)(unsigned char)kAtoms[a][c] - 32;
      }
    }
    lf::Entries e;
    lf::addStructural(e, b);
    auto findEntry = [&](const char* name) -> const lf::Entries::E* {
      for (const auto& it : e.list) if (it.name == name) return &it;
      return nullptr;
    };
    const auto* bm = findEntry("sbatch.bondMatrix");
    const auto* sp = findEntry("structural.sameParent");
    const auto* tw = findEntry("structural.twin");
    const auto* pv = findEntry("structural.prevBackbone");
    const auto* nx = findEntry("structural.nextBackbone");
    const auto* rp = findEntry("structural.rolePairType");
    require(bm && sp && tw && pv && nx && rp, "structural entries emitted");
    const int n = nTok * 2;
    require(bm->size() == (size_t)n * n && sp->size() == (size_t)n * n && rp->size() == (size_t)n * n, "structural matrix sizes");
    const float* bmF = (const float*)bm->data();
    require(bmF[0] == 0.0f, "bondMatrix[0] cleared to 0");
    size_t bmOnes = 0;
    for (size_t i = 0; i < bm->size(); ++i) {
      require(bmF[i] == 0.0f || bmF[i] == 1.0f, "bondMatrix binary");
      if (bmF[i] == 1.0f) ++bmOnes;
    }
    // hasBonds=true: (0,0) had 4 entries minus [0]=0 -> 3, plus (2,5) and (5,2) -> 4+4 = 8 => 11 ones.
    require(bmOnes == (hasBonds ? 11u : 0u), "bondMatrix nonzero count exact");
    const int* spI = (const int*)sp->data();
    const int* twI = (const int*)tw->data();
    const int* pvI = (const int*)pv->data();
    const int* nxI = (const int*)nx->data();
    const int* rpI = (const int*)rp->data();
    size_t spOnes = 0, twOnes = 0, pvOnes = 0, nxOnes = 0;
    for (size_t i = 0; i < sp->size(); ++i) {
      require(spI[i] == 0 || spI[i] == 1, "sameParent binary");
      require(twI[i] == 0 || twI[i] == 1, "twin binary");
      require(pvI[i] == 0 || pvI[i] == 1, "prevBackbone binary");
      require(nxI[i] == 0 || nxI[i] == 1, "nextBackbone binary");
      require(rpI[i] >= 0 && rpI[i] <= 3, "rolePairType in protein {0,1,2,3}");
      spOnes += (size_t)spI[i];
      twOnes += (size_t)twI[i];
      pvOnes += (size_t)pvI[i];
      nxOnes += (size_t)nxI[i];
    }
    require(spOnes == (size_t)nTok * 4, "sameParent nonzero count exact (4 per residue)");
    require(twOnes == (size_t)nTok * 2, "twin nonzero count exact (2 per residue)");
    require(pvOnes == (size_t)(nTok - 1), "prevBackbone nonzero count exact");
    require(nxOnes == (size_t)(nTok - 1), "nextBackbone nonzero count exact");
    }
  }
}

void testSpeciesPairingWithPool() {
  std::vector<std::string> a3ms(2);
  const char* qSeqs[2] = {"ACDEFGHIKLMNPQRSTVWY", "MNPQRSTVWYACDEFGHIKL"};
  for (int c = 0; c < 2; ++c) {
    a3ms[c] = std::string(">query\n") + qSeqs[c] + "\n";
    // >131 KB total across 2 chains so Step 1 flattened record-parallel chunking also runs.
    for (int r = 1; r <= 1200; ++r) {
      a3ms[c] += ">UniRef100_A" + std::to_string(r) + " TaxID=" + std::to_string(1000 + (r % 50)) +
                 " RepID=P" + std::to_string(r) + "_SP" + std::to_string(r % 50) + "\n";
      std::string seq = qSeqs[c];
      seq[r % 20] = (char)('A' + ((r + c) % 20));
      a3ms[c] += seq + "\n";
    }
  }
  require(a3ms[0].size() + a3ms[1].size() >= 131072, "species_pairing input >= 131KB (Step 1 parallel)");
  auto p1 = lf::pairing::pairBySpecies(a3ms, "species");
  auto p2 = lf::pairing::pairBySpecies(a3ms, "species");
  require(p1.pairs > 0 && p1.pairs == p2.pairs && p1.paired == p2.paired && p1.unpaired == p2.unpaired,
          "species_pairing deterministic via parallelFor pool");

  // Nested parallelFor -> pairingParallelFor verifies busy_ fallback drains all chunks cleanly.
  std::atomic<size_t> nestedSum{0};
  lf::detail::parallelFor(4, 1, [&](size_t lo, size_t hi, size_t) {
    for (size_t k = lo; k < hi; ++k) {
      lf::pairing::detail::pairingParallelFor(100, 7, [&](size_t a, size_t b) {
        for (size_t i = a; i < b; ++i) nestedSum.fetch_add(i + 1, std::memory_order_relaxed);
      });
    }
  });
  require(nestedSum.load() == 4u * 5050u, "nested pairingParallelFor busy_ fallback exact");

  // Exception propagation through pairingParallelFor (independent of chunk partitioning / CPU count).
  bool caught = false;
  try {
    lf::pairing::detail::pairingParallelFor(64, 4, [&](size_t a, size_t b) {
      if (a <= 28 && 28 < b) throw std::runtime_error("pairing_err_sentinel");
    });
  } catch (const std::runtime_error& e) {
    caught = std::string(e.what()) == "pairing_err_sentinel";
  }
  require(caught, "pairingParallelFor propagates worker exception");
}

void testBioemu2PhysicalityMoveSafety() {
  const std::string jobPath = "/tmp/lf_pra_bioemu2_job_" + std::to_string((long)::getpid()) + ".json";
  struct UnlinkGuard { std::string p; ~UnlinkGuard() { std::remove(p.c_str()); } } guard{jobPath};
  lf::input::write(jobPath, R"({"name":"t","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
  lf::Args args({"--job=" + jobPath, "--physicality", "/tmp/lf_pra_bioemu2.bin"});
  auto out = lf::exportBioemu2(args);
  require(out.confidence.find("\"physicality\"") != std::string::npos, "bioemu2 --physicality metadata emitted");
  require(!out.entries.list.empty(), "bioemu2 entries emitted");
}

}  // namespace

int main() {
  testExactInitialReserve();
  testMsaLargePairedUnpairedAndErrors();
  testAf2RawExtraMsaParity();
  testOpenDdeZeroedStructuralParity();
  testSpeciesPairingWithPool();
  testBioemu2PhysicalityMoveSafety();
  std::printf("vm_threading_zerofill_perf_parity_test: ok\n");
  return 0;
}
