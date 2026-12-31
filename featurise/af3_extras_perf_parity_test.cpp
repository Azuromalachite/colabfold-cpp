// Standalone bit-exact parity, edge-case, error-path, and paired ABBA benchmark test for featurise/af3_extras.h.
// Compile & run:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -pthread -I. -Ifeaturise \
//     featurise/af3_extras_perf_parity_test.cpp -o /tmp/af3_extras_test && /tmp/af3_extras_test
#include "af3_extras.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Hasher {
  uint64_t h = 0xcbf29ce484222325ULL;
  void bytes(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ULL; }
  }
  template <class T> void pod(const T& v) { bytes(&v, sizeof(v)); }
  void str(const std::string& s) { pod(s.size()); bytes(s.data(), s.size()); }
  void vec(const std::vector<int>& v) { pod(v.size()); if (!v.empty()) bytes(v.data(), v.size() * sizeof(int)); }
  void entries(const lf::Entries& e) {
    pod(e.list.size());
    for (const auto& x : e.list) {
      pod(x.kind);
      str(x.name);
      str(x.value);
      const size_t n = x.size();
      pod(n);
      if (n == 0) continue;
      if (x.isZero()) {
        uint8_t z = 0xAA;
        pod(z);
      } else {
        const void* d = x.data();
        assert(d != nullptr);
        bytes(d, x.bytes());
      }
    }
  }
};

template <class Fn>
void expectThrows(Fn&& fn, const char* needle, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (needle[0] != '\0' && std::string(e.what()).find(needle) == std::string::npos) {
      std::fprintf(stderr, "FAIL %s: expected '%s', got '%s'\n", label, needle, e.what());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL %s: did not throw\n", label);
  std::exit(1);
}

void setAtomName(lf::Batch& b, int tok, int slot, const char* name) {
  const size_t idx = (size_t)tok * (size_t)b.dense + (size_t)slot;
  b.refMask[idx] = 1.f;
  for (int c = 0; c < 4 && name[c] != '\0'; ++c)
    b.refAtomNameChars[idx * 4 + (size_t)c] = (int)(unsigned char)name[c] - 32;
}

lf::Batch makeSynthBatch(int nRes, int nChains, bool withBonds, uint32_t seed) {
  static const char* kProtAtoms[] = {"N", "CA", "C", "O", "CB", "CG", "CD", "NZ"};
  static const char* kDnaAtoms[] = {"P", "OP1", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C1'", "N9", "C4", "C8"};
  static const char* kRnaAtoms[] = {"P", "OP1", "O5'", "C5'", "C4'", "C1'", "O2'", "N1", "C2", "C6"};
  static const char* kLigAtoms[] = {"C1", "C2", "N1", "O1"};
  std::mt19937 rng(seed);
  lf::Batch b;
  b.dense = 12;
  b.tokens = nRes;
  b.chainKinds.resize((size_t)nChains);
  for (int c = 0; c < nChains; ++c) {
    if (c % 4 == 2) b.chainKinds[(size_t)c] = "dna";
    else if (c % 4 == 3) b.chainKinds[(size_t)c] = "rna";
    else b.chainKinds[(size_t)c] = "protein";
  }
  const int perChain = std::max(1, nRes / nChains);
  b.aatype.assign((size_t)nRes, 0);
  b.residueIndex.assign((size_t)nRes, 0);
  b.tokenIndex.assign((size_t)nRes, 0);
  b.asymId.assign((size_t)nRes, 0);
  b.entityId.assign((size_t)nRes, 0);
  b.symId.assign((size_t)nRes, 0);
  b.seqMask.assign((size_t)nRes, 1.f);
  b.isDna.assign((size_t)nRes, 0);
  b.isRna.assign((size_t)nRes, 0);
  b.isLigand.assign((size_t)nRes, 0);
  b.residueOfToken.assign((size_t)nRes, 0);
  b.chainOfResidue.assign((size_t)nRes, 0);
  b.cyclicPeriod.assign((size_t)nRes, 0);
  const size_t nAtoms = (size_t)nRes * (size_t)b.dense;
  b.refPos.assign(nAtoms * 3, 0.f);
  b.refMask.assign(nAtoms, 0.f);
  b.refElement.assign(nAtoms, 6);
  b.refCharge.assign(nAtoms, 0.f);
  b.refAtomNameChars.assign(nAtoms * 4, 0);
  b.refSpaceUid.assign(nAtoms, 1);

  for (int t = 0; t < nRes; ++t) {
    const int ch = std::min(nChains - 1, t / perChain);
    const int pos = t - ch * perChain;
    b.tokenIndex[(size_t)t] = t + 1;
    b.residueIndex[(size_t)t] = pos + 1;
    b.asymId[(size_t)t] = ch + 1;
    b.entityId[(size_t)t] = ch + 1;
    b.symId[(size_t)t] = 1;
    b.chainOfResidue[(size_t)t] = ch;
    const bool makeLig = (t % 37 == 36);
    if (makeLig) {
      b.residueOfToken[(size_t)t] = -1;
      b.isLigand[(size_t)t] = 1;
      b.aatype[(size_t)t] = 20;
      for (int s = 0; s < 4; ++s) setAtomName(b, t, s, kLigAtoms[s]);
    } else {
      b.residueOfToken[(size_t)t] = t;
      const auto& kind = b.chainKinds[(size_t)ch];
      if (kind == "protein") {
        b.aatype[(size_t)t] = (int)(rng() % 21);
        const int na = (t % 19 == 0) ? 5 : 8;
        for (int s = 0; s < na; ++s) setAtomName(b, t, s, kProtAtoms[s]);
        if (t % 23 == 0) b.cyclicPeriod[(size_t)t] = 12;
      } else if (kind == "dna") {
        b.isDna[(size_t)t] = 1;
        b.aatype[(size_t)t] = 22 + (int)(rng() % 4);
        for (int s = 0; s < 12; ++s) setAtomName(b, t, s, kDnaAtoms[s]);
      } else {
        b.isRna[(size_t)t] = 1;
        b.aatype[(size_t)t] = 26 + (int)(rng() % 5);
        for (int s = 0; s < 10; ++s) setAtomName(b, t, s, kRnaAtoms[s]);
      }
    }
    for (int s = 0; s < b.dense; ++s) {
      const size_t a = (size_t)t * (size_t)b.dense + (size_t)s;
      b.refPos[a * 3 + 0] = (float)(rng() % 1000) * 0.01f - 5.f;
      b.refPos[a * 3 + 1] = (float)(rng() % 1000) * 0.01f - 5.f;
      b.refPos[a * 3 + 2] = (float)(rng() % 1000) * 0.01f - 5.f;
      b.refElement[a] = 6 + (int)(rng() % 3);
      b.refCharge[a] = (float)((int)(rng() % 3) - 1);
      b.refSpaceUid[a] = ch + 1;
    }
  }
  if (withBonds && nRes > 0) {
    b.hasBonds = true;
    b.bondMatrix.assign((size_t)nRes * (size_t)nRes, 0.f);
    for (int t = 0; t < nRes; ++t) {
      if (t + 1 < nRes && b.asymId[(size_t)t] == b.asymId[(size_t)(t + 1)]) {
        b.bondMatrix[(size_t)t * (size_t)nRes + (size_t)(t + 1)] = 1.f;
        b.bondMatrix[(size_t)(t + 1) * (size_t)nRes + (size_t)t] = 1.f;
      }
      // Exercise -0.0f (must compare equal to 0.0f).
      if (t + 3 < nRes) b.bondMatrix[(size_t)t * (size_t)nRes + (size_t)(t + 3)] = -0.0f;
      // Sparse cross-links
      if (t % 29 == 0 && t + 11 < nRes) {
        b.bondMatrix[(size_t)t * (size_t)nRes + (size_t)(t + 11)] = 1.f;
        b.bondMatrix[(size_t)(t + 11) * (size_t)nRes + (size_t)t] = 1.f;
      }
    }
    // Hub residue with >8 bonds to exercise inline-buffer spill path
    const int hub = nRes / 2;
    for (int k = 1; k <= 12; ++k) {
      const int j = (hub + k * 7) % nRes;
      if (j != hub) {
        b.bondMatrix[(size_t)hub * (size_t)nRes + (size_t)j] = 1.f;
        b.bondMatrix[(size_t)j * (size_t)nRes + (size_t)hub] = 1.f;
      }
    }
  }
  return b;
}

void addSynthChiral(lf::Batch& b, int nChiral, uint32_t seed) {
  std::mt19937 rng(seed);
  const int nAtoms = b.tokens * b.dense;
  b.chiralKeys.clear();
  b.chiralKeys.reserve((size_t)nChiral * 4);
  for (int c = 0; c < nChiral; ++c) {
    const int i0 = (int)(rng() % (uint32_t)nAtoms);
    const int i1 = (int)(rng() % (uint32_t)nAtoms);
    const int i2 = (int)(rng() % (uint32_t)nAtoms);
    const int i3 = (c % 17 == 0) ? i0 : (int)(rng() % (uint32_t)nAtoms);  // include zero-volume coplanar case
    b.chiralKeys.push_back(i0);
    b.chiralKeys.push_back(i1);
    b.chiralKeys.push_back(i2);
    b.chiralKeys.push_back(i3);
  }
  // Trailing incomplete key (<4) must be ignored
  b.chiralKeys.push_back(0);
  b.chiralKeys.push_back(1);
}

void runParity(std::ostream& out) {
  // 1. esmId valid + invalid error paths
  {
    const std::string valid = "LAGVSERTIDPKQNFYMHWCX";
    uint64_t h = 0;
    for (size_t i = 0; i < valid.size(); ++i) {
      const int id = lf::esmId(valid[i]);
      assert(id == 4 + (int)i);
      h = h * 31 + (uint64_t)id;
    }
    expectThrows([] { (void)lf::esmId('Z'); }, "Invalid ESM letter", "esmId_Z");
    expectThrows([] { (void)lf::esmId('\0'); }, "Invalid ESM letter", "esmId_nul");
    expectThrows([] { (void)lf::esmId((char)0x80); }, "Invalid ESM letter", "esmId_neg");
    expectThrows([] { (void)lf::esmId((char)0xFF); }, "Invalid ESM letter", "esmId_ff");
    out << "esmId " << std::hex << h << std::dec << "\n";
  }

  // 2. af3ContactClasses (normal + empty + modified base typed UNK)
  {
    lf::Batch b = makeSynthBatch(120, 4, false, 101);
    b.aatype[5] = 20; b.isRna[5] = 1;  // modified base typed UNK
    lf::LigandSpan ls1; ls1.from = 100; ls1.count = 10; b.ligandSpans.push_back(ls1);
    lf::LigandSpan ls2; ls2.from = 118; ls2.count = 5; b.ligandSpans.push_back(ls2);  // past end clamp
    Hasher h;
    h.vec(lf::af3ContactClasses(b));
    lf::Batch empty;
    empty.tokens = 0;
    assert(lf::af3ContactClasses(empty).empty());
    out << "contact_classes " << std::hex << h.h << std::dec << "\n";
  }

  // 3. addEsm2Inputs (multi-chain, PTMs, duplicate last-wins, untabulated HY3, proteinContext, error)
  {
    lf::Batch b = makeSynthBatch(180, 5, false, 202);
    lf::FeaturiseOptions o;
    lf::FeaturiseOptions::Mod m1; m1.chain = 0; m1.position = 3; m1.component.code = "SEP";
    lf::FeaturiseOptions::Mod m2; m2.chain = 0; m2.position = 3; m2.component.code = "MSE";  // overwrite last-wins
    lf::FeaturiseOptions::Mod m3; m3.chain = 1; m3.position = 5; m3.component.code = "HY3";  // untabulated -> X
    lf::FeaturiseOptions::Mod m4; m4.chain = 4; m4.position = 1; m4.component.code = "PTR";
    lf::FeaturiseOptions::Mod m5; m5.chain = 0; m5.position = 9999; m5.component.code = "TPO";  // out of range ignored
    o.modifications = {m1, m2, m3, m4, m5};

    lf::Expanded req;
    lf::ProteinContext ctx;
    // Chain 1 has 36 residues (180/5=36); place them into a longer 42-residue full context
    ctx.residues.assign(42, "ALA");
    ctx.residues[0] = "MET"; ctx.residues[2] = "SEP"; ctx.residues[41] = "ZZZ";
    for (int i = 0; i < 36; ++i) ctx.indices.push_back(i + 2);
    req.proteinContexts[1] = ctx;

    lf::Entries e;
    lf::addEsm2Inputs(e, b, o, req);
    Hasher h; h.entries(e);
    out << "esm2_inputs " << std::hex << h.h << std::dec << "\n";

    // Non-contiguous residue IDs (gap inside chain 0)
    lf::Batch bg = makeSynthBatch(12, 1, false, 203);
    bg.chainKinds = {"protein"};
    bg.chainOfResidue.assign(20, 1);  // other chain
    for (int i = 0; i < 6; ++i) bg.chainOfResidue[(size_t)i] = 0;
    for (int i = 10; i < 16; ++i) bg.chainOfResidue[(size_t)i] = 0;
    lf::FeaturiseOptions og;
    lf::FeaturiseOptions::Mod mg1; mg1.chain = 0; mg1.position = 11; mg1.component.code = "TPO";
    lf::FeaturiseOptions::Mod mg2; mg2.chain = 0; mg2.position = 8; mg2.component.code = "MSE";  // lands in gap -> ignored
    og.modifications = {mg1, mg2};
    lf::Entries eg;
    lf::addEsm2Inputs(eg, bg, og, lf::Expanded{});
    Hasher hg; hg.entries(eg);
    out << "esm2_gapped " << std::hex << hg.h << std::dec << "\n";

    // Mismatched proteinContext throws
    lf::Expanded badReq;
    badReq.proteinContexts[0] = lf::ProteinContext{};
    badReq.proteinContexts[0].indices = {0};
    expectThrows([&] { lf::Entries ex; lf::addEsm2Inputs(ex, b, o, badReq); },
                 "proteinContext does not match protein rows", "esm2_bad_ctx");
  }

  // 4. addChiralCentres (realistic + zero-volume + empty + trailing incomplete)
  {
    lf::Batch b = makeSynthBatch(80, 2, false, 303);
    addSynthChiral(b, 500, 304);
    lf::Entries e;
    lf::addChiralCentres(e, b);
    Hasher h; h.entries(e);
    out << "chiral_500 " << std::hex << h.h << std::dec << "\n";

    lf::Batch be = makeSynthBatch(4, 1, false, 305);
    lf::Entries ee;
    lf::addChiralCentres(ee, be);
    Hasher he; he.entries(ee);
    out << "chiral_empty " << std::hex << he.h << std::dec << "\n";
  }

  // 5. addStructural (noBonds + hasBonds + -0.0f + hub>8 + cyclicPeriod + ligand + empty)
  {
    lf::Batch bn = makeSynthBatch(96, 4, false, 404);
    lf::Entries en;
    lf::addStructural(en, bn);
    Hasher hn; hn.entries(en);
    out << "structural_nobonds " << std::hex << hn.h << std::dec << "\n";

    lf::Batch bb = makeSynthBatch(96, 4, true, 405);
    lf::Entries eb;
    lf::addStructural(eb, bb);
    Hasher hb; hb.entries(eb);
    out << "structural_bonds " << std::hex << hb.h << std::dec << "\n";

    // Tiny batch without cyclicPeriod
    lf::Batch bs = makeSynthBatch(8, 2, true, 406);
    bs.cyclicPeriod.clear();
    lf::Entries es;
    lf::addStructural(es, bs);
    Hasher hs; hs.entries(es);
    out << "structural_nocyclic " << std::hex << hs.h << std::dec << "\n";
  }
}

void runBench() {
  auto bench = [](const char* label, int iters, auto fn) {
    uint64_t hash = 0;
    for (int w = 0; w < 2; ++w) {
      uint64_t x = fn();
      if (w == 0) hash = x;
    }
    std::vector<double> ts;
    ts.reserve((size_t)iters);
    for (int it = 0; it < iters; ++it) {
      auto t0 = Clock::now();
      uint64_t x = fn();
      ts.push_back(msSince(t0));
      (void)x;
    }
    std::sort(ts.begin(), ts.end());
    std::printf("%-36s med=%7.3f ms  best=%7.3f ms  hash=%016llx\n",
                label, ts[ts.size() / 2], ts[0], (unsigned long long)hash);
  };

  // 1. addEsm2Inputs (6 chains x 600 res = 3600 res, 200 PTMs)
  {
    lf::Batch b = makeSynthBatch(3600, 6, false, 901);
    b.chainKinds.assign(6, "protein");
    lf::FeaturiseOptions o;
    std::mt19937 rng(902);
    for (int i = 0; i < 200; ++i) {
      lf::FeaturiseOptions::Mod m;
      m.chain = (int)(rng() % 6);
      m.position = 1 + (int)(rng() % 600);
      m.component.code = (i % 3 == 0) ? "SEP" : (i % 3 == 1) ? "MSE" : "HY3";
      o.modifications.push_back(m);
    }
    lf::Expanded req;
    bench("addEsm2Inputs (3600r, 6c, 200 PTM)", 11, [&] {
      lf::Entries e;
      lf::addEsm2Inputs(e, b, o, req);
      return (uint64_t)e.list[0].size() ^ ((uint64_t)e.list[2].asInt()[17] << 16);
    });
  }

  // 2. addChiralCentres (20,000 stereocentres)
  {
    lf::Batch b = makeSynthBatch(400, 2, false, 903);
    addSynthChiral(b, 20000, 904);
    bench("addChiralCentres (20k centres)", 11, [&] {
      lf::Entries e;
      lf::addChiralCentres(e, b);
      uint32_t u = 0;
      std::memcpy(&u, e.list[1].asFloat() + 123, 4);
      return (uint64_t)u ^ ((uint64_t)e.list[0].size() << 32);
    });
  }

  // 3. addStructural (noBonds, 800 residues -> ~1600 structural tokens)
  {
    lf::Batch b = makeSynthBatch(800, 4, false, 905);
    bench("addStructural (800r, noBonds)", 11, [&] {
      lf::Entries e;
      lf::addStructural(e, b);
      return (uint64_t)e.list.back().size() ^ (uint64_t)e.list.back().asInt()[12345];
    });
  }

  // 4. addStructural (hasBonds, 800 residues -> ~1600 structural tokens)
  {
    lf::Batch b = makeSynthBatch(800, 4, true, 906);
    bench("addStructural (800r, hasBonds)", 11, [&] {
      lf::Entries e;
      lf::addStructural(e, b);
      return (uint64_t)e.list.back().size() ^ (uint64_t)e.list.back().asInt()[12345];
    });
  }

  // 5. af3ContactClasses (4000 tokens)
  {
    lf::Batch b = makeSynthBatch(4000, 4, false, 907);
    lf::LigandSpan ls; ls.from = 3500; ls.count = 200; b.ligandSpans.push_back(ls);
    bench("af3ContactClasses (4000t)", 11, [&] {
      auto c = lf::af3ContactClasses(b);
      return (uint64_t)c.size() ^ (uint64_t)c[3505];
    });
  }
}

// Golden FNV-1a digests of the featurised Entries for every parity case above.
// runParity() only prints these; without this table a changed featuriser output
// changes the printed digest and the test still passes.
//
// These hold for the documented compile command, whose -ffp-contract=off is
// load-bearing: makeSynthBatch builds refPos as `(float)(rng() % 1000) * 0.01f
// - 5.f`, which contracts to an FMA when the flag is omitted and moves all
// three structural_* digests. A structural_* mismatch is therefore a build-flag
// check first. The digests are otherwise target-independent (ints, strings,
// memcpy'd floats, and chiral angles quantised to the sign of a double
// determinant) and were verified identical on arm64 and x86_64.
//
// To regenerate after an intended featuriser change, run --dump=<file>: the dump
// is written before the check below reports the mismatch. Review that diff and
// paste the new digests here deliberately.
const std::pair<const char*, const char*> kGoldenParity[] = {
    {"esmId", "1b78f21da006084e"},
    {"contact_classes", "f4682a2a9d72b9bd"},
    {"esm2_inputs", "adf6492d62d470b4"},
    {"esm2_gapped", "ad6c096d96863d5c"},
    {"chiral_500", "5a510253e24d1762"},
    {"chiral_empty", "1fe48383094dce12"},
    {"structural_nobonds", "b7b8e421266d9184"},
    {"structural_bonds", "b2bfe21cb402b5f1"},
    {"structural_nocyclic", "e77aaf48776a62ea"},
};

// Every golden line must be present with its exact digest, and no parity line may
// be missing or unexpected: a renamed or dropped case must fail, not pass quietly.
int checkGoldenParity(const std::string& text) {
  std::map<std::string, std::string> got;
  std::istringstream in(text);
  std::string name, digest;
  while (in >> name >> digest) got[name] = digest;
  int bad = 0;
  for (const auto& [label, want] : kGoldenParity) {
    auto it = got.find(label);
    if (it == got.end()) {
      std::fprintf(stderr, "FAIL parity: no digest emitted for %s\n", label);
      ++bad;
      continue;
    }
    if (it->second != want) {
      std::fprintf(stderr, "FAIL parity: %s digest %s, expected %s\n",
                   label, it->second.c_str(), want);
      ++bad;
    }
    got.erase(it);
  }
  for (const auto& [label, digest] : got) {
    std::fprintf(stderr, "FAIL parity: unexpected digest line %s %s\n", label.c_str(), digest.c_str());
    ++bad;
  }
  return bad;
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  std::string dumpPath;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bench") bench = true;
    else if (a.rfind("--dump=", 0) == 0) dumpPath = a.substr(7);
  }
  {
    std::ostringstream oss;
    runParity(oss);
    if (!dumpPath.empty()) {
      std::ofstream out(dumpPath, std::ios::binary);
      out << oss.str();
      if (!out) { std::fprintf(stderr, "Failed writing %s\n", dumpPath.c_str()); return 1; }
    } else {
      std::printf("%s", oss.str().c_str());
    }
    if (const int bad = checkGoldenParity(oss.str())) {
      std::fprintf(stderr, "af3_extras_perf_parity_test: %d parity digest mismatch(es)\n", bad);
      return 1;
    }
  }
  if (bench) {
    std::printf("\n=== BENCHMARKS (med of 11 after 2 warmups) ===\n");
    runBench();
  }
  std::printf("af3_extras_perf_parity_test: OK\n");
  return 0;
}
