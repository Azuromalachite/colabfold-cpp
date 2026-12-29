#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise/featurise.h"
#include "featurise/protenix_pool.h"

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Hasher {
  uint64_t h = 14695981039346656037ULL;
  void bytes(const void* p, size_t n) {
    const auto* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  }
  void str(const std::string& s) {
    uint64_t n = s.size();
    bytes(&n, sizeof n);
    if (n) bytes(s.data(), n);
  }
  template <class T>
  void vec(const std::vector<T>& v) {
    uint64_t n = v.size();
    bytes(&n, sizeof n);
    if (!v.empty()) bytes(v.data(), v.size() * sizeof(T));
  }
  void batchMsa(const lf::Batch& b) {
    bytes(&b.sequences, sizeof b.sequences);
    bytes(&b.pairedRows, sizeof b.pairedRows);
    vec(b.msa);
    vec(b.msaMask);
    vec(b.deletionMatrix);
    vec(b.profile);
    vec(b.deletionMean);
  }
};

std::string makeSeq(int L, uint32_t seed, const char* alpha = "ACDEFGHIKLMNPQRSTVWY") {
  const size_t n = std::strlen(alpha);
  std::mt19937 rng(seed);
  std::string s((size_t)L, alpha[0]);
  for (int i = 0; i < L; ++i) s[i] = alpha[rng() % n];
  return s;
}

std::string makeA3m(const std::string& query, int depth, uint32_t seed, bool rna = false,
                    bool withNoise = false, bool wrap = false) {
  const char* AA = rna ? "AGCU-" : "ACDEFGHIKLMNPQRSTVWY-";
  const size_t nAlpha = std::strlen(AA);
  const char* nl = withNoise ? "\r\n" : "\n";
  std::mt19937 rng(seed);
  std::string out;
  out.reserve((size_t)depth * (query.size() + 48));
  if (withNoise) out += std::string("# comment") + nl + nl;
  out += ">query" + std::string(nl);
  if (wrap && query.size() > 6) {
    size_t mid = query.size() / 2;
    out += "  " + query.substr(0, mid) + nl + query.substr(mid) + " \t" + nl;
  } else {
    out += query + nl;
  }
  const int L = (int)query.size();
  for (int r = 1; r < depth; ++r) {
    out += ">seq_" + std::to_string(r) + nl;
    std::string row;
    row.reserve((size_t)L + 24);
    if (r % 19 == 0) {
      row.assign((size_t)L, '-');
    } else if (r > 5 && r % 7 == 0) {
      row = query;
      if (L > 0) row[(size_t)(r % L)] = '-';
      if (withNoise && L > 1) row.insert(row.begin() + 1, 'a');
    } else {
      for (int c = 0; c < L; ++c) {
        if ((rng() & 31) == 0) { row += "ac"; }
        if (withNoise && !rna && (rng() & 127) == 0) {
          static const char AMB[] = "BZUJO";
          row += AMB[rng() % 5];
        } else if (withNoise && (rng() & 255) == 0) {
          row += ".*";
        } else if ((rng() & 3) == 0) {
          row += AA[rng() % nAlpha];
        } else {
          row += query[c];
        }
      }
      if (withNoise && (r % 5 == 0)) row += "xyz";
    }
    if (wrap && row.size() > 8 && (r % 3 == 0)) {
      size_t mid = row.size() / 2;
      out += row.substr(0, mid) + nl + "\t" + row.substr(mid) + nl;
    } else {
      out += row + nl;
    }
  }
  return out;
}

lf::Batch makeBatch(const std::vector<lf::PxChain>& chains, bool sparse = false) {
  lf::Batch b;
  for (int c = 0; c < (int)chains.size(); ++c) {
    const auto& ch = chains[c];
    if (ch.kind == "ligand") {
      for (int k = 0; k < 3; ++k) {
        b.asymId.push_back(c + 1);
        b.residueIndex.push_back(k + 1);
        b.residueOfToken.push_back(-1);
        b.isDna.push_back(0);
        b.seqMask.push_back(1.0f);
        b.msa.push_back(20);
      }
      continue;
    }
    const int L = (int)ch.sequence.size();
    for (int k = 0; k < L; ++k) {
      b.asymId.push_back(c + 1);
      b.residueIndex.push_back(k + 1);
      b.residueOfToken.push_back((sparse && k % 11 == 3) ? -1 : k);
      b.isDna.push_back(ch.kind == "dna" ? 1 : 0);
      b.seqMask.push_back((sparse && k % 13 == 5) ? 0.0f : 1.0f);
      int code = lf::pxToAf3(lf::pxCode(ch.sequence[k], ch.kind));
      b.msa.push_back((int8_t)(code >= 0 ? code : 20));
    }
  }
  b.tokens = (int)b.asymId.size();
  b.sequences = 1;
  b.deletionMatrix.assign((size_t)b.tokens, 0);
  b.msaMask.assign((size_t)b.tokens, 1);
  b.profile.assign((size_t)b.tokens * lf::RESTYPES, 0.0f);
  b.deletionMean.assign((size_t)b.tokens, 0.0f);
  return b;
}

void runParitySuite(std::ostream& fp) {
  // 1. Helper APIs
  {
    const std::string raw = " # comment\r\n>h1 \t\r\n  ACde\r\nFG  \r\n>h2\nACFG\n>h3\nACxFG\n>h4\nACBFG\n";
    auto p = lf::pxParse(raw);
    assert(p.seqs.size() == 4);
    assert(p.descs[0] == "h1");
    assert(p.seqs[0] == "ACdeFG");
    auto d = lf::pxDedup(p);
    assert(d.seqs.size() == 2);
    auto f = lf::pxFeaturize(p, "protein");
    assert(f.rows == 4 && f.cols == 4);
    assert(f.del[0 * 4 + 2] == 2);
    assert(f.del[2 * 4 + 2] == 1);
    Hasher h;
    for (const auto& s : p.seqs) h.str(s);
    for (const auto& s : d.seqs) h.str(s);
    h.vec(f.msa); h.vec(f.del);
    fp << "helpers " << std::hex << h.h << std::dec << "\n";
  }

  // 2. Mixed heteromer (protein + protein + RNA + DNA + ligand + short protein)
  {
    std::string qA = makeSeq(50, 201), qB = makeSeq(40, 202);
    std::string qR = makeSeq(30, 203, "AGCU"), qD = makeSeq(12, 204, "ACGT");
    std::string uA = makeA3m(qA, 200, 210, false, true, true);
    std::string uB = makeA3m(qB, 150, 211, false, true, false);
    std::string uR = makeA3m(qR, 90, 212, true, true, true);
    std::string pA = makeA3m(qA, 120, 220, false, true, false);
    std::string pB = makeA3m(qB, 120, 221, false, true, true);
    std::vector<lf::PxChain> ch = {
      {qA, "protein", pA, uA},
      {qB, "protein", pB, uB},
      {qR, "rna", "", uR},
      {qD, "dna", "", ""},
      {"", "ligand", "", ""},
      {"ACDE", "protein", ">q\nACDE\n>h\nACDW\n", ">q\nACDE\n>h\nACDF\n"},
    };
    lf::Batch b = makeBatch(ch, false);
    assert(lf::applyProtenixMsa(b, ch));
    lf::protenixMsaDnaUnknown(b);
    Hasher h; h.batchMsa(b);
    fp << "mixed_heteromer " << std::hex << h.h << std::dec << "\n";

    // Same with sparse/masked tokens
    lf::Batch bs = makeBatch(ch, true);
    assert(lf::applyProtenixMsa(bs, ch));
    Hasher hs; hs.batchMsa(bs);
    fp << "mixed_sparse " << std::hex << hs.h << std::dec << "\n";
  }

  // 3. Spliced unpaired (no leading '>') with & without trailing '\n' on paired
  {
    std::string qA = "ACDEFGHIKL", qB = "MNPQRSTVWY";
    for (bool trailNl : {false, true}) {
      std::string pA = ">p0\nACDEFGHIKL\n>p1\nACDEFGHIK-" + std::string(trailNl ? "\n" : "");
      std::string uA = "a\n>u0\nACDEFGHIKL\n>u1\nACDEFGHIKW\n";
      std::string pB = ">p0\nMNPQRSTVWY\n>p1\nMNPQRSTVW-\n";
      std::vector<lf::PxChain> ch = {{qA, "protein", pA, uA}, {qB, "protein", pB, ""}};
      lf::Batch b = makeBatch(ch);
      assert(lf::applyProtenixMsa(b, ch));
      Hasher h; h.batchMsa(b);
      fp << (trailNl ? "spliced_nl " : "spliced_nonl ") << std::hex << h.h << std::dec << "\n";
    }
  }

  // 4. Huge insertions (>127, >255, >1000): deletionMatrix clamps to 127, deletionMean exact unclamped
  {
    std::string q = "ACDEFGHIKLMN";
    std::string u = ">q\n" + q + "\n>h1\n" + std::string(300, 'a') + "WCDEF" + std::string(1100, 'z') + "GHIKLMN\n";
    std::vector<lf::PxChain> ch = {{q, "protein", "", u}};
    lf::Batch b = makeBatch(ch);
    assert(lf::applyProtenixMsa(b, ch));
    assert(b.sequences == 3);
    assert(b.pairedRows == 1);
    assert(b.deletionMatrix[(size_t)2 * b.tokens + 0] == 127);
    assert(b.deletionMatrix[(size_t)2 * b.tokens + 5] == 127);
    assert(b.deletionMean[0] == 150.0f);
    assert(b.deletionMean[5] == 550.0f);
    Hasher h; h.batchMsa(b);
    fp << "huge_ins " << std::hex << h.h << std::dec << "\n";
  }

  // 5. Degenerate cases: no alignment, empty/comment-only, lowercase-only query, width == 0, R == 0
  {
    std::vector<lf::PxChain> emptyCh = {{"ACDEFG", "protein", "", "# only comment\n\n"}};
    lf::Batch b0 = makeBatch(emptyCh);
    assert(!lf::applyProtenixMsa(b0, emptyCh));

    std::vector<lf::PxChain> lowCh = {{"aaaaaa", "protein", "", ">q\naaaaaa\n>h1\nbbbbbb\n"}};
    lf::Batch b1 = makeBatch(lowCh);
    assert(lf::applyProtenixMsa(b1, lowCh));

    std::vector<lf::PxChain> w0Ch = {{"", "protein", "", ">q\n\n>h1\n\n"}};
    lf::Batch b2 = makeBatch(w0Ch);
    assert(lf::applyProtenixMsa(b2, w0Ch));

    // All paired rows all-gap & unpaired equals gap row -> R == 0 must not crash/UB.
    std::vector<lf::PxChain> zCh = {
      {"ACDEFG", "protein", ">p0\n------\n>p1\n------\n", ">u0\n------\n"},
      {"MNPQRS", "protein", ">p0\n------\n>p1\n------\n", ">u0\n------\n"},
    };
    lf::Batch b3 = makeBatch(zCh);
    (void)lf::applyProtenixMsa(b3, zCh);
    assert(b3.sequences == 0);

    // ppCols < upCols must not read OOB.
    std::vector<lf::PxChain> shortP = {
      {"ACDEFGH", "protein", ">p0\nACDE\n>p1\nACDF\n", ">u0\nACDEFGH\n>u1\nACDEFGK\n"},
      {"MNPQRS", "protein", ">p0\nMNPQRS\n>p1\nMNPQRK\n", ">u0\nMNPQRS\n"},
    };
    lf::Batch b4 = makeBatch(shortP);
    assert(lf::applyProtenixMsa(b4, shortP));
  }

  // 6. Paired depth mismatch throws exact error
  {
    std::vector<lf::PxChain> bad = {
      {"ACDEFG", "protein", ">p0\nACDEFG\n>p1\nACDEFW\n", ""},
      {"MNPQRS", "protein", ">p0\nMNPQRS\n>p1\nMNPQRW\n>p2\nMNPQRY\n", ""},
    };
    lf::Batch b = makeBatch(bad);
    bool threw = false;
    try {
      (void)lf::applyProtenixMsa(b, bad);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("paired MSAs are 2 and 3 rows deep") != std::string::npos;
    }
    assert(threw);
  }

  // 7. Ambiguous protein residues B/Z/U/J/O stay distinct in dedup from D/E/C/X!
  {
    std::string q = "ACDEFGHIKL";
    std::string u = ">q\n" + q + "\n"
                    ">d\nDDDEFGHIKL\n"
                    ">b\nBBDEFGHIKL\n"
                    ">z\nZZDEFGHIKL\n"
                    ">e\nEEDEFGHIKL\n"
                    ">u\nUUDEFGHIKL\n"
                    ">c\nCCDEFGHIKL\n"
                    ">j\nJJDEFGHIKL\n"
                    ">o\nOODEFGHIKL\n"
                    ">x\nXXDEFGHIKL\n";
    std::vector<lf::PxChain> ch = {{q, "protein", "", u}};
    lf::Batch b = makeBatch(ch);
    assert(lf::applyProtenixMsa(b, ch));
    assert(b.sequences == 11);
    assert(b.pairedRows == 1);
    Hasher h; h.batchMsa(b);
    fp << "ambig_dedup " << std::hex << h.h << std::dec << "\n";
  }

  // 8. Paired > 8192 crop boundary
  {
    std::string qA = "ACDEFGHIK", qB = "MNPQRSTVW";
    std::string pA, pB, uA = ">q\n" + qA + "\n", uB = ">q\n" + qB + "\n";
    for (int i = 0; i < 8200; ++i) {
      std::string sA = qA, sB = qB;
      sA[(size_t)i % qA.size()] = "ACDEFGHIKLMNPQRSTVWY"[i % 20];
      sB[(size_t)(i * 3) % qB.size()] = "ACDEFGHIKLMNPQRSTVWY"[(i * 7) % 20];
      pA += ">p" + std::to_string(i) + "\n" + sA + "\n";
      pB += ">p" + std::to_string(i) + "\n" + sB + "\n";
    }
    std::vector<lf::PxChain> ch = {{qA, "protein", pA, uA}, {qB, "protein", pB, uB}};
    lf::Batch b = makeBatch(ch);
    assert(lf::applyProtenixMsa(b, ch));
    assert(b.pairedRows == 8192);
    Hasher h; h.batchMsa(b);
    fp << "crop_8192 " << std::hex << h.h << std::dec << "\n";
  }

  // 9. Unaligned SIMD boundaries (0..129, 255, 257), all-lowercase 64B runs, ins 126..1000, duplicates with huge ins,
  //    RNA/DNA ambiguous chars, non-ASCII bytes, pxFeaturizeCompact, pxFirstLower, pxCountCols, pxIsAllGap.
  {
    Hasher h;
    const int lens[] = {0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 255, 257};
    for (const char* kind : {"protein", "rna", "dna"}) {
      const char* alpha = std::strcmp(kind, "rna") == 0 ? "AGCUNRYSWKMBDHV-"
                        : std::strcmp(kind, "dna") == 0 ? "ACGTNRYSWKMBDHV-"
                                                        : "ACDEFGHIKLMNPQRSTVWYBZUJOX-";
      for (int L : lens) {
        std::string q = makeSeq(L, 900 + (uint32_t)L + (uint32_t)kind[0], alpha);
        lf::PxMsa m;
        m.seqs.push_back(q);
        std::string sIns = std::string(126, 'a') + q;
        if (L > 2) sIns.insert(sIns.begin() + 127, 129, 'z');
        if (L > 8) sIns.insert(sIns.end() - 1, 70, 'm');
        m.seqs.push_back(sIns);
        m.seqs.push_back(std::string((size_t)L, '-'));
        m.seqs.push_back(q + std::string(64, 'q') + std::string("\x80\xff", 2));
        auto fc = lf::detail::pxFeaturizeCompact(m, kind);
        assert(fc.rows == (int)m.seqs.size() && fc.cols == L);
        h.vec(fc.msa);
        h.vec(fc.del);
        const auto& flut = std::strcmp(kind, "rna") == 0 ? lf::detail::pxFusedRnaLut()
                         : std::strcmp(kind, "dna") == 0 ? lf::detail::pxFusedDnaLut()
                                                         : lf::detail::pxFusedProtLut();
        for (const auto& s : m.seqs) {
          int c = lf::detail::pxCountCols(s, flut);
          h.bytes(&c, sizeof c);
          const char* fl = lf::detail::pxFirstLower(s.data(), s.size());
          int pos = fl ? (int)(fl - s.data()) : -1;
          h.bytes(&pos, sizeof pos);
        }
        // Test all-gap paired row filtering (and 1 non-gap at byte 0 or L-1) via public applyProtenixMsa.
        if (std::strcmp(kind, "protein") == 0 && L >= 5) {
          std::string gaps((size_t)L, '-');
          std::string gapEnd = gaps; gapEnd[(size_t)(L - 1)] = 'A';
          std::string gapBeg = gaps; gapBeg[0] = 'A';
          std::string qB = "ACDEFGH";
          std::string pA = ">p0\n" + q + "\n>p1\n" + gaps + "\n>p2\n" + gapEnd + "\n>p3\n" + gapBeg + "\n";
          std::string pB = ">p0\n" + qB + "\n>p1\n-------\n>p2\n-------\n>p3\n-------\n";
          std::vector<lf::PxChain> gc = {{q, "protein", pA, ""}, {qB, "protein", pB, ""}};
          lf::Batch gb = makeBatch(gc);
          assert(lf::applyProtenixMsa(gb, gc));
          assert(gb.pairedRows == 3);
          h.batchMsa(gb);
        }
      }
    }
    fp << "unaligned_simd " << std::hex << h.h << std::dec << "\n";
  }

  // 10. Multi-batch (>2048 rows) with huge insertions (126/127/128/129/256/500), duplicate huge-ins rows
  //     (must NOT double-count deletionMean!), reused paired huge-ins, and short rows in batch 2.
  {
    const std::string qA = makeSeq(97, 501), qB = makeSeq(83, 502);
    const std::string dupHugeA = std::string(130, 'a') + qA.substr(0, 10) + std::string(260, 'b') + qA.substr(10);
    const std::string bndA = std::string(126, 'c') + qA.substr(0, 1) + std::string(127, 'd') +
                             qA.substr(1, 1) + std::string(128, 'e') + qA.substr(2) + std::string(64, 'f');
    std::string pA = ">p0\n" + qA + "\n>p1\n" + dupHugeA + "\n";
    std::string pB = ">p0\n" + qB + "\n>p1\n" + std::string(140, 'g') + qB + "\n";
    std::string uA = ">u0\n" + qA + "\n>u1\n" + dupHugeA + "\n>u2\n" + bndA + "\n";
    std::string uB = ">u0\n" + qB + "\n";
    std::mt19937 rng(707);
    const char* AA = "ACDEFGHIKLMNPQRSTVWY-";
    for (int i = 0; i < 2300; ++i) {
      std::string rA = qA, rB = qB;
      rA[(size_t)i % qA.size()] = AA[rng() % 21];
      rB[(size_t)i % qB.size()] = AA[rng() % 21];
      if (i == 2100) {
        // Short row + trailing 64B insertion inside batch 2 after full rows in batch 1.
        uA += ">short\n" + qA.substr(0, 16) + std::string(80, 'z') + "\n";
      } else if (i % 500 == 0) {
        uA += ">huge_" + std::to_string(i) + "\n" + std::string(130, 'x') + rA + "\n";
        // Exact duplicate of the huge-ins row must be ignored in deletionMean.
        uA += ">huge_dup_" + std::to_string(i) + "\n" + std::string(130, 'x') + rA + "\n";
      } else {
        if ((i % 7) == 0 && rA.size() > 20) rA.insert(rA.begin() + 17, 64, 'k');
        uA += ">u_" + std::to_string(i) + "\n" + rA + "\n";
      }
      uB += ">ub_" + std::to_string(i) + "\n" + rB + "\n";
    }
    std::vector<lf::PxChain> ch = {{qA, "protein", pA, uA}, {qB, "protein", pB, uB}};
    lf::Batch b = makeBatch(ch);
    assert(lf::applyProtenixMsa(b, ch));
    Hasher h; h.batchMsa(b);
    fp << "multibatch_huge_ins " << std::hex << h.h << std::dec << "\n";

    // Also test allocPacked + dnaUnknownTo31 path with mixed DNA/RNA/protein/ligand.
    std::string qD = makeSeq(67, 601, "ACGTN");
    std::string qR = makeSeq(35, 602, "AGCUN");
    std::vector<lf::PxChain> pkCh = {
      {qA, "protein", pA, uA},
      {qB, "protein", pB, uB},
      {qR, "rna", "", makeA3m(qR, 64, 603, true, true, false)},
      {qD, "dna", "", ""},
      {"", "ligand", "", ""},
    };
    lf::Batch bp = makeBatch(pkCh, true);
    std::vector<int> packed;
    auto allocPk = [&](size_t n) -> int* { packed.assign(n, 0); return packed.data(); };
    assert(lf::applyProtenixMsa(bp, pkCh, false, allocPk, true));
    // Also exercise protenixMsaDnaUnknown on un-packed batch with spans 1, 15, 16, 17, 33, 65.
    lf::Batch bd = makeBatch(pkCh, false);
    assert(lf::applyProtenixMsa(bd, pkCh));
    lf::protenixMsaDnaUnknown(bd);
    Hasher hp;
    hp.bytes(&bp.sequences, sizeof bp.sequences);
    hp.bytes(&bp.pairedRows, sizeof bp.pairedRows);
    hp.vec(packed);
    hp.vec(bp.profile);
    hp.vec(bp.deletionMean);
    hp.batchMsa(bd);
    fp << "prepack_dna " << std::hex << hp.h << std::dec << "\n";
  }

  // 11. Wide protein (L=1089 > 1024) exercises column-tiled fallback in pxAccumProfileTiledParallel.
  {
    std::string qW = makeSeq(1089, 801);
    std::string uW = makeA3m(qW, 1100, 802, false, true, false);
    std::vector<lf::PxChain> ch = {{qW, "protein", "", uW}};
    lf::Batch b = makeBatch(ch);
    assert(lf::applyProtenixMsa(b, ch));
    Hasher h; h.batchMsa(b);
    fp << "wide_1089 " << std::hex << h.h << std::dec << "\n";
  }
}

void runBench() {
  struct Case { const char* name; int protL; int nProt; int rnaL; int uDepth; int pDepth; bool homomer; };
  const Case cases[] = {
    {"SMALL (100+100, u=500, p=250)",       100, 2, 0,   500,  250, false},
    {"MEDIUM (250+250, u=4000, p=2000)",    250, 2, 0,  4000, 2000, false},
    {"LARGE (400+400, u=12000, p=6000)",    400, 2, 0, 12000, 6000, false},
    {"LARGE_MIX (300+300+200RNA, 12k/6k)",  300, 2, 200, 12000, 6000, false},
    {"HOMOMER (400+400 id, u=12000)",       400, 2, 0, 12000,    0, true},
  };
  for (const auto& cs : cases) {
    std::vector<lf::PxChain> ch;
    std::string q0 = makeSeq(cs.protL, 11);
    std::string u0 = makeA3m(q0, cs.uDepth, 33, false, false, false);
    std::string p0 = cs.pDepth > 0 ? makeA3m(q0, cs.pDepth, 55, false, false, false) : "";
    for (int i = 0; i < cs.nProt; ++i) {
      if (cs.homomer || i == 0) ch.push_back({q0, "protein", p0, u0});
      else {
        std::string qi = makeSeq(cs.protL, 22 + (uint32_t)i);
        std::string ui = makeA3m(qi, cs.uDepth, 44 + (uint32_t)i, false, false, false);
        std::string pi = cs.pDepth > 0 ? makeA3m(qi, cs.pDepth, 66 + (uint32_t)i, false, false, false) : "";
        ch.push_back({qi, "protein", pi, ui});
      }
    }
    if (cs.rnaL > 0) {
      std::string qr = makeSeq(cs.rnaL, 77, "AGCU");
      ch.push_back({qr, "rna", "", makeA3m(qr, cs.uDepth / 2, 88, true, false, false)});
      ch.push_back({"", "ligand", "", ""});
    }
    lf::Batch base = makeBatch(ch, false);
    // Warmup + median of 5
    lf::Batch bw = base;
    assert(lf::applyProtenixMsa(bw, ch));
    std::vector<double> times;
    times.reserve(5);
    Hasher h;
    for (int it = 0; it < 5; ++it) {
      lf::Batch bi = base;
      auto t0 = Clock::now();
      bool ok = lf::applyProtenixMsa(bi, ch);
      double dt = msSince(t0);
      assert(ok);
      times.push_back(dt);
      if (it == 0) h.batchMsa(bi);
    }
    std::sort(times.begin(), times.end());
    printf("%-36s %7.2f ms  hash=%016llx\n", cs.name, times[2], (unsigned long long)h.h);
  }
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
  if (!dumpPath.empty()) {
    std::ofstream out(dumpPath, std::ios::binary);
    runParitySuite(out);
    if (!out) { fprintf(stderr, "Failed writing %s\n", dumpPath.c_str()); return 1; }
  } else {
    std::ostringstream oss;
    runParitySuite(oss);
    printf("%s", oss.str().c_str());
  }
  if (bench) runBench();
  printf("protenix_pool_perf_parity_test: OK\n");
  return 0;
}
