// Byte-exact parity dump and benchmark suite for featurise/featurise.h::featuriseProtein().
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "featurise/featurise.h"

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
  template <class T>
  void vec(const std::vector<T>& v) {
    const uint64_t n = v.size();
    bytes(&n, sizeof n);
    if (!v.empty()) bytes(v.data(), v.size() * sizeof(T));
  }
  void batch(const lf::Batch& b) {
    bytes(&b.tokens, sizeof b.tokens);
    bytes(&b.sequences, sizeof b.sequences);
    bytes(&b.pairedRows, sizeof b.pairedRows);
    vec(b.aatype);
    vec(b.residueIndex);
    vec(b.asymId);
    vec(b.entityId);
    vec(b.symId);
    vec(b.refPos);
    vec(b.refMask);
    vec(b.refSpaceUid);
    vec(b.msa);
    vec(b.msaMask);
    vec(b.deletionMatrix);
    vec(b.profile);
    vec(b.deletionMean);
    vec(b.msaPaired);
    vec(b.isDna);
    vec(b.isRna);
    vec(b.isLigand);
    vec(b.isModified);
    vec(b.chiralKeys);
  }
};

// The digests are for comparing two builds. Alone they accept any Batch, so each case is also
// held to what its sequence and its alignment say the Batch is.
int gChecks = 0;
void check(bool ok, const char* name, const char* what) {
  ++gChecks;
  if (!ok) {
    fprintf(stderr, "FAIL: %s: %s\n", name, what);
    std::exit(1);
  }
}

constexpr int kClasses = 31;  // a profile row's width

int proteinCode(char c) {
  static const char* order = "ARNDCQEGHILKMFPSTWYV";
  const char* at = std::strchr(order, c);
  return at && c ? (int)(at - order) : 20;
}

// What holds for any Batch of polymer chains, whatever the alignment options: one token a residue,
// numbered from 1 within its chain, chains numbered from 1, protein letters in the residue order
// above, the query as row 0 of the pool, and a protein token's profile a distribution.
// `chains` is the sequence as featurised (a modified residue under its parent's letter).
void checkTokens(const char* name, const lf::Batch& b, const std::vector<std::string>& chains,
                 const std::vector<std::string>& kinds) {
  size_t total = 0;
  for (const auto& c : chains) total += c.size();
  const size_t T = (size_t)b.tokens;
  check(T == total, name, "one token a residue");
  check(b.aatype.size() == T && b.residueIndex.size() == T && b.asymId.size() == T && b.entityId.size() == T &&
        b.symId.size() == T && b.isDna.size() == T && b.isRna.size() == T && b.isLigand.size() == T, name, "per-token fields are one a token");
  check(b.sequences >= 1 && b.msa.size() == (size_t)b.sequences * T && b.msaMask.size() == b.msa.size() &&
        b.deletionMatrix.size() == b.msa.size(), name, "the pool is sequences x tokens");
  check(b.profile.size() == T * kClasses && b.deletionMean.size() == T, name, "a profile row and a deletion mean a token");
  if (T != total) return;
  size_t t = 0;
  for (size_t c = 0; c < chains.size(); ++c) {
    const std::string kind = c < kinds.size() ? kinds[c] : "protein";
    for (size_t r = 0; r < chains[c].size(); ++r, ++t) {
      check(b.residueIndex[t] == (int)r + 1, name, "residues number from 1 within a chain");
      check(b.asymId[t] == (int)c + 1, name, "chains number from 1");
      check(b.isRna[t] == (kind == "rna") && b.isDna[t] == (kind == "dna") && b.isLigand[t] == 0, name, "the kind flags follow chainKinds");
      float sum = 0;
      for (int j = 0; j < kClasses; ++j) {
        const float v = b.profile[t * kClasses + (size_t)j];
        check(v >= 0.f && v <= 1.f, name, "a profile entry is a frequency");
        sum += v;
      }
      check(b.deletionMean[t] >= 0.f, name, "a deletion mean is not negative");
      if (kind != "protein") continue;
      check(b.aatype[t] == proteinCode(chains[c][r]), name, "a protein token's aatype is its letter's");
      check(b.msa[t] == (int8_t)b.aatype[t] && b.msaMask[t] == 1 && b.deletionMatrix[t] == 0, name, "row 0 of the pool is the query");
      check(std::fabs(sum - 1.f) < 1e-4f, name, "a protein token's profile sums to 1");
    }
  }
  for (uint8_t m : b.msaMask) check(m <= 1, name, "the pool mask is 0 or 1");
}

// The pool under default options: the query, then the alignment's rows as given. Only the leading
// `proteinCols` columns are read: a nucleic column of a protein alignment is not the alignment's.
void checkPoolIsAlignment(const char* name, const lf::Batch& b, const lf::FlatMsaRows& fm, size_t proteinCols) {
  const size_t T = (size_t)b.tokens;
  check(b.sequences == fm.rows + 1 && (int)T == fm.width, name, "the pool is the query and every alignment row");
  if (b.sequences != fm.rows + 1 || (int)T != fm.width) return;
  check(proteinCols > 0 && proteinCols <= T, name, "the case has protein columns");
  bool rows = true, dels = true, mask = true;
  for (size_t r = 0; r < (size_t)fm.rows; ++r) {
    for (size_t t = 0; t < proteinCols && t < T; ++t) {
      const size_t i = r * T + t;
      rows = rows && b.msa[T + i] == fm.msa[i];
      dels = dels && b.deletionMatrix[T + i] == fm.deletionMatrix[i];
      mask = mask && b.msaMask[T + i] == 1;
    }
  }
  check(rows, name, "pool rows are the alignment's rows");
  check(dels, name, "pool deletions are the alignment's deletions");
  check(mask, name, "an alignment row is unmasked");
}

// The profile block read one cell at a time: a class's share of the profile rows, and the mean
// deletion count, a count of 255 standing for the value the overflow list holds for that cell.
void checkProfileIsColumnShare(const char* name, const lf::Batch& b, const lf::FlatMsaRows& fm, size_t proteinCols) {
  const size_t T = (size_t)b.tokens, R = (size_t)fm.profileRows;
  check(fm.hasProfile && R > 0 && (int)T == fm.profileWidth, name, "the case carries a profile block");
  if (!fm.hasProfile || R == 0 || (int)T != fm.profileWidth) return;
  size_t overflowed = 0;
  for (size_t t = 0; t < proteinCols && t < T; ++t) {
    int count[kClasses] = {};
    double deletions = 0;
    for (size_t r = 0; r < R; ++r) {
      const size_t cell = r * T + t;
      const int code = fm.profileMsa[cell];
      if (code >= 0 && code < kClasses) ++count[code];
      int d = fm.profileDel8[cell];
      if (d == 255) {
        d = -1;
        for (const auto& kv : fm.profileDelOverflow) if (kv.first == cell) d = kv.second;
        check(d >= 255, name, "a saturated deletion has its overflow entry");
        ++overflowed;
      }
      deletions += d;
    }
    for (int j = 0; j < kClasses; ++j)
      check(b.profile[t * kClasses + (size_t)j] == (float)((double)count[j] / (double)R), name, "profile is the class's share of the profile rows");
    check(b.deletionMean[t] == (float)(deletions / (double)R), name, "deletionMean is the mean deletion count of the profile rows");
  }
  check(proteinCols < T || overflowed == fm.profileDelOverflow.size(), name, "every overflow entry was a saturated cell");
  check(fm.profileDelOverflow.empty() || overflowed > 0, name, "a protein column holds a deletion count past 254");
}

void checkOneHotProfile(const char* name, const lf::Batch& b) {
  for (size_t t = 0; t < (size_t)b.tokens; ++t) {
    for (int j = 0; j < kClasses; ++j)
      check(b.profile[t * kClasses + (size_t)j] == (j == b.aatype[t] ? 1.f : 0.f), name, "the profile is the query's one-hot");
    check(b.deletionMean[t] == 0.f, name, "no deletions");
  }
}

std::string makeProt(int L, uint32_t seed) {
  static const char AA[] = "ACDEFGHIKLMNPQRSTVWY";
  std::mt19937 rng(seed);
  std::string s((size_t)L, 'A');
  for (int i = 0; i < L; ++i) s[(size_t)i] = AA[rng() % 20];
  return s;
}

std::string makeRna(int L, uint32_t seed) {
  static const char NT[] = "ACGU";
  std::mt19937 rng(seed);
  std::string s((size_t)L, 'A');
  for (int i = 0; i < L; ++i) s[(size_t)i] = NT[rng() % 4];
  return s;
}

std::string makeDna(int L, uint32_t seed) {
  static const char NT[] = "ACGT";
  std::mt19937 rng(seed);
  std::string s((size_t)L, 'A');
  for (int i = 0; i < L; ++i) s[(size_t)i] = NT[rng() % 4];
  return s;
}

lf::FlatMsaRows buildFlatMsa(int width, int mainRows, int profRows, uint32_t seed,
                             bool withDel = true, bool withOverflow = false,
                             bool withDups = false, double gapProb = 0.08) {
  lf::FlatMsaRows fm;
  fm.width = width;
  fm.rows = mainRows;
  fm.msa.resize((size_t)mainRows * (size_t)width);
  fm.deletionMatrix.resize((size_t)mainRows * (size_t)width);
  if (!fm.deletionMatrix.empty()) std::memset(fm.deletionMatrix.data(), 0, fm.deletionMatrix.size());
  fm.profileWidth = width;
  fm.profileRows = profRows;
  fm.hasProfile = profRows > 0;
  fm.profileMsa.resize((size_t)profRows * (size_t)width);
  fm.profileDel8.resize((size_t)profRows * (size_t)width);
  if (!fm.profileDel8.empty()) std::memset(fm.profileDel8.data(), 0, fm.profileDel8.size());

  std::mt19937 rng(seed);
  auto fillMatrix = [&](auto& m, auto& d, int R, bool allowOv) {
    for (int r = 0; r < R; ++r) {
      if (withDups && r >= 2 && (r % 5 == 0)) {
        const int src = r % 2 == 0 ? 0 : (r - 1);
        std::memcpy(m.data() + (size_t)r * (size_t)width, m.data() + (size_t)src * (size_t)width, (size_t)width);
        std::memcpy(d.data() + (size_t)r * (size_t)width, d.data() + (size_t)src * (size_t)width, (size_t)width);
        continue;
      }
      for (int c = 0; c < width; ++c) {
        const double u = (double)(rng() & 0xFFFF) / 65536.0;
        m[(size_t)r * (size_t)width + (size_t)c] = (int8_t)(u < gapProb ? lf::MSA_GAP : (int)(rng() % 21));
        if (withDel && (rng() % 29 == 0)) {
          const uint32_t dv = (allowOv && withOverflow && (rng() % 11 == 0)) ? (300u + (rng() % 200u)) : (1u + (rng() % 10u));
          const size_t idx = (size_t)r * (size_t)width + (size_t)c;
          if (dv >= 255u) {
            d[idx] = 255;
            fm.profileDelOverflow.emplace_back(idx, (int)dv);
          } else {
            d[idx] = (uint8_t)dv;
          }
        }
      }
    }
  };
  fillMatrix(fm.msa, fm.deletionMatrix, mainRows, false);
  fillMatrix(fm.profileMsa, fm.profileDel8, profRows, true);
  std::sort(fm.profileDelOverflow.begin(), fm.profileDelOverflow.end());
  return fm;
}

void runParity(std::ostream& out) {
  auto emit = [&](const char* name, const lf::Batch& b) {
    Hasher h; h.batch(b);
    out << name << " " << std::hex << h.h << std::dec << "\n";
  };

  // 1. Standard AF3 flat MSA + profile + overflow + DNA/RNA heteromer
  {
    const std::string sA = makeProt(96, 11), sR = makeRna(24, 12), sD = makeDna(20, 13);
    const std::string seq = sA + ":" + sR + ":" + sD;
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "rna", "dna"};
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(140, 300, 600, 101, true, true, false);
    o.centreRefConformers = true;
    o.translateConformers = 2;
    o.conformerSeed = 42;
    const lf::Batch bPlain = lf::featuriseProtein(seq, o);
    emit("af3_flat_prof_ov", bPlain);
    checkTokens("af3_flat_prof_ov", bPlain, {sA, sR, sD}, o.chainKinds);
    checkPoolIsAlignment("af3_flat_prof_ov", bPlain, o.flatMsa, sA.size());
    check(!o.flatMsa.profileDelOverflow.empty(), "af3_flat_prof_ov", "the case has deletion counts past 254");
    checkProfileIsColumnShare("af3_flat_prof_ov", bPlain, o.flatMsa, sA.size());

    // Prepack path
    std::vector<int> pk;
    lf::Batch bPk = lf::featuriseProtein(seq, o, nullptr, [&](size_t n) { pk.resize(n); return pk.data(); });
    Hasher hp; hp.batch(bPk); hp.vec(pk);
    out << "af3_flat_prepack " << std::hex << hp.h << std::dec << "\n";
    check(bPk.tokens == bPlain.tokens && bPk.aatype == bPlain.aatype && bPk.residueIndex == bPlain.residueIndex &&
          bPk.asymId == bPlain.asymId, "af3_flat_prepack", "the prepack path builds the same tokens");
    check(bPk.profile == bPlain.profile && bPk.deletionMean == bPlain.deletionMean, "af3_flat_prepack",
          "the prepack path builds the same profile and deletion mean");
    check(!pk.empty(), "af3_flat_prepack", "the prepack buffer was asked for");
  }

  // 2. Boltz-2: profileOverAllRows + proteinOnlyMsa + zeroDeletions + ligandMsaUnk + duplicate rows
  {
    const std::string sA = makeProt(80, 21), sB = makeProt(60, 22), sR = makeRna(18, 23);
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "protein", "rna"};
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(158, 400, 0, 202, true, false, true, 0.12);
    o.proteinOnlyMsa = true;
    o.zeroDeletions = true;
    o.profileOverAllRows = true;
    o.ligandMsaUnk = true;
    const lf::Batch bZero = lf::featuriseProtein(sA + ":" + sB + ":" + sR, o);
    emit("boltz2_allrows_ponly", bZero);
    checkTokens("boltz2_allrows_ponly", bZero, {sA, sB, sR}, o.chainKinds);
    bool anyDeletion = false;
    for (uint8_t d : bZero.deletionMatrix) anyDeletion = anyDeletion || d != 0;
    for (float d : bZero.deletionMean) anyDeletion = anyDeletion || d != 0.f;
    check(!anyDeletion, "boltz2_allrows_ponly", "zeroDeletions leaves no deletion count and no deletion mean");

    // Same with non-zero deletions to test exact float32 deletionMean accumulation order
    o.zeroDeletions = false;
    const lf::Batch bDel = lf::featuriseProtein(sA + ":" + sB + ":" + sR, o);
    emit("boltz2_allrows_withdel", bDel);
    checkTokens("boltz2_allrows_withdel", bDel, {sA, sB, sR}, o.chainKinds);
    check(bDel.msa == bZero.msa && bDel.profile == bZero.profile, "boltz2_allrows_withdel", "zeroDeletions changes neither the pool's letters nor the profile");
    double poolDeletions = 0, meanDeletions = 0;
    for (uint8_t d : bDel.deletionMatrix) poolDeletions += d;
    for (size_t t = 0; t < sA.size() + sB.size(); ++t) meanDeletions += bDel.deletionMean[t];
    check(poolDeletions > 0 && meanDeletions > 0, "boltz2_allrows_withdel", "without zeroDeletions the protein columns carry deletions");
  }

  // 3. HelixFold3: hf3Features with all-live and masked rows + duplicate query row
  {
    const std::string sA = makeProt(72, 31), sR = makeRna(16, 32), sD = makeDna(16, 33);
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "rna", "dna"};
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(104, 350, 0, 303, true, false, true, 0.1);
    o.hf3Features = true;
    const lf::Batch bHf3 = lf::featuriseProtein(sA + ":" + sR + ":" + sD, o);
    emit("hf3_features", bHf3);
    checkTokens("hf3_features", bHf3, {sA, sR, sD}, o.chainKinds);
  }

  // 4. OpenDDE/Protenix: nativeNonproteinMsa + queryOnce + translateConformers=1
  {
    const std::string sA = makeProt(64, 41), sR = makeRna(20, 42);
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "rna"};
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(84, 300, 0, 404, true, false, false, 0.35);
    o.nativeNonproteinMsa = true;
    o.queryOnce = true;
    o.translateConformers = 1;
    o.conformerSeed = 7;
    const lf::Batch bNative = lf::featuriseProtein(sA + ":" + sR, o);
    emit("native_nonprot_msa", bNative);
    checkTokens("native_nonprot_msa", bNative, {sA, sR}, o.chainKinds);
  }

  // 5. OpenBind-0: dnaGapMsa + edge cases (singleton, nucleic-only, all-gap self-MSA)
  {
    const std::string sA = makeProt(32, 51), sD = makeDna(24, 52);
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "dna"};
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(56, 128, 0, 505, true, false, false);
    o.dnaGapMsa = true;
    const lf::Batch bGap = lf::featuriseProtein(sA + ":" + sD, o);
    emit("dna_gap_msa", bGap);
    checkTokens("dna_gap_msa", bGap, {sA, sD}, o.chainKinds);

    lf::FeaturiseOptions oSingle;
    const lf::Batch bSingle = lf::featuriseProtein("M", oSingle);
    emit("singleton_prot", bSingle);
    checkTokens("singleton_prot", bSingle, {"M"}, {"protein"});
    check(bSingle.sequences == 1 && bSingle.aatype[0] == 12, "singleton_prot", "one methionine, alone in its pool");
    checkOneHotProfile("singleton_prot", bSingle);

    lf::FeaturiseOptions oDnaOnly;
    oDnaOnly.chainKinds = {"dna"};
    oDnaOnly.dnaGapMsa = true;
    const lf::Batch bDna = lf::featuriseProtein(sD, oDnaOnly);
    emit("dna_only_gap", bDna);
    checkTokens("dna_only_gap", bDna, {sD}, oDnaOnly.chainKinds);

    // Self-MSA queryOnce collapse
    lf::FeaturiseOptions oSelf;
    oSelf.queryOnce = true;
    oSelf.useFlatMsa = true;
    oSelf.flatMsa.width = 32;
    oSelf.flatMsa.rows = 10;
    oSelf.flatMsa.msa.resize(320);
    oSelf.flatMsa.deletionMatrix.resize(320);
    std::memset(oSelf.flatMsa.deletionMatrix.data(), 0, 320);
    for (int r = 0; r < 10; ++r)
      for (int c = 0; c < 32; ++c) oSelf.flatMsa.msa[(size_t)r * 32 + c] = (int8_t)lf::aatypeFor(sA[(size_t)c]);
    const lf::Batch bSelf = lf::featuriseProtein(sA, oSelf);
    emit("self_msa_query_once", bSelf);
    checkTokens("self_msa_query_once", bSelf, {sA}, {"protein"});
    check(bSelf.sequences == 1, "self_msa_query_once", "ten copies of the query collapse to the query");
    checkOneHotProfile("self_msa_query_once", bSelf);
  }

  // 6. Unaligned widths (<8, 15, 31, 63, 65) + translateConformers=3
  for (int L : {1, 7, 15, 31, 63, 65}) {
    const std::string s = makeProt(L, 600u + (uint32_t)L);
    lf::FeaturiseOptions o;
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(L, 260, 260, 700u + (uint32_t)L, true, false, true);
    o.translateConformers = 3;
    o.conformerSeed = 99;
    std::string nm = "unaligned_L" + std::to_string(L);
    const lf::Batch bL = lf::featuriseProtein(s, o);
    emit(nm.c_str(), bL);
    checkTokens(nm.c_str(), bL, {s}, {"protein"});
    checkPoolIsAlignment(nm.c_str(), bL, o.flatMsa, s.size());
    checkProfileIsColumnShare(nm.c_str(), bL, o.flatMsa, s.size());
  }

  // 7. Discontiguous protein spans (protein:rna:protein) + modified residue + duplicate query row in MSA
  //    Exercises hashRowKey(-1) multi-span chunking in profileOverAllRows dedup (#484).
  {
    const std::string p1 = "ACDEFGHIKLMN";  // 12
    const std::string r1 = "ACGUACGU";      // 8
    const std::string p2 = "PQRSTVWYACDE";  // 12
    const std::string seq = p1 + ":" + r1 + ":" + p2;
    const int W = (int)(p1.size() + r1.size() + p2.size());
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "rna", "protein"};
    lf::Component mse;
    mse.code = "MSE";
    mse.atoms = {{"N", 7}, {"CA", 6}, {"C", 6}, {"O", 8}, {"CB", 6}, {"CG", 6}, {"SE", 34}, {"CE", 6}};
    mse.bonds = {{0, 1, 1}, {1, 2, 1}, {2, 3, 2}, {1, 4, 1}, {4, 5, 1}, {5, 6, 1}, {6, 7, 1}};
    o.mseResidue = 0;  // fold MSE as one methionine token so MSA width stays W
    o.modifications.push_back({0, 3, mse});  // chain 0, 1-based pos 3 -> modified M
    o.profileOverAllRows = true;
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(W, 6, 0, 888, true, false, false, 0.25);
    static const char* kAA = "ARNDCQEGHILKMFPSTWYV";
    auto aaCode = [&](char c) -> int8_t {
      for (int i = 0; i < 20; ++i) if (kAA[i] == c) return (int8_t)i;
      return 20;
    };
    const int offP2 = (int)(p1.size() + r1.size());
    // Keep row 0 distinct from query letters (flip col 0) so row 2 can only match the synthetic -1 query key.
    for (int j = 0; j < (int)p1.size(); ++j) {
      o.flatMsa.msa[(size_t)0 * W + j] = aaCode(p1[j]);
      o.flatMsa.msa[(size_t)2 * W + j] = aaCode(p1[j]);
    }
    o.flatMsa.msa[(size_t)0 * W + 0] = aaCode('G');
    o.flatMsa.msa[(size_t)0 * W + 2] = aaCode('M');
    o.flatMsa.msa[(size_t)2 * W + 2] = aaCode('M');
    for (int j = 0; j < (int)r1.size(); ++j) {
      o.flatMsa.msa[(size_t)2 * W + (int)p1.size() + j] = (int8_t)(22 + (j + 1) % 4);
    }
    for (int j = 0; j < (int)p2.size(); ++j) {
      o.flatMsa.msa[(size_t)0 * W + offP2 + j] = aaCode(p2[j]);
      o.flatMsa.msa[(size_t)2 * W + offP2 + j] = aaCode(p2[j]);
    }
    const lf::Batch bMod = lf::featuriseProtein(seq, o);
    emit("prot_rna_prot_mod_dedup", bMod);
    std::string p1Mod = p1;
    p1Mod[2] = 'M';  // MSE at position 3 folds to methionine
    checkTokens("prot_rna_prot_mod_dedup", bMod, {p1Mod, r1, p2}, o.chainKinds);
  }
}

void runBench() {
  const int La = 320, Lb = 240, Lr = 40;
  const std::string sA = makeProt(La, 901), sB = makeProt(Lb, 902), sR = makeRna(Lr, 903);
  const std::string seq = sA + ":" + sB + ":" + sR;
  const int W = La + Lb + Lr;  // 600

  auto bench = [](const char* label, int iters, auto fn) {
    uint64_t hash = 0;
    for (int w = 0; w < 2; ++w) {
      auto b = fn();
      if (w == 0) { Hasher h; h.batch(b); hash = h.h; }
    }
    std::vector<double> ts;
    ts.reserve((size_t)iters);
    for (int it = 0; it < iters; ++it) {
      auto t0 = Clock::now();
      auto b = fn();
      ts.push_back(msSince(t0));
      (void)b;
    }
    std::sort(ts.begin(), ts.end());
    printf("%-38s med=%7.2f ms  best=%7.2f ms  hash=%016llx\n",
           label, ts[ts.size() / 2], ts[0], (unsigned long long)hash);
  };

  // 1. AF3 flat MSA + large profile (12k prof rows, 600 width)
  {
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "protein", "rna"};
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(W, 8000, 12000, 1001, true, false, false);
    bench("af3_flat (600t, 8k msa, 12k prof)", 11, [&] { return lf::featuriseProtein(seq, o); });

    // Prepack mode
    std::vector<int> pk;
    uint64_t hash = 0;
    for (int w = 0; w < 2; ++w) {
      auto b = lf::featuriseProtein(seq, o, nullptr, [&](size_t n) { pk.resize(n); return pk.data(); });
      if (w == 0) { Hasher h; h.batch(b); h.vec(pk); hash = h.h; }
    }
    std::vector<double> ts;
    ts.reserve(11);
    for (int it = 0; it < 11; ++it) {
      auto t0 = Clock::now();
      auto b = lf::featuriseProtein(seq, o, nullptr, [&](size_t n) { pk.resize(n); return pk.data(); });
      ts.push_back(msSince(t0));
      (void)b;
    }
    std::sort(ts.begin(), ts.end());
    printf("%-38s med=%7.2f ms  best=%7.2f ms  hash=%016llx\n",
           "af3_prepack (600t, 8k msa, 12k prof)", ts[ts.size() / 2], ts[0], (unsigned long long)hash);
  }

  // 2. Boltz-2: profileOverAllRows + proteinOnlyMsa + zeroDeletions
  {
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "protein", "rna"};
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(W, 8000, 0, 1002, true, false, true, 0.10);
    o.proteinOnlyMsa = true;
    o.zeroDeletions = true;
    o.profileOverAllRows = true;
    bench("boltz2_allrows (600t, 8k, zeroDel)", 11, [&] { return lf::featuriseProtein(seq, o); });

    o.zeroDeletions = false;
    bench("boltz2_allrows (600t, 8k, withDel)", 11, [&] { return lf::featuriseProtein(seq, o); });
  }

  // 3. HelixFold3: hf3Features
  {
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "protein", "rna"};
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(W, 8000, 0, 1003, true, false, false);
    o.hf3Features = true;
    bench("hf3_features (600t, 8k)", 11, [&] { return lf::featuriseProtein(seq, o); });
  }

  // 4. OpenDDE/Protenix: nativeNonproteinMsa
  {
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "protein", "rna"};
    o.useFlatMsa = true;
    o.flatMsa = buildFlatMsa(W, 8000, 0, 1004, true, false, false, 0.35);
    o.nativeNonproteinMsa = true;
    bench("native_nonprot_msa (600t, 8k)", 11, [&] { return lf::featuriseProtein(seq, o); });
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
    runParity(out);
    if (!out) { fprintf(stderr, "Failed writing %s\n", dumpPath.c_str()); return 1; }
  } else {
    std::ostringstream oss;
    runParity(oss);
    printf("%s", oss.str().c_str());
  }
  if (bench) {
    printf("\n=== BENCHMARKS (best of 5) ===\n");
    runBench();
  }
  printf("featurise_perf_parity_test: OK (%d checks)\n", gChecks);
  return 0;
}
