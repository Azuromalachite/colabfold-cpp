// The exporters' output: <dir>/model.bin (raw little-endian 4-byte elements) and <dir>/model.idx, one line an
// entry - `t <name> <offset> <length>` float32, `i ...` int32, `m <name> <value>` a number - written in the order
// af3/export-model.mjs's walk writes them (its `add`: a typed array always, a plain number array as float32 -
// an EMPTY array of anything as a float32 entry of length 0 - a number with JavaScript's String(), a boolean 0/1,
// strings skipped, an object's keys in their insertion order). The index goes last and atomically, since a binary
// may be waiting for it.
#pragma once
#include <cerrno>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise.h"
#include "jsnum.h"

#ifndef LF_ENTRIES_X86_AVX2
#if defined(__x86_64__) && !defined(__CUDACC__) && ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_ENTRIES_X86_AVX2 1
#else
#define LF_ENTRIES_X86_AVX2 0
#endif
#endif
#if LF_ENTRIES_X86_AVX2
#include <immintrin.h>
#endif

namespace lf {

struct Entries {
  // (words, or a float32 / int32 vector handed over whole - an exporter's large arrays moved in, not copied: AF2's four
  // passes at 5,120 extra rows were 289 MB copied, 0.24 s of a 394-residue featurisation)
  struct E { char kind; std::string name; std::string value; std::vector<uint32_t> words; std::vector<float> f = {}; std::vector<int> n = {};
             const void* data() const { return !f.empty() ? (const void*)f.data() : !n.empty() ? (const void*)n.data() : (const void*)words.data(); }
             size_t size() const { return !f.empty() ? f.size() : !n.empty() ? n.size() : words.size(); } };
  std::vector<E> list;
  void m(const std::string& name, double v) { list.push_back({'m', name, jsNumber(v), {}}); }
  void flag(const std::string& name, bool v) { list.push_back({'m', name, v ? "1" : "0", {}}); }
  void text(const std::string& name, const std::string& v) { list.push_back({'m', name, v, {}}); }   // AF2's meta/model
  void t(const std::string& name, const std::vector<float>& v) {
    E e{'t', name, "", std::vector<uint32_t>(v.size())};
    if (!v.empty()) std::memcpy(e.words.data(), v.data(), v.size() * 4);
    list.push_back(std::move(e));
  }
  void t(const std::string& name, std::vector<float>&& v) { list.push_back({'t', name, "", {}, std::move(v)}); }
  void i(const std::string& name, std::vector<int>&& v) { list.push_back({'i', name, "", {}, {}, std::move(v)}); }
  void t(const std::string& name, const std::vector<double>& v) {   // a JS number array: Float32Array.from
    std::vector<float> f(v.begin(), v.end());
    t(name, std::move(f));
  }
  void i(const std::string& name, const std::vector<int>& v) {
    E e{'i', name, "", std::vector<uint32_t>(v.size())};
    if (!v.empty()) std::memcpy(e.words.data(), v.data(), v.size() * 4);
    list.push_back(std::move(e));
  }
  void empty(const std::string& name) { list.push_back({'t', name, "", {}}); }   // [] -> a float32 entry of length 0

  void write(const std::string& dir) const {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec || !std::filesystem::is_directory(dir, ec)) throw std::runtime_error("cannot create " + dir);
    // (a folder used before: its index goes first, or a failure below leaves it beside another job's bytes)
    if (remove((dir + "/model.idx").c_str()) != 0 && errno != ENOENT) throw std::runtime_error("cannot replace " + dir + "/model.idx");
    FILE* bin = fopen((dir + "/model.bin").c_str(), "wb");
    if (!bin) throw std::runtime_error("cannot write " + dir + "/model.bin");
    std::string idx;
    size_t offset = 0;
    for (auto& e : list) {
      if (e.kind == 'm') { idx += "m " + e.name + " " + e.value + "\n"; continue; }
      idx += std::string(1, e.kind) + " " + e.name + " " + std::to_string(offset) + " " + std::to_string(e.size()) + "\n";
      if (e.size() && fwrite(e.data(), 4, e.size(), bin) != e.size()) {
        fclose(bin);
        throw std::runtime_error("short write to " + dir + "/model.bin");
      }
      offset += e.size();
    }
    if (fclose(bin) != 0) throw std::runtime_error("cannot write " + dir + "/model.bin");      // (a full disk shows at the close)
    std::string tmp = dir + "/model.idx.tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    const bool whole = fwrite(idx.data(), 1, idx.size(), f) == idx.size();
    if (fclose(f) != 0 || !whole) { remove(tmp.c_str()); throw std::runtime_error("cannot write " + tmp); }
    if (rename(tmp.c_str(), (dir + "/model.idx").c_str()) != 0) throw std::runtime_error("cannot rename " + tmp);
  }
  size_t words() const { size_t n = 0; for (auto& e : list) n += e.size(); return n; }
};

inline void addGather(Entries& e, const std::string& name, const Gather& g) {
  e.i(name + ".indices", g.indices);
  e.t(name + ".mask", g.mask);
  e.m(name + ".count", g.count);
}

inline void addGather(Entries& e, const std::string& name, Gather&& g) {
  e.i(name + ".indices", std::move(g.indices));
  e.t(name + ".mask", std::move(g.mask));
  e.m(name + ".count", g.count);
}

inline void addBonds(Entries& e, const std::string& name, const std::vector<CompBond>& bonds) {
  if (bonds.empty()) { e.empty(name); return; }
  for (size_t j = 0; j < bonds.size(); ++j) {
    std::string p = name + "." + std::to_string(j);
    e.m(p + ".from", bonds[j].from); e.m(p + ".to", bonds[j].to); e.m(p + ".order", bonds[j].order);
  }
}

namespace entries_detail {

#if LF_ENTRIES_X86_AVX2
inline bool entriesHasAvx2() noexcept {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
}

__attribute__((target("avx2")))
inline void packMsaCellsAvx2(const int8_t* msa, const uint8_t* del, const uint8_t* msk, const int* prd,
                             int* dst, size_t lo, size_t hi) noexcept {
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vBit16 = _mm256_set1_epi32(1 << 16);
  size_t k = lo;
  if (!prd) {
    for (; k + 8 <= hi; k += 8) {
      const __m256i vMsa = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(msa + k)));
      const __m256i vDel = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(del + k))), 8);
      const __m256i vMsk = _mm256_andnot_si256(
          _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(msk + k))), vZero), vBit16);
      _mm256_storeu_si256((__m256i*)(dst + k), _mm256_or_si256(_mm256_or_si256(vMsa, vDel), vMsk));
    }
    for (; k < hi; ++k)
      dst[k] = (msa[k] & 0xff) | ((int)del[k] << 8) | ((msk[k] != 0 ? 1 : 0) << 16);
  } else {
    const __m256i vBit17 = _mm256_set1_epi32(1 << 17);
    for (; k + 8 <= hi; k += 8) {
      const __m256i vMsa = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(msa + k)));
      const __m256i vDel = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(del + k))), 8);
      const __m256i vMsk = _mm256_andnot_si256(
          _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(msk + k))), vZero), vBit16);
      const __m256i vPrd = _mm256_andnot_si256(
          _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(prd + k)), vZero), vBit17);
      _mm256_storeu_si256((__m256i*)(dst + k),
                          _mm256_or_si256(_mm256_or_si256(vMsa, vDel), _mm256_or_si256(vMsk, vPrd)));
    }
    for (; k < hi; ++k)
      dst[k] = (msa[k] & 0xff) | ((int)del[k] << 8) | ((msk[k] != 0 ? 1 : 0) << 16) | (prd[k] ? (1 << 17) : 0);
  }
}
#endif

inline void packMsaCellsScalar(const int8_t* msa, const uint8_t* del, const uint8_t* msk, const int* prd,
                               int* dst, size_t lo, size_t hi) noexcept {
  if (!prd) {
    for (size_t k = lo; k < hi; ++k)
      dst[k] = (msa[k] & 0xff) | ((int)del[k] << 8) | ((msk[k] != 0 ? 1 : 0) << 16);
  } else {
    for (size_t k = lo; k < hi; ++k)
      dst[k] = (msa[k] & 0xff) | ((int)del[k] << 8) | ((msk[k] != 0 ? 1 : 0) << 16) | (prd[k] ? (1 << 17) : 0);
  }
}

}  // namespace entries_detail

// Packs batch MSA cells into `packed` (safe in-place when `&packed == &b.msaPaired`).
inline void packMsaCellsInto(const Batch& b, std::vector<int>& packed) {
  const size_t n = b.msa.size();
  if (packed.size() != n) packed.resize(n);
  if (n == 0) return;
  const int8_t* msa = b.msa.data();
  const uint8_t* del = b.deletionMatrix.data();
  const uint8_t* msk = b.msaMask.data();
  const int* prd = b.msaPairedBits ? b.msaPaired.data() : nullptr;
#if LF_ENTRIES_X86_AVX2
  const bool useAvx2 = entries_detail::entriesHasAvx2();
#endif
  auto run = [&](size_t lo, size_t hi, size_t) {
    int* dst = packed.data();
#if LF_ENTRIES_X86_AVX2
    if (useAvx2) { entries_detail::packMsaCellsAvx2(msa, del, msk, prd, dst, lo, hi); return; }
#endif
    entries_detail::packMsaCellsScalar(msa, del, msk, prd, dst, lo, hi);
  };
  if (n >= (size_t)512 * 1024) detail::parallelFor(n, (size_t)128 * 1024, run);
  else run(0, n, 0);
}

inline std::vector<int> packMsaCells(const Batch& b) {
  std::vector<int> packed(b.msa.size());
  packMsaCellsInto(b, packed);
  return packed;
}

// featuriseProtein's returned object, walked (`withBonds` false: chai-1's `delete batch.bondMatrix`)
inline void addBatch(Entries& e, const Batch& b, bool withBondMatrix = true) {
  const std::string p = "batch.";
  e.t(p + "chainLengths", b.chainLengths);
  e.m(p + "tokens", b.tokens); e.m(p + "dense", b.dense); e.m(p + "subsets", b.subsets);
  e.m(p + "atomCount", b.atomCount); e.m(p + "sequences", b.sequences);
  e.m(p + "pairedRows", b.pairedRows);
  e.m(p + "shape.tokens", b.tokens); e.m(p + "shape.dense", b.dense); e.m(p + "shape.subsets", b.subsets);
  e.m(p + "shape.queries", QUERIES); e.m(p + "shape.keys", b.keys);
  e.i(p + "aatype", b.aatype); e.t(p + "profile", b.profile); e.t(p + "deletionMean", b.deletionMean);
  {   // the MSA pool packed, an int32 a cell: code | deletion << 8 | mask << 16 (shared/af3/msa-draw.js packMsa)
    e.i(p + "msaPacked", packMsaCells(b));
  }
  if (b.msaPairedBits) e.m(p + "msaPairedBits", 1);   // (Boltz-2's msa_paired, bit 17 of each cell: boltz_pool.h)
  e.i(p + "residueIndex", b.residueIndex); e.i(p + "tokenIndex", b.tokenIndex); e.i(p + "asymId", b.asymId);
  e.i(p + "entityId", b.entityId); e.i(p + "symId", b.symId); e.t(p + "seqMask", b.seqMask);
  e.t(p + "refPos", b.refPos); e.t(p + "refMask", b.refMask); e.i(p + "refElement", b.refElement);
  e.t(p + "refCharge", b.refCharge); e.i(p + "refAtomNameChars", b.refAtomNameChars); e.i(p + "refSpaceUid", b.refSpaceUid);
  e.i(p + "displayAtomNameChars", b.displayAtomNameChars);
  e.t(p + "predDenseAtomMask", b.predDenseAtomMask);
  if (b.hasBonds) {
    if (withBondMatrix) e.t(p + "bondMatrix", b.bondMatrix);
    e.t(p + "bondOrderMatrix", b.bondOrderMatrix);
  }
  if (!b.declaredBondMatrix.empty()) e.t(p + "declaredBondMatrix", b.declaredBondMatrix);
  if (!b.contactConditioning.empty()) {
    e.t(p + "contactConditioning", b.contactConditioning); e.t(p + "contactThreshold", b.contactThreshold);
  }
  if (!b.contactState.empty()) e.t(p + "contactState", b.contactState);
  if (!b.tokenDistanceRestraint.empty()) {
    e.t(p + "tokenDistanceRestraint", b.tokenDistanceRestraint);
    e.t(p + "tokenPairPocketRestraint", b.tokenPairPocketRestraint);
  }
  if (b.ligandSpans.empty()) e.empty(p + "ligandSpans");
  for (size_t k = 0; k < b.ligandSpans.size(); ++k) {
    const auto& s = b.ligandSpans[k];
    std::string q = p + "ligandSpans." + std::to_string(k);
    e.m(q + ".from", s.from); e.m(q + ".count", s.count);
    addBonds(e, q + ".bonds", s.bonds);
  }
  if (b.modifiedSpans.empty()) e.empty(p + "modifiedSpans");
  for (size_t k = 0; k < b.modifiedSpans.size(); ++k) {
    const auto& s = b.modifiedSpans[k];
    std::string q = p + "modifiedSpans." + std::to_string(k);
    e.m(q + ".from", s.from); e.m(q + ".count", s.count); e.m(q + ".residue", s.residue);
    if (s.atoms.empty()) e.empty(q + ".atoms");
    for (size_t j = 0; j < s.atoms.size(); ++j) {
      const auto& a = s.atoms[j];
      std::string r = q + ".atoms." + std::to_string(j);
      e.m(r + ".element", a.element); e.m(r + ".charge", a.charge); e.flag(r + ".leaving", a.leaving);
      e.m(r + ".x", a.x); e.m(r + ".y", a.y); e.m(r + ".z", a.z);
      if (a.componentSlot >= 0) e.m(r + ".componentSlot", a.componentSlot);
    }
    addBonds(e, q + ".bonds", s.bonds);
    if (s.oneToken) e.flag(q + ".oneToken", true);
    if (s.standard) e.flag(q + ".standard", true);
  }
  e.i(p + "residueOfToken", b.residueOfToken);
  e.t(p + "chainOfResidue", b.chainOfResidue);
  e.i(p + "isDna", b.isDna); e.i(p + "isRna", b.isRna); e.i(p + "isLigand", b.isLigand); e.i(p + "isModified", b.isModified);
  addGather(e, p + "tokenAtomsToQueries", b.tokenAtomsToQueries);
  addGather(e, p + "queriesToKeys", b.queriesToKeys);
  addGather(e, p + "queriesToTokenAtoms", b.queriesToTokenAtoms);
  addGather(e, p + "tokensToQueries", b.tokensToQueries);
  addGather(e, p + "tokensToKeys", b.tokensToKeys);
  addGather(e, p + "tokenAtomsToPseudoBeta", b.tokenAtomsToPseudoBeta);
  e.i(p + "features.residueIndex", b.residueIndex); e.i(p + "features.tokenIndex", b.tokenIndex);
  e.i(p + "features.asymId", b.asymId); e.i(p + "features.entityId", b.entityId); e.i(p + "features.symId", b.symId);
  if (!b.msaSource.empty()) e.i(p + "msaSource", b.msaSource);   // (chai1: applyChaiMsa adds these last)
  if (!b.msaPaired.empty() && !b.msaPairedBits) e.i(p + "msaPaired", b.msaPaired);   // (Boltz-2's rides in msaPacked)
  if (b.numMsa > 0) e.m(p + "numMsa", b.numMsa);                    // (af3BatchFromA3m sets it after that)
}

// Ownership-transfer twin of addBatch for exportAf3: moves large vectors that no post-addBatch stage reads
// (msaSource, msaPaired, bondOrderMatrix, declaredBondMatrix, constraint matrices, gathers, profile, deletionMean,
// and when !keepStructural: bondMatrix, refCharge, refSpaceUid, refAtomNameChars, tokenIndex) directly into Entries.
inline void addBatchConsume(Entries& e, Batch& b, bool withBondMatrix = true, bool keepStructural = false,
                            std::vector<int>* preallocPacked = nullptr) {
  const std::string p = "batch.";
  e.t(p + "chainLengths", std::move(b.chainLengths));
  e.m(p + "tokens", b.tokens); e.m(p + "dense", b.dense); e.m(p + "subsets", b.subsets);
  e.m(p + "atomCount", b.atomCount); e.m(p + "sequences", b.sequences);
  e.m(p + "pairedRows", b.pairedRows);
  e.m(p + "shape.tokens", b.tokens); e.m(p + "shape.dense", b.dense); e.m(p + "shape.subsets", b.subsets);
  e.m(p + "shape.queries", QUERIES); e.m(p + "shape.keys", b.keys);
  e.i(p + "aatype", b.aatype); e.t(p + "profile", std::move(b.profile)); e.t(p + "deletionMean", std::move(b.deletionMean));
  if (b.msaPairedBits && b.msaPaired.size() == b.msa.size()) {
    // Boltz-2's msaPaired rides in bit 17 of msaPacked and is never emitted separately: pack in-place to skip a 60 MB alloc.
    packMsaCellsInto(b, b.msaPaired);
    e.i(p + "msaPacked", std::move(b.msaPaired));
  } else if (preallocPacked && preallocPacked->size() == b.msa.size()) {
    packMsaCellsInto(b, *preallocPacked);
    e.i(p + "msaPacked", std::move(*preallocPacked));
  } else {
    e.i(p + "msaPacked", packMsaCells(b));
  }
  if (b.msaPairedBits) e.m(p + "msaPairedBits", 1);
  e.i(p + "residueIndex", b.residueIndex); e.i(p + "tokenIndex", b.tokenIndex); e.i(p + "asymId", b.asymId);
  e.i(p + "entityId", b.entityId); e.i(p + "symId", b.symId); e.t(p + "seqMask", b.seqMask);
  e.t(p + "refPos", b.refPos); e.t(p + "refMask", b.refMask); e.i(p + "refElement", b.refElement);
  if (keepStructural) {
    e.t(p + "refCharge", b.refCharge); e.i(p + "refAtomNameChars", b.refAtomNameChars); e.i(p + "refSpaceUid", b.refSpaceUid);
  } else {
    e.t(p + "refCharge", std::move(b.refCharge)); e.i(p + "refAtomNameChars", std::move(b.refAtomNameChars)); e.i(p + "refSpaceUid", std::move(b.refSpaceUid));
  }
  e.i(p + "displayAtomNameChars", b.displayAtomNameChars);
  e.t(p + "predDenseAtomMask", b.predDenseAtomMask);
  if (b.hasBonds) {
    if (withBondMatrix) {
      if (keepStructural) e.t(p + "bondMatrix", b.bondMatrix);
      else e.t(p + "bondMatrix", std::move(b.bondMatrix));
    }
    e.t(p + "bondOrderMatrix", std::move(b.bondOrderMatrix));
  }
  if (!b.declaredBondMatrix.empty()) e.t(p + "declaredBondMatrix", std::move(b.declaredBondMatrix));
  if (!b.contactConditioning.empty()) {
    e.t(p + "contactConditioning", std::move(b.contactConditioning)); e.t(p + "contactThreshold", std::move(b.contactThreshold));
  }
  if (!b.contactState.empty()) e.t(p + "contactState", std::move(b.contactState));
  if (!b.tokenDistanceRestraint.empty()) {
    e.t(p + "tokenDistanceRestraint", std::move(b.tokenDistanceRestraint));
    e.t(p + "tokenPairPocketRestraint", std::move(b.tokenPairPocketRestraint));
  }
  if (b.ligandSpans.empty()) e.empty(p + "ligandSpans");
  for (size_t k = 0; k < b.ligandSpans.size(); ++k) {
    const auto& s = b.ligandSpans[k];
    std::string q = p + "ligandSpans." + std::to_string(k);
    e.m(q + ".from", s.from); e.m(q + ".count", s.count);
    addBonds(e, q + ".bonds", s.bonds);
  }
  if (b.modifiedSpans.empty()) e.empty(p + "modifiedSpans");
  for (size_t k = 0; k < b.modifiedSpans.size(); ++k) {
    const auto& s = b.modifiedSpans[k];
    std::string q = p + "modifiedSpans." + std::to_string(k);
    e.m(q + ".from", s.from); e.m(q + ".count", s.count); e.m(q + ".residue", s.residue);
    if (s.atoms.empty()) e.empty(q + ".atoms");
    for (size_t j = 0; j < s.atoms.size(); ++j) {
      const auto& a = s.atoms[j];
      std::string r = q + ".atoms." + std::to_string(j);
      e.m(r + ".element", a.element); e.m(r + ".charge", a.charge); e.flag(r + ".leaving", a.leaving);
      e.m(r + ".x", a.x); e.m(r + ".y", a.y); e.m(r + ".z", a.z);
      if (a.componentSlot >= 0) e.m(r + ".componentSlot", a.componentSlot);
    }
    addBonds(e, q + ".bonds", s.bonds);
    if (s.oneToken) e.flag(q + ".oneToken", true);
    if (s.standard) e.flag(q + ".standard", true);
  }
  e.i(p + "residueOfToken", b.residueOfToken);
  e.t(p + "chainOfResidue", b.chainOfResidue);
  e.i(p + "isDna", b.isDna); e.i(p + "isRna", b.isRna); e.i(p + "isLigand", b.isLigand); e.i(p + "isModified", b.isModified);
  addGather(e, p + "tokenAtomsToQueries", std::move(b.tokenAtomsToQueries));
  addGather(e, p + "queriesToKeys", std::move(b.queriesToKeys));
  addGather(e, p + "queriesToTokenAtoms", std::move(b.queriesToTokenAtoms));
  addGather(e, p + "tokensToQueries", std::move(b.tokensToQueries));
  addGather(e, p + "tokensToKeys", std::move(b.tokensToKeys));
  addGather(e, p + "tokenAtomsToPseudoBeta", std::move(b.tokenAtomsToPseudoBeta));
  e.i(p + "features.residueIndex", b.residueIndex); e.i(p + "features.tokenIndex", std::move(b.tokenIndex));
  e.i(p + "features.asymId", b.asymId);
  if (keepStructural) { e.i(p + "features.entityId", b.entityId); e.i(p + "features.symId", b.symId); }
  else { e.i(p + "features.entityId", std::move(b.entityId)); e.i(p + "features.symId", std::move(b.symId)); }
  if (!b.msaSource.empty()) e.i(p + "msaSource", std::move(b.msaSource));
  if (!b.msaPaired.empty() && !b.msaPairedBits) e.i(p + "msaPaired", std::move(b.msaPaired));
  if (b.numMsa > 0) e.m(p + "numMsa", b.numMsa);
}

}  // namespace lf
