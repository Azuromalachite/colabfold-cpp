// The RFD4-Proteina featuriser in C++: a condition spec in, the port's input directory out, with
// no JavaScript anywhere on the path.
//
//     cpp/rfd4p/featurise/rfd4p-featurise <out dir> --spec=<job.json> --weights=<dir>
//                                          [--seed=N] [--step=N] [--length=N] [--generate]
//
// 🔴 IT IS HELD TO THE SAME BYTES AS `export_input.mjs`, NOT TO A TOLERANCE. The JavaScript
// exporter drives the page's own `shared/rfd4p/` and stays as the reference; this writes the same
// `model.idx` and `model.bin`, entry by entry, and `gate.py`'s `featurise` arm fails on a single
// differing float. That bar is `cpp/featurise`'s and it is the only one worth having: a
// featuriser that merely agrees closely is a second, slightly different model.
//
// 🔴 AND THAT BAR IS WHY `jsmath.h` CARRIES V8's log AND exp. `get_time_embedding` is
// `exp(-log(2000) / (half - 1) * i)` a channel, and glibc's own log and exp differ from V8's on
// 2.6% and 7.2% of arguments - so a featuriser built on the system libm cannot be held to bytes,
// however right its structure.
//
// WHAT IS COVERED: a condition spec - segments of protein, DNA or RNA, fixed or ranged in length,
// in one chain or several, with its conditioning - and an input STRUCTURE (an mmCIF, binary CIF or
// .cif.zst, annotated or raw: cif.h, bcif.h, fresh.h, with the CCD bond tables and the chirality
// templates), so `cf-rfd4p --job=<spec>` needs no JavaScript for any job (rfd4p/gate.py folds forty).
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef _WIN32
#include <sys/types.h>
#endif

#if defined(__CUDACC__)
#undef RFD4P_FEAT_X86_AVX2
#define RFD4P_FEAT_X86_AVX2 0
#elif !defined(RFD4P_FEAT_X86_AVX2)
#if (defined(__x86_64__) || defined(_M_X64)) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define RFD4P_FEAT_X86_AVX2 1
#else
#define RFD4P_FEAT_X86_AVX2 0
#endif
#endif
#if RFD4P_FEAT_X86_AVX2
#include <immintrin.h>
#endif

#include "../../featurise/json.h"
#include "../../featurise/jsmath.h"
#include "../../featurise/zstd.h"
#include "../../featurise/blob.h"
#include "../../featurise/checkpoint.h"
#include "../../featurise/weights_dir.h"
#include "../../featurise/run_flags.h"
#include "yaml.h"
#include "contig.h"
#include "selection.h"
#include "conditions.h"
#include "../src/schedule.h"
#include "../src/metrics_tags.h"
#include "invariants.h"
#include "atoms.h"
#include "chirality.h"
#include "cif.h"
#include "tables.inc"

namespace rfd4p {
namespace featurise {

using std::string;
using std::vector;

// ---------------------------------------------------------------- the bundle's own numbers
//
// Every width, every feature list and every embedding table comes from the bundle, never from a
// literal here: a dimension typed into this file is a dimension that stops agreeing the day the
// checkpoint changes, and the port's whole design is that the weights decide.
struct Config {
  vector<string> featsSeq, featsCondSeq, featsPairRepr, featsPairCond;
  int seqSepDim = 64, xtPairDistDim = 30, tEmbDim = 256, recycleDim = 1, latentZDim = 32;
  double xtPairDistMin = 0.1, xtPairDistMax = 3.0;
  bool noiseAlignChirality = true;
  bool noiseAlignChiralityTranslate = false;
};

// ---------------------------------------------------------------- the batch
//
// 🔴 ONLY WHAT THE FEATURES READ. The reference's `convertToProteinaBatch` emits eighty keys and
// the four feature builders read sixty-five of them; the rest reach the model through nothing on
// this path. Each field here carries the reference's own INITIALISATION value, because for a spec
// input most of them are never written and the init value IS the feature - `element` is -1 and
// `condition_index` is 1 by that route, not by anybody's choice.
struct Batch {
  int n = 0;
  // 🔴 THESE ELEVEN ARE THE STRUCTURE PATH'S, AND A CONTIG LEAVES THEM AT THEIR FILL. On the
  // spec path `convertToProteinaBatch` is a no-op over all of them, which is why they were
  // absent until a real structure had to go through: `residue_type` is `<M>` for every token,
  // `coords` is zero because there are none, and `is_resolved_mask` is false because nothing
  // was observed. A field a contig never writes is still a field the model reads.
  vector<int> residueType, tokIdx, insertionSourceIdx;  // [n]
  vector<uint8_t> isResolvedMask;                       // [n]
  vector<float> lossWeight;                             // [n]
  vector<float> coords, coordsNm;                       // [n, 37, 3]
  vector<int> groundTruthElement;                       // [n, 37]
  vector<int> incidentBondTypeCounts;                   // [n, 37, 10]
  vector<uint8_t> conditionIndex;                       // [n, 37]  fill 1
  vector<int> tetrahedralVertices;                      // [n, 4]
  float centroidWithoutCond[3] = {0, 0, 0};
  double centerShift[3] = {0, 0, 0};                    // the centroid `centerAndFeaturizeCentroid` subtracted
  vector<uint8_t> paddingMask;              // [n]  all 1
  vector<int> tokenType;                    // [n]
  vector<int> moleculeIid, moleculeEntityId, chainIid, indexGroup;
  vector<uint8_t> supportsLocalLatent, isInContextConditioning, coordCondMask;
  vector<int> conditionSequence;            // [n]  residue_type of the conditioned sequence
  vector<int> secondaryStructure;           // [n]
  vector<int> cathLabel;                    // [n, 3], -1 where unset
  vector<float> seqProb;                    // [28, n], NaN where unknown

  vector<uint8_t> atom37Mask;               // [n, 37]
  vector<int> element, charge, rasaBinned, hbond, pistack, pication, saltbridge, hydrophobic;
  vector<int> metalCoord, hotspot, coordGroup;
  vector<float> condCoord, condInternalCoord;   // [n, 37, 3]  NaN
  vector<float> chainCentroid;                  // [n, 3]      NaN
  vector<float> chirality;                      // [n, 18]
  vector<int> chiralFrameAtoms, chiralSlotOwner;
  vector<int> naSsState, naSsStateMask;

  vector<uint8_t> bondMask, isAromatic;         // [n, n]
  vector<int> bondOrder;                        // [n, n]
  vector<int8_t> canonicalPolymerOrdering;      // [n, n]
  vector<int> tokenBondPathLength;              // [n, n]
  vector<int> naSsPair, naSsPairMask;           // [n, n]

  void resize(int tokens, bool initTokenBonds = true) {
    n = tokens;
    const size_t t = tokens, a = t * 37, p = t * t;
    residueType.assign(t, 0);          // 0 is `<M>`
    tokIdx.assign(t, 0);
    insertionSourceIdx.assign(t, -1);
    isResolvedMask.assign(t, 0);
    lossWeight.assign(t, 1.0f);
    coords.assign(a * 3, 0.f);
    coordsNm.assign(a * 3, 0.f);
    groundTruthElement.assign(a, 0);
    incidentBondTypeCounts.assign(a * 10, 0);
    conditionIndex.assign(a, 1);
    tetrahedralVertices.assign(t * 4, 0);
    centroidWithoutCond[0] = centroidWithoutCond[1] = centroidWithoutCond[2] = std::nanf("");
    paddingMask.assign(t, 1);
    tokenType.assign(t, tables::TT_PROTEIN);
    moleculeIid.assign(t, 0);
    moleculeEntityId.assign(t, 1);    // the inference remap, not a count
    chainIid.assign(t, 0);
    indexGroup.assign(t, 0);
    supportsLocalLatent.assign(t, 1);
    isInContextConditioning.assign(t, 0);
    coordCondMask.assign(t, 0);
    conditionSequence.assign(t, 0);   // 0 is `<M>`
    secondaryStructure.assign(t, 0);
    cathLabel.assign(t * 3, -1);
    seqProb.assign(28 * t, std::nanf(""));
    atom37Mask.assign(a, 0);
    element.assign(a, -1);
    charge.assign(a, 0);
    rasaBinned.assign(a, 0);
    hbond.assign(a, 0);
    pistack.assign(a, 0);
    pication.assign(a, 0);
    saltbridge.assign(a, 0);
    hydrophobic.assign(a, 0);
    metalCoord.assign(a, 0);
    hotspot.assign(a, 0);
    coordGroup.assign(a, -1);
    condCoord.assign(a * 3, std::nanf(""));
    condInternalCoord.assign(a * 3, std::nanf(""));
    chainCentroid.assign(t * 3, std::nanf(""));
    chirality.assign(t * 18, 0.f);
    chiralFrameAtoms.clear();   // sized by the caller that has F
    chiralSlotOwner.assign(t * 6, -1);
    naSsState.assign(t, 0);
    naSsStateMask.assign(t, 0);
    if (initTokenBonds) {
      bondMask.assign(p, 0);
      isAromatic.assign(p, 0);
      bondOrder.assign(p, 0);
      canonicalPolymerOrdering.assign(p, 0);
      tokenBondPathLength.assign(p, 0);
    }
    naSsPair.assign(p, 0);
    naSsPairMask.assign(p, 0);
  }
};

// ---------------------------------------------------------------- the features
//
// `get_time_embedding` (max_positions 2000): `[sin, cos]` over `dim / 2` geometric frequencies.
// Every rounding is where the reference's is - `Math.fround` at the product and at the frequency,
// doubles everywhere else - because this is compared as bytes.
inline vector<float> timeEmbeddingFreqs(int dim) {
  if (dim < 0 || (dim & 1) != 0) throw std::runtime_error("timeEmbedding: dim must be a non-negative even integer");
  const int half = dim >> 1;
  vector<float> freqs((size_t)half);
  if (half == 0) return freqs;
  const double scale = half > 1 ? lf::jsmath::log(2000.0) / (half - 1) : 0.0;
  for (int i = 0; i < half; ++i) {
    freqs[(size_t)i] = (float)lf::jsmath::exp((float)(-scale * i));
  }
  return freqs;
}

inline void fillTimeEmbedding(double t, int dim, const float* freqs, float* out) {
  const int half = dim >> 1;
  const float tt = (float)(t * 2000.0);
  for (int i = 0; i < half; ++i) {
    const float a = (float)((double)tt * freqs[i]);
    out[i] = (float)lf::jsmath::sin(a);
    out[half + i] = (float)lf::jsmath::cos(a);
  }
}

inline vector<float> timeEmbedding(double t, int dim) {
  const vector<float> freqs = timeEmbeddingFreqs(dim);
  vector<float> out((size_t)dim);
  fillTimeEmbedding(t, dim, freqs.data(), out.data());
  return out;
}


// ---------------------------------------------------------------- the weights this needs
//
// Four embedding tables and three CATH ones, read out of the SAME `model.idx`/`model.bin` the port
// reads. There is no second weight format and no second reader: the exporter writes one and both
// the featuriser and the fold read it.
struct Weights {
  std::unordered_map<string, std::pair<size_t, size_t>> index;   // name -> (offset, count)
  vector<float> blob;
  std::pair<const float*, size_t> slice(const string& name) const {
    auto it = index.find(name);
    if (it == index.end()) {
      fprintf(stderr, "the weights have no %s\n", name.c_str());
      exit(1);
    }
    return {blob.data() + it->second.first, it->second.second};
  }
  const float* operator()(const string& name) const { return slice(name).first; }
  bool has(const string& name) const { return index.count(name) > 0; }
};

// The same tensors from af3-any-model's rfd4p.<storage>.bin.zst (NVIDIA's state dict, each `a.b.c` scope `a.b`, name
// `c`): streamed, and left as soon as every one is found. Too small to be coded (converters/quantise.py), they are
// float32, or float16 in the int8 and fp16 storages; a coded one is refused rather than read as if it were not.
inline Weights readBlobWeights(const string& dir, const std::set<string>& wanted) {
  Weights w;
  const string path = lf::checkpointPath(dir);
  std::set<string> missing = wanted;
  auto key = [](const lf::BlobRecord& r) { return r.scope + "." + r.name; };
  lf::forEachBlobRecord(path, [&](const lf::BlobRecord& r) { return missing.count(key(r)) > 0; },
                        [&](const lf::BlobRecord& r, const string& payload) {
    if (!missing.count(key(r))) return true;
    std::vector<float> v;            // (a coded tensor's payload is int8, its scales a record of their own: refused)
    try { v = lf::blobFloats(r, payload, path); }
    catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); exit(1); }
    const size_t at = w.blob.size(), elements = v.size();
    w.blob.insert(w.blob.end(), v.begin(), v.end());
    w.index["w/" + key(r)] = {at, elements};
    missing.erase(key(r));
    return !missing.empty();
  });
  if (!missing.empty()) { fprintf(stderr, "%s has no %s\n", path.c_str(), missing.begin()->c_str()); exit(1); }
  return w;
}

// Portable 64-bit binary seek: `fseek` takes a 32-bit `long` on Windows LLP64 (and 32-bit POSIX),
// silently truncating or negating byte offsets >= 2 GiB (element offset >= 536870912).
inline int seekFile64(FILE* fp, int64_t byteOffset) {
  if (byteOffset < 0) return -1;
#ifdef _WIN32
  return _fseeki64(fp, byteOffset, SEEK_SET);
#else
  if (static_cast<uint64_t>(byteOffset) >
      static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
    errno = EOVERFLOW;
    return -1;
  }
  return fseeko(fp, static_cast<off_t>(byteOffset), SEEK_SET);
#endif
}

inline int64_t fileSize64(FILE* fp) {
#ifdef _WIN32
  if (_fseeki64(fp, 0, SEEK_END) != 0) return -1;
  return _ftelli64(fp);
#else
  if (fseeko(fp, 0, SEEK_END) != 0) return -1;
  const off_t sz = ftello(fp);
  return sz < 0 ? -1 : static_cast<int64_t>(sz);
#endif
}

inline Weights readWeights(const string& dir, const std::set<string>& wanted) {
  Weights w;
  FILE* idx = fopen((dir + "/model.idx").c_str(), "r");
  if (!idx) { fprintf(stderr, "no %s/model.idx\n", dir.c_str()); exit(1); }
  // 🔴 LINE BY LINE, NOT `fscanf` OVER THE WHOLE FILE. A `m meta/<key> <value>` line has THREE
  // fields where a tensor line has four, so a four-field scan swallows the next line's `t` as a
  // length, fails, and stops - with the real tensors still ahead of it. The symptom was "the
  // weights have no <name>" for a name that is plainly in the index.
  char line[1024], kind[8], name[512];
  long long off, len;
  vector<std::pair<string, std::pair<long long, long long>>> keep;
  std::set<string> seen;
  size_t total = 0;
  while (fgets(line, sizeof line, idx)) {
    if (sscanf(line, "%7s %511s %lld %lld", kind, name, &off, &len) != 4) continue;
    if (kind[0] != 't' || !wanted.count(name)) continue;
    if (off < 0 || len < 0 || len > 200000000LL ||
        off > (long long)(INT64_MAX / 4) - len ||
        (uint64_t)len > (uint64_t)(std::numeric_limits<size_t>::max() / 4) - (uint64_t)total) {
      fprintf(stderr, "invalid weight entry %s in %s/model.idx\n", name, dir.c_str());
      fclose(idx);
      exit(1);
    }
    if (!seen.insert(name).second) {
      fprintf(stderr, "duplicate weight entry %s in %s/model.idx\n", name, dir.c_str());
      fclose(idx);
      exit(1);
    }
    keep.push_back({name, {off, len}});
    total += (size_t)len;
  }
  fclose(idx);
  const string binPath = dir + "/model.bin";
  FILE* bin = fopen(binPath.c_str(), "rb");
  if (!bin) { fprintf(stderr, "no %s\n", binPath.c_str()); exit(1); }
  const int64_t binBytes = fileSize64(bin);
  if (binBytes < 0) {
    fclose(bin);
    fprintf(stderr, "cannot size %s\n", binPath.c_str());
    exit(1);
  }
  const uint64_t binFloats = static_cast<uint64_t>(binBytes) / 4;
  for (const auto& [n, where] : keep) {
    const uint64_t uoff = static_cast<uint64_t>(where.first);
    const uint64_t ulen = static_cast<uint64_t>(where.second);
    if (uoff > binFloats || ulen > binFloats - uoff) {
      fclose(bin);
      fprintf(stderr, "%s runs past %s\n", n.c_str(), binPath.c_str());
      exit(1);
    }
  }
  w.blob.resize(total);
  size_t at = 0;
  for (const auto& [n, where] : keep) {
    const int64_t byteOffset = static_cast<int64_t>(where.first) * 4;
    const size_t count = static_cast<size_t>(where.second);
    if (count > 0 &&
        (seekFile64(bin, byteOffset) != 0 ||
         fread(w.blob.data() + at, 4, count, bin) != count)) {
      fprintf(stderr, "%s runs past %s\n", n.c_str(), binPath.c_str());
      fclose(bin);
      exit(1);
    }
    w.index[n] = {at, count};
    at += count;
  }
  fclose(bin);
  return w;
}

// `recycleDepths` (shared/rfd4p/flow.js): `[width, depth]` bands over the steps, one depth a step,
// named by `tables::RECYCLE_SCHEDULES()` (generated from the JS table, never typed), or a bare
// number for one depth at every step.
//
// 🔴 A SHORTER RUN RESAMPLES THE BANDS, IT DOES NOT TAKE THEIR TAIL. The bands always expand to
// SIXTY entries whatever `nsteps` is, and are then read at `i * 60 / nsteps` - so two steps of `low`
// are its FIRST and THIRTY-FIRST entries, [4, 1], where a tail would give [1, 1]. Taking the tail
// runs the whole short schedule at the cheapest depth the long one ever reaches, which is a
// different model, not a cheaper one.
//
// 🔴 AND A PARTIAL RUN TAKES THE TAIL: `fullNsteps` is the run's whole length, the bands are laid
// over THAT, and the last `nsteps` depths are this run's - upstream's `recycle_depths`.
inline vector<int> recycleDepths(const string& name, int nsteps, int fullNsteps = -1) {
  if (nsteps < 0)
    throw std::runtime_error("recycleDepths: nsteps must be non-negative (got " + std::to_string(nsteps) + ")");
  if (fullNsteps < 0) fullNsteps = nsteps;
  if (!name.empty() && std::all_of(name.begin(), name.end(), [](char c) { return isdigit((unsigned char)c); })) {
    errno = 0;
    char* end = nullptr;
    const long long d = strtoll(name.c_str(), &end, 10);
    if (errno == ERANGE || end != name.c_str() + name.size() || d < 0 || d > INT_MAX) {
      fprintf(stderr, "recycle schedule '%s' must be an integer in [0, %d]\n", name.c_str(), INT_MAX);
      exit(1);
    }
    return vector<int>(nsteps, std::max(1, (int)d));
  }
  const vector<std::pair<int, int>>* bands = nullptr;
  for (const auto& [n, b] : tables::RECYCLE_SCHEDULES()) {
    if (n == name) bands = &b;
  }
  if (!bands) {
    fprintf(stderr, "unknown recycle schedule %s\n", name.c_str());
    exit(1);
  }
  vector<int> full;
  for (const auto& [width, depth] : *bands) {
    for (int i = 0; i < width; ++i) full.push_back(depth);
  }
  if ((int)full.size() != fullNsteps) {
    vector<int> resampled(fullNsteps);
    for (int i = 0; i < fullNsteps; ++i) {
      resampled[i] = full[std::min((int)full.size() - 1, (int)((long long)i * full.size() / fullNsteps))];
    }
    full = resampled;
  }
  if (fullNsteps < nsteps) {
    fprintf(stderr, "recycle schedule expands to %d, want %d\n", fullNsteps, nsteps);
    exit(1);
  }
  return vector<int>(full.end() - nsteps, full.end());
}

// ---------------------------------------------------------------- the four feature blocks
//
// Each is laid out from the bundle's own `feats_*` list, in that order, so a reordered list moves
// the columns rather than silently mixing them. The widths are the reference's.

inline void embedRow(const Weights& w, const string& name, int dim, int idx, float* dst) {
  const auto [table, count] = w.slice(name);
  if (dim <= 0 || idx < 0 || (size_t)idx >= count / (size_t)dim) {
    fprintf(stderr, "embedding index %d out of range for %s (rows=%zu, dim=%d)\n", idx, name.c_str(),
            dim > 0 ? count / (size_t)dim : 0, dim);
    exit(1);
  }
  for (int k = 0; k < dim; ++k) dst[k] = table[(size_t)idx * dim + k];
}

constexpr int TOKEN_TYPE_ATOMIZED = 3;

/** `trunkSeqFeatures` (`nn.init_repr_factory`): `[n, 897]` for the shipped checkpoint. */

// One sequence feature's width, which is all the row layout needs and what an offset into it
// (`chirOff`, the chirality block the sampler rewrites every step) is summed from.
inline int seqFeatureDim(const string& f, int latentZDim = 32) {
  if (f == "xt_bb_ca") return 3;
  if (f == "xt_local_latents") return latentZDim;
  if (f == "token_type") return 32;
  if (f == "sequence_probabilities") return 2 * 28;
  if (f == "cond_a37coors_nm" || f == "cond_a37coors_internal_nm") return 148;
  if (f == "rasa_binned") return 37;
  if (f == "secondary_structure") return 16;
  if (f == "hbond_modernized" || f == "pication") return 74;
  if (f == "pistack" || f == "saltbridge" || f == "hydrophobic" || f == "metal_coord" ||
      f == "hotspot" || f == "coord_group_seq") return 37;
  if (f == "na_ss_state") return 2;
  if (f == "atom_charge" || f == "atomic_element") return 16;
  if (f == "chirality") return 18;
  if (f == "chain_centroid_xyz") return 3;
  fprintf(stderr, "sequence feature '%s' not implemented\n", f.c_str());
  exit(1);
}

// `properRotation` and `jacobiEigen4` (shared/rfd4p/features.js): the rotation that best carries a
// chiral frame's stored directions onto the observed ones, through the 4x4 quaternion matrix's
// largest eigenvector. Doubles throughout, as the reference's are; src/chirality.cuh is the
// device twin the sampler runs every step.
inline std::array<double, 9> properRotation(const double* C) {
  const double Sxx = C[0], Sxy = C[1], Sxz = C[2], Syx = C[3], Syy = C[4], Syz = C[5], Szx = C[6],
               Szy = C[7], Szz = C[8];
  double A[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
                    {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                    {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
                    {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
  double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = 0;
    for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) off += A[p][q] * A[p][q];
    if (off < 1e-30) break;
    for (int p = 0; p < 4; ++p) {
      for (int q = p + 1; q < 4; ++q) {
        if (std::fabs(A[p][q]) < 1e-300) continue;
        const double theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        // `Math.sign(theta || 1)`: a zero theta takes the positive branch.
        const double sgn = theta == 0 ? 1.0 : (theta > 0 ? 1.0 : -1.0);
        const double t = sgn / (std::fabs(theta) + std::sqrt(theta * theta + 1));
        const double c = 1 / std::sqrt(t * t + 1);
        const double sn = t * c;
        for (int k = 0; k < 4; ++k) {
          const double akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - sn * akq;
          A[k][q] = sn * akp + c * akq;
        }
        for (int k = 0; k < 4; ++k) {
          const double apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - sn * aqk;
          A[q][k] = sn * apk + c * aqk;
        }
        for (int k = 0; k < 4; ++k) {
          const double vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - sn * vkq;
          V[k][q] = sn * vkp + c * vkq;
        }
      }
    }
  }
  int best = 0;
  for (int i = 1; i < 4; ++i) if (A[i][i] > A[best][best]) best = i;
  const double w = V[0][best], x = V[1][best], y = V[2][best], z = V[3][best];
  const double Q[3][3] = {{w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)},
                          {2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)},
                          {2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z}};
  return {Q[0][0], Q[1][0], Q[2][0], Q[0][1], Q[1][1], Q[2][1], Q[0][2], Q[1][2], Q[2][2]};
}

// `alignChirality`: rotate each chiral frame's packed vectors onto the directions of its neighbours
// in the noisy CA state, and optionally shift them by the frame's noisy origin when `translate` is
// enabled (`noise_align_chirality_translate`).
inline vector<float> alignedChirality(const Batch& b, const vector<float>& xBb,
                                      bool translate = false) {
  const int n = b.n, S = 6;
  if (n < 0)
    throw std::runtime_error("alignedChirality: batch token count " + std::to_string(n) + " is negative");
  const size_t nu = (size_t)n;
  const size_t totalSlots = nu * S;
  if (b.paddingMask.size() < nu)
    throw std::runtime_error("alignedChirality: paddingMask has " + std::to_string(b.paddingMask.size()) +
                             " entries, expected at least " + std::to_string(nu));
  if (xBb.size() < nu * 3)
    throw std::runtime_error("alignedChirality: xBb has " + std::to_string(xBb.size()) +
                             " floats, expected at least " + std::to_string(nu * 3));
  if (b.chirality.size() < nu * 18)
    throw std::runtime_error("alignedChirality: chirality has " + std::to_string(b.chirality.size()) +
                             " floats, expected at least " + std::to_string(nu * 18));
  if (b.chiralSlotOwner.size() < totalSlots)
    throw std::runtime_error("alignedChirality: chiralSlotOwner has " + std::to_string(b.chiralSlotOwner.size()) +
                             " entries, expected at least " + std::to_string(totalSlots));
  vector<float> out(b.chirality.begin(), b.chirality.end());
  if (b.chiralFrameAtoms.empty()) return out;
  if (totalSlots == 0 || b.chiralFrameAtoms.size() % totalSlots != 0)
    throw std::runtime_error("alignedChirality: chiralFrameAtoms size (" +
                             std::to_string(b.chiralFrameAtoms.size()) +
                             ") must be a multiple of n * 6 (" + std::to_string(totalSlots) + ")");
  const size_t F = b.chiralFrameAtoms.size() / totalSlots;
  if (F < 2)
    throw std::runtime_error("alignedChirality: chiralFrameAtoms frame width (" + std::to_string(F) +
                             ") must be at least 2");
  const size_t K = F - 2;
  vector<int> frameIdx(totalSlots, -1);
  vector<std::array<double, 9>> rotations;
  vector<std::array<double, 3>> origins;
  for (int ci = 0; ci < n; ++ci) {
    if (!b.paddingMask[ci]) continue;
    for (int sl = 0; sl < S; ++sl) {
      const size_t fr = ((size_t)ci * S + sl) * F;
      if (b.chiralFrameAtoms[fr] < 0) continue;
      const int o0 = b.chiralFrameAtoms[fr], o1 = b.chiralFrameAtoms[fr + 1];
      if (o0 < 0 || o0 >= n || o1 < 0 || o1 >= n) continue;
      const double ox = ((double)xBb[(size_t)o0 * 3] + xBb[(size_t)o1 * 3]) / 2;
      const double oy = ((double)xBb[(size_t)o0 * 3 + 1] + xBb[(size_t)o1 * 3 + 1]) / 2;
      const double oz = ((double)xBb[(size_t)o0 * 3 + 2] + xBb[(size_t)o1 * 3 + 2]) / 2;
      double C[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
      for (size_t k = 0; k < K; ++k) {
        const int nb = b.chiralFrameAtoms[fr + 2 + k];
        if (nb < 0 || nb >= n) continue;
        const double sv[3] = {b.chirality[(size_t)nb * 18 + sl * 3],
                              b.chirality[(size_t)nb * 18 + sl * 3 + 1],
                              b.chirality[(size_t)nb * 18 + sl * 3 + 2]};
        double tx = xBb[(size_t)nb * 3] - ox, ty = xBb[(size_t)nb * 3 + 1] - oy, tz = xBb[(size_t)nb * 3 + 2] - oz;
        const double norm = std::max(lf::jsmath::hypot({tx, ty, tz}), 1e-8);
        tx /= norm;
        ty /= norm;
        tz /= norm;
        const double tv[3] = {tx, ty, tz};
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) C[i * 3 + j] += sv[i] * tv[j];
      }
      frameIdx[(size_t)ci * S + sl] = (int)rotations.size();
      rotations.push_back(properRotation(C));
      origins.push_back({ox, oy, oz});
    }
  }
  if (!rotations.empty()) {
    for (int i = 0; i < n; ++i) {
      for (int sl = 0; sl < S; ++sl) {
        const int owner = b.chiralSlotOwner[(size_t)i * S + sl];
        if (owner < 0 || (size_t)owner >= totalSlots) continue;
        const int fIdx = frameIdx[(size_t)owner];
        if (fIdx < 0) continue;
        const auto& R = rotations[(size_t)fIdx];
        const auto& orig = origins[(size_t)fIdx];
        const size_t o = (size_t)i * 18 + sl * 3;
        const double v[3] = {b.chirality[o], b.chirality[o + 1], b.chirality[o + 2]};
        for (int j = 0; j < 3; ++j) {
          const double rot = v[0] * R[j] + v[1] * R[3 + j] + v[2] * R[6 + j];
          out[o + j] = (float)(translate ? rot + orig[j] : rot);
        }
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    if (!b.paddingMask[i]) std::fill(out.begin() + (size_t)i * 18, out.begin() + (size_t)i * 18 + 18, 0.f);
  }
  return out;
}

inline vector<float> seqFeatures(const Batch& b, const Config& cfg, const Weights& w,
                                 const vector<float>& xBb, const vector<float>& xLl, int& dimOut,
                                 const vector<int>& crdUniq = {},
                                 const vector<int>& crdPerm = {}) {
  const int n = b.n;
  enum class SeqKind : uint8_t {
    XtBbCa, XtLocalLatents, TokenType, SequenceProbs, CondA37CoorsNm, CondA37CoorsInternalNm,
    RasaBinned, SecondaryStructure, HbondModernized, Pication, Pistack, Saltbridge, Hydrophobic,
    MetalCoord, Hotspot, NaSsState, AtomCharge, AtomicElement, CoordGroupSeq, Chirality,
    ChainCentroidXyz
  };
  struct SeqBlock {
    SeqKind kind;
    int dim;
    string weightName;
    const float* table = nullptr;
    size_t rows = 0;
  };
  const string pre = "w/nn.init_repr_factory.feat_creators.";
  // Pass one sizes the row; pass two fills it. The reference builds a block list the same way.
  vector<SeqBlock> blocks;
  blocks.reserve(cfg.featsSeq.size());
  bool wantsChirality = false;
  int dim = 0;
  for (size_t idx = 0; idx < cfg.featsSeq.size(); ++idx) {
    const string& f = cfg.featsSeq[idx];
    const int d = seqFeatureDim(f, cfg.latentZDim);
    SeqBlock blk{};
    blk.dim = d;
    if (f == "xt_bb_ca") blk.kind = SeqKind::XtBbCa;
    else if (f == "xt_local_latents") blk.kind = SeqKind::XtLocalLatents;
    else if (f == "token_type") {
      blk.kind = SeqKind::TokenType;
      blk.weightName = pre + std::to_string(idx) + ".embedding.weight";
    } else if (f == "sequence_probabilities") blk.kind = SeqKind::SequenceProbs;
    else if (f == "cond_a37coors_nm") blk.kind = SeqKind::CondA37CoorsNm;
    else if (f == "cond_a37coors_internal_nm") blk.kind = SeqKind::CondA37CoorsInternalNm;
    else if (f == "rasa_binned") blk.kind = SeqKind::RasaBinned;
    else if (f == "secondary_structure") {
      blk.kind = SeqKind::SecondaryStructure;
      blk.weightName = pre + std::to_string(idx) + ".ss_embedding.weight";
    } else if (f == "hbond_modernized") blk.kind = SeqKind::HbondModernized;
    else if (f == "pication") blk.kind = SeqKind::Pication;
    else if (f == "pistack") blk.kind = SeqKind::Pistack;
    else if (f == "saltbridge") blk.kind = SeqKind::Saltbridge;
    else if (f == "hydrophobic") blk.kind = SeqKind::Hydrophobic;
    else if (f == "metal_coord") blk.kind = SeqKind::MetalCoord;
    else if (f == "hotspot") blk.kind = SeqKind::Hotspot;
    else if (f == "na_ss_state") blk.kind = SeqKind::NaSsState;
    else if (f == "atom_charge") {
      blk.kind = SeqKind::AtomCharge;
      blk.weightName = pre + std::to_string(idx) + ".embedding.weight";
    } else if (f == "atomic_element") {
      blk.kind = SeqKind::AtomicElement;
      blk.weightName = pre + std::to_string(idx) + ".embedding.weight";
    } else if (f == "coord_group_seq") blk.kind = SeqKind::CoordGroupSeq;
    else if (f == "chirality") {
      blk.kind = SeqKind::Chirality;
      wantsChirality = true;
    } else if (f == "chain_centroid_xyz") blk.kind = SeqKind::ChainCentroidXyz;
    blocks.push_back(std::move(blk));
    dim += d;
  }
  dimOut = dim;
  vector<float> data((size_t)n * dim, 0.f);

  std::unordered_map<int, int> crdMap;
  vector<int> crdLut;
  bool useCrdLut = false;
  if (!crdPerm.empty() && !crdUniq.empty()) {
    const size_t cnt = std::min(crdUniq.size(), crdPerm.size());
    int minG = INT32_MAX, maxG = INT32_MIN;
    for (size_t k = 0; k < cnt; ++k) {
      if (crdUniq[k] < minG) minG = crdUniq[k];
      if (crdUniq[k] > maxG) maxG = crdUniq[k];
    }
    if (minG >= 0 && maxG <= 4095) {
      useCrdLut = true;
      crdLut.assign((size_t)maxG + 1, -1);
      for (size_t k = 0; k < cnt; ++k) crdLut[(size_t)crdUniq[k]] = crdPerm[k];
    } else {
      crdMap.reserve(cnt);
      for (size_t k = 0; k < cnt; ++k) crdMap.emplace(crdUniq[k], crdPerm[k]);
    }
  }
  auto embedCached = [&](SeqBlock& blk, int embDim, int idxVal, float* dst) {
    if (!blk.table) {
      const auto [tbl, count] = w.slice(blk.weightName);
      blk.table = tbl;
      blk.rows = embDim > 0 ? count / (size_t)embDim : 0;
    }
    if (embDim <= 0 || idxVal < 0 || (size_t)idxVal >= blk.rows) {
      fprintf(stderr, "embedding index %d out of range for %s (rows=%zu, dim=%d)\n", idxVal,
              blk.weightName.c_str(), blk.rows, embDim);
      exit(1);
    }
    memcpy(dst, blk.table + (size_t)idxVal * (size_t)embDim, (size_t)embDim * sizeof(float));
  };

  vector<float> alignedChirBuf;
  const float* chirPtr = b.chirality.data();
  if (wantsChirality && cfg.noiseAlignChirality) {
    alignedChirBuf = alignedChirality(b, xBb, cfg.noiseAlignChiralityTranslate);
    chirPtr = alignedChirBuf.data();
  }
  for (int i = 0; i < n; ++i) {
    if (!b.paddingMask[i]) continue;
    size_t off = (size_t)i * dim;
    for (SeqBlock& blk : blocks) {
      float* d = data.data() + off;
      switch (blk.kind) {
        case SeqKind::XtBbCa:
          for (int k = 0; k < 3; ++k) d[k] = xBb[(size_t)i * 3 + k];
          break;
        case SeqKind::XtLocalLatents:
          memcpy(d, xLl.data() + (size_t)i * (size_t)cfg.latentZDim,
                 (size_t)cfg.latentZDim * sizeof(float));
          break;
        case SeqKind::TokenType:
          embedCached(blk, 32, b.tokenType[i], d);
          break;
        case SeqKind::SequenceProbs:
          for (int c = 0; c < 28; ++c) {
            const float p = b.seqProb[(size_t)c * n + i];
            const bool known = !std::isnan(p);
            d[c] = known ? p : 0.f;
            d[28 + c] = known ? 1.f : 0.f;
          }
          break;
        case SeqKind::CondA37CoorsNm:
          for (int a = 0; a < 37; ++a) {
            const size_t base = ((size_t)i * 37 + a) * 3;
            const bool known = std::isfinite(b.condCoord[base]) ||
                               std::isfinite(b.condCoord[base + 1]) ||
                               std::isfinite(b.condCoord[base + 2]);
            if (!known) continue;
            for (int k = 0; k < 3; ++k) {
              const float v = b.condCoord[base + k];
              d[a * 3 + k] = std::isnan(v) ? 0.f : v / 10.f;
            }
            d[111 + a] = 1.f;
          }
          break;
        case SeqKind::CondA37CoorsInternalNm:
          for (int a = 0; a < 37; ++a) {
            const int g = b.coordGroup[(size_t)i * 37 + a];
            if (g == -1 || g == 0) continue;            // UNKNOWN, ABSOLUTE
            const size_t base = ((size_t)i * 37 + a) * 3;
            for (int k = 0; k < 3; ++k) {
              const float v = b.condInternalCoord[base + k];
              d[a * 3 + k] = std::isnan(v) ? 0.f : v / 10.f;
            }
            d[111 + a] = 1.f;
          }
          break;
        case SeqKind::RasaBinned:
          for (int a = 0; a < 37; ++a) {
            d[a] = b.atom37Mask[(size_t)i * 37 + a] ? (float)b.rasaBinned[(size_t)i * 37 + a] : 0.f;
          }
          break;
        case SeqKind::SecondaryStructure:
          embedCached(blk, 16, b.secondaryStructure[i], d);
          break;
        case SeqKind::HbondModernized:
        case SeqKind::Pication: {
          const vector<int>& ann = blk.kind == SeqKind::HbondModernized ? b.hbond : b.pication;
          for (int k = 0; k < 37; ++k) {
            if (!b.atom37Mask[(size_t)i * 37 + k]) continue;
            const int v = ann[(size_t)i * 37 + k];
            d[k] = (v == 1 || v == 3) ? 1.f : 0.f;
            d[37 + k] = (v == 2 || v == 3) ? 1.f : 0.f;
          }
          break;
        }
        case SeqKind::Pistack:
        case SeqKind::Saltbridge:
        case SeqKind::Hydrophobic:
        case SeqKind::MetalCoord:
        case SeqKind::Hotspot: {
          const vector<int>& ann = blk.kind == SeqKind::Pistack ? b.pistack
                                 : blk.kind == SeqKind::Saltbridge ? b.saltbridge
                                 : blk.kind == SeqKind::Hydrophobic ? b.hydrophobic
                                 : blk.kind == SeqKind::MetalCoord ? b.metalCoord : b.hotspot;
          for (int k = 0; k < 37; ++k) {
            if (!b.atom37Mask[(size_t)i * 37 + k]) continue;
            d[k] = ann[(size_t)i * 37 + k] != 0 ? 1.f : 0.f;
          }
          break;
        }
        case SeqKind::NaSsState:
          d[0] = (float)b.naSsState[i];
          d[1] = (float)b.naSsStateMask[i];
          break;
        case SeqKind::AtomCharge:
          if (b.tokenType[i] == TOKEN_TYPE_ATOMIZED) {
            const int cls = std::min(10, std::max(0, b.charge[(size_t)i * 37 + 1] + 4));
            embedCached(blk, 16, cls, d);
          }
          break;
        case SeqKind::AtomicElement:
          if (b.tokenType[i] == TOKEN_TYPE_ATOMIZED) {
            const int e = std::min(127, std::max(0, b.element[(size_t)i * 37 + 1]));
            embedCached(blk, 16, e, d);
          }
          break;
        case SeqKind::CoordGroupSeq:
          // 🔴 THE LABELS ARE PERMUTED, NOT THE ATOMS. A coordinate group's id is arbitrary - it
          // says only which atoms move together - so the reference relabels the groups every step
          // and the model must not learn to read the number. `-1` is not a group and is left.
          for (int k = 0; k < 37; ++k) {
            const int gid = b.coordGroup[(size_t)i * 37 + k];
            int mapped = gid;
            if (gid != -1) {
              if (useCrdLut) {
                if (gid >= 0 && (size_t)gid < crdLut.size() && crdLut[(size_t)gid] >= 0) mapped = crdLut[(size_t)gid];
              } else if (!crdMap.empty()) {
                const auto at = crdMap.find(gid);
                if (at != crdMap.end()) mapped = at->second;
              }
            }
            d[k] = (float)mapped;
          }
          break;
        case SeqKind::Chirality:
          memcpy(d, chirPtr + (size_t)i * 18, 18 * sizeof(float));
          break;
        case SeqKind::ChainCentroidXyz: {
          bool ok = true;
          for (int k = 0; k < 3; ++k) ok = ok && std::isfinite(b.chainCentroid[(size_t)i * 3 + k]);
          if (ok) for (int k = 0; k < 3; ++k) d[k] = b.chainCentroid[(size_t)i * 3 + k] / 10.f;
          break;
        }
      }
      off += (size_t)blk.dim;
    }
  }
  return data;
}

/** `trunkCondFeatures` (`nn.cond_factory`): `[n, 609]`, the same row on every token. */
struct CondPlan {
  enum class Kind : uint8_t { TimeBb, TimeLl, CathCode, RecycleRemaining };
  struct Block {
    Kind kind;
    int off;
    int dim;
    int cathSlot;
  };
  struct CathSlices {
    const float* tbl[3] = {nullptr, nullptr, nullptr};
    size_t rows[3] = {0, 0, 0};
  };
  vector<Block> blocks;
  vector<CathSlices> cathSlices;
  vector<Block> timeBlocks;
  int dim = 0;
  int tEmbDim = 0;
  int recycleDim = 1;
  int singleTimeBbOff = -1;
  int singleTimeLlOff = -1;
  bool allLive = true;

  static CondPlan build(const Batch& b, const Config& cfg, const Weights& w) {
    CondPlan p;
    p.tEmbDim = cfg.tEmbDim;
    p.recycleDim = cfg.recycleDim;
    p.blocks.reserve(cfg.featsCondSeq.size());
    const string pre = "w/nn.cond_factory.feat_creators.";
    vector<size_t> cathBlockIdx;
    int bbCount = 0, llCount = 0;
    for (size_t idx = 0; idx < cfg.featsCondSeq.size(); ++idx) {
      const string& f = cfg.featsCondSeq[idx];
      Block blk{};
      blk.off = p.dim;
      blk.cathSlot = -1;
      if (f == "time_emb_bb_ca") {
        blk.kind = Kind::TimeBb;
        blk.dim = cfg.tEmbDim;
        p.singleTimeBbOff = blk.off;
        ++bbCount;
        p.timeBlocks.push_back(blk);
      } else if (f == "time_emb_local_latents") {
        blk.kind = Kind::TimeLl;
        blk.dim = cfg.tEmbDim;
        p.singleTimeLlOff = blk.off;
        ++llCount;
        p.timeBlocks.push_back(blk);
      } else if (f == "cath_code") {
        blk.kind = Kind::CathCode;
        blk.dim = 96;
        blk.cathSlot = (int)cathBlockIdx.size();
        cathBlockIdx.push_back(idx);
      } else if (f == "recycle_remaining") {
        blk.kind = Kind::RecycleRemaining;
        blk.dim = cfg.recycleDim;
      } else {
        fprintf(stderr, "conditioning feature '%s' not implemented\n", f.c_str());
        exit(1);
      }
      p.blocks.push_back(blk);
      p.dim += blk.dim;
    }
    if (bbCount != 1) p.singleTimeBbOff = -1;
    if (llCount != 1) p.singleTimeLlOff = -1;
    p.cathSlices.resize(cathBlockIdx.size());
    const int n = b.n;
    for (int i = 0; i < n; ++i) {
      if (!b.paddingMask[i]) { p.allLive = false; continue; }
      for (size_t s = 0; s < cathBlockIdx.size(); ++s) {
        const char* which[3] = {".embedding_C.weight", ".embedding_A.weight", ".embedding_T.weight"};
        CathSlices& cs = p.cathSlices[s];
        for (int k = 0; k < 3; ++k) {
          if (!cs.tbl[k]) {
            const string nm = pre + std::to_string(cathBlockIdx[s]) + which[k];
            const auto [table, count] = w.slice(nm);
            cs.tbl[k] = table;
            cs.rows[k] = count / 32u;
          }
          const int idxVal = b.cathLabel[(size_t)i * 3 + k] + 1;
          if (idxVal < 0 || (size_t)idxVal >= cs.rows[k]) {
            const string nm = pre + std::to_string(cathBlockIdx[s]) + which[k];
            fprintf(stderr, "embedding index %d out of range for %s (rows=%zu, dim=%d)\n", idxVal,
                    nm.c_str(), cs.rows[k], 32);
            exit(1);
          }
        }
      }
    }
    return p;
  }
};

inline void initCondStatic(const Batch& b, const CondPlan& plan, int recycleRemaining,
                           vector<float>& buf) {
  const int n = b.n;
  const size_t total = (size_t)n * (size_t)plan.dim;
  buf.assign(total, 0.f);
  if (total == 0) return;
  const int recIdx = recycleRemaining >= 0 ? std::min(recycleRemaining, plan.recycleDim - 1) : -1;
  for (int i = 0; i < n; ++i) {
    if (!b.paddingMask[i]) continue;
    float* row = buf.data() + (size_t)i * (size_t)plan.dim;
    for (const CondPlan::Block& blk : plan.blocks) {
      if (blk.kind == CondPlan::Kind::CathCode) {
        const CondPlan::CathSlices& cs = plan.cathSlices[(size_t)blk.cathSlot];
        for (int k = 0; k < 3; ++k) {
          const int idxVal = b.cathLabel[(size_t)i * 3 + k] + 1;
          memcpy(row + blk.off + 32 * k, cs.tbl[k] + (size_t)idxVal * 32u, 32u * sizeof(float));
        }
      } else if (blk.kind == CondPlan::Kind::RecycleRemaining && recIdx >= 0) {
        row[blk.off + recIdx] = 1.f;
      }
    }
  }
}

inline void updateCondTime(const Batch& b, const CondPlan& plan, const float* eBb,
                           const float* eLl, float* buf) {
  const int n = b.n;
  if (n <= 0 || plan.dim <= 0 || plan.timeBlocks.empty()) return;
  const size_t stride = (size_t)plan.dim;
  const size_t embBytes = (size_t)plan.tEmbDim * sizeof(float);
  if (plan.singleTimeBbOff >= 0 && plan.singleTimeLlOff >= 0 && plan.timeBlocks.size() == 2) {
    const int offBb = plan.singleTimeBbOff;
    const int offLl = plan.singleTimeLlOff;
    if (plan.allLive) {
      float* row = buf;
      for (int i = 0; i < n; ++i, row += stride) {
        memcpy(row + offBb, eBb, embBytes);
        memcpy(row + offLl, eLl, embBytes);
      }
    } else {
      for (int i = 0; i < n; ++i) {
        if (!b.paddingMask[i]) continue;
        float* row = buf + (size_t)i * stride;
        memcpy(row + offBb, eBb, embBytes);
        memcpy(row + offLl, eLl, embBytes);
      }
    }
    return;
  }
  for (int i = 0; i < n; ++i) {
    if (!b.paddingMask[i]) continue;
    float* row = buf + (size_t)i * stride;
    for (const CondPlan::Block& blk : plan.timeBlocks) {
      memcpy(row + blk.off, blk.kind == CondPlan::Kind::TimeBb ? eBb : eLl, embBytes);
    }
  }
}

inline vector<float> condFeatures(const Batch& b, const Config& cfg, const Weights& w, double tBb,
                                  double tLl, int recycleRemaining, int& dimOut) {
  const CondPlan plan = CondPlan::build(b, cfg, w);
  dimOut = plan.dim;
  vector<float> data;
  initCondStatic(b, plan, recycleRemaining, data);
  if (b.n > 0 && !plan.timeBlocks.empty()) {
    const vector<float> freqs = timeEmbeddingFreqs(cfg.tEmbDim);
    vector<float> eBb((size_t)cfg.tEmbDim), eLl((size_t)cfg.tEmbDim);
    fillTimeEmbedding(tBb, cfg.tEmbDim, freqs.data(), eBb.data());
    fillTimeEmbedding(tLl, cfg.tEmbDim, freqs.data(), eLl.data());
    updateCondTime(b, plan, eBb.data(), eLl.data(), data.data());
  }
  return data;
}

#if RFD4P_FEAT_X86_AVX2
inline bool rfd4pHasAvx2() {
#if defined(__AVX2__)
  return true;
#else
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return supported;
#endif
}

__attribute__((target("avx2")))
inline void computeDistRowAvx2(int n, float xi, float yi, float zi,
                               const float* caX, const float* caY, const float* caZ,
                               const float* lim, int nLim, bool monotonicLimits,
                               float limMin, double invStep, int* rowBins) {
  const __m256 vxi = _mm256_set1_ps(xi);
  const __m256 vyi = _mm256_set1_ps(yi);
  const __m256 vzi = _mm256_set1_ps(zi);
  const float lim0 = nLim > 0 ? lim[0] : 0.f;
  const float limLast = nLim > 0 ? lim[nLim - 1] : 0.f;
  int j = 0;
  if (monotonicLimits && nLim >= 2 && nLim <= 64) {
    // Pure AVX2 branchless binning: zero float[8] spill, zero double casts, exact for every
    // IEEE-754 float (including NaN, +/-Inf, -0.0f, exact boundary ties, and duplicate limits)
    // because _CMP_LT_OQ evaluates (lim[k] < r) strictly and returns 0 for NaN.
    __m256 vLim[64];
    for (int k = 0; k < nLim; ++k) vLim[k] = _mm256_set1_ps(lim[k]);
    const __m256 vLim0 = vLim[0];
    const __m256 vLimLast = vLim[nLim - 1];
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vNLim = _mm256_set1_epi32(nLim);
    const int endK = nLim - 1;
    for (; j + 8 <= n; j += 8) {
      const __m256 dx = _mm256_sub_ps(vxi, _mm256_loadu_ps(caX + j));
      const __m256 dy = _mm256_sub_ps(vyi, _mm256_loadu_ps(caY + j));
      const __m256 dz = _mm256_sub_ps(vzi, _mm256_loadu_ps(caZ + j));
      const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                      _mm256_mul_ps(dz, dz));
      const __m256 vr = _mm256_sqrt_ps(d2);
      const __m256 mLast = _mm256_cmp_ps(vLimLast, vr, _CMP_LT_OQ);
      if (_mm256_movemask_ps(mLast) == 0xFF) {
        _mm256_storeu_si256((__m256i*)(rowBins + j), vNLim);
        continue;
      }
      const __m256 m0 = _mm256_cmp_ps(vLim0, vr, _CMP_LT_OQ);
      if (_mm256_movemask_ps(m0) == 0) {
        _mm256_storeu_si256((__m256i*)(rowBins + j), vZero);
        continue;
      }
      __m256i acc0 = _mm256_sub_epi32(vZero, _mm256_castps_si256(m0));
      __m256i acc1 = _mm256_sub_epi32(vZero, _mm256_castps_si256(mLast));
      __m256i acc2 = vZero;
      __m256i acc3 = vZero;
      int k = 1;
      for (; k + 4 <= endK; k += 4) {
        acc0 = _mm256_sub_epi32(acc0, _mm256_castps_si256(_mm256_cmp_ps(vLim[k], vr, _CMP_LT_OQ)));
        acc1 = _mm256_sub_epi32(acc1, _mm256_castps_si256(_mm256_cmp_ps(vLim[k + 1], vr, _CMP_LT_OQ)));
        acc2 = _mm256_sub_epi32(acc2, _mm256_castps_si256(_mm256_cmp_ps(vLim[k + 2], vr, _CMP_LT_OQ)));
        acc3 = _mm256_sub_epi32(acc3, _mm256_castps_si256(_mm256_cmp_ps(vLim[k + 3], vr, _CMP_LT_OQ)));
      }
      for (; k < endK; ++k) {
        acc0 = _mm256_sub_epi32(acc0, _mm256_castps_si256(_mm256_cmp_ps(vLim[k], vr, _CMP_LT_OQ)));
      }
      const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
      _mm256_storeu_si256((__m256i*)(rowBins + j), sum);
    }
  } else {
    for (; j + 8 <= n; j += 8) {
      const __m256 dx = _mm256_sub_ps(vxi, _mm256_loadu_ps(caX + j));
      const __m256 dy = _mm256_sub_ps(vyi, _mm256_loadu_ps(caY + j));
      const __m256 dz = _mm256_sub_ps(vzi, _mm256_loadu_ps(caZ + j));
      const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                      _mm256_mul_ps(dz, dz));
      const __m256 vr = _mm256_sqrt_ps(d2);
      float rBuf[8];
      _mm256_storeu_ps(rBuf, vr);
      for (int lane = 0; lane < 8; ++lane) {
        const float r = rBuf[lane];
        int bin = 0;
        if (!monotonicLimits || nLim <= 0) {
          while (bin < nLim && lim[bin] < r) ++bin;
        } else if (!(lim0 < r)) {
          bin = 0;
        } else if (limLast < r) {
          bin = nLim;
        } else {
          bin = (int)(((double)r - (double)limMin) * invStep);
          if (bin < 0) bin = 0;
          else if (bin >= nLim) bin = nLim - 1;
          while (bin > 0 && !(lim[bin - 1] < r)) --bin;
          while (bin < nLim && lim[bin] < r) ++bin;
        }
        rowBins[j + lane] = bin;
      }
    }
  }
  for (; j < n; ++j) {
    const float dx = xi - caX[j];
    const float dy = yi - caY[j];
    const float dz = zi - caZ[j];
    const float r = (float)std::sqrt((float)(dx * dx + dy * dy + dz * dz));
    int bin = 0;
    if (!monotonicLimits || nLim <= 0) {
      while (bin < nLim && lim[bin] < r) ++bin;
    } else if (!(lim0 < r)) {
      bin = 0;
    } else if (limLast < r) {
      bin = nLim;
    } else {
      bin = (int)(((double)r - (double)limMin) * invStep);
      if (bin < 0) bin = 0;
      else if (bin >= nLim) bin = nLim - 1;
      while (bin > 0 && !(lim[bin - 1] < r)) --bin;
      while (bin < nLim && lim[bin] < r) ++bin;
    }
    rowBins[j] = bin;
  }
}
#endif

struct PairPlan {
  enum class Kind : uint8_t {
    Dist, BondMask, IsAromatic, CanonicalPolymerOrdering, BondOrder, IndexGroupPair,
    MoleculeIdxPair, MoleculeEntityPair, TokenBondPathLength, NaSsPair
  };
  struct Block {
    Kind kind;
    int off;
    int dim;
  };
  vector<Block> blocks;
  vector<float> limits;
  int dim = 0;
  int seqSepDim = 64;
  bool monotonicLimits = false;
  float limMin = 0.f;
  double invStep = 0.0;
  bool hasDist = false;
  bool allUnique = true;
  int offDist = -1, offBondMask = -1, offIsAromatic = -1, offCanonical = -1, offBondOrder = -1;
  int offIdxGrp = -1, offMolIdx = -1, offMolEnt = -1, offPathLen = -1, offNaSs = -1;

  static PairPlan build(const Config& cfg) {
    if (cfg.xtPairDistDim < 3) throw std::runtime_error("xt_pair_dist_dim must be >= 3");
    PairPlan p;
    p.seqSepDim = cfg.seqSepDim;
    p.limits.resize((size_t)(cfg.xtPairDistDim - 1));
    for (int k = 0; k < cfg.xtPairDistDim - 1; ++k) {
      p.limits[(size_t)k] = (float)(cfg.xtPairDistMin +
                                    (cfg.xtPairDistMax - cfg.xtPairDistMin) * k / (cfg.xtPairDistDim - 2));
    }
    p.monotonicLimits = !p.limits.empty() && cfg.xtPairDistMax > cfg.xtPairDistMin &&
                        std::isfinite(p.limits.front()) && std::isfinite(p.limits.back());
    for (size_t k = 1; p.monotonicLimits && k < p.limits.size(); ++k) {
      if (!(p.limits[k - 1] <= p.limits[k])) p.monotonicLimits = false;
    }
    if (p.monotonicLimits) {
      p.limMin = p.limits.front();
      const double span = (double)p.limits.back() - (double)p.limMin;
      if (span > 0.0 && std::isfinite(span)) {
        p.invStep = (double)(p.limits.size() - 1) / span;
      } else {
        p.monotonicLimits = false;
      }
    }
    p.blocks.reserve(cfg.featsPairRepr.size());
    auto regOff = [&](int& slot, int off) {
      if (slot >= 0) p.allUnique = false;
      slot = off;
    };
    for (const string& f : cfg.featsPairRepr) {
      Block blk{};
      blk.off = p.dim;
      if (f == "xt_bb_ca_pair_dists" || f == "ca_coors_nm_pair_dists") {
        blk.kind = Kind::Dist; blk.dim = cfg.xtPairDistDim; p.hasDist = true;
        regOff(p.offDist, blk.off);
      } else if (f == "bond_mask") {
        blk.kind = Kind::BondMask; blk.dim = 1; regOff(p.offBondMask, blk.off);
      } else if (f == "is_aromatic") {
        blk.kind = Kind::IsAromatic; blk.dim = 1; regOff(p.offIsAromatic, blk.off);
      } else if (f == "canonical_polymer_ordering") {
        blk.kind = Kind::CanonicalPolymerOrdering; blk.dim = 1; regOff(p.offCanonical, blk.off);
      } else if (f == "bond_order") {
        blk.kind = Kind::BondOrder; blk.dim = 5; regOff(p.offBondOrder, blk.off);
      } else if (f == "index_group_pair") {
        blk.kind = Kind::IndexGroupPair; blk.dim = 1; regOff(p.offIdxGrp, blk.off);
      } else if (f == "molecule_idx_pair") {
        blk.kind = Kind::MoleculeIdxPair; blk.dim = 1; regOff(p.offMolIdx, blk.off);
      } else if (f == "molecule_entity_pair") {
        blk.kind = Kind::MoleculeEntityPair; blk.dim = 1; regOff(p.offMolEnt, blk.off);
      } else if (f == "token_bond_path_length") {
        blk.kind = Kind::TokenBondPathLength; blk.dim = cfg.seqSepDim; regOff(p.offPathLen, blk.off);
      } else if (f == "na_ss_pair") {
        blk.kind = Kind::NaSsPair; blk.dim = 2; regOff(p.offNaSs, blk.off);
      } else {
        fprintf(stderr, "pair feature '%s' not implemented\n", f.c_str());
        exit(1);
      }
      p.blocks.push_back(blk);
      p.dim += blk.dim;
    }
    return p;
  }

  void computeDistRow(int n, float xi, float yi, float zi,
                      const float* caX, const float* caY, const float* caZ,
                      int* rowBins) const {
    const int nLim = (int)limits.size();
    const float* lim = limits.data();
#if RFD4P_FEAT_X86_AVX2
    if (rfd4pHasAvx2()) {
      computeDistRowAvx2(n, xi, yi, zi, caX, caY, caZ, lim, nLim, monotonicLimits, limMin,
                         invStep, rowBins);
      return;
    }
#endif
    const float lim0 = nLim > 0 ? lim[0] : 0.f;
    const float limLast = nLim > 0 ? lim[nLim - 1] : 0.f;
    for (int j = 0; j < n; ++j) {
      const float dx = xi - caX[j];
      const float dy = yi - caY[j];
      const float dz = zi - caZ[j];
      const float r = (float)std::sqrt((float)(dx * dx + dy * dy + dz * dz));
      int bin = 0;
      if (!monotonicLimits || nLim <= 0) {
        while (bin < nLim && lim[bin] < r) ++bin;
      } else if (!(lim0 < r)) {
        bin = 0;
      } else if (limLast < r) {
        bin = nLim;
      } else {
        bin = (int)(((double)r - (double)limMin) * invStep);
        if (bin < 0) bin = 0;
        else if (bin >= nLim) bin = nLim - 1;
        while (bin > 0 && !(lim[bin - 1] < r)) --bin;
        while (bin < nLim && lim[bin] < r) ++bin;
      }
      rowBins[j] = bin;
    }
  }
};

// Both the layout and padding are fixed for the whole tensor, including streamed chunks.
inline bool useDensePairRows(const Batch& b, const PairPlan& p) {
  return p.allUnique && p.offBondMask >= 0 && p.offIsAromatic >= 0 && p.offCanonical >= 0 &&
         p.offBondOrder >= 0 && p.offIdxGrp >= 0 && p.offMolIdx >= 0 && p.offMolEnt >= 0 &&
         p.offPathLen >= 0 && p.offNaSs >= 0 &&
         std::find(b.paddingMask.begin(), b.paddingMask.end(), 0) == b.paddingMask.end();
}

inline void fillPairRow(const Batch& b, const PairPlan& plan, int i, bool skipDists,
                        const float* caX, const float* caY, const float* caZ,
                        int* rowBins, float* rowOut, bool denseRows = false) {
  const int n = b.n;
  const int dim = plan.dim;
  if (!b.paddingMask[i] || n <= 0 || dim <= 0) return;
  const bool useDist = !skipDists && plan.hasDist;
  if (useDist) {
    plan.computeDistRow(n, caX[i], caY[i], caZ[i], caX, caY, caZ, rowBins);
  }
  const size_t rowBase = (size_t)i * (size_t)n;
  const uint8_t* pad = b.paddingMask.data();
  const uint8_t* bondMaskRow = b.bondMask.data() + rowBase;
  const uint8_t* isAromRow = b.isAromatic.data() + rowBase;
  const int8_t* canonRow = b.canonicalPolymerOrdering.data() + rowBase;
  const int* bondOrderRow = b.bondOrder.data() + rowBase;
  const int* pathLenRow = b.tokenBondPathLength.data() + rowBase;
  const int* naSsPairRow = b.naSsPair.data() + rowBase;
  const int* naSsPairMaskRow = b.naSsPairMask.data() + rowBase;
  const int* idxGrp = b.indexGroup.data();
  const int* molIid = b.moleculeIid.data();
  const int* molEnt = b.moleculeEntityId.data();
  const int grpI = idxGrp[i];
  const int molI = molIid[i];
  const int entI = molEnt[i];
  const int maxPath = plan.seqSepDim - 1;
  if (plan.allUnique) {
    const int offDist = useDist ? plan.offDist : -1;
    const int offBondMask = plan.offBondMask;
    const int offIsAromatic = plan.offIsAromatic;
    const int offCanonical = plan.offCanonical;
    const int offBondOrder = plan.offBondOrder;
    const int offIdxGrp = plan.offIdxGrp;
    const int offMolIdx = plan.offMolIdx;
    const int offMolEnt = plan.offMolEnt;
    const int offPathLen = plan.offPathLen;
    const int offNaSs = plan.offNaSs;
    // rowOut is zeroed before use in both writers.
    if (denseRows) {
      float* d = rowOut;
      if (offDist >= 0) {
        for (int j = 0; j < n; ++j, d += dim) {
          d[offDist + rowBins[j]] = 1.f;
          if (const uint8_t bm = bondMaskRow[j]) d[offBondMask] = (float)bm;
          if (const uint8_t ar = isAromRow[j]) d[offIsAromatic] = (float)ar;
          if (const int8_t cn = canonRow[j]) d[offCanonical] = (float)cn;
          d[offBondOrder + bondOrderRow[j]] = 1.f;
          if (idxGrp[j] == grpI) d[offIdxGrp] = 1.f;
          if (molIid[j] == molI) d[offMolIdx] = 1.f;
          if (molEnt[j] == entI) d[offMolEnt] = 1.f;
          const int pl = pathLenRow[j];
          d[offPathLen + (pl < maxPath ? pl : maxPath)] = 1.f;
          if (const int ns = naSsPairRow[j]) d[offNaSs] = (float)ns;
          if (const int nm = naSsPairMaskRow[j]) d[offNaSs + 1] = (float)nm;
        }
      } else {
        for (int j = 0; j < n; ++j, d += dim) {
          if (const uint8_t bm = bondMaskRow[j]) d[offBondMask] = (float)bm;
          if (const uint8_t ar = isAromRow[j]) d[offIsAromatic] = (float)ar;
          if (const int8_t cn = canonRow[j]) d[offCanonical] = (float)cn;
          d[offBondOrder + bondOrderRow[j]] = 1.f;
          if (idxGrp[j] == grpI) d[offIdxGrp] = 1.f;
          if (molIid[j] == molI) d[offMolIdx] = 1.f;
          if (molEnt[j] == entI) d[offMolEnt] = 1.f;
          const int pl = pathLenRow[j];
          d[offPathLen + (pl < maxPath ? pl : maxPath)] = 1.f;
          if (const int ns = naSsPairRow[j]) d[offNaSs] = (float)ns;
          if (const int nm = naSsPairMaskRow[j]) d[offNaSs + 1] = (float)nm;
        }
      }
      return;
    }
    float* d = rowOut;
    for (int j = 0; j < n; ++j, d += dim) {
      if (!pad[j]) continue;
      if (offDist >= 0) d[offDist + rowBins[j]] = 1.f;
      if (offBondMask >= 0 && bondMaskRow[j]) d[offBondMask] = (float)bondMaskRow[j];
      if (offIsAromatic >= 0 && isAromRow[j]) d[offIsAromatic] = (float)isAromRow[j];
      if (offCanonical >= 0 && canonRow[j]) d[offCanonical] = (float)canonRow[j];
      if (offBondOrder >= 0) d[offBondOrder + bondOrderRow[j]] = 1.f;
      if (offIdxGrp >= 0 && idxGrp[j] == grpI) d[offIdxGrp] = 1.f;
      if (offMolIdx >= 0 && molIid[j] == molI) d[offMolIdx] = 1.f;
      if (offMolEnt >= 0 && molEnt[j] == entI) d[offMolEnt] = 1.f;
      if (offPathLen >= 0) {
        const int pl = pathLenRow[j];
        d[offPathLen + (pl < maxPath ? pl : maxPath)] = 1.f;
      }
      if (offNaSs >= 0) {
        if (const int ns = naSsPairRow[j]) d[offNaSs] = (float)ns;
        if (const int nm = naSsPairMaskRow[j]) d[offNaSs + 1] = (float)nm;
      }
    }
    return;
  }
  float* d = rowOut;
  for (int j = 0; j < n; ++j, d += dim) {
    if (!pad[j]) continue;
    for (const PairPlan::Block& blk : plan.blocks) {
      float* p = d + blk.off;
      switch (blk.kind) {
        case PairPlan::Kind::Dist:
          if (!skipDists) p[rowBins[j]] = 1.f;
          break;
        case PairPlan::Kind::BondMask: p[0] = (float)bondMaskRow[j]; break;
        case PairPlan::Kind::IsAromatic: p[0] = (float)isAromRow[j]; break;
        case PairPlan::Kind::CanonicalPolymerOrdering: p[0] = (float)canonRow[j]; break;
        case PairPlan::Kind::BondOrder: p[bondOrderRow[j]] = 1.f; break;
        case PairPlan::Kind::IndexGroupPair: p[0] = idxGrp[j] == grpI ? 1.f : 0.f; break;
        case PairPlan::Kind::MoleculeIdxPair: p[0] = molIid[j] == molI ? 1.f : 0.f; break;
        case PairPlan::Kind::MoleculeEntityPair: p[0] = molEnt[j] == entI ? 1.f : 0.f; break;
        case PairPlan::Kind::TokenBondPathLength:
          p[std::min(pathLenRow[j], maxPath)] = 1.f;
          break;
        case PairPlan::Kind::NaSsPair:
          p[0] = (float)naSsPairRow[j];
          p[1] = (float)naSsPairMaskRow[j];
          break;
      }
    }
  }
}

/** `pairFeatures` (`nn.pair_repr_builder.init_repr_factory`): `[n * n, 107]`. */
inline vector<float> pairFeatures(const Batch& b, const Config& cfg, const vector<float>& caNm,
                                  bool skipDists, int& dimOut) {
  const int n = b.n;
  const PairPlan plan = PairPlan::build(cfg);
  dimOut = plan.dim;
  vector<float> data((size_t)n * (size_t)n * (size_t)plan.dim, 0.f);
  if (n <= 0 || plan.dim <= 0) return data;
  const bool denseRows = useDensePairRows(b, plan);
  vector<float> caX, caY, caZ;
  vector<int> rowBins;
  if (!skipDists && plan.hasDist) {
    caX.resize((size_t)n);
    caY.resize((size_t)n);
    caZ.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
      caX[(size_t)i] = caNm[(size_t)i * 3];
      caY[(size_t)i] = caNm[(size_t)i * 3 + 1];
      caZ[(size_t)i] = caNm[(size_t)i * 3 + 2];
    }
    rowBins.resize((size_t)n);
  }
  const size_t rowStride = (size_t)n * (size_t)plan.dim;
  for (int i = 0; i < n; ++i) {
    fillPairRow(b, plan, i, skipDists, caX.data(), caY.data(), caZ.data(), rowBins.data(),
                data.data() + (size_t)i * rowStride, denseRows);
  }
  return data;
}

/** `pairCondFeatures`: `[feats * tEmbDim]`, per example rather than per token. */
inline vector<float> pairCondFeatures(const Config& cfg, double tBb, double tLl) {
  vector<float> out(cfg.featsPairCond.size() * cfg.tEmbDim, 0.f);
  for (size_t k = 0; k < cfg.featsPairCond.size(); ++k) {
    const string& f = cfg.featsPairCond[k];
    vector<float> e;
    if (f == "time_emb_bb_ca") e = timeEmbedding(tBb, cfg.tEmbDim);
    else if (f == "time_emb_local_latents") e = timeEmbedding(tLl, cfg.tEmbDim);
    else { fprintf(stderr, "pair conditioning feature '%s' not implemented\n", f.c_str()); exit(1); }
    std::copy(e.begin(), e.end(), out.begin() + k * cfg.tEmbDim);
  }
  return out;
}

// ---------------------------------------------------------------- the pipeline's own RNG
//
// 🔴 TWO SEPARATE RANDOM SOURCES, AND THEY ARE NOT THE SAME ONE. The SAMPLER's is xorshift128+
// with Box-Muller (`seededRng`, flow.js); the PIPELINE's is mulberry32 (`createSeededRng`,
// transforms.js) and it decides a ranged segment's realised length. Both are seeded from the job's
// `seed` and neither consumes the other's stream.
//
// 🔴 AND IT IS `atoms.h`'s, NOT A SECOND COPY. This file carried its own identical mulberry32 with
// `permutation` on it while `atoms.h`'s carried `randomSO3`, so the spec path and the structure
// path drew from two objects that merely happened to agree - and the structure path needs BOTH
// methods. One generator, one stream; a second copy is a divergence waiting for someone to edit
// one of them.
using PipelineRng = atoms::PipelineRng;

/**
 * `convertToProteinaBatch` - for a structure, and for a pure contig realised into an empty one.
 *
 * 🔴 IT OPENS WITH TWO DRAWS AND THEY ARE THE FIRST THING TO GET RIGHT: the chain permutation
 * then the molecule permutation, from the SAME stream the segment realisation and the internal
 * coordinates have already been drawing from. At one chain each is `permutation(1)`, whose
 * Fisher-Yates loop runs zero times and draws nothing, which is exactly why a one-chain job
 * hides a mistake here and three chains do not.
 *
 * 🔴 AND AT INFERENCE A CHAIN WHOSE SEQUENCE IS ENTIRELY `<M>` TAKES A FRESH ENTITY, in sorted
 * chain order, numbered after every entity the input had. Two masked chains are therefore NOT
 * the same entity however identical they look - which is the opposite of the rule everywhere
 * else in this featuriser, where identical contents mean one entity.
 *
 * 🔴 AND `element` IS THE GROUND TRUTH ONLY WHERE THE SEQUENCE IS GIVEN. `ground_truth_element`
 * always carries the atomic number; `element` carries -1 wherever the residue is masked, so the
 * model is not handed the composition of a residue it is being asked to design.
 */

// `extract_cath_code_by_level`: `code.rsplit(".", cut)[0]`.
inline string cathLevel(const string& code, int cut) {
  if (cut <= 0) return code;
  int rem = cut;
  size_t lastDot = string::npos;
  for (size_t k = code.size(); k-- > 0;) {
    if (code[k] == '.') {
      lastDot = k;
      if (--rem == 0) return code.substr(0, k);
    }
  }
  return lastDot == string::npos ? code : code.substr(0, lastDot);
}
inline int cathAt(const std::unordered_map<string, int>& m, const string& key) {
  const auto it = m.find(key);
  return it == m.end() ? -1 : it->second;
}

/**
 * `runValidationPipeline`: the fourteen stages in the reference's own order, then the batch.
 *
 * 🔴 `addGlobalTokenIdAnnotation` RUNS TWICE. It is called after the atomisation decides which
 * residues are one token an atom, and AGAIN after
 * `finalizeAndCanonicalizeSequenceConditioning`. Measured, the second call is INERT - that
 * stage changes neither `atomize` nor the residue boundaries, so removing it leaves all
 * seventeen gate cases green - and it is kept because it is the reference's.
 *
 * 🔴 THE REASON IT MATTERS IS HOW IT WAS FOUND: the dump listed these stages by hand and so did
 * the gate's JavaScript side, so BOTH were missing the second call and agreed perfectly. A gate
 * that re-implements the thing it is checking is checking its own reimplementation. The order
 * lives HERE, once; the gate drives the reference's own `runValidationPipeline` against it, so
 * the next stage added to either is in the comparison without anyone remembering to add it.
 *
 * 🔴 AND `realizeExpandableSegments` IS INFERENCE-ONLY where everything after it is not.
 */
inline Batch buildStructureBatch(atoms::AtomArray& a, const atoms::Centroid& centroid,
                                 atoms::PipelineRng& prng, int pathLengthCutoff,
                                 bool isInference);

inline Batch runValidationPipeline(atoms::AtomArray& a, atoms::PipelineRng& prng,
                                   int pathLengthCutoff = 64, bool isInference = true,
                                   bool validateInvariants = true) {
  atoms::addSrcComponentAnnotation(a);
  if (isInference) atoms::realizeExpandableSegments(a, prng);
  atoms::filterUnwantedAtoms(a);
  atoms::addGlobalAtomIdAnnotation(a);
  atoms::annotateCovalentModificationsAndAtomize(a);
  atoms::addGlobalTokenIdAnnotation(a);
  atoms::finalizeAndCanonicalizeSequenceConditioning(a);
  atoms::addGlobalTokenIdAnnotation(a);
  atoms::featurizeExpandedSegments(a, isInference);
  atoms::materializeInternalCoords(a, prng);
  atoms::unindexFlaggedTokens(a, isInference);
  const atoms::Centroid centroid = atoms::centerAndFeaturizeCentroid(a);
  atoms::addSupportsLocalLatentAnnotation(a);
  Batch b = buildStructureBatch(a, centroid, prng, pathLengthCutoff, isInference);
  // `ValidateBatchInvariants`: the batch upstream refuses is refused here (invariants.h).
  if (validateInvariants) invariants::assertBatchInvariants(a, b);   // off for --dump-cif alone
  return b;
}

inline Batch buildStructureBatch(atoms::AtomArray& a, const atoms::Centroid& centroid,
                                 atoms::PipelineRng& prng, int pathLengthCutoff = 64,
                                 bool isInference = true) {
  const size_t nAtoms = a.n();
  const vector<int> tokStarts = atoms::tokenStarts(a);
  const int nTokens = tokStarts.empty() ? 0 : (int)tokStarts.size() - 1;
  Batch b;
  b.resize(nTokens, /*initTokenBonds=*/false);
  b.chiralFrameAtoms.assign((size_t)nTokens * 48, -1);
  for (int k = 0; k < 3; ++k) b.centroidWithoutCond[k] = centroid.v[k];
  for (int k = 0; k < 3; ++k) b.centerShift[k] = centroid.shift[k];
  if (nTokens == 0) return b;

  std::unordered_set<std::string_view> uniqueChainSet;
  vector<string> uniqueChains;
  for (size_t i = 0; i < nAtoms; ++i) {
    if (i > 0 && a.ids.chainIid[i] == a.ids.chainIid[i - 1]) continue;
    if (uniqueChainSet.insert(a.ids.chainIid[i]).second) uniqueChains.push_back(a.ids.chainIid[i]);
  }
  std::sort(uniqueChains.begin(), uniqueChains.end());
  std::unordered_map<std::string_view, int> chainToIdx;
  chainToIdx.reserve(uniqueChains.size() * 2 + 1);
  for (size_t i = 0; i < uniqueChains.size(); ++i) chainToIdx[uniqueChains[i]] = (int)i;

  std::set<int> molSet;
  for (size_t i = 0; i < nAtoms; ++i) {
    if (i > 0 && a.ids.moleculeIid[i] == a.ids.moleculeIid[i - 1]) continue;
    molSet.insert(a.ids.moleculeIid[i]);
  }
  const vector<int> uniqueMols(molSet.begin(), molSet.end());
  std::unordered_map<int, int> molToIdx;
  molToIdx.reserve(uniqueMols.size() * 2 + 1);
  for (size_t i = 0; i < uniqueMols.size(); ++i) molToIdx[uniqueMols[i]] = (int)i;
  const vector<int> chainPerm = prng.permutation((int)uniqueChains.size());
  const vector<int> molPerm = prng.permutation((int)uniqueMols.size());

  std::set<int> entSet;
  for (size_t i = 0; i < nAtoms; ++i) {
    if (i > 0 && a.ids.moleculeEntity[i] == a.ids.moleculeEntity[i - 1]) continue;
    entSet.insert(a.ids.moleculeEntity[i]);
  }
  const vector<int> uniqueEntities(entSet.begin(), entSet.end());
  std::unordered_map<int, int> entityToIdx;
  entityToIdx.reserve(uniqueEntities.size() * 2 + 1);
  for (size_t i = 0; i < uniqueEntities.size(); ++i) entityToIdx[uniqueEntities[i]] = (int)i;

  auto cSeqIt = a.ann.strings.find("condition_sequence_1_residue");
  const vector<string>* cSeqPtr =
      cSeqIt != a.ann.strings.end() && cSeqIt->second.size() == nAtoms ? &cSeqIt->second : nullptr;
  std::unordered_map<std::string_view, int> maskedChainEnt;
  if (isInference) {
    int nextEntity = (int)uniqueEntities.size();
    vector<string> maskedChains;
    if (!cSeqPtr) {
      maskedChains = uniqueChains;
    } else {
      std::unordered_set<std::string_view> maskedChainSet;
      std::string_view lastMaskedChain;
      bool hasLastMasked = false;
      for (size_t i = 0; i < nAtoms; ++i) {
        if ((*cSeqPtr)[i] != "<M>") continue;
        const string& cid = a.ids.chainIid[i];
        if (hasLastMasked && cid == lastMaskedChain) continue;
        lastMaskedChain = cid;
        hasLastMasked = true;
        if (maskedChainSet.insert(cid).second) maskedChains.push_back(cid);
      }
      std::sort(maskedChains.begin(), maskedChains.end());
    }
    if (!maskedChains.empty()) {
      maskedChainEnt.reserve(maskedChains.size() * 2 + 1);
      // Key by string_view into uniqueChains (which stays alive for buildStructureBatch).
      for (const string& cid : maskedChains) {
        const auto uit = chainToIdx.find(cid);
        if (uit != chainToIdx.end()) maskedChainEnt[uniqueChains[(size_t)uit->second]] = nextEntity++;
      }
    }
  }

  auto idxIt = a.ann.ints.find("condition_index_1_residue");
  const vector<int>* idxCol =
      idxIt != a.ann.ints.end() && idxIt->second.size() == nAtoms ? &idxIt->second : nullptr;

  // `encodeResNames(..., '<A>')`: an atomised atom encodes as `<A>` whatever it is called, and
  // a masked non-atomised residue stays `<M>` even where the residue name would resolve.
  const int idxAtomized = tables::TOKEN_TO_IDX.count("<A>") ? tables::TOKEN_TO_IDX.at("<A>") : 0;
  const int idxMasked = tables::TOKEN_TO_IDX.count("<M>") ? tables::TOKEN_TO_IDX.at("<M>") : 0;
  auto encodeToken = [&](const string& name, size_t i) {
    if (a.atomize[i]) return idxAtomized;
    auto it = tables::TOKEN_TO_IDX.find(name);
    return it == tables::TOKEN_TO_IDX.end() ? idxAtomized : it->second;
  };

  // 🔴 RECOMPUTED HERE, ON THE CENTRED ATOMS, because that is where the reference calls it -
  // the chirality fit reads coordinates, and the gate's own earlier dump ran it before the
  // centring. Same function, different input, different sixth figure.
  const chirality::Features chir =
      chirality::features(a.site, a.bonds, a.ann, a.stereo, a.tokenId, a.atomize);

  auto crdIt = a.ann.floats.find("condition_coordinate_1_atom");
  const vector<double>* cCrd =
      crdIt != a.ann.floats.end() && crdIt->second.size() == nAtoms * 3 ? &crdIt->second : nullptr;
  auto intIt = a.ann.floats.find("condition_InternalCoordinate_1_atom");
  const vector<double>* cInt =
      intIt != a.ann.floats.end() && intIt->second.size() == nAtoms * 3 ? &intIt->second : nullptr;
  auto cenIt = a.ann.floats.find("condition_ChainCentroid_1_atom");
  const vector<double>* cCen =
      cenIt != a.ann.floats.end() && cenIt->second.size() == nAtoms * 3 ? &cenIt->second : nullptr;
  auto intCol = [&](const char* key) -> const vector<int>* {
    auto it = a.ann.ints.find(key);
    return it != a.ann.ints.end() && it->second.size() == nAtoms ? &it->second : nullptr;
  };
  const vector<int>* cSec = intCol("condition_secondary-structure_1_residue");
  const vector<int>* cGrp = intCol("condition_index-group_1_token");
  vector<int> derivedGrp;
  if (!cGrp) { derivedGrp = atoms::defaultIndexGroups(a); cGrp = &derivedGrp; }
  const vector<int>* cCrdGrp = intCol("condition_CoordinateGroup_1_atom");
  const vector<int>* cHot = intCol("condition_hotspot_1_atom");
  const vector<int>* cRas = intCol("condition_rasa-binned_1_atom");
  const vector<int>* cHb = intCol("condition_hbond_1_atom");
  const vector<int>* cPiStack = intCol("condition_pistack_1_atom");
  const vector<int>* cPiCation = intCol("condition_pication_1_atom");
  const vector<int>* cSalt = intCol("condition_saltbridge_1_atom");
  const vector<int>* cHphob = intCol("condition_hydrophobic_1_atom");
  const vector<int>* cMcoord = intCol("condition_metal-coord_1_atom");
  auto cathIt = a.ann.strings.find("condition_cath-label_1_residue");
  const vector<string>* cCath =
      cathIt != a.ann.strings.end() && cathIt->second.size() == nAtoms ? &cathIt->second : nullptr;

  std::string_view prevChainIid;
  int prevChainPerm = 0, prevMaskedEnt = -1;
  bool hasPrevChain = false;
  int prevMolIid = 0, prevMolPerm = 0;
  bool hasPrevMol = false;
  int prevEntRaw = 0, prevEntMapped = 0;
  bool hasPrevEnt = false;
  std::string_view prevCath;
  bool hasPrevCath = false;
  int prevCathIdx[3] = {-1, -1, -1};
  const bool hasMaskedChains = !maskedChainEnt.empty();
  for (int t = 0; t < nTokens; ++t) {
    const int i = tokStarts[t];
    const int e = tokStarts[t + 1];
    // Per-token residueType, conditionSequence, and tokenType (only tokStarts[t] is ever read).
    const string& rn = a.site.resName[i];
    if (a.atomize[i]) {
      b.residueType[t] = idxAtomized;
      b.conditionSequence[t] = idxAtomized;
      b.tokenType[t] = tables::TT_ATOMIZED;
    } else {
      auto rnIt = tables::TOKEN_TO_IDX.find(rn);
      b.residueType[t] = rnIt == tables::TOKEN_TO_IDX.end() ? idxAtomized : rnIt->second;
      if (!cSeqPtr) {
        b.conditionSequence[t] = idxMasked;
      } else {
        const string& cs = (*cSeqPtr)[i];
        b.conditionSequence[t] = (cs == "<M>") ? idxMasked : encodeToken(cs, (size_t)i);
      }
      int tt = tables::TT_UNKNOWN;
      if (a.isStandardUnknownOrMaskedDna[i]) tt = tables::TT_DNA;
      if (a.isStandardUnknownOrMaskedRna[i]) tt = tables::TT_RNA;
      if (a.isStandardUnknownOrMaskedAa[i]) tt = tables::TT_PROTEIN;
      if (rnIt != tables::TOKEN_TO_IDX.end()) {
        const int tid = tables::TOKEN_GROUP_TYPE[rnIt->second];
        if (tid != tables::TT_UNKNOWN && tid >= 0) tt = tid;
      }
      b.tokenType[t] = tt;
    }
    b.tokIdx[t] = a.tokenId[i];
    const string& cid = a.ids.chainIid[i];
    if (!hasPrevChain || cid != prevChainIid) {
      prevChainIid = cid;
      hasPrevChain = true;
      prevChainPerm = chainPerm[chainToIdx[cid]];
      if (hasMaskedChains) {
        auto mit = maskedChainEnt.find(cid);
        prevMaskedEnt = mit == maskedChainEnt.end() ? -1 : mit->second;
      } else {
        prevMaskedEnt = -1;
      }
    }
    b.chainIid[t] = prevChainPerm;
    const int mid = a.ids.moleculeIid[i];
    if (!hasPrevMol || mid != prevMolIid) {
      prevMolIid = mid;
      hasPrevMol = true;
      prevMolPerm = molPerm[molToIdx[mid]];
    }
    b.moleculeIid[t] = prevMolPerm;
    if (prevMaskedEnt >= 0) {
      b.moleculeEntityId[t] = prevMaskedEnt;
    } else {
      const int me = a.ids.moleculeEntity[i];
      if (!hasPrevEnt || me != prevEntRaw) {
        prevEntRaw = me;
        hasPrevEnt = true;
        prevEntMapped = entityToIdx[me];
      }
      b.moleculeEntityId[t] = prevEntMapped;
    }
    b.supportsLocalLatent[t] = a.supportsLocalLatent[i];
    // `is_resolved_mask` spreads with ALL over the token; `isInContextConditioning` with ANY.
    bool allRes = true, anyUnidx = false;
    for (int k = i; k < e; ++k) {
      if (allRes && !(a.site.occupancy[k] > 0.0 && !std::isnan(a.site.x[k]) &&
                      !std::isnan(a.site.y[k]) && !std::isnan(a.site.z[k]))) {
        allRes = false;
      }
      if (!anyUnidx && idxCol && !(*idxCol)[k]) anyUnidx = true;
    }
    b.isInContextConditioning[t] = anyUnidx ? 1 : 0;
    b.isResolvedMask[t] = allRes ? 1 : 0;
    b.insertionSourceIdx[t] = a.insertionSourceIdx.size() == nAtoms ? a.insertionSourceIdx[i] : -1;
    b.coordCondMask[t] = cCrd && std::isfinite((*cCrd)[i * 3]) &&
                         std::isfinite((*cCrd)[i * 3 + 1]) && std::isfinite((*cCrd)[i * 3 + 2]);
    b.secondaryStructure[t] = cSec ? (*cSec)[i] : 0;
    b.indexGroup[t] = (*cGrp)[i];
    if (cCath) {
      // Upstream's conversion (`datapipes/pipeline.py`, shared/rfd4p/conditions.js
      // `parseCathCode`): each level cut by `extract_cath_code_by_level` - a right-split, so a
      // stored `C.A.T.x` gives `C.A.T`, `C.A` and `C` - and looked up on its own, -1 where the
      // map has no such code.
      const string& code = (*cCath)[i];
      if (!hasPrevCath || code != prevCath) {
        prevCath = code;
        hasPrevCath = true;
        prevCathIdx[0] = cathAt(tables::CATH_C, cathLevel(code, 3));
        prevCathIdx[1] = cathAt(tables::CATH_A, cathLevel(code, 2));
        prevCathIdx[2] = cathAt(tables::CATH_T, cathLevel(code, 1));
      }
      for (int k = 0; k < 3; ++k) b.cathLabel[(size_t)t * 3 + k] = prevCathIdx[k];
    }
    if (cCen) {
      for (int k = 0; k < 3; ++k) b.chainCentroid[(size_t)t * 3 + k] = (float)(*cCen)[i * 3 + k];
    }
    memcpy(b.chirality.data() + (size_t)t * 18, chir.chirality.data() + (size_t)i * 18, 18 * sizeof(float));
    memcpy(b.chiralFrameAtoms.data() + (size_t)t * 48, chir.frameAtoms.data() + (size_t)i * 48, 48 * sizeof(int));
    memcpy(b.chiralSlotOwner.data() + (size_t)t * 6, chir.slotOwner.data() + (size_t)i * 6, 6 * sizeof(int));
    memcpy(b.tetrahedralVertices.data() + (size_t)t * 4, chir.tetrahedralVertices.data() + (size_t)i * 4, 4 * sizeof(int));
  }

  const vector<int> slots = atoms::buildAtom37Slots(a);
  for (size_t i = 0; i < nAtoms; ++i) {
    const int s = slots[i];
    if (s < 0) continue;
    const size_t ts = (size_t)a.tokenId[i] * 37 + s;
    b.atom37Mask[ts] = 1;
    const float cx = (float)a.coordToBeNoisedX[i];
    const float cy = (float)a.coordToBeNoisedY[i];
    const float cz = (float)a.coordToBeNoisedZ[i];
    b.coords[ts * 3] = cx;
    b.coords[ts * 3 + 1] = cy;
    b.coords[ts * 3 + 2] = cz;
    b.coordsNm[ts * 3] = cx / 10.0f;
    b.coordsNm[ts * 3 + 1] = cy / 10.0f;
    b.coordsNm[ts * 3 + 2] = cz / 10.0f;
    const int z = a.site.atomicNumber[i];
    b.groundTruthElement[ts] = z;
    b.element[ts] = (cSeqPtr && (*cSeqPtr)[i] != "<M>") ? z : -1;
    b.charge[ts] = a.site.charge[i];
    if (cCrd) for (int k = 0; k < 3; ++k) b.condCoord[ts * 3 + k] = (float)(*cCrd)[i * 3 + k];
    if (cInt) for (int k = 0; k < 3; ++k) b.condInternalCoord[ts * 3 + k] = (float)(*cInt)[i * 3 + k];
    b.conditionIndex[ts] = idxCol ? ((*idxCol)[i] ? 1 : 0) : 1;
    b.coordGroup[ts] = cCrdGrp ? (*cCrdGrp)[i] : -1;
    b.hotspot[ts] = cHot && (*cHot)[i] ? 1 : 0;
    b.rasaBinned[ts] = cRas ? (*cRas)[i] : 0;
    b.hbond[ts] = cHb ? (*cHb)[i] : 0;
    b.pistack[ts] = cPiStack && (*cPiStack)[i] ? 1 : 0;
    b.pication[ts] = cPiCation ? (*cPiCation)[i] : 0;
    b.saltbridge[ts] = cSalt ? (*cSalt)[i] : 0;
    b.hydrophobic[ts] = cHphob && (*cHphob)[i] ? 1 : 0;
    b.metalCoord[ts] = cMcoord ? (*cMcoord)[i] : 0;
  }
  // 🔴 A BOND COUNTS AT BOTH ENDS AND IS NOT DEDUPLICATED. Each end increments its own slot's
  // counter for that bond type, so a bond within one slot's atom counts twice there.
  for (const cif::Bond& bond : a.bonds) {
    if (bond.type < 0 || bond.type >= 10) continue;
    for (const int end : {bond.u, bond.v}) {
      const int s = slots[end];
      if (s < 0) continue;
      b.incidentBondTypeCounts[((size_t)a.tokenId[end] * 37 + s) * 10 + bond.type] += 1;
    }
  }

  atoms::TokenBondFeatures tb = atoms::computeTokenBondFeatures(a, pathLengthCutoff,
                                                                isInference);
  b.bondMask = std::move(tb.bondMask);
  b.isAromatic = std::move(tb.isAromatic);
  b.canonicalPolymerOrdering = std::move(tb.canonical);
  b.bondOrder.assign(tb.bondOrder.begin(), tb.bondOrder.end());
  b.tokenBondPathLength.assign(tb.pathLength.begin(), tb.pathLength.end());

  // b.seqProb is already initialized to NaN by b.resize(); only overwrite present columns.
  for (int k = 0; k < 28; ++k) {
    const string key =
        string("condition_sequence-probability-") + tables::STANDARD_POLYMER_RESIDUES[k] +
        "_1_residue";
    auto it = a.ann.floats.find(key);
    if (it != a.ann.floats.end() && it->second.size() == nAtoms) {
      const vector<double>& col = it->second;
      for (int t = 0; t < nTokens; ++t) {
        b.seqProb[(size_t)k * nTokens + t] = (float)col[tokStarts[t]];
      }
    }
  }

  // 🔴 THE NUCLEIC SECONDARY STRUCTURE (upstream `datapipes/pipeline.py`; shared/rfd4p/pipeline/
  // transforms.js `nucleicSecondaryStructure`): the per-residue state at each token's first atom,
  // a base pair between two tokens' first atoms in both directions, and a LOOP token's row and
  // column marked specified. These were zeros whatever the input said.
  {
    const auto stateIt = a.ann.ints.find("condition_na-ss-state_1_residue");
    if (stateIt != a.ann.ints.end() && stateIt->second.size() == nAtoms) {
      for (int t = 0; t < nTokens; ++t) {
        b.naSsState[t] = stateIt->second[tokStarts[t]];
        b.naSsStateMask[t] = b.naSsState[t] != 0 ? 1 : 0;
      }
    }
    const auto srcIt = a.ann.ints.find("annotation_src-atom-index_1_atom");
    const auto partIt = a.ann.strings.find("condition_basepair-partners_1_atom");
    if (srcIt != a.ann.ints.end() && partIt != a.ann.strings.end() &&
        srcIt->second.size() == nAtoms && partIt->second.size() == nAtoms) {
      // Only a token's FIRST atom stands for it: `atom_to_token[token_starts] = arange(n_tokens)`.
      std::map<int, int> tokenOfSrc;
      for (int t = 0; t < nTokens; ++t) {
        const int src = srcIt->second[tokStarts[t]];
        if (src >= 0) tokenOfSrc[src] = t;
      }
      for (int t = 0; t < nTokens; ++t) {
        const string& list = partIt->second[tokStarts[t]];
        for (const int partner : cif::basepairPartners(list)) {
          const auto u = tokenOfSrc.find(partner);
          if (u == tokenOfSrc.end()) continue;
          b.naSsPair[(size_t)t * nTokens + u->second] = 1;
          b.naSsPairMask[(size_t)t * nTokens + u->second] = 1;
        }
      }
    }
    for (int t = 0; t < nTokens; ++t) {
      if (b.naSsState[t] != 2) continue;   // BasePairEnum.LOOP
      for (int u = 0; u < nTokens; ++u) {
        b.naSsPairMask[(size_t)t * nTokens + u] = 1;
        b.naSsPairMask[(size_t)u * nTokens + t] = 1;
      }
    }
  }
  return b;
}

// ---------------------------------------------------------------- the writer
//
// The exporter's own `model.idx` / `model.bin`: `t <name> <offset> <count>` for floats, `i` for
// int32, `m meta/<key> <value>` for a scalar, offsets counted in ELEMENTS and the index written
// last by rename so a half-written directory is never readable.
struct Dir {
  string path;
  vector<string> lines;
  FILE* bin = nullptr;
  uint64_t offset = 0;
  uint64_t streamRemaining = 0;
  explicit Dir(const string& p) : path(p) {
    std::error_code ec;
    if (!p.empty()) std::filesystem::create_directories(p, ec);
    if (p.empty() || ec || !std::filesystem::is_directory(p, ec)) throw std::runtime_error("cannot make " + p);
    bin = fopen((p + "/model.bin").c_str(), "wb");
    if (!bin) throw std::runtime_error("cannot write " + p + "/model.bin");
  }
  Dir(const Dir&) = delete;
  Dir& operator=(const Dir&) = delete;
  ~Dir() { if (bin) fclose(bin); }
  void meta(const string& key, double value) {
    char buf[256];
    // The exporter writes JavaScript's own number formatting, which prints an integral double
    // without a fractional part; `%g` agrees for every value these keys take.
    snprintf(buf, sizeof buf, "m meta/%s %.17g", key.c_str(), value);
    lines.push_back(buf);
  }
  void beginTensor(const string& name, uint64_t totalCount) {
    if (streamRemaining != 0)
      throw std::runtime_error("incomplete tensor write to " + path + "/model.bin");
    if (!bin) throw std::runtime_error("cannot write " + path + "/model.bin");
    char buf[512];
    snprintf(buf, sizeof buf, "t %s %llu %llu", name.c_str(),
             (unsigned long long)offset, (unsigned long long)totalCount);
    lines.push_back(buf);
    streamRemaining = totalCount;
  }
  void writeChunk(const float* data, size_t count) {
    if (!bin) throw std::runtime_error("cannot write " + path + "/model.bin");
    if ((uint64_t)count > streamRemaining)
      throw std::runtime_error("chunk overflow writing " + path + "/model.bin");
    if (count > 0 && fwrite(data, 4, count, bin) != count)
      throw std::runtime_error("short write to " + path + "/model.bin");
    offset += (uint64_t)count;
    streamRemaining -= (uint64_t)count;
  }
  void endTensor() {
    if (streamRemaining != 0)
      throw std::runtime_error("incomplete tensor write to " + path + "/model.bin");
  }
  void tensor(const string& name, const vector<float>& v) {
    if (streamRemaining != 0)
      throw std::runtime_error("incomplete tensor write to " + path + "/model.bin");
    if (!bin) throw std::runtime_error("cannot write " + path + "/model.bin");
    char buf[512];
    snprintf(buf, sizeof buf, "t %s %llu %llu", name.c_str(),
             (unsigned long long)offset, (unsigned long long)v.size());
    lines.push_back(buf);
    if (!v.empty() && fwrite(v.data(), 4, v.size(), bin) != v.size())
      throw std::runtime_error("short write to " + path + "/model.bin");
    offset += (uint64_t)v.size();
  }
  void ints(const string& name, const vector<int>& v) {
    if (streamRemaining != 0)
      throw std::runtime_error("incomplete tensor write to " + path + "/model.bin");
    if (!bin) throw std::runtime_error("cannot write " + path + "/model.bin");
    char buf[512];
    snprintf(buf, sizeof buf, "i %s %llu %llu", name.c_str(),
             (unsigned long long)offset, (unsigned long long)v.size());
    lines.push_back(buf);
    if (!v.empty() && fwrite(v.data(), 4, v.size(), bin) != v.size())
      throw std::runtime_error("short write to " + path + "/model.bin");
    offset += (uint64_t)v.size();
  }
  void close() {
    if (streamRemaining != 0)
      throw std::runtime_error("incomplete tensor write to " + path + "/model.bin");
    if (bin) {
      FILE* bfp = bin;
      bin = nullptr;
      const bool flushErr = fflush(bfp) != 0 || ferror(bfp) != 0;
      const int savedErr = flushErr ? errno : 0;
      const bool closeErr = fclose(bfp) != 0;
      if (flushErr) {
        errno = savedErr;
        throw std::runtime_error("short write to " + path + "/model.bin");
      }
      if (closeErr)
        throw std::runtime_error("short write to " + path + "/model.bin");
    }
    struct FileGuard {
      FILE* fp = nullptr;
      ~FileGuard() {
        if (fp) {
          const int savedErr = errno;
          fclose(fp);
          errno = savedErr;
        }
      }
    } idxGuard{fopen((path + "/model.idx.tmp").c_str(), "w")};
    if (!idxGuard.fp) throw std::runtime_error("cannot write " + path + "/model.idx.tmp");
    for (const string& l : lines) {
      if (fprintf(idxGuard.fp, "%s\n", l.c_str()) < 0)
        throw std::runtime_error("cannot write " + path + "/model.idx.tmp");
    }
    FILE* idx = idxGuard.fp;
    idxGuard.fp = nullptr;
    const bool flushErr = fflush(idx) != 0 || ferror(idx) != 0;
    const int savedErr = flushErr ? errno : 0;
    const bool closeErr = fclose(idx) != 0;
    if (flushErr) {
      errno = savedErr;
      throw std::runtime_error("cannot write " + path + "/model.idx.tmp");
    }
    if (closeErr)
      throw std::runtime_error("cannot write " + path + "/model.idx.tmp");
    if (rename((path + "/model.idx.tmp").c_str(), (path + "/model.idx").c_str()) != 0)
      throw std::runtime_error("cannot rename " + path + "/model.idx.tmp");
  }
};

inline void writePairFeatures(Dir& outDir, const string& name, const Batch& b,
                              const PairPlan& plan, const vector<float>& caNm, bool skipDists) {
  const int n = b.n;
  const size_t rowStride = (size_t)n * (size_t)plan.dim;
  const uint64_t total = (uint64_t)n * (uint64_t)rowStride;
  outDir.beginTensor(name, total);
  if (total == 0) { outDir.endTensor(); return; }
  const bool denseRows = useDensePairRows(b, plan);
  vector<float> caX, caY, caZ;
  vector<int> rowBins;
  if (!skipDists && plan.hasDist) {
    caX.resize((size_t)n);
    caY.resize((size_t)n);
    caZ.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
      caX[(size_t)i] = caNm[(size_t)i * 3];
      caY[(size_t)i] = caNm[(size_t)i * 3 + 1];
      caZ[(size_t)i] = caNm[(size_t)i * 3 + 2];
    }
    rowBins.resize((size_t)n);
  }
  const size_t targetChunkFloats = 1024u * 1024u;  // ~4 MB L3-resident chunk
  const int rowsPerChunk = std::max(1, std::min(n, (int)(targetChunkFloats / std::max<size_t>(1, rowStride))));
  vector<float> chunk((size_t)rowsPerChunk * rowStride, 0.f);
  for (int r0 = 0; r0 < n; r0 += rowsPerChunk) {
    const int rc = std::min(rowsPerChunk, n - r0);
    const size_t chunkFloats = (size_t)rc * rowStride;
    for (int dr = 0; dr < rc; ++dr) {
      float* rowDst = chunk.data() + (size_t)dr * rowStride;
      if (r0 > 0) memset(rowDst, 0, rowStride * sizeof(float));
      fillPairRow(b, plan, r0 + dr, skipDists, caX.data(), caY.data(), caZ.data(), rowBins.data(),
                  rowDst, denseRows);
    }
    outDir.writeChunk(chunk.data(), chunkFloats);
  }
  outDir.endTensor();
}

inline void writeCondSteps(Dir& outDir, const string& name, const Batch& b,
                           const CondPlan& plan, const vector<float>& stepEmbBb,
                           const vector<float>& stepEmbLl, int steps, int recycleRemaining,
                           vector<float>& stepBuf) {
  const size_t stepFloats = (size_t)b.n * (size_t)plan.dim;
  const uint64_t total = steps > 0 ? (uint64_t)steps * (uint64_t)stepFloats : 0;
  outDir.beginTensor(name, total);
  if (steps <= 0 || stepFloats == 0) { outDir.endTensor(); return; }
  const size_t targetChunkFloats = 1024u * 1024u;  // ~4 MB L3-resident chunk
  const int stepsPerChunk =
      std::max(1, std::min(steps, (int)(targetChunkFloats / std::max<size_t>(1, stepFloats))));
  initCondStatic(b, plan, recycleRemaining, stepBuf);
  const size_t embDim = (size_t)plan.tEmbDim;
  if (stepsPerChunk == 1) {
    for (int s2 = 0; s2 < steps; ++s2) {
      updateCondTime(b, plan, stepEmbBb.data() + (size_t)s2 * embDim,
                     stepEmbLl.data() + (size_t)s2 * embDim, stepBuf.data());
      outDir.writeChunk(stepBuf.data(), stepFloats);
    }
    outDir.endTensor();
    return;
  }
  vector<float> chunk((size_t)stepsPerChunk * stepFloats);
  for (int k = 0; k < stepsPerChunk; ++k) {
    memcpy(chunk.data() + (size_t)k * stepFloats, stepBuf.data(), stepFloats * sizeof(float));
  }
  for (int s0 = 0; s0 < steps; s0 += stepsPerChunk) {
    const int sc = std::min(stepsPerChunk, steps - s0);
    for (int k = 0; k < sc; ++k) {
      const int s2 = s0 + k;
      updateCondTime(b, plan, stepEmbBb.data() + (size_t)s2 * embDim,
                     stepEmbLl.data() + (size_t)s2 * embDim,
                     chunk.data() + (size_t)k * stepFloats);
    }
    outDir.writeChunk(chunk.data(), (size_t)sc * stepFloats);
  }
  outDir.endTensor();
}

// ---------------------------------------------------------------- the sampler's starting state
//
// `flowEmitMasks` and `sample_noise`, as flow.js has them. Both halves of the noise come out of
// the port's own `Rng`, which is bit-identical to `seededRng` now that jsmath carries V8's log.
struct Emit {
  vector<uint8_t> bb, ll;
};
inline Emit emitMasks(const Batch& b) {
  Emit e;
  e.bb.assign(b.n, 0);
  e.ll.assign(b.n, 0);
  for (int i = 0; i < b.n; ++i) {
    const bool live = b.paddingMask[i] && !b.isInContextConditioning[i];
    e.bb[i] = live ? 1 : 0;
    e.ll[i] = (live && b.supportsLocalLatent[i]) ? 1 : 0;
  }
  return e;
}

// ---------------------------------------------------------------- the entry point
//
// 🔴 A FUNCTION, NOT A `main`, SO THE FOLD BINARY CAN CALL IT. `cf-rfd4p --job=<spec>`
// links this object and featurises in its OWN process before the fold, which is what every other
// port here does (`lf::standalone::main`) - the alternative is a second process and a directory
// on disk between them.
// A string as little-endian bytes in `words` ints, zero-padded - how a name crosses into the
// generation directory, whose tensors are numbers. `unpackString` in src/generate.cuh reverses it.
inline void packString(const string& v, int words, vector<int>& into) {
  for (int w = 0; w < words; ++w) {
    uint32_t packed = 0;
    for (int k = 0; k < 4; ++k) {
      const size_t at = (size_t)w * 4 + k;
      if (at < v.size()) packed |= (uint32_t)(unsigned char)v[at] << (8 * k);
    }
    into.push_back((int)packed);
  }
}

// A double as its two 32-bit halves, so the writer can print the value the INPUT held - the page
// prints `String(b_factor)` of the double it parsed, and a float would round it first.
inline void packDouble(double v, vector<int>& into) {
  uint64_t bits;
  memcpy(&bits, &v, 8);
  into.push_back((int)(uint32_t)(bits & 0xffffffffu));
  into.push_back((int)(uint32_t)(bits >> 32));
}

/**
 * What `processSampleToAtoms` reads off the INPUT atoms to write each record, carried to the
 * native writer. Per token, from its first atom: whether it is atomised, its HETATM flag, entity,
 * insertion code, residue name and source component. Per input atom, keyed by its slot in the
 * token's OWN atom37 layout (slot 1 for an atomised token's one atom): name, element, B-factor,
 * occupancy and formal charge - the writer finds an output atom's by NAME, as the page does.
 *
 * 🔴 THE NATIVE WRITER HAD NONE OF THIS. It wrote a ligand atom as `UNK CA`, element C, `ATOM`,
 * and every atom with B nan, occupancy 1, no charge and entity 0, where the page writes what the
 * input file said - and it named a nucleotide's atoms by the PROTEIN layout. Nothing compared the
 * two writers until rfd4p/check-writer.mjs, which requires the same text.
 */
inline std::map<string, vector<int>> outputTables(const rfd4p::atoms::AtomArray& a,
                                                   const vector<int>& starts, const Batch& b) {
  std::map<string, vector<int>> t;
  const auto srcIt = a.ann.strings.find("annotation_src-component_1_atom");
  const int nTok = starts.empty() ? 0 : (int)starts.size() - 1;
  vector<int>& name = t["g/inName"];
  vector<int>& elem = t["g/inElem"];
  vector<int>& bfac = t["g/inB"];
  vector<int>& occ = t["g/inOcc"];
  vector<int>& chg = t["g/inCharge"];
  name.assign((size_t)nTok * 37, 0);
  elem.assign((size_t)nTok * 37, 0);
  chg.assign((size_t)nTok * 37, 0);
  bfac.assign((size_t)nTok * 37 * 2, 0);
  occ.assign((size_t)nTok * 37 * 2, 0);
  // What shared/rfd4p/metrics.js reads off the input, for the native metrics (export_input.mjs's
  // `outputTables` has the same keys): per token its polymer and protein flags, C_SEC, chain
  // instance, CCD type, C_SEQ and the 28 sequence probabilities as float bits; per input atom its
  // hotspot flag; the input's bonds as (token * 37 + slot) pairs where both ends have a slot.
  vector<int>& hot = t["g/mHot"];
  hot.assign((size_t)nTok * 37, 0);
  vector<int> slotOf(a.n(), -1), tokenOf(a.n(), -1);
  auto intsOf = [&](const char* k) {
    const auto it = a.ann.ints.find(k);
    return it == a.ann.ints.end() ? nullptr : &it->second;
  };
  const vector<int>* secCol = intsOf("condition_secondary-structure_1_residue");
  const vector<int>* hotCol = intsOf("condition_hotspot_1_atom");
  const auto seqIt = a.ann.strings.find("condition_sequence_1_residue");
  const vector<double>* seqProbCols[28];
  for (int c = 0; c < 28; ++c) {
    const auto it = a.ann.floats.find(
        string("condition_sequence-probability-") + tables::STANDARD_POLYMER_RESIDUES[c] + "_1_residue");
    seqProbCols[c] = it == a.ann.floats.end() ? nullptr : &it->second;
  }
  auto packStringWord = [](const string& v) {
    uint32_t packed = 0;
    for (int k = 0; k < 4; ++k) {
      if ((size_t)k < v.size()) packed |= (uint32_t)(unsigned char)v[(size_t)k] << (8 * k);
    }
    return (int)packed;
  };
  auto packDoubleWords = [](double v, int& loOut, int& hiOut) {
    uint64_t bits;
    memcpy(&bits, &v, 8);
    loOut = (int)(uint32_t)(bits & 0xffffffffu);
    hiOut = (int)(uint32_t)(bits >> 32);
  };
  if (nTok > 0) {
    vector<int>& mTok = t["g/mTok"];
    vector<int>& mChainIid = t["g/mChainIid"];
    vector<int>& mPnUnit = t["g/mPnUnit"];
    vector<int>& mTokMol = t["g/mTokMol"];
    vector<int>& mCompType = t["g/mCompType"];
    vector<int>& mSeq = t["g/mSeq"];
    vector<int>& mSeqProb = t["g/mSeqProb"];
    vector<int>& outAtomize = t["g/outAtomize"];
    vector<int>& outHetero = t["g/outHetero"];
    vector<int>& outEntity = t["g/outEntity"];
    vector<int>& outInsCode = t["g/outInsCode"];
    vector<int>& outResName = t["g/outResName"];
    vector<int>& outSrcComp = t["g/outSrcComp"];
    mTok.reserve((size_t)nTok * 3);
    mChainIid.reserve((size_t)nTok * 4);
    mPnUnit.reserve((size_t)nTok * 4);
    mTokMol.reserve((size_t)nTok * 2);
    mCompType.reserve((size_t)nTok * 8);
    mSeq.reserve((size_t)nTok * 2);
    mSeqProb.reserve((size_t)nTok * 28);
    outAtomize.reserve((size_t)nTok);
    outHetero.reserve((size_t)nTok);
    outEntity.reserve((size_t)nTok);
    outInsCode.reserve((size_t)nTok);
    outResName.reserve((size_t)nTok * 2);
    outSrcComp.reserve((size_t)nTok * 4);
    for (int tk = 0; tk < nTok; ++tk) {
      const int a0 = starts[tk];
      mTok.push_back(a.site.isPolymer[a0] ? 1 : 0);
      mTok.push_back(a.isProtein.empty() ? 0 : a.isProtein[a0]);
      mTok.push_back(secCol ? (*secCol)[a0] : 0);
      packString(a.ids.chainIid.empty() ? a.site.chainId[a0] : a.ids.chainIid[a0], 4, mChainIid);
      packString(!a.ids.pnUnitIid.empty() ? a.ids.pnUnitIid[a0]
                 : a.ids.chainIid.empty() ? a.site.chainId[a0] : a.ids.chainIid[a0], 4, mPnUnit);
      // The BATCH's molecule and entity ids (export_input.mjs has the note).
      mTokMol.push_back(b.moleculeIid[tk]);
      mTokMol.push_back(b.moleculeEntityId[tk]);
      string compType = a.site.chemCompType[a0];
      for (char& c : compType) c = (char)toupper((unsigned char)c);
      packString(compType, 8, mCompType);
      packString(seqIt == a.ann.strings.end() ? "<M>" : seqIt->second[a0], 2, mSeq);
      for (int c = 0; c < 28; ++c) {
        const float v = !seqProbCols[c] ? NAN : (float)(*seqProbCols[c])[a0];
        int32_t w;
        memcpy(&w, &v, 4);
        mSeqProb.push_back(w);
      }
      outAtomize.push_back(a.atomize.empty() ? 0 : a.atomize[a0]);
      outHetero.push_back(a.site.hetero[a0]);
      outEntity.push_back(a.site.labelEntityId.empty() ? 0 : a.site.labelEntityId[a0]);
      packString(a.site.insCode[a0], 1, outInsCode);
      packString(a.site.resName[a0], 2, outResName);
      packString(srcIt == a.ann.strings.end() ? "." : srcIt->second[a0], 4, outSrcComp);
      const bool atomised = !a.atomize.empty() && a.atomize[a0];
      const int rt = tk < (int)b.residueType.size() ? b.residueType[tk] : -1;
      for (int ai = starts[tk]; ai < starts[tk + 1]; ++ai) {
        tokenOf[ai] = tk;
        int slot = -1;
        if (atomised) {
          if (ai == a0) slot = 1;
        } else if (rt >= 0 && rt < tables::N_TOKENS) {
          for (int s2 = 0; s2 < 37; ++s2) {
            if (a.site.atomName[ai] == tables::TOKEN_ATOMS[rt][s2]) { slot = s2; break; }
          }
        }
        if (slot < 0) continue;
        const size_t at = (size_t)tk * 37 + slot;
        slotOf[ai] = (int)at;
        hot[at] = hotCol && (*hotCol)[ai] ? 1 : 0;
        name[at] = packStringWord(a.site.atomName[ai]);
        elem[at] = packStringWord(a.site.element[ai]);
        chg[at] = a.site.charge[ai];
        packDoubleWords(a.site.bFactor[ai], bfac[at * 2], bfac[at * 2 + 1]);
        packDoubleWords(a.site.occupancy[ai], occ[at * 2], occ[at * 2 + 1]);
      }
    }
  }
  // Every input atom, `IN_ATOM_WORDS` each, and the bonds as triples (export_input.mjs has the
  // layout).
  const vector<int>* indexed = intsOf("condition_index_1_residue");
  const vector<int>* groupCol = intsOf("condition_CoordinateGroup_1_atom");
  const auto crdIt = a.ann.floats.find("condition_coordinate_1_atom");
  const vector<double>* crdCol =
      crdIt != a.ann.floats.end() && crdIt->second.size() == a.n() * 3 ? &crdIt->second : nullptr;
  vector<int>& row = t["g/mInAtom"];
  row.reserve(a.n() * 24);
  for (size_t ai = 0; ai < a.n(); ++ai) {
    const bool crd = crdCol && std::isfinite((*crdCol)[ai * 3]) && std::isfinite((*crdCol)[ai * 3 + 1]) &&
                     std::isfinite((*crdCol)[ai * 3 + 2]);
    const bool internal = groupCol && (*groupCol)[ai] != -1 && (*groupCol)[ai] != 0;
    const int flags = ((!indexed || (*indexed)[ai]) ? 1 : 0) | (!a.atomize.empty() && a.atomize[ai] ? 2 : 0) |
                      (!a.isProtein.empty() && a.isProtein[ai] ? 4 : 0) | (a.site.isPolymer[ai] ? 8 : 0) |
                      (crd || internal ? 16 : 0);
    row.push_back(slotOf[ai]);
    row.push_back(flags);
    row.push_back(a.site.chainType.empty() ? -1 : a.site.chainType[ai]);
    row.push_back(a.site.charge[ai]);
    row.push_back(a.site.resId[ai]);
    for (const double c : {a.site.x[ai], a.site.y[ai], a.site.z[ai]}) {
      const float v = (float)c;
      int32_t w;
      memcpy(&w, &v, 4);
      row.push_back(w);
    }
    string element = a.site.element[ai];
    for (char& c : element) c = (char)toupper((unsigned char)c);
    const string& chainIid = a.ids.chainIid.empty() ? a.site.chainId[ai] : a.ids.chainIid[ai];
    packString(a.site.atomName[ai], 1, row);
    packString(a.site.resName[ai], 2, row);
    packString(element, 1, row);
    packString(a.site.chainId[ai], 1, row);
    packString(a.site.insCode[ai], 1, row);
    packString(chainIid, 4, row);
    packString(a.ids.pnUnitIid.empty() ? chainIid : a.ids.pnUnitIid[ai], 4, row);
    row.push_back(b.moleculeIid[tokenOf[ai]]);
    row.push_back(b.moleculeEntityId[tokenOf[ai]]);
  }
  vector<int>& bonds = t["g/mInBonds"];
  bonds.reserve(a.bonds.size() * 3);
  for (const auto& bd : a.bonds) {
    bonds.push_back(bd.u);
    bonds.push_back(bd.v);
    bonds.push_back(bd.type);
  }
  return t;
}

/**
 * The components `blocks` define (`_chem_comp_atom`, `_chem_comp_bond`, `_chem_comp`), one
 * `data_<id>` block each, the first definition of a code kept: what atomworks' CCD registry holds
 * for a structure it read, and what the refolding oracle writes into AF3's `userCCD`.
 */
string componentDefinitions(const vector<rfd4p::cif::Block>& blocks) {
  auto isReservedWord = [](const string& s) {
    auto eqCI = [](const char* p, const char* target, size_t len) {
      for (size_t k = 0; k < len; ++k) {
        char c = p[k];
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c != target[k]) return false;
      }
      return true;
    };
    const size_t n = s.size();
    if (n >= 5 && s[4] == '_') {
      if (eqCI(s.data(), "data_", 5) || eqCI(s.data(), "save_", 5)) return true;
      if (n == 5 && (eqCI(s.data(), "loop_", 5) || eqCI(s.data(), "stop_", 5))) return true;
    } else if (n == 7 && eqCI(s.data(), "global_", 7)) {
      return true;
    }
    return false;
  };
  auto quote = [&](const string& v) -> string {
    if (v.empty()) return string("?");
    bool hasSpecial = (v[0] == '_' || v[0] == '#' || v[0] == '$' || v[0] == ';' ||
                       v[0] == '[' || v[0] == ']');
    bool hasNl = false, hasSq = false, hasDq = false;
    for (char c : v) {
      if (c == '\n' || c == '\r') { hasSpecial = true; hasNl = true; }
      else if (c == ' ' || c == '\t' || c == '#' || std::isspace((unsigned char)c)) hasSpecial = true;
      else if (c == '\'') { hasSpecial = true; hasSq = true; }
      else if (c == '"') { hasSpecial = true; hasDq = true; }
    }
    if (!hasSpecial && !isReservedWord(v)) return v;
    if (!hasNl) {
      if (!hasSq) return "'" + v + "'";
      if (!hasDq) return "\"" + v + "\"";
    }
    if (v[0] == ';' || v.find("\n;") != string::npos || v.find("\r;") != string::npos)
      throw std::runtime_error("CIF value contains an unrepresentable semicolon delimiter");
    return "\n;" + v + "\n;\n";
  };
  auto appendPair = [&](string& dst, const string& tag, const string& v) {
    const string q = quote(v);
    dst += tag;
    if (q[0] != '\n') dst += ' ';
    dst += q;
    if (q.back() != '\n') dst += '\n';
  };
  std::set<string> seen;
  string out;
  for (const rfd4p::cif::Block& block : blocks) {
    const auto atoms = block.find("chem_comp_atom");
    if (atoms == block.end() || !atoms->second.count("comp_id")) continue;
    const vector<string>& ids = atoms->second.at("comp_id");
    vector<string> order;
    for (const string& id : ids) if (std::find(order.begin(), order.end(), id) == order.end()) order.push_back(id);
    for (const string& id : order) {
      if (!seen.insert(id).second) continue;
      string text = "data_" + id + "\n#\n";
      // `_chem_comp`'s row for the code, else its id alone
      const auto comp = block.find("chem_comp");
      bool wrote = false;
      if (comp != block.end() && comp->second.count("id")) {
        const vector<string>& cids = comp->second.at("id");
        for (size_t r = 0; r < cids.size() && !wrote; ++r) {
          if (cids[r] != id) continue;
          for (const auto& [col, v] : comp->second) if (r < v.size()) appendPair(text, "_chem_comp." + col, v[r]);
          wrote = true;
        }
      }
      if (!wrote) appendPair(text, "_chem_comp.id", id);
      text += "#\n";
      for (const char* cat : {"chem_comp_atom", "chem_comp_bond"}) {
        const auto c = block.find(cat);
        if (c == block.end() || !c->second.count("comp_id")) continue;
        const vector<string>& rows = c->second.at("comp_id");
        string body;
        for (size_t r = 0; r < rows.size(); ++r) {
          if (rows[r] != id) continue;
          string line;
          for (const auto& [col, v] : c->second) {
            const string q = quote(r < v.size() ? v[r] : string("?"));
            if (!line.empty() && line.back() != '\n' && q[0] != '\n') line += ' ';
            if (q[0] == '\n' && (line.empty() || line.back() == '\n')) line.append(q, 1, string::npos);
            else line += q;
          }
          if (!line.empty() && line.back() != '\n') line += '\n';
          body += line;
        }
        if (body.empty()) continue;
        text += "loop_\n";
        for (const auto& [col, v] : c->second) text += "_" + string(cat) + "." + col + "\n";
        text += body + "#\n";
      }
      out += text;
    }
  }
  return out;
}

// readAnnotations numbers the selected atoms of each input from zero, before contigs and
// filtering. Shift once per file. Slices of the same file must keep their common numbering.
inline void remapBasepairSources(vector<atoms::AtomArray>& parts) {
  int offset = 0;
  for (auto& part : parts) {
    const size_t n = part.n();
    if (n > (size_t)(std::numeric_limits<int>::max() - offset))
      throw std::runtime_error("Too many atoms for combined basepair indices");
    auto shift = [&](int index) {
      if (index == -1) return -1;
      if (index < 0 || (size_t)index >= n) throw std::runtime_error("Basepair atom index outside input");
      return index + offset;
    };
    auto src = part.ann.ints.find("annotation_src-atom-index_1_atom");
    auto lists = part.ann.strings.find("condition_basepair-partners_1_atom");
    if (src != part.ann.ints.end()) {
      src->second.resize(n, -1);
      for (int& index : src->second) index = shift(index);
    }
    if (lists != part.ann.strings.end()) {
      lists->second.resize(n);
      for (size_t i = 0; i < n; ++i) {
        string& list = lists->second[i];
        if (src == part.ann.ints.end() || src->second[i] < 0) { list.clear(); continue; }
        string shifted;
        for (const int index : cif::basepairPartners(list)) {
          if (!shifted.empty()) shifted += ',';
          shifted += std::to_string(shift(index));
        }
        list = std::move(shifted);
      }
    }
    offset += (int)n;  // Even a file with no basepair columns occupies its full range.
  }
}

static string conditionGroup(const lf::Json& group, const string& key) {
  if (group.isString()) return group.s;
  if (group.isNumber() && std::isfinite(group.n) && std::trunc(group.n) == group.n &&
      group.n >= -9007199254740992.0 && group.n <= 9007199254740992.0)
    return std::to_string((long long)group.n);
  throw std::runtime_error(key + ": condition group must be a string or an integer in [-2^53, 2^53]");
}

int run(int argc, char** argv) try {
  lf::canonicalWeightsArgs(argc, argv);   // (--int8= and --bundle=: --weights='s old names)
  using lf::Json;
  using lf::parseJson;
  using rfd4p::Schedule;
  using rfd4p::Rng;
  using rfd4p::bbCaSchedule;
  using rfd4p::latentSchedule;
  using rfd4p::CENTERING_SCALE;
  string out, specPath, weightsDir, configPath, int8Dir, dumpCif, exampleId, ccdFile;
  int splitAt = 0;
  bool realize = false, atomize = false, unannotated = false;
  string contigStr, selectStr, condJson;
  int seed = 0, step = 0, length = 0;
  bool generate = false;
  string recycleSchedule = tables::DEFAULT_RECYCLE_SCHEDULE;
  rfd4p::PartialRequest partialReq;
  vector<string> metricsTags;
  rfd4p::SamplerCfg sampler = rfd4p::defaultSampler();
  auto parseStrictInt = [](const char* flag, const char* s, int lo, int hi, int& dst) -> bool {
    if (!s || !*s) { fprintf(stderr, "%s requires an integer\n", flag); return false; }
    errno = 0;
    char* end = nullptr;
    const long long v = strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0' || v < lo || v > hi) {
      fprintf(stderr, "%s requires an integer in [%d, %d], got '%s'\n", flag, lo, hi, s);
      return false;
    }
    dst = (int)v;
    return true;
  };
  // 🔴 AN EMPTY VALUE IS A VALUE THE CALLER MEANT TO GIVE AND DID NOT, refused by name rather than
  // read as a flag left out (#426, and #560 for prepare-input's non-path flags). `--ccd-dir=` has
  // refused one since it landed; every other valued flag here read its value with `.substr` and
  // then tested it with `.empty()`, so a blank was indistinguishable from an absent flag - and for
  // `--dump-cif=`, `--select=`, `--contig=` and `--conditions=` that test is the DUMP MODE
  // SELECTOR, so a blank silently ran a different diagnostic and exited 0.
  auto valued = [](const string& a, size_t n, const char* what, string& dst) -> bool {
    if (a.size() == n) { fprintf(stderr, "%s names no %s\n", a.c_str(), what); return false; }
    dst = a.substr(n);
    return true;
  };
  for (int i = 1; i < argc; ++i) {
    const string a = argv[i];
    if (a.rfind("--", 0) != 0) { out = a; continue; }
    if (!a.compare(0, 7, "--spec=")) { if (!valued(a, 7, "file", specPath)) return 1; }
    else if (!a.compare(0, 10, "--example=")) { if (!valued(a, 10, "example", exampleId)) return 1; }
    else if (!a.compare(0, 6, "--ccd=")) { if (!valued(a, 6, "file", ccdFile)) return 1; }
    else if (!a.compare(0, 10, "--ccd-dir=")) {   // (the fetched-component cache, cpp/featurise/ccd.h)
      if (a.size() == 10) { fprintf(stderr, "--ccd-dir= names no directory\n"); return 1; }
      lf::setCcdCacheDir(a.substr(10));
    }
    else if (!a.compare(0, 10, "--weights=")) { if (!valued(a, 10, "directory", weightsDir)) return 1; }
    else if (!a.compare(0, 11, "--dump-cif=")) { if (!valued(a, 11, "file", dumpCif)) return 1; }
    else if (!a.compare(0, 8, "--split=")) {
      if (!parseStrictInt("--split", a.c_str() + 8, 0, INT32_MAX, splitAt)) return 1;
    }
    else if (a == "--realize") realize = true;
    else if (a == "--atomize") { realize = true; atomize = true; }
    else if (a == "--unannotated") unannotated = true;
    else if (!a.compare(0, 9, "--contig=")) { if (!valued(a, 9, "contig", contigStr)) return 1; }
    else if (!a.compare(0, 9, "--select=")) { if (!valued(a, 9, "selection", selectStr)) return 1; }
    else if (!a.compare(0, 13, "--conditions=")) { if (!valued(a, 13, "conditions", condJson)) return 1; }
    else if (!a.compare(0, 9, "--config=")) { if (!valued(a, 9, "file", configPath)) return 1; }
    else if (!a.compare(0, 7, "--seed=")) {   // (strict: featurise/run_flags.h)
      uint64_t value = 0;
      if (!lf::seedFlag(a.c_str() + 7, value, INT32_MAX)) return 1;
      seed = (int)value;
    }
    else if (!a.compare(0, 7, "--step=")) {
      if (!parseStrictInt("--step", a.c_str() + 7, 0, 100000, step)) return 1;
    }
    else if (!a.compare(0, 9, "--length=")) {
      if (!parseStrictInt("--length", a.c_str() + 9, 1, 100000, length)) return 1;
    }
    else if (a == "--generate") generate = true;
    else if (!a.compare(0, 10, "--recycle=")) { if (!valued(a, 10, "schedule", recycleSchedule)) return 1; }
    else { fprintf(stderr, "unknown flag %s\n", a.c_str()); return 1; }
  }
  // 🔴 THE mmCIF / STRUCTURE DIAGNOSTIC DUMP (`--dump-cif`). Runs the native structure reader,
  // derived chemistry (`deriveChemistry`, `buildBonds`, `computeIds`), annotations, chirality and
  // optional `--unannotated` / `--select=` / `--conditions=` / `--contig=` / `--realize` / `--atomize`
  // stages and prints their columns for `gate.py` to compare field by field against the reference.
  //
  if (!dumpCif.empty()) {
    // 🔴 ONE DIAGNOSTIC STAGE A RUN, AND IT SAYS SO. The stages below are a chain of
    // `if (asked) { ...; return 0; }`, so whichever came first won and every other stage the
    // caller asked for was dropped byte for byte, rc=0 - `--unannotated --select=...` is
    // identical to `--unannotated` alone. `--realize` / `--atomize` are read by the plain dump
    // only, so a stage flag dropped those too. The comment above lists all six as though they
    // compose; they do not, and a dropped diagnostic reads as a passing one.
    {
      vector<const char*> asked;
      if (unannotated) asked.push_back("--unannotated");
      if (!selectStr.empty()) asked.push_back("--select=");
      if (!condJson.empty()) asked.push_back("--conditions=");
      // `--contig=` is a stage of its own, and the one that also composes - `--conditions=` runs it
      // over the structure first (`applyContig`, below) against the input's own numbering.
      if (!contigStr.empty() && condJson.empty()) asked.push_back("--contig=");
      if (asked.size() > 1) {
        string list;
        for (const char* k : asked) list += (list.empty() ? "" : ", ") + string(k);
        fprintf(stderr, "--dump-cif runs one stage: %s name %zu. Give one.\n", list.c_str(), asked.size());
        return 1;
      }
      if (!asked.empty() && (realize || atomize || splitAt > 0)) {
        fprintf(stderr, "%s is read by --dump-cif's plain dump only, not by %s\n",
                atomize ? "--atomize" : realize ? "--realize" : "--split", asked[0]);
        return 1;
      }
    }
    bool opened = false;
    const string text = rfd4p::bcif::readStructureFile(dumpCif, &opened);
    if (!opened) { fprintf(stderr, "no %s\n", dumpCif.c_str()); return 1; }
    // `--contig=` runs `applyContig` over the structure and dumps what it assembled, which is
    // the one stage between the reader and the transforms.
    const rfd4p::cif::Block block = rfd4p::bcif::parseStructure(text);
    rfd4p::cif::AtomSite a = rfd4p::cif::readAtomSite(block);
    rfd4p::cif::deriveChemistry(a, block);
    if (unannotated) {
      // `--unannotated` is the load a JOB does: `input_as_annotated_cif` defaults to false, so
      // the file's own conditions are discarded and the arginines are re-labelled.
      // Its dictionary entries as a job's (`--ccd=`, else RCSB), and the chemistry the link
      // products change - charge, element and every bond - beside each atom.
      const rfd4p::atoms::AtomArray src =
          rfd4p::atoms::fromBlock(block, false, rfd4p::fresh::ccdBlocksForRawBlock(block, ccdFile));
      printf("unann\t%zu\t%zu\t%zu\t%zu\n", src.n(), src.ann.ints.size(),
             src.ann.floats.size(), src.ann.strings.size());
      for (size_t i = 0; i < src.n(); ++i) {
        printf("ua\t%s\t%s\t%.17g\t%.17g\t%.17g\t%s\t%s\t%d\t%d\t%s\t%.17g\n", src.site.resName[i].c_str(),
               src.site.atomName[i].c_str(), src.site.x[i], src.site.y[i], src.site.z[i],
               src.site.chainId[i].c_str(), src.site.element[i].c_str(), src.site.charge[i], src.site.resId[i],
               src.site.insCode[i].c_str(), src.site.occupancy[i]);
      }
      for (const rfd4p::cif::Bond& b : src.bonds) printf("ub\t%d\t%d\t%d\n", b.u, b.v, b.type);
      return 0;
    }
    if (!selectStr.empty()) {
      // `--select=` evaluates one selection against the structure and dumps the mask, which is
      // the only way to hold the path language to the reference's without a whole job.
      rfd4p::atoms::AtomArray src = rfd4p::atoms::fromBlock(block);
      const vector<uint8_t> m = rfd4p::selection::evalSelection(src, selectStr);
      printf("select\t%zu", m.size());
      for (const uint8_t v : m) printf("\t%d", (int)v);
      printf("\n");
      return 0;
    }
    if (!condJson.empty()) {
      // `--conditions=<json>` with `--contig=` runs the spec path over the structure: contig,
      // then conditions against the INPUT's residue numbers, and dumps every annotation they
      // wrote.
      rfd4p::atoms::AtomArray src = rfd4p::atoms::fromBlock(block);
      vector<int> originalResId = src.site.resId;
      if (!contigStr.empty()) {
        const rfd4p::contig::Applied applied = rfd4p::contig::applyContig(src, contigStr);
        src = applied.atomArray;
        originalResId = applied.originalResId;
      }
      const Json cj = lf::parseJson(condJson);
      rfd4p::conditions::Spec spec;
      if (cj.isObject()) {
        for (const auto& [key, arms] : cj.o) {
          for (const auto& [value, sels] : arms.o) {
            vector<rfd4p::conditions::Entry> list;
            if (sels.isArray()) {
              for (const Json& e : sels.a) {
                rfd4p::conditions::Entry entry;
                entry.keys = e.isObject() ? e.o.size() : 0;
                const Json* sel = e.get("select");
                if (sel && sel->isString()) entry.select = sel->s;
                const Json* grp = e.get("group");
                if (grp && !Json::absent(grp)) {
                  entry.hasGroup = true;
                  entry.group = conditionGroup(*grp, key);
                }
                list.push_back(entry);
              }
            }
            auto sAt = std::find_if(spec.begin(), spec.end(),
                                    [&, &key = key](const auto& kv) { return kv.first == key; });
            if (sAt == spec.end()) { spec.push_back({key, {}}); sAt = spec.end() - 1; }
            sAt->second.push_back({value, list});
          }
        }
      }
      rfd4p::conditions::applyConditions(src, spec, originalResId);
      printf("cond\t%zu\n", src.n());
      // 🔴 `res_id` TOO, because the whole function runs with the INPUT's numbering swapped in
      // and puts the assembled one back at the end. Dumping only the annotations leaves that
      // restore unobserved - removing it left every case green.
      printf("condresid");
      for (const int v : src.site.resId) printf("\t%d", v);
      printf("\n");
      for (const auto& [key, v] : src.ann.ints) {
        printf("condi\t%s", key.c_str());
        for (const int x : v) printf("\t%d", x);
        printf("\n");
      }
      for (const auto& [key, v] : src.ann.floats) {
        printf("condf\t%s", key.c_str());
        for (const double x : v) printf("\t%.17g", x);
        printf("\n");
      }
      for (const auto& [key, v] : src.ann.strings) {
        printf("conds\t%s", key.c_str());
        for (const string& x : v) printf("\t%s", x.c_str());
        printf("\n");
      }
      return 0;
    }
    if (!contigStr.empty()) {
      rfd4p::atoms::AtomArray src = rfd4p::atoms::fromBlock(block);
      const rfd4p::contig::Applied applied = rfd4p::contig::applyContig(src, contigStr);
      const rfd4p::atoms::AtomArray& r = applied.atomArray;
      printf("contig\t%zu\n", r.n());
      auto seg = [&](const char* key) -> const vector<int>* {
        auto it = r.ann.ints.find(key);
        return it == r.ann.ints.end() ? nullptr : &it->second;
      };
      const vector<int>* mn = seg("annotation_expsegmin_1_residue");
      const vector<int>* mx = seg("annotation_expsegmax_1_residue");
      const vector<int>* uid = seg("_expseg_uid");
      // 🔴 TWO OF THE SENTINEL'S OTHER ANNOTATIONS, because it is SLICED from a real atom and
      // every annotation it inherits has to be reset to its default - without a column here
      // that reset is unobserved and a stub arrives conditioned like its neighbour.
      const vector<int>* cidx = seg("condition_index_1_residue");
      auto cseqIt = r.ann.strings.find("condition_sequence_1_residue");
      const vector<string>* cseq = cseqIt == r.ann.strings.end() ? nullptr : &cseqIt->second;
      for (size_t i = 0; i < r.n(); ++i) {
        printf("cg\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%.17g\t%.17g\t%.17g"
               "\t%d\t%s\n",
               r.site.resName[i].c_str(), r.site.atomName[i].c_str(), r.site.element[i].c_str(),
               r.site.chainId[i].c_str(), r.site.resId[i], r.site.chainType[i],
               mn && i < mn->size() ? (*mn)[i] : -1, mx && i < mx->size() ? (*mx)[i] : -1,
               uid && i < uid->size() ? (*uid)[i] : -1, applied.originalResId[i],
               r.ids.chainIid[i].c_str(), r.site.x[i], r.site.y[i], r.site.z[i],
               cidx && i < cidx->size() ? (*cidx)[i] : -99,
               cseq && i < cseq->size() ? (*cseq)[i].c_str() : "?");
      }
      for (const rfd4p::cif::Bond& b : r.bonds) printf("cgbond\t%d\t%d\t%d\n", b.u, b.v, b.type);
      return 0;
    }
    printf("n %zu\n", a.n);
    for (size_t i = 0; i < a.n; ++i) {
      printf("%s\t%s\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g"
             "\t%d\t%d\t%d\t%d\t%d\t%s\n",
             a.element[i].c_str(), a.atomName[i].c_str(), a.resName[i].c_str(),
             a.chainId[i].c_str(), a.insCode[i].c_str(), a.labelAltId[i].c_str(), a.resId[i],
             a.authSeqId[i], a.atomId[i], a.labelEntityId[i], (int)a.hetero[i], a.x[i],
             a.y[i], a.z[i], a.bFactor[i], a.occupancy[i],
             a.charge[i], a.atomicNumber[i], (int)a.isAromatic[i], (int)a.isLeavingAtom[i],
             a.chainType[i], a.chemCompType[i].c_str());
    }
    const vector<rfd4p::cif::Bond> bonds = rfd4p::cif::buildBonds(a, block);
    for (const rfd4p::cif::Bond& b : bonds) printf("bond\t%d\t%d\t%d\n", b.u, b.v, b.type);
    const rfd4p::cif::Ids ids = rfd4p::cif::computeIds(a, bonds);
    for (size_t i = 0; i < a.n; ++i) {
      printf("id\t%s\t%d\t%d\t%d\t%d\t%s\t%s\t%d\n", ids.pnUnitId[i].c_str(),
             ids.moleculeId[i], ids.chainEntity[i], ids.pnUnitEntity[i], ids.moleculeEntity[i],
             ids.chainIid[i].c_str(), ids.pnUnitIid[i].c_str(), ids.moleculeIid[i]);
    }
    const rfd4p::cif::Annotations ann = rfd4p::cif::readAnnotations(a, block, a.selected);
    for (const auto& [name, v] : ann.ints) {
      printf("ann\ti\t%s", name.c_str());
      for (int x : v) printf("\t%d", x);
      printf("\n");
    }
    for (const auto& [name, v] : ann.floats) {
      printf("ann\tf\t%s", name.c_str());
      for (double x : v) printf("\t%.17g", x);
      printf("\n");
    }
    for (const auto& [name, v] : ann.strings) {
      printf("ann\ts\t%s", name.c_str());
      for (const auto& x : v) printf("\t%s", x.c_str());
      printf("\n");
    }
    const rfd4p::chirality::Stereo st = rfd4p::chirality::annotate(a, bonds, ann, {});
    printf("chiral");
    for (int t : st.chiralType) printf("\t%d", t);
    printf("\nstereobond");
    for (uint8_t b : st.stereogenicBondAtoms) printf("\t%d", (int)b);
    printf("\n");
    const rfd4p::chirality::Features cf = rfd4p::chirality::features(a, bonds, ann, st, {}, {});
    printf("chirfeat");
    for (float v : cf.chirality) printf("\t%.9g", (double)v);
    printf("\nchircenter");
    for (uint8_t v : cf.isChiralCenter) printf("\t%d", (int)v);
    printf("\nchirframe");
    for (int v : cf.frameAtoms) printf("\t%d", v);
    printf("\nchirowner");
    for (int v : cf.slotOwner) printf("\t%d", v);
    printf("\nchirtetra");
    for (int v : cf.tetrahedralVertices) printf("\t%d", v);
    printf("\n");
    // The first transform stages, which a reader can run without the rest of the pipeline.
    rfd4p::atoms::AtomArray arr;
    arr.site = a;
    arr.ann = ann;
    arr.bonds = bonds;
    arr.ids = ids;
    arr.stereo = st;
    // 🔴 THE ROUND TRIP IS THE SLICE/CONCAT GATE. Those two are the only primitives the rest of
    // the pipeline has for inserting and dropping atoms, and a column they forget keeps its OLD
    // values through an insertion - a wrong answer in a field nothing else looks at. Cutting the
    // array in two and putting it back must reproduce it exactly, which `--split=K` asks for and
    // the checker diffs against the un-split dump.
    if (splitAt > 0 && splitAt < (int)arr.n()) {
      arr = rfd4p::atoms::concat({rfd4p::atoms::slice(arr, 0, splitAt),
                                  rfd4p::atoms::slice(arr, splitAt, (int)arr.n())});
    }
    rfd4p::atoms::ensureChemicalFlags(arr);
    rfd4p::atoms::addSrcComponentAnnotation(arr);
    rfd4p::atoms::computeWithinChainSourceResIdx(arr);
    if (realize) {
      rfd4p::atoms::PipelineRng prng((uint32_t)seed);
      rfd4p::atoms::realizeExpandableSegments(arr, prng);
      if (atomize) {
        // 🔴 THE WHOLE DRIVER, NOT A HAND-WRITTEN SEQUENCE. `runValidationPipeline` owns the
        // order - including the SECOND `addGlobalTokenIdAnnotation`, which a hand-written
        // sequence here dropped and the gate could not see, because the gate's JavaScript side
        // was sequenced by the same hand. Both sides drive their own driver now.
        const rfd4p::featurise::Batch sb = rfd4p::featurise::runValidationPipeline(arr, prng, 64, true, false);
        const rfd4p::atoms::Centroid centroid{{sb.centroidWithoutCond[0],
                                               sb.centroidWithoutCond[1],
                                               sb.centroidWithoutCond[2]}};
        const vector<int> slots = rfd4p::atoms::buildAtom37Slots(arr);
        printf("atomized\t%zu\n", arr.n());
        printf("azcentroid\t%.17g\t%.17g\t%.17g\n", (double)centroid.v[0], (double)centroid.v[1],
               (double)centroid.v[2]);
        {
          // The batch `runValidationPipeline` returned - not a second one built beside it,
          // which would draw its two permutations again from a stream the first had advanced.
          printf("azbatch\t%d\n", sb.n);
          const auto ints = [&](const char* name, const auto& v) {
            long long sum = 0, nz = 0, weighted = 0;
            for (size_t i = 0; i < v.size(); ++i) {
              const long long x = (long long)v[i];
              sum += x;
              if (x) { ++nz; weighted += x * (long long)(i % 1000003); }
            }
            printf("azbatch\t%s\t%zu\t%lld\t%lld\t%lld\n", name, v.size(), sum, nz, weighted);
          };
          const auto reals = [&](const char* name, const vector<float>& v) {
            // NaN is COUNTED rather than summed: these columns are mostly NaN by design, and a
            // sum over them says only "NaN" however wrong the finite entries are.
            double sum = 0;
            long long nan = 0, nz = 0;
            for (size_t i = 0; i < v.size(); ++i) {
              if (std::isnan(v[i])) { ++nan; continue; }
              sum += (double)v[i] * (double)((i % 1000003) + 1);
              if (v[i] != 0.f) ++nz;
            }
            printf("azbatch\t%s\t%zu\t%.9g\t%lld\t%lld\n", name, v.size(), sum, nan, nz);
          };
          ints("residue_type", sb.residueType);
          ints("condition_sequence", sb.conditionSequence);
          ints("token_type", sb.tokenType);
          ints("tok_idx", sb.tokIdx);
          ints("chain_iid", sb.chainIid);
          ints("molecule_iid", sb.moleculeIid);
          ints("molecule_entity_id", sb.moleculeEntityId);
          ints("supports_local_latent", sb.supportsLocalLatent);
          ints("is_in_context_conditioning", sb.isInContextConditioning);
          ints("is_resolved_mask", sb.isResolvedMask);
          ints("insertion_source_idx", sb.insertionSourceIdx);
          ints("coord_cond_mask", sb.coordCondMask);
          ints("condition_secondary_structure", sb.secondaryStructure);
          ints("condition_index_group", sb.indexGroup);
          ints("cath_label", sb.cathLabel);
          ints("atom37_mask", sb.atom37Mask);
          ints("element", sb.element);
          ints("ground_truth_element", sb.groundTruthElement);
          ints("charge", sb.charge);
          ints("incident_bond_type_counts", sb.incidentBondTypeCounts);
          ints("condition_index", sb.conditionIndex);
          ints("condition_coordinate_group", sb.coordGroup);
          ints("condition_hotspot", sb.hotspot);
          ints("condition_rasa", sb.rasaBinned);
          ints("condition_hbond", sb.hbond);
          ints("condition_pistack", sb.pistack);
          ints("condition_pication", sb.pication);
          ints("condition_saltbridge", sb.saltbridge);
          ints("condition_hydrophobic", sb.hydrophobic);
          ints("condition_metal_coord", sb.metalCoord);
          ints("chiral_frame_atoms", sb.chiralFrameAtoms);
          ints("chiral_slot_owner", sb.chiralSlotOwner);
          ints("tetrahedral_vertices", sb.tetrahedralVertices);
          ints("bond_mask", sb.bondMask);
          ints("bond_order", sb.bondOrder);
          ints("is_aromatic", sb.isAromatic);
          ints("token_bond_path_length", sb.tokenBondPathLength);
          ints("canonical_polymer_ordering", sb.canonicalPolymerOrdering);
          reals("coords", sb.coords);
          reals("coords_nm", sb.coordsNm);
          reals("condition_coordinate", sb.condCoord);
          reals("condition_internal_coordinate", sb.condInternalCoord);
          reals("condition_chain_centroid", sb.chainCentroid);
          reals("chirality", sb.chirality);
          reals("loss_weight", sb.lossWeight);
          reals("seq_prob", sb.seqProb);
          printf("azbatch\tcentroid\t3\t%.17g\t%.17g\t%.17g\n", (double)sb.centroidWithoutCond[0],
                 (double)sb.centroidWithoutCond[1], (double)sb.centroidWithoutCond[2]);
        }
        {
          const rfd4p::atoms::TokenBondFeatures tb = rfd4p::atoms::computeTokenBondFeatures(arr);
          printf("aztb\t%zu\n", tb.n);
          // 🔴 THE PLANES AS CHECKSUMS AND AS NON-ZERO ENTRIES, not element by element: at 924
          // atoms these are five 924x924 matrices and printing them whole is 4 million numbers
          // a structure. A checksum that weights by POSITION catches a transpose, which a sum
          // would not.
          const auto plane = [&](const char* name, auto get) {
            long long sum = 0, nz = 0, weighted = 0;
            for (size_t i = 0; i < tb.n * tb.n; ++i) {
              const long long v = (long long)get(i);
              sum += v;
              if (v) { ++nz; weighted += v * (long long)(i % 1000003); }
            }
            printf("aztb\t%s\t%lld\t%lld\t%lld\n", name, sum, nz, weighted);
          };
          plane("bond_mask", [&](size_t i) { return tb.bondMask[i]; });
          plane("bond_order", [&](size_t i) { return tb.bondOrder[i]; });
          plane("is_aromatic", [&](size_t i) { return tb.isAromatic[i]; });
          plane("path_length", [&](size_t i) { return tb.pathLength[i]; });
          plane("canonical", [&](size_t i) { return tb.canonical[i]; });
        }
        for (const char* key : {"condition_coordinate_1_atom", "condition_ChainCentroid_1_atom"}) {
          auto it = arr.ann.floats.find(key);
          if (it == arr.ann.floats.end()) continue;
          printf("azshift\t%s", key);
          for (double v : it->second) printf("\t%.17g", v);
          printf("\n");
        }
        for (size_t i = 0; i < arr.n(); ++i) {
          printf("azfin\t%.17g\t%.17g\t%.17g\t%d\t%d\n", arr.coordToBeNoisedX[i],
                 arr.coordToBeNoisedY[i], arr.coordToBeNoisedZ[i],
                 (int)arr.supportsLocalLatent[i], slots[i]);
        }
        for (size_t i = 0; i < arr.n(); ++i) {
          printf("azun\t%d\t%d\t%s\n", arr.insertionSourceIdx[i], (int)arr.isUnindexedSource[i],
                 arr.ids.chainIid[i].c_str());
        }
        {
          const vector<int>& g = arr.ann.ints["condition_index-group_1_token"];
          printf("azgrp");
          for (int v : g) printf("\t%d", v);
          printf("\n");
        }
        {
          const vector<int>& g = arr.ann.ints["condition_CoordinateGroup_1_atom"];
          const vector<double>& ic = arr.ann.floats["condition_InternalCoordinate_1_atom"];
          for (size_t i = 0; i < arr.n(); ++i) {
            printf("azic\t%d\t%.17g\t%.17g\t%.17g\n", i < g.size() ? g[i] : -1,
                   ic.size() == arr.n() * 3 ? ic[i * 3] : NAN,
                   ic.size() == arr.n() * 3 ? ic[i * 3 + 1] : NAN,
                   ic.size() == arr.n() * 3 ? ic[i * 3 + 2] : NAN);
          }
        }
        for (size_t i = 0; i < arr.n(); ++i) {
          printf("azxyz\t%.17g\t%.17g\t%.17g\n", arr.site.x[i], arr.site.y[i], arr.site.z[i]);
        }
        for (const string& s : arr.ann.strings["condition_sequence_1_residue"]) {
          printf("azseq\t%s\n", s.c_str());
        }
        // 🔴 THE COLUMNS THAT EXIST, NAMED - because the stage DELETES one that ends up entirely
        // NaN, and a comparison over a fixed list of 28 cannot tell an absent column from a
        // present one full of NaN.
        for (const char* tok : rfd4p::tables::STANDARD_POLYMER_RESIDUES) {
          const string key = string("condition_sequence-probability-") + tok + "_1_residue";
          auto it = arr.ann.floats.find(key);
          if (it == arr.ann.floats.end()) continue;
          printf("azprob\t%s", tok);
          for (double v : it->second) printf("\t%.17g", v);
          printf("\n");
        }
        for (size_t i = 0; i < arr.n(); ++i) {
          printf("az\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\n", arr.site.resName[i].c_str(),
                 arr.site.atomName[i].c_str(), arr.site.element[i].c_str(), arr.site.resId[i],
                 arr.atomId[i], arr.tokenId[i], (int)arr.atomize[i],
                 (int)arr.isCovalentModification[i]);
        }
        for (const rfd4p::cif::Bond& b : arr.bonds) {
          printf("azbond\t%d\t%d\t%d\n", b.u, b.v, b.type);
        }
        return 0;
      }
      printf("realized\t%zu\n", arr.n());
      // 🔴 `_expseg_uid` IS ABSENT WHERE THERE WAS NOTHING TO EXPAND, because the stage returns
      // before creating it - which is the reference's behaviour and which `operator[]` on a map
      // turns into an empty vector and a read past its end. Asking the map first is the fix; a
      // segfault on the one shipped structure with no expandable segment was the symptom.
      auto uidIt = arr.ann.ints.find("_expseg_uid");
      const vector<int>* uid = uidIt == arr.ann.ints.end() ? nullptr : &uidIt->second;
      for (size_t i = 0; i < arr.n(); ++i) {
        printf("rz\t%s\t%s\t%s\t%d\t%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g\n",
               arr.site.resName[i].c_str(), arr.site.atomName[i].c_str(),
               arr.site.element[i].c_str(), arr.site.resId[i], arr.site.authSeqId[i],
               uid && i < uid->size() ? (*uid)[i] : -1, arr.site.x[i], arr.site.y[i],
               arr.site.z[i],
               arr.site.occupancy[i]);
      }
      for (const rfd4p::cif::Bond& b : arr.bonds) {
        printf("rzbond\t%d\t%d\t%d\n", b.u, b.v, b.type);
      }
      return 0;
    }
    const std::pair<const char*, const vector<uint8_t>*> flags[] = {
        {"is_protein", &arr.isProtein}, {"is_rna", &arr.isRna}, {"is_dna", &arr.isDna},
        {"is_nucleic_acid", &arr.isNucleicAcid},
        {"is_protein_backbone", &arr.isProteinBackbone},
        {"is_rna_backbone", &arr.isRnaBackbone}, {"is_dna_backbone", &arr.isDnaBackbone},
        {"is_nucleic_acid_backbone", &arr.isNucleicAcidBackbone},
        {"is_standard_aa", &arr.isStandardAa},
        {"is_standard_or_unknown_aa", &arr.isStandardOrUnknownAa},
        {"is_standard_unknown_or_masked_aa", &arr.isStandardUnknownOrMaskedAa},
        {"is_standard_rna", &arr.isStandardRna},
        {"is_standard_or_unknown_rna", &arr.isStandardOrUnknownRna},
        {"is_standard_unknown_or_masked_rna", &arr.isStandardUnknownOrMaskedRna},
        {"is_standard_dna", &arr.isStandardDna},
        {"is_standard_or_unknown_dna", &arr.isStandardOrUnknownDna},
        {"is_standard_unknown_or_masked_dna", &arr.isStandardUnknownOrMaskedDna}};
    for (const auto& [name, v] : flags) {
      printf("flag\t%s", name);
      for (uint8_t x : *v) printf("\t%d", (int)x);
      printf("\n");
    }
    printf("srccomp");
    for (const auto& v : arr.ann.strings["annotation_src-component_1_atom"]) {
      printf("\t%s", v.c_str());
    }
    printf("\nwithinchain");
    for (int v : arr.withinChainSourceResIdx) printf("\t%d", v);
    printf("\n");
    for (const auto& [name, values] : a.extra) printf("extra\t%s\n", name.c_str());
    return 0;
  }

  // --weights= names af3-any-model's rfd4p/ (read as published) or a float32 export (export_weights.mjs)
  if (!weightsDir.empty() && !lf::isFloat32ExportOrExit(weightsDir)) { int8Dir = weightsDir; weightsDir.clear(); }
  if (out.empty() || (weightsDir.empty() && int8Dir.empty()) || (specPath.empty() && !length)) {
    fprintf(stderr, "usage: rfd4p-featurise <out dir> --weights=<dir> "
                    "(--spec=<job.json> | --length=N) [--config=<config.json>] [--seed=N] "
                    "[--step=N]\n");
    return 1;
  }
  // The checkpoint's own feature lists and widths, from the same config.json the port reads.
  if (configPath.empty()) {
    if (int8Dir.empty()) { fprintf(stderr, "--weights=<dir> names no config.json: --config=<config.json>\n"); return 1; }
    configPath = int8Dir + "/config.json";
  }
  string text;
  {
    FILE* f = fopen(configPath.c_str(), "rb");
    if (!f) { fprintf(stderr, "no %s\n", configPath.c_str()); return 1; }
    char buf[65536];
    size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, got);
    fclose(f);
  }
  const Json root = parseJson(text);
  const Json* nn = root.get("config") ? root.get("config")->get("nn") : nullptr;
  if (!nn) { fprintf(stderr, "%s has no config.nn\n", configPath.c_str()); return 1; }
  auto strings = [](const Json* v) {
    vector<string> out;
    if (v && v->isArray()) for (const Json& e : v->a) out.push_back(e.s);
    return out;
  };
  auto num = [&](const char* k, double fallback) {
    const Json* v = nn->get(k);
    return v && v->isNumber() ? v->n : fallback;
  };
  auto cfgInt = [&](const Json* o, const char* k, int fallback, int lo, int hi) -> int {
    const Json* v = o ? o->get(k) : nullptr;
    if (!v || Json::absent(v)) return fallback;
    if (!v->isNumber() || !std::isfinite(v->n) || v->n != std::floor(v->n) ||
        v->n < (double)lo || v->n > (double)hi) {
      fprintf(stderr, "%s: config '%s' must be an integer in [%d, %d]\n", configPath.c_str(), k, lo, hi);
      exit(1);
    }
    return (int)v->n;
  };
  const Json* ae = root.get("config")->get("autoencoder_config");
  const Json* nnAe = ae ? ae->get("nn_ae") : nullptr;
  const Json* dec = nnAe ? nnAe->get("decoder") : nullptr;
  if (!dec) { fprintf(stderr, "%s has no decoder config\n", configPath.c_str()); return 1; }
  Config cfg;
  cfg.featsSeq = strings(nn->get("feats_seq"));
  cfg.featsCondSeq = strings(nn->get("feats_cond_seq"));
  cfg.featsPairRepr = strings(nn->get("feats_pair_repr"));
  cfg.featsPairCond = strings(nn->get("feats_pair_cond"));
  cfg.seqSepDim = cfgInt(nn, "seq_sep_dim", 64, 1, 100000);
  cfg.xtPairDistDim = cfgInt(nn, "xt_pair_dist_dim", 30, 3, 100000);
  cfg.xtPairDistMin = num("xt_pair_dist_min", 0.1);
  cfg.xtPairDistMax = num("xt_pair_dist_max", 3.0);
  if (!std::isfinite(cfg.xtPairDistMin) || !std::isfinite(cfg.xtPairDistMax)) {
    fprintf(stderr, "%s: xt_pair_dist_min/max must be finite\n", configPath.c_str());
    return 1;
  }
  cfg.tEmbDim = cfgInt(nn, "t_emb_dim", 256, 4, 16384);
  if (cfg.tEmbDim % 2 != 0) {
    fprintf(stderr, "%s: config 't_emb_dim' must be even\n", configPath.c_str());
    return 1;
  }
  auto cfgBool = [](const Json* o, const char* k, bool fallback) {
    const Json* v = o ? o->get(k) : nullptr;
    if (!v || Json::absent(v)) return fallback;
    if (v->kind == Json::Bool) return v->b;
    if (v->isNumber()) return v->n != 0.0;
    return fallback;
  };
  cfg.noiseAlignChirality = cfgBool(nn, "noise_align_chirality", true);
  cfg.noiseAlignChiralityTranslate = cfgBool(nn, "noise_align_chirality_translate", false);
  if (const Json* rc = nn->get("recycle"); rc && rc->isObject()) {
    int gradDepth = 1;
    if (const Json* gr = rc->get("grad"); gr && gr->isString()) {
      if (gr->s == "last2") gradDepth = 2;
      else if (gr->s == "all") gradDepth = cfgInt(rc, "training_max_recycles", 1, 1, 1024);
    }
    cfg.recycleDim = cfgInt(rc, "conditioning_dim", gradDepth, 1, 1024);
  }
  cfg.latentZDim = cfgInt(nnAe, "latent_z_dim", 32, 1, 4096);

  // The job. `--length=N` is one unconditioned segment, the shape the exporter's own flag makes.
  string contig;
  // The conditions, in their ORDER and with their `group:` field.
  rfd4p::conditions::Spec structureConditions;
  vector<int> outputResId, outputChain;
  // The rest of what the page's writer reads off the input atoms (`processSampleToAtoms`), per
  // token and per input atom - see `outputTables` below.
  std::map<string, vector<int>> outputInts;
  string inputPath;
  vector<string> inputPaths;
  bool asAnnotatedCif = false, specMode = false;
  int nsteps = 60;
  if (length) {
    contig = "a1:" + std::to_string(length) + "-" + std::to_string(length) + "P";
  } else {
    string job;
    FILE* f = fopen(specPath.c_str(), "rb");
    if (!f) { fprintf(stderr, "no %s\n", specPath.c_str()); return 1; }
    char buf[65536];
    size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) job.append(buf, got);
    fclose(f);
    // YAML or JSON, as upstream's specs are written in either (yaml.h is the page's reader).
    Json parsed;
    try {
      parsed = rfd4p::yaml::parseSpec(job);
    } catch (const std::exception& e) {
      fprintf(stderr, "%s: %s\n", specPath.c_str(), e.what());
      return 1;
    }
    // 🔴 A SPEC FILE IS EXAMPLES BY NAME, AS UPSTREAM'S IS (`split_global_args`: `global_args`
    // folded into each, an example's own value winning); this port's flat job - an `input` or a
    // `contig` at the top - is the one-example case. Several need `--example=`.
    const bool flat = parsed.isObject() && (parsed.get("input") || parsed.get("contig"));
    Json spec;
    {
      if (!parsed.isObject()) { fprintf(stderr, "A condition spec must be a mapping.\n"); return 1; }
      vector<std::pair<string, Json>> examples;
      if (flat) {
        examples.push_back({"job", parsed});
      } else {
        const Json* globals = parsed.get("global_args");
        if (globals && !globals->isObject()) {
          fprintf(stderr, "condition_spec `global_args` must be a mapping.\n");
          return 1;
        }
        for (const auto& [k, v] : parsed.o) {
          if (k == "global_args") continue;
          if (!v.isObject()) {
            fprintf(stderr, "condition_spec examples must be mappings; invalid entries: %s.\n", k.c_str());
            return 1;
          }
          Json merged = globals ? *globals : Json{};
          merged.kind = Json::Object;
          for (const auto& [ek, ev] : v.o) rfd4p::yaml::put(merged, ek, ev);
          examples.push_back({k, merged});
        }
      }
      if (examples.empty()) { fprintf(stderr, "Condition spec contains no examples.\n"); return 1; }
      string names;
      for (const auto& [k, v] : examples) names += (names.empty() ? "" : ", ") + k;
      const std::pair<string, Json>* chosen = nullptr;
      for (const auto& e : examples) if (e.first == exampleId) chosen = &e;
      if (!exampleId.empty() && !chosen) {
        fprintf(stderr, "no example '%s' in %s; it has %s\n", exampleId.c_str(), specPath.c_str(), names.c_str());
        return 1;
      }
      if (exampleId.empty() && examples.size() > 1) {
        fprintf(stderr, "%s has %zu examples (%s); name one with --example=\n", specPath.c_str(), examples.size(), names.c_str());
        return 1;
      }
      if (!chosen) chosen = &examples[0];
      spec = chosen->second;
      // Named examples (including merged global_args) use the four upstream
      // fields. Flat jobs also accept the options and aliases read below.
      std::set<string> fields{"conditions", "contig", "input", "input_as_annotated_cif"};
      if (flat) {
        fields.insert({"cifUrl", "inputCif", "input_cif", "inputAsAnnotatedCif", "specMode",
                       "nsteps", "recycleSchedule", "recycle_schedule", "sampling",
                       "partialTrajectoryFractionSteps", "partial_trajectory_fraction_steps",
                       "partialTBackbone", "partial_t_backbone", "partialTLatent", "partial_t_latent",
                       "couplePartialT", "couple_partial_t", "inverseFolding", "inverse_folding",
                       "inverseFoldingMethod", "inverse_folding_method", "metricsTags", "metrics_tags"});
      }
      std::set<string> unknown;
      for (const auto& entry : spec.o) if (!fields.count(entry.first)) unknown.insert(entry.first);
      if (!unknown.empty()) {
        auto namesOf = [](const std::set<string>& keys) {
          string list;
          for (const auto& key : keys) list += (list.empty() ? "\"" : ", \"") + key + "\"";
          return list;
        };
        fprintf(stderr, "%s: unrecognized condition_spec field(s) [%s]. Recognized fields: [%s].\n",
                chosen->first.c_str(), namesOf(unknown).c_str(), namesOf(fields).c_str());
        return 1;
      }
    }
    const Json* inputKey = nullptr;
    for (const char* k : {"input", "cifUrl", "inputCif", "input_cif"}) {
      const Json* v = spec.get(k);
      if (!inputKey && !Json::absent(v)) inputKey = v;
    }
    const bool hasInput = inputKey != nullptr;
    // 🔴 A CONTIG IS REQUIRED ONLY WITHOUT AN INPUT. A spec that names a structure and no
    // contig means "take the whole structure"; the reference leaves `originalResId` as the
    // input's own numbering and carries on. Demanding one here refused a job the reference
    // accepts.
    if (!hasInput && Json::absent(spec.get("contig"))) {
      fprintf(stderr, "%s has no contig\n", specPath.c_str());
      return 1;
    }
    if (const Json* v = spec.get("contig"); !Json::absent(v)) {
      if (!v->isString()) { fprintf(stderr, "contig must be a string\n"); return 1; }
      contig = v->s;
    }
    if (const Json* v = spec.get("nsteps"); !Json::absent(v)) {
      if (!v->isNumber() || !std::isfinite(v->n) || v->n != std::floor(v->n) ||
          !(v->n >= 1 && v->n <= 100000)) {
        fprintf(stderr, "nsteps must be an integer from 1 to 100000\n");
        return 1;
      }
      nsteps = (int)v->n;
    }
    for (const char* k : {"recycleSchedule", "recycle_schedule"}) {
      const Json* v = spec.get(k);
      if (!Json::absent(v)) {
        if (!v->isNumber() && !v->isString()) {
          fprintf(stderr, "%s must be a string or integer\n", k);
          return 1;
        }
        recycleSchedule = v->isNumber() ? rfd4p::yaml::keyText(*v) : v->s;
      }
    }
    // `input` is a path or a list of them, and a relative one is the SPEC's (upstream's
    // `_resolve_input_path`), not the working directory's.
    if (inputKey) {
      const string specDir = specPath.find('/') == string::npos ? string(".") : specPath.substr(0, specPath.rfind('/'));
      auto resolved = [&](const string& p) { return !p.empty() && p[0] == '/' ? p : specDir + "/" + p; };
      if (inputKey->isString()) inputPaths.push_back(resolved(inputKey->s));
      else if (inputKey->isArray()) {
        for (const Json& p : inputKey->a) {
          if (!p.isString()) { fprintf(stderr, "input must be a string or a list of strings\n"); return 1; }
          inputPaths.push_back(resolved(p.s));
        }
      } else {
        fprintf(stderr, "input must be a string or a list of strings\n");
        return 1;
      }
      if (!inputPaths.empty()) inputPath = inputPaths[0];
    }
    // 🔴 A JOB IS A SPEC, AS UPSTREAM'S CONDITION SPEC IS, unless it says `specMode: false`.
    // This defaulted to "the structure is the job" whenever there was an input - the file's own
    // annotations kept and the job's contig and conditions IGNORED, silently - which is the shape
    // eight of the page's ten presets have and NOT what upstream does with
    // `{input, contig, conditions}`: it applies them, and keeps the file's annotations only under
    // `input_as_annotated_cif: true`. "The structure is the job" is upstream's
    // `{input, input_as_annotated_cif: true}` with no contig, and `specMode: false` stays as this
    // port's own spelling of it.
    {
      const Json* sm = spec.get("specMode");
      if (sm && !Json::absent(sm)) {
        if (sm->kind != Json::Bool && !sm->isNumber()) { fprintf(stderr, "specMode must be a boolean\n"); return 1; }
        specMode = sm->kind == Json::Bool ? sm->b : sm->n != 0;
      } else {
        specMode = true;
      }
    }
    for (const char* k : {"input_as_annotated_cif", "inputAsAnnotatedCif"}) {
      const Json* v = spec.get(k);
      if (v && !Json::absent(v)) {
        if (v->kind != Json::Bool && !v->isNumber()) { fprintf(stderr, "%s must be a boolean\n", k); return 1; }
        asAnnotatedCif = v->kind == Json::Bool ? v->b : v->n != 0;
      }
    }
    // 🔴 A PARTIAL RUN IS NAMED BY THE JOB, AND THIS PARSER DID NOT READ ONE. Every field below
    // was dropped, so a job asking for partial diffusion or inverse folding was featurised - and
    // generated, with exit status 0 - as an ordinary design from noise. Camel and snake case both,
    // as `resolvePartialT` in shared/rfd4p/partial.js reads them.
    {
      auto number = [&](const char* camel, const char* snake, double& into) -> bool {
        for (const char* k : {camel, snake}) {
          const Json* v = spec.get(k);
          if (v && !Json::absent(v)) {
            if (!v->isNumber() || !std::isfinite(v->n)) {
              fprintf(stderr, "%s must be a finite number\n", k);
              return false;
            }
            into = v->n;
          }
        }
        return true;
      };
      auto flag = [&](const char* camel, const char* snake, bool& into) -> bool {
        for (const char* k : {camel, snake}) {
          const Json* v = spec.get(k);
          if (v && !Json::absent(v)) {
            if (v->kind != Json::Bool && !v->isNumber()) {
              fprintf(stderr, "%s must be a boolean\n", k);
              return false;
            }
            into = v->kind == Json::Bool ? v->b : v->n != 0;
          }
        }
        return true;
      };
      if (!number("partialTrajectoryFractionSteps", "partial_trajectory_fraction_steps", partialReq.fraction)) return 1;
      if (!number("partialTBackbone", "partial_t_backbone", partialReq.tBackbone)) return 1;
      if (!number("partialTLatent", "partial_t_latent", partialReq.tLatent)) return 1;
      if (!flag("couplePartialT", "couple_partial_t", partialReq.couple)) return 1;
      if (!flag("inverseFolding", "inverse_folding", partialReq.inverseFolding)) return 1;
      for (const char* k : {"inverseFoldingMethod", "inverse_folding_method"}) {
        const Json* v = spec.get(k);
        if (v && !Json::absent(v)) {
          if (!v->isString()) { fprintf(stderr, "%s must be a string\n", k); return 1; }
          partialReq.inverseFoldingMethod = v->s;
        }
      }
    }
    // The job's `metrics_tags` (upstream's), which decide the design metrics `--metrics=` computes.
    for (const char* k : {"metricsTags", "metrics_tags"}) {
      const Json* mt = spec.get(k);
      if (Json::absent(mt)) continue;
      if (!mt->isArray()) { fprintf(stderr, "metrics_tags must be a list\n"); return 1; }
      for (const Json& v : mt->a) {
        if (!v.isString()) { fprintf(stderr, "metrics_tags must be a list of strings\n"); return 1; }
        metricsTags.push_back(v.s);
      }
    }
    // The sampler: upstream's config shape over the released defaults (flow.js `resolveSampling`).
    if (const Json* sj = spec.get("sampling"); sj && !Json::absent(sj)) {
      if (!sj->isObject()) { fprintf(stderr, "sampling must be a mapping\n"); return 1; }
      for (const auto& [k, v] : sj->o) {
        if (k != "bb_ca" && k != "local_latents" && k != "guidance_w") {
          fprintf(stderr, "sampling has no setting '%s'; it takes bb_ca, local_latents and guidance_w\n", k.c_str());
          return 1;
        }
      }
      if (const Json* gw = sj->get("guidance_w"); gw && !Json::absent(gw)) {
        if (!gw->isNumber() || !std::isfinite(gw->n)) {
          fprintf(stderr, "sampling.guidance_w must be a finite number\n");
          return 1;
        }
        if (gw->n != 1.0) {
          fprintf(stderr, "Only support CFG when cath_code or x_motif is provided: an RFD4-Proteina batch has "
                          "neither, so guidance_w %g cannot run (upstream asserts the same)\n", gw->n);
          return 1;
        }
      }
      for (int dm = 0; dm < 2; ++dm) {
        const char* modName = dm == 0 ? "bb_ca" : "local_latents";
        const Json* mj = sj->get(modName);
        if (!mj || Json::absent(mj)) continue;
        if (!mj->isObject()) { fprintf(stderr, "sampling.%s must be a mapping\n", modName); return 1; }
        rfd4p::ModalityCfg& m = sampler.m[dm];
        auto str = [&](const Json* o, const char* k, std::string& into) -> bool {
          const Json* v = o ? o->get(k) : nullptr;
          if (!v || Json::absent(v)) return true;
          if (!v->isString()) { fprintf(stderr, "sampling.%s.%s must be a string\n", modName, k); return false; }
          into = v->s;
          return true;
        };
        auto num = [&](const Json* o, const char* k, double& into) -> bool {
          const Json* v = o ? o->get(k) : nullptr;
          if (!v || Json::absent(v)) return true;
          if (!v->isNumber() || !std::isfinite(v->n)) { fprintf(stderr, "sampling.%s.%s must be a finite number\n", modName, k); return false; }
          into = v->n;
          return true;
        };
        const Json* sc = mj->get("schedule");
        if (sc && !Json::absent(sc) && !sc->isObject()) {
          fprintf(stderr, "sampling.%s.schedule must be a mapping\n", modName);
          return 1;
        }
        if (!str(sc, "mode", m.schedule.mode) || !num(sc, "p", m.schedule.p)) return 1;
        double tail = m.schedule.tailSteps, mult = m.schedule.tailMult;
        if (!num(sc, "tail_steps", tail) || !num(sc, "tail_step_multiplier", mult)) return 1;
        if (!std::isfinite(tail) || !std::isfinite(mult) ||
            tail != std::floor(tail) || mult != std::floor(mult) ||
            tail < 0.0 || mult < 0.0 || tail > 1e6 || mult > 1e6) {
          fprintf(stderr, "tail_steps and tail_step_multiplier must be finite non-negative integers <= 1000000\n");
          return 1;
        }
        if (tail != 0.0 && mult < 2.0) {
          fprintf(stderr, "tail_step_multiplier must be an integer >= 2\n");
          return 1;
        }
        if (tail != 0.0 && tail < 1.0) { fprintf(stderr, "tail_steps must be positive\n"); return 1; }
        if (tail * mult > 1e7) { fprintf(stderr, "tail_steps or tail_step_multiplier is too large\n"); return 1; }
        m.schedule.tailSteps = (int)tail;
        m.schedule.tailMult = (int)mult;
        const Json* gt = mj->get("gt");
        if (gt && !Json::absent(gt) && !gt->isObject()) {
          fprintf(stderr, "sampling.%s.gt must be a mapping\n", modName);
          return 1;
        }
        if (!str(gt, "mode", m.gt.mode) || !num(gt, "p", m.gt.p)) return 1;
        if (const Json* cv = gt ? gt->get("clamp_val") : nullptr; cv && !Json::absent(cv)) {
          if (!cv->isNumber() || !std::isfinite(cv->n)) {
            fprintf(stderr, "sampling.%s.clamp_val must be a finite number or null\n", modName);
            return 1;
          }
          if (!(cv->n >= 0.0)) {
            fprintf(stderr, "sampling.%s.clamp_val must be >= 0, got %g\n", modName, cv->n);
            return 1;
          }
          m.gt.clamp = true;
          m.gt.clampVal = cv->n;
        } else if (cv && cv->kind == Json::Null) {
          m.gt.clamp = false;
        }
        const Json* st = mj->get("simulation_step_params");
        if (!st) st = mj->get("step");
        if (st && !Json::absent(st) && !st->isObject()) {
          fprintf(stderr, "sampling.%s.simulation_step_params must be a mapping\n", modName);
          return 1;
        }
        if (!str(st, "sampling_mode", m.step.mode) ||
            !num(st, "sc_scale_noise", m.step.scScaleNoise) ||
            !num(st, "t_lim_ode", m.step.tLimOde) ||
            !num(st, "t_lim_ode_below", m.step.tLimOdeBelow) ||
            !num(st, "tsr_k", m.step.tsrK) ||
            !num(st, "tsr_sigma", m.step.tsrSigma)) return 1;
        if (const Json* c = st ? st->get("center_every_step") : nullptr; c && !Json::absent(c)) {
          if (c->kind != Json::Bool && !c->isNumber()) {
            fprintf(stderr, "sampling.%s.center_every_step must be a boolean\n", modName);
            return 1;
          }
          m.step.center = c->kind == Json::Bool ? c->b : c->n != 0;
        }
      }
      rfd4p::validateSampler(sampler);
    }
    const Json* cond = spec.get("conditions");
    // Any other shape would read as no selections, and the job would run without the condition.
    auto misshapen = [](const Json& v, bool ok, const string& name) {
      if (ok || (v.kind != Json::Bool && !v.isNumber() && v.s.empty() && v.a.empty() && v.o.empty())) return false;
      fprintf(stderr, "%s: write a condition as \"conditions\": {NAME: {VALUE: [{\"select\": ...}, ...]}}\n", name.c_str());
      return true;
    };
    // (`conditions: false` is none, as it is upstream; `C_IDX: false` is a condition without its selection)
    const bool none = !cond || (cond->kind == Json::Bool && !cond->b) || (cond->isNumber() && cond->n == 0);
    if (!none && misshapen(*cond, cond->isObject(), specPath)) return 1;
    if (cond && cond->isObject()) {
      for (const auto& [key, arms] : cond->o) {
        if (misshapen(arms, arms.isObject(), key)) return 1;
        rfd4p::conditions::Arms ordered;
        for (const auto& [value, sels] : arms.o) {
          if (misshapen(sels, sels.isArray(), key)) return 1;
          vector<rfd4p::conditions::Entry> entries;
          if (sels.isArray()) {
            for (const Json& e : sels.a) {
              rfd4p::conditions::Entry entry;
              entry.keys = e.isObject() ? e.o.size() : 0;
              const Json* sel = e.get("select");
              if (sel && sel->isString()) entry.select = sel->s;
              const Json* grp = e.get("group");
              if (grp && !Json::absent(grp)) {
                entry.hasGroup = true;
                entry.group = conditionGroup(*grp, key);
              }
              entries.push_back(entry);
            }
          }
          ordered.push_back({value, entries});
        }
        structureConditions.push_back({key, ordered});
      }
    }
  }

  // 🔴 ONE ROUTE TO THE BATCH, AS THE REFERENCE HAS ONE. A pure contig is realised into an EMPTY
  // structure (`buildAtomArrayFromConditionSpec` starts from `createEmptyAtomArray()`) and runs
  // the same reader-less pipeline as a job with an input: contig, conditions, the fourteen
  // stages. It used to have a specialisation of its own - every token a `<M>` stub, so most of
  // `convertToProteinaBatch` was a no-op - and that second route was a SUBSET: it refused an
  // unnamed segment (`"50-50"`), any selection but `sel('*/<segment>/*/*')`, and every condition
  // but secondary structure and CATH, and it had no atoms to name a design from. Byte-identical
  // to the exporter on every pure-contig case the gate holds, and now it can take what the page
  // takes.
  Batch b;
  // The components the inputs define themselves (`_chem_comp_atom` / `_chem_comp_bond`), which
  // atomworks registers and the refolding oracle hands AF3 as their definition (src/oracle.h).
  vector<rfd4p::cif::Block> inputBlocks;
  {
    rfd4p::atoms::AtomArray src;
    // Every fetched dictionary entry the inputs needed, which `addPolymerBonds` reads again.
    vector<rfd4p::cif::Block> allCcd;
    if (!inputPaths.empty()) {
      // `specMode: false` is the structure as the job: annotations KEPT, contig and conditions
      // IGNORED - which is how a page preset runs, its contig being written in the original
      // entry's numbering. Otherwise it is a spec: the annotations kept only under
      // `input_as_annotated_cif`, and without it the file is a RAW structure, prepared as upstream
      // prepares one (fresh.h) with its non-standard components' dictionary entries fetched.
      if (!specMode && inputPaths.size() > 1) {
        fprintf(stderr, "specMode: false takes one structure as the job; this one names several\n");
        return 1;
      }
      const bool annotated = specMode ? asAnnotatedCif : true;
      vector<rfd4p::atoms::AtomArray> parts;
      for (const string& path : inputPaths) {
        bool opened = false;
        const string cifText = rfd4p::bcif::readStructureFile(path, &opened);
        if (!opened) { fprintf(stderr, "no %s\n", path.c_str()); return 1; }
        rfd4p::cif::Block parsedBlock = rfd4p::bcif::parseStructure(cifText);
        const vector<rfd4p::cif::Block> ccdBlocks =
            annotated ? vector<rfd4p::cif::Block>{} : rfd4p::fresh::ccdBlocksForRawBlock(parsedBlock, ccdFile);
        parts.push_back(rfd4p::atoms::fromBlock(parsedBlock, annotated, ccdBlocks));
        allCcd.insert(allCcd.end(), ccdBlocks.begin(), ccdBlocks.end());
        // A structure that IS the job is upstream's direct path: its biological assembly 1.
        if (!specMode) parts.back() = rfd4p::atoms::biologicalAssemblyOne(parts.back(), parsedBlock);
        inputBlocks.push_back(std::move(parsedBlock));
        inputBlocks.insert(inputBlocks.end(), ccdBlocks.begin(), ccdBlocks.end());
      }
      if (parts.size() == 1) {
        src = std::move(parts[0]);
      } else {
        // `load_condition_spec_inputs` over several files: one chain id may come from one file.
        std::map<string, string> seen;
        for (size_t k = 0; k < parts.size(); ++k) {
          std::set<string> chains(parts[k].site.chainId.begin(), parts[k].site.chainId.end());
          for (const string& c : chains) {
            if (seen.count(c)) {
              fprintf(stderr, "chain_id '%s' appears in both '%s' and '%s' -- condition_spec does not auto-rename "
                              "colliding chain ids across input files; rename one of them so `contig` selections stay "
                              "unambiguous.\n", c.c_str(), seen[c].c_str(), inputPaths[k].c_str());
              return 1;
            }
            seen[c] = inputPaths[k];
          }
        }
        rfd4p::conditions::separateCoordinateGroups(parts);
        if (annotated) remapBasepairSources(parts);
        src = rfd4p::atoms::concat(parts);
        src.ids = rfd4p::cif::computeIds(src.site, src.bonds);
      }
    }
    vector<int> originalResId = src.site.resId;
    // Without an input the job IS its spec, whatever `specMode` says: an empty structure with
    // the contig realised into it, as `buildAtomArrayFromConditionSpec` starts from
    // `createEmptyAtomArray()`.
    // 🔴 REFUSED, WHERE THE REFERENCE SILENTLY IGNORES IT. A sequence condition on a pure contig
    // reaches `finalizeAndCanonicalizeSequenceConditioning`, which rewrites every stub back to
    // `<M>`, so the page folds such a job with the condition having done NOTHING - measured. A job
    // whose conditioning is quietly dropped is worse than one that will not start; what it costs
    // is a job the page accepts and this does not. (Upstream cannot be asked: it requires an
    // input.) Every other condition on a pure contig is featurised as the reference does - this
    // is now the same pipeline, so it no longer has a subset of its own to refuse.
    if (inputPath.empty()) {
      for (const auto& [key, arms] : structureConditions) {
        const auto it = tables::CONDITION_REGISTRY.find(key);
        if (it != tables::CONDITION_REGISTRY.end() &&
            string(it->second.fullName) == "condition_sequence_1_residue") {
          fprintf(stderr, "condition '%s' conditions the SEQUENCE of a pure contig, which the "
                          "reference drops silently, so this refuses rather than fold as though it "
                          "had been applied\n", key.c_str());
          return 1;
        }
      }
    }
    if (specMode || inputPath.empty()) {
      if (!contig.empty()) {
        const rfd4p::contig::Applied applied = rfd4p::contig::applyContig(src, contig);
        src = applied.atomArray;
        originalResId = applied.originalResId;
      }
      if (!structureConditions.empty()) {
        rfd4p::conditions::applyConditions(src, structureConditions, originalResId);
      }
      // `parse_atom_array(..., _FINALIZE_PREPARE_CONFIG)`: the built structure re-prepared, so a
      // contig that joins two preserved segments bonds them (spec.js `addPolymerBonds`).
      rfd4p::atoms::addPolymerBonds(src, allCcd);
      src.ids = rfd4p::cif::computeIds(src.site, src.bonds);
    }
    // 🔴 ONE GENERATOR FOR THE WHOLE PIPELINE, SEEDED FROM THE JOB. Neither the contig nor the
    // conditions draw; `runValidationPipeline` draws the segment lengths, the internal-coordinate
    // rotations and the two permutations, in that order, from this one stream.
    rfd4p::atoms::PipelineRng prng((uint32_t)seed);
    b = runValidationPipeline(src, prng);
    // 🔴 THE OUTPUT'S NAMING COMES FROM THE INPUT, NOT FROM THE TOKEN INDEX. A motif's residues
    // keep the numbering and the chain letter they were deposited under, so the design can be
    // superposed on the target it was built against; writing `i + 1` and chain A renumbers the
    // motif and makes that comparison silently wrong. The reference reads
    // `inputAtoms.res_id[a0]` and `inputAtoms.chain_id[a0]` per token, which is what these two
    // carry across to the writer.
    //
    // 🔴 AND THE CHAIN IS ITS CHARACTERS, NOT AN INDEX. `chainName(i)` spells A..Z then AA..ZZ,
    // which is right for a chain the port NAMED and wrong for one a file did - an input with
    // chains H and L would come out A and B. The writer reads only two bytes from g/outChain.
    {
      const vector<int> starts = rfd4p::atoms::tokenStarts(src);
      vector<int> outResId, outChain;
      for (size_t tk = 0; tk + 1 < starts.size(); ++tk) {
        const int a0 = starts[tk];
        outResId.push_back(src.site.resId[a0]);
        const string& cid = src.site.chainId[a0];
        if (cid.size() > 2) {
          rfd4p::fresh::refuse("chain ID '" + cid + "' exceeds the 2-character g/outChain limit");
        }
        int packed = 0;
        for (size_t c = 0; c < cid.size(); ++c) {
          packed |= (int)(unsigned char)cid[c] << (8 * c);
        }
        outChain.push_back(packed);
      }
      outputResId = outResId;
      outputChain = outChain;
      outputInts = outputTables(src, starts, b);
    }
  }
  const int n = b.n;
  if (n <= 0) {
    fprintf(stderr, "empty batch (0 tokens)\n");
    return 1;
  }
  if (step < 0 || step >= nsteps) {
    fprintf(stderr, "--step=%d out of range [0, %d)\n", step, nsteps);
    return 1;
  }

  // The sampler's first step, exactly as the exporter reaches it.
  const Schedule schedBb = rfd4p::buildSchedule(sampler.m[0], nsteps),
                 schedLl = rfd4p::buildSchedule(sampler.m[1], nsteps);
  const double tBb = (float)schedBb.ts[step], tLl = (float)schedLl.ts[step];
  Rng rng((uint64_t)seed);
  const Emit emit = emitMasks(b);
  const int zDim = cfg.latentZDim;
  vector<float> xBb((size_t)n * 3), xLl((size_t)n * zDim);
  rng.randn(xBb.data(), xBb.size());
  vector<int> noiseGroups;
  {
    double mean[3] = {0, 0, 0};
    int live = 0;
    for (int i = 0; i < n; ++i) {
      if (!emit.bb[i]) { xBb[i * 3] = xBb[i * 3 + 1] = xBb[i * 3 + 2] = 0.f; continue; }
      ++live;
      for (int k = 0; k < 3; ++k) mean[k] += xBb[i * 3 + k];
    }
    for (int k = 0; k < 3; ++k) mean[k] = (float)(mean[k] / std::max(live, 1));
    for (int i = 0; i < n; ++i) {
      if (!emit.bb[i]) continue;
      for (int k = 0; k < 3; ++k) xBb[i * 3 + k] = (float)(xBb[i * 3 + k] - (float)mean[k]);
    }
    std::unordered_set<int> groupSet;
    for (int i = 0; i < n; ++i) {
      if (emit.bb[i] && !b.coordCondMask[i]) groupSet.insert(b.moleculeIid[i]);
    }
    noiseGroups.assign(groupSet.begin(), groupSet.end());
    std::sort(noiseGroups.begin(), noiseGroups.end());
    if (noiseGroups.size() == 1) {
      const int g0 = noiseGroups[0];
      float off[4];
      rng.randn(off, 3);
      const float scaled[3] = {(float)(CENTERING_SCALE * (double)off[0]),
                               (float)(CENTERING_SCALE * (double)off[1]),
                               (float)(CENTERING_SCALE * (double)off[2])};
      for (int i = 0; i < n; ++i) {
        if (!emit.bb[i] || b.coordCondMask[i] || b.moleculeIid[i] != g0) continue;
        for (int k = 0; k < 3; ++k) {
          // 🔴 THE SCALE IS A DOUBLE, AND WRITING IT `0.2f` IS A DIFFERENT MULTIPLIER. The
          // reference's `centeringScale` is JavaScript's 0.2 - the double - times a float drawn
          // from a Float32Array, rounded once at the store. As `0.2f` the product rounds twice
          // and lands one ulp out on about a fifth of tokens; at 53 and 100 residues it happened
          // to agree everywhere, and at 1, 2, 7 and 257 it did not. A sweep of lengths is what
          // separates "exact" from "exact on the length I tried".
          xBb[i * 3 + k] = (float)(xBb[i * 3 + k] + scaled[k]);
        }
      }
    } else if (!noiseGroups.empty()) {
      std::unordered_map<int, std::array<float, 3>> groupOff;
      groupOff.reserve(noiseGroups.size());
      for (int grp : noiseGroups) {
        float off[4];
        rng.randn(off, 3);
        groupOff[grp] = {(float)(CENTERING_SCALE * (double)off[0]),
                         (float)(CENTERING_SCALE * (double)off[1]),
                         (float)(CENTERING_SCALE * (double)off[2])};
      }
      for (int i = 0; i < n; ++i) {
        if (!emit.bb[i] || b.coordCondMask[i]) continue;
        const auto& scaled = groupOff[b.moleculeIid[i]];
        for (int k = 0; k < 3; ++k) xBb[i * 3 + k] = (float)(xBb[i * 3 + k] + scaled[k]);
      }
    }
    rng.randn(xLl.data(), xLl.size());
    for (int i = 0; i < n; ++i) {
      if (!emit.ll[i]) for (int k = 0; k < zDim; ++k) xLl[(size_t)i * zDim + k] = 0.f;
    }
  }

  std::set<string> wantedWeights;
  for (size_t idx = 0; idx < cfg.featsSeq.size(); ++idx) {
    const string& f = cfg.featsSeq[idx];
    const string pre = "w/nn.init_repr_factory.feat_creators." + std::to_string(idx);
    if (f == "token_type" || f == "atom_charge" || f == "atomic_element")
      wantedWeights.insert(pre + ".embedding.weight");
    else if (f == "secondary_structure")
      wantedWeights.insert(pre + ".ss_embedding.weight");
  }
  for (size_t idx = 0; idx < cfg.featsCondSeq.size(); ++idx) {
    if (cfg.featsCondSeq[idx] == "cath_code") {
      const string pre = "w/nn.cond_factory.feat_creators." + std::to_string(idx);
      wantedWeights.insert(pre + ".embedding_C.weight");
      wantedWeights.insert(pre + ".embedding_A.weight");
      wantedWeights.insert(pre + ".embedding_T.weight");
    }
  }
  Weights w;
  if (!wantedWeights.empty()) {
    if (!int8Dir.empty()) {
      std::set<string> bare;
      for (const string& k : wantedWeights) bare.insert(k.substr(2));   // drop the `w/`
      w = readBlobWeights(int8Dir, bare);
    } else {
      w = readWeights(weightsDir, wantedWeights);
    }
  }

  int seqDim = 0, condDim = 0, pairDim = 0;
  // 🔴 THE PERMUTATION STREAM IS DRAWN BEFORE THE FEATURES, BECAUSE STEP ZERO'S IS IN THEM.
  // `in/seq` carries the step-0 `coord_group_seq`, and its labels are already permuted there -
  // the reference builds those features with `rng.randperm` after `sampleInitialNoise` has run.
  // Drawing it later would give the same permutation from a different point in the stream, and
  // writing the raw labels into `in/seq` differed from the exporter in 909 of 104052 values.
  std::set<int> crdUniqSet;
  int prevCrdGrp = -1;
  for (int g : b.coordGroup) {
    if (g == -1 || g == prevCrdGrp) continue;
    prevCrdGrp = g;
    crdUniqSet.insert(g);
  }
  const vector<int> crdUniq(crdUniqSet.begin(), crdUniqSet.end());
  // One stream, consumed exactly as `sample_noise` then the step loop do: the backbone, its
  // per-molecule offsets, the latents, then a permutation at the top of every step.
  // `rng` is already positioned immediately after `sample_noise` and `in/seq` uses step 0's permutation.
  const vector<int> crdPerm0 = crdUniq.empty() ? vector<int>() : rng.randperm((int)crdUniq.size());
  vector<float> seq = seqFeatures(b, cfg, w, xBb, xLl, seqDim, crdUniq, crdPerm0);
  const CondPlan condPlan = CondPlan::build(b, cfg, w);
  condDim = condPlan.dim;
  int recycleCondOff = -1;
  {
    int off = 0;
    for (const string& f : cfg.featsCondSeq) {
      if (f == "recycle_remaining") { recycleCondOff = off; break; }
      if (f == "time_emb_bb_ca" || f == "time_emb_local_latents") off += cfg.tEmbDim;
      else if (f == "cath_code") off += 96;
    }
  }
  const bool hasRecycleRemaining = recycleCondOff >= 0;
  // (one bucket is cond1 itself)
  const bool emitRecycleBuckets = hasRecycleRemaining && cfg.recycleDim > 1;
  const PairPlan pairPlan = PairPlan::build(cfg);
  pairDim = pairPlan.dim;
  const vector<float> timeFreqs = timeEmbeddingFreqs(cfg.tEmbDim);
  vector<float> embBb0((size_t)cfg.tEmbDim), embLl0((size_t)cfg.tEmbDim);
  fillTimeEmbedding(tBb, cfg.tEmbDim, timeFreqs.data(), embBb0.data());
  fillTimeEmbedding(tLl, cfg.tEmbDim, timeFreqs.data(), embLl0.data());
  vector<float> pairCond(cfg.featsPairCond.size() * (size_t)cfg.tEmbDim, 0.f);
  for (size_t k = 0; k < cfg.featsPairCond.size(); ++k) {
    const string& f = cfg.featsPairCond[k];
    if (f == "time_emb_bb_ca") {
      memcpy(pairCond.data() + k * (size_t)cfg.tEmbDim, embBb0.data(), (size_t)cfg.tEmbDim * sizeof(float));
    } else if (f == "time_emb_local_latents") {
      memcpy(pairCond.data() + k * (size_t)cfg.tEmbDim, embLl0.data(), (size_t)cfg.tEmbDim * sizeof(float));
    } else {
      fprintf(stderr, "pair conditioning feature '%s' not implemented\n", f.c_str());
      exit(1);
    }
  }

  // Validate all decoder, partial-run, and encoder config dimensions BEFORE opening/truncating any output files.
  const int decLayers = cfgInt(dec, "nlayers", 12, 1, 1024);
  const int decTokenDim = cfgInt(dec, "token_dim", 768, 1, 65536);
  const int decCondDim = cfgInt(dec, "dim_cond", 128, 1, 65536);
  const int decHeads = cfgInt(dec, "nheads", 12, 1, 1024);
  const int decTtDim = cfgInt(dec, "token_type_emb_dim", 32, 1, 65536);
  const int decNResTypes = cfgInt(dec, "n_residue_types", 147, 1, 65536);
  const int decSeqEmbDim = cfgInt(dec, "seq_emb_dim", decNResTypes, 1, 65536);
  const int decSeqDim = cfgInt(dec, "cond_residue_type_emb_dim", decSeqEmbDim, 1, 65536);
  const int decLatentDim = cfgInt(dec, "latent_z_dim", cfg.latentZDim, 1, 4096);
  int decFeatDim = 3 + decLatentDim + decTtDim + decSeqDim;
  if (const Json* df = dec ? dec->get("feats_seq") : nullptr; df && !Json::absent(df)) {
    if (!df->isArray() || df->a.empty()) {
      fprintf(stderr, "%s: decoder.feats_seq must be a non-empty array of strings\n", configPath.c_str());
      return 1;
    }
    int sum = 0;
    for (const Json& fj : df->a) {
      if (!fj.isString()) {
        fprintf(stderr, "%s: decoder.feats_seq entries must be strings\n", configPath.c_str());
        return 1;
      }
      const string& f = fj.s;
      if (f == "ca_coors_nm" || f == "xt_bb_ca") sum += 3;
      else if (f == "z_latent_seq" || f == "xt_local_latents") sum += decLatentDim;
      else if (f == "token_type") sum += decTtDim;
      else if (f == "cond_residue_type") sum += decSeqDim;
      else {
        fprintf(stderr, "%s: unknown decoder.feats_seq entry '%s'\n", configPath.c_str(), f.c_str());
        return 1;
      }
    }
    decFeatDim = sum;
  }

  rfd4p::PartialT partialT{};
  bool isPartial = false, inverseFolding = false, partialFrac = false;
  int encLayers = 0, encTokenDim = 0, encCondDim = 0, encHeads = 0;
  int encTtDim = 32, encElDim = 8, encChargeDim = 16, encWidth = 0;
  std::map<string, int> encOffset, encCreator;
  int baseNsteps = nsteps, steps = nsteps, fullNsteps = 0;
  vector<int> depths;
  Schedule genBb{}, genLl{};
  if (generate) {
    partialT = rfd4p::resolvePartialT(partialReq, nsteps, sampler);
    isPartial = partialT.set;
    inverseFolding = partialReq.inverseFolding;
    partialFrac = isPartial && !inverseFolding && !std::isnan(partialReq.fraction);
    if (isPartial && inputPath.empty()) {
      fprintf(stderr, "partial diffusion and inverse folding start from a structure, and this job "
                      "names no input\n");
      return 1;
    }
    baseNsteps = nsteps;
    steps = partialFrac ? rfd4p::partialStepCount(partialReq.fraction, baseNsteps) : baseNsteps;
    fullNsteps = partialFrac ? baseNsteps : 0;
    genBb = isPartial ? rfd4p::partialSchedule(0, partialT.bbCa, steps, fullNsteps, sampler)
                      : rfd4p::buildSchedule(sampler.m[0], steps);
    genLl = isPartial ? rfd4p::partialSchedule(1, partialT.localLatents, steps, fullNsteps, sampler)
                      : rfd4p::buildSchedule(sampler.m[1], steps);
  }
  // Validate recycle_schedule and any present encoder config unconditionally BEFORE opening output Dir files.
  depths = recycleDepths(recycleSchedule, steps, baseNsteps);
  const Json* enc = nnAe ? nnAe->get("encoder") : nullptr;
  if (isPartial && (!enc || Json::absent(enc))) {
    fprintf(stderr, "%s has no encoder config\n", configPath.c_str());
    return 1;
  }
  if (enc && !Json::absent(enc)) {
    if (!enc->isObject()) {
      fprintf(stderr, "%s: encoder config must be an object\n", configPath.c_str());
      return 1;
    }
    encLayers = cfgInt(enc, "nlayers", 0, 0, 1024);
    encTokenDim = cfgInt(enc, "token_dim", 0, 0, 65536);
    encCondDim = cfgInt(enc, "dim_cond", 0, 0, 65536);
    encHeads = cfgInt(enc, "nheads", 0, 0, 1024);
    encTtDim = cfgInt(enc, "token_type_emb_dim", 32, 1, 65536);
    encElDim = cfgInt(enc, "element_emb_dim", 8, 1, 65536);
    encChargeDim = cfgInt(enc, "charge_emb_dim", 16, 1, 65536);
    int idx = 0;
    const Json* feats = enc->get("feats_seq");
    if (feats && !Json::absent(feats)) {
      if (!feats->isArray()) {
        fprintf(stderr, "%s: encoder.feats_seq must be an array of strings\n", configPath.c_str());
        return 1;
      }
      for (const Json& fj : feats->a) {
        if (!fj.isString()) {
          fprintf(stderr, "%s: encoder.feats_seq entries must be strings\n", configPath.c_str());
          return 1;
        }
        const string& f = fj.s;
        int d = -1;
        if (f == "token_type") d = encTtDim;
        else if (f == "x1_a37coors_nm" || f == "x1_a37coors_nm_rel") d = 37 * 4;
        else if (f == "chain_idx_seq") d = 1;
        else if (f == "incident_bond_type_counts") d = 37 * 10;
        else if (f == "atom37_element_charge_embedding") d = 37 * (encElDim + encChargeDim);
        else { fprintf(stderr, "encoder feature '%s' not implemented\n", f.c_str()); return 1; }
        encOffset[f] = encWidth;
        encCreator[f] = idx++;
        encWidth += d;
      }
    }
  }

  Dir dir(out);
  dir.meta("n", n);
  dir.meta("nRecycle", 1);
  dir.meta("recycleDim", cfg.recycleDim);
  if (hasRecycleRemaining) dir.meta("recycleCondOff", recycleCondOff);
  dir.meta("seqFeatDim", seqDim);
  dir.meta("condFeatDim", condDim);
  dir.meta("pairFeatDim", pairDim);
  dir.meta("pairCondFeatDim", (double)pairCond.size());
  dir.meta("decLayers", decLayers);
  dir.meta("decTokenDim", decTokenDim);
  dir.meta("decCondDim", decCondDim);
  dir.meta("decHeads", decHeads);
  dir.meta("decFeatDim", decFeatDim);
  vector<float> condStepBuf;
  dir.tensor("in/seq", seq);
  vector<float>().swap(seq);
  initCondStatic(b, condPlan, -1, condStepBuf);
  updateCondTime(b, condPlan, embBb0.data(), embLl0.data(), condStepBuf.data());
  dir.tensor("in/cond0", condStepBuf);
  initCondStatic(b, condPlan, 1, condStepBuf);
  updateCondTime(b, condPlan, embBb0.data(), embLl0.data(), condStepBuf.data());
  dir.tensor("in/cond1", condStepBuf);
  if (emitRecycleBuckets) {
    for (int k = 0; k < cfg.recycleDim; ++k) {
      initCondStatic(b, condPlan, k, condStepBuf);
      updateCondTime(b, condPlan, embBb0.data(), embLl0.data(), condStepBuf.data());
      dir.tensor("in/condRem" + std::to_string(k), condStepBuf);
    }
  }
  writePairFeatures(dir, "in/pair", b, pairPlan, xBb, false);
  dir.tensor("in/pairCond", pairCond);
  {
    vector<float> m(n), attn(n);
    for (int i = 0; i < n; ++i) {
      m[i] = b.paddingMask[i] ? 1.f : 0.f;
      attn[i] = (b.paddingMask[i] && !b.isInContextConditioning[i]) ? 1.f : 0.f;
    }
    dir.tensor("in/mask", m);
    dir.tensor("in/caNm", xBb);
    dir.tensor("in/attnMask", attn);
  }
  dir.ints("in/tokenType", b.tokenType);
  dir.close();
  printf("%s: %d tokens, %.1f MB\n", out.c_str(), n, dir.offset * 4 / 1e6);

  // ---- and everything a whole GENERATION needs, when it is asked for -------------------------
  //
  // 🔴 ONLY THIRTY-FIVE OF THE SEQUENCE COLUMNS MOVE BETWEEN STEPS - `xt_bb_ca` at 0 and
  // `xt_local_latents` at 3 - so the features go out once and the port overwrites those columns on
  // the device. The pair track's distance bins are refilled the same way, which is why they are
  // written WITHOUT them here. Everything else about a step is the conditioning, which depends on
  // t alone and is written for every step.
  if (!generate) return 0;
  const string gen = out + "-gen";
  Dir g(gen);
  // 🔴 AND THE ENCODER'S INPUTS, BECAUSE A PARTIAL RUN'S CLEAN LATENTS ARE THE ENCODER'S OUTPUT.
  // Only `export_input.mjs --encoder` wrote these, so partial diffusion and inverse folding needed
  // Node however the rest of the job was featurised. The same tensors and the same offsets,
  // derived from the encoder's own `feats_seq` rather than typed in.
  if (isPartial) {
    auto at = [](const std::map<string, int>& m, const char* k) {
      const auto it = m.find(k);
      return it == m.end() ? -1 : it->second;
    };
    Dir e(out + "-enc");
    vector<float> atomMask(b.atom37Mask.size()), chainIid(n), bondCounts(b.incidentBondTypeCounts.size()),
        aeEmit(n);
    for (size_t i = 0; i < atomMask.size(); ++i) atomMask[i] = b.atom37Mask[i] ? 1.f : 0.f;
    for (int i = 0; i < n; ++i) chainIid[i] = (float)b.chainIid[i];
    for (size_t i = 0; i < bondCounts.size(); ++i) bondCounts[i] = (float)b.incidentBondTypeCounts[i];
    for (int i = 0; i < n; ++i) {
      aeEmit[i] = b.paddingMask[i] && !b.isInContextConditioning[i] && b.supportsLocalLatent[i] ? 1.f : 0.f;
    }
    e.tensor("e/coorsNm", b.coordsNm);
    e.tensor("e/atomMask", atomMask);
    e.tensor("e/chainIid", chainIid);
    e.tensor("e/bondCounts", bondCounts);
    e.tensor("e/emit", aeEmit);
    e.meta("encLayers", encLayers);
    e.meta("encTokenDim", encTokenDim);
    e.meta("encCondDim", encCondDim);
    e.meta("encHeads", encHeads);
    e.meta("encFeatDim", encWidth);
    e.meta("encTtDim", encTtDim);
    e.meta("elDim", encElDim);
    e.meta("encChargeDim", encChargeDim);
    e.meta("encOffAbs", at(encOffset, "x1_a37coors_nm"));
    e.meta("encOffRel", at(encOffset, "x1_a37coors_nm_rel"));
    e.meta("encOffChain", at(encOffset, "chain_idx_seq"));
    e.meta("encOffBonds", at(encOffset, "incident_bond_type_counts"));
    e.meta("encOffElCh", at(encOffset, "atom37_element_charge_embedding"));
    e.meta("encTtCreator", at(encCreator, "token_type"));
    e.meta("encElChCreator", at(encCreator, "atom37_element_charge_embedding"));
    e.ints("e/element", b.groundTruthElement);
    e.ints("e/charge", b.charge);
    e.close();
    printf("%s-enc: %d encoder columns\n", out.c_str(), encWidth);
  }

  vector<float> stepEmbBb((size_t)steps * (size_t)cfg.tEmbDim);
  vector<float> stepEmbLl((size_t)steps * (size_t)cfg.tEmbDim);
  const size_t pcStride = cfg.featsPairCond.size() * (size_t)cfg.tEmbDim;
  vector<float> pairCondAll((size_t)steps * pcStride, 0.f);
  vector<int> stochastic;
  stochastic.reserve((size_t)steps * 2);
  for (int s2 = 0; s2 < steps; ++s2) {
    const double t2Bb = (float)genBb.ts[s2], t2Ll = (float)genLl.ts[s2];
    float* eBb = stepEmbBb.data() + (size_t)s2 * (size_t)cfg.tEmbDim;
    float* eLl = stepEmbLl.data() + (size_t)s2 * (size_t)cfg.tEmbDim;
    fillTimeEmbedding(t2Bb, cfg.tEmbDim, timeFreqs.data(), eBb);
    fillTimeEmbedding(t2Ll, cfg.tEmbDim, timeFreqs.data(), eLl);
    float* pcRow = pairCondAll.data() + (size_t)s2 * pcStride;
    for (size_t k = 0; k < cfg.featsPairCond.size(); ++k) {
      const float* srcEmb = cfg.featsPairCond[k] == "time_emb_bb_ca" ? eBb : eLl;
      memcpy(pcRow + k * (size_t)cfg.tEmbDim, srcEmb, (size_t)cfg.tEmbDim * sizeof(float));
    }
    for (int dm = 0; dm < 2; ++dm) {
      const Schedule& sc = dm ? genLl : genBb;
      const double t2 = dm ? t2Ll : t2Bb;
      stochastic.push_back(rfd4p::isStochastic(t2, sc.step) ? 1 : 0);
    }
  }

  // The noise stream, drawn rather than replayed: jsmath carries V8's log, so Box-Muller here is
  // the page's to the bit. The ORDER is `sample_noise`'s - the backbone, its per-molecule offsets,
  // then the latents - and then a draw a step wherever the step is stochastic.
  vector<float> noise;
  vector<int> genPerm;
  {
    Rng g2((uint64_t)seed);
    const vector<int>& groups = noiseGroups;
    size_t totalNoise = 0;
    if (isPartial) {
      totalNoise += (size_t)n * (size_t)zDim + (size_t)n * 3 + (size_t)n * (size_t)zDim + groups.size() * 3;
      if (inverseFolding) totalNoise += (size_t)n * 3 + groups.size() * 3;
    } else {
      totalNoise += (size_t)n * 3 + groups.size() * 3 + (size_t)n * (size_t)zDim;
    }
    for (int s2 = 0; s2 < steps; ++s2) {
      for (int dm = 0; dm < 2; ++dm) {
        if (stochastic[s2 * 2 + dm]) totalNoise += (size_t)n * (size_t)(dm ? zDim : 3);
      }
      if (inverseFolding && s2 < steps - 1) totalNoise += (size_t)n * 3 + groups.size() * 3;
    }
    noise.resize(totalNoise);
    size_t noiseAt = 0;
    auto take = [&](size_t count) {
      g2.randn(noise.data() + noiseAt, count);
      noiseAt += count;
    };
    genPerm.reserve((size_t)steps * crdUniq.size());
    // 🔴 THE DRAW ORDER IS THE SPECIFICATION, AND A PARTIAL RUN'S IS NOT THE ORDINARY ONE.
    // `corrupt_batch` draws the backbone's noise, then the latents', then the per-molecule
    // offsets - where `sample_noise` draws the backbone, the offsets, then the latents - and the
    // encoder's reparameterisation comes first of all, because the generator hands it the rng
    // before `corrupt_batch` touches it.
    if (isPartial) {
      take((size_t)n * zDim);              // encodeLatentsCpu's reparameterisation
      take((size_t)n * 3);                 // corrupt_batch: zero-COM backbone noise
      take((size_t)n * zDim);              // corrupt_batch: latent noise
      for (size_t k = 0; k < groups.size(); ++k) take(3);
      if (inverseFolding) {
        take((size_t)n * 3);               // the target backbone at ts[0]
        for (size_t k = 0; k < groups.size(); ++k) take(3);
      }
    } else {
      take((size_t)n * 3);
      for (size_t k = 0; k < groups.size(); ++k) take(3);
      take((size_t)n * zDim);
    }
    // 🔴 THE LABEL PERMUTATION IS DRAWN AT THE TOP OF EACH STEP, BEFORE THAT STEP'S NOISE.
    // `trunkSeqFeatures` is built before the forward and before the modality updates, so its
    // `randperm` comes first in the stream; putting it after the noise would give the same
    // permutations and a different trajectory.
    for (int s2 = 0; s2 < steps; ++s2) {
      // The same draw the hoisted block above made, in the same place in the stream - for an
      // ordinary run. 🔴 A PARTIAL RUN'S PERMUTATIONS ARE ITS OWN: its stream opens with the
      // encoder and the corruption rather than `sample_noise`, and it runs fewer steps, so the
      // hoisted list (the step-0 features', drawn in the ordinary order) is the wrong one here.
      const vector<int> perm = g2.randperm((int)crdUniq.size());
      genPerm.insert(genPerm.end(), perm.begin(), perm.end());
      for (int dm = 0; dm < 2; ++dm) {
        if (stochastic[s2 * 2 + dm]) take((size_t)n * (dm ? zDim : 3));
      }
      // The resampled target comes AFTER both modalities have stepped, and not after the last
      // step, where the clean target is used as it is.
      if (inverseFolding && s2 < steps - 1) {
        take((size_t)n * 3);
        for (size_t k = 0; k < groups.size(); ++k) take(3);
      }
    }
    if (!crdUniq.empty()) {
      g.ints("g/crdUniq", crdUniq);
      g.ints("g/crdPerm", genPerm);
    }
    g.meta("nGroups", (double)groups.size());
    g.meta("nCrdGroups", (double)crdUniq.size());
  }

  g.meta("steps", steps);
  g.meta("centeringScale", CENTERING_SCALE);
  g.meta("distDim", cfg.xtPairDistDim);
  g.meta("distMin", cfg.xtPairDistMin);
  g.meta("distMax", cfg.xtPairDistMax);
  // 🔴 THE CENTROID THE CONDITIONING WAS CENTRED BY, WHICH THE OUTPUT HAS TO UNDO.
  // `centerAndFeaturizeCentroid` subtracts it from everything the model is conditioned on, so a design aligned
  // onto those coordinates lands in the CENTRED frame - a binder a centroid away from the target the reader
  // loaded. `processSampleToAtoms` adds it back (shared/rfd4p/output.js, upstream's `3a7cda9d`) and no NATIVE
  // port could, because this is the only place the quantity survives: `coords` and `condCoord` are both written
  // already centred, measured centroids 1e-7, so a work directory held nothing to derive it from. Three numbers,
  // read by whichever port's writer wants them; metal/rfd4p's does (its `buildDesign`), and with them
  // `check-writer.mjs` goes from differing on 337 of 612 lines to IDENTICAL.
  for (int k = 0; k < 3; ++k) g.meta("centerShift" + std::to_string(k), b.centerShift[k]);
  // The job's `metrics_tags` as shared/rfd4p/metrics.js's bits (`metricsTagBits`), with the
  // `partial_diffusion` upstream's generator adds itself to a run that starts from the input.
  {
    vector<string> tags = metricsTags;
    const bool partialRun = partialReq.inverseFolding || !std::isnan(partialReq.fraction) ||
                            !std::isnan(partialReq.tBackbone) || !std::isnan(partialReq.tLatent);
    if (partialRun && std::find(tags.begin(), tags.end(), "partial_diffusion") == tags.end()) {
      tags.push_back("partial_diffusion");
    }
    g.meta("metricsTags", rfd4p::metricsTagBits(tags));
  }
  // The sampler, for the fold to rebuild its schedules from (flow.js `samplingMeta`, same keys).
  for (int dm = 0; dm < 2; ++dm) {
    const rfd4p::ModalityCfg& m = sampler.m[dm];
    const std::string tag = dm ? "sampLl" : "sampBb";
    auto index = [](const std::string& v, std::initializer_list<const char*> names) {
      int k = 0;
      for (const char* nm : names) { if (v == nm) return k; ++k; }
      return -1;
    };
    g.meta(tag + "Mode", index(m.step.mode, {"vf_tsr", "vf", "sc"}));
    g.meta(tag + "Sched", index(m.schedule.mode, {"uniform", "power", "log"}));
    g.meta(tag + "P", m.schedule.p);
    g.meta(tag + "Tail", m.schedule.tailSteps);
    g.meta(tag + "TailMult", m.schedule.tailMult);
    g.meta(tag + "Gt", index(m.gt.mode, {"1/t", "1-t/t", "tan", "ode"}));
    g.meta(tag + "GtP", m.gt.p);
    g.meta(tag + "HasClamp", m.gt.clamp ? 1 : 0);
    g.meta(tag + "Clamp", m.gt.clamp ? m.gt.clampVal : 0.0);
    g.meta(tag + "Noise", m.step.scScaleNoise);
    g.meta(tag + "Ode", m.step.tLimOde);
    g.meta(tag + "OdeBelow", m.step.tLimOdeBelow);
    g.meta(tag + "TsrK", m.step.tsrK);
    g.meta(tag + "TsrSigma", m.step.tsrSigma);
    g.meta(tag + "Center", m.step.center ? 1 : 0);
  }
  // 🔴 THE CHIRALITY FRAMES, WHICH THIS WROTE AS ABSENT FOR EVERY JOB. A contig has none, and the
  // comment here said "a structure input will" - but nothing did, so a small molecule through
  // `--job` sampled with its chirality feature FROZEN at the clean structure's frame, the one
  // thing this port's rule says never to do with a per-step feature. The port refits each frame
  // against the noisy CA every step (src/chirality.cuh) once these say there is one to fit.
  int chirOff = -1;
  {
    int off = 0;
    for (const string& f : cfg.featsSeq) {
      if (f == "chirality") chirOff = off;
      // (the other block that the sampler rewrites, where there are coordinate groups to permute)
      if (f == "coord_group_seq" && crdUniq.size() > 1) g.meta("crdOff", off);
      off += seqFeatureDim(f, cfg.latentZDim);
    }
  }
  const int frameWidth = n ? (int)(b.chiralFrameAtoms.size() / ((size_t)n * 6)) : 0;
  int activeFrames = 0;
  if (cfg.noiseAlignChirality && chirOff >= 0 && frameWidth >= 2) {
    for (int ci = 0; ci < n; ++ci) {
      if (!b.paddingMask[ci]) continue;
      for (int s3 = 0; s3 < 6; ++s3) {
        if (b.chiralFrameAtoms[((size_t)ci * 6 + s3) * frameWidth] >= 0) ++activeFrames;
      }
    }
  }
  const bool alignsChirality = activeFrames > 0;
  g.meta("alignChirality", alignsChirality ? 1 : 0);
  g.meta("alignChiralityTranslate", alignsChirality && cfg.noiseAlignChiralityTranslate ? 1 : 0);
  g.meta("chirOff", alignsChirality ? chirOff : -1);
  g.meta("chiralFrameWidth", alignsChirality ? frameWidth : 0);
  g.meta("partial", isPartial ? 1 : 0);
  g.meta("inverseFolding", inverseFolding ? 1 : 0);
  g.meta("partialTBb", partialT.bbCa);
  g.meta("partialTLl", partialT.localLatents);
  g.meta("baseNsteps", baseNsteps);
  g.meta("fullNsteps", fullNsteps);
  if (alignsChirality) {
    g.tensor("g/chir", b.chirality);
    g.ints("g/chiralFrames", b.chiralFrameAtoms);
    g.ints("g/chiralOwners", b.chiralSlotOwner);
  }
  writePairFeatures(g, "g/pairNoDist", b, pairPlan, xBb, true);
  writeCondSteps(g, "g/cond", b, condPlan, stepEmbBb, stepEmbLl, steps, -1, condStepBuf);
  writeCondSteps(g, "g/cond1", b, condPlan, stepEmbBb, stepEmbLl, steps, 1, condStepBuf);
  if (emitRecycleBuckets) {
    for (int k = 0; k < cfg.recycleDim; ++k) {
      writeCondSteps(g, "g/condRem" + std::to_string(k), b, condPlan, stepEmbBb, stepEmbLl, steps,
                     k, condStepBuf);
    }
  }
  vector<float>().swap(condStepBuf);
  g.tensor("g/pairCond", pairCondAll);
  g.tensor("g/noise", noise);
  vector<float>().swap(noise);
  {
    vector<float> eb(n), el(n);
    for (int i = 0; i < n; ++i) { eb[i] = emit.bb[i]; el[i] = emit.ll[i]; }
    g.tensor("g/emitBb", eb);
    g.tensor("g/emitLl", el);
  }
  g.ints("g/depths", depths);
  g.ints("g/stochastic", stochastic);
  {
    vector<int> cc(n), mi(n), cs(n);
    for (int i = 0; i < n; ++i) {
      cc[i] = b.coordCondMask[i] ? 1 : 0;
      mi[i] = b.moleculeIid[i];
      cs[i] = b.conditionSequence[i];
    }
    g.ints("g/coordCond", cc);
    g.ints("g/moleculeIid", mi);
    g.ints("g/chainIid", b.chainIid);
    if (!outputResId.empty()) {
      g.ints("g/outResId", outputResId);
      g.ints("g/outChain", outputChain);
      for (const auto& [key, v] : outputInts) g.ints(key, v);
    }
    g.ints("g/condSeq", cs);
    vector<int> allowed(tables::ALLOWED_RESIDUE_TYPES.begin(), tables::ALLOWED_RESIDUE_TYPES.end());
    vector<int> legal(tables::RESTYPE_ATOM37_MASK.begin(), tables::RESTYPE_ATOM37_MASK.end());
    g.ints("g/allowedTypes", allowed);
    g.ints("g/atom37Legal", legal);
    g.ints("g/coordGroup", b.coordGroup);
    // 🔴 THE CONDITIONED COORDINATES THEMSELVES, for the alignment at the far end. A generated
    // structure comes out in the model's CENTRED frame; the atoms whose coordinates were
    // conditioned are the only ones whose place in the input's frame is known, so they are the
    // anchors that put the whole thing back. Without them a motif design superposes on nothing.
    g.tensor("g/condCoord", b.condCoord);
    g.tensor("g/condIntCrd", b.condInternalCoord);
    // 🔴 WHAT THE INSERTION MAPPING NEEDS, AND ONLY IT. An unindexed motif is not EMITTED - it
    // is in-context conditioning, so the sampler never writes it - and has to be grafted onto
    // one of the tokens that was. The mapping is over the INPUT's residue identity and the
    // INPUT's coordinates, neither of which survives into the generated structure: `g/resType`
    // is the input's residue per token where `GenOut::residueType` is the DESIGNED one, and
    // `g/coords` is `coord_to_be_noised`, the centred input position.
    { vector<int> ci(b.conditionIndex.begin(), b.conditionIndex.end());
      g.ints("g/condIndex", ci); }
    g.ints("g/resType", b.residueType);
    g.tensor("g/coords", b.coords);
  }
  g.close();
  {
    const string components = componentDefinitions(inputBlocks);
    if (!components.empty()) {
      FILE* f = fopen((gen + "/input-components.cif").c_str(), "w");
      if (!f || fwrite(components.data(), 1, components.size(), f) != components.size() || fclose(f) != 0) {
        fprintf(stderr, "cannot write %s/input-components.cif\n", gen.c_str());
        return 1;
      }
    }
  }
  {
    FILE* f = fopen((gen + "/names.txt").c_str(), "w");
    if (!f) { fprintf(stderr, "cannot write %s/names.txt\n", gen.c_str()); return 1; }
    for (int a = 0; a < 37; ++a) fprintf(f, a ? " %s" : "%s", tables::ATOM37_NAMES[a]);
    fprintf(f, "\n");
    for (int t = 0; t < tables::N_TOKENS; ++t) fprintf(f, t ? " %s" : "%s", tables::TOKENS[t]);
    fprintf(f, "\n");
    if (fclose(f) != 0) { fprintf(stderr, "cannot close %s/names.txt\n", gen.c_str()); return 1; }
  }
  printf("%s: %d steps, %.1f MB\n", gen.c_str(), steps, g.offset * 4 / 1e6);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}

}  // namespace featurise
}  // namespace rfd4p

#ifndef RFD4P_FEATURISE_NO_MAIN
#include "tool_main.cpp"
#endif
