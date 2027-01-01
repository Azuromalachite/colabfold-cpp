// Boltz-2's affinity pass, the input half. Genuine Boltz-2 2.2.1 predicts affinity in a SECOND inference
// (main.py: Boltz2InferenceDataModule(affinity=True, override_method="other")) over its first prediction's best
// structure (pre_affinity_<id>.npz), cropped around the binder (data/crop/affinity.py AffinityCropper.crop, max_tokens
// 256, max_atoms 2048), with the trunk reading the whole MSA, no templates (featurizerv2.py: `data.templates and not
// compute_affinity`), method "other" (row 4) and, for the affinity head alone, the profile of the query row
// (process_msa_features(max_seqs=1, affinity=True): a one-hot, the deletion mean zero).
//
//   --affinity-coords=<file>  the first fold's best sample, float32 tokens x dense x 3 (the port writes it)
//   --affinity-binder=<chain> the binder, by its chain id in the output structure: a ligand
//
// The crop is AffinityCropper.crop on this featuriser's own tokens (each token's centre atom
// from those coordinates), applied to the Batch before any family's MSA rows are built, so Boltz-2's pool is
// paired over the chains the crop keeps, as construct_paired_msa pairs over the cropped tokens' chains.
#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "featurise.h"
#include "../structure.h"

namespace lf {

// Use this input's ids: the thread's chainNames() may still hold a previous fold. A ligand appended on
// the command line to a job takes the first label no job chain holds (appendChainIds).
inline int affinityChainAsym(const std::string& chain, const std::vector<std::string>& ids, int polymers, int ligands) {
  if (polymers < 0 || ligands < 0)
    throw std::runtime_error("affinity: negative chain count");
  if (polymers > INT_MAX - ligands)
    throw std::runtime_error("affinity: chain count overflow");
  const int total = polymers + ligands;
  int found = 0;
  for (int64_t asym64 = 1; asym64 <= total; ++asym64) {
    const int asym = (int)asym64;
    if (outputChainLabel(asym, ids) != chain) continue;
    if (found) throw std::runtime_error("affinity: ambiguous binder chain " + chain + " (asym " +
                                        std::to_string(found) + " and " + std::to_string(asym) + ")");
    found = asym;
  }
  if (!found) throw std::runtime_error("affinity: unknown binder chain " + chain);
  if (found <= polymers) throw std::runtime_error("affinity: binder chain " + chain + " is a polymer, expected a ligand");
  return found;
}

inline std::string atomNameAt(const Batch& b, size_t flat) {
  if (flat >= b.refAtomNameChars.size() / 4u)
    throw std::runtime_error("atomNameAt: atom index out of range");
  std::string s;
  for (int c = 0; c < 4; ++c) { int v = b.refAtomNameChars[flat * 4u + (size_t)c]; if (v) s += (char)(v + 32); }
  return s;
}

// AffinityCropper.crop: the tokens kept, ascending
inline std::vector<int> boltzAffinityCrop(const Batch& b, const std::vector<float>& coords, int binderAsym) {
  const int T = b.tokens, D = b.dense;
  if (T < 0 || D < 0)
    throw std::runtime_error("boltzAffinityCrop: negative batch dimensions");
  if ((size_t)D > 0 && (size_t)T > SIZE_MAX / (size_t)D)
    throw std::runtime_error("boltzAffinityCrop: token x dense size overflow");
  const size_t td = (size_t)T * (size_t)D;
  if (td > SIZE_MAX / 4u)
    throw std::runtime_error("boltzAffinityCrop: atom buffer size overflow");
  if (coords.size() != td * 3u)
    throw std::runtime_error("--affinity-coords holds " + std::to_string(coords.size()) + " floats where " +
                             std::to_string(T) + " tokens x " + std::to_string(D) + " atoms x 3 want " + std::to_string(td * 3u));
  const std::vector<int>& asym = b.outputAsymId.size() == (size_t)T ? b.outputAsymId : b.asymId;
  if (asym.size() < (size_t)T || b.isLigand.size() < (size_t)T || b.isDna.size() < (size_t)T ||
      b.isRna.size() < (size_t)T || b.residueIndex.size() < (size_t)T ||
      (!b.isModified.empty() && b.isModified.size() < (size_t)T) ||
      b.refMask.size() < td || b.refAtomNameChars.size() < td * 4u)
    throw std::runtime_error("boltzAffinityCrop: batch buffers shorter than tokens x dense dimensions");
  std::vector<int> binderIdx;
  bool anyReceptor = false;
  for (int t = 0; t < T; ++t) {
    if (asym[t] != binderAsym) continue;
    if (!b.isLigand[t]) throw std::runtime_error("Boltz-2 predicts the affinity of a ligand: the binder chain is a polymer");
    binderIdx.push_back(t);
  }
  if (binderIdx.empty()) throw std::runtime_error("--affinity-binder names no chain of this fold");
  for (int t = 0; t < T; ++t) if (!b.isLigand[t] && !b.isDna[t] && !b.isRna[t]) { anyReceptor = true; break; }
  if (!anyReceptor) throw std::runtime_error("Boltz-2's affinity head reads a protein receptor: this fold has none");
  // Standard residues use CA or C1'. A modified residue uses its first retained atom (atom_center = 0).
  const int* nameChars = b.refAtomNameChars.data();
  const float* maskPtr = b.refMask.data();
  auto matchAtomName = [nameChars](size_t flat, const char* want) noexcept {
    const int* ch = nameChars + flat * 4;
    int wi = 0;
    for (int c = 0; c < 4; ++c) {
      const int v = ch[c];
      if (!v) continue;
      if (want[wi] == '\0' || (char)(v + 32) != want[wi]) return false;
      ++wi;
    }
    return want[wi] == '\0';
  };
  std::vector<float> centre((size_t)T * 3);
  std::vector<int> atoms((size_t)T, 0);
  const float* coordPtr = coords.data();
  for (int t = 0; t < T; ++t) {
    int at = -1, live = 0;
    const bool firstAtom = b.isLigand[t] || (!b.isModified.empty() && b.isModified[t]);
    const char* want = firstAtom ? nullptr : (b.isDna[t] || b.isRna[t]) ? "C1'" : "CA";
    const size_t base = (size_t)t * (size_t)D;
    for (int a = 0; a < D; ++a) {
      const size_t flat = base + (size_t)a;
      if (!(maskPtr[flat] > 0)) continue;
      ++live;
      if (at < 0 && (!want || matchAtomName(flat, want))) at = a;
    }
    if (at < 0) throw std::runtime_error("token " + std::to_string(t) + " has no " + (want ? want : "atom") + " to centre the affinity crop on");
    atoms[(size_t)t] = live;
    const float* p = coordPtr + (base + (size_t)at) * 3;
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
      throw std::runtime_error("token " + std::to_string(t) + " has non-finite coordinates for the affinity crop");
    std::memcpy(centre.data() + (size_t)t * 3, p, 3 * sizeof(float));
  }
  // Compact binder coordinates and compare squared distances before a single sqrt per token (exact 0-ULP monotone).
  const size_t nBinder = binderIdx.size();
  std::vector<float> binderPos(nBinder * 3);
  for (size_t i = 0; i < nBinder; ++i)
    std::memcpy(binderPos.data() + i * 3, centre.data() + (size_t)binderIdx[i] * 3, 3 * sizeof(float));
  std::vector<float> dist((size_t)T);
  const float* cPtr = centre.data();
  const float* bPtr = binderPos.data();
  for (int t = 0; t < T; ++t) {
    const float tx = cPtr[(size_t)t * 3 + 0];
    const float ty = cPtr[(size_t)t * 3 + 1];
    const float tz = cPtr[(size_t)t * 3 + 2];
    float bestSq = INFINITY;
    for (size_t i = 0; i < nBinder; ++i) {
      const float dx = tx - bPtr[i * 3 + 0];
      const float dy = ty - bPtr[i * 3 + 1];
      const float dz = tz - bPtr[i * 3 + 2];
      float s = 0;
      s += dx * dx;
      s += dy * dy;
      s += dz * dz;
      bestSq = std::min(bestSq, s);
    }
    dist[(size_t)t] = std::sqrt(bestSq);
  }
  std::vector<int> order((size_t)T);
  for (int t = 0; t < T; ++t) order[(size_t)t] = t;
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return dist[(size_t)x] < dist[(size_t)y]; });
  // Pre-group tokens per asym ID in ascending token order (O(T log T) once vs O(T^2) inside the crop loop).
  std::vector<std::pair<int, int>> asymTok((size_t)T);
  for (int t = 0; t < T; ++t) asymTok[(size_t)t] = {asym[(size_t)t], t};
  std::sort(asymTok.begin(), asymTok.end());
  std::vector<int> chainOfTok((size_t)T, 0);
  std::vector<int> chainOff;
  std::vector<int> chainTok((size_t)T);
  chainOff.push_back(0);
  int nChains = 0;
  for (int i = 0; i < T; ++i) {
    if (i > 0 && asymTok[(size_t)i].first != asymTok[(size_t)i - 1].first) {
      chainOff.push_back(i);
      ++nChains;
    }
    const int t = asymTok[(size_t)i].second;
    chainTok[(size_t)i] = t;
    chainOfTok[(size_t)t] = nChains;
  }
  chainOff.push_back(T);
  const int NEIGHBOURHOOD = 10, MAX_TOKENS = 256, MAX_ATOMS = 2048, MAX_PROTEIN = 200;
  std::vector<uint8_t> inCropped((size_t)T, 0);
  int croppedCount = 0, croppedProteinCount = 0;
  int64_t totalAtoms = 0;
  std::vector<int> take, fresh;
  take.reserve(64);
  fresh.reserve(64);
  const int* resIdx = b.residueIndex.data();
  for (int idx : order) {
    const int ch = chainOfTok[(size_t)idx];
    const int cLo = chainOff[(size_t)ch], cHi = chainOff[(size_t)ch + 1];
    const int cLen = cHi - cLo;
    const int* chPtr = chainTok.data() + cLo;
    const int* takePtr = chPtr;
    int takeLen = cLen;
    if (cLen > NEIGHBOURHOOD) {
      // the query token's residue, then its neighbours one residue each side at a time, inside +-10 residues
      const int64_t r = resIdx[idx];
      auto fillWindow = [&](int64_t lo, int64_t hi) {
        take.clear();
        for (int i = 0; i < cLen; ++i) {
          const int t = chPtr[i];
          const int64_t ri = resIdx[t];
          if (ri >= lo && ri <= hi) take.push_back(t);
        }
      };
      int64_t step = 0;
      fillWindow(r, r);
      while ((int)take.size() < NEIGHBOURHOOD) {
        if (step >= NEIGHBOURHOOD)   // (Boltz's loop would never end here: refused rather than hung)
          throw std::runtime_error("the affinity crop finds fewer than 10 tokens within 10 residues of token " + std::to_string(idx));
        ++step;
        fillWindow(r - step, r + step);
      }
      takePtr = take.data();
      takeLen = (int)take.size();
    }
    fresh.clear();
    int64_t freshAtoms = 0;
    int freshProtein = 0;
    for (int i = 0; i < takeLen; ++i) {
      const int t = takePtr[i];
      if (!inCropped[(size_t)t]) {
        fresh.push_back(t);
        freshAtoms += atoms[(size_t)t];
        if (!b.isLigand[(size_t)t]) ++freshProtein;
      }
    }
    if ((int)fresh.size() > MAX_TOKENS - croppedCount || totalAtoms + freshAtoms > MAX_ATOMS ||
        croppedProteinCount + freshProtein > MAX_PROTEIN)
      break;
    for (int t : fresh) inCropped[(size_t)t] = 1;
    croppedCount += (int)fresh.size();
    totalAtoms += freshAtoms;
    croppedProteinCount += freshProtein;
  }
  for (int t : binderIdx)
    if (!inCropped[(size_t)t])
      throw std::runtime_error("the binder does not fit Boltz-2's affinity crop (256 tokens, 2,048 atoms)");
  std::vector<int> out;
  out.reserve((size_t)croppedCount);
  for (int t = 0; t < T; ++t) if (inCropped[(size_t)t]) out.push_back(t);
  return out;
}

// Affinity crops keep the original residue numbers. Resolve end-to-end bonds
// on the full, sequence-ordered batch, while both terminal groups are present.
// The exporter writes the original model span for every retained token.
inline void addBoltzAffinityCyclicChains(const Batch& b, const std::vector<std::string>& polymers,
                                         std::set<int>& cyclic) {
  if (b.bondMatrix.empty()) return;
  const size_t n = (size_t)b.tokens;
  if (b.outputAsymId.size() != n || b.residueIndex.size() != n || b.bondMatrix.size() != n * n)
    throw std::runtime_error("Boltz-2 affinity: inconsistent full-chain token counts");
  for (size_t begin = 0, end = 0; begin < n; begin = end) {
    const int asym = b.outputAsymId[begin];
    end = begin + 1;
    while (end < n && b.outputAsymId[end] == asym) ++end;
    if (asym <= 0 || (size_t)asym > polymers.size()) continue;
    const int length = (int)polymers[asym - 1].size();
    if (length <= 2) continue;
    // Modified residues can contribute several tokens at either end.
    size_t last = end;
    while (last > begin && b.residueIndex[last - 1] == length) --last;
    bool linked = false;
    for (size_t a = begin; a < last && b.residueIndex[a] == 1 && !linked; ++a) {
      for (size_t z = last; z < end; ++z) {
        if (b.bondMatrix[a * n + z] > 0.f || b.bondMatrix[z * n + a] > 0.f) {
          linked = true;
          break;
        }
      }
    }
    if (linked) cyclic.insert(asym - 1);
  }
}

// Model numbers are strictly increasing in 1..99999. Keep the complete
// interval even when neither terminal residue survives the affinity crop.
inline int boltzAffinityCyclicPeriod(int asym, int length, const std::map<int, std::vector<int>>& model) {
  if (length <= 0)
    throw std::runtime_error("Boltz-2 affinity: non-positive cyclic chain length");
  auto it = model.find(asym);
  if (it == model.end()) return length;
  const auto& numbers = it->second;
  if (numbers.empty() || numbers.size() != (size_t)length)
    throw std::runtime_error("Boltz-2 affinity: inconsistent cyclic chain numbering");
  for (size_t i = 1; i < numbers.size(); ++i) {
    if (numbers[i] <= numbers[i - 1])
      throw std::runtime_error("Boltz-2 affinity: non-increasing cyclic chain numbering");
  }
  const int64_t span = (int64_t)numbers.back() - (int64_t)numbers.front() + 1;
  if (span > INT_MAX)
    throw std::runtime_error("Boltz-2 affinity: cyclic chain period overflow");
  return (int)span;
}

// the Batch restricted to `keep` (ascending): every token- and atom-indexed field, the bond planes, the MSA's columns,
// the spans and the atom gathers; residue numbers, chains and entities as they were (Boltz keeps res_idx, asym_id,
// entity_id and sym_id through a crop and renumbers token_index)
inline void cropBatch(Batch& b, const std::vector<int>& keep, bool paddedKeys, bool qblockKeys) {
  const int T = b.tokens, D = b.dense, N = (int)keep.size();
  for (auto* v : {&b.contactConditioning, &b.contactThreshold, &b.tokenDistanceRestraint, &b.tokenPairPocketRestraint,
                  &b.contactState, &b.forcePairs, &b.forcePairThreshold, &b.forcePairGroup, &b.forcePairNegation})
    if (!v->empty()) throw std::runtime_error("cropBatch runs before the constraints are built");
  if (!b.msaSource.empty() || !b.msaPaired.empty()) throw std::runtime_error("cropBatch runs before a family's MSA rows are built");
  if (T < 0 || D < 0) throw std::runtime_error("cropBatch: negative batch dimensions");
  std::vector<int> newOf(T, -1);
  for (int i = 0; i < N; ++i) {
    if (keep[i] < 0 || keep[i] >= T) throw std::runtime_error("cropBatch: keep index out of range");
    if (i > 0 && keep[i] <= keep[i - 1]) throw std::runtime_error("cropBatch: keep indices must be strictly ascending");
    newOf[keep[i]] = i;
  }
  const int* kp = keep.data();
  auto perToken = [&](auto& v, size_t width) {
    if (v.empty()) return;
    if (v.size() != (size_t)T * width) throw std::runtime_error("cropBatch: a field of " + std::to_string(v.size()) + " values");
    using Vec = std::remove_reference_t<decltype(v)>;
    using Elem = typename Vec::value_type;
    Vec out((size_t)N * width);
    const size_t rowBytes = width * sizeof(Elem);
    const Elem* src = v.data();
    Elem* dst = out.data();
    for (int i = 0; i < N; ++i) std::memcpy(dst + (size_t)i * width, src + (size_t)kp[i] * width, rowBytes);
    v = std::move(out);
  };
  auto plane = [&](std::vector<float>& v) {
    if (v.empty()) return;
    if (v.size() != (size_t)T * (size_t)T) throw std::runtime_error("cropBatch: a plane field of " + std::to_string(v.size()) + " values");
    std::vector<float> out((size_t)N * (size_t)N);
    const float* src = v.data();
    float* dst = out.data();
    for (int i = 0; i < N; ++i) {
      const float* sRow = src + (size_t)kp[i] * (size_t)T;
      float* dRow = dst + (size_t)i * (size_t)N;
      for (int j = 0; j < N; ++j) dRow[j] = sRow[kp[j]];
    }
    v = std::move(out);
  };
  auto columns = [&](auto& v) {
    if (v.empty()) return;
    if (T == 0 || v.size() % (size_t)T != 0) throw std::runtime_error("cropBatch: a column field of " + std::to_string(v.size()) + " values");
    using Vec = std::remove_reference_t<decltype(v)>;
    using Elem = typename Vec::value_type;
    const size_t rows = v.size() / (size_t)T;
    Vec out(rows * (size_t)N);
    const Elem* src = v.data();
    Elem* dst = out.data();
    for (size_t r = 0; r < rows; ++r) {
      const Elem* sRow = src + r * (size_t)T;
      Elem* dRow = dst + r * (size_t)N;
      for (int i = 0; i < N; ++i) dRow[i] = sRow[kp[i]];
    }
    v = std::move(out);
  };
  // the gathers' inputs, read before the per-atom fields move: the atoms in order and each token's pseudo-beta slot
  if ((b.atomCount > 0 || !b.chiralKeys.empty()) && D == 0)
    throw std::runtime_error("cropBatch: dense width is zero");
  if (b.atomCount < 0 || (size_t)b.atomCount > b.tokenAtomsToQueries.indices.size())
    throw std::runtime_error("cropBatch: atom count exceeds query index table");
  std::vector<int> realAtoms, pbSlot((size_t)N, -1);
  realAtoms.reserve(std::min((size_t)b.atomCount, (size_t)N * (size_t)D));
  for (int q = 0; q < b.atomCount; ++q) {
    const int flat = b.tokenAtomsToQueries.indices[q];
    if (flat < 0 || flat / D >= T) throw std::runtime_error("cropBatch: atom index out of range");
    const int t = flat / D;
    if (newOf[t] >= 0) realAtoms.push_back(newOf[t] * D + flat % D);
  }
  if (N > 0 && (b.tokenAtomsToPseudoBeta.mask.size() < (size_t)T ||
                b.tokenAtomsToPseudoBeta.indices.size() < (size_t)T))
    throw std::runtime_error("cropBatch: pseudo-beta gather table shorter than token count");
  for (int i = 0; i < N; ++i) {
    if (b.tokenAtomsToPseudoBeta.mask[kp[i]] > 0) {
      const int64_t slot = (int64_t)b.tokenAtomsToPseudoBeta.indices[kp[i]] - (int64_t)kp[i] * (int64_t)D;
      if (slot < 0 || slot >= (int64_t)D) throw std::runtime_error("cropBatch: pseudo-beta slot out of range");
      pbSlot[(size_t)i] = (int)slot;
    }
  }
  const int firstIndex = b.tokenIndex.empty() ? 1 : b.tokenIndex[0];
  perToken(b.aatype, 1); perToken(b.profile, RESTYPES); perToken(b.deletionMean, 1);
  perToken(b.residueIndex, 1); perToken(b.asymId, 1); perToken(b.entityId, 1); perToken(b.symId, 1); perToken(b.seqMask, 1);
  perToken(b.outputAsymId, 1); perToken(b.residueOfToken, 1);
  perToken(b.isDna, 1); perToken(b.isRna, 1); perToken(b.isLigand, 1); perToken(b.isModified, 1);
  perToken(b.refPos, (size_t)D * 3); perToken(b.refMask, D); perToken(b.predDenseAtomMask, D); perToken(b.refElement, D);
  perToken(b.refCharge, D); perToken(b.refAtomNameChars, (size_t)D * 4); perToken(b.refSpaceUid, D);
  perToken(b.displayAtomNameChars, (size_t)D * 4);
  plane(b.bondMatrix); plane(b.bondOrderMatrix); plane(b.declaredBondMatrix);
  columns(b.msa); columns(b.msaMask); columns(b.deletionMatrix);
  b.tokenIndex.resize((size_t)N);
  for (int i = 0; i < N; ++i) b.tokenIndex[(size_t)i] = firstIndex + i;
  auto remap = [&](auto& spans) {
    size_t outN = 0;
    for (size_t si = 0; si < spans.size(); ++si) {
      if (spans[si].from < 0 || spans[si].count < 0 || spans[si].from > T - spans[si].count)
        throw std::runtime_error("cropBatch: span out of range");
      int inside = 0;
      for (int k = 0; k < spans[si].count; ++k) inside += newOf[spans[si].from + k] >= 0;
      if (inside == 0) continue;
      if (inside != spans[si].count) throw std::runtime_error("the affinity crop splits a ligand or a modified residue");
      spans[si].from = newOf[spans[si].from];
      if (outN != si) spans[outN] = std::move(spans[si]);
      ++outN;
    }
    spans.resize(outN);
  };
  remap(b.ligandSpans); remap(b.modifiedSpans);
  {   // the stereocentres' keys, dense slots four at a time (a key with an atom outside the crop goes with it)
    std::vector<int> keys;
    keys.reserve(b.chiralKeys.size());
    for (size_t at = 0; at + 3 < b.chiralKeys.size(); at += 4) {
      int moved[4]; bool inside = true;
      for (int k = 0; k < 4; ++k) {
        const int flat = b.chiralKeys[at + k];
        if (flat < 0 || flat / D >= T) throw std::runtime_error("cropBatch: chiral key out of range");
        const int t = newOf[flat / D];
        inside = inside && t >= 0; moved[k] = t * D + flat % D;
      }
      if (inside) {
        keys.push_back(moved[0]);
        keys.push_back(moved[1]);
        keys.push_back(moved[2]);
        keys.push_back(moved[3]);
      }
    }
    b.chiralKeys = std::move(keys);
  }
  b.tokens = N;
  atomGathers(b, realAtoms, pbSlot, paddedKeys, qblockKeys);
}

inline std::vector<float> readAffinityCoords(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot read --affinity-coords " + path);
  const std::streamsize bytes = f.tellg();
  if (bytes < 0) throw std::runtime_error("cannot size --affinity-coords " + path);
  if (bytes % 4 != 0) throw std::runtime_error(path + " is not float32");
  std::vector<float> v((size_t)bytes / 4);
  if (bytes > 0) {
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(v.data()), bytes) || f.gcount() != bytes)
      throw std::runtime_error("cannot read --affinity-coords " + path);
  }
  return v;
}

// the affinity head's inputs beside the batch: its profile (the query row's one-hot: Boltz's max_seqs=1 profile, the
// deletion mean zero) and the binder's tokens
inline std::vector<float> affinityProfile(const Batch& b) {
  if (b.tokens < 0 || b.msa.size() < (size_t)b.tokens || b.msaMask.size() < (size_t)b.tokens)
    throw std::runtime_error("affinityProfile: inconsistent token count or MSA buffer size");
  std::vector<float> p((size_t)b.tokens * RESTYPES, 0.f);
  for (int t = 0; t < b.tokens; ++t) {
    const int v = b.msa[t];
    if (b.msaMask[t] > 0 && v >= 0 && v < RESTYPES) p[(size_t)t * RESTYPES + v] = 1.f;
  }
  return p;
}

}  // namespace lf
