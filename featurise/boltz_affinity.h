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
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise.h"
#include "../structure.h"

namespace lf {

// Use this input's ids: the thread's chainNames() may still hold a previous fold. A ligand appended on
// the command line to a job takes the first label no job chain holds (appendChainIds).
inline int affinityChainAsym(const std::string& chain, const std::vector<std::string>& ids, int polymers, int ligands) {
  int found = 0;
  for (int asym = 1; asym <= polymers + ligands; ++asym) {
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
  std::string s;
  for (int c = 0; c < 4; ++c) { int v = b.refAtomNameChars[flat * 4 + c]; if (v) s += (char)(v + 32); }
  return s;
}

// AffinityCropper.crop: the tokens kept, ascending
inline std::vector<int> boltzAffinityCrop(const Batch& b, const std::vector<float>& coords, int binderAsym) {
  const int T = b.tokens, D = b.dense;
  if (T < 0 || D < 0)
    throw std::runtime_error("boltzAffinityCrop: negative batch dimensions");
  if (coords.size() != (size_t)T * D * 3)
    throw std::runtime_error("--affinity-coords holds " + std::to_string(coords.size()) + " floats where " +
                             std::to_string(T) + " tokens x " + std::to_string(D) + " atoms x 3 want " + std::to_string((size_t)T * D * 3));
  const std::vector<int>& asym = b.outputAsymId.size() == (size_t)T ? b.outputAsymId : b.asymId;
  std::vector<char> binder(T, 0);
  bool anyBinder = false, anyReceptor = false;
  for (int t = 0; t < T; ++t) {
    if (asym[t] != binderAsym) continue;
    if (!b.isLigand[t]) throw std::runtime_error("Boltz-2 predicts the affinity of a ligand: the binder chain is a polymer");
    binder[t] = 1; anyBinder = true;
  }
  if (!anyBinder) throw std::runtime_error("--affinity-binder names no chain of this fold");
  for (int t = 0; t < T; ++t) if (!b.isLigand[t] && !b.isDna[t] && !b.isRna[t]) anyReceptor = true;
  if (!anyReceptor) throw std::runtime_error("Boltz-2's affinity head reads a protein receptor: this fold has none");
  // Standard residues use CA or C1'. A modified residue uses its first retained atom (atom_center = 0).
  std::vector<float> centre((size_t)T * 3);
  std::vector<int> atoms(T, 0);
  for (int t = 0; t < T; ++t) {
    int at = -1, live = 0;
    const bool firstAtom = b.isLigand[t] || (!b.isModified.empty() && b.isModified[t]);
    const std::string want = firstAtom ? "" : (b.isDna[t] || b.isRna[t]) ? "C1'" : "CA";
    for (int a = 0; a < D; ++a) {
      const size_t flat = (size_t)t * D + a;
      if (!(b.refMask[flat] > 0)) continue;
      ++live;
      if (at < 0 && (want.empty() || atomNameAt(b, flat) == want)) at = a;
    }
    if (at < 0) throw std::runtime_error("token " + std::to_string(t) + " has no " + (want.empty() ? "atom" : want) + " to centre the affinity crop on");
    atoms[t] = live;
    for (int k = 0; k < 3; ++k) centre[(size_t)t * 3 + k] = coords[((size_t)t * D + at) * 3 + k];
  }
  // the distance to the binder (float32 throughout, as numpy computes it), and the tokens nearest first
  std::vector<float> dist(T);
  for (int t = 0; t < T; ++t) {
    float best = INFINITY;
    for (int l = 0; l < T; ++l) {
      if (!binder[l]) continue;
      float s = 0;
      for (int k = 0; k < 3; ++k) { float d = centre[(size_t)t * 3 + k] - centre[(size_t)l * 3 + k]; s += d * d; }
      best = std::min(best, std::sqrt(s));
    }
    dist[t] = best;
  }
  std::vector<int> order(T);
  for (int t = 0; t < T; ++t) order[t] = t;
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return dist[x] < dist[y]; });
  const int NEIGHBOURHOOD = 10, MAX_TOKENS = 256, MAX_ATOMS = 2048, MAX_PROTEIN = 200;
  std::set<int> cropped, croppedProtein;
  int64_t totalAtoms = 0;
  for (int idx : order) {
    std::vector<int> chain;
    for (int t = 0; t < T; ++t) if (asym[t] == asym[idx]) chain.push_back(t);
    std::vector<int> take;
    if ((int)chain.size() <= NEIGHBOURHOOD) take = chain;
    else {
      // the query token's residue, then its neighbours one residue each side at a time, inside +-10 residues
      const int64_t r = b.residueIndex[idx];
      auto window = [&](int64_t lo, int64_t hi) {
        std::vector<int> w;
        for (int t : chain) {
          const int64_t ri = b.residueIndex[t];
          if (ri >= lo && ri <= hi) w.push_back(t);
        }
        return w;
      };
      take = window(r, r);
      for (int64_t lo = r, hi = r; (int)take.size() < NEIGHBOURHOOD;) {
        if (r - lo >= NEIGHBOURHOOD)   // (Boltz's loop would never end here: refused rather than hung)
          throw std::runtime_error("the affinity crop finds fewer than 10 tokens within 10 residues of token " + std::to_string(idx));
        --lo; ++hi;
        take = window(lo, hi);
      }
    }
    std::vector<int> fresh;
    int64_t freshAtoms = 0;
    for (int t : take) if (!cropped.count(t)) { fresh.push_back(t); freshAtoms += atoms[t]; }
    std::set<int> protein = croppedProtein;
    for (int t : fresh) if (!b.isLigand[t]) protein.insert(t);
    if ((int)fresh.size() > MAX_TOKENS - (int)cropped.size() || totalAtoms + freshAtoms > MAX_ATOMS || (int)protein.size() > MAX_PROTEIN) break;
    cropped.insert(fresh.begin(), fresh.end());
    totalAtoms += freshAtoms;
    croppedProtein = protein;
  }
  for (int t = 0; t < T; ++t)
    if (binder[t] && !cropped.count(t))
      throw std::runtime_error("the binder does not fit Boltz-2's affinity crop (256 tokens, 2,048 atoms)");
  return std::vector<int>(cropped.begin(), cropped.end());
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
  auto it = model.find(asym);
  if (it == model.end()) return length;
  const auto& numbers = it->second;
  if (numbers.empty() || numbers.size() != (size_t)length)
    throw std::runtime_error("Boltz-2 affinity: inconsistent cyclic chain numbering");
  return numbers.back() - numbers.front() + 1;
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
    newOf[keep[i]] = i;
  }
  auto perToken = [&](auto& v, size_t width) {
    if (v.empty()) return;
    if (v.size() != (size_t)T * width) throw std::runtime_error("cropBatch: a field of " + std::to_string(v.size()) + " values");
    std::remove_reference_t<decltype(v)> out((size_t)N * width);
    for (int i = 0; i < N; ++i) std::copy_n(v.begin() + (size_t)keep[i] * width, width, out.begin() + (size_t)i * width);
    v = std::move(out);
  };
  auto plane = [&](std::vector<float>& v) {
    if (v.empty()) return;
    if (v.size() != (size_t)T * (size_t)T) throw std::runtime_error("cropBatch: a plane field of " + std::to_string(v.size()) + " values");
    std::vector<float> out((size_t)N * N);
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) out[(size_t)i * N + j] = v[(size_t)keep[i] * T + keep[j]];
    v = std::move(out);
  };
  auto columns = [&](auto& v) {
    if (v.empty()) return;
    if (T == 0 || v.size() % (size_t)T != 0) throw std::runtime_error("cropBatch: a column field of " + std::to_string(v.size()) + " values");
    const size_t rows = v.size() / (size_t)T;
    std::remove_reference_t<decltype(v)> out(rows * N);
    for (size_t r = 0; r < rows; ++r) for (int i = 0; i < N; ++i) out[r * N + i] = v[r * T + keep[i]];
    v = std::move(out);
  };
  // the gathers' inputs, read before the per-atom fields move: the atoms in order and each token's pseudo-beta slot
  if ((b.atomCount > 0 || !b.chiralKeys.empty()) && D == 0)
    throw std::runtime_error("cropBatch: dense width is zero");
  if (b.atomCount < 0 || (size_t)b.atomCount > b.tokenAtomsToQueries.indices.size())
    throw std::runtime_error("cropBatch: atom count exceeds query index table");
  std::vector<int> realAtoms, pbSlot(N, -1);
  for (int q = 0; q < b.atomCount; ++q) {
    const int flat = b.tokenAtomsToQueries.indices[q];
    if (flat < 0 || flat / D >= T) throw std::runtime_error("cropBatch: atom index out of range");
    const int t = flat / D;
    if (newOf[t] >= 0) realAtoms.push_back(newOf[t] * D + flat % D);
  }
  for (int i = 0; i < N; ++i)
    if (b.tokenAtomsToPseudoBeta.mask[keep[i]] > 0) pbSlot[i] = b.tokenAtomsToPseudoBeta.indices[keep[i]] - keep[i] * D;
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
  b.tokenIndex.assign(N, 0);
  for (int i = 0; i < N; ++i) b.tokenIndex[i] = firstIndex + i;
  auto remap = [&](auto& spans) {
    for (auto it = spans.begin(); it != spans.end();) {
      int inside = 0;
      for (int k = 0; k < it->count; ++k) inside += newOf[it->from + k] >= 0;
      if (inside == 0) { it = spans.erase(it); continue; }
      if (inside != it->count) throw std::runtime_error("the affinity crop splits a ligand or a modified residue");
      it->from = newOf[it->from];
      ++it;
    }
  };
  remap(b.ligandSpans); remap(b.modifiedSpans);
  {   // the stereocentres' keys, dense slots four at a time (a key with an atom outside the crop goes with it)
    std::vector<int> keys;
    for (size_t at = 0; at + 3 < b.chiralKeys.size(); at += 4) {
      int moved[4]; bool inside = true;
      for (int k = 0; k < 4; ++k) {
        const int flat = b.chiralKeys[at + k];
        if (flat < 0 || flat / D >= T) throw std::runtime_error("cropBatch: chiral key out of range");
        const int t = newOf[flat / D];
        inside = inside && t >= 0; moved[k] = t * D + flat % D;
      }
      if (inside) keys.insert(keys.end(), moved, moved + 4);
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
  std::vector<float> p((size_t)b.tokens * RESTYPES, 0.f);
  for (int t = 0; t < b.tokens; ++t) {
    const int v = b.msa[t];
    if (b.msaMask[t] > 0 && v >= 0 && v < RESTYPES) p[(size_t)t * RESTYPES + v] = 1.f;
  }
  return p;
}

}  // namespace lf
