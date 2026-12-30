// AlphaFold 2's weights as af2 reads them, worked out from a DeepMind checkpoint as af3-any-model publishes it
// (alphafold2/<model>.int8.bin.zst: DeepMind's .npz arrays as records, each named by its haiku path): every
// parameter of DeepMind's multimer graph (the names af2 reads, "w/<module>/<parameter>" - a monomer's converted onto
// that graph as alphafold3/af2/convert.py converts it) as a strided view of the record holding it. A view is the
// identity but for a fixed few:
//   - the fused names (flat_params_to_haiku fuse=True): a triangle multiplication's layer_norm_input ->
//     left_norm_input and center_layer_norm -> center_norm, pair_activiations -> ~_relative_encoding/position_activations, affine_update -> quat_rigid/rigid;
//   - a triangle multiplication's projection and gate: the left and right halves, side by side;
//   - left_single, right_single and preprocess_1d: the 22-class target feature's last 21 rows;
//   - a monomer's invariant point attention: q/kv scalar and point projections split per head (and kv into k and v)
//     (a multimer's is already split, and has no scalar biases: those are zeros);
// then the structure module's residue tables, which a checkpoint does not carry (af2_tables.inc), and three regime
// flags.
//
// 🔴 THIS REPLACED af2/maps/*.map, which were these lines written to a file by af2/make_map.py - which
// traced element ids through the reference converter and the page's exporter in JAX and Node. The format is the
// same (common.cuh's loadBundle reads it): `p <name> <length> v|i <rank> <dims> <dst> <dst strides> <record>
// <offset> <strides>`, `z <name> <length>`, `c`/`I <name> <length> <values>`, `m <name> <value>`.
#pragma once
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "af3_weights.h"

#include "af2_tables.inc"   // (at namespace scope: af2ResidueTableLines)

namespace lf::weights {

struct Af2Part { std::vector<long long> dims, dstStride, srcStride; long long dst = 0; std::string src; long long off = 0; };
struct Af2Tensor { std::string module, param; std::vector<long long> shape; std::vector<Af2Part> parts; bool zeros = false; };

namespace af2_detail {

inline void replaceAllInPlace(std::string& s, std::string_view from, std::string_view to) {
  if (from.empty()) return;
  size_t at = s.find(from);
  if (at == std::string::npos) return;
  do {
    s.replace(at, from.size(), to);
    at = s.find(from, at + to.size());
  } while (at != std::string::npos);
}

inline void appendUint(std::string& out, uint64_t v) {
  char buf[24];
  char* p = buf + sizeof(buf);
  do {
    *--p = static_cast<char>('0' + (v % 10));
    v /= 10;
  } while (v != 0);
  out.append(p, static_cast<size_t>((buf + sizeof(buf)) - p));
}

inline void appendInt(std::string& out, long long v) {
  if (v < 0) {
    out.push_back('-');
    appendUint(out, 0ULL - static_cast<uint64_t>(v));
  } else {
    appendUint(out, static_cast<uint64_t>(v));
  }
}

inline void appendJoinedSlice(std::string& out, const long long* data, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (i) out.push_back(' ');
    appendInt(out, data[i]);
  }
}

struct PairViewHash {
  size_t operator()(const std::pair<std::string_view, std::string_view>& p) const noexcept {
    const size_t h1 = std::hash<std::string_view>{}(p.first);
    const size_t h2 = std::hash<std::string_view>{}(p.second);
    return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
  }
};

inline bool startsWith(std::string_view s, std::string_view prefix) noexcept {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

inline std::string_view sectionPrefixView(std::string_view section, bool multimer) {
  if (section == "evoformerStack") return "evoformer/evoformer_iteration/";
  if (section == "extraMsaStack") return "evoformer/extra_msa_stack/";
  if (section == "embedding") return "evoformer/";
  if (section == "templateEmbedding") return multimer ? "evoformer/" : "evoformer/template_embedding/";
  if (section == "templateSingle") return "evoformer/";
  if (section == "structureModule") return "structure_module/";
  if (section == "confidenceHeads") return "";
  throw std::out_of_range("unknown AF2 section");
}

inline const std::vector<long long>& checkedDims(const std::vector<long long>* cached, std::string_view name) {
  if (!cached || cached->empty())
    throw std::runtime_error("no shape for " + std::string(name) + "; a width cannot be derived from it");
  return *cached;
}

inline size_t pushSlice(std::vector<long long>& arena, const long long* src, size_t n) {
  const size_t off = arena.size();
  arena.insert(arena.end(), src, src + n);
  return off;
}

inline size_t pushSlice(std::vector<long long>& arena, std::initializer_list<long long> vals) {
  const size_t off = arena.size();
  arena.insert(arena.end(), vals.begin(), vals.end());
  return off;
}

inline size_t pushSliceFromArena(std::vector<long long>& arena, size_t srcOff, size_t n) {
  const size_t outOff = arena.size();
  arena.resize(outOff + n);
  for (size_t k = 0; k < n; ++k) arena[outOff + k] = arena[srcOff + k];
  return outOff;
}

inline size_t pushRowMajor(std::vector<long long>& arena, size_t shapeOff, size_t rank) {
  const size_t outOff = arena.size();
  arena.resize(outOff + rank, 1);
  for (size_t k = 0; k < rank; ++k)
    if (arena[shapeOff + k] < 0) throw std::runtime_error("negative dimension in rowMajor");
  for (int k = static_cast<int>(rank) - 2; k >= 0; --k)
    arena[outOff + k] = mulChecked(arena[outOff + k + 1], arena[shapeOff + k + 1], "rowMajor");
  return outOff;
}

struct LeafView { std::string_view section, path, tensor; };

struct FastPart {
  size_t rank = 0;
  size_t dimsOff = 0, dstStrideOff = 0, srcStrideOff = 0;
  long long dst = 0, off = 0;
  std::string_view src;
};

struct FastTensor {
  std::string key;
  size_t cut = 0;
  size_t shapeOff = 0, shapeRank = 0;
  size_t partOff = 0, partCount = 0;
  bool zeros = false;
};

inline std::vector<std::string> leafViewLines(const std::vector<LeafView>& leaves,
                                              const std::vector<const std::vector<long long>*>& leafShape,
                                              const Shapes& shapes,
                                              bool multimer) {
  constexpr std::string_view kIpa = "invariant_point_attention/";
  constexpr std::string_view kTri = "triangle_multiplication_";
  constexpr std::string_view kLeftProj = "/left_projection/";
  constexpr std::string_view kLeftGate = "/left_gate/";
  constexpr std::string_view kRightProj = "/right_projection/";
  constexpr std::string_view kRightGate = "/right_gate/";

  const size_t nLeaves = leaves.size();
  std::vector<long long> arena;
  arena.reserve(nLeaves * 10 + 64);
  std::vector<FastPart> parts;
  parts.reserve(nLeaves + 128);
  std::vector<FastTensor> out;
  out.reserve(nLeaves + 8);

  // Single pre-pass: collect IPA leaf suffixes, index triangle-mult right halves,
  // and check per-section presence (ALL absent = template-free; SOME absent = broken bundle, refused).
  std::unordered_map<std::string_view, std::string_view> ipa;
  std::unordered_map<std::pair<std::string_view, std::string_view>, std::string_view, PairViewHash> rightLookup;
  std::map<std::string_view, std::pair<int, int>> presence;     // section -> (present, absent)
  for (size_t i = 0; i < nLeaves; ++i) {
    const auto& L = leaves[i];
    (leafShape[i] ? presence[L.section].first : presence[L.section].second)++;
    if (!leafShape[i]) continue;
    if (L.section == "structureModule") {
      const size_t ipaPos = L.path.rfind(kIpa);
      if (ipaPos != std::string_view::npos) ipa[L.path.substr(ipaPos + kIpa.size())] = L.tensor;
    }
    if (L.path.find(kRightProj) != std::string_view::npos || L.path.find(kRightGate) != std::string_view::npos) {
      rightLookup[{L.section, L.path}] = L.tensor;
    }
  }
  for (const auto& [section, n] : presence)
    if (n.first && n.second)
      throw std::runtime_error(std::string(section) + " is only partly in this bundle (" + std::to_string(n.second) + " of " +
                               std::to_string(n.first + n.second) + " tensors absent)");

  auto makeIdentity = [&](std::string wkey, std::string_view src, const std::vector<long long>* cached) -> FastTensor {
    const auto& sh = checkedDims(cached, src);
    const size_t rank = sh.size();
    const size_t shapeOff = pushSlice(arena, sh.data(), rank);
    const size_t dstOff = pushRowMajor(arena, shapeOff, rank);
    const size_t srcOff = pushSliceFromArena(arena, dstOff, rank);
    for (size_t k = 0; k < rank; ++k) if (arena[shapeOff + k] == 1) arena[srcOff + k] = 0;    // (make_map.py: a unit axis steps nowhere)
    const size_t pOff = parts.size();
    parts.push_back({rank, shapeOff, dstOff, srcOff, 0, 0, src});
    const size_t cut = wkey.rfind('/');
    return FastTensor{std::move(wkey), cut, shapeOff, rank, pOff, 1, false};
  };

  // Lazily validated IPA dimensions (computed once on the first IPA leaf, preserving exact throw timing).
  const bool hasIpaQPointBias = ipa.find("q_point_local/bias") != ipa.end();
  bool ipaReady = false;
  long long H = 0, Pq = 0, Pkv = 0, S = 0, C = 0;
  long long hPkv = 0, hPq = 0, h3Pkv = 0, h3Pq = 0, hS = 0, twoS = 0, twoHS = 0;
  auto ensureIpa = [&]() {
    if (ipaReady) return;
    for (const char* req : {"trainable_point_weights", "kv_point_local/bias", "q_scalar/bias", "q_scalar/weights"}) {
      if (ipa.find(req) == ipa.end()) throw std::runtime_error(std::string("missing IPA tensor: ") + req);
    }
    const std::string tpw(ipa.at("trainable_point_weights"));
    const std::string qpb(ipa.at("q_point_local/bias"));
    const std::string kvpb(ipa.at("kv_point_local/bias"));
    const std::string qsb(ipa.at("q_scalar/bias"));
    const std::string qsw(ipa.at("q_scalar/weights"));
    H = shapes.dims(tpw)[0];
    if (H <= 0 || H > LLONG_MAX / 3) throw std::runtime_error("invalid IPA head count H=" + std::to_string(H));
    Pq = shapes.size(qpb) / (3 * H);
    Pkv = shapes.size(kvpb) / (3 * H);
    S = shapes.size(qsb) / H;
    C = shapes.dims(qsw)[0];
    if (Pq < 0 || Pkv < Pq || S < 0 || C < 0)
      throw std::runtime_error("invalid IPA tensor dimensions");
    hPkv = mulChecked(H, Pkv, "IPA");
    hPq = mulChecked(H, Pq, "IPA");
    h3Pkv = mulChecked(3, hPkv, "IPA");
    h3Pq = mulChecked(3, hPq, "IPA");
    hS = mulChecked(H, S, "IPA");
    twoS = mulChecked(2, S, "IPA");
    twoHS = mulChecked(2, hS, "IPA");
    ipaReady = true;
  };

  std::string pathBuf, key, rightPath;
  for (size_t i = 0; i < nLeaves; ++i) {
    const auto& L = leaves[i];
    const std::vector<long long>* sh = leafShape[i];
    if (!sh) continue;            // (a delta model's absent tensors: a template-free model's template embedder)

    std::string_view pathView = L.path;
    if (L.section == "confidenceHeads") {
      if (pathView.find("predictedLddt/") != std::string_view::npos ||
          pathView.find("predictedAlignedError/") != std::string_view::npos) {
        pathBuf.assign(L.path);
        replaceAllInPlace(pathBuf, "predictedLddt/", "predicted_lddt_head/");
        replaceAllInPlace(pathBuf, "predictedAlignedError/", "predicted_aligned_error_head/");
        pathView = pathBuf;
      }
    }
    const std::string_view pref = sectionPrefixView(L.section, multimer);
    key.clear();
    key.reserve(2 + pref.size() + pathView.size() + 32);
    key.append(pref);
    key.append(pathView);

    const bool isTriMult = key.find(kTri) != std::string::npos;
    if (isTriMult) {     // (the triangle multiplications' own names)
      replaceAllInPlace(key, "/layer_norm_input/", "/left_norm_input/");
      replaceAllInPlace(key, "/center_layer_norm/", "/center_norm/");
    }
    if (L.section == "embedding")
      replaceAllInPlace(key, "evoformer/pair_activiations/", "evoformer/~_relative_encoding/position_activations/");
    replaceAllInPlace(key, "/affine_update/", "/quat_rigid/rigid/");

    // the triangle multiplications' fused projection and gate: left half, then right
    if (isTriMult) {
      if (key.find(kRightProj) != std::string::npos || key.find(kRightGate) != std::string::npos) continue;
      if (key.find(kLeftProj) != std::string::npos || key.find(kLeftGate) != std::string::npos) {
        replaceAllInPlace(key, kLeftProj, "/projection/");
        replaceAllInPlace(key, kLeftGate, "/gate/");
        rightPath.assign(L.path);
        replaceAllInPlace(rightPath, kLeftProj, kRightProj);
        replaceAllInPlace(rightPath, kLeftGate, kRightGate);
        std::string_view rightTensor;
        if (rightPath == L.path) {
          for (const auto& R : leaves)
            if (R.section == L.section && R.path == rightPath) rightTensor = R.tensor;
        } else {
          auto rit = rightLookup.find({L.section, rightPath});
          if (rit != rightLookup.end()) rightTensor = rit->second;
        }
        if (rightTensor.empty()) throw std::runtime_error(std::string(L.path) + " has no right half in the bundle");
        const auto& half = checkedDims(sh, L.tensor);
        const auto& rHalf = shapes.dims(std::string(rightTensor));
        if (rHalf != half) {
          throw std::runtime_error(std::string(L.tensor) + " and " + std::string(rightTensor) +
                                   " have mismatched shapes for fused projection");
        }
        if (half.back() < 0 || half.back() > LLONG_MAX / 2)
          throw std::runtime_error(std::string(L.tensor) + ": invalid half projection width");
        const size_t rank = half.size();
        const size_t halfOff = pushSlice(arena, half.data(), rank);
        const size_t shapeOff = pushSlice(arena, half.data(), rank);
        arena[shapeOff + rank - 1] *= 2;
        const size_t dstStrideOff = pushRowMajor(arena, shapeOff, rank);
        const size_t srcStrideOff = pushRowMajor(arena, halfOff, rank);
        const size_t pOff = parts.size();
        parts.push_back({rank, halfOff, dstStrideOff, srcStrideOff, 0, 0, L.tensor});
        parts.push_back({rank, halfOff, dstStrideOff, srcStrideOff, half.back(), 0, rightTensor});
        key.insert(0, "w/");
        const size_t cut = key.rfind('/');
        out.push_back({key, cut, shapeOff, rank, pOff, 2, false});
        continue;
      }
    }
    key.insert(0, "w/");

    const size_t ipaPos = L.path.rfind(kIpa);
    if (ipaPos != std::string_view::npos && hasIpaQPointBias) {
      ensureIpa();
      const std::string_view leaf = L.path.substr(ipaPos + kIpa.size());
      const std::string_view smPref = sectionPrefixView("structureModule", multimer);
      std::string base;
      base.reserve(2 + smPref.size() + ipaPos + kIpa.size());
      base.append("w/");
      base.append(smPref);
      base.append(L.path.substr(0, ipaPos + kIpa.size()));
      // (`dims` the view's axes; the tensor's own shape folds a point projection's last two, [3, points], into one)
      auto view = [&](std::string_view name, std::initializer_list<long long> dims, long long off, std::initializer_list<long long> srcStride) {
        std::string wkey;
        wkey.reserve(base.size() + name.size());
        wkey.append(base);
        wkey.append(name);
        const size_t cut = wkey.rfind('/');
        const size_t rank = dims.size();
        const size_t dimsOff = pushSlice(arena, dims);
        size_t shapeOff = dimsOff;
        size_t shapeRank = rank;
        if (name.find("point_projection") != std::string_view::npos) {
          shapeOff = pushSliceFromArena(arena, dimsOff, rank - 1);
          shapeRank = rank - 1;
          arena[shapeOff + shapeRank - 1] = 3 * arena[dimsOff + rank - 1];
        }
        const size_t dstStrideOff = pushRowMajor(arena, dimsOff, rank);
        const size_t srcStrideOff = pushSlice(arena, srcStride);
        const size_t pOff = parts.size();
        parts.push_back({rank, dimsOff, dstStrideOff, srcStrideOff, 0, off, L.tensor});
        out.push_back({std::move(wkey), cut, shapeOff, shapeRank, pOff, 1, false});
      };
      auto zeros = [&](std::string_view name, std::initializer_list<long long> shape) {
        std::string wkey;
        wkey.reserve(base.size() + name.size());
        wkey.append(base);
        wkey.append(name);
        const size_t cut = wkey.rfind('/');
        const size_t shapeOff = pushSlice(arena, shape);
        out.push_back({std::move(wkey), cut, shapeOff, shape.size(), 0, 0, true});
      };
      if (leaf == "kv_point_local/bias") {
        view("k_point_projection/point_projection/bias", {H, 3, Pq}, 0, {Pkv, hPkv, 1});
        view("v_point_projection/point_projection/bias", {H, 3, Pkv - Pq}, Pq, {Pkv, hPkv, 1});
      } else if (leaf == "kv_point_local/weights") {
        view("k_point_projection/point_projection/weights", {C, H, 3, Pq}, 0, {h3Pkv, Pkv, hPkv, 1});
        view("v_point_projection/point_projection/weights", {C, H, 3, Pkv - Pq}, Pq, {h3Pkv, Pkv, hPkv, 1});
      } else if (leaf == "q_point_local/bias") {
        view("q_point_projection/point_projection/bias", {H, 3, Pq}, 0, {Pq, hPq, 1});
      } else if (leaf == "q_point_local/weights") {
        view("q_point_projection/point_projection/weights", {C, H, 3, Pq}, 0, {h3Pq, Pq, hPq, 1});
      } else if (leaf == "kv_scalar/bias") {
        if (multimer) { zeros("k_scalar_projection/bias", {H, S}); zeros("v_scalar_projection/bias", {H, S}); }
        else { view("k_scalar_projection/bias", {H, S}, 0, {twoS, 1}); view("v_scalar_projection/bias", {H, S}, S, {twoS, 1}); }
      } else if (leaf == "kv_scalar/weights") {
        view("k_scalar_projection/weights", {C, H, S}, 0, {twoHS, twoS, 1});
        view("v_scalar_projection/weights", {C, H, S}, S, {twoHS, twoS, 1});
      } else if (leaf == "q_scalar/bias") {
        if (multimer) zeros("q_scalar_projection/bias", {H, S});
        else view("q_scalar_projection/bias", {H, S}, 0, {S, 1});
      } else if (leaf == "q_scalar/weights") {
        view("q_scalar_projection/weights", {C, H, S}, 0, {hS, S, 1});
      } else {
        out.push_back(makeIdentity(key, L.tensor, sh));
      }
      continue;
    }

    // the 22-class target feature's projections read its last 21 rows
    if (L.section == "embedding" && (pathView == "left_single/weights" || pathView == "right_single/weights" || pathView == "preprocess_1d/weights")
        && checkedDims(sh, L.tensor)[0] == 22) {
      FastTensor t = makeIdentity(key, L.tensor, sh);
      if (t.shapeRank < 2)
        throw std::runtime_error(std::string(L.tensor) + " has rank " + std::to_string(t.shapeRank) + "; expected at least 2");
      const long long rowStride = arena[parts[t.partOff].srcStrideOff];
      arena[t.shapeOff] = 21;
      parts[t.partOff].dimsOff = t.shapeOff;
      parts[t.partOff].off = rowStride;
      out.push_back(std::move(t));
      continue;
    }
    // a monomer's relative-position projection onto the multimer graph's 73 features (2 * 32 + 2 residue offsets,
    // same-entity, 2 * 2 + 2 chain offsets): its 65 residue-offset rows, the rest zero (alphafold3/af2/convert.py)
    if (!multimer && L.section == "embedding" && pathView == "pair_activiations/weights") {
      FastTensor t = makeIdentity(key, L.tensor, sh);
      const size_t newShapeOff = pushSliceFromArena(arena, t.shapeOff, t.shapeRank);
      arena[newShapeOff] = 73;
      t.shapeOff = newShapeOff;
      out.push_back(std::move(t));
      continue;
    }
    out.push_back(makeIdentity(key, L.tensor, sh));
  }

  // the distogram head (af2 reads it for an oracle; only the monomer's bundle carries it)
  auto dhw = shapes.shape.find("af2DistogramHalfLogitsWeights");
  if (dhw != shapes.shape.end()) {
    auto dhb = shapes.shape.find("af2DistogramHalfLogitsBias");
    out.push_back(makeIdentity("w/distogram_head/half_logits/weights", "af2DistogramHalfLogitsWeights", &dhw->second));
    out.push_back(makeIdentity("w/distogram_head/half_logits/bias", "af2DistogramHalfLogitsBias",
                               dhb == shapes.shape.end() ? nullptr : &dhb->second));
  }
  // a multimer checkpoint's own split projections (DeepMind's): no scalar biases, so zeros, as the bundle's are
  if (!hasIpaQPointBias && ipa.find("q_scalar_projection/weights") != ipa.end()) {
    std::string base;
    const std::string_view smPref = sectionPrefixView("structureModule", multimer);
    for (auto it = leaves.rbegin(); it != leaves.rend(); ++it) {
      if (it->section == "structureModule" &&
          it->path.find("invariant_point_attention/q_scalar_projection/") != std::string_view::npos) {
        const size_t rpos = it->path.rfind(kIpa);
        base.reserve(2 + smPref.size() + rpos + kIpa.size());
        base.append("w/");
        base.append(smPref);
        base.append(it->path.substr(0, rpos + kIpa.size()));
        break;
      }
    }
    const auto& d = shapes.dims(std::string(ipa.at("q_scalar_projection/weights")));            // [C, H, S]
    if (d.size() < 3)
      throw std::runtime_error("q_scalar_projection/weights has rank " + std::to_string(d.size()) + "; expected at least 3");
    for (const char* proj : {"q_scalar_projection", "k_scalar_projection", "v_scalar_projection"}) {
      std::string biasKey(proj);
      biasKey.append("/bias");
      if (ipa.find(biasKey) != ipa.end()) continue;
      std::string wkey;
      wkey.reserve(base.size() + std::strlen(proj) + 5);
      wkey.append(base);
      wkey.append(proj);
      wkey.append("/bias");
      const size_t cut = wkey.rfind('/');
      const size_t shapeOff = pushSlice(arena, {d[1], d[2]});
      out.push_back({std::move(wkey), cut, shapeOff, 2, 0, 0, true});
    }
  }

  // export_weights.py's order: by module, then parameter (sort indices to avoid moving strings)
  std::vector<size_t> order(out.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const std::string_view ma(out[a].key.data(), out[a].cut);
    const std::string_view mb(out[b].key.data(), out[b].cut);
    if (ma != mb) return ma < mb;
    const std::string_view pa(out[a].key.data() + out[a].cut + 1, out[a].key.size() - out[a].cut - 1);
    const std::string_view pb(out[b].key.data() + out[b].cut + 1, out[b].key.size() - out[b].cut - 1);
    return pa < pb;
  });

  const auto& tables = af2ResidueTableLines();
  std::vector<std::string> lines;
  lines.reserve(out.size() * 6 + tables.size() + 3);
  for (size_t idx : order) {
    const auto& t = out[idx];
    long long n = 1;
    const long long* shPtr = arena.data() + t.shapeOff;
    for (size_t k = 0; k < t.shapeRank; ++k) n = mulChecked(n, shPtr[k], t.key);
    if (t.zeros) {
      std::string line;
      line.reserve(t.key.size() + 24);
      line.append("z ");
      line.append(t.key);
      line.push_back(' ');
      appendInt(line, n);
      lines.push_back(std::move(line));
    }
    for (size_t pi = 0; pi < t.partCount; ++pi) {
      const auto& p = parts[t.partOff + pi];
      std::string line;
      line.reserve(t.key.size() + p.src.size() + 64 + p.rank * 24);
      line.append("p ");
      line.append(t.key);
      line.push_back(' ');
      appendInt(line, n);
      line.append(" v ");
      appendUint(line, static_cast<uint64_t>(p.rank));
      line.push_back(' ');
      appendJoinedSlice(line, arena.data() + p.dimsOff, p.rank);
      line.push_back(' ');
      appendInt(line, p.dst);
      line.push_back(' ');
      appendJoinedSlice(line, arena.data() + p.dstStrideOff, p.rank);
      line.push_back(' ');
      line.append(p.src);
      line.push_back(' ');
      appendInt(line, p.off);
      line.push_back(' ');
      appendJoinedSlice(line, arena.data() + p.srcStrideOff, p.rank);
      lines.push_back(std::move(line));
    }
    {
      std::string line;
      line.reserve(t.key.size() + 16);
      line.append("m ");
      line.append(t.key);
      line.append("#r ");
      appendUint(line, static_cast<uint64_t>(t.shapeRank));
      lines.push_back(std::move(line));
    }
    for (size_t k = 0; k < t.shapeRank; ++k) {
      std::string line;
      line.reserve(t.key.size() + 32);
      line.append("m ");
      line.append(t.key);
      line.push_back('#');
      appendUint(line, static_cast<uint64_t>(k));
      line.push_back(' ');
      appendInt(line, shPtr[k]);
      lines.push_back(std::move(line));
    }
  }
  // the structure module's residue tables, which a checkpoint does not carry (af2_tables.inc: two of them integer)
  for (const auto& l : tables) lines.push_back(l);
  lines.push_back(std::string("m meta/multimer ") + (multimer ? "1" : "0"));
  lines.push_back(std::string("m meta/position_scale ") + (multimer ? "20.0" : "10.0"));
  lines.push_back(std::string("m meta/opm_first ") + (multimer ? "1" : "0"));
  return lines;
}

}  // namespace af2_detail

inline std::vector<long long> rowMajor(const std::vector<long long>& shape) {
  std::vector<long long> s(shape.size(), 1);
  for (size_t k = 0; k < shape.size(); ++k)
    if (shape[k] < 0) throw std::runtime_error("negative dimension in rowMajor");
  for (int k = (int)shape.size() - 2; k >= 0; --k) s[k] = mulChecked(s[k + 1], shape[k + 1], "rowMajor");
  return s;
}

inline std::string replaceAll(std::string s, const std::string& from, const std::string& to) {
  af2_detail::replaceAllInPlace(s, from, to);
  return s;
}

// one parameter: the section of the graph its record's path falls in, its path within that section, and the record
struct Af2Leaf { std::string section, path, tensor; };

// the parameter tables' sections and the module path each starts at
inline std::map<std::string, std::string> af2SectionPrefixes(bool multimer) {
  return {{"evoformerStack", "evoformer/evoformer_iteration/"}, {"extraMsaStack", "evoformer/extra_msa_stack/"},
          {"embedding", "evoformer/"}, {"templateEmbedding", multimer ? "evoformer/" : "evoformer/template_embedding/"},
          {"templateSingle", "evoformer/"}, {"structureModule", "structure_module/"}, {"confidenceHeads", ""}};
}

// every AF2 weight line for the leaves: `shapes` the records they name
inline std::vector<std::string> af2LeafLines(const std::vector<Af2Leaf>& leaves, const Shapes& shapes, bool multimer) {
  std::vector<af2_detail::LeafView> views;
  std::vector<const std::vector<long long>*> leafShape;
  views.reserve(leaves.size());
  leafShape.reserve(leaves.size());
  for (const auto& L : leaves) {
    views.push_back({L.section, L.path, L.tensor});
    auto it = shapes.shape.find(L.tensor);
    leafShape.push_back(it == shapes.shape.end() ? nullptr : &it->second);
  }
  return af2_detail::leafViewLines(views, leafShape, shapes, multimer);
}

// every AF2 weight line for a DeepMind checkpoint as af3-any-model publishes it (alphafold2/<model>.int8.bin.zst): each
// record `alphafold/alphafold_iteration/<module>/<param>` a leaf, in the section its path starts in. A multimer's is
// told by its relative encoding (`~_relative_encoding`, which a monomer's `pair_activiations` becomes)
inline std::vector<std::string> af2BlobWeightLines(const Shapes& shapes) {
  constexpr std::string_view kRoot = "alphafold/alphafold_iteration/";
  constexpr std::string_view kG0 = "evoformer/template_embedding/";
  constexpr std::string_view kG1 = "evoformer/template_projection/";
  constexpr std::string_view kG2 = "evoformer/template_single_embedding/";
  const bool multimer = shapes.has("alphafold/alphafold_iteration/evoformer/~_relative_encoding/position_activations/weights");
  if (!multimer && !shapes.has("alphafold/alphafold_iteration/evoformer/pair_activiations/weights"))
    throw std::runtime_error("not an AlphaFold 2 checkpoint (no relative encoding)");
  struct Sec { std::string_view start, section; };
  const Sec sections[] = {      // (the longest prefix first)
      {"evoformer/evoformer_iteration/", "evoformerStack"},
      {"evoformer/extra_msa_stack/", "extraMsaStack"},
      {"evoformer/template_embedding/", multimer ? "embedding" : "templateEmbedding"},
      {"structure_module/", "structureModule"},
      {"evoformer/", "embedding"},
      {"", "confidenceHeads"},
  };
  // Single pass over shapes.shape: count the three template groups AND collect zero-copy LeafViews + shape pointers,
  // preserving exact check order (template-group error takes priority over outside-root error).
  int grpCount[3] = {0, 0, 0};
  const std::string* badOutsideRoot = nullptr;
  const std::string* badNoSection = nullptr;
  std::vector<af2_detail::LeafView> views;
  std::vector<const std::vector<long long>*> leafShape;
  views.reserve(shapes.shape.size());
  leafShape.reserve(shapes.shape.size());
  for (const auto& [name, dims] : shapes.shape) {
    if (!af2_detail::startsWith(name, kRoot)) {
      if (!badOutsideRoot) badOutsideRoot = &name;
      continue;
    }
    const std::string_view rest = std::string_view(name).substr(kRoot.size());
    if (af2_detail::startsWith(rest, kG0)) ++grpCount[0];
    else if (af2_detail::startsWith(rest, kG1)) ++grpCount[1];
    else if (af2_detail::startsWith(rest, kG2)) ++grpCount[2];
    if (badOutsideRoot || badNoSection) continue;
    for (const auto& sec : sections) {
      if (af2_detail::startsWith(rest, sec.start)) {
        const std::string_view prefix = af2_detail::sectionPrefixView(sec.section, multimer);
        if (!af2_detail::startsWith(rest, prefix)) {
          badNoSection = &name;
          break;
        }
        views.push_back({sec.section, rest.substr(prefix.size()), name});
        leafShape.push_back(&dims);
        break;
      }
    }
  }
  // a template-free model has none of the three template groups and every other model all three; some of them is a
  // damaged checkpoint, refused rather than folded with the template's torsion rows quietly dropped (af2.cu sets T = 0
  // without template_single_embedding)
  {
    const std::string_view grpNames[3] = {kG0, kG1, kG2};
    int present = 0;
    std::string missing;
    for (int i = 0; i < 3; ++i) {
      if (grpCount[i]) ++present;
      else {
        if (!missing.empty()) missing.append(", ");
        missing.append(grpNames[i]);
      }
    }
    if (present && present < 3)
      throw std::runtime_error("this AlphaFold 2 checkpoint has part of a template embedder (no " + missing + "): a "
                               "template-free model has none of it and every other model all of it");
  }
  if (badOutsideRoot) throw std::runtime_error("an AlphaFold 2 record outside " + std::string(kRoot) + ": " + *badOutsideRoot);
  if (badNoSection) throw std::runtime_error("no section for " + *badNoSection);
  return af2_detail::leafViewLines(views, leafShape, shapes, multimer);
}

}  // namespace lf::weights
