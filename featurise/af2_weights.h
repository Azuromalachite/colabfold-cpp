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
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "af3_weights.h"

#include "af2_tables.inc"   // (at namespace scope: af2ResidueTableLines)

namespace lf::weights {

struct Af2Part { std::vector<long long> dims, dstStride, srcStride; long long dst = 0; std::string src; long long off = 0; };
struct Af2Tensor { std::string module, param; std::vector<long long> shape; std::vector<Af2Part> parts; bool zeros = false; };

inline std::vector<long long> rowMajor(const std::vector<long long>& shape) {
  std::vector<long long> s(shape.size(), 1);
  for (size_t k = 0; k < shape.size(); ++k)
    if (shape[k] < 0) throw std::runtime_error("negative dimension in rowMajor");
  for (int k = (int)shape.size() - 2; k >= 0; --k) s[k] = mulChecked(s[k + 1], shape[k + 1], "rowMajor");
  return s;
}

inline std::string replaceAll(std::string s, const std::string& from, const std::string& to) {
  for (size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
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
  std::vector<Af2Tensor> out;
  using Leaf = Af2Leaf;
  const std::map<std::string, std::string> PREFIX = af2SectionPrefixes(multimer);
  auto identity = [&](const std::string& key, const std::string& src) {
    Af2Tensor t;
    size_t cut = key.rfind('/');
    t.module = key.substr(0, cut); t.param = key.substr(cut + 1);
    t.shape = shapes.dims(src);
    Af2Part p;
    p.dims = t.shape; p.dstStride = rowMajor(t.shape); p.srcStride = p.dstStride; p.src = src;
    for (size_t k = 0; k < p.dims.size(); ++k) if (p.dims[k] == 1) p.srcStride[k] = 0;    // (make_map.py: a unit axis steps nowhere)
    t.parts.push_back(p);
    return t;
  };
  // the structure module's invariant point attention, split and reshaped (read off its shapes)
  std::map<std::string, std::string> ipa;          // leaf name -> bundle tensor
  for (auto& L : leaves)
    if (L.section == "structureModule" && L.path.find("invariant_point_attention/") != std::string::npos) ipa[L.path.substr(L.path.rfind("invariant_point_attention/") + 26)] = L.tensor;
  // ALL of a section absent is a template-free model; SOME of it absent is a broken bundle - refused, as the page's
  // DeltaTensorStore refuses it, rather than folded with a stage missing a tensor
  std::map<std::string, std::pair<int, int>> presence;     // section -> (present, absent)
  for (auto& L : leaves) (shapes.has(L.tensor) ? presence[L.section].first : presence[L.section].second)++;
  for (auto& [section, n] : presence)
    if (n.first && n.second)
      throw std::runtime_error(section + " is only partly in this bundle (" + std::to_string(n.second) + " of " +
                               std::to_string(n.first + n.second) + " tensors absent)");
  for (auto& L : leaves) {
    if (!shapes.has(L.tensor)) continue;            // (a delta model's absent tensors: a template-free model's template embedder)
    std::string path = L.path;
    if (L.section == "confidenceHeads") {
      path = replaceAll(replaceAll(path, "predictedLddt/", "predicted_lddt_head/"), "predictedAlignedError/", "predicted_aligned_error_head/");
    }
    std::string key = PREFIX.at(L.section) + path;
    if (key.find("triangle_multiplication_") != std::string::npos) {     // (the triangle multiplications' own names)
      key = replaceAll(key, "/layer_norm_input/", "/left_norm_input/");
      key = replaceAll(key, "/center_layer_norm/", "/center_norm/");
    }
    if (L.section == "embedding") key = replaceAll(key, "evoformer/pair_activiations/", "evoformer/~_relative_encoding/position_activations/");
    key = replaceAll(key, "/affine_update/", "/quat_rigid/rigid/");
    // the triangle multiplications' fused projection and gate: left half, then right
    bool left = key.find("/left_projection/") != std::string::npos || key.find("/left_gate/") != std::string::npos;
    bool right = key.find("/right_projection/") != std::string::npos || key.find("/right_gate/") != std::string::npos;
    if (right && key.find("triangle_multiplication_") != std::string::npos) continue;     // (placed with its left half)
    if (left && key.find("triangle_multiplication_") != std::string::npos) {
      std::string fused = replaceAll(replaceAll(key, "/left_projection/", "/projection/"), "/left_gate/", "/gate/");
      std::string rightPath = replaceAll(replaceAll(L.path, "/left_projection/", "/right_projection/"), "/left_gate/", "/right_gate/");
      std::string rightTensor;
      for (auto& R : leaves) if (R.section == L.section && R.path == rightPath) rightTensor = R.tensor;
      if (rightTensor.empty()) throw std::runtime_error(L.path + " has no right half in the bundle");
      Af2Tensor t;
      size_t cut = fused.rfind('/');
      t.module = "w/" + fused.substr(0, cut); t.param = fused.substr(cut + 1);
      auto half = shapes.dims(L.tensor);
      if (half.back() < 0 || half.back() > LLONG_MAX / 2)
        throw std::runtime_error(L.tensor + ": invalid half projection width");
      t.shape = half; t.shape.back() *= 2;
      for (int side = 0; side < 2; ++side) {
        Af2Part p;
        p.dims = half; p.dstStride = rowMajor(t.shape); p.srcStride = rowMajor(half); p.dst = side ? half.back() : 0;
        p.src = side ? rightTensor : L.tensor;
        t.parts.push_back(p);
      }
      out.push_back(t);
      continue;
    }
    if (L.path.find("invariant_point_attention/") != std::string::npos && ipa.count("q_point_local/bias")) {
      std::string leaf = L.path.substr(L.path.rfind("invariant_point_attention/") + 26);
      std::string base = PREFIX.at("structureModule") + L.path.substr(0, L.path.rfind("invariant_point_attention/") + 26);
      for (const char* req : {"trainable_point_weights", "kv_point_local/bias", "q_scalar/bias", "q_scalar/weights"}) {
        if (!ipa.count(req)) throw std::runtime_error(std::string("missing IPA tensor: ") + req);
      }
      long long H = shapes.dims(ipa.at("trainable_point_weights"))[0];
      if (H <= 0 || H > LLONG_MAX / 3) throw std::runtime_error("invalid IPA head count H=" + std::to_string(H));
      long long qPointSize = shapes.size(ipa.at("q_point_local/bias"));
      long long kvPointSize = shapes.size(ipa.at("kv_point_local/bias"));
      long long qScalarSize = shapes.size(ipa.at("q_scalar/bias"));
      long long Pq = qPointSize / (3 * H), Pkv = kvPointSize / (3 * H);
      long long S = qScalarSize / H, C = shapes.dims(ipa.at("q_scalar/weights"))[0];
      if (Pq < 0 || Pkv < Pq || S < 0 || C < 0)
        throw std::runtime_error("invalid IPA tensor dimensions");
      // (`dims` the view's axes; the tensor's own shape folds a point projection's last two, [3, points], into one)
      auto view = [&](const std::string& name, std::vector<long long> dims, long long off, std::vector<long long> srcStride) {
        Af2Tensor t;
        std::string k = "w/" + base + name;
        size_t cut = k.rfind('/');
        t.module = k.substr(0, cut); t.param = k.substr(cut + 1); t.shape = dims;
        if (name.find("point_projection") != std::string::npos) { t.shape.pop_back(); t.shape.back() = 3 * dims.back(); }
        Af2Part p; p.dims = dims; p.dstStride = rowMajor(dims); p.src = L.tensor; p.off = off; p.srcStride = srcStride;
        t.parts.push_back(p);
        out.push_back(t);
      };
      auto zeros = [&](const std::string& name, std::vector<long long> shape) {
        Af2Tensor t;
        std::string k = "w/" + base + name;
        size_t cut = k.rfind('/');
        t.module = k.substr(0, cut); t.param = k.substr(cut + 1); t.shape = shape; t.zeros = true;
        out.push_back(t);
      };
      long long hPkv = mulChecked(H, Pkv, "IPA"), hPq = mulChecked(H, Pq, "IPA");
      long long h3Pkv = mulChecked(3, hPkv, "IPA"), h3Pq = mulChecked(3, hPq, "IPA");
      long long hS = mulChecked(H, S, "IPA"), twoS = mulChecked(2, S, "IPA"), twoHS = mulChecked(2, hS, "IPA");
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
        out.push_back(identity("w/" + key, L.tensor));
      }
      continue;
    }
    // the 22-class target feature's projections read its last 21 rows
    if (L.section == "embedding" && (path == "left_single/weights" || path == "right_single/weights" || path == "preprocess_1d/weights")
        && shapes.dims(L.tensor)[0] == 22) {
      Af2Tensor t = identity("w/" + key, L.tensor);
      if (t.shape.size() < 2)
        throw std::runtime_error(L.tensor + " has rank " + std::to_string(t.shape.size()) + "; expected at least 2");
      long long width = t.shape[1];
      t.shape[0] = 21;
      t.parts[0].dims = t.shape; t.parts[0].off = width;
      out.push_back(t);
      continue;
    }
    // a monomer's relative-position projection onto the multimer graph's 73 features (2 * 32 + 2 residue offsets,
    // same-entity, 2 * 2 + 2 chain offsets): its 65 residue-offset rows, the rest zero (alphafold3/af2/convert.py)
    if (!multimer && L.section == "embedding" && path == "pair_activiations/weights") {
      Af2Tensor t = identity("w/" + key, L.tensor);
      t.shape[0] = 73;
      out.push_back(t);
      continue;
    }
    out.push_back(identity("w/" + key, L.tensor));
  }
  // the distogram head (af2 reads it for an oracle; only the monomer's bundle carries it)
  if (shapes.has("af2DistogramHalfLogitsWeights")) {
    out.push_back(identity("w/distogram_head/half_logits/weights", "af2DistogramHalfLogitsWeights"));
    out.push_back(identity("w/distogram_head/half_logits/bias", "af2DistogramHalfLogitsBias"));
  }
  // a multimer checkpoint's own split projections (DeepMind's): no scalar biases, so zeros, as the bundle's are
  if (!ipa.count("q_point_local/bias") && ipa.count("q_scalar_projection/weights")) {
    std::string base;
    for (auto& L : leaves)
      if (L.section == "structureModule" && L.path.find("invariant_point_attention/q_scalar_projection/") != std::string::npos)
        base = "w/" + PREFIX.at("structureModule") + L.path.substr(0, L.path.rfind("invariant_point_attention/") + 26);
    auto d = shapes.dims(ipa.at("q_scalar_projection/weights"));            // [C, H, S]
    if (d.size() < 3)
      throw std::runtime_error("q_scalar_projection/weights has rank " + std::to_string(d.size()) + "; expected at least 3");
    for (const char* proj : {"q_scalar_projection", "k_scalar_projection", "v_scalar_projection"}) {
      if (ipa.count(std::string(proj) + "/bias")) continue;
      Af2Tensor t;
      t.module = base + proj; t.param = "bias"; t.shape = {d[1], d[2]}; t.zeros = true;
      out.push_back(t);
    }
  }
  // export_weights.py's order: by module, then parameter
  std::stable_sort(out.begin(), out.end(), [](const Af2Tensor& a, const Af2Tensor& b) {
    return std::tie(a.module, a.param) < std::tie(b.module, b.param);
  });
  std::vector<std::string> lines;
  auto join = [](const std::vector<long long>& v) { std::string s; for (size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]); return s; };
  for (auto& t : out) {
    std::string key = t.module + "/" + t.param;
    long long n = 1;
    for (long long d : t.shape) n = mulChecked(n, d, key);
    if (t.zeros) lines.push_back("z " + key + " " + std::to_string(n));
    for (auto& p : t.parts)
      lines.push_back("p " + key + " " + std::to_string(n) + " v " + std::to_string(p.dims.size()) + " " + join(p.dims) + " " + std::to_string(p.dst) + " "
                      + join(p.dstStride) + " " + p.src + " " + std::to_string(p.off) + " " + join(p.srcStride));
    lines.push_back("m " + key + "#r " + std::to_string(t.shape.size()));
    for (size_t k = 0; k < t.shape.size(); ++k) lines.push_back("m " + key + "#" + std::to_string(k) + " " + std::to_string(t.shape[k]));
  }
  // the structure module's residue tables, which a checkpoint does not carry (af2_tables.inc: two of them integer)
  for (auto& l : af2ResidueTableLines()) lines.push_back(l);
  lines.push_back(std::string("m meta/multimer ") + (multimer ? "1" : "0"));
  lines.push_back(std::string("m meta/position_scale ") + (multimer ? "20.0" : "10.0"));
  lines.push_back(std::string("m meta/opm_first ") + (multimer ? "1" : "0"));
  return lines;
}

// every AF2 weight line for a DeepMind checkpoint as af3-any-model publishes it (alphafold2/<model>.int8.bin.zst): each
// record `alphafold/alphafold_iteration/<module>/<param>` a leaf, in the section its path starts in. A multimer's is
// told by its relative encoding (`~_relative_encoding`, which a monomer's `pair_activiations` becomes)
inline std::vector<std::string> af2BlobWeightLines(const Shapes& shapes) {
  const std::string root = "alphafold/alphafold_iteration/";
  bool multimer = shapes.has(root + "evoformer/~_relative_encoding/position_activations/weights");
  if (!multimer && !shapes.has(root + "evoformer/pair_activiations/weights"))
    throw std::runtime_error("not an AlphaFold 2 checkpoint (no relative encoding)");
  const std::vector<std::pair<std::string, std::string>> sections = {      // (the longest prefix first)
      {"evoformer/evoformer_iteration/", "evoformerStack"}, {"evoformer/extra_msa_stack/", "extraMsaStack"},
      {"evoformer/template_embedding/", multimer ? "embedding" : "templateEmbedding"}, {"structure_module/", "structureModule"},
      {"evoformer/", "embedding"}, {"", "confidenceHeads"}};
  // a template-free model has none of the three template groups and every other model all three; some of them is a
  // damaged checkpoint, refused rather than folded with the template's torsion rows quietly dropped (af2.cu sets T = 0
  // without template_single_embedding)
  {
    std::map<std::string, int> groups;
    for (const char* g : {"evoformer/template_embedding/", "evoformer/template_single_embedding/", "evoformer/template_projection/"}) {
      groups[g] = 0;
      for (auto& kv : shapes.shape) if (!kv.first.compare(0, root.size() + strlen(g), root + g)) ++groups[g];
    }
    int present = 0; std::string missing;
    for (auto& [g, n] : groups) { if (n) ++present; else missing += (missing.empty() ? "" : ", ") + g; }
    if (present && present < 3)
      throw std::runtime_error("this AlphaFold 2 checkpoint has part of a template embedder (no " + missing + "): a "
                               "template-free model has none of it and every other model all of it");
  }
  const auto PREFIX = af2SectionPrefixes(multimer);
  std::vector<Af2Leaf> leaves;
  for (auto& [name, dims] : shapes.shape) {
    if (name.compare(0, root.size(), root)) throw std::runtime_error("an AlphaFold 2 record outside " + root + ": " + name);
    std::string rest = name.substr(root.size());
    for (auto& [start, section] : sections)
      if (!rest.compare(0, start.size(), start)) {
        const std::string& prefix = PREFIX.at(section);
        if (rest.compare(0, prefix.size(), prefix)) throw std::runtime_error("no section for " + name);
        leaves.push_back({section, rest.substr(prefix.size()), name});
        break;
      }
  }
  return af2LeafLines(leaves, shapes, multimer);
}

}  // namespace lf::weights
