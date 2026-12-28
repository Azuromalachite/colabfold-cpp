// The AF3-lineage weights as af3 reads them, worked out from the bundle itself: shared/af3/weights/weights.js
// and diffusion-weights.js (trunkWeights, diffusionWeights, confidenceWeights, targetFeatureWeights, atomReference,
// OpenDDE's expander, refiner and confidence head), walked in the order af3/export-model.mjs walks their
// objects - so each native tensor gets the bundle tensor (or the slice of a stacked one) the page's loader reads
// for it, the zeros and ones the loader makes, the per-block LayerNorm scales it folds into their projections,
// every width it reads off a shape, and the family's dialect (dialect.h: dialects.inc and variants.h).
//
// 🔴 THIS REPLACED af3/maps/*.map, which were these lines written to a file by cuda/make_map.mjs from a
// float32 export - Node at every re-export, and a file per model to keep in step. The lines are the same format
// (common.cuh's loadBundle reads them): `m <name> <value>`, `b <name> <bundle tensor> <first element> <length>`,
// `z <name> <length>`, `p <name> <length> o|x ...` (ones; a scale folded into a projection) and `c <name> <values>`.
// Only names and shapes are read here, from an af3-any-model blob (LocalFold bundles are no longer read: weights_dir.h).
#pragma once
#include <climits>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "jsnum.h"
#include "tables.h"

namespace lf::weights {

inline long long mulChecked(long long a, long long b, const std::string& ctx) {
  if (a < 0 || b < 0) throw std::runtime_error("negative dimension in " + ctx);
  if (a > 0 && b > LLONG_MAX / a) throw std::runtime_error("shape size overflow in " + ctx);
  return a * b;
}

// a family's (or a variant's) conventions, read by name (dialect.h dialectRows: dialects.inc and variants.h)
struct Dialect {
  const DialectRow* t = nullptr;
  std::string value(const std::string& key) const { return t->value(key); }   // "" when undefined
  bool is(const std::string& key) const { return value(key) == "true"; }   // dialect.key === true
  bool defined(const std::string& key) const { std::string v = value(key); return !v.empty() && v != "null"; }
};
inline Dialect dialectNamed(const std::string& model) { return Dialect{&dialectRow(model)}; }

// a bundle's tensors: name -> shape
struct Shapes {
  std::map<std::string, std::vector<long long>> shape;
  bool has(const std::string& n) const { return shape.count(n) > 0; }
  const std::vector<long long>& dims(const std::string& n) const {
    auto it = shape.find(n);
    if (it == shape.end() || it->second.empty()) throw std::runtime_error("no shape for " + n + "; a width cannot be derived from it");
    return it->second;
  }
  long long dim(const std::string& n, size_t axis) const {
    const auto& d = dims(n);
    if (axis >= d.size())
      throw std::runtime_error(n + " has rank " + std::to_string(d.size()) + "; cannot read axis " + std::to_string(axis));
    return d[axis];
  }
  long long size(const std::string& n) const {           // (a scalar's shape is empty: one element)
    auto it = shape.find(n);
    if (it == shape.end()) throw std::runtime_error("this bundle has no " + n);
    long long s = 1;
    for (long long d : it->second) s = mulChecked(s, d, n);
    return s;
  }
  // a matrix with two rows (or, for OpenDDE's role embedding, two columns) appended from a second record: the DNA
  // unknown's, which a 449-wide target_feat reads (withDnRows). Its shape here is the joined one; `whole` writes it
  // as two views into one tensor.
  struct Appended { std::string dn; long long rows, cols; bool columns; };
  std::map<std::string, Appended> appended;
};

// the lines, in the walk's order
struct Walk {
  const Shapes& S;
  std::vector<std::string> lines;
  explicit Walk(const Shapes& s) : S(s) {}
  void num(const std::string& p, double v) { lines.push_back("m " + p + " " + jsNumber(v)); }
  void flag(const std::string& p, bool v) { lines.push_back("m " + p + (v ? " 1" : " 0")); }
  void whole(const std::string& p, const std::string& src) {        // store.tensor(src)
    auto joined = S.appended.find(src);
    if (joined != S.appended.end()) { appendedWhole(p, src, joined->second); return; }
    lines.push_back("b " + p + " " + src + " 0 " + std::to_string(S.size(src)));
  }
  // [rows, cols] and the appended record ([2, cols] under the rows, or [rows, 2] beside the columns), as two `p v`
  // views of one tensor
  void appendedWhole(const std::string& p, const std::string& src, const Shapes::Appended& a) {
    const long long R = a.rows, C = a.cols, n = a.columns ? R * (C + 2) : (R + 2) * C;
    auto view = [&](long long r, long long c, long long dst, long long dstRow, const std::string& from, long long fromRow) {
      lines.push_back("p " + p + " " + std::to_string(n) + " v 2 " + std::to_string(r) + " " + std::to_string(c) + " " + std::to_string(dst)
                      + " " + std::to_string(dstRow) + " 1 " + from + " 0 " + std::to_string(fromRow) + " 1");
    };
    if (a.columns) { view(R, C, 0, C + 2, src, C); view(R, 2, C, C + 2, a.dn, 2); }
    else { view(R, C, 0, C, src, C); view(2, C, R * C, C, a.dn, C); }
  }
  void stacked(const std::string& p, const std::string& src, long long index, int dims = 1) {   // stacked(store, src, index)
    const auto& shape = S.dims(src);
    if (dims < 1 || shape.size() < (size_t)dims)
      throw std::runtime_error(src + " has rank " + std::to_string(shape.size()) + "; expected at least " + std::to_string(dims));
    if (index < 0) throw std::runtime_error(src + ": negative block index " + std::to_string(index));
    long long count = dims == 2 ? mulChecked(shape[0], shape[1], src) : shape[0];
    if (index >= count) throw std::runtime_error(src + " has " + std::to_string(count) + " blocks; asked for " + std::to_string(index));
    long long stride = 1;
    for (size_t k = (size_t)dims; k < shape.size(); ++k) stride = mulChecked(stride, shape[k], src);
    long long off = mulChecked(index, stride, src);
    lines.push_back("b " + p + " " + src + " " + std::to_string(off) + " " + std::to_string(stride));
  }
  void stackedIfPresent(const std::string& p, const std::string& src, long long index, int dims = 1) {
    if (S.has(src)) stacked(p, src, index, dims);
  }
  void wholeIfPresent(const std::string& p, const std::string& src) { if (S.has(src)) whole(p, src); }
  void zeros(const std::string& p, long long n) { lines.push_back("z " + p + " " + std::to_string(n)); }
  void ones(const std::string& p, long long n) { lines.push_back("p " + p + " " + std::to_string(n) + " o 1 " + std::to_string(n) + " 0 1"); }
  // a per-block LayerNorm scale folded into its projection, one block's [C, H]: proj[c, h] * scale[c]
  void fold2(const std::string& p, long long C, long long H, const std::string& scale, long long sOff, const std::string& proj, long long pOff) {
    lines.push_back("p " + p + " " + std::to_string(C * H) + " x 2 " + std::to_string(C) + " " + std::to_string(H) + " 0 " + std::to_string(H)
                    + " 1 " + scale + " " + std::to_string(sOff) + " 1 0 " + proj + " " + std::to_string(pOff) + " " + std::to_string(H) + " 1");
  }
  // ...and B blocks of it packed [C, B, H]
  void fold3(const std::string& p, long long C, long long B, long long H, const std::string& scale, long long sOff, const std::string& proj,
             long long pOff) {
    lines.push_back("p " + p + " " + std::to_string(C * B * H) + " x 3 " + std::to_string(C) + " " + std::to_string(B) + " " + std::to_string(H)
                    + " 0 " + std::to_string(B * H) + " " + std::to_string(H) + " 1 " + scale + " " + std::to_string(sOff) + " 1 "
                    + std::to_string(C) + " 0 " + proj + " " + std::to_string(pOff) + " " + std::to_string(H) + " " + std::to_string(C * H) + " 1");
  }
  void raw(const std::string& line) { lines.push_back(line); }
};

const std::string EVO = "diffuser/evoformer";
const std::string MSA_STACK = EVO + "/__layer_stack_no_per_layer/msa_stack";
const std::string PAIRFORMER = EVO + "/__layer_stack_no_per_layer_1/trunk_pairformer";
// Mol-1's split trunk (af3-any-model's mol1 graph): eight PairMixer blocks - pairformer blocks with no triangle
// attention, at the full pair width - take haiku's second layer stack, and the narrower pairformer the third
const std::string PAIRMIXER = EVO + "/__layer_stack_no_per_layer_1/trunk_pairmixer";
const std::string PAIRFORMER_AFTER_MIXER = EVO + "/__layer_stack_no_per_layer_2/trunk_pairformer";
const std::string TEMPLATE = EVO + "/template_embedding";
const std::string TEMPLATE_SINGLE = TEMPLATE + "/single_template_embedding";
const std::string CONFIDENCE = "diffuser/confidence_head";
const std::string CONFIDENCE_STACK = CONFIDENCE + "/__layer_stack_no_per_layer/confidence_pairformer";
const std::string TEMPLATE_STACK = TEMPLATE_SINGLE + "/__layer_stack_no_per_layer/template_embedding_iteration";
const std::string TEMPLATE_FUSED_STACK = TEMPLATE + "/__layer_stack_no_per_layer/tmpl_pairformer";
const std::string HEAD = "diffuser/~/diffusion_head";
const std::string ENCODER = HEAD + "/diffusion_atom_transformer_encoder";
const std::string DECODER = HEAD + "/diffusion_atom_transformer_decoder";
const std::string TX = HEAD + "/transformer";
const std::string STRUCTURAL_EXPANDER = "diffuser/structural_token_expander";
const std::string STRUCTURAL_REFINER = "diffuser/structural_token_refiner/trunk_pairformer";
const std::string OPENDDE_CONFIDENCE_STACK = CONFIDENCE + "/pairformer_stack/trunk_pairformer";

// stock AlphaFold 3's Fourier noise embedding: a constant of its source, frozen from a fixed seed, which DeepMind's
// af3.bin.zst does not carry - as the 9 significant digits that round-trip each float32 (cuda/make_map.mjs wrote it so)
#include "af3_fourier.inc"

// ---------------------------------------------------------------- weights.js
inline void pairTrack(Walk& w, const std::string& p, const std::string& root, long long index) {
  auto at = [&](const std::string& path, const std::string& leaf) { w.stacked(p + path, root + "/" + leaf, index); };
  for (std::string direction : {"outgoing", "incoming"}) {
    std::string t = std::string(".triangleMultiplication") + (direction == "outgoing" ? "Outgoing" : "Incoming") + ".";
    std::string s = "triangle_multiplication_" + direction + "/";
    at(t + "leftNormInputScale", s + "left_norm_input/scale");
    at(t + "leftNormInputOffset", s + "left_norm_input/offset");
    at(t + "projection", s + "projection/weights");
    at(t + "gate", s + "gate/weights");
    at(t + "centerNormScale", s + "center_norm/scale");
    at(t + "centerNormOffset", s + "center_norm/offset");
    at(t + "outputProjection", s + "output_projection/weights");
    at(t + "gatingLinear", s + "gating_linear/weights");
    // helixfold3 (colabfold-jax TRIMUL_BIAS): every projection of its triangle multiplications carries a bias
    if (w.S.has(root + "/" + s + "projection/bias")) {
      at(t + "projectionBias", s + "projection/bias"); at(t + "gateBias", s + "gate/bias");
      at(t + "outputProjectionBias", s + "output_projection/bias"); at(t + "gatingLinearBias", s + "gating_linear/bias");
    }
  }
  // (a PairMixer block has no triangle attention: no pairAttention weights, and the block runs without it)
  const bool attention = w.S.has(root + "/pair_attention1/q_projection/weights");
  const auto q = attention ? w.S.dims(root + "/pair_attention1/q_projection/weights") : std::vector<long long>{};
  if (attention && q.size() < 3) throw std::runtime_error(root + "/pair_attention1/q_projection/weights has rank < 3");
  for (std::string which : {"1", "2"}) {
    if (!attention) break;
    long long gridHeads = q[1], gridDimension = q[2];
    std::string g = ".pairAttention" + which + ".", s = "pair_attention" + which + "/";
    w.num(p + g + "heads", gridHeads);
    w.num(p + g + "dimension", gridDimension);
    at(g + "actNormScale", s + "act_norm/scale");
    at(g + "actNormOffset", s + "act_norm/offset");
    at(g + "pairBiasProjection", s + "pair_bias_projection/weights");
    at(g + "qProjection", s + "q_projection/weights");
    at(g + "kProjection", s + "k_projection/weights");
    at(g + "vProjection", s + "v_projection/weights");
    at(g + "gatingQuery", s + "gating_query/weights");
    at(g + "outputProjection", s + "output_projection/weights");
    if (w.S.has(root + "/" + s + "gating_query/bias")) at(g + "gatingQueryBias", s + "gating_query/bias");
    if (w.S.has(root + "/" + s + "output_projection/bias")) at(g + "outputProjectionBias", s + "output_projection/bias");
    if (w.S.has(root + "/" + s + "output_projection_transposed/weights")) at(g + "outputProjectionTransposed", s + "output_projection_transposed/weights");
  }
  at(".pairTransition.inputLayerNormScale", "pair_transition/input_layer_norm/scale");
  at(".pairTransition.inputLayerNormOffset", "pair_transition/input_layer_norm/offset");
  at(".pairTransition.transition1", "pair_transition/transition1/weights");
  at(".pairTransition.transition2", "pair_transition/transition2/weights");
}

inline void embedderWeights(Walk& w, const std::string& p) {
  auto T = [&](const std::string& path, const std::string& name) { w.whole(p + path, EVO + "/" + name); };
  const auto& rel = w.S.dims(EVO + "/~_relative_encoding/position_activations/weights");
  const auto& single = w.S.dims(EVO + "/single_activations/weights");
  const auto& tf = w.S.dims(EVO + "/extra_msa_target_feat/weights");
  if (rel.size() < 2 || single.size() < 2 || tf.size() < 2)
    throw std::runtime_error("embedder weight has rank < 2");
  w.num(p + ".pairChannels", rel[1]); w.num(p + ".singleChannels", single[1]); w.num(p + ".msaChannels", tf[1]);
  w.num(p + ".targetFeatWidth", tf[0]); w.num(p + ".relativeWidth", rel[0]);
  T(".leftSingle", "left_single/weights"); T(".rightSingle", "right_single/weights");
  T(".prevEmbeddingNormScale", "prev_embedding_layer_norm/scale"); T(".prevEmbeddingNormOffset", "prev_embedding_layer_norm/offset");
  T(".prevEmbedding", "prev_embedding/weights"); T(".positionActivations", "~_relative_encoding/position_activations/weights");
  if (w.S.has(EVO + "/bond_embedding/weights")) T(".bondEmbedding", "bond_embedding/weights");
  if (w.S.has(EVO + "/~_relative_encoding/position_activations/bias")) {
    T(".positionActivationsBias", "~_relative_encoding/position_activations/bias");
    T(".msaActivationsBias", "msa_activations/bias");
  }
  // chai1's blob revision 3: RelativeChain/RelativeEntity rows and the trunk half of the declared-bond projection
  w.wholeIfPresent(p + ".chaiChainEntity", EVO + "/chai1_chain_entity");
  // helico: its three-state contact table (3, C_z), added into z_init: 0 unknown, 1 no contact, 2 contact
  w.wholeIfPresent(p + ".helicoContact", "contact_conditioning/weights");
  w.wholeIfPresent(p + ".chaiBondTrunk", EVO + "/chai1_bond_trunk/weights");
  // ...and the trunk half of its restraint columns (af3-any-model's converter; the blob after 409646df): a job's pocket
  // and contact constraints read through it as a table (constraints.h chai1RestraintTable)
  w.wholeIfPresent(p + ".chaiRestraintTrunk", EVO + "/chai1_restraint_trunk/weights");
  w.wholeIfPresent(p + ".boltz2DnMsa", EVO + "/boltz2_dn_msa");     // boltz2's DN row (af3-any-model's converter)
  // ...and helixfold3's, the same row by another name (colabfold-jax HF3_DN_CLASS: added where a DNA column reads 30)
  w.wholeIfPresent(p + ".boltz2DnMsa", EVO + "/hf3_dn_msa");
  if (w.S.has(EVO + "/token_bonds_type_embed/weights")) {
    T(".tokenBondsTypeEmbed", "token_bonds_type_embed/weights");
    T(".contactEncodingUnspecified", "contact_encoding_unspecified");
    T(".contactEncodingUnselected", "contact_encoding_unselected");
    // ...and the encoder a pocket or contact constraint runs through (constraints.h boltz2ContactTable)
    T(".contactFourierWeights", "contact_fourier/weights"); T(".contactFourierBias", "contact_fourier/bias");
    T(".contactEncoderWeights", "contact_encoder/weights"); T(".contactEncoderBias", "contact_encoder/bias");
  }
  T(".msaActivations", "msa_activations/weights"); T(".extraMsaTargetFeat", "extra_msa_target_feat/weights");
  T(".singleActivations", "single_activations/weights");
  T(".prevSingleEmbeddingNormScale", "prev_single_embedding_layer_norm/scale");
  T(".prevSingleEmbeddingNormOffset", "prev_single_embedding_layer_norm/offset");
  T(".prevSingleEmbedding", "prev_single_embedding/weights");
}

inline void templateWeights(Walk& w, const std::string& p, const Dialect& d) {
  bool hasFused = w.S.has(TEMPLATE + "/a_proj/weights");
  // nucleo1 has no protein template stack. Its optional RNA weights are read separately.
  if (const bool has = hasFused || w.S.has(TEMPLATE_SINGLE + "/query_embedding_norm/scale"); d.is("noTemplateEmbedder") || !has) {
    if (d.is("noTemplateEmbedder") == has)
      throw std::runtime_error(std::string("this bundle ") + (has ? "carries" : "does not carry") + " a template embedder and its dialect says otherwise");
    return;
  }
  bool fused = d.defined("fusedTemplateEmbedder") ? d.is("fusedTemplateEmbedder") : hasFused;
  if (d.defined("fusedTemplateEmbedder") && hasFused != fused)
    throw std::runtime_error(std::string("this bundle ") + (hasFused ? "carries" : "does not carry") + " template a_proj and its dialect says otherwise");
  auto T = [&](const std::string& path, const std::string& name) { w.whole(p + path, name); };
  if (fused) {
    w.flag(p + ".fused", true);
    w.num(p + ".queryChannels", w.S.dims(TEMPLATE + "/z_norm/scale")[0]);
    w.num(p + ".featureWidth", w.S.dims(TEMPLATE + "/a_proj/weights")[0]);
    w.num(p + ".channels", w.S.dims(TEMPLATE + "/v_norm/scale")[0]);
    for (int b = 0; b < 2; ++b) pairTrack(w, p + ".blocks." + std::to_string(b), TEMPLATE_FUSED_STACK, b);
    T(".queryEmbeddingNormScale", TEMPLATE + "/z_norm/scale"); T(".queryEmbeddingNormOffset", TEMPLATE + "/z_norm/offset");
    T(".zProjection", TEMPLATE + "/z_proj/weights"); T(".aProjection", TEMPLATE + "/a_proj/weights");
    T(".outputLayerNormScale", TEMPLATE + "/v_norm/scale"); T(".outputLayerNormOffset", TEMPLATE + "/v_norm/offset");
    T(".outputLinear", TEMPLATE + "/u_proj/weights");
    return;
  }
  w.flag(p + ".fused", false);
  w.num(p + ".queryChannels", w.S.dims(TEMPLATE_SINGLE + "/query_embedding_norm/scale")[0]);
  w.num(p + ".channels", w.S.dims(TEMPLATE_SINGLE + "/output_layer_norm/scale")[0]);
  for (int b = 0; b < 2; ++b) pairTrack(w, p + ".blocks." + std::to_string(b), TEMPLATE_STACK, b);
  T(".queryEmbeddingNormScale", TEMPLATE_SINGLE + "/query_embedding_norm/scale");
  T(".queryEmbeddingNormOffset", TEMPLATE_SINGLE + "/query_embedding_norm/offset");
  for (int k : {8, 2, 3, 0, 1, 4, 5, 6, 7})
    T(".templatePairEmbedding" + std::to_string(k), TEMPLATE_SINGLE + "/template_pair_embedding_" + std::to_string(k) + "/weights");
  T(".outputLayerNormScale", TEMPLATE_SINGLE + "/output_layer_norm/scale");
  T(".outputLayerNormOffset", TEMPLATE_SINGLE + "/output_layer_norm/offset");
  T(".outputLinear", TEMPLATE + "/output_linear/weights");
  if (w.S.has(TEMPLATE_SINGLE + "/template_feature_bias")) T(".templateFeatureBias", TEMPLATE_SINGLE + "/template_feature_bias");
}

inline void msaBlockWeights(Walk& w, const std::string& p, long long index) {
  auto at = [&](const std::string& path, const std::string& leaf) { w.stacked(p + path, MSA_STACK + "/" + leaf, index); };
  auto has = [&](const std::string& leaf) { return w.S.has(MSA_STACK + "/" + leaf); };
  const auto& v = w.S.dims(MSA_STACK + "/msa_attention1/v_projection/weights");
  if (v.size() < 4) throw std::runtime_error(MSA_STACK + "/msa_attention1/v_projection/weights has rank < 4");
  long long outerChannels = w.S.dim(MSA_STACK + "/outer_product_mean/left_projection/weights", 2);
  w.num(p + ".pairChannels", w.S.dim(MSA_STACK + "/msa_attention1/pair_logits/weights", 1));
  w.num(p + ".msaChannels", v[1]);
  pairTrack(w, p, MSA_STACK, index);
  std::string o = ".outerProductMean.";
  w.num(p + o + "outerChannels", outerChannels);
  at(o + "layerNormInputScale", "outer_product_mean/layer_norm_input/scale");
  at(o + "layerNormInputOffset", "outer_product_mean/layer_norm_input/offset");
  at(o + "leftProjection", "outer_product_mean/left_projection/weights");
  at(o + "rightProjection", "outer_product_mean/right_projection/weights");
  if (has("outer_product_mean/left_projection/bias")) at(o + "leftProjectionBias", "outer_product_mean/left_projection/bias");
  if (has("outer_product_mean/right_projection/bias")) at(o + "rightProjectionBias", "outer_product_mean/right_projection/bias");
  at(o + "outputW", "outer_product_mean/output_w");
  at(o + "outputB", "outer_product_mean/output_b");
  if (has("outer_product_mean/product_norm/scale")) {
    at(o + "productNormScale", "outer_product_mean/product_norm/scale");
    at(o + "productNormOffset", "outer_product_mean/product_norm/offset");
    const long long prodNorm = w.S.dim(MSA_STACK + "/outer_product_mean/product_norm/scale", 1);
    if (prodNorm <= 0) throw std::runtime_error("invalid outer_product_mean product_norm width");
    w.num(p + o + "groups", (double)mulChecked(outerChannels, outerChannels, "outerChannels") / prodNorm);
  }
  std::string a = ".msaAttention1.";
  w.num(p + a + "heads", v[2]); w.num(p + a + "dimension", v[3]);
  at(a + "actNormScale", "msa_attention1/act_norm/scale"); at(a + "actNormOffset", "msa_attention1/act_norm/offset");
  at(a + "pairNormScale", "msa_attention1/pair_norm/scale"); at(a + "pairNormOffset", "msa_attention1/pair_norm/offset");
  at(a + "pairLogits", "msa_attention1/pair_logits/weights"); at(a + "vProjection", "msa_attention1/v_projection/weights");
  at(a + "gatingQuery", "msa_attention1/gating_query/weights"); at(a + "outputProjection", "msa_attention1/output_projection/weights");
  std::string t = ".msaTransition.";
  at(t + "inputLayerNormScale", "msa_transition/input_layer_norm/scale"); at(t + "inputLayerNormOffset", "msa_transition/input_layer_norm/offset");
  at(t + "transition1", "msa_transition/transition1/weights"); at(t + "transition2", "msa_transition/transition2/weights");
}

// pairformerBlockWeights (the trunk's, the confidence head's, OpenDDE's refiner and confidence stacks)
inline void pairformerBlockWeights(Walk& w, const std::string& p, long long index, const std::string& root) {
  auto at = [&](const std::string& path, const std::string& leaf) { w.stacked(p + path, root + "/" + leaf, index); };
  const auto& q = w.S.dims(root + "/single_attention_q_projection/weights");
  if (q.size() < 4) throw std::runtime_error(root + "/single_attention_q_projection/weights has rank < 4");
  long long pairChannels = w.S.dim(root + "/single_pair_logits_norm/scale", 1);
  w.num(p + ".pairChannels", pairChannels); w.num(p + ".singleChannels", q[1]);
  pairTrack(w, p, root, index);
  at(".singlePairLogitsNormScale", "single_pair_logits_norm/scale");
  at(".singlePairLogitsNormOffset", "single_pair_logits_norm/offset");
  at(".singlePairLogitsProjection", "single_pair_logits_projection/weights");
  std::string a = ".singleAttention.";
  w.num(p + a + "heads", q[2]); w.num(p + a + "dimension", q[3]);
  at(a + "layerNormScale", "single_attention_layer_norm/scale"); at(a + "layerNormOffset", "single_attention_layer_norm/offset");
  at(a + "qProjection", "single_attention_q_projection/weights"); at(a + "qBias", "single_attention_q_projection/bias");
  at(a + "kProjection", "single_attention_k_projection/weights"); at(a + "vProjection", "single_attention_v_projection/weights");
  at(a + "gatingQuery", "single_attention_gating_query/weights"); at(a + "outputProjection", "single_attention_transition2/weights");
  std::string t = ".singleTransition.";
  at(t + "inputLayerNormScale", "single_transition/input_layer_norm/scale");
  at(t + "inputLayerNormOffset", "single_transition/input_layer_norm/offset");
  at(t + "transition1", "single_transition/transition1/weights"); at(t + "transition2", "single_transition/transition2/weights");
}

// Boltz-2's affinity head: two ensembles of a pair-only pairformer stack, each block's tensors stacked along the
// leading axis of its own layer-stack root - colabfold-jax's converters/boltz2.py map_affinity, from boltz2_aff.ckpt
// (`convert --model boltz2 --affinity-checkpoint`). Its pair blocks keep the trunk's incoming a/b order, so they run
// on the trunk's own pair kernels.
const std::string AFFINITY_STACK1 = "diffuser/affinity/__layer_stack_no_per_layer/affinity_pairformer";
const std::string AFFINITY_STACK2 = "diffuser/affinity2/__layer_stack_no_per_layer/affinity_pairformer";

inline bool hasAffinity(const Shapes& S) {
  return S.has(AFFINITY_STACK1 + "/triangle_multiplication_outgoing/projection/weights");
}

// one ensemble: the stack (pairTrack per block: tri-mul out/in, the two triangle attentions, the pair
// transition), the conditioner it opens with, and the readout it ends on
inline void affinityModuleWeights(Walk& w, const std::string& p, const std::string& scope, const std::string& stack) {
  auto M = [&](const std::string& path, const std::string& leaf) { w.whole(p + path, scope + "/" + leaf); };
  const auto& ln = w.S.dims(stack + "/triangle_multiplication_outgoing/left_norm_input/scale");
  const auto& in1 = w.S.dims(scope + "/s_to_z_prod_in1/weights");
  long long blocks = ln[0];
  w.num(p + ".pairChannels", ln[1]);
  if (in1[1] != ln[1]) throw std::runtime_error(p + ": s_to_z must project single onto the pair width");
  w.num(p + ".singleChannels", in1[0]);
  w.num(p + ".blocks", blocks);
  for (long long i = 0; i < blocks; ++i) pairTrack(w, p + ".pf." + std::to_string(i), stack, i);
  M(".boundaries", "boundaries");                       // 63 learned-free bin edges, 2..22 A, equidistant
  M(".distBinEmbed", "dist_bin_pairwise_embed/weights");
  M(".sToZIn1", "s_to_z_prod_in1/weights");
  M(".sToZIn2", "s_to_z_prod_in2/weights");
  M(".zLinear", "z_linear/weights");
  M(".zNormScale", "z_norm/scale");
  M(".zNormOffset", "z_norm/offset");
  M(".condNormScale", "pairwise_conditioner/init_norm/scale");       // over cat[z, distogram]: 256 wide
  M(".condNormOffset", "pairwise_conditioner/init_norm/offset");
  M(".condProj", "pairwise_conditioner/init_proj/weights");           // 256 -> 128, no bias
  for (int t = 0; t < 2; ++t) {                                       // transition()'s own names, residual included
    std::string t1 = std::to_string(t), q = ".cond" + t1;
    M(q + ".inputLayerNormScale", "pairwise_conditioner/transitions." + t1 + "/input_layer_norm/scale");
    M(q + ".inputLayerNormOffset", "pairwise_conditioner/transitions." + t1 + "/input_layer_norm/offset");
    M(q + ".transition1", "pairwise_conditioner/transitions." + t1 + "/transition1/weights");
    M(q + ".transition2", "pairwise_conditioner/transitions." + t1 + "/transition2/weights");
  }
  const std::string h = "affinity_heads/";
  M(".outMlp0", h + "out_mlp0/weights");  M(".outMlp0Bias", h + "out_mlp0/bias");
  M(".outMlp1", h + "out_mlp2/weights");  M(".outMlp1Bias", h + "out_mlp2/bias");
  const int layers[3] = { 0, 2, 4 };
  for (int k = 0; k < 3; ++k) {
    std::string n = std::to_string(layers[k]), v = ".predValue" + std::to_string(k), s = ".predScore" + std::to_string(k);
    M(v, h + "pred_value_" + n + "/weights");  M(v + "Bias", h + "pred_value_" + n + "/bias");
    M(s, h + "pred_score_" + n + "/weights");  M(s + "Bias", h + "pred_score_" + n + "/bias");
  }
  M(".logitsBinary", h + "logits_binary/weights");
  M(".logitsBinaryBias", h + "logits_binary/bias");
}

inline void affinityWeights(Walk& w, const std::string& p) {
  affinityModuleWeights(w, p + ".m1", "diffuser/affinity/affinity_module1", AFFINITY_STACK1);
  affinityModuleWeights(w, p + ".m2", "diffuser/affinity2/affinity_module2", AFFINITY_STACK2);
}

// The original unconditioned bundle has no RNA stack. When present, use
// the two pair-only tracks from Nucleo's RnaTemplateEmbedder.
inline void rnaTemplateWeights(Walk& w, const Dialect& d) {
  const std::string R = EVO + "/rna_template_embedding";
  if (!w.S.has(R + "/linear_d/weights")) return;
  if (d.t->name != "nucleo1") throw std::runtime_error("RNA template weights require the nucleo1 dialect");
  const std::string p = "trunk.rnaTemplate", stack = "/__layer_stack_no_per_layer/rna_template_pairformer";
  auto check = [&](const std::string& name, const std::vector<long long>& dims) {
    if (w.S.dims(R + name) != dims) throw std::runtime_error("unexpected RNA template shape for " + name);
  };
  auto take = [&](const std::string& path, const std::string& name, const std::vector<long long>& dims) {
    check(name, dims);
    w.whole(p + "." + path, R + name);
  };
  take("sRow", "/linear_s_row/weights", {447, 128});
  take("sCol", "/linear_s_col/weights", {447, 128});
  take("linearD", "/linear_d/weights", {39, 128});
  take("linearDRaw", "/linear_d_raw/weights", {1, 128});
  take("outputLayerNormScale", "/output_layer_norm/scale", {128});
  take("outputLayerNormOffset", "/output_layer_norm/offset", {128});
  take("outputLinear", "/output_linear/weights", {128, 128});
  check(stack + "/pair_transition/transition1/weights", {2, 128, 1024});
  check(stack + "/pair_attention1/q_projection/weights", {2, 4, 32, 128});
  w.num(p + ".channels", 128);
  w.num(p + ".bins", 39);
  w.num(p + ".blockCount", 2);
  for (int b = 0; b < 2; ++b) pairTrack(w, p + ".blocks." + std::to_string(b), R + stack, b);
}

inline void distogramWeights(Walk& w, const std::string& p, const Dialect& d) {
  std::string name = "diffuser/distogram_head/half_logits/weights", biasName = "diffuser/distogram_head/half_logits/bias";
  const auto& shape = w.S.dims(name);
  bool present = w.S.has(biasName);
  if (!d.defined("distogramBias"))
    throw std::runtime_error("dialect.distogramBias has no default: stock AF3 trains no bias on half_logits and OpenDDE does");
  if (present != d.is("distogramBias"))
    throw std::runtime_error(std::string("this bundle ") + (present ? "carries" : "does not carry") + " " + biasName + ", and its dialect says "
                             + d.value("distogramBias") + "; one of the two is wrong and the fold would be silently different either way");
  bool mlp = d.is("mlpDistogram");
  if (shape.size() < 2) throw std::runtime_error(name + " has rank < 2");
  w.whole(p + ".halfLogits", name);
  w.num(p + ".pairChannels", mlp ? w.S.dims("diffuser/distogram_head/hidden/weights")[0] : shape[0]);
  w.num(p + ".bins", shape[1]);
  if (present) w.whole(p + ".halfLogitsBias", biasName);
  if (mlp) {
    w.whole(p + ".inputLayerNormScale", "diffuser/distogram_head/input_layer_norm/scale");
    w.whole(p + ".inputLayerNormOffset", "diffuser/distogram_head/input_layer_norm/offset");
    w.whole(p + ".hidden", "diffuser/distogram_head/hidden/weights");
    w.whole(p + ".hiddenBias", "diffuser/distogram_head/hidden/bias");
    w.num(p + ".hiddenWidth", shape[0]);
  }
}

inline void trunkWeights(Walk& w, const Dialect& d, bool& dialectWritten) {
  // Mol-1: the PairMixer stack before the pairformer, and the pairformer at its own width between two bias-free
  // adapters (trunk_pair_in, trunk_pair_out) - stated by the dialect and checked against the tensors
  const bool hasMixer = w.S.has(PAIRMIXER + "/single_attention_q_projection/bias");
  if (!d.defined("pairMixer")) throw std::runtime_error("dialect.pairMixer has no default: Mol-1 runs a PairMixer stack and a narrower trunk, no other model does");
  if (hasMixer != d.is("pairMixer"))
    throw std::runtime_error(std::string("this bundle ") + (hasMixer ? "carries" : "does not carry") + " a PairMixer stack (trunk_pairmixer) and its dialect says otherwise");
  const std::string PF = hasMixer ? PAIRFORMER_AFTER_MIXER : PAIRFORMER;
  long long pairformerBlocks = w.S.dims(PF + "/single_attention_q_projection/bias")[0];
  long long msaBlocks = w.S.dims(MSA_STACK + "/outer_product_mean/output_b")[0];
  for (auto& [k, v] : dialectWalk(*d.t)) w.raw("m trunk.dialect." + k + " " + v);
  dialectWritten = true;
  embedderWeights(w, "trunk.embedder");
  templateWeights(w, "trunk.template", d);
  for (long long i = 0; i < msaBlocks; ++i) msaBlockWeights(w, "trunk.msaBlocks." + std::to_string(i), i);
  if (hasMixer) {
    long long mixerBlocks = w.S.dims(PAIRMIXER + "/single_attention_q_projection/bias")[0];
    for (long long i = 0; i < mixerBlocks; ++i) pairformerBlockWeights(w, "trunk.pairMixerBlocks." + std::to_string(i), i, PAIRMIXER);
    const auto& in = w.S.dims(EVO + "/trunk_pair_in/weights");
    w.num("trunk.trunkPairChannels", in[1]);
    w.whole("trunk.trunkPairIn", EVO + "/trunk_pair_in/weights");
    w.whole("trunk.trunkPairOut", EVO + "/trunk_pair_out/weights");
  }
  for (long long i = 0; i < pairformerBlocks; ++i) pairformerBlockWeights(w, "trunk.pairformerBlocks." + std::to_string(i), i, PF);
  rnaTemplateWeights(w, d);
  distogramWeights(w, "trunk.distogram", d);
}

inline void confidenceWeights(Walk& w, const std::string& p) {
  auto T = [&](const std::string& path, const std::string& name) { w.whole(p + path, CONFIDENCE + "/" + name); };
  auto has = [&](const std::string& name) { return w.S.has(CONFIDENCE + "/" + name); };
  bool reembedScope = has("~_boltz2_reembed/left_target_feat_project/weights");
  const auto& tf = w.S.dims(CONFIDENCE + (reembedScope ? "/~_boltz2_reembed/left_target_feat_project/weights" : "/~_embed_features/left_target_feat_project/weights"));
  if (tf.size() < 2) throw std::runtime_error("confidence left_target_feat_project/weights has rank < 2");
  long long singleChannels = w.S.dims(CONFIDENCE + (reembedScope ? "/~_boltz2_reembed/s_norm/scale" : "/plddt_logits_ln/scale"))[0];
  long long stackBlocks = w.S.dims(CONFIDENCE_STACK + "/single_attention_q_projection/bias")[0];
  w.num(p + ".pairChannels", tf[1]); w.num(p + ".singleChannels", singleChannels); w.num(p + ".targetFeatWidth", tf[0]);
  for (long long i = 0; i < stackBlocks; ++i) pairformerBlockWeights(w, p + ".blocks." + std::to_string(i), i, CONFIDENCE_STACK);
  if (has("~_boltz2_reembed/z_norm/scale")) {
    std::string r = ".reembed.";
    for (auto& [path, name] : std::vector<std::pair<std::string, std::string>>{
           {"sInputsNormScale", "s_inputs_norm/scale"}, {"sInputsNormOffset", "s_inputs_norm/offset"}, {"sNormScale", "s_norm/scale"},
           {"sNormOffset", "s_norm/offset"}, {"sInputToS", "s_input_to_s/weights"}, {"zNormScale", "z_norm/scale"}, {"zNormOffset", "z_norm/offset"},
           {"relPosProject", "rel_pos_project/weights"}, {"tokenBondsProject", "token_bonds_project/weights"},
           {"tokenBondsTypeEmbed", "token_bonds_type_embed/weights"}})
      T(r + path, "~_boltz2_reembed/" + name);
    T(r + "contactEncodingUnspecified", "contact_encoding_unspecified");
    T(r + "contactEncodingUnselected", "contact_encoding_unselected");
    for (auto& [path, name] : std::vector<std::pair<std::string, std::string>>{
           {"contactFourierWeights", "contact_fourier/weights"}, {"contactFourierBias", "contact_fourier/bias"},
           {"contactEncoderWeights", "contact_encoder/weights"}, {"contactEncoderBias", "contact_encoder/bias"}})
      T(r + path, "~_boltz2_reembed/" + name);
    for (auto& [path, name] : std::vector<std::pair<std::string, std::string>>{
           {"leftTargetFeatProject", "left_target_feat_project/weights"}, {"rightTargetFeatProject", "right_target_feat_project/weights"},
           {"sToZProdIn1", "s_to_z_prod_in1/weights"}, {"sToZProdIn2", "s_to_z_prod_in2/weights"}, {"sToZProdOut", "s_to_z_prod_out/weights"},
           {"distogramFeatProject", "distogram_feat_project/weights"}})
      T(r + path, "~_boltz2_reembed/" + name);
  } else {
    // chai-1 blobs converted before af3-any-model's convention 3 hold the confidence head's single->pair halves crossed:
    // chai's first half varies along i, the RIGHT projection here (sokrypton/alphafold3 1e0d7f9 - against chai at fp32
    // the crossing was the head's whole gap, pae corr 0.919 -> 0.99997). Same names and shapes, so only the record tells
    // them apart: the loader names `__meta__/__convention__` to this walk when the blob's int32 record is 3 or more. The
    // pinned blob (HF 409646d) is stamped 3 and stored STRAIGHT - its right_target_feat_project is chai-lab's
    // single_to_pair_proj first half (corr 1.0000), the half reshaped [b,n,1,c] - so it is not crossed
    const bool crossed = w.S.has(EVO + "/chai1_chain_entity") && !w.S.has("__meta__/__convention__");
    T(".leftTargetFeatProject", crossed ? "~_embed_features/right_target_feat_project/weights" : "~_embed_features/left_target_feat_project/weights");
    T(".rightTargetFeatProject", crossed ? "~_embed_features/left_target_feat_project/weights" : "~_embed_features/right_target_feat_project/weights");
    T(".distogramFeatProject", "~_embed_features/distogram_feat_project/weights");
    if (has("~_embed_features/distance_feat_project/weights")) T(".distanceFeatProject", "~_embed_features/distance_feat_project/weights");
    // rf3's two s_inputs columns our target_feat drops: zero before its whole-tensor norm and -mean/std after, so their
    // rows still reach the pair (sokrypton/alphafold3 2de3fe4; the blob from 535beb5f on)
    if (has("~_embed_features/left_target_feat_project_absent/weights")) {
      T(".leftTargetFeatProjectAbsent", "~_embed_features/left_target_feat_project_absent/weights");
      T(".rightTargetFeatProjectAbsent", "~_embed_features/right_target_feat_project_absent/weights");
    }
  }
  if (has("input_single_norm/scale")) { T(".inputSingleNormScale", "input_single_norm/scale"); T(".inputSingleNormOffset", "input_single_norm/offset"); }
  if (has("logits_ln/scale")) {
    T(".logitsLnScale", "logits_ln/scale"); T(".logitsLnOffset", "logits_ln/offset");
    T(".paeLogitsLnScale", "pae_logits_ln/scale"); T(".paeLogitsLnOffset", "pae_logits_ln/offset");
    T(".plddtLnScale", "plddt_logits_ln/scale"); T(".plddtLnOffset", "plddt_logits_ln/offset");
    if (has("experimentally_resolved_ln/scale")) {
      T(".resolvedLnScale", "experimentally_resolved_ln/scale"); T(".resolvedLnOffset", "experimentally_resolved_ln/offset");
    }
  }
  T(".leftHalfDistanceLogits", "left_half_distance_logits/weights");
  T(".paeLogits", "pae_logits/weights");
  if (has("inter_half_distance_logits/weights")) { T(".interHalfDistanceLogits", "inter_half_distance_logits/weights"); T(".paeInterLogits", "pae_inter_logits/weights"); }
  T(".plddtLogits", "plddt_logits/weights");
  if (has("experimentally_resolved_logits/weights")) T(".experimentallyResolvedLogits", "experimentally_resolved_logits/weights");
}

inline void structuralExpanderWeights(Walk& w, const std::string& p) {
  const std::string E = STRUCTURAL_EXPANDER + "/";
  const auto& role = w.S.dims(E + "single_input_role_embedding");
  if (role.size() < 2) throw std::runtime_error(E + "single_input_role_embedding has rank < 2");
  w.num(p + ".roles", role[0]); w.num(p + ".singleInputChannels", role[1]);
  w.num(p + ".singleChannels", w.S.dim(E + "single_role_embedding", 1)); w.num(p + ".pairChannels", w.S.dim(E + "same_parent_embedding", 1));
  for (auto& [path, name] : std::vector<std::pair<std::string, std::string>>{
         {"singleInputRoleEmbedding", "single_input_role_embedding"}, {"singleRoleEmbedding", "single_role_embedding"},
         {"singleSplitNormScale", "single_split_norm/scale"}, {"singleSplitNormOffset", "single_split_norm/offset"},
         {"singleSplit1", "single_split_1/weights"}, {"singleSplit2", "single_split_2/weights"}, {"pairBlockProj", "pair_block_proj"},
         {"sameParentEmbedding", "same_parent_embedding"}, {"sameResidueTwinEmbedding", "same_residue_twin_embedding"},
         {"prevBbChainEmbedding", "prev_bb_chain_embedding"}, {"nextBbChainEmbedding", "next_bb_chain_embedding"},
         {"rolePairTypeEmbedding", "role_pair_type_embedding"}, {"attnBiasSameParent", "attn_bias_same_parent"},
         {"attnBiasSameResidueTwin", "attn_bias_same_residue_twin"}, {"attnBiasPrevBbChain", "attn_bias_prev_bb_chain"},
         {"attnBiasNextBbChain", "attn_bias_next_bb_chain"}, {"attnBiasRolePairType", "attn_bias_role_pair_type"}})
    w.whole(p + "." + path, E + name);
}

inline void openddeConfidenceWeights(Walk& w, const std::string& p) {
  const std::string C = CONFIDENCE + "/";
  const auto& dd = w.S.dims(C + "linear_no_bias_d/weights");
  const auto& pl = w.S.dims(C + "plddt_weight");
  if (dd.size() < 2 || pl.size() < 3) throw std::runtime_error("opendde confidence weight has insufficient rank");
  w.num(p + ".pairChannels", dd[1]); w.num(p + ".singleChannels", pl[1]);
  w.num(p + ".singleInputChannels", w.S.dim(C + "linear_no_bias_s1/weights", 0));
  w.num(p + ".distanceBins", dd[0]); w.num(p + ".paeBins", w.S.dim(C + "linear_no_bias_pae/weights", 1));
  w.num(p + ".pdeBins", w.S.dim(C + "linear_no_bias_pde/weights", 1)); w.num(p + ".plddtBins", pl[2]);
  w.num(p + ".resolvedBins", w.S.dim(C + "resolved_weight", 2)); w.num(p + ".denseSlots", pl[0]);
  for (auto& [path, name] : std::vector<std::pair<std::string, std::string>>{
         {"inputStrunkLnScale", "input_strunk_ln/scale"}, {"inputStrunkLnOffset", "input_strunk_ln/offset"},
         {"s1", "linear_no_bias_s1/weights"}, {"s2", "linear_no_bias_s2/weights"}, {"distance", "linear_no_bias_d/weights"},
         {"distanceRaw", "linear_no_bias_d_wo_onehot/weights"}, {"paeLnScale", "pae_ln/scale"}, {"paeLnOffset", "pae_ln/offset"},
         {"pae", "linear_no_bias_pae/weights"}, {"pdeLnScale", "pde_ln/scale"}, {"pdeLnOffset", "pde_ln/offset"},
         {"pde", "linear_no_bias_pde/weights"}, {"plddtLnScale", "plddt_ln/scale"}, {"plddtLnOffset", "plddt_ln/offset"},
         {"plddtWeight", "plddt_weight"}, {"resolvedLnScale", "resolved_ln/scale"}, {"resolvedLnOffset", "resolved_ln/offset"},
         {"resolvedWeight", "resolved_weight"}})
    w.whole(p + "." + path, C + name);
  for (int i = 0; i < 4; ++i) pairformerBlockWeights(w, p + ".blocks." + std::to_string(i), i, OPENDDE_CONFIDENCE_STACK);
}

// ---------------------------------------------------------------- diffusion-weights.js
inline std::string stackName(bool perBlock) { return perBlock ? "__layer_stack_no_per_layer" : "__layer_stack_with_per_layer"; }
inline std::string txStackFor(bool perBlock) { std::string n = stackName(perBlock); return TX + "/" + n + "/" + n + "/transformer"; }

// atomPairNorm: an atom stack's pair LayerNorm and its logits projection - once for the stack, or once a block
// (folded into each block's projection, the scales then ones) - and the fields it fills, in the encoder's order
struct PairNorm { bool perBlock; std::string scaleName, projName; long long C = 0, H = 0, blocks = 3; };
inline PairNorm atomPairNorm(const Walk& w, const std::string& stackRoot, bool perBlock) {
  PairNorm n{perBlock, stackRoot + "/pair_input_layer_norm/scale", stackRoot + "/pair_logits_projection/weights"};
  if (perBlock) {
    n.C = w.S.dims(n.scaleName).back();
    const long long b0 = w.S.dims(n.projName)[0];
    if (n.C <= 0 || b0 <= 0) throw std::runtime_error("invalid atomPairNorm dimensions");
    n.H = w.S.size(n.projName) / b0 / n.C;
  }
  return n;
}
inline void pairNormScale0(Walk& w, const std::string& p, const PairNorm& n) {          // scale[0]
  if (n.perBlock) w.ones(p, n.C); else w.whole(p, n.scaleName);
}
inline void pairNormProjection(Walk& w, const std::string& p, const PairNorm& n) {     // packedProjection ?? projection[0]
  if (n.perBlock) w.fold3(p, n.C, n.blocks, n.H, n.scaleName, 0, n.projName, 0); else w.whole(p, n.projName);
}
inline void pairNormScales(Walk& w, const std::string& p, const PairNorm& n) {
  for (int b = 0; b < n.blocks; ++b) { if (n.perBlock) w.ones(p + "." + std::to_string(b), n.C); else w.whole(p + "." + std::to_string(b), n.scaleName); }
}
inline void pairNormProjections(Walk& w, const std::string& p, const PairNorm& n) {
  for (int b = 0; b < n.blocks; ++b) {
    std::string q = p + "." + std::to_string(b);
    if (n.perBlock) w.fold2(q, n.C, n.H, n.scaleName, b * n.C, n.projName, b * n.C * n.H); else w.whole(q, n.projName);
  }
}

inline void atomBlockWith(Walk& w, const std::string& p, const std::string& root, long long index, const Dialect& d) {
  bool chai = d.is("chaiAtomStack");
  auto at = [&](const std::string& path, const std::string& leaf) { w.stacked(p + "." + path, root + leaf, index); };
  auto maybe = [&](const std::string& path, const std::string& leaf) { w.stackedIfPresent(p + "." + path, root + leaf, index); };
  auto opt = [&](const std::string& path, const std::string& leaf) { if (chai) maybe(path, leaf); else at(path, leaf); };
  opt("qSingleCondLayerNormScale", "qsingle_cond_layer_norm/scale"); at("qSingleCondScaleWeights", "qsingle_cond_scale/weights");
  opt("qSingleCondScaleBias", "qsingle_cond_scale/bias"); at("qSingleCondBias", "qsingle_cond_bias/weights");
  opt("kSingleCondLayerNormScale", "ksingle_cond_layer_norm/scale"); at("kSingleCondScaleWeights", "ksingle_cond_scale/weights");
  opt("kSingleCondScaleBias", "ksingle_cond_scale/bias"); at("kSingleCondBias", "ksingle_cond_bias/weights");
  // helico: the adaptive LayerNorm's shift bias (its norm_s carries a bias whose shift half folds nowhere else)
  maybe("qSingleCondShift", "qsingle_cond_bias/bias"); maybe("kSingleCondShift", "ksingle_cond_bias/bias");
  maybe("ffwSingleCondShift", "ffw_single_cond_bias/bias");
  at("qProjection", "q_projection/weights"); at("qBias", "q_projection/bias"); at("kProjection", "k_projection/weights");
  at("vProjection", "v_projection/weights");
  if (chai) {
    const auto& q = w.S.dims(root + "q_projection/weights");
    long long n = 1;
    for (size_t k = 1; k < q.size(); ++k) n *= q[k];
    w.zeros(p + ".gatingQuery", n);
  } else at("gatingQuery", "gating_query/weights");
  maybe("queryLayerNormScale", "query_layer_norm/scale"); maybe("queryLayerNormOffset", "query_layer_norm/offset");
  maybe("keyLayerNormScale", "key_layer_norm/scale"); maybe("keyLayerNormOffset", "key_layer_norm/offset");
  opt("Transition2", "transition2/weights"); at("AdaptiveZeroCondWeights", "adaptive_zero_cond/weights");
  at("AdaptiveZeroCondBias", "adaptive_zero_cond/bias");
  opt("ffwSingleCondLayerNormScale", "ffw_single_cond_layer_norm/scale"); at("ffwSingleCondScaleWeights", "ffw_single_cond_scale/weights");
  opt("ffwSingleCondScaleBias", "ffw_single_cond_scale/bias"); at("ffwSingleCondBias", "ffw_single_cond_bias/weights");
  at("ffwTransition1", "ffw_transition1/weights"); maybe("ffwAToB", "ffw_a_to_b/weights"); at("ffwTransition2", "ffw_transition2/weights");
  at("ffwAdaptiveZeroCondWeights", "ffw_adaptive_zero_cond/weights"); at("ffwAdaptiveZeroCondBias", "ffw_adaptive_zero_cond/bias");
  // atomBlockDialect, then chaiAtomStack (an undefined flag writes nothing)
  for (const char* k : {"chainedAtomLayerNorm", "keyMaskedAtomAttention", "maskAtomActPerBlock", "diffusionNoResidual", "chaiAtomStack"}) {
    std::string v = d.value(k);
    if (v == "true" || v == "false") w.flag(p + "." + k, v == "true");
    else if (!v.empty() && v != "null") throw std::runtime_error(std::string("an atom block's flag ") + k + " is " + v);
    else if (std::string(k) != "chaiAtomStack") throw std::runtime_error("an atom block's dialect flags have no defaults");
  }
}

inline void constantAtomBias(Walk& w, const std::string& p, const std::string& a, const std::string& b) {
  bool ha = w.S.has(a), hb = w.S.has(b);
  if (ha && hb) throw std::runtime_error("this bundle carries " + a + " and " + b + "; they are the same term and a checkpoint with both is a converter bug, not a sum");
  if (ha) w.whole(p, a);
  else if (hb) w.whole(p, b);
}

inline void conditioningWeights(Walk& w, const std::string& p, const Dialect& d, bool stockAf3) {
  auto T = [&](const std::string& path, const std::string& name) { w.whole(p + path, HEAD + "/" + name); };
  auto O = [&](const std::string& path, const std::string& name) { w.wholeIfPresent(p + path, HEAD + "/" + name); };
  if (!d.defined("splitPairConditioning")) throw std::runtime_error("dialect.splitPairConditioning has no default");
  bool splitPair = d.is("splitPairConditioning");
  bool hasSplit = w.S.has(HEAD + "/z_trunk_projection/weights");
  if (hasSplit != splitPair) throw std::runtime_error(std::string("this bundle ") + (hasSplit ? "carries" : "does not carry") + " z_trunk_projection and its dialect says otherwise");
  if (!d.defined("projectedRelpos"))
    throw std::runtime_error("dialect.projectedRelpos has no default: AF3 concatenates the RAW 139 relative-position features and protenix2 projects them to the pair width first");
  bool projectedRelpos = d.is("projectedRelpos");
  bool hasRelpe = w.S.has(HEAD + "/relpe_projection/weights");
  if (hasRelpe != (splitPair || projectedRelpos))
    throw std::runtime_error(std::string("this bundle ") + (hasRelpe ? "carries" : "does not carry") + " relpe_projection and its dialect says otherwise");
  bool chaiCond = d.is("chaiDiffusionConditioning");
  const auto& pci = w.S.dims(HEAD + "/pair_cond_initial_projection/weights");
  const auto& sa = w.S.dims("diffuser/evoformer/single_activations/weights");
  if (pci.size() < 2 || sa.size() < 2) throw std::runtime_error("conditioning weight has rank < 2");
  w.num(p + ".pairChannels", pci[1]);
  w.num(p + ".seqChannels", w.S.dim(HEAD + "/single_cond_initial_projection/weights", 1));
  w.num(p + ".trunkSingleChannels", sa[1]); w.num(p + ".targetFeatWidth", sa[0]); w.num(p + ".relativeWidth", 139);
  w.num(p + ".trunkPairChannels", chaiCond ? pci[0] / 2.0 : splitPair ? (double)w.S.dim(HEAD + "/z_trunk_projection/weights", 0)
                                  : projectedRelpos ? (double)(pci[0] - w.S.dim(HEAD + "/relpe_projection/weights", 1)) : (double)(pci[0] - 139));
  T(".pairCondInitialNormScale", "pair_cond_initial_norm/scale"); O(".pairCondInitialNormOffset", "pair_cond_initial_norm/offset");
  T(".pairCondInitialProjection", "pair_cond_initial_projection/weights");
  if (splitPair) {
    T(".zTrunkNormScale", "z_trunk_norm/scale"); O(".zTrunkNormOffset", "z_trunk_norm/offset");
    T(".zTrunkProjection", "z_trunk_projection/weights"); T(".relpeProjection", "relpe_projection/weights");
  } else if (projectedRelpos) T(".relpeProjection", "relpe_projection/weights");
  auto transition = [&](const std::string& q, const std::string& prefix) {
    T(q + ".ffwLayerNormScale", prefix + "ffw_layer_norm/scale"); T(q + ".ffwLayerNormOffset", prefix + "ffw_layer_norm/offset");
    T(q + ".ffwTransition1", prefix + "ffw_transition1/weights"); T(q + ".ffwTransition2", prefix + "ffw_transition2/weights");
  };
  transition(".pairTransitions.0", "pair_transition_0"); transition(".pairTransitions.1", "pair_transition_1");
  if (chaiCond) {
    T(".pairCondFinalNormScale", "pair_cond_final_norm/scale"); T(".pairCondFinalNormOffset", "pair_cond_final_norm/offset");
    T(".singleCondFinalNormScale", "single_cond_final_norm/scale"); T(".singleCondFinalNormOffset", "single_cond_final_norm/offset");
    w.whole(p + ".structurePairWeights", "diffuser/chai1_structure_token_pair/weights");
    w.whole(p + ".structurePairBias", "diffuser/chai1_structure_token_pair/bias");
    w.whole(p + ".structureBondWeights", "diffuser/chai1_structure_bond/weights");
  }
  T(".singleCondInitialNormScale", "single_cond_initial_norm/scale"); O(".singleCondInitialNormOffset", "single_cond_initial_norm/offset");
  T(".singleCondInitialProjection", "single_cond_initial_projection/weights");
  O(".singleCondInitialProjectionBias", "single_cond_initial_projection/bias");
  transition(".singleTransitions.0", "single_transition_0"); transition(".singleTransitions.1", "single_transition_1");
  if (stockAf3) { w.raw("c " + p + ".fourierWeight " + AF3_FOURIER_WEIGHT); w.raw("c " + p + ".fourierBias " + AF3_FOURIER_BIAS); }
  else { T(".fourierWeight", "fourier_embedding_weight"); T(".fourierBias", "fourier_embedding_bias"); }
  T(".noiseEmbeddingInitialNormScale", "noise_embedding_initial_norm/scale");
  O(".noiseEmbeddingInitialNormOffset", "noise_embedding_initial_norm/offset");
  T(".noiseEmbeddingInitialProjection", "noise_embedding_initial_projection/weights");
}

inline void diffusionWeights(Walk& w, const std::string& p, const Dialect& d, bool stockAf3) {
  auto T = [&](const std::string& path, const std::string& name) { w.whole(p + path, HEAD + "/" + name); };
  auto O = [&](const std::string& path, const std::string& name) { w.wholeIfPresent(p + path, HEAD + "/" + name); };
  if (!d.defined("perBlockPairLayerNorm"))
    throw std::runtime_error("dialect.perBlockPairLayerNorm has no default: AF3 normalises the token transformer's pair conditioning once for the stack, OpenDDE once per block");
  bool perBlockPair = d.is("perBlockPairLayerNorm");
  std::string sn = stackName(perBlockPair);
  if (!d.defined("perBlockAtomPairLayerNorm")) throw std::runtime_error("dialect.perBlockAtomPairLayerNorm has no default");
  bool atomPerBlock = d.is("perBlockAtomPairLayerNorm");
  std::string atomStack = atomPerBlock ? "/__layer_stack_no_per_layer" : "";
  PairNorm enc = atomPairNorm(w, ENCODER + atomStack, atomPerBlock), dec = atomPairNorm(w, DECODER + atomStack, atomPerBlock);
  std::string projectionName = perBlockPair ? TX + "/" + sn + "/" + sn + "/pair_logits_projection/weights" : TX + "/" + sn + "/pair_logits_projection/weights";
  const auto& projShape = w.S.dims(projectionName);
  if (projShape.size() < (size_t)(perBlockPair ? 4 : 2) || projShape[0] <= 0)
    throw std::runtime_error(projectionName + " has invalid shape for diffusion pair projection");
  long long superBlocks = projShape[0], projectionStride = w.S.size(projectionName) / superBlocks;
  bool chai = d.is("chaiAtomStack");
  std::string tx = txStackFor(perBlockPair);
  // txShape
  const auto& q = w.S.dims(tx + "q_projection/weights");
  if (q.size() != 5) throw std::runtime_error("the token transformer's q_projection is rank " + std::to_string(q.size()) + ", not 5");
  long long channels = q[2], heads = q[3], dimension = q[4];
  if (channels <= 0 || heads <= 0 || dimension <= 0 || mulChecked(heads, dimension, "q_projection") != channels)
    throw std::runtime_error("the token transformer's heads do not make its channels");
  long long hidden = w.S.dims(tx + "ffw_transition1/weights").back();
  long long twoChannels = mulChecked(channels, 2, "q_projection");
  if (hidden % twoChannels != 0) throw std::runtime_error("the token transformer's transition hidden is not a whole SwiGLU factor");
  long long seqChannels = w.S.dim(HEAD + "/single_cond_initial_projection/weights", 1);
  w.num(p + ".seqChannels", seqChannels); w.num(p + ".perTokenChannels", 768);
  if (!chai) T(".singleCondEmbeddingNormScale", "single_cond_embedding_norm/scale");
  O(".singleCondEmbeddingNormOffset", "single_cond_embedding_norm/offset");
  T(".singleCondEmbeddingProjection", "single_cond_embedding_projection/weights");
  T(".outputNormScale", "output_norm/scale"); O(".outputNormOffset", "output_norm/offset");
  conditioningWeights(w, p + ".conditioning", d, stockAf3);
  std::string t = p + ".transformer";
  w.num(t + ".channels", channels); w.num(t + ".heads", heads); w.num(t + ".dimension", dimension);
  w.num(t + ".blocksPerSuperBlock", q[1]); w.num(t + ".transitionFactor", (double)hidden / (channels * 2));
  w.num(t + ".condChannels", seqChannels);
  w.num(t + ".pairChannels", perBlockPair ? w.S.dim(TX + "/" + sn + "/" + sn + "/pair_logits_projection/weights", 2)
                                          : w.S.dim(TX + "/" + sn + "/pair_logits_projection/weights", 1));
  w.flag(t + ".pairNormPerBlock", perBlockPair);
  w.flag(t + ".noResidual", d.is("diffusionNoResidual"));
  w.flag(t + ".chaiAdaLn", chai);
  std::string scaleName = TX + "/" + sn + "/" + sn + "/pair_input_layer_norm/scale";
  long long foldChannels = perBlockPair ? w.S.dim(scaleName, 2) : 0;
  if (perBlockPair) w.ones(t + ".pairInputLayerNormScale", foldChannels);
  else w.whole(t + ".pairInputLayerNormScale", TX + "/pair_input_layer_norm/scale");
  for (long long s = 0; s < superBlocks; ++s) {
    std::string g = t + ".superBlocks." + std::to_string(s);
    if (perBlockPair) {
      long long B = w.S.dim(scaleName, 1), C = foldChannels, H = projShape[3];
      long long bc = mulChecked(B, C, scaleName);
      long long bch = mulChecked(bc, H, projectionName);
      w.fold3(g + ".pairLogitsProjection", C, B, H, scaleName, mulChecked(s, bc, scaleName), projectionName, mulChecked(s, bch, projectionName));
    } else {
      w.raw("b " + g + ".pairLogitsProjection " + projectionName + " " + std::to_string(mulChecked(s, projectionStride, projectionName)) + " " + std::to_string(projectionStride));
    }
    for (int inner = 0; inner < 4; ++inner) {
      std::string bp = g + ".blocks." + std::to_string(inner);
      long long index = s * 4 + inner;
      auto at = [&](const std::string& path, const std::string& leaf) { w.stacked(bp + "." + path, tx + leaf, index, 2); };
      auto maybeTx = [&](const std::string& path, const std::string& leaf) { w.stackedIfPresent(bp + "." + path, tx + leaf, index, 2); };
      auto opt = [&](const std::string& path, const std::string& leaf) { if (chai) maybeTx(path, leaf); else at(path, leaf); };
      opt("SingleCondLayerNormScale", "single_cond_layer_norm/scale"); at("SingleCondScaleWeights", "single_cond_scale/weights");
      opt("SingleCondScaleBias", "single_cond_scale/bias"); at("SingleCondBias", "single_cond_bias/weights");
      maybeTx("SingleCondShift", "single_cond_bias/bias"); maybeTx("ffwSingleCondShift", "ffw_single_cond_bias/bias");   // (helico)
      at("qProjection", "q_projection/weights"); at("qBias", "q_projection/bias"); at("kProjection", "k_projection/weights");
      at("vProjection", "v_projection/weights");
      if (chai) {
        long long n = 1;
        for (size_t k = 2; k < q.size(); ++k) n *= q[k];
        w.zeros(bp + ".gatingQuery", n);
      } else at("gatingQuery", "gating_query/weights");
      maybeTx("queryLayerNormScale", "query_layer_norm/scale"); maybeTx("queryLayerNormOffset", "query_layer_norm/offset");
      maybeTx("keyLayerNormScale", "key_layer_norm/scale"); maybeTx("keyLayerNormOffset", "key_layer_norm/offset");
      at("Transition2", "transition2/weights"); at("AdaptiveZeroCondWeights", "adaptive_zero_cond/weights");
      at("AdaptiveZeroCondBias", "adaptive_zero_cond/bias");
      opt("ffwSingleCondLayerNormScale", "ffw_single_cond_layer_norm/scale"); at("ffwSingleCondScaleWeights", "ffw_single_cond_scale/weights");
      opt("ffwSingleCondScaleBias", "ffw_single_cond_scale/bias"); at("ffwSingleCondBias", "ffw_single_cond_bias/weights");
      at("ffwTransition1", "ffw_transition1/weights"); maybeTx("ffwAToB", "ffw_a_to_b/weights"); at("ffwTransition2", "ffw_transition2/weights");
      at("ffwAdaptiveZeroCondWeights", "ffw_adaptive_zero_cond/weights"); at("ffwAdaptiveZeroCondBias", "ffw_adaptive_zero_cond/bias");
    }
  }
  std::string e = p + ".encoder";
  w.num(e + ".channels", 128); w.num(e + ".pairChannels", 16); w.num(e + ".heads", 4); w.num(e + ".dimension", 32);
  w.num(e + ".perTokenChannels", 768);
  // (the trunk's widths, off the tensors: OpenDDE-v2's single is 512 where AF3's and v1's are 384)
  w.num(e + ".trunkSingleChannels", w.S.dims(HEAD + "/diffusion_lnorm_trunk_single_cond/scale")[0]);
  w.num(e + ".trunkPairChannels", w.S.dims(HEAD + "/diffusion_embed_trunk_pair_cond/weights")[0]);
  auto TE = [&](const std::string& path, const std::string& name) { w.whole(e + path, HEAD + "/" + name); };
  // (AlphaFold 3's blob carries a `_1` copy of these four, which is what its graph binds - colabfold-jax
  // ATOM_PAIR_COND_SPLIT; a blob without one binds the unsuffixed name)
  auto one = [&](const std::string& name) { return w.S.has(HEAD + "/" + name + "_1/weights") ? name + "_1/weights" : name + "/weights"; };
  TE(".singleToPairCondRow", one("diffusion_single_to_pair_cond_row"));
  TE(".singleToPairCondCol", one("diffusion_single_to_pair_cond_col"));
  if (!chai) {
    TE(".embedPairOffsets", one("diffusion_embed_pair_offsets")); TE(".embedPairDistances", one("diffusion_embed_pair_distances"));
    TE(".embedPairOffsetsValid", "diffusion_embed_pair_offsets_valid/weights");
  } else {
    TE(".embedAtomPairFeat", "diffusion_embed_atom_pair_feat/weights"); TE(".embedAtomPairFeatBias", "diffusion_embed_atom_pair_feat/bias");
  }
  TE(".pairMlp1", "diffusion_pair_mlp_1/weights"); TE(".pairMlp2", "diffusion_pair_mlp_2/weights");
  if (!chai) TE(".pairMlp3", "diffusion_pair_mlp_3/weights");
  pairNormScale0(w, e + ".pairInputLayerNormScale", enc); pairNormProjection(w, e + ".pairLogitsProjection", enc);
  pairNormScales(w, e + ".pairInputLayerNormScales", enc); pairNormProjections(w, e + ".pairLogitsProjections", enc);
  w.flag(e + ".pairNormPerBlock", enc.perBlock);
  TE(".lnormTrunkSingleCondScale", "diffusion_lnorm_trunk_single_cond/scale");
  w.wholeIfPresent(e + ".lnormTrunkSingleCondOffset", HEAD + "/diffusion_lnorm_trunk_single_cond/offset");
  TE(".embedTrunkSingleCond", "diffusion_embed_trunk_single_cond/weights");
  TE(".lnormTrunkPairCondScale", "diffusion_lnorm_trunk_pair_cond/scale");
  w.wholeIfPresent(e + ".lnormTrunkPairCondOffset", HEAD + "/diffusion_lnorm_trunk_pair_cond/offset");
  TE(".embedTrunkPairCond", "diffusion_embed_trunk_pair_cond/weights");
  TE(".atomPositionsToFeatures", "diffusion_atom_positions_to_features/weights");
  w.wholeIfPresent(e + ".atomChiralToFeatures", HEAD + "/diffusion_atom_chiral_to_features/weights");
  TE(".projectAtomFeaturesForAggr", "diffusion_project_atom_features_for_aggr/weights");
  std::string encStack = ENCODER + "/" + stackName(atomPerBlock) + "/diffusion_atom_transformer_encoder";
  for (int b = 0; b < 3; ++b) atomBlockWith(w, e + ".blocks." + std::to_string(b), encStack, b, d);
  std::string c = p + ".decoder";
  w.num(c + ".channels", 128); w.num(c + ".pairChannels", 16); w.num(c + ".heads", 4); w.num(c + ".dimension", 32);
  w.num(c + ".perTokenChannels", 768);
  pairNormScale0(w, c + ".pairInputLayerNormScale", dec); pairNormProjection(w, c + ".pairLogitsProjection", dec);
  pairNormScales(w, c + ".pairInputLayerNormScales", dec); pairNormProjections(w, c + ".pairLogitsProjections", dec);
  w.flag(c + ".pairNormPerBlock", dec.perBlock);
  auto TD = [&](const std::string& path, const std::string& name) { w.whole(c + path, HEAD + "/" + name); };
  TD(".projectTokenFeaturesForBroadcast", "diffusion_project_token_features_for_broadcast/weights");
  TD(".atomFeaturesLayerNormScale", "diffusion_atom_features_layer_norm/scale");
  w.wholeIfPresent(c + ".atomFeaturesLayerNormOffset", HEAD + "/diffusion_atom_features_layer_norm/offset");
  TD(".atomFeaturesToPositionUpdate", "diffusion_atom_features_to_position_update/weights");
  if (chai) {
    TD(".postAtomCondLayerNormScale", "diffusion_post_atom_cond_layer_norm/scale");
    TD(".postAtomCondLayerNormOffset", "diffusion_post_atom_cond_layer_norm/offset");
  }
  std::string decStack = DECODER + "/" + stackName(atomPerBlock) + "/diffusion_atom_transformer_decoder";
  for (int b = 0; b < 3; ++b) atomBlockWith(w, c + ".blocks." + std::to_string(b), decStack, b, d);
}

// HelixFold3's confidence head (colabfold-jax confidence_head._helixfold3_embed): an atom encoder of its own over the
// predicted structure (`confidence_*`, the diffusion encoder's shape, its trunk terms the RAW trunk single and pair),
// LN([token act | target_feat]) into the pair through two biased projections, a 45-bin CENTRE-atom distogram, the
// pairformer, biased PDE/PAE heads, and pLDDT and resolved PER ATOM off an atom decoder of its own
inline void hf3ConfidenceWeights(Walk& w, const std::string& p, const Dialect& d) {
  auto T = [&](const std::string& path, const std::string& name) { w.whole(p + path, CONFIDENCE + "/" + name); };
  const std::string tfName = CONFIDENCE + "/left_target_feat_project/weights";
  const long long C = w.S.dim(tfName, 1), Cs = w.S.dim(CONFIDENCE + "/hf3_single_ln/scale", 0);
  long long stackBlocks = w.S.dim(CONFIDENCE_STACK + "/single_attention_q_projection/bias", 0);
  w.num(p + ".pairChannels", C); w.num(p + ".singleChannels", Cs); w.num(p + ".targetFeatWidth", w.S.dim(tfName, 0) - Cs);
  w.flag(p + ".hf3", true);
  w.num(p + ".maxErrorBin", 32);      // PAE / PDE bin edges linspace(0, 32, 63) (colabfold-jax HELIXFOLD3_SETTINGS)
  for (long long i = 0; i < stackBlocks; ++i) pairformerBlockWeights(w, p + ".blocks." + std::to_string(i), i, CONFIDENCE_STACK);
  for (auto& [path, name] : std::vector<std::pair<std::string, std::string>>{
         {"hf3SingleNormScale", "hf3_single_norm/scale"}, {"hf3SingleNormOffset", "hf3_single_norm/offset"},
         {"leftTargetFeatProject", "left_target_feat_project/weights"}, {"leftTargetFeatProjectBias", "left_target_feat_project/bias"},
         {"rightTargetFeatProject", "right_target_feat_project/weights"}, {"rightTargetFeatProjectBias", "right_target_feat_project/bias"},
         {"distogramFeatProject", "distogram_feat_project/weights"}, {"distogramFeatProjectBias", "distogram_feat_project/bias"},
         {"logitsLnScale", "logits_ln/scale"}, {"logitsLnOffset", "logits_ln/offset"},
         {"paeLogitsLnScale", "pae_logits_ln/scale"}, {"paeLogitsLnOffset", "pae_logits_ln/offset"},
         {"leftHalfDistanceLogits", "left_half_distance_logits/weights"}, {"leftHalfDistanceLogitsBias", "left_half_distance_logits/bias"},
         {"paeLogits", "pae_logits/weights"}, {"paeLogitsBias", "pae_logits/bias"},
         {"hf3SingleLnScale", "hf3_single_ln/scale"}, {"hf3SingleLnOffset", "hf3_single_ln/offset"},
         {"hf3PlddtLogits", "hf3_plddt_logits/weights"}, {"hf3PlddtLogitsBias", "hf3_plddt_logits/bias"},
         {"hf3ResolvedLogits", "hf3_resolved_logits/weights"}, {"hf3ResolvedLogitsBias", "hf3_resolved_logits/bias"}})
    T("." + path, name);
  // the encoder (the diffusion encoder's names, `confidence_` for `diffusion_`; its per-token width the trunk single's)
  const std::string R = CONFIDENCE + "/confidence_";
  std::string e = p + ".encoder";
  w.num(e + ".channels", 128); w.num(e + ".pairChannels", 16); w.num(e + ".heads", 4); w.num(e + ".dimension", 32);
  w.num(e + ".perTokenChannels", w.S.dim(R + "project_atom_features_for_aggr/weights", 1));
  w.num(e + ".trunkSingleChannels", w.S.dim(R + "lnorm_trunk_single_cond/scale", 0));
  w.num(e + ".trunkPairChannels", w.S.dim(R + "embed_trunk_pair_cond/weights", 0));
  auto TE = [&](const std::string& path, const std::string& name) { w.whole(e + path, R + name); };
  TE(".singleToPairCondRow", "single_to_pair_cond_row/weights"); TE(".singleToPairCondCol", "single_to_pair_cond_col/weights");
  TE(".embedPairOffsets", "embed_pair_offsets/weights"); TE(".embedPairDistances", "embed_pair_distances/weights");
  TE(".embedPairOffsetsValid", "embed_pair_offsets_valid/weights");
  TE(".pairMlp1", "pair_mlp_1/weights"); TE(".pairMlp2", "pair_mlp_2/weights"); TE(".pairMlp3", "pair_mlp_3/weights");
  TE(".lnormTrunkSingleCondScale", "lnorm_trunk_single_cond/scale");
  w.wholeIfPresent(e + ".lnormTrunkSingleCondOffset", R + "lnorm_trunk_single_cond/offset");
  TE(".embedTrunkSingleCond", "embed_trunk_single_cond/weights");
  TE(".lnormTrunkPairCondScale", "lnorm_trunk_pair_cond/scale");
  w.wholeIfPresent(e + ".lnormTrunkPairCondOffset", R + "lnorm_trunk_pair_cond/offset");
  TE(".embedTrunkPairCond", "embed_trunk_pair_cond/weights");
  TE(".atomPositionsToFeatures", "atom_positions_to_features/weights");
  TE(".projectAtomFeaturesForAggr", "project_atom_features_for_aggr/weights");
  const std::string encRoot = CONFIDENCE + "/confidence_atom_transformer_encoder", decRoot = CONFIDENCE + "/confidence_atom_transformer_decoder";
  PairNorm enc = atomPairNorm(w, encRoot, false), dec = atomPairNorm(w, decRoot, false);
  pairNormScale0(w, e + ".pairInputLayerNormScale", enc); pairNormProjection(w, e + ".pairLogitsProjection", enc);
  pairNormScales(w, e + ".pairInputLayerNormScales", enc); pairNormProjections(w, e + ".pairLogitsProjections", enc);
  w.flag(e + ".pairNormPerBlock", false);
  for (int b = 0; b < 3; ++b)
    atomBlockWith(w, e + ".blocks." + std::to_string(b), encRoot + "/__layer_stack_with_per_layer/confidence_atom_transformer_encoder", b, d);
  std::string r = p + ".reference";
  w.num(r + ".channels", 128);
  for (auto& [path, name] : std::vector<std::pair<std::string, std::string>>{
         {"embedRefPos", "embed_ref_pos/weights"}, {"embedRefMask", "embed_ref_mask/weights"},
         {"embedRefElement", "embed_ref_element/weights"}, {"embedRefCharge", "embed_ref_charge/weights"},
         {"embedRefAtomName", "embed_ref_atom_name/weights"}})
    w.whole(r + "." + path, R + name);
  constantAtomBias(w, r + ".embedAtomFeaturesBias", R + "embed_atom_features_bias", R + "conformer_embedding_bias");
  std::string c = p + ".decoder";
  w.num(c + ".channels", 128); w.num(c + ".pairChannels", 16); w.num(c + ".heads", 4); w.num(c + ".dimension", 32);
  w.num(c + ".perTokenChannels", Cs);
  pairNormScale0(w, c + ".pairInputLayerNormScale", dec); pairNormProjection(w, c + ".pairLogitsProjection", dec);
  pairNormScales(w, c + ".pairInputLayerNormScales", dec); pairNormProjections(w, c + ".pairLogitsProjections", dec);
  w.flag(c + ".pairNormPerBlock", false);
  w.whole(c + ".projectTokenFeaturesForBroadcast", R + "project_token_features_for_broadcast/weights");
  w.whole(c + ".atomFeaturesLayerNormScale", R + "atom_features_layer_norm/scale");
  w.wholeIfPresent(c + ".atomFeaturesLayerNormOffset", R + "atom_features_layer_norm/offset");
  for (int b = 0; b < 3; ++b)
    atomBlockWith(w, c + ".blocks." + std::to_string(b), decRoot + "/__layer_stack_with_per_layer/confidence_atom_transformer_decoder", b, d);
}

inline void targetFeatureWeights(Walk& w, const std::string& p, const Dialect& d) {
  const std::string root = "diffuser/evoformer_conditioning", encoder = root + "_atom_transformer_encoder";
  if (!d.defined("perBlockAtomPairLayerNorm"))
    throw std::runtime_error("dialect.perBlockAtomPairLayerNorm has no default: AF3 normalises the atom-pair conditioning once for the stack, OpenDDE once per block");
  bool perBlockPair = d.is("perBlockAtomPairLayerNorm"), chai = d.is("chaiAtomStack");
  std::string stack = encoder + "/" + stackName(perBlockPair) + "/evoformer_conditioning_atom_transformer_encoder";
  std::string stackRoot = perBlockPair ? encoder + "/__layer_stack_no_per_layer" : encoder;
  auto W = [&](const std::string& path, const std::string& leaf) { w.whole(p + path, root + "_" + leaf + "/weights"); };
  PairNorm pn = atomPairNorm(w, stackRoot, perBlockPair);
  std::string r = ".reference";
  w.num(p + r + ".channels", 128);
  W(r + ".embedRefPos", "embed_ref_pos"); W(r + ".embedRefMask", "embed_ref_mask"); W(r + ".embedRefElement", "embed_ref_element");
  W(r + ".embedRefCharge", "embed_ref_charge"); W(r + ".embedRefAtomName", "embed_ref_atom_name");
  constantAtomBias(w, p + r + ".embedAtomFeaturesBias", root + "_embed_atom_features_bias", root + "_conformer_embedding_bias");
  std::string e = p + ".encoder";
  w.num(e + ".channels", 128); w.num(e + ".pairChannels", 16); w.num(e + ".heads", 4); w.num(e + ".dimension", 32);
  w.num(e + ".perTokenChannels", 384);
  auto one = [&](const std::string& leaf) { return w.S.has(root + "_" + leaf + "_1/weights") ? leaf + "_1" : leaf; };   // (as diffusionWeights)
  W(".encoder.singleToPairCondRow", one("single_to_pair_cond_row")); W(".encoder.singleToPairCondCol", one("single_to_pair_cond_col"));
  if (!chai) {
    W(".encoder.embedPairOffsets", one("embed_pair_offsets")); W(".encoder.embedPairDistances", one("embed_pair_distances"));
    W(".encoder.embedPairOffsetsValid", "embed_pair_offsets_valid");
  } else {
    W(".encoder.embedAtomPairFeat", "embed_atom_pair_feat"); w.whole(e + ".embedAtomPairFeatBias", root + "_embed_atom_pair_feat/bias");
  }
  W(".encoder.pairMlp1", "pair_mlp_1"); W(".encoder.pairMlp2", "pair_mlp_2");
  if (!chai) W(".encoder.pairMlp3", "pair_mlp_3");
  pairNormScale0(w, e + ".pairInputLayerNormScale", pn); pairNormProjection(w, e + ".pairLogitsProjection", pn);
  w.flag(e + ".pairNormPerBlock", pn.perBlock);
  pairNormScales(w, e + ".pairInputLayerNormScales", pn); pairNormProjections(w, e + ".pairLogitsProjections", pn);
  W(".encoder.projectAtomFeaturesForAggr", "project_atom_features_for_aggr");
  for (int b = 0; b < 3; ++b) atomBlockWith(w, e + ".blocks." + std::to_string(b), stack, b, d);
  if (w.S.has("diffuser/boltz2_res_type_encoding/weights")) {
    for (auto& [path, name] : std::vector<std::pair<std::string, std::string>>{
           {"resType", "boltz2_res_type_encoding"}, {"msaProfile", "boltz2_msa_profile_encoding"}, {"molType", "boltz2_mol_type_conditioning"},
           {"cyclic", "boltz2_cyclic_conditioning"}, {"method", "boltz2_method_conditioning"}, {"modified", "boltz2_modified_conditioning"}})
      w.whole(e + ".targetFeatSum." + path, "diffuser/" + name + "/weights");
    // Boltz's DN rows (the DNA unknown), where the blob carries them
    w.wholeIfPresent(e + ".targetFeatSum.dnResType", "diffuser/boltz2_dn_res_type");
    w.wholeIfPresent(e + ".targetFeatSum.dnMsaProfile", "diffuser/boltz2_dn_msa_profile");
  }
  if (d.is("chaiTokenEmbedding")) {
    for (auto& [path, name] : std::vector<std::pair<std::string, std::string>>{
           {"tokenFeatureWeights", "token_feature_embedding/weights"}, {"tokenFeatureBias", "token_feature_embedding/bias"},
           {"msaProfileWeights", "msa_profile_embedding/weights"}, {"esmWeights", "esm_embedding/weights"},
           {"singleProjInTrunk", "single_proj_in_trunk/weights"}, {"singleProjInStructure", "single_proj_in_structure/weights"}})
      w.whole(e + ".chaiToken." + path, "diffuser/chai1_" + name);
    w.wholeIfPresent(e + ".chaiToken.dx", "diffuser/chai1_token_dx");
  }
  w.num(e + ".trunkSingleChannels", 384); w.num(e + ".trunkPairChannels", 128);
  w.zeros(e + ".lnormTrunkSingleCondScale", 384); w.zeros(e + ".embedTrunkSingleCond", 384 * 128);
  w.zeros(e + ".lnormTrunkPairCondScale", 128); w.zeros(e + ".embedTrunkPairCond", 128 * 16);
  w.zeros(e + ".atomPositionsToFeatures", 3 * 128);
}

inline void atomReference(Walk& w, const std::string& p) {
  w.num(p + ".channels", 128);
  for (auto& [path, name] : std::vector<std::pair<std::string, std::string>>{
         {"embedRefPos", "diffusion_embed_ref_pos/weights"}, {"embedRefMask", "diffusion_embed_ref_mask/weights"},
         {"embedRefElement", "diffusion_embed_ref_element/weights"}, {"embedRefCharge", "diffusion_embed_ref_charge/weights"},
         {"embedRefAtomName", "diffusion_embed_ref_atom_name/weights"}})
    w.whole(p + "." + path, HEAD + "/" + name);
  constantAtomBias(w, p + ".embedAtomFeaturesBias", HEAD + "/diffusion_embed_atom_features_bias", HEAD + "/diffusion_conformer_embedding_bias");
}

// 🔴 THE DNA UNKNOWN'S TWO ROWS (targetDnClass: Protenix-1/2, Mol-1, OpenDDE/v2, HelixFold3). AF3 shares one unknown
// class (30) between RNA and DNA; these checkpoints keep a DNA unknown (DN) apart, so their target_feat is 449 wide:
// on a DNA token the class-30 restype and profile entries move to columns 447 and 448 (af3/atom.cuh targetFeatK,
// af3-any-model's model.hf3_dn_columns). af3-any-model's converters keep each target_feat projection's 447 rows as
// `weights` and the two DN rows beside them as `protenix_dn` / `opendde_dn` ([2, out]; OpenDDE's role embedding
// [roles, 2]), and its params.py joins them at load - as this does, so every width read off these shapes is 449.
// A blob from before those records cannot fold these families as the checkpoint was trained: refused, never
// stood in for (params.py _restore_protenix_dn_rows, _restore_opendde_dn_rows).
inline Shapes withDnRows(const Shapes& in, const Dialect& d, const std::string& family) {
  if (!d.is("targetDnClass")) return in;
  const bool dde = d.is("structuralTokens");
  const std::string record = dde ? "opendde_dn" : "protenix_dn";
  std::vector<std::string> rows = dde
      ? std::vector<std::string>{EVO + "/single_activations", EVO + "/extra_msa_target_feat", CONFIDENCE + "/linear_no_bias_s1",
                                 CONFIDENCE + "/linear_no_bias_s2"}
      : std::vector<std::string>{EVO + "/single_activations", EVO + "/left_single", EVO + "/right_single", EVO + "/extra_msa_target_feat",
                                 CONFIDENCE + "/~_embed_features/left_target_feat_project",
                                 CONFIDENCE + "/~_embed_features/right_target_feat_project"};
  std::vector<std::string> scopes = rows;
  if (dde) scopes.push_back(STRUCTURAL_EXPANDER);
  int present = 0;
  for (auto& scope : scopes) present += in.has(scope + "/" + record);
  // (helixfold3's converter writes its projections 449 rows wide already: nothing to join)
  // (its confidence head reads target_feat through projections of its own - confidenceWeights' hf3 branch)
  int wideRows = 0, rowsHeld = 0;
  for (auto& scope : rows)
    if (in.has(scope + "/weights")) { ++rowsHeld; wideRows += in.dims(scope + "/weights")[0] == 449; }
  const bool wide = rowsHeld >= 4 && wideRows == rowsHeld;
  if (present == 0 && wide) return in;
  if (present == 0)
    throw std::runtime_error(family + " reads a 449-wide target_feat and this blob has no DNA-unknown rows (" + record
                             + "): it predates them. Fetch the current " + family + " blob from af3-any-model");
  if (present != (int)scopes.size())
    throw std::runtime_error("this " + family + " blob has DNA-unknown rows (" + record + ") for " + std::to_string(present) + " of its "
                             + std::to_string(scopes.size()) + " target_feat projections: an incomplete conversion");
  Shapes out = in;
  auto join = [&](const std::string& matrix, const std::string& dn, bool columns) {
    const auto& m = in.dims(matrix); const auto& x = in.dims(dn);
    const bool ok = m.size() == 2 && m[columns ? 1 : 0] == 447 && x.size() == 2
                    && (columns ? x[0] == m[0] && x[1] == 2 : x[0] == 2 && x[1] == m[1]);
    if (!ok) throw std::runtime_error(matrix + " and its " + record + " rows have shapes a 447-wide target_feat projection does not");
    out.shape[matrix] = columns ? std::vector<long long>{m[0], 449} : std::vector<long long>{449, m[1]};
    out.appended[matrix] = {dn, m[0], m[1], columns};
  };
  for (auto& scope : rows) join(scope + "/weights", scope + "/" + record, false);
  if (dde) join(STRUCTURAL_EXPANDER + "/single_input_role_embedding", STRUCTURAL_EXPANDER + "/" + record, true);
  return out;
}

// every weight line of one family's bundle, in af3/export-model.mjs's order
inline std::vector<std::string> af3WeightLines(const std::string& family, const Shapes& blobShapes) {
  Dialect d = dialectNamed(family);
  std::string canonical = d.t->name;
  const Shapes shapes = withDnRows(blobShapes, d, family);
  Walk w(shapes);
  bool dialectWritten = false;
  trunkWeights(w, d, dialectWritten);
  diffusionWeights(w, "diffusion", d, canonical == "alphafold3");
  if (d.is("structuralTokens")) {
    structuralExpanderWeights(w, "expander");
    for (int i = 0; i < 4; ++i) pairformerBlockWeights(w, "refiner.blocks." + std::to_string(i), i, STRUCTURAL_REFINER);
    openddeConfidenceWeights(w, "ddeConfidence");
  } else if (shapes.has(CONFIDENCE + "/hf3_plddt_logits/weights")) {
    hf3ConfidenceWeights(w, "confidence", d);
  } else {
    confidenceWeights(w, "confidence");
  }
  // (boltz2's affinity head is optional: a bundle built without it folds exactly as before, and --affinity says so)
  if (family == "boltz2" && hasAffinity(shapes)) affinityWeights(w, "affinity");
  else w.flag("affinity.absent", true);
  targetFeatureWeights(w, "targetFeat", d);
  atomReference(w, "atomReference");
  return w.lines;
}

}  // namespace lf::weights
