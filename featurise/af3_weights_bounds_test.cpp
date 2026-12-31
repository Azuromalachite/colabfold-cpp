// Standalone regression test for null-dims slot handling, rank-1 OOB guards,
// and signed integer overflow checks in featurise/af3_weights.h.
#include "af3_weights.h"

#include <climits>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

void expectThrow(const char* label, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected std::runtime_error but succeeded\n", label);
  ++gFailed;
}

void add(lf::weights::Shapes& s, const std::string& name, std::initializer_list<long long> dims) {
  s.shape[name] = dims;
}

void addEmbedderAndTemplate(lf::weights::Shapes& s) {
  using namespace lf::weights;
  add(s, EVO + "/~_relative_encoding/position_activations/weights", {139, 128});
  add(s, EVO + "/single_activations/weights", {447, 384});
  add(s, EVO + "/extra_msa_target_feat/weights", {447, 64});
  add(s, EVO + "/left_single/weights", {447, 128});
  add(s, EVO + "/right_single/weights", {447, 128});
  add(s, EVO + "/prev_embedding_layer_norm/scale", {128});
  add(s, EVO + "/prev_embedding_layer_norm/offset", {128});
  add(s, EVO + "/prev_embedding/weights", {128, 128});
  add(s, EVO + "/msa_activations/weights", {34, 64});
  add(s, EVO + "/prev_single_embedding_layer_norm/scale", {384});
  add(s, EVO + "/prev_single_embedding_layer_norm/offset", {384});
  add(s, EVO + "/prev_single_embedding/weights", {384, 384});

  add(s, TEMPLATE_SINGLE + "/query_embedding_norm/scale", {128});
  add(s, TEMPLATE_SINGLE + "/query_embedding_norm/offset", {128});
  add(s, TEMPLATE_SINGLE + "/output_layer_norm/scale", {64});
  add(s, TEMPLATE_SINGLE + "/output_layer_norm/offset", {64});
  add(s, TEMPLATE + "/output_linear/weights", {64, 128});
  for (int i = 0; i < 9; ++i) {
    add(s, TEMPLATE_SINGLE + "/template_pair_embedding_" + std::to_string(i) + "/weights", {8, 64});
  }
  for (const char* dir : {"triangle_multiplication_outgoing/", "triangle_multiplication_incoming/"}) {
    const std::string p = TEMPLATE_STACK + "/" + dir;
    add(s, p + "left_norm_input/scale", {2, 64});
    add(s, p + "left_norm_input/offset", {2, 64});
    add(s, p + "projection/weights", {2, 64, 128});
    add(s, p + "gate/weights", {2, 64, 128});
    add(s, p + "center_norm/scale", {2, 64});
    add(s, p + "center_norm/offset", {2, 64});
    add(s, p + "output_projection/weights", {2, 64, 64});
    add(s, p + "gating_linear/weights", {2, 64, 64});
  }
  for (const char* pa : {"pair_attention1/", "pair_attention2/"}) {
    const std::string p = TEMPLATE_STACK + "/" + pa;
    add(s, p + "act_norm/scale", {2, 64});
    add(s, p + "act_norm/offset", {2, 64});
    add(s, p + "pair_bias_projection/weights", {2, 64, 4});
    add(s, p + "q_projection/weights", {2, 4, 16, 64});
    add(s, p + "k_projection/weights", {2, 4, 16, 64});
    add(s, p + "v_projection/weights", {2, 4, 16, 64});
    add(s, p + "gating_query/weights", {2, 64, 4, 16});
    add(s, p + "output_projection/weights", {2, 4, 16, 64});
  }
  add(s, TEMPLATE_STACK + "/pair_transition/input_layer_norm/scale", {2, 64});
  add(s, TEMPLATE_STACK + "/pair_transition/input_layer_norm/offset", {2, 64});
  add(s, TEMPLATE_STACK + "/pair_transition/transition1/weights", {2, 64, 256});
  add(s, TEMPLATE_STACK + "/pair_transition/transition2/weights", {2, 128, 64});
}

}  // namespace

int main() {
  using namespace lf::weights;

  // 1. Walk::buildIndex appended-only (dims == nullptr) slot must never SIGSEGV
  //    or be misclassified as a present tensor.
  {
    Shapes s;
    const std::string root = "test_root";
    const std::string qKey = root + "/pair_attention1/q_projection/weights";
    const std::string triBiasKey = root + "/triangle_multiplication_outgoing/projection/bias";
    const std::string optKey = "opt/stacked";
    const std::string biasA = "bias/a";
    const std::string biasB = "bias/b";

    s.appended[qKey] = {"dn_q", 4, 4, false};
    s.appended[triBiasKey] = {"dn_tb", 4, 4, false};
    s.appended[optKey] = {"dn_opt", 4, 4, false};
    s.appended[biasA] = {"dn_a", 4, 4, false};
    add(s, biasB, {16});

    Walk w(s);
    check(w.findSlot(qKey) != nullptr && w.findSlot(qKey)->dims == nullptr,
          "appended-only slot exists with dims==nullptr");
    check(!w.has(qKey), "Walk::has ignores dims==nullptr slot");

    // Previously SIGSEGV on c.qSlot->dims->empty() in buildPairTrackCache.
    PairTrackCache pt = buildPairTrackCache(w, root);
    check(!pt.attention && pt.qSlot == nullptr, "buildPairTrackCache ignores dims==nullptr qSlot");
    check(!pt.triBias[0], "buildPairTrackCache ignores dims==nullptr triBias");

    // emitPairTrack must throw cleanly (not SIGSEGV) if given a null-dims qSlot.
    PairTrackCache badPt;
    badPt.attention = true;
    badPt.qSlot = w.findSlot(qKey);
    expectThrow("emitPairTrack null-dims qSlot", [&] {
      emitPairTrack(w, "p", root, 0, badPt);
    });

    // cacheSlot must return slot == nullptr for appended-only keys.
    Walk::CachedSlot cs = w.cacheSlot(optKey, 1);
    check(cs.slot == nullptr && !cs.valid, "cacheSlot ignores dims==nullptr slot");

    // stackedIfPresent3 must be a no-op for appended-only keys.
    const size_t beforeLines = w.lines.size();
    w.stackedIfPresent3("p", ".", "x", optKey, 0);
    check(w.lines.size() == beforeLines, "stackedIfPresent3 skips dims==nullptr slot");

    // constantAtomBias must not falsely see appended-only biasA as a duplicate of biasB.
    constantAtomBias(w, "p.bias", biasA, biasB);
    check(w.lines.size() == beforeLines + 1 && w.lines.back() == "b p.bias bias/b 0 16",
          "constantAtomBias ignores dims==nullptr alias and emits shaped key");
  }

  // 2. cacheSlot rejects negative shape[0] for dimsArg == 1.
  {
    Shapes s;
    add(s, "neg_stack", {-3, 4});
    Walk w(s);
    Walk::CachedSlot cs = w.cacheSlot("neg_stack", 1);
    check(!cs.valid, "cacheSlot marks negative leading dimension invalid");
  }

  // 3. Rank-1 heap OOB guards in affinityModuleWeights and trunkWeights.
  {
    Shapes s;
    const std::string scope = "aff_scope";
    const std::string stack = "aff_stack";
    add(s, stack + "/triangle_multiplication_outgoing/left_norm_input/scale", {2});
    add(s, scope + "/s_to_z_prod_in1/weights", {64, 128});
    Walk w(s);
    expectThrow("affinityModuleWeights rank-1 ln", [&] {
      affinityModuleWeights(w, "affinity.m1", scope, stack);
    });

    Shapes s2;
    add(s2, stack + "/triangle_multiplication_outgoing/left_norm_input/scale", {2, 128});
    add(s2, scope + "/s_to_z_prod_in1/weights", {64});
    Walk w2(s2);
    expectThrow("affinityModuleWeights rank-1 in1", [&] {
      affinityModuleWeights(w2, "affinity.m1", scope, stack);
    });

    Shapes s3;
    add(s3, stack + "/triangle_multiplication_outgoing/left_norm_input/scale", {-1, 128});
    add(s3, scope + "/s_to_z_prod_in1/weights", {64, 128});
    Walk w3(s3);
    expectThrow("affinityModuleWeights negative blocks", [&] {
      affinityModuleWeights(w3, "affinity.m1", scope, stack);
    });
  }
  {
    Shapes s;
    addEmbedderAndTemplate(s);
    add(s, PAIRMIXER + "/single_attention_q_projection/bias", {0});
    add(s, PAIRFORMER_AFTER_MIXER + "/single_attention_q_projection/bias", {0});
    add(s, MSA_STACK + "/outer_product_mean/output_b", {0});
    add(s, EVO + "/trunk_pair_in/weights", {128});  // rank-1 -> previously OOB in[1]
    add(s, EVO + "/trunk_pair_out/weights", {64, 128});
    Walk w(s);
    Dialect d = dialectNamed("mol1");
    bool dialectWritten = false;
    expectThrow("trunkWeights rank-1 trunk_pair_in", [&] {
      trunkWeights(w, d, dialectWritten);
    });
  }

  // 4. Signed long long overflow UB & negative dims in appendedWhole, fold2, fold3,
  //    pairNormProjections, and atomBlockWith.
  {
    Shapes s;
    Walk w(s);

    expectThrow("appendedWhole negative rows", [&] {
      w.appendedWhole("p", "src", Shapes::Appended{"dn", -1, 4, false});
    });
    expectThrow("appendedWhole negative cols", [&] {
      w.appendedWhole("p", "src", Shapes::Appended{"dn", 4, -1, true});
    });
    expectThrow("appendedWhole rows+2 overflow", [&] {
      w.appendedWhole("p", "src", Shapes::Appended{"dn", LLONG_MAX - 1, 2, false});
    });
    expectThrow("appendedWhole cols+2 overflow", [&] {
      w.appendedWhole("p", "src", Shapes::Appended{"dn", 2, LLONG_MAX - 1, true});
    });
    expectThrow("appendedWhole R*C overflow", [&] {
      w.appendedWhole("p", "src", Shapes::Appended{"dn", 1LL << 32, 1LL << 32, false});
    });

    // Positive controls for appendedWhole.
    const size_t beforeApp = w.lines.size();
    w.appendedWhole("p.rows", "src", Shapes::Appended{"dn", 447, 128, false});
    w.appendedWhole("p.cols", "src", Shapes::Appended{"dn", 8, 447, true});
    check(w.lines.size() == beforeApp + 4, "appendedWhole valid rows/cols emit 2 views each");

    expectThrow("fold2 negative C", [&] {
      w.fold2("p.f2", -1, 4, "sc", 0, "pr", 0);
    });
    expectThrow("fold2 C*H overflow", [&] {
      w.fold2("p.f2", 1LL << 32, 1LL << 32, "sc", 0, "pr", 0);
    });

    expectThrow("fold3 negative B", [&] {
      w.fold3("p.f3", 4, -1, 4, "sc", 0, "pr", 0);
    });
    expectThrow("fold3 B*H overflow", [&] {
      w.fold3("p.f3", 2, 1LL << 32, 1LL << 32, "sc", 0, "pr", 0);
    });
    expectThrow("fold3 C*B*H overflow", [&] {
      w.fold3("p.f3", 1LL << 22, 1LL << 22, 1LL << 22, "sc", 0, "pr", 0);
    });

    PairNorm pn{true, "sc", "pr", LLONG_MAX / 2, 2, 3};
    expectThrow("pairNormProjections b*C*H overflow", [&] {
      pairNormProjections(w, "p.pn", pn);
    });
  }
  {
    Shapes s;
    const std::string root = "chai_atom/";
    add(s, root + "qsingle_cond_scale/weights", {1, 8, 8});
    add(s, root + "qsingle_cond_bias/weights", {1, 8, 8});
    add(s, root + "ksingle_cond_scale/weights", {1, 8, 8});
    add(s, root + "ksingle_cond_bias/weights", {1, 8, 8});
    add(s, root + "q_projection/weights", {1, 1LL << 32, 1LL << 32});
    add(s, root + "q_projection/bias", {1, 8});
    add(s, root + "k_projection/weights", {1, 8, 8});
    add(s, root + "v_projection/weights", {1, 8, 8});
    Walk w(s);
    Dialect d = dialectNamed("chai1");
    expectThrow("atomBlockWith chai gating overflow", [&] {
      atomBlockWith(w, "p.ab", root, 0, d);
    });
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "af3_weights_bounds_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("af3_weights_bounds_test passed");
  return 0;
}
