// Byte-exact parity, edge-case, error-contract, and benchmark test for featurise/af2_weights.h.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "af2_weights.h"

namespace {

using lf::weights::Af2Leaf;
using lf::weights::Shapes;

uint64_t fnv1aLines(const std::vector<std::string>& lines) {
  uint64_t h = 14695981039346656037ULL;
  for (const auto& s : lines) {
    for (unsigned char c : s) {
      h ^= c;
      h *= 1099511628211ULL;
    }
    h ^= '\n';
    h *= 1099511628211ULL;
  }
  return h;
}

void addTriMult(Shapes& sh, const std::string& pfx, long long c, long long h) {
  sh.shape[pfx + "layer_norm_input/scale"] = {c};
  sh.shape[pfx + "layer_norm_input/offset"] = {c};
  sh.shape[pfx + "center_layer_norm/scale"] = {h};
  sh.shape[pfx + "center_layer_norm/offset"] = {h};
  sh.shape[pfx + "left_projection/weights"] = {c, h};
  sh.shape[pfx + "left_projection/bias"] = {h};
  sh.shape[pfx + "right_projection/weights"] = {c, h};
  sh.shape[pfx + "right_projection/bias"] = {h};
  sh.shape[pfx + "left_gate/weights"] = {c, h};
  sh.shape[pfx + "left_gate/bias"] = {h};
  sh.shape[pfx + "right_gate/weights"] = {c, h};
  sh.shape[pfx + "right_gate/bias"] = {h};
  sh.shape[pfx + "output_projection/weights"] = {h, c};
  sh.shape[pfx + "output_projection/bias"] = {c};
  sh.shape[pfx + "gating_linear/weights"] = {c, c};
  sh.shape[pfx + "gating_linear/bias"] = {c};
}

void addEvoBlock(Shapes& sh, const std::string& pfx, long long cm, long long cz) {
  sh.shape[pfx + "msa_row_attention_with_pair_bias/query_norm/scale"] = {cm};
  sh.shape[pfx + "msa_row_attention_with_pair_bias/query_norm/offset"] = {cm};
  sh.shape[pfx + "msa_row_attention_with_pair_bias/attention/query_w"] = {cm, 8, 32};
  sh.shape[pfx + "msa_row_attention_with_pair_bias/attention/key_w"] = {cm, 8, 32};
  sh.shape[pfx + "msa_row_attention_with_pair_bias/attention/value_w"] = {cm, 8, 32};
  sh.shape[pfx + "msa_row_attention_with_pair_bias/attention/gating_w"] = {cm, 8, 32};
  sh.shape[pfx + "msa_row_attention_with_pair_bias/attention/gating_b"] = {8, 32};
  sh.shape[pfx + "msa_row_attention_with_pair_bias/attention/output_w"] = {8, 32, cm};
  sh.shape[pfx + "msa_row_attention_with_pair_bias/attention/output_b"] = {cm};
  sh.shape[pfx + "msa_transition/input_layer_norm/scale"] = {cm};
  sh.shape[pfx + "msa_transition/transition1/weights"] = {cm, cm * 4};
  sh.shape[pfx + "msa_transition/transition1/bias"] = {cm * 4};
  sh.shape[pfx + "msa_transition/transition2/weights"] = {cm * 4, cm};
  sh.shape[pfx + "msa_transition/transition2/bias"] = {cm};
  sh.shape[pfx + "outer_product_mean/layer_norm_input/scale"] = {cm};
  sh.shape[pfx + "outer_product_mean/left_projection/weights"] = {cm, 32};
  sh.shape[pfx + "outer_product_mean/right_projection/weights"] = {cm, 32};
  sh.shape[pfx + "outer_product_mean/output_w"] = {32, 32, cz};
  sh.shape[pfx + "outer_product_mean/output_b"] = {cz};
  addTriMult(sh, pfx + "triangle_multiplication_outgoing/", cz, cz);
  addTriMult(sh, pfx + "triangle_multiplication_incoming/", cz, cz);
  sh.shape[pfx + "triangle_attention_starting_node/query_norm/scale"] = {cz};
  sh.shape[pfx + "triangle_attention_starting_node/attention/output_b"] = {1, cz};
  sh.shape[pfx + "triangle_attention_ending_node/query_norm/scale"] = {cz};
  sh.shape[pfx + "pair_transition/transition1/weights"] = {cz, cz * 4};
  sh.shape[pfx + "pair_transition/transition2/weights"] = {cz * 4, cz};
}

void addTemplateGroups(Shapes& sh, const std::string& root, bool multimer) {
  const std::string tp = root + "evoformer/template_embedding/";
  addTriMult(sh, tp + (multimer ? "single_template_embedding/template_pair_stack/triangle_multiplication_outgoing/"
                                : "single_template_embedding/template_pair_stack/b0/triangle_multiplication_outgoing/"), 64, 64);
  sh.shape[root + "evoformer/template_projection/weights"] = {64, 128};
  sh.shape[root + "evoformer/template_projection/bias"] = {128};
  sh.shape[root + "evoformer/template_single_embedding/weights"] = {57, 384};
  sh.shape[root + "evoformer/template_single_embedding/bias"] = {384};
}

void addMonomerIpa(Shapes& sh, const std::string& sm) {
  const std::string ipa = sm + "fold_iteration/invariant_point_attention/";
  sh.shape[ipa + "trainable_point_weights"] = {12};
  sh.shape[ipa + "q_scalar/weights"] = {384, 192};
  sh.shape[ipa + "q_scalar/bias"] = {192};
  sh.shape[ipa + "kv_scalar/weights"] = {384, 384};
  sh.shape[ipa + "kv_scalar/bias"] = {384};
  sh.shape[ipa + "q_point_local/weights"] = {384, 144};
  sh.shape[ipa + "q_point_local/bias"] = {144};
  sh.shape[ipa + "kv_point_local/weights"] = {384, 432};
  sh.shape[ipa + "kv_point_local/bias"] = {432};
  sh.shape[ipa + "output_projection/weights"] = {12 * 16 + 12 * 4 * 3 + 12 * 4 + 12 * 128, 384};
  sh.shape[ipa + "output_projection/bias"] = {384};
  sh.shape[sm + "fold_iteration/affine_update/weights"] = {384, 6};
  sh.shape[sm + "fold_iteration/affine_update/bias"] = {6};
}

void addMultimerSplitIpa(Shapes& sh, const std::string& sm) {
  const std::string ipa = sm + "fold_iteration/invariant_point_attention/";
  sh.shape[ipa + "trainable_point_weights"] = {12};
  sh.shape[ipa + "q_scalar_projection/weights"] = {384, 12, 16};
  sh.shape[ipa + "k_scalar_projection/weights"] = {384, 12, 16};
  sh.shape[ipa + "v_scalar_projection/weights"] = {384, 12, 16};
  sh.shape[ipa + "q_point_projection/point_projection/weights"] = {384, 12, 12};
  sh.shape[ipa + "q_point_projection/point_projection/bias"] = {12, 12};
  sh.shape[ipa + "k_point_projection/point_projection/weights"] = {384, 12, 12};
  sh.shape[ipa + "k_point_projection/point_projection/bias"] = {12, 12};
  sh.shape[ipa + "v_point_projection/point_projection/weights"] = {384, 12, 24};
  sh.shape[ipa + "v_point_projection/point_projection/bias"] = {12, 24};
  sh.shape[sm + "fold_iteration/affine_update/weights"] = {384, 6};
}

Shapes makeCheckpoint(bool multimer, bool withTemplates, bool fusedIpa, bool withDisto, int nEvo, int nExtra) {
  const std::string root = "alphafold/alphafold_iteration/";
  Shapes sh;
  if (multimer) {
    sh.shape[root + "evoformer/~_relative_encoding/position_activations/weights"] = {73, 128};
  } else {
    sh.shape[root + "evoformer/pair_activiations/weights"] = {65, 128};
  }
  sh.shape[root + "evoformer/left_single/weights"] = {22, 128};
  sh.shape[root + "evoformer/right_single/weights"] = {22, 128};
  sh.shape[root + "evoformer/preprocess_1d/weights"] = {22, 256};
  sh.shape[root + "evoformer/preprocess_msa/weights"] = {49, 256};
  sh.shape[root + "evoformer/extra_msa_activations/weights"] = {25, 64};
  if (withTemplates) addTemplateGroups(sh, root, multimer);
  for (int b = 0; b < nEvo; ++b) {
    addEvoBlock(sh, root + "evoformer/evoformer_iteration/b" + (b < 10 ? "0" : "") + std::to_string(b) + "/", 256, 128);
  }
  for (int b = 0; b < nExtra; ++b) {
    addEvoBlock(sh, root + "evoformer/extra_msa_stack/e" + std::to_string(b) + "/", 64, 128);
  }
  const std::string sm = root + "structure_module/";
  sh.shape[sm + "single_layer_norm/scale"] = {384};
  if (fusedIpa) addMonomerIpa(sh, sm);
  else addMultimerSplitIpa(sh, sm);
  sh.shape[root + "predictedLddt/logits/weights"] = {128, 50};
  sh.shape[root + "predictedLddt/logits/bias"] = {50};
  sh.shape[root + "predictedAlignedError/logits/weights"] = {128, 64};
  sh.shape[root + "predictedAlignedError/logits/bias"] = {64};
  if (withDisto) {
    sh.shape[root + "distogram/half_logits/weights"] = {128, 64};
    sh.shape["af2DistogramHalfLogitsWeights"];  // only test via af2LeafLines
  }
  return sh;
}

template <class F>
std::string catchMsg(F&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "<NO_THROW>";
}

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void checkEq(const std::string& got, const char* expected, const char* label) {
  if (got != expected) {
    std::fprintf(stderr, "FAIL %s: got='%s' expected='%s'\n", label, got.c_str(), expected);
    std::exit(1);
  }
}

void testAllCases(bool dump) {
  struct Case {
    const char* name;
    Shapes sh;
    size_t wantLines;
    uint64_t wantFnv;
  };
  std::vector<Case> cases;
  cases.push_back({"monomer_full_48", makeCheckpoint(false, true, true, false, 48, 4), 9539, 0x78989dcb0bc8b658ULL});
  cases.push_back({"multimer_split_48", makeCheckpoint(true, true, false, false, 48, 4), 9529, 0xf7973dc1a35d8a86ULL});
  cases.push_back({"multimer_fused_ipa_4", makeCheckpoint(true, true, true, false, 4, 2), 1259, 0xd405c3c1465570a3ULL});
  cases.push_back({"monomer_notmpl_4", makeCheckpoint(false, false, true, false, 4, 1), 1021, 0xac6da365d262a214ULL});
  cases.push_back({"multimer_notmpl_4", makeCheckpoint(true, false, false, false, 4, 1), 1011, 0xb45f0c93323353beULL});

  for (const auto& c : cases) {
    auto lines = lf::weights::af2BlobWeightLines(c.sh);
    uint64_t h = fnv1aLines(lines);
    std::printf("CASE %s lines=%zu fnv=%016llx\n", c.name, lines.size(), static_cast<unsigned long long>(h));
    if (dump) {
      for (const auto& l : lines) std::printf("  %s\n", l.c_str());
    }
    check(lines.size() == c.wantLines, "unexpected line count for checkpoint case");
    check(h == c.wantFnv, "unexpected FNV digest for checkpoint case");
  }

  // Test af2LeafLines directly: distogram head, template-free absent section, duplicate right half (last wins),
  // unit-axis stride-0, leading-slashless left_projection/, and multimer split IPA with existing k_scalar_projection/bias.
  {
    Shapes sh;
    std::vector<Af2Leaf> leaves;
    auto add = [&](const std::string& sec, const std::string& path, const std::string& ten, std::vector<long long> d) {
      leaves.push_back({sec, path, ten});
      if (!d.empty()) sh.shape[ten] = std::move(d);
    };
    add("embedding", "left_single/weights", "ls", {22, 16});
    add("embedding", "right_single/weights", "rs", {22, 16});
    add("embedding", "preprocess_1d/weights", "p1d", {22, 16});
    add("embedding", "pair_activiations/weights", "pa", {65, 16});
    add("evoformerStack", "triangle_multiplication_outgoing/left_projection/weights", "lp", {8, 4});
    add("evoformerStack", "triangle_multiplication_outgoing/right_projection/weights", "rp_first", {8, 4});
    add("evoformerStack", "triangle_multiplication_outgoing/right_projection/weights", "rp_last", {8, 4});
    add("evoformerStack", "triangle_multiplication_outgoing/left_gate/weights", "lg", {8, 4});
    add("evoformerStack", "triangle_multiplication_outgoing/right_gate/weights", "rg", {8, 4});
    add("evoformerStack", "triangle_multiplication_outgoing/unit_bias", "ub", {1, 8, 1});
    // Absent section: ALL templateEmbedding leaves absent -> allowed
    leaves.push_back({"templateEmbedding", "foo/weights", "absent_t1"});
    leaves.push_back({"templateEmbedding", "foo/bias", "absent_t2"});
    // Split IPA with k_scalar_projection/bias already present
    add("structureModule", "fold_iteration/invariant_point_attention/q_scalar_projection/weights", "qsw", {16, 4, 8});
    add("structureModule", "fold_iteration/invariant_point_attention/k_scalar_projection/bias", "ksb", {4, 8});
    add("confidenceHeads", "predictedLddt/logits/weights", "plddt_w", {16, 50});
    add("confidenceHeads", "predictedAlignedError/logits/weights", "pae_w", {16, 64});
    // Empty-prefix confidenceHeads: must NOT match "/affine_update/" via the prepended "w/".
    add("confidenceHeads", "affine_update/weights", "conf_au", {16, 6});
    // Distogram head
    sh.shape["af2DistogramHalfLogitsWeights"] = {16, 64};
    sh.shape["af2DistogramHalfLogitsBias"] = {64};
    auto lines = lf::weights::af2LeafLines(leaves, sh, false);
    const uint64_t hMono = fnv1aLines(lines);
    std::printf("CASE leaf_edges_mono lines=%zu fnv=%016llx\n",
                lines.size(), static_cast<unsigned long long>(hMono));
    if (dump) {
      for (const auto& l : lines) std::printf("  %s\n", l.c_str());
    }
    check(lines.size() == 76 && hMono == 0xe993445d79397b33ULL, "leaf_edges_mono mismatch");
    bool sawRawAffine = false;
    for (const auto& l : lines) {
      if (l.find("w/affine_update/weights") != std::string::npos) sawRawAffine = true;
      check(l.find("w/quat_rigid/rigid") == std::string::npos, "confidenceHeads affine_update must not rewrite");
    }
    check(sawRawAffine, "expected un-rewritten w/affine_update/weights line");
    auto linesM = lf::weights::af2LeafLines(leaves, sh, true);
    const uint64_t hMulti = fnv1aLines(linesM);
    std::printf("CASE leaf_edges_multi lines=%zu fnv=%016llx\n",
                linesM.size(), static_cast<unsigned long long>(hMulti));
    if (dump) {
      for (const auto& l : linesM) std::printf("  %s\n", l.c_str());
    }
    check(linesM.size() == 76 && hMulti == 0xcda9f9654b245f7aULL, "leaf_edges_multi mismatch");
  }

  // Error contracts (exact messages preserved!)
  {
    const std::string root = "alphafold/alphafold_iteration/";
    // 1. Not an AF2 checkpoint
    Shapes s0;
    checkEq(catchMsg([&] { (void)lf::weights::af2BlobWeightLines(s0); }),
            "not an AlphaFold 2 checkpoint (no relative encoding)", "not_af2");

    // 2. Partial template embedder + outside-root record (template error must win!)
    Shapes s1 = makeCheckpoint(false, false, true, false, 1, 0);
    s1.shape[root + "evoformer/template_projection/weights"] = {64, 128};
    s1.shape["bad_outside/foo"] = {1};
    checkEq(catchMsg([&] { (void)lf::weights::af2BlobWeightLines(s1); }),
            "this AlphaFold 2 checkpoint has part of a template embedder (no evoformer/template_embedding/, "
            "evoformer/template_single_embedding/): a template-free model has none of it and every other model all of it",
            "partial_tmpl_prio");

    // 3. Outside-root record
    Shapes s2 = makeCheckpoint(false, false, true, false, 1, 0);
    s2.shape["zzz_outside/foo"] = {1};
    checkEq(catchMsg([&] { (void)lf::weights::af2BlobWeightLines(s2); }),
            "an AlphaFold 2 record outside alphafold/alphafold_iteration/: zzz_outside/foo", "outside_root");

    // 4. Partial section in af2LeafLines
    Shapes s3;
    s3.shape["p1"] = {4};
    std::vector<Af2Leaf> l3 = {{"templateEmbedding", "a/w", "p1"}, {"templateEmbedding", "a/b", "missing"}};
    checkEq(catchMsg([&] { (void)lf::weights::af2LeafLines(l3, s3, false); }),
            "templateEmbedding is only partly in this bundle (1 of 2 tensors absent)", "partial_sec");

    // 5. Missing triangle-mult right half
    Shapes s4;
    s4.shape["lp"] = {4, 4};
    std::vector<Af2Leaf> l4 = {{"evoformerStack", "triangle_multiplication_outgoing/left_projection/weights", "lp"}};
    checkEq(catchMsg([&] { (void)lf::weights::af2LeafLines(l4, s4, false); }),
            "triangle_multiplication_outgoing/left_projection/weights has no right half in the bundle", "missing_right");

    // 6. Missing IPA required tensor
    Shapes s5;
    s5.shape["qpb"] = {12};
    std::vector<Af2Leaf> l5 = {{"structureModule", "fold_iteration/invariant_point_attention/q_point_local/bias", "qpb"}};
    checkEq(catchMsg([&] { (void)lf::weights::af2LeafLines(l5, s5, false); }),
            "missing IPA tensor: trainable_point_weights", "missing_ipa");

    // 7. Invalid half projection width
    Shapes s6;
    s6.shape["lp"] = {4, LLONG_MAX / 2 + 1};
    s6.shape["rp"] = {4, LLONG_MAX / 2 + 1};
    std::vector<Af2Leaf> l6 = {
        {"evoformerStack", "triangle_multiplication_outgoing/left_projection/weights", "lp"},
        {"evoformerStack", "triangle_multiplication_outgoing/right_projection/weights", "rp"},
    };
    checkEq(catchMsg([&] { (void)lf::weights::af2LeafLines(l6, s6, false); }),
            "lp: invalid half projection width", "bad_half");

    // 8. Invalid IPA H=0
    Shapes s7;
    s7.shape["tpw"] = {0};
    s7.shape["qpb"] = {12};
    s7.shape["kvpb"] = {36};
    s7.shape["qsb"] = {16};
    s7.shape["qsw"] = {32, 16};
    std::vector<Af2Leaf> l7 = {
        {"structureModule", "fold_iteration/invariant_point_attention/trainable_point_weights", "tpw"},
        {"structureModule", "fold_iteration/invariant_point_attention/q_point_local/bias", "qpb"},
        {"structureModule", "fold_iteration/invariant_point_attention/kv_point_local/bias", "kvpb"},
        {"structureModule", "fold_iteration/invariant_point_attention/q_scalar/bias", "qsb"},
        {"structureModule", "fold_iteration/invariant_point_attention/q_scalar/weights", "qsw"},
    };
    checkEq(catchMsg([&] { (void)lf::weights::af2LeafLines(l7, s7, false); }),
            "invalid IPA head count H=0", "bad_H");

    // 9. Public helpers: rowMajor, replaceAll, af2SectionPrefixes
    check(lf::weights::replaceAll("a/b/a", "a", "xy") == "xy/b/xy", "replaceAll multi");
    check(lf::weights::replaceAll("unchanged", "z", "q") == "unchanged", "replaceAll miss");
    auto rm = lf::weights::rowMajor({2, 3, 4});
    check((rm == std::vector<long long>{12, 4, 1}), "rowMajor");
    auto px = lf::weights::af2SectionPrefixes(true);
    check(px.at("templateEmbedding") == "evoformer/", "af2SectionPrefixes multimer");
    auto px0 = lf::weights::af2SectionPrefixes(false);
    check(px0.at("templateEmbedding") == "evoformer/template_embedding/", "af2SectionPrefixes monomer");
  }

  // Edge case: left_projection/ with NO leading slash in key (empty confidenceHeads prefix).
  {
    Shapes sh;
    sh.shape["lp"] = {4, 4};
    sh.shape["lp2"] = {4, 4};
    std::vector<Af2Leaf> leaves = {
        {"confidenceHeads", "triangle_multiplication_outgoingleft_projection/weights", "lp"},
        {"confidenceHeads", "triangle_multiplication_outgoingright_projection/weights", "lp2"},
    };
    auto lines = lf::weights::af2LeafLines(leaves, sh, false);
    const uint64_t hTri = fnv1aLines(lines);
    std::printf("CASE tri_ok lines=%zu fnv=%016llx\n", lines.size(), static_cast<unsigned long long>(hTri));
    check(lines.size() == 17 && hTri == 0x85c99ee020ee4c0eULL, "tri_ok slashless left_projection mismatch");
  }

  std::printf("ALL_PARITY_CHECKS_OK\n");
}

void runBench() {
  Shapes mono = makeCheckpoint(false, true, true, false, 48, 4);
  Shapes multi = makeCheckpoint(true, true, false, false, 48, 4);
  auto timeCase = [](const char* label, const Shapes& sh, int warm, int reps) {
    volatile size_t sink = 0;
    for (int i = 0; i < warm; ++i) sink = lf::weights::af2BlobWeightLines(sh).size();
    std::vector<double> ts;
    ts.reserve(reps);
    for (int i = 0; i < reps; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      auto lines = lf::weights::af2BlobWeightLines(sh);
      sink = lines.size();
      auto t1 = std::chrono::steady_clock::now();
      ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    std::printf("BENCH %s=%.3f ms (lines=%zu)\n", label, ts[ts.size() / 2], static_cast<size_t>(sink));
  };
  timeCase("monomer_48", mono, 3, 21);
  timeCase("multimer_48", multi, 3, 21);
}

}  // namespace

int main(int argc, char** argv) {
  bool dump = false, bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dump") == 0) dump = true;
    else if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  }
  testAllCases(dump);
  if (bench) runBench();
  return 0;
}
