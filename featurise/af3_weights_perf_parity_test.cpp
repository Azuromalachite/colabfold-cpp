#include "af3_weights.h"

#include <cassert>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lf::weights;

static uint64_t fnv1aLines(const std::vector<std::string>& lines) {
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

static void add(Shapes& s, const std::string& name, std::initializer_list<long long> dims) {
  s.shape[name] = dims;
}

static void addPairTrack(Shapes& s, const std::string& root, long long B, long long C, long long H = 4, long long D = 32,
                         bool triBias = false, bool pairAttn = true, bool attnBias = false, bool attnTrans = false) {
  for (const char* dir : {"triangle_multiplication_outgoing/", "triangle_multiplication_incoming/"}) {
    const std::string p = root + "/" + dir;
    add(s, p + "left_norm_input/scale", {B, C});
    add(s, p + "left_norm_input/offset", {B, C});
    add(s, p + "projection/weights", {B, C, 2 * C});
    add(s, p + "gate/weights", {B, C, 2 * C});
    add(s, p + "center_norm/scale", {B, C});
    add(s, p + "center_norm/offset", {B, C});
    add(s, p + "output_projection/weights", {B, C, C});
    add(s, p + "gating_linear/weights", {B, C, C});
    if (triBias) {
      add(s, p + "projection/bias", {B, 2 * C});
      add(s, p + "gate/bias", {B, 2 * C});
      add(s, p + "output_projection/bias", {B, C});
      add(s, p + "gating_linear/bias", {B, C});
    }
  }
  if (pairAttn) {
    for (const char* w : {"pair_attention1/", "pair_attention2/"}) {
      const std::string p = root + "/" + w;
      add(s, p + "act_norm/scale", {B, C});
      add(s, p + "act_norm/offset", {B, C});
      add(s, p + "pair_bias_projection/weights", {B, C, H});
      add(s, p + "q_projection/weights", {B, H, D, C});
      add(s, p + "k_projection/weights", {B, H, D, C});
      add(s, p + "v_projection/weights", {B, H, D, C});
      add(s, p + "gating_query/weights", {B, C, H, D});
      add(s, p + "output_projection/weights", {B, H, D, C});
      if (attnBias) {
        add(s, p + "gating_query/bias", {B, H, D});
        add(s, p + "output_projection/bias", {B, C});
      }
      if (attnTrans) {
        add(s, p + "output_projection_transposed/weights", {B, H, D, C});
      }
    }
  }
  add(s, root + "/pair_transition/input_layer_norm/scale", {B, C});
  add(s, root + "/pair_transition/input_layer_norm/offset", {B, C});
  add(s, root + "/pair_transition/transition1/weights", {B, C, 8 * C});
  add(s, root + "/pair_transition/transition2/weights", {B, 4 * C, C});
}

static void addMsaBlock(Shapes& s, const std::string& root, long long B, long long Cm, long long Cz,
                        bool opmBias = false, bool opmProdNorm = false, long long prodNormW = 32) {
  addPairTrack(s, root, B, Cz, 4, 32);
  add(s, root + "/outer_product_mean/layer_norm_input/scale", {B, Cm});
  add(s, root + "/outer_product_mean/layer_norm_input/offset", {B, Cm});
  add(s, root + "/outer_product_mean/left_projection/weights", {B, Cm, 32});
  add(s, root + "/outer_product_mean/right_projection/weights", {B, Cm, 32});
  if (opmBias) {
    add(s, root + "/outer_product_mean/left_projection/bias", {B, 32});
    add(s, root + "/outer_product_mean/right_projection/bias", {B, 32});
  }
  add(s, root + "/outer_product_mean/output_w", {B, 32 * 32, Cz});
  add(s, root + "/outer_product_mean/output_b", {B, Cz});
  if (opmProdNorm) {
    add(s, root + "/outer_product_mean/product_norm/scale", {B, prodNormW});
    add(s, root + "/outer_product_mean/product_norm/offset", {B, prodNormW});
  }
  add(s, root + "/msa_attention1/act_norm/scale", {B, Cm});
  add(s, root + "/msa_attention1/act_norm/offset", {B, Cm});
  add(s, root + "/msa_attention1/pair_norm/scale", {B, Cz});
  add(s, root + "/msa_attention1/pair_norm/offset", {B, Cz});
  add(s, root + "/msa_attention1/pair_logits/weights", {B, Cz, 8});
  add(s, root + "/msa_attention1/v_projection/weights", {B, Cm, 8, 8});
  add(s, root + "/msa_attention1/gating_query/weights", {B, Cm, 8, 8});
  add(s, root + "/msa_attention1/output_projection/weights", {B, 8, 8, Cm});
  add(s, root + "/msa_transition/input_layer_norm/scale", {B, Cm});
  add(s, root + "/msa_transition/input_layer_norm/offset", {B, Cm});
  add(s, root + "/msa_transition/transition1/weights", {B, Cm, 8 * Cm});
  add(s, root + "/msa_transition/transition2/weights", {B, 4 * Cm, Cm});
}

static void addPfBlock(Shapes& s, const std::string& root, long long B, long long Cs, long long Cz,
                       long long H = 4, long long D = 32, bool triBias = false, bool pairAttn = true,
                       bool attnBias = false, bool attnTrans = false) {
  addPairTrack(s, root, B, Cz, H, D, triBias, pairAttn, attnBias, attnTrans);
  add(s, root + "/single_pair_logits_norm/scale", {B, Cz});
  add(s, root + "/single_pair_logits_norm/offset", {B, Cz});
  add(s, root + "/single_pair_logits_projection/weights", {B, Cz, 16});
  add(s, root + "/single_attention_layer_norm/scale", {B, Cs});
  add(s, root + "/single_attention_layer_norm/offset", {B, Cs});
  add(s, root + "/single_attention_q_projection/weights", {B, Cs, 16, Cs / 16});
  add(s, root + "/single_attention_q_projection/bias", {B, 16, Cs / 16});
  add(s, root + "/single_attention_k_projection/weights", {B, Cs, 16, Cs / 16});
  add(s, root + "/single_attention_v_projection/weights", {B, Cs, 16, Cs / 16});
  add(s, root + "/single_attention_gating_query/weights", {B, Cs, 16, Cs / 16});
  add(s, root + "/single_attention_transition2/weights", {B, 16, Cs / 16, Cs});
  add(s, root + "/single_transition/input_layer_norm/scale", {B, Cs});
  add(s, root + "/single_transition/input_layer_norm/offset", {B, Cs});
  add(s, root + "/single_transition/transition1/weights", {B, Cs, 8 * Cs});
  add(s, root + "/single_transition/transition2/weights", {B, 4 * Cs, Cs});
}

static void addAtomBlock(Shapes& s, const std::string& root, long long B, long long C, long long H, long long D,
                         long long seqC, bool chai, bool shiftBias, bool qkLn, bool ffwAToB) {
  auto dims = [&](long long a, long long b = -1, long long c = -1) -> std::vector<long long> {
    std::vector<long long> v{B, a};
    if (b >= 0) v.push_back(b);
    if (c >= 0) v.push_back(c);
    return v;
  };
  auto put = [&](const std::string& leaf, std::vector<long long> d) { s.shape[root + leaf] = std::move(d); };
  if (!chai) {
    put("qsingle_cond_layer_norm/scale", dims(seqC));
    put("qsingle_cond_scale/bias", dims(C));
    put("ksingle_cond_layer_norm/scale", dims(seqC));
    put("ksingle_cond_scale/bias", dims(C));
    put("gating_query/weights", dims(C, H, D));
    put("transition2/weights", dims(H, D, C));
    put("ffw_single_cond_layer_norm/scale", dims(seqC));
    put("ffw_single_cond_scale/bias", dims(C));
  }
  put("qsingle_cond_scale/weights", dims(seqC, C));
  put("qsingle_cond_bias/weights", dims(seqC, C));
  put("ksingle_cond_scale/weights", dims(seqC, C));
  put("ksingle_cond_bias/weights", dims(seqC, C));
  if (shiftBias) {
    put("qsingle_cond_bias/bias", dims(C));
    put("ksingle_cond_bias/bias", dims(C));
    put("ffw_single_cond_bias/bias", dims(C));
  }
  put("q_projection/weights", dims(C, H, D));
  put("q_projection/bias", dims(H, D));
  put("k_projection/weights", dims(C, H, D));
  put("v_projection/weights", dims(C, H, D));
  if (qkLn) {
    put("query_layer_norm/scale", dims(H, D));
    put("query_layer_norm/offset", dims(H, D));
    put("key_layer_norm/scale", dims(H, D));
    put("key_layer_norm/offset", dims(H, D));
  }
  put("adaptive_zero_cond/weights", dims(seqC, C));
  put("adaptive_zero_cond/bias", dims(C));
  put("ffw_single_cond_scale/weights", dims(seqC, C));
  put("ffw_single_cond_bias/weights", dims(seqC, C));
  put("ffw_transition1/weights", dims(C, 4 * C));
  if (ffwAToB) put("ffw_a_to_b/weights", dims(C, 2 * C));
  put("ffw_transition2/weights", dims(2 * C, C));
  put("ffw_adaptive_zero_cond/weights", dims(seqC, C));
  put("ffw_adaptive_zero_cond/bias", dims(C));
}

static Shapes makeBundle(const std::string& family, bool withAffinity = false, bool chaiStraight = true,
                         bool wideDn = false, bool withRnaTemplate = false, bool withHelicoShift = false,
                         bool splitSuffix = true, long long opmProdNormW = 32, bool oddChaiPci = false) {
  Dialect d = dialectNamed(family);
  const bool dde = d.is("structuralTokens");
  const bool splitPair = d.is("splitPairConditioning");
  const bool projRelpos = d.is("projectedRelpos");
  const bool chai = d.is("chaiAtomStack");
  const bool chaiCond = d.is("chaiDiffusionConditioning");
  const bool perBlockPair = d.is("perBlockPairLayerNorm");
  const bool atomPerBlock = d.is("perBlockAtomPairLayerNorm");
  const bool hasMixer = d.is("pairMixer");
  const bool distBias = d.is("distogramBias");
  const bool mlpDist = d.is("mlpDistogram");
  const bool noTmpl = d.is("noTemplateEmbedder");
  const bool fusedTmpl = d.defined("fusedTemplateEmbedder") && d.is("fusedTemplateEmbedder");
  const bool dnClass = d.is("targetDnClass");
  const bool hf3 = (family == "helixfold3");
  const bool boltz2 = (family == "boltz2");
  const bool isAf3 = (d.t->name == "alphafold3");

  const long long Cs = (family == "opendde_v2") ? 512 : 384;
  const long long Cz = (family == "opendde_v2") ? 512 : 128;
  const long long CzPf = hasMixer ? 64 : Cz;
  const long long Cm = 64;
  const long long tfW = (dnClass && wideDn) ? 449 : 447;
  const long long pfBlocks = 48;
  const long long msaBlocks = 4;
  const long long confBlocks = 4;
  const long long superBlocks = 6;

  Shapes s;
  add(s, EVO + "/~_relative_encoding/position_activations/weights", {139, Cz});
  add(s, EVO + "/single_activations/weights", {tfW, Cs});
  add(s, EVO + "/extra_msa_target_feat/weights", {tfW, Cm});
  add(s, EVO + "/left_single/weights", {tfW, Cz});
  add(s, EVO + "/right_single/weights", {tfW, Cz});
  add(s, EVO + "/prev_embedding_layer_norm/scale", {Cz});
  add(s, EVO + "/prev_embedding_layer_norm/offset", {Cz});
  add(s, EVO + "/prev_embedding/weights", {Cz, Cz});
  add(s, EVO + "/msa_activations/weights", {34, Cm});
  add(s, EVO + "/prev_single_embedding_layer_norm/scale", {Cs});
  add(s, EVO + "/prev_single_embedding_layer_norm/offset", {Cs});
  add(s, EVO + "/prev_single_embedding/weights", {Cs, Cs});
  add(s, EVO + "/bond_embedding/weights", {1, Cz});
  if (hf3) {
    add(s, EVO + "/~_relative_encoding/position_activations/bias", {Cz});
    add(s, EVO + "/msa_activations/bias", {Cm});
    add(s, EVO + "/hf3_dn_msa", {1, Cm});
  }
  if (chai) {
    add(s, EVO + "/chai1_chain_entity", {4, Cz});
    add(s, EVO + "/chai1_bond_trunk/weights", {8, Cz});
    add(s, EVO + "/chai1_restraint_trunk/weights", {4, Cz});
    if (chaiStraight) add(s, "__meta__/__convention__", {1});
  }
  if (family == "helico") add(s, "contact_conditioning/weights", {3, Cz});
  if (boltz2) {
    add(s, EVO + "/boltz2_dn_msa", {1, Cm});
    add(s, EVO + "/token_bonds_type_embed/weights", {8, Cz});
    add(s, EVO + "/contact_encoding_unspecified", {Cz});
    add(s, EVO + "/contact_encoding_unselected", {Cz});
    add(s, EVO + "/contact_fourier/weights", {1, 32});
    add(s, EVO + "/contact_fourier/bias", {32});
    add(s, EVO + "/contact_encoder/weights", {64, Cz});
    add(s, EVO + "/contact_encoder/bias", {Cz});
  }

  if (!noTmpl) {
    if (fusedTmpl) {
      add(s, TEMPLATE + "/z_norm/scale", {Cz});
      add(s, TEMPLATE + "/z_norm/offset", {Cz});
      add(s, TEMPLATE + "/z_proj/weights", {Cz, 64});
      add(s, TEMPLATE + "/a_proj/weights", {108, 64});
      add(s, TEMPLATE + "/v_norm/scale", {64});
      add(s, TEMPLATE + "/v_norm/offset", {64});
      add(s, TEMPLATE + "/u_proj/weights", {64, Cz});
      addPairTrack(s, TEMPLATE_FUSED_STACK, 2, 64, 4, 16, hf3);
    } else {
      add(s, TEMPLATE_SINGLE + "/query_embedding_norm/scale", {Cz});
      add(s, TEMPLATE_SINGLE + "/query_embedding_norm/offset", {Cz});
      add(s, TEMPLATE_SINGLE + "/output_layer_norm/scale", {64});
      add(s, TEMPLATE_SINGLE + "/output_layer_norm/offset", {64});
      add(s, TEMPLATE + "/output_linear/weights", {64, Cz});
      for (int k = 0; k < 9; ++k)
        add(s, TEMPLATE_SINGLE + "/template_pair_embedding_" + std::to_string(k) + "/weights", {10, 64});
      addPairTrack(s, TEMPLATE_STACK, 2, 64, 4, 16, hf3);
    }
  }
  if (withRnaTemplate) {
    const std::string R = EVO + "/rna_template_embedding";
    add(s, R + "/linear_s_row/weights", {447, 128});
    add(s, R + "/linear_s_col/weights", {447, 128});
    add(s, R + "/linear_d/weights", {39, 128});
    add(s, R + "/linear_d_raw/weights", {1, 128});
    add(s, R + "/output_layer_norm/scale", {128});
    add(s, R + "/output_layer_norm/offset", {128});
    add(s, R + "/output_linear/weights", {128, 128});
    addPairTrack(s, R + "/__layer_stack_no_per_layer/rna_template_pairformer", 2, 128, 4, 32);
  }

  addMsaBlock(s, MSA_STACK, msaBlocks, Cm, Cz, hf3, boltz2, opmProdNormW);
  if (hasMixer) {
    addPfBlock(s, PAIRMIXER, 8, Cs, Cz, 4, 32, false, false);
    add(s, EVO + "/trunk_pair_in/weights", {Cz, CzPf});
    add(s, EVO + "/trunk_pair_out/weights", {CzPf, Cz});
    addPfBlock(s, PAIRFORMER_AFTER_MIXER, pfBlocks, Cs, CzPf, 4, 16);
  } else {
    addPfBlock(s, PAIRFORMER, pfBlocks, Cs, Cz, 4, Cz / 4, hf3, true, hf3, hf3);
  }

  add(s, "diffuser/distogram_head/half_logits/weights", {mlpDist ? 256 : Cz, 64});
  if (distBias) add(s, "diffuser/distogram_head/half_logits/bias", {64});
  if (mlpDist) {
    add(s, "diffuser/distogram_head/input_layer_norm/scale", {Cz});
    add(s, "diffuser/distogram_head/input_layer_norm/offset", {Cz});
    add(s, "diffuser/distogram_head/hidden/weights", {Cz, 256});
    add(s, "diffuser/distogram_head/hidden/bias", {256});
  }

  const long long seqC = 2 * Cs;
  add(s, HEAD + "/single_cond_embedding_norm/scale", {seqC});
  add(s, HEAD + "/single_cond_embedding_norm/offset", {seqC});
  add(s, HEAD + "/single_cond_embedding_projection/weights", {seqC, 768});
  add(s, HEAD + "/output_norm/scale", {768});
  add(s, HEAD + "/output_norm/offset", {768});
  const long long pci0 = (splitPair || chaiCond) ? (2 * Cz + (oddChaiPci ? 1 : 0)) : (projRelpos ? Cz + 128 : Cz + 139);
  add(s, HEAD + "/pair_cond_initial_norm/scale", {pci0});
  add(s, HEAD + "/pair_cond_initial_norm/offset", {pci0});
  add(s, HEAD + "/pair_cond_initial_projection/weights", {pci0, Cz});
  if (splitPair) {
    add(s, HEAD + "/z_trunk_norm/scale", {Cz});
    add(s, HEAD + "/z_trunk_norm/offset", {Cz});
    add(s, HEAD + "/z_trunk_projection/weights", {Cz, Cz});
    add(s, HEAD + "/relpe_projection/weights", {139, Cz});
  } else if (projRelpos) {
    add(s, HEAD + "/relpe_projection/weights", {139, 128});
  }
  for (const char* tr : {"pair_transition_0", "pair_transition_1"}) {
    add(s, HEAD + "/" + tr + "ffw_layer_norm/scale", {Cz});
    add(s, HEAD + "/" + tr + "ffw_layer_norm/offset", {Cz});
    add(s, HEAD + "/" + tr + "ffw_transition1/weights", {Cz, 4 * Cz});
    add(s, HEAD + "/" + tr + "ffw_transition2/weights", {2 * Cz, Cz});
  }
  if (chaiCond) {
    add(s, HEAD + "/pair_cond_final_norm/scale", {Cz});
    add(s, HEAD + "/pair_cond_final_norm/offset", {Cz});
    add(s, HEAD + "/single_cond_final_norm/scale", {seqC});
    add(s, HEAD + "/single_cond_final_norm/offset", {seqC});
    add(s, "diffuser/chai1_structure_token_pair/weights", {10, Cz});
    add(s, "diffuser/chai1_structure_token_pair/bias", {Cz});
    add(s, "diffuser/chai1_structure_bond/weights", {8, Cz});
  }
  add(s, HEAD + "/single_cond_initial_norm/scale", {Cs + tfW});
  add(s, HEAD + "/single_cond_initial_norm/offset", {Cs + tfW});
  add(s, HEAD + "/single_cond_initial_projection/weights", {Cs + tfW, seqC});
  for (const char* tr : {"single_transition_0", "single_transition_1"}) {
    add(s, HEAD + "/" + tr + "ffw_layer_norm/scale", {seqC});
    add(s, HEAD + "/" + tr + "ffw_layer_norm/offset", {seqC});
    add(s, HEAD + "/" + tr + "ffw_transition1/weights", {seqC, 4 * seqC});
    add(s, HEAD + "/" + tr + "ffw_transition2/weights", {2 * seqC, seqC});
  }
  if (!isAf3) {
    add(s, HEAD + "/fourier_embedding_weight", {256});
    add(s, HEAD + "/fourier_embedding_bias", {256});
  }
  add(s, HEAD + "/noise_embedding_initial_norm/scale", {256});
  add(s, HEAD + "/noise_embedding_initial_norm/offset", {256});
  add(s, HEAD + "/noise_embedding_initial_projection/weights", {256, seqC});

  const std::string sn = stackName(perBlockPair);
  const std::string tx = txStackFor(perBlockPair);
  if (perBlockPair) {
    add(s, TX + "/" + sn + "/" + sn + "/pair_logits_projection/weights", {superBlocks, 4, Cz, 16});
    add(s, TX + "/" + sn + "/" + sn + "/pair_input_layer_norm/scale", {superBlocks, 4, Cz});
  } else {
    add(s, TX + "/" + sn + "/pair_logits_projection/weights", {superBlocks, Cz, 16});
    add(s, TX + "/pair_input_layer_norm/scale", {Cz});
  }
  add(s, tx + "q_projection/weights", {superBlocks, 4, 768, 16, 48});
  add(s, tx + "q_projection/bias", {superBlocks, 4, 16, 48});
  add(s, tx + "k_projection/weights", {superBlocks, 4, 768, 16, 48});
  add(s, tx + "v_projection/weights", {superBlocks, 4, 768, 16, 48});
  if (!chai) {
    add(s, tx + "single_cond_layer_norm/scale", {superBlocks, 4, seqC});
    add(s, tx + "single_cond_scale/bias", {superBlocks, 4, 768});
    add(s, tx + "gating_query/weights", {superBlocks, 4, 768, 16, 48});
    add(s, tx + "ffw_single_cond_layer_norm/scale", {superBlocks, 4, seqC});
    add(s, tx + "ffw_single_cond_scale/bias", {superBlocks, 4, 768});
  }
  add(s, tx + "single_cond_scale/weights", {superBlocks, 4, seqC, 768});
  add(s, tx + "single_cond_bias/weights", {superBlocks, 4, seqC, 768});
  if (withHelicoShift) {
    add(s, tx + "single_cond_bias/bias", {superBlocks, 4, 768});
    add(s, tx + "ffw_single_cond_bias/bias", {superBlocks, 4, 768});
  }
  add(s, tx + "transition2/weights", {superBlocks, 4, 16, 48, 768});
  add(s, tx + "adaptive_zero_cond/weights", {superBlocks, 4, seqC, 768});
  add(s, tx + "adaptive_zero_cond/bias", {superBlocks, 4, 768});
  add(s, tx + "ffw_single_cond_scale/weights", {superBlocks, 4, seqC, 768});
  add(s, tx + "ffw_single_cond_bias/weights", {superBlocks, 4, seqC, 768});
  add(s, tx + "ffw_transition1/weights", {superBlocks, 4, 768, 3072});
  add(s, tx + "ffw_transition2/weights", {superBlocks, 4, 1536, 768});
  add(s, tx + "ffw_adaptive_zero_cond/weights", {superBlocks, 4, seqC, 768});
  add(s, tx + "ffw_adaptive_zero_cond/bias", {superBlocks, 4, 768});
  if (boltz2) {
    add(s, tx + "query_layer_norm/scale", {superBlocks, 4, 16, 48});
    add(s, tx + "query_layer_norm/offset", {superBlocks, 4, 16, 48});
    add(s, tx + "key_layer_norm/scale", {superBlocks, 4, 16, 48});
    add(s, tx + "key_layer_norm/offset", {superBlocks, 4, 16, 48});
    add(s, tx + "ffw_a_to_b/weights", {superBlocks, 4, 768, 1536});
  }

  const std::string atomStack = atomPerBlock ? "/__layer_stack_no_per_layer" : "";
  for (const std::string& p : {ENCODER + atomStack, DECODER + atomStack}) {
    if (atomPerBlock) {
      add(s, p + "/pair_input_layer_norm/scale", {3, 16});
      add(s, p + "/pair_logits_projection/weights", {3, 16, 4});
    } else {
      add(s, p + "/pair_input_layer_norm/scale", {16});
      add(s, p + "/pair_logits_projection/weights", {16, 4});
    }
  }
  const std::string suf = splitSuffix ? "_1/weights" : "/weights";
  add(s, HEAD + "/diffusion_single_to_pair_cond_row" + suf, {128, 16});
  add(s, HEAD + "/diffusion_single_to_pair_cond_col" + suf, {128, 16});
  if (!chai) {
    add(s, HEAD + "/diffusion_embed_pair_offsets" + suf, {3, 16});
    add(s, HEAD + "/diffusion_embed_pair_distances" + suf, {1, 16});
    add(s, HEAD + "/diffusion_embed_pair_offsets_valid/weights", {1, 16});
  } else {
    add(s, HEAD + "/diffusion_embed_atom_pair_feat/weights", {6, 16});
    add(s, HEAD + "/diffusion_embed_atom_pair_feat/bias", {16});
  }
  add(s, HEAD + "/diffusion_pair_mlp_1/weights", {16, 16});
  add(s, HEAD + "/diffusion_pair_mlp_2/weights", {16, 16});
  if (!chai) add(s, HEAD + "/diffusion_pair_mlp_3/weights", {16, 16});
  add(s, HEAD + "/diffusion_lnorm_trunk_single_cond/scale", {Cs});
  add(s, HEAD + "/diffusion_lnorm_trunk_single_cond/offset", {Cs});
  add(s, HEAD + "/diffusion_embed_trunk_single_cond/weights", {Cs, 128});
  add(s, HEAD + "/diffusion_lnorm_trunk_pair_cond/scale", {Cz});
  add(s, HEAD + "/diffusion_lnorm_trunk_pair_cond/offset", {Cz});
  add(s, HEAD + "/diffusion_embed_trunk_pair_cond/weights", {Cz, 16});
  add(s, HEAD + "/diffusion_atom_positions_to_features/weights", {3, 128});
  add(s, HEAD + "/diffusion_project_atom_features_for_aggr/weights", {128, 768});
  add(s, HEAD + "/diffusion_project_token_features_for_broadcast/weights", {768, 128});
  add(s, HEAD + "/diffusion_atom_features_layer_norm/scale", {128});
  add(s, HEAD + "/diffusion_atom_features_layer_norm/offset", {128});
  add(s, HEAD + "/diffusion_atom_features_to_position_update/weights", {128, 3});
  if (chai) {
    add(s, HEAD + "/diffusion_post_atom_cond_layer_norm/scale", {128});
    add(s, HEAD + "/diffusion_post_atom_cond_layer_norm/offset", {128});
  }
  const std::string aSn = stackName(atomPerBlock);
  addAtomBlock(s, ENCODER + "/" + aSn + "/diffusion_atom_transformer_encoder", 3, 128, 4, 32, 128, chai, withHelicoShift, boltz2, boltz2);
  addAtomBlock(s, DECODER + "/" + aSn + "/diffusion_atom_transformer_decoder", 3, 128, 4, 32, 128, chai, withHelicoShift, boltz2, boltz2);

  for (const char* leaf : {"embed_ref_pos", "embed_ref_mask", "embed_ref_element", "embed_ref_charge", "embed_ref_atom_name"})
    add(s, HEAD + "/diffusion_" + leaf + "/weights", {4, 128});
  add(s, HEAD + "/diffusion_embed_atom_features_bias", {128});

  const std::string tRoot = "diffuser/evoformer_conditioning";
  const std::string tEnc = tRoot + "_atom_transformer_encoder";
  const std::string tStackRoot = atomPerBlock ? tEnc + "/__layer_stack_no_per_layer" : tEnc;
  if (atomPerBlock) {
    add(s, tStackRoot + "/pair_input_layer_norm/scale", {3, 16});
    add(s, tStackRoot + "/pair_logits_projection/weights", {3, 16, 4});
  } else {
    add(s, tStackRoot + "/pair_input_layer_norm/scale", {16});
    add(s, tStackRoot + "/pair_logits_projection/weights", {16, 4});
  }
  for (const char* leaf : {"embed_ref_pos", "embed_ref_mask", "embed_ref_element", "embed_ref_charge", "embed_ref_atom_name",
                           "pair_mlp_1", "pair_mlp_2", "project_atom_features_for_aggr"})
    add(s, tRoot + "_" + leaf + "/weights", {4, 128});
  add(s, tRoot + "_single_to_pair_cond_row" + suf, {4, 128});
  add(s, tRoot + "_single_to_pair_cond_col" + suf, {4, 128});
  add(s, tRoot + "_embed_atom_features_bias", {128});
  if (!chai) {
    add(s, tRoot + "_embed_pair_offsets" + suf, {3, 16});
    add(s, tRoot + "_embed_pair_distances" + suf, {1, 16});
    add(s, tRoot + "_embed_pair_offsets_valid/weights", {1, 16});
    add(s, tRoot + "_pair_mlp_3/weights", {16, 16});
  } else {
    add(s, tRoot + "_embed_atom_pair_feat/weights", {6, 16});
    add(s, tRoot + "_embed_atom_pair_feat/bias", {16});
  }
  addAtomBlock(s, tEnc + "/" + aSn + "/evoformer_conditioning_atom_transformer_encoder", 3, 128, 4, 32, 128, chai, withHelicoShift, boltz2, boltz2);
  if (boltz2) {
    for (const char* name : {"boltz2_res_type_encoding", "boltz2_msa_profile_encoding", "boltz2_mol_type_conditioning",
                             "boltz2_cyclic_conditioning", "boltz2_method_conditioning", "boltz2_modified_conditioning"})
      add(s, std::string("diffuser/") + name + "/weights", {33, Cs});
    add(s, "diffuser/boltz2_dn_res_type", {1, Cs});
    add(s, "diffuser/boltz2_dn_msa_profile", {1, Cs});
  }
  if (d.is("chaiTokenEmbedding")) {
    add(s, "diffuser/chai1_token_feature_embedding/weights", {tfW, Cs});
    add(s, "diffuser/chai1_token_feature_embedding/bias", {Cs});
    add(s, "diffuser/chai1_msa_profile_embedding/weights", {33, Cs});
    add(s, "diffuser/chai1_esm_embedding/weights", {2560, Cs});
    add(s, "diffuser/chai1_single_proj_in_trunk/weights", {Cs, Cs});
    add(s, "diffuser/chai1_single_proj_in_structure/weights", {Cs, Cs});
    add(s, "diffuser/chai1_token_dx", {Cs});
  }

  if (dde) {
    const std::string E = STRUCTURAL_EXPANDER + "/";
    add(s, E + "single_input_role_embedding", {16, tfW});
    add(s, E + "single_role_embedding", {16, Cs});
    add(s, E + "single_split_norm/scale", {Cs});
    add(s, E + "single_split_norm/offset", {Cs});
    add(s, E + "single_split_1/weights", {Cs, Cs});
    add(s, E + "single_split_2/weights", {Cs, Cs});
    add(s, E + "pair_block_proj", {Cz, Cz});
    for (const char* leaf : {"same_parent_embedding", "same_residue_twin_embedding", "prev_bb_chain_embedding",
                             "next_bb_chain_embedding", "role_pair_type_embedding", "attn_bias_same_parent",
                             "attn_bias_same_residue_twin", "attn_bias_prev_bb_chain", "attn_bias_next_bb_chain",
                             "attn_bias_role_pair_type"})
      add(s, E + leaf, {4, Cz});
    addPfBlock(s, STRUCTURAL_REFINER, 4, Cs, Cz, 4, Cz / 4);
    const std::string C = CONFIDENCE + "/";
    add(s, C + "input_strunk_ln/scale", {Cs});
    add(s, C + "input_strunk_ln/offset", {Cs});
    add(s, C + "linear_no_bias_s1/weights", {tfW, Cs});
    add(s, C + "linear_no_bias_s2/weights", {tfW, Cs});
    add(s, C + "linear_no_bias_d/weights", {64, Cz});
    add(s, C + "linear_no_bias_d_wo_onehot/weights", {1, Cz});
    add(s, C + "pae_ln/scale", {Cz});
    add(s, C + "pae_ln/offset", {Cz});
    add(s, C + "linear_no_bias_pae/weights", {Cz, 64});
    add(s, C + "pde_ln/scale", {Cz});
    add(s, C + "pde_ln/offset", {Cz});
    add(s, C + "linear_no_bias_pde/weights", {Cz, 64});
    add(s, C + "plddt_ln/scale", {Cs});
    add(s, C + "plddt_ln/offset", {Cs});
    add(s, C + "plddt_weight", {16, Cs, 50});
    add(s, C + "resolved_ln/scale", {Cs});
    add(s, C + "resolved_ln/offset", {Cs});
    add(s, C + "resolved_weight", {16, Cs, 2});
    addPfBlock(s, OPENDDE_CONFIDENCE_STACK, 4, Cs, Cz, 4, Cz / 4);
  } else if (hf3) {
    const std::string C = CONFIDENCE + "/";
    add(s, C + "hf3_single_norm/scale", {Cs + tfW});
    add(s, C + "hf3_single_norm/offset", {Cs + tfW});
    add(s, C + "left_target_feat_project/weights", {Cs + tfW, Cz});
    add(s, C + "left_target_feat_project/bias", {Cz});
    add(s, C + "right_target_feat_project/weights", {Cs + tfW, Cz});
    add(s, C + "right_target_feat_project/bias", {Cz});
    add(s, C + "distogram_feat_project/weights", {45, Cz});
    add(s, C + "distogram_feat_project/bias", {Cz});
    add(s, C + "logits_ln/scale", {Cz});
    add(s, C + "logits_ln/offset", {Cz});
    add(s, C + "pae_logits_ln/scale", {Cz});
    add(s, C + "pae_logits_ln/offset", {Cz});
    add(s, C + "left_half_distance_logits/weights", {Cz, 64});
    add(s, C + "left_half_distance_logits/bias", {64});
    add(s, C + "pae_logits/weights", {Cz, 64});
    add(s, C + "pae_logits/bias", {64});
    add(s, C + "hf3_single_ln/scale", {Cs});
    add(s, C + "hf3_single_ln/offset", {Cs});
    add(s, C + "hf3_plddt_logits/weights", {Cs, 50});
    add(s, C + "hf3_plddt_logits/bias", {50});
    add(s, C + "hf3_resolved_logits/weights", {Cs, 2});
    add(s, C + "hf3_resolved_logits/bias", {2});
    addPfBlock(s, CONFIDENCE_STACK, confBlocks, Cs, Cz, 4, Cz / 4, true, true, true, true);
    const std::string R = C + "confidence_";
    for (const char* leaf : {"single_to_pair_cond_row", "single_to_pair_cond_col", "embed_pair_offsets",
                             "embed_pair_distances", "embed_pair_offsets_valid", "pair_mlp_1", "pair_mlp_2", "pair_mlp_3",
                             "embed_trunk_single_cond", "embed_trunk_pair_cond", "atom_positions_to_features",
                             "embed_ref_pos", "embed_ref_mask", "embed_ref_element", "embed_ref_charge", "embed_ref_atom_name"})
      add(s, R + leaf + "/weights", {4, 16});
    add(s, R + "project_atom_features_for_aggr/weights", {128, Cs});
    add(s, R + "lnorm_trunk_single_cond/scale", {Cs});
    add(s, R + "lnorm_trunk_single_cond/offset", {Cs});
    add(s, R + "lnorm_trunk_pair_cond/scale", {Cz});
    add(s, R + "lnorm_trunk_pair_cond/offset", {Cz});
    add(s, R + "embed_atom_features_bias", {128});
    add(s, R + "project_token_features_for_broadcast/weights", {Cs, 128});
    add(s, R + "atom_features_layer_norm/scale", {128});
    add(s, R + "atom_features_layer_norm/offset", {128});
    const std::string er = C + "confidence_atom_transformer_encoder", dr = C + "confidence_atom_transformer_decoder";
    for (const std::string& p : {er, dr}) {
      add(s, p + "/pair_input_layer_norm/scale", {16});
      add(s, p + "/pair_logits_projection/weights", {16, 4});
    }
    addAtomBlock(s, er + "/__layer_stack_with_per_layer/confidence_atom_transformer_encoder", 3, 128, 4, 32, 128, false, false, false, false);
    addAtomBlock(s, dr + "/__layer_stack_with_per_layer/confidence_atom_transformer_decoder", 3, 128, 4, 32, 128, false, false, false, false);
  } else if (boltz2) {
    const std::string R = CONFIDENCE + "/~_boltz2_reembed/";
    add(s, R + "s_inputs_norm/scale", {tfW});
    add(s, R + "s_inputs_norm/offset", {tfW});
    add(s, R + "s_norm/scale", {Cs});
    add(s, R + "s_norm/offset", {Cs});
    add(s, R + "s_input_to_s/weights", {tfW, Cs});
    add(s, R + "z_norm/scale", {Cz});
    add(s, R + "z_norm/offset", {Cz});
    add(s, R + "rel_pos_project/weights", {139, Cz});
    add(s, R + "token_bonds_project/weights", {1, Cz});
    add(s, R + "token_bonds_type_embed/weights", {8, Cz});
    add(s, CONFIDENCE + "/contact_encoding_unspecified", {Cz});
    add(s, CONFIDENCE + "/contact_encoding_unselected", {Cz});
    add(s, R + "contact_fourier/weights", {1, 32});
    add(s, R + "contact_fourier/bias", {32});
    add(s, R + "contact_encoder/weights", {64, Cz});
    add(s, R + "contact_encoder/bias", {Cz});
    add(s, R + "left_target_feat_project/weights", {tfW, Cz});
    add(s, R + "right_target_feat_project/weights", {tfW, Cz});
    add(s, R + "s_to_z_prod_in1/weights", {Cs, 32});
    add(s, R + "s_to_z_prod_in2/weights", {Cs, 32});
    add(s, R + "s_to_z_prod_out/weights", {32, Cz});
    add(s, R + "distogram_feat_project/weights", {64, Cz});
    addPfBlock(s, CONFIDENCE_STACK, confBlocks, Cs, Cz);
    add(s, CONFIDENCE + "/input_single_norm/scale", {Cs});
    add(s, CONFIDENCE + "/input_single_norm/offset", {Cs});
    add(s, CONFIDENCE + "/logits_ln/scale", {Cz});
    add(s, CONFIDENCE + "/logits_ln/offset", {Cz});
    add(s, CONFIDENCE + "/pae_logits_ln/scale", {Cz});
    add(s, CONFIDENCE + "/pae_logits_ln/offset", {Cz});
    add(s, CONFIDENCE + "/plddt_logits_ln/scale", {Cs});
    add(s, CONFIDENCE + "/plddt_logits_ln/offset", {Cs});
    add(s, CONFIDENCE + "/experimentally_resolved_ln/scale", {Cs});
    add(s, CONFIDENCE + "/experimentally_resolved_ln/offset", {Cs});
    add(s, CONFIDENCE + "/left_half_distance_logits/weights", {Cz, 64});
    add(s, CONFIDENCE + "/pae_logits/weights", {Cz, 64});
    add(s, CONFIDENCE + "/inter_half_distance_logits/weights", {Cz, 64});
    add(s, CONFIDENCE + "/pae_inter_logits/weights", {Cz, 64});
    add(s, CONFIDENCE + "/plddt_logits/weights", {Cs, 50});
    add(s, CONFIDENCE + "/experimentally_resolved_logits/weights", {Cs, 2});
  } else {
    const std::string R = CONFIDENCE + "/~_embed_features/";
    add(s, R + "left_target_feat_project/weights", {tfW, Cz});
    add(s, R + "right_target_feat_project/weights", {tfW, Cz});
    add(s, R + "distogram_feat_project/weights", {64, Cz});
    if (family == "rosettafold3") {
      add(s, R + "distance_feat_project/weights", {16, Cz});
      add(s, R + "left_target_feat_project_absent/weights", {2, Cz});
      add(s, R + "right_target_feat_project_absent/weights", {2, Cz});
    }
    addPfBlock(s, CONFIDENCE_STACK, confBlocks, Cs, Cz);
    add(s, CONFIDENCE + "/plddt_logits_ln/scale", {Cs});
    add(s, CONFIDENCE + "/left_half_distance_logits/weights", {Cz, 64});
    add(s, CONFIDENCE + "/pae_logits/weights", {Cz, 64});
    add(s, CONFIDENCE + "/plddt_logits/weights", {Cs, 50});
    add(s, CONFIDENCE + "/experimentally_resolved_logits/weights", {Cs, 2});
  }

  if (withAffinity) {
    for (int m = 1; m <= 2; ++m) {
      const std::string stack = (m == 1) ? AFFINITY_STACK1 : AFFINITY_STACK2;
      const std::string scope = (m == 1) ? "diffuser/affinity/affinity_module1" : "diffuser/affinity2/affinity_module2";
      addPairTrack(s, stack, 4, Cz);
      add(s, scope + "/boundaries", {63});
      add(s, scope + "/dist_bin_pairwise_embed/weights", {64, Cz});
      add(s, scope + "/s_to_z_prod_in1/weights", {Cs, Cz});
      add(s, scope + "/s_to_z_prod_in2/weights", {Cs, Cz});
      add(s, scope + "/z_linear/weights", {Cz, Cz});
      add(s, scope + "/z_norm/scale", {Cz});
      add(s, scope + "/z_norm/offset", {Cz});
      add(s, scope + "/pairwise_conditioner/init_norm/scale", {2 * Cz});
      add(s, scope + "/pairwise_conditioner/init_norm/offset", {2 * Cz});
      add(s, scope + "/pairwise_conditioner/init_proj/weights", {2 * Cz, Cz});
      for (int t = 0; t < 2; ++t) {
        const std::string tr = scope + "/pairwise_conditioner/transitions." + std::to_string(t);
        add(s, tr + "/input_layer_norm/scale", {Cz});
        add(s, tr + "/input_layer_norm/offset", {Cz});
        add(s, tr + "/transition1/weights", {Cz, 4 * Cz});
        add(s, tr + "/transition2/weights", {2 * Cz, Cz});
      }
      const std::string h = scope + "/affinity_heads/";
      add(s, h + "out_mlp0/weights", {Cz, Cz}); add(s, h + "out_mlp0/bias", {Cz});
      add(s, h + "out_mlp2/weights", {Cz, Cz}); add(s, h + "out_mlp2/bias", {Cz});
      for (int layer : {0, 2, 4}) {
        add(s, h + "pred_value_" + std::to_string(layer) + "/weights", {Cz, Cz});
        add(s, h + "pred_value_" + std::to_string(layer) + "/bias", {Cz});
        add(s, h + "pred_score_" + std::to_string(layer) + "/weights", {Cz, Cz});
        add(s, h + "pred_score_" + std::to_string(layer) + "/bias", {Cz});
      }
      add(s, h + "logits_binary/weights", {Cz, 1});
      add(s, h + "logits_binary/bias", {1});
    }
  }

  if (dnClass && !wideDn) {
    const std::string rec = dde ? "opendde_dn" : "protenix_dn";
    if (dde) {
      for (const std::string& sc : {EVO + "/single_activations", EVO + "/extra_msa_target_feat",
                                    CONFIDENCE + "/linear_no_bias_s1", CONFIDENCE + "/linear_no_bias_s2"})
        add(s, sc + "/" + rec, {2, s.shape[sc + "/weights"][1]});
      add(s, STRUCTURAL_EXPANDER + "/" + rec, {s.shape[STRUCTURAL_EXPANDER + "/single_input_role_embedding"][0], 2});
    } else {
      for (const std::string& sc : {EVO + "/single_activations", EVO + "/left_single", EVO + "/right_single",
                                    EVO + "/extra_msa_target_feat",
                                    CONFIDENCE + "/~_embed_features/left_target_feat_project",
                                    CONFIDENCE + "/~_embed_features/right_target_feat_project"})
        add(s, sc + "/" + rec, {2, s.shape[sc + "/weights"][1]});
    }
  }
  return s;
}

template <class Fn>
static void expectThrowsContains(Fn&& fn, const std::string& needle, const char* label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error& e) {
    threw = true;
    if (std::string(e.what()).find(needle) == std::string::npos) {
      std::cerr << "FAIL [" << label << "]: expected \"" << needle << "\", got \"" << e.what() << "\"\n";
      std::exit(1);
    }
  }
  if (!threw) {
    std::cerr << "FAIL [" << label << "]: did not throw\n";
    std::exit(1);
  }
}

struct Case {
  std::string label;
  std::string family;
  Shapes shapes;
};

int main(int argc, char** argv) {
  int iters = 100;
  bool benchOnly = false;
  bool dumpHashes = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--bench")) benchOnly = true;
    else if (!std::strcmp(argv[i], "--dump-hashes")) dumpHashes = true;
    else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::stoi(argv[++i]);
  }

  std::vector<Case> cases;
  cases.push_back({"alphafold3", "alphafold3", makeBundle("alphafold3")});
  cases.push_back({"alphafold3_nosuf", "alphafold3", makeBundle("alphafold3", false, true, false, false, false, false)});
  cases.push_back({"openbind0", "openbind0", makeBundle("openbind0")});
  cases.push_back({"openfold3", "openfold3", makeBundle("openfold3")});
  cases.push_back({"boltz2", "boltz2", makeBundle("boltz2", false)});
  cases.push_back({"boltz2_aff", "boltz2", makeBundle("boltz2", true)});
  cases.push_back({"boltz2_frac_grp", "boltz2", makeBundle("boltz2", false, true, false, false, false, true, 30)});
  cases.push_back({"intellifold2", "intellifold2", makeBundle("intellifold2")});
  cases.push_back({"rosettafold3", "rosettafold3", makeBundle("rosettafold3")});
  cases.push_back({"chai1_straight", "chai1", makeBundle("chai1", false, true)});
  cases.push_back({"chai1_crossed", "chai1", makeBundle("chai1", false, false)});
  cases.push_back({"chai1_odd_pci", "chai1", makeBundle("chai1", false, true, false, false, false, true, 32, true)});
  cases.push_back({"protenix2", "protenix2", makeBundle("protenix2", false, true, false)});
  cases.push_back({"protenix2_wide", "protenix2", makeBundle("protenix2", false, true, true)});
  cases.push_back({"protenix1", "protenix1", makeBundle("protenix1", false, true, false)});
  cases.push_back({"mol1", "mol1", makeBundle("mol1", false, true, false)});
  cases.push_back({"opendde", "opendde", makeBundle("opendde", false, true, false)});
  cases.push_back({"opendde_wide", "opendde", makeBundle("opendde", false, true, true)});
  cases.push_back({"opendde_v2", "opendde_v2", makeBundle("opendde_v2", false, true, false)});
  cases.push_back({"helico", "helico", makeBundle("helico", false, true, false, false, true)});
  cases.push_back({"nucleo1", "nucleo1", makeBundle("nucleo1", false, true, false, false)});
  cases.push_back({"nucleo1_rnatmpl", "nucleo1", makeBundle("nucleo1", false, true, false, true)});
  cases.push_back({"helixfold3", "helixfold3", makeBundle("helixfold3", false, true, true)});

  // Run parity + edge checks unless --bench is passed.
  uint64_t totalHash = 14695981039346656037ULL;
  size_t totalLines = 0;
  for (const auto& c : cases) {
    auto lines = af3WeightLines(c.family, c.shapes);
    uint64_t h = fnv1aLines(lines);
    totalLines += lines.size();
    totalHash ^= h;
    totalHash *= 1099511628211ULL;
    if (dumpHashes) {
      std::cout << c.label << " shapes=" << c.shapes.shape.size()
                << " lines=" << lines.size() << " hash=" << std::hex << h << std::dec << "\n";
    }
  }

  if (!benchOnly) {
    auto check = [](bool ok, const char* msg) {
      if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
      }
    };
    int checks = 0;
    // Direct Walk & Dialect API checks
    {
      Dialect d = dialectNamed("alphafold3");
      check(d.defined("distogramBias"), "dialect defined(distogramBias)");
      check(!d.is("distogramBias"), "dialect !is(distogramBias)");
      check(d.value("distogramBias") == "false", "dialect value(distogramBias)");
      ++checks;

      Shapes s;
      add(s, "w/mat", {2, 3});
      add(s, "w/dn", {2, 3});
      add(s, "w/stk", {4, 2, 5});
      add(s, "w/scalar", {});
      s.appended["w/mat"] = {"w/dn", 2, 3, false};
      Walk w(s);
      w.num("m.zero", -0.0);
      w.num("m.int", 42.0);
      w.num("m.frac", 1.5);
      w.num("m.big", 1e25);
      w.flag("m.t", true);
      w.flag("m.f", false);
      w.whole("w.app", "w/mat");
      w.whole("w.sc", "w/scalar");
      w.wholeIfPresent("w.miss", "w/nope");
      w.stacked("w.s1", "w/stk", 2);
      w.stackedIfPresent("w.sm", "w/nope", 0);
      w.zeros("w.z", 7);
      w.ones("w.o", 5);
      w.fold2("w.f2", 2, 3, "sc", 0, "pr", 0);
      w.fold3("w.f3", 2, 3, 4, "sc", 0, "pr", 0);
      w.raw("c raw 1 2 3");
      check(w.lines.size() == 15, "w.lines.size() == 15");
      check(w.lines[0] == "m m.zero 0", "w.lines[0]");
      check(w.lines[1] == "m m.int 42", "w.lines[1]");
      check(w.lines[2] == "m m.frac 1.5", "w.lines[2]");
      check(w.lines[3] == "m m.big 1e+25", "w.lines[3]");
      check(w.lines[4] == "m m.t 1", "w.lines[4]");
      check(w.lines[5] == "m m.f 0", "w.lines[5]");
      check(w.lines[9] == "b w.s1 w/stk 20 10", "w.lines[9]");
      if (dumpHashes) std::cout << "walk_api lines=" << w.lines.size() << " hash=" << std::hex << fnv1aLines(w.lines) << std::dec << "\n";
      ++checks;

      // S.appended-only key (absent from S.shape) must still be emitted by Walk::whole.
      {
        Shapes sa;
        sa.appended["w/only_app"] = {"w/dn_only", 2, 3, false};
        Walk wa(sa);
        check(!wa.has("w/only_app"), "appended-only key is absent from S.shape");
        wa.whole("w.only", "w/only_app");
        check(wa.lines.size() == 2, "appended-only Walk::whole emits 2 views");
        check(wa.lines[0] == "p w.only 12 v 2 2 3 0 3 1 w/only_app 0 3 1", "appended-only view 0");
        check(wa.lines[1] == "p w.only 12 v 2 2 3 6 3 1 w/dn_only 0 3 1", "appended-only view 1");
        wa.wholeIfPresent("w.skip", "w/only_app");
        check(wa.lines.size() == 2, "wholeIfPresent skips appended-only key");
        ++checks;
      }

      // Verify fractional OPM groups and odd chai pci emit exact JS numbers.
      bool sawFrac = false;
      for (const auto& l : af3WeightLines("boltz2", cases[6].shapes)) {
        if (l.find("outerProductMean.groups ") != std::string::npos) {
          sawFrac = (l.find("34.13333333333333") != std::string::npos);
          break;
        }
      }
      check(sawFrac, "boltz2 fractional outerProductMean.groups");
      bool sawHalf = false;
      for (const auto& l : af3WeightLines("chai1", cases[11].shapes)) {
        if (l == "m diffusion.conditioning.trunkPairChannels 128.5") { sawHalf = true; break; }
      }
      check(sawHalf, "chai1 odd trunkPairChannels");
      ++checks;

      // Direct withDnRows public API check (unchanged & joined).
      Shapes af3s = makeBundle("alphafold3");
      Shapes same = withDnRows(af3s, dialectNamed("alphafold3"), "alphafold3");
      check(same.appended.empty() && same.shape.size() == af3s.shape.size(), "withDnRows alphafold3 unchanged");
      Shapes px = makeBundle("protenix2", false, true, false);
      Shapes pxJoined = withDnRows(px, dialectNamed("protenix2"), "protenix2");
      check(pxJoined.appended.size() == 6, "protenix2 appended.size() == 6");
      check(pxJoined.shape[EVO + "/single_activations/weights"][0] == 449, "protenix2 joined width == 449");
      Shapes dde = makeBundle("opendde", false, true, false);
      Shapes ddeJoined = withDnRows(dde, dialectNamed("opendde"), "opendde");
      check(ddeJoined.appended.size() == 5, "opendde appended.size() == 5");
      check(ddeJoined.shape[STRUCTURAL_EXPANDER + "/single_input_role_embedding"][1] == 449, "opendde joined width == 449");
      check(ddeJoined.appended[STRUCTURAL_EXPANDER + "/single_input_role_embedding"].columns, "opendde columns == true");
      ++checks;

      // Ensure non-wide protenix2 blob without DN rows throws; partial throws; wrong shape throws.
      {
        Shapes bad = makeBundle("protenix2", false, true, false);
        bad.shape.erase(EVO + "/single_activations/protenix_dn");
        expectThrowsContains([&] { (void)af3WeightLines("protenix2", bad); }, "incomplete conversion", "px_partial_dn");
        for (const auto& sc : {EVO + "/left_single", EVO + "/right_single", EVO + "/extra_msa_target_feat",
                               CONFIDENCE + "/~_embed_features/left_target_feat_project",
                               CONFIDENCE + "/~_embed_features/right_target_feat_project"})
          bad.shape.erase(sc + "/protenix_dn");
        expectThrowsContains([&] { (void)af3WeightLines("protenix2", bad); }, "predates them", "px_missing_dn");
        Shapes badShape = makeBundle("protenix2", false, true, false);
        badShape.shape[EVO + "/single_activations/protenix_dn"] = {3, 384};
        expectThrowsContains([&] { (void)af3WeightLines("protenix2", badShape); }, "447-wide target_feat", "px_bad_dn_shape");
        ++checks;
      }

      // Error paths: mulChecked, Shapes, Walk::stacked, constantAtomBias, dialect mismatches.
      expectThrowsContains([] { (void)mulChecked(-1, 5, "neg"); }, "negative dimension", "mul_neg");
      expectThrowsContains([] { (void)mulChecked(LLONG_MAX / 2 + 1, 2, "ovf"); }, "overflow", "mul_ovf");
      {
        Shapes e;
        add(e, "a", {2, 3});
        add(e, "empty", {});
        add(e, "b1", {1});
        add(e, "b2", {1});
        Walk we(e);
        expectThrowsContains([&] { (void)we.S.dims("missing"); }, "no shape for missing", "dims_miss");
        expectThrowsContains([&] { (void)we.S.dims("empty"); }, "no shape for empty", "dims_empty");
        expectThrowsContains([&] { (void)we.S.dim("a", 2); }, "cannot read axis 2", "dim_oob");
        expectThrowsContains([&] { (void)we.S.size("missing"); }, "has no missing", "size_miss");
        expectThrowsContains([&] { we.stacked("p", "a", -1); }, "negative block index", "stk_neg");
        expectThrowsContains([&] { we.stacked("p", "a", 2); }, "has 2 blocks", "stk_oob");
        expectThrowsContains([&] { we.stacked("p", "a", 0, 3); }, "expected at least 3", "stk_rank");
        expectThrowsContains([&] { constantAtomBias(we, "p", "b1", "b2"); }, "converter bug", "both_bias");
        ++checks;
      }
      {
        Shapes bad = makeBundle("alphafold3");
        bad.shape[PAIRFORMER + "/pair_attention1/q_projection/weights"] = {48, 4};
        expectThrowsContains([&] { (void)af3WeightLines("alphafold3", bad); }, "rank < 3", "pairtrack_rank");
        Shapes bad2 = makeBundle("alphafold3");
        bad2.shape["diffuser/distogram_head/half_logits/bias"] = {64};
        expectThrowsContains([&] { (void)af3WeightLines("alphafold3", bad2); }, "half_logits/bias", "disto_bias");
        Shapes bad3 = makeBundle("alphafold3");
        bad3.shape[txStackFor(false) + "q_projection/weights"] = {6, 4, 768};
        expectThrowsContains([&] { (void)af3WeightLines("alphafold3", bad3); }, "not 5", "tx_rank");
        Shapes bad4 = makeBundle("boltz2", true);
        bad4.shape["diffuser/affinity/affinity_module1/s_to_z_prod_in1/weights"] = {384, 99};
        expectThrowsContains([&] { (void)af3WeightLines("boltz2", bad4); }, "s_to_z must project", "aff_width");
        Shapes bad5 = makeBundle("nucleo1", false, true, false, true);
        bad5.shape[EVO + "/rna_template_embedding/linear_d/weights"] = {40, 128};
        expectThrowsContains([&] { (void)af3WeightLines("nucleo1", bad5); }, "unexpected RNA template shape", "rna_tmpl_shape");
        ++checks;
      }
    }
    check(totalHash == 0x8712ab074ffcbe90ULL, "golden totalHash mismatch");
    if (!dumpHashes) {
      std::cout << "af3_weights_perf_parity_test: PASS (" << cases.size() << " configs, " << checks
                << " check groups, lines=" << totalLines << ", hash=" << std::hex << totalHash << std::dec << ")\n";
    }
    if (!benchOnly && !dumpHashes) return 0;
  }

  // Paired-compatible benchmark mode
  if (benchOnly) {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t sink = 0;
    for (int it = 0; it < iters; ++it) {
      for (const auto& c : cases) {
        auto lines = af3WeightLines(c.family, c.shapes);
        sink += lines.size();
        if (!lines.empty()) sink += static_cast<unsigned char>(lines.back()[0]);
      }
    }
    auto t1 = std::chrono::steady_clock::now();
    double allMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "ALL_SUITE iters=" << iters << " ms=" << allMs
              << " us_per_suite=" << (allMs * 1000.0 / iters)
              << " lines=" << totalLines << " hash=" << std::hex << totalHash << std::dec
              << " sink=" << sink << "\n";
    const char* pick[] = {"alphafold3", "boltz2_aff", "protenix2", "opendde", "helixfold3"};
    for (const char* name : pick) {
      for (const auto& c : cases) {
        if (c.label != name) continue;
        auto s0 = std::chrono::steady_clock::now();
        uint64_t psink = 0;
        for (int it = 0; it < iters; ++it) {
          auto lines = af3WeightLines(c.family, c.shapes);
          psink += lines.size();
        }
        auto s1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        std::cout << "FAM " << c.label << " us=" << (ms * 1000.0 / iters) << " sink=" << psink << "\n";
      }
    }
  }
  return 0;
}
