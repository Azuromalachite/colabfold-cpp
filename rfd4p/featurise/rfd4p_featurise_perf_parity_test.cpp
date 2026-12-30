// Standalone bit-exact parity, edge-case, and error-path test for rfd4p featurise optimizations:
//   - rfd4p/featurise/fresh.h: ccdBlocksForRawBlock pre-parsed CIF overload
//   - rfd4p/featurise/chirality.h: flat adjacency WL classes, static std-chiral lookup, stereogenic
//     double-bond pre-check (standard polymers, aromatic rings, chiral/alkene ligands, <M>)
//   - rfd4p/featurise/invariants.h: single-pass bondLengths + grouped sorted indexGroupConnectivity
//     (valid batches + multi-violation message & (x, y) order parity)
//   - rfd4p/featurise/atoms.h: fromCif/fromBlock, buildAtom37Slots, computeTokenPathLengths
//     (components, isolated nodes, duplicate sources, cutoff=0..64), computeTokenBondFeatures
//     (direct nDirect==nTotal fast path & virtual-token borrower path, fillResIdGaps, multi-edge)
//   - rfd4p/featurise/featurise.cpp: timeEmbedding, seqFeatures, condFeatures, pairFeatures
//     (AVX2 & scalar, NaN/Inf/boundary/non-monotonic limits, duplicate blocks, padding masks),
//     outputTables (nTok==0 and populated), full run(--generate) with recycleDim=1 & 4, CATH,
//     multiple coordinate groups, partial diffusion, and error-before-file-write precedence.
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG rfd4p/featurise/rfd4p_featurise_perf_parity_test.cpp -o /tmp/rfd4p_feat_test && /tmp/rfd4p_feat_test
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#define RFD4P_FEATURISE_NO_MAIN
#include "featurise.cpp"

using namespace rfd4p;
using std::string;
using std::vector;

static void check(bool ok, const char* msg) {
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

static void mix(uint64_t& h, uint64_t v) { h ^= v; h *= 1099511628211ULL; }
static void mixS(uint64_t& h, const string& s) {
  mix(h, s.size());
  for (unsigned char c : s) mix(h, c);
}
static void mixF(uint64_t& h, float f) {
  uint32_t u = 0;
  if (std::isnan(f)) u = 0x7fc00000u;
  else std::memcpy(&u, &f, 4);
  mix(h, u);
}

static void mixFloats(uint64_t& h, const vector<float>& v) {
  mix(h, v.size());
  for (float f : v) mixF(h, f);
}

static void mixInts(uint64_t& h, const vector<int>& v) {
  mix(h, v.size());
  for (int x : v) mix(h, (uint64_t)(uint32_t)x);
}

static void mixBytes(uint64_t& h, const string& path) {
  std::ifstream ifs(path, std::ios::binary);
  check(ifs.good(), ("cannot read " + path).c_str());
  string buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  mixS(h, buf);
}

static string makeSyntheticCif() {
  // Multi-chain annotated mmCIF containing:
  //   - Chain A: standard L-peptides (ALA, LEU, ILE, THR, PHE, GLY) with full sidechains & aromatic ring
  //   - Chain B: second peptide (SER, PRO, VAL)
  //   - Chain C: hetero ligand (LIG) with a tetrahedral stereocentre and a non-aromatic C=C double bond
  return R"CIF(data_synth
#
loop_
_chem_comp.id
_chem_comp.type
ALA 'L-PEPTIDE LINKING'
LEU 'L-PEPTIDE LINKING'
ILE 'L-PEPTIDE LINKING'
THR 'L-PEPTIDE LINKING'
PHE 'L-PEPTIDE LINKING'
GLY 'L-PEPTIDE LINKING'
SER 'L-PEPTIDE LINKING'
PRO 'L-PEPTIDE LINKING'
VAL 'L-PEPTIDE LINKING'
LIG 'NON-POLYMER'
#
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_aromatic_flag
_chem_comp_atom.pdbx_leaving_atom_flag
LIG C1 C 0 N N
LIG C2 C 0 N N
LIG N1 N 1 N N
LIG O1 O 0 N N
LIG F1 F 0 N N
LIG C3 C 0 N N
LIG C4 C 0 N N
LIG CL1 CL 0 N N
#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
LIG C1 C2 SING N
LIG C1 N1 SING N
LIG C1 O1 SING N
LIG C1 F1 SING N
LIG C2 C3 DOUB N
LIG C3 C4 SING N
LIG C3 CL1 SING N
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_formal_charge
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 ? 0.000 0.000 0.000 1.00 20.0 0 1 ALA A N 1
ATOM 2 C CA . ALA A 1 1 ? 1.458 0.000 0.000 1.00 20.0 0 1 ALA A CA 1
ATOM 3 C C . ALA A 1 1 ? 2.009 1.420 0.000 1.00 20.0 0 1 ALA A C 1
ATOM 4 O O . ALA A 1 1 ? 1.251 2.390 0.000 1.00 20.0 0 1 ALA A O 1
ATOM 5 C CB . ALA A 1 1 ? 1.986 -0.770 -1.210 1.00 20.0 0 1 ALA A CB 1
ATOM 6 N N . ILE A 1 2 ? 3.330 1.510 0.000 1.00 21.0 0 2 ILE A N 1
ATOM 7 C CA . ILE A 1 2 ? 3.980 2.810 0.000 1.00 21.0 0 2 ILE A CA 1
ATOM 8 C C . ILE A 1 2 ? 5.490 2.700 0.000 1.00 21.0 0 2 ILE A C 1
ATOM 9 O O . ILE A 1 2 ? 6.060 1.610 0.000 1.00 21.0 0 2 ILE A O 1
ATOM 10 C CB . ILE A 1 2 ? 3.520 3.630 1.220 1.00 21.0 0 2 ILE A CB 1
ATOM 11 C CG1 . ILE A 1 2 ? 2.010 3.850 1.240 1.00 21.0 0 2 ILE A CG1 1
ATOM 12 C CG2 . ILE A 1 2 ? 4.240 4.970 1.280 1.00 21.0 0 2 ILE A CG2 1
ATOM 13 C CD1 . ILE A 1 2 ? 1.540 4.610 2.460 1.00 21.0 0 2 ILE A CD1 1
ATOM 14 N N . THR A 1 3 ? 6.130 3.870 0.000 1.00 22.0 0 3 THR A N 1
ATOM 15 C CA . THR A 1 3 ? 7.580 3.920 0.000 1.00 22.0 0 3 THR A CA 1
ATOM 16 C C . THR A 1 3 ? 8.120 5.340 0.000 1.00 22.0 0 3 THR A C 1
ATOM 17 O O . THR A 1 3 ? 7.360 6.310 0.000 1.00 22.0 0 3 THR A O 1
ATOM 18 C CB . THR A 1 3 ? 8.150 3.160 -1.210 1.00 22.0 0 3 THR A CB 1
ATOM 19 O OG1 . THR A 1 3 ? 7.720 1.800 -1.160 1.00 22.0 0 3 THR A OG1 1
ATOM 20 C CG2 . THR A 1 3 ? 9.670 3.210 -1.240 1.00 22.0 0 3 THR A CG2 1
ATOM 21 N N . PHE A 1 4 ? 9.440 5.430 0.000 1.00 23.0 0 4 PHE A N 1
ATOM 22 C CA . PHE A 1 4 ? 10.090 6.730 0.000 1.00 23.0 0 4 PHE A CA 1
ATOM 23 C C . PHE A 1 4 ? 11.600 6.620 0.000 1.00 23.0 0 4 PHE A C 1
ATOM 24 O O . PHE A 1 4 ? 12.170 5.530 0.000 1.00 23.0 0 4 PHE A O 1
ATOM 25 C CB . PHE A 1 4 ? 9.630 7.550 1.210 1.00 23.0 0 4 PHE A CB 1
ATOM 26 C CG . PHE A 1 4 ? 10.220 8.930 1.240 1.00 23.0 0 4 PHE A CG 1
ATOM 27 C CD1 . PHE A 1 4 ? 9.640 9.960 0.510 1.00 23.0 0 4 PHE A CD1 1
ATOM 28 C CD2 . PHE A 1 4 ? 11.350 9.210 2.000 1.00 23.0 0 4 PHE A CD2 1
ATOM 29 C CE1 . PHE A 1 4 ? 10.180 11.240 0.540 1.00 23.0 0 4 PHE A CE1 1
ATOM 30 C CE2 . PHE A 1 4 ? 11.890 10.490 2.030 1.00 23.0 0 4 PHE A CE2 1
ATOM 31 C CZ . PHE A 1 4 ? 11.310 11.500 1.300 1.00 23.0 0 4 PHE A CZ 1
ATOM 32 N N . GLY A 1 5 ? 12.240 7.790 0.000 1.00 24.0 0 5 GLY A N 1
ATOM 33 C CA . GLY A 1 5 ? 13.690 7.840 0.000 1.00 24.0 0 5 GLY A CA 1
ATOM 34 C C . GLY A 1 5 ? 14.230 9.260 0.000 1.00 24.0 0 5 GLY A C 1
ATOM 35 O O . GLY A 1 5 ? 13.470 10.230 0.000 1.00 24.0 0 5 GLY A O 1
ATOM 36 N N . SER B 2 1 ? 0.000 15.000 0.000 1.00 25.0 0 1 SER B N 1
ATOM 37 C CA . SER B 2 1 ? 1.458 15.000 0.000 1.00 25.0 0 1 SER B CA 1
ATOM 38 C C . SER B 2 1 ? 2.009 16.420 0.000 1.00 25.0 0 1 SER B C 1
ATOM 39 O O . SER B 2 1 ? 1.251 17.390 0.000 1.00 25.0 0 1 SER B O 1
ATOM 40 C CB . SER B 2 1 ? 1.986 14.230 -1.210 1.00 25.0 0 1 SER B CB 1
ATOM 41 O OG . SER B 2 1 ? 1.480 12.900 -1.210 1.00 25.0 0 1 SER B OG 1
ATOM 42 N N . VAL B 2 2 ? 3.330 16.510 0.000 1.00 26.0 0 2 VAL B N 1
ATOM 43 C CA . VAL B 2 2 ? 3.980 17.810 0.000 1.00 26.0 0 2 VAL B CA 1
ATOM 44 C C . VAL B 2 2 ? 5.490 17.700 0.000 1.00 26.0 0 2 VAL B C 1
ATOM 45 O O . VAL B 2 2 ? 6.060 16.610 0.000 1.00 26.0 0 2 VAL B O 1
ATOM 46 C CB . VAL B 2 2 ? 3.520 18.630 1.220 1.00 26.0 0 2 VAL B CB 1
ATOM 47 C CG1 . VAL B 2 2 ? 2.010 18.850 1.240 1.00 26.0 0 2 VAL B CG1 1
ATOM 48 C CG2 . VAL B 2 2 ? 4.240 19.970 1.280 1.00 26.0 0 2 VAL B CG2 1
HETATM 49 C C1 . LIG C 3 1 ? 20.000 0.000 0.000 1.00 30.0 0 1 LIG C C1 1
HETATM 50 C C2 . LIG C 3 1 ? 21.520 0.000 0.000 1.00 30.0 0 1 LIG C C2 1
HETATM 51 N N1 . LIG C 3 1 ? 19.500 1.380 0.000 1.00 30.0 1 1 LIG C N1 1
HETATM 52 O O1 . LIG C 3 1 ? 19.500 -0.690 1.190 1.00 30.0 0 1 LIG C O1 1
HETATM 53 F F1 . LIG C 3 1 ? 19.500 -0.690 -1.190 1.00 30.0 0 1 LIG C F1 1
HETATM 54 C C3 . LIG C 3 1 ? 22.190 1.160 0.000 1.00 30.0 0 1 LIG C C3 1
HETATM 55 C C4 . LIG C 3 1 ? 23.710 1.160 0.000 1.00 30.0 0 1 LIG C C4 1
HETATM 56 CL CL1 . LIG C 3 1 ? 21.480 2.750 0.000 1.00 30.0 0 1 LIG C CL1 1
#
)CIF";
}

static featurise::Weights makeSyntheticWeights(const string& dir) {
  std::filesystem::create_directories(dir);
  featurise::Dir d(dir);
  auto gen = [](size_t n, uint32_t seed) {
    vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
      s = s * 1664525u + 1013904223u;
      v[i] = ((int32_t)(s >> 8) - 8388608) * (1.0f / 8388608.0f);
    }
    return v;
  };
  // Matching standard feats_seq indices (2: token_type, 7: secondary_structure, 15: atom_charge, 16: atomic_element)
  // and standard feats_cond_seq index (2: cath_code)
  d.tensor("w/nn.init_repr_factory.feat_creators.2.embedding.weight", gen(16 * 32, 101));
  d.tensor("w/nn.init_repr_factory.feat_creators.7.ss_embedding.weight", gen(16 * 16, 102));
  d.tensor("w/nn.init_repr_factory.feat_creators.15.embedding.weight", gen(16 * 16, 103));
  d.tensor("w/nn.init_repr_factory.feat_creators.16.embedding.weight", gen(128 * 16, 104));
  d.tensor("w/nn.cond_factory.feat_creators.2.embedding_C.weight", gen(64 * 32, 201));
  d.tensor("w/nn.cond_factory.feat_creators.2.embedding_A.weight", gen(256 * 32, 202));
  d.tensor("w/nn.cond_factory.feat_creators.2.embedding_T.weight", gen(4096 * 32, 203));
  // Extra cath_code slot at index 0 for duplicate/reordered condFeatures tests
  d.tensor("w/nn.cond_factory.feat_creators.0.embedding_C.weight", gen(64 * 32, 301));
  d.tensor("w/nn.cond_factory.feat_creators.0.embedding_A.weight", gen(256 * 32, 302));
  d.tensor("w/nn.cond_factory.feat_creators.0.embedding_T.weight", gen(4096 * 32, 303));
  d.close();
  std::set<string> wanted = {
      "w/nn.init_repr_factory.feat_creators.2.embedding.weight",
      "w/nn.init_repr_factory.feat_creators.7.ss_embedding.weight",
      "w/nn.init_repr_factory.feat_creators.15.embedding.weight",
      "w/nn.init_repr_factory.feat_creators.16.embedding.weight",
      "w/nn.cond_factory.feat_creators.2.embedding_C.weight",
      "w/nn.cond_factory.feat_creators.2.embedding_A.weight",
      "w/nn.cond_factory.feat_creators.2.embedding_T.weight",
      "w/nn.cond_factory.feat_creators.0.embedding_C.weight",
      "w/nn.cond_factory.feat_creators.0.embedding_A.weight",
      "w/nn.cond_factory.feat_creators.0.embedding_T.weight",
  };
  return featurise::readWeights(dir, wanted);
}

static featurise::Config makeDefaultConfig(int recycleDim) {
  featurise::Config cfg;
  cfg.featsSeq = {"xt_bb_ca", "xt_local_latents", "token_type", "sequence_probabilities",
                  "cond_a37coors_nm", "cond_a37coors_internal_nm", "rasa_binned",
                  "secondary_structure", "hbond_modernized", "pication", "pistack",
                  "saltbridge", "hydrophobic", "metal_coord", "hotspot",
                  "atom_charge", "atomic_element", "na_ss_state", "coord_group_seq",
                  "chirality", "chain_centroid_xyz"};
  cfg.featsCondSeq = {"time_emb_bb_ca", "time_emb_local_latents", "cath_code", "recycle_remaining"};
  cfg.featsPairRepr = {"xt_bb_ca_pair_dists", "bond_mask", "is_aromatic",
                       "canonical_polymer_ordering", "bond_order", "index_group_pair",
                       "molecule_idx_pair", "molecule_entity_pair", "token_bond_path_length",
                       "na_ss_pair"};
  cfg.featsPairCond = {"time_emb_bb_ca", "time_emb_local_latents"};
  cfg.seqSepDim = 64;
  cfg.xtPairDistDim = 30;
  cfg.xtPairDistMin = 0.1;
  cfg.xtPairDistMax = 3.0;
  cfg.tEmbDim = 256;
  cfg.recycleDim = recycleDim;
  cfg.latentZDim = 32;
  cfg.noiseAlignChirality = true;
  cfg.noiseAlignChiralityTranslate = false;
  return cfg;
}

static void writeConfigJson(const string& path, int recycleDim, bool badDecoder = false) {
  std::ofstream ofs(path, std::ios::binary);
  check(ofs.good(), "write config.json");
  ofs << "{\n"
      << "  \"config\": {\n"
      << "    \"nn\": {\n"
      << "      \"feats_seq\": [\"xt_bb_ca\",\"xt_local_latents\",\"token_type\",\"sequence_probabilities\","
         "\"cond_a37coors_nm\",\"cond_a37coors_internal_nm\",\"rasa_binned\",\"secondary_structure\","
         "\"hbond_modernized\",\"pication\",\"pistack\",\"saltbridge\",\"hydrophobic\",\"metal_coord\","
         "\"hotspot\",\"atom_charge\",\"atomic_element\",\"na_ss_state\",\"coord_group_seq\","
         "\"chirality\",\"chain_centroid_xyz\"],\n"
      << "      \"feats_cond_seq\": [\"time_emb_bb_ca\",\"time_emb_local_latents\",\"cath_code\",\"recycle_remaining\"],\n"
      << "      \"feats_pair_repr\": [\"xt_bb_ca_pair_dists\",\"bond_mask\",\"is_aromatic\","
         "\"canonical_polymer_ordering\",\"bond_order\",\"index_group_pair\",\"molecule_idx_pair\","
         "\"molecule_entity_pair\",\"token_bond_path_length\",\"na_ss_pair\"],\n"
      << "      \"feats_pair_cond\": [\"time_emb_bb_ca\",\"time_emb_local_latents\"],\n"
      << "      \"seq_sep_dim\": 64,\n"
      << "      \"xt_pair_dist_dim\": 30,\n"
      << "      \"xt_pair_dist_min\": 0.1,\n"
      << "      \"xt_pair_dist_max\": 3.0,\n"
      << "      \"t_emb_dim\": 256,\n"
      << "      \"recycle\": {\"conditioning_dim\": " << recycleDim << "}\n"
      << "    },\n"
      << "    \"autoencoder_config\": {\n"
      << "      \"nn_ae\": {\n"
      << "        \"latent_z_dim\": 32,\n"
      << "        \"encoder\": {\n"
      << "          \"nlayers\": 4, \"token_dim\": 64, \"dim_cond\": 32, \"nheads\": 4,\n"
      << "          \"feats_seq\": [\"token_type\",\"x1_a37coors_nm\",\"chain_idx_seq\",\"incident_bond_type_counts\",\"atom37_element_charge_embedding\"]\n"
      << "        },\n"
      << "        \"decoder\": {\n"
      << "          \"nlayers\": 4, \"token_dim\": 64, \"dim_cond\": 32, \"nheads\": 4"
      << (badDecoder ? ", \"feats_seq\": [\"bad_decoder_feat\"]" : "") << "\n"
      << "        }\n"
      << "      }\n"
      << "    }\n"
      << "  }\n"
      << "}\n";
}

static int runCli(const vector<string>& args) {
  vector<string> copy = args;
  vector<char*> argv;
  argv.reserve(copy.size());
  for (string& s : copy) argv.push_back(s.data());
  return featurise::run((int)argv.size(), argv.data());
}

template <class T, class = void>
struct HasStreamDir : std::false_type {};
template <class T>
struct HasStreamDir<T, std::void_t<decltype(std::declval<T&>().beginTensor(string{}, uint64_t{0}))>>
    : std::true_type {};

template <class DirT>
static void checkStreamDir(const string& tmpRoot) {
  if constexpr (HasStreamDir<DirT>::value) {
    const float vals[4] = {1.f, 2.f, 3.f, 4.f};
    {
      const string dPath = tmpRoot + "/dir_trunc";
      DirT d(dPath);
      d.beginTensor("x", 4);
      d.writeChunk(vals, 2);
      bool threwEnd = false;
      try { d.endTensor(); } catch (const std::runtime_error&) { threwEnd = true; }
      check(threwEnd, "Dir::endTensor must throw on truncated stream");
      bool threwClose = false;
      try { d.close(); } catch (const std::runtime_error&) { threwClose = true; }
      check(threwClose, "Dir::close must throw on incomplete stream");
      check(!std::filesystem::exists(dPath + "/model.idx"),
            "incomplete stream must never publish model.idx");
    }
    {
      const string dPath = tmpRoot + "/dir_over";
      DirT d(dPath);
      d.beginTensor("x", 3);
      bool threwOver = false;
      try { d.writeChunk(vals, 4); } catch (const std::runtime_error&) { threwOver = true; }
      check(threwOver, "Dir::writeChunk must throw on chunk overflow");
      check(!std::filesystem::exists(dPath + "/model.idx"),
            "overflowed stream must never publish model.idx");
    }
    {
      const string dPath = tmpRoot + "/dir_ok";
      DirT d(dPath);
      d.beginTensor("x", 4);
      d.writeChunk(vals, 2);
      d.writeChunk(vals + 2, 2);
      d.endTensor();
      d.close();
      check(std::filesystem::exists(dPath + "/model.idx"), "valid stream must publish model.idx");
      check(std::filesystem::file_size(dPath + "/model.bin") == 16,
            "valid stream must write exact byte count");
    }
  } else {
    (void)tmpRoot;
  }
}

int main() {
  uint64_t digest = 14695981039346656037ULL;

  // 1. Rng::randn & timeEmbedding bit-exactness across edge sizes & values
  {
    const size_t counts[] = {0, 1, 2, 3, 7, 16, 127, 512};
    for (uint64_t seed : {0ULL, 1ULL, 42ULL, 123456789ULL}) {
      Rng rng(seed);
      for (size_t cnt : counts) {
        vector<float> buf(cnt, 0.f);
        rng.randn(buf.data(), cnt);
        mixFloats(digest, buf);
      }
    }
    const double ts[] = {0.0, -0.0, 1e-9, 1e-3, 0.123456789, 0.5, 0.999, 1.0, 12.345,
                         std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()};
    for (double t : ts) {
      for (int dim : {4, 16, 64, 256}) {
        const vector<float> e = featurise::timeEmbedding(t, dim);
        mixFloats(digest, e);
      }
    }
  }

  // 2. chirality::annotate, atoms::buildAtom37Slots, computeTokenPathLengths, computeTokenBondFeatures,
  //    and invariants (valid + violation message & ordering parity)
  const string cifText = makeSyntheticCif();
  {
    atoms::AtomArray a = atoms::fromCif(cifText, true);
    mixInts(digest, a.stereo.chiralType);
    for (uint8_t b : a.stereo.stereogenicBondAtoms) mix(digest, b);
    const chirality::Features cf = chirality::features(a.site, a.bonds, a.ann, a.stereo, {}, {});
    mixFloats(digest, cf.chirality);
    mixInts(digest, cf.frameAtoms);
    mixInts(digest, cf.slotOwner);
    mixInts(digest, cf.tetrahedralVertices);

    // Run full validation pipeline
    atoms::PipelineRng prng(7);
    featurise::Batch b = featurise::runValidationPipeline(a, prng, 64, true, true);
    mixInts(digest, atoms::buildAtom37Slots(a));

    // computeTokenPathLengths edge cases: multiple components, isolated nodes, duplicate sources,
    // cutoffs 0, 1, 2, 5, 64
    {
      const vector<int> tok1 = {0, 1, 2, 1, 5, 6, 5};
      const vector<int> tok2 = {1, 2, 3, 4, 6, 5, 7};
      const vector<int> sources = {0, 2, 2, 5, 8, 9};  // duplicate 2, isolated 8 & 9
      for (int cutoff : {0, 1, 2, 5, 64}) {
        const vector<int16_t> pl = atoms::computeTokenPathLengths(tok1, tok2, sources, cutoff);
        mix(digest, pl.size());
        for (int16_t x : pl) mix(digest, (uint64_t)(uint16_t)x);
      }
    }

    // computeTokenBondFeatures: both fillResIdGaps=true (nDirect < nTotal via gap) and false
    {
      atoms::AtomArray gapped = a;
      // Introduce a residue-id gap on chain A to force virtual gap tokens (nDirect < nTotal)
      for (size_t i = 0; i < gapped.n(); ++i) {
        if (gapped.site.chainId[i] == "A" && gapped.site.resId[i] >= 4) {
          gapped.site.resId[i] += 3;
        }
      }
      for (bool fillGaps : {false, true}) {
        for (int cutoff : {2, 64}) {
          const atoms::TokenBondFeatures tb = atoms::computeTokenBondFeatures(gapped, cutoff, fillGaps);
          mix(digest, tb.n);
          for (uint8_t x : tb.bondMask) mix(digest, x);
          for (int x : tb.bondOrder) mix(digest, (uint64_t)(uint32_t)x);
          for (uint8_t x : tb.isAromatic) mix(digest, x);
          for (int x : tb.pathLength) mix(digest, (uint64_t)(uint32_t)x);
          for (int8_t x : tb.canonical) mix(digest, (uint64_t)(uint8_t)x);
        }
      }
    }

    // invariants::bondLengths & indexGroupConnectivity violation checks (exact message & (x, y) order)
    {
      atoms::AtomArray badA = a;
      featurise::Batch badB = b;
      // Stretch CA-C bond on residue 1 to trigger bondLengths violation
      for (size_t i = 0; i < badA.n(); ++i) {
        if (badA.site.chainId[i] == "A" && badA.site.resId[i] == 1 && badA.site.atomName[i] == "CA") {
          badA.site.x[i] += 5.0;
        }
      }
      // Put disconnected tokens from same molecule into same indexGroup to trigger indexGroupConnectivity
      if (badB.n >= 5) {
        badB.indexGroup[0] = 7;
        badB.indexGroup[4] = 7;
        badB.indexGroup[2] = 7;
        badB.moleculeIid[0] = badB.moleculeIid[2] = badB.moleculeIid[4] = 0;
        badB.tokenBondPathLength[0 * badB.n + 4] = 0;
        badB.tokenBondPathLength[4 * badB.n + 0] = 0;
        badB.tokenBondPathLength[0 * badB.n + 2] = 0;
        badB.tokenBondPathLength[2 * badB.n + 0] = 0;
        badB.tokenBondPathLength[2 * badB.n + 4] = 0;
        badB.tokenBondPathLength[4 * badB.n + 2] = 0;
      }
      invariants::Context<featurise::Batch> ctx{badA, badB, badB.n};
      vector<invariants::Violation> viols;
      invariants::bondLengths(ctx, viols);
      invariants::indexGroupConnectivity(ctx, viols);
      check(viols.size() >= 2, "expected both bondLengths and indexGroupConnectivity violations");
      mix(digest, viols.size());
      for (const auto& v : viols) {
        mixS(digest, v.check);
        mixS(digest, v.message);
        mix(digest, (uint64_t)v.count);
      }
    }

    // outputTables: empty (nTok == 0) AND populated
    {
      atoms::AtomArray emptyA;
      featurise::Batch emptyB;
      emptyB.resize(0);
      const auto tEmpty = featurise::outputTables(emptyA, {0}, emptyB);
      mix(digest, tEmpty.size());
      for (const auto& [k, v] : tEmpty) { mixS(digest, k); mixInts(digest, v); }

      const vector<int> starts = atoms::tokenStarts(a);
      const auto tPop = featurise::outputTables(a, starts, b);
      mix(digest, tPop.size());
      for (const auto& [k, v] : tPop) { mixS(digest, k); mixInts(digest, v); }
    }
  }

  // 3. Direct feature builders: seqFeatures, condFeatures, pairFeatures edge cases
  const auto uniqueTag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  string tmpRoot = (std::filesystem::temp_directory_path() / ("rfd4p_feat_perf_parity_tmp_" + uniqueTag)).string();
  std::replace(tmpRoot.begin(), tmpRoot.end(), '\\', '/');
  std::error_code ec;
  std::filesystem::remove_all(tmpRoot, ec);
  std::filesystem::create_directories(tmpRoot);
  const string weightsDir = tmpRoot + "/weights";
  const featurise::Weights w = makeSyntheticWeights(weightsDir);

  {
    atoms::AtomArray a = atoms::fromCif(cifText, true);
    atoms::PipelineRng prng(11);
    featurise::Batch b = featurise::runValidationPipeline(a, prng, 64, true, false);
    check(b.n >= 10, "expected >= 10 tokens from synthetic CIF");
    // Mix paddingMask, cathLabel, coordGroup, and atomized tokens
    b.paddingMask[1] = 0;
    b.paddingMask[b.n - 2] = 0;
    for (int i = 0; i < b.n; ++i) {
      b.cathLabel[(size_t)i * 3 + 0] = (i % 4) - 1;
      b.cathLabel[(size_t)i * 3 + 1] = (i % 5) - 1;
      b.cathLabel[(size_t)i * 3 + 2] = (i % 7) - 1;
    }
    b.coordGroup[0 * 37 + 1] = 2;
    b.coordGroup[2 * 37 + 1] = 5;
    b.coordGroup[3 * 37 + 1] = 9;

    const featurise::Config cfg = makeDefaultConfig(4);
    vector<float> xBb((size_t)b.n * 3), xLl((size_t)b.n * cfg.latentZDim);
    Rng rng(99);
    rng.randn(xBb.data(), xBb.size());
    rng.randn(xLl.data(), xLl.size());
    // Inject exact boundary distances, NaN, and +Inf into xBb for pairFeatures edge coverage
    xBb[0] = 0.0f; xBb[1] = 0.0f; xBb[2] = 0.0f;
    xBb[6] = 0.1f; xBb[7] = 0.0f; xBb[8] = 0.0f;   // exactly lim[0]
    xBb[9] = 3.0f; xBb[10] = 0.0f; xBb[11] = 0.0f; // exactly lim[last]
    xBb[12] = std::numeric_limits<float>::quiet_NaN();
    xBb[15] = std::numeric_limits<float>::infinity();

    int sDim = 0;
    const vector<float> seq = featurise::seqFeatures(b, cfg, w, xBb, xLl, sDim, {2, 5, 9}, {1, 2, 0});
    mix(digest, (uint64_t)sDim);
    mixFloats(digest, seq);

    // condFeatures: standard, recycleDim=4 buckets (-1, 0, 1, 2, 3, 9), plus duplicate/reordered blocks
    for (int rec : {-1, 0, 1, 2, 3, 9}) {
      int cDim = 0;
      const vector<float> cf = featurise::condFeatures(b, cfg, w, 0.25, 0.75, rec, cDim);
      mix(digest, (uint64_t)cDim);
      mixFloats(digest, cf);
    }
    {
      featurise::Config dupCfg = cfg;
      dupCfg.featsCondSeq = {"cath_code", "time_emb_bb_ca", "cath_code", "time_emb_bb_ca", "recycle_remaining"};
      int cDim = 0;
      const vector<float> cf = featurise::condFeatures(b, dupCfg, w, 0.125, 0.875, 2, cDim);
      mix(digest, (uint64_t)cDim);
      mixFloats(digest, cf);
    }
    // condFeatures when all tokens padded (paddingMask all 0) - must not touch weights
    {
      featurise::Batch padB = b;
      std::fill(padB.paddingMask.begin(), padB.paddingMask.end(), (uint8_t)0);
      featurise::Weights emptyW;
      int cDim = 0;
      const vector<float> cf = featurise::condFeatures(padB, cfg, emptyW, 0.5, 0.5, 1, cDim);
      mix(digest, (uint64_t)cDim);
      mixFloats(digest, cf);
    }

    // pairFeatures: standard (skipDists=false & true), duplicate blocks, non-monotonic degenerate limits
    for (bool skip : {false, true}) {
      int pDim = 0;
      const vector<float> pf = featurise::pairFeatures(b, cfg, xBb, skip, pDim);
      mix(digest, (uint64_t)pDim);
      mixFloats(digest, pf);
    }
    {
      featurise::Config dupPairCfg = cfg;
      dupPairCfg.featsPairRepr = {"xt_bb_ca_pair_dists", "bond_mask", "ca_coors_nm_pair_dists",
                                  "bond_order", "token_bond_path_length", "bond_mask"};
      int pDim = 0;
      const vector<float> pf = featurise::pairFeatures(b, dupPairCfg, xBb, false, pDim);
      mix(digest, (uint64_t)pDim);
      mixFloats(digest, pf);
    }
    {
      featurise::Config degCfg = cfg;
      degCfg.xtPairDistMin = 3.0;
      degCfg.xtPairDistMax = 0.1;  // reversed/non-monotonic limits
      int pDim = 0;
      const vector<float> pf = featurise::pairFeatures(b, degCfg, xBb, false, pDim);
      mix(digest, (uint64_t)pDim);
      mixFloats(digest, pf);
    }
  }

  // 4. Full end-to-end rfd4p::featurise::run(--generate) checks:
  //    Case A: recycleDim=1 pure contig + CATH
  //    Case B: recycleDim=4 input CIF + contig + conditions (multi coord groups, CATH, sec)
  //    Case C: partial diffusion with --generate (verifying -enc and -gen outputs)
  //    Case D: error-before-file-write precedence (must NOT create <out>/model.bin on config/job error)
  const string cifPath = tmpRoot + "/input.cif";
  { std::ofstream ofs(cifPath, std::ios::binary); ofs << cifText; }
  const string cfg1Path = tmpRoot + "/cfg1.json";
  const string cfg4Path = tmpRoot + "/cfg4.json";
  const string cfgBadPath = tmpRoot + "/cfg_bad.json";
  writeConfigJson(cfg1Path, 1, false);
  writeConfigJson(cfg4Path, 4, false);
  writeConfigJson(cfgBadPath, 4, true);

  // Case A: pure contig, recycleDim=1, nsteps=5
  {
    const string jobPath = tmpRoot + "/job_a.json";
    {
      std::ofstream ofs(jobPath, std::ios::binary);
      ofs << "{\n"
          << "  \"contig\": \"a1:8-10P,/0,b1:6-6P\",\n"
          << "  \"nsteps\": 5,\n"
          << "  \"conditions\": {\n"
          << "    \"C_CATH\": {\"1.10.8\": [{\"select\": \"sel('*/a1/*/*')\"}]},\n"
          << "    \"C_SEC\": {\"HELIX\": [{\"select\": \"sel('*/b1/*/*')\"}]}\n"
          << "  }\n"
          << "}\n";
    }
    const string outDir = tmpRoot + "/out_a";
    const int rc = runCli({"rfd4p-featurise", outDir, "--spec=" + jobPath,
                           "--weights=" + weightsDir, "--config=" + cfg1Path,
                           "--seed=13", "--generate"});
    check(rc == 0, "Case A run() failed");
    mixBytes(digest, outDir + "/model.idx");
    mixBytes(digest, outDir + "/model.bin");
    mixBytes(digest, outDir + "-gen/model.idx");
    mixBytes(digest, outDir + "-gen/model.bin");
    mixBytes(digest, outDir + "-gen/names.txt");
  }

  // Case B: input CIF + multi coordinate groups + recycleDim=4, nsteps=6
  {
    const string jobPath = tmpRoot + "/job_b.json";
    {
      std::ofstream ofs(jobPath, std::ios::binary);
      ofs << "{\n"
          << "  \"input\": \"input.cif\",\n"
          << "  \"input_as_annotated_cif\": true,\n"
          << "  \"contig\": \"A1-5,a1:4-4P,/0,B1-2,/0,C1\",\n"
          << "  \"nsteps\": 6,\n"
          << "  \"recycle_schedule\": \"low\",\n"
          << "  \"conditions\": {\n"
          << "    \"C_CRDGRP\": {\"1\": [{\"select\": \"sel('A/*/[1-2]/*')\"}], \"2\": [{\"select\": \"sel('B/*/[1-2]/*')\"}]},\n"
          << "    \"C_CATH\": {\"2.60.40\": [{\"select\": \"sel('A')\"}]}\n"
          << "  }\n"
          << "}\n";
    }
    const string outDir = tmpRoot + "/out_b";
    const int rc = runCli({"rfd4p-featurise", outDir, "--spec=" + jobPath,
                           "--weights=" + weightsDir, "--config=" + cfg4Path,
                           "--seed=29", "--generate"});
    check(rc == 0, "Case B run() failed");
    mixBytes(digest, outDir + "/model.idx");
    mixBytes(digest, outDir + "/model.bin");
    mixBytes(digest, outDir + "-gen/model.idx");
    mixBytes(digest, outDir + "-gen/model.bin");
    mixBytes(digest, outDir + "-gen/names.txt");
    mixBytes(digest, outDir + "-gen/input-components.cif");
  }

  // Case C: partial diffusion with --generate (tests -enc and partial noise stream)
  {
    const string jobPath = tmpRoot + "/job_c.json";
    {
      std::ofstream ofs(jobPath, std::ios::binary);
      ofs << "{\n"
          << "  \"input\": \"input.cif\",\n"
          << "  \"input_as_annotated_cif\": true,\n"
          << "  \"contig\": \"A1-5,/0,B1-2\",\n"
          << "  \"nsteps\": 8,\n"
          << "  \"partial_trajectory_fraction_steps\": 0.5\n"
          << "}\n";
    }
    const string outDir = tmpRoot + "/out_c";
    const int rc = runCli({"rfd4p-featurise", outDir, "--spec=" + jobPath,
                           "--weights=" + weightsDir, "--config=" + cfg4Path,
                           "--seed=41", "--generate"});
    check(rc == 0, "Case C partial run() failed");
    mixBytes(digest, outDir + "/model.idx");
    mixBytes(digest, outDir + "/model.bin");
    mixBytes(digest, outDir + "-enc/model.idx");
    mixBytes(digest, outDir + "-enc/model.bin");
    mixBytes(digest, outDir + "-gen/model.idx");
    mixBytes(digest, outDir + "-gen/model.bin");
  }

  // Case D: error-before-file-write precedence checks
  {
    const string outBad1 = tmpRoot + "/out_err_dec";
    const int rc1 = runCli({"rfd4p-featurise", outBad1, "--length=6",
                            "--weights=" + weightsDir, "--config=" + cfgBadPath,
                            "--seed=1", "--generate"});
    check(rc1 != 0, "expected bad decoder.feats_seq to fail");
    check(!std::filesystem::exists(outBad1 + "/model.bin"),
          "bad decoder config must not create model.bin");

    const string jobBadPartial = tmpRoot + "/job_bad_partial.json";
    {
      std::ofstream ofs(jobBadPartial, std::ios::binary);
      ofs << "{\"contig\": \"a1:6-6P\", \"nsteps\": 4, \"partial_trajectory_fraction_steps\": 0.5}\n";
    }
    const string outBad2 = tmpRoot + "/out_err_partial";
    const int rc2 = runCli({"rfd4p-featurise", outBad2, "--spec=" + jobBadPartial,
                            "--weights=" + weightsDir, "--config=" + cfg1Path,
                            "--seed=1", "--generate"});
    check(rc2 != 0, "expected partial without input to fail");
    check(!std::filesystem::exists(outBad2 + "/model.bin"),
          "partial-without-input must not create model.bin");
  }

  // Case E: Dir streaming integrity (truncated endTensor, chunk overflow, close while incomplete)
  checkStreamDir<featurise::Dir>(tmpRoot);

  // Case F: Direct AVX2 vs scalar reference parity on computeDistRow across IEEE-754 edges & cathLevel edges.
  {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -pinf;
    // 19 tokens (not a multiple of 8) spanning all-below, all-above, mixed, exact boundary ties, -0.0f, NaN, +/-Inf.
    vector<float> caX = {-0.0f, 0.05f, 0.1f, 0.2f, 0.5f, 1.0f, 1.5f, 2.0f,
                         3.0f,  3.1f,  10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f,
                         qnan,  pinf,  ninf};
    vector<float> caY(caX.size(), 0.f), caZ(caX.size(), 0.f);
    for (int distDim : {3, 30, 65, 67}) {
      for (bool dupLim : {false, true}) {
        featurise::Config c = makeDefaultConfig(1);
        c.xtPairDistDim = distDim;
        c.xtPairDistMin = dupLim ? 1.0 : 0.1;
        c.xtPairDistMax = dupLim ? 1.0 : 3.0;
        const featurise::PairPlan plan = featurise::PairPlan::build(c);
        vector<int> got(caX.size(), -1);
        for (size_t i = 0; i < caX.size(); ++i) {
          plan.computeDistRow((int)caX.size(), caX[i], caY[i], caZ[i],
                              caX.data(), caY.data(), caZ.data(), got.data());
          for (size_t j = 0; j < caX.size(); ++j) {
            const float dx = caX[i] - caX[j], dy = caY[i] - caY[j], dz = caZ[i] - caZ[j];
            const float r = (float)std::sqrt((float)(dx * dx + dy * dy + dz * dz));
            int refBin = 0;
            while (refBin < (int)plan.limits.size() && plan.limits[(size_t)refBin] < r) ++refBin;
            check(got[j] == refBin, "computeDistRow AVX2/scalar IEEE-754 edge mismatch");
          }
        }
      }
    }
    check(featurise::cathLevel("1.10.8.10", 0) == "1.10.8.10", "cathLevel cut=0");
    check(featurise::cathLevel("1.10.8.10", 1) == "1.10.8", "cathLevel cut=1");
    check(featurise::cathLevel("1.10.8.10", 2) == "1.10", "cathLevel cut=2");
    check(featurise::cathLevel("1.10.8.10", 3) == "1", "cathLevel cut=3");
    check(featurise::cathLevel("1.10.8.10", 5) == "1", "cathLevel cut>dots");
    check(featurise::cathLevel("nodots", 2) == "nodots", "cathLevel no dots");
  }

  std::filesystem::remove_all(tmpRoot, ec);
  printf("RFD4P FEATURISE PARITY PASS | DIGEST=%016llx\n", (unsigned long long)digest);
  return 0;
}
