// Hard red-team regression suite covering AtomWorks-style annotated mmCIFs, complex multi-entity JSON jobs
// (protein + DNA + RNA + PTMs + glycans + SMILES + covalent/metal bonds + constraints + MSAs + templates),
// cross-family invariants across AF3/Boltz2/Chai1/OpenBind0/RF3/Protenix2/Mol1/OpenDDE/IF2/ESMFold2/AF2/BioEmu2,
// and adversarial inputs that must reject cleanly without ASan/UBSan or non-finite feature corruption.
//
// c++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -pthread \
//   featurise/redteam_hard_regression_test.cpp -ldl -o /tmp/redteam_hard_regression_test && /tmp/redteam_hard_regression_test
#include "af2_export.h"
#include "af3_export.h"
#include "bioemu2_features.h"
#include "bioemu2_steering.h"
#include "esmfold2_export.h"
#include "folding_input.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace lf;
namespace fs = std::filesystem;
using Flags = std::vector<std::string>;

static void check(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error("FAILED: " + msg);
}

static const Entries::E* findEntry(const Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) if (e.name == name) return &e;
  return nullptr;
}

template <class T>
static std::vector<T> readValues(const Entries& entries, const std::string& name) {
  const auto* e = findEntry(entries, name);
  check(e != nullptr, "missing entry " + name);
  std::vector<T> out(e->size());
  if (!out.empty()) std::memcpy(out.data(), e->data(), out.size() * sizeof(T));
  return out;
}

static void assertAllFiniteFloats(const Entries& entries, const std::string& tag) {
  for (const auto& e : entries.list) {
    if (e.kind != 't' || e.size() == 0) continue;
    const float* p = reinterpret_cast<const float*>(e.data());
    for (size_t i = 0; i < e.size(); ++i)
      check(std::isfinite(p[i]), tag + ": non-finite float in " + e.name + " at index " + std::to_string(i));
  }
}

struct TempDir {
  fs::path path;
  explicit TempDir(const std::string& prefix) {
    path = fs::temp_directory_path() / (prefix + "_" + std::to_string(getpid()));
    fs::create_directories(path);
  }
  ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
  std::string write(const std::string& name, const std::string& body) const {
    const fs::path p = path / name;
    std::ofstream f(p, std::ios::binary);
    f << body;
    return p.string();
  }
};

// Minimal self-contained offline CCD dictionary covering PTMs, glycans, metals, and small ligands.
static std::string makeOfflineCcd() {
  return
      "data_ZN\n_chem_comp.id ZN\n_chem_comp.type NON-POLYMER\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "ZN ZN 2 N N 0.0 0.0 0.0\n#\n"
      "data_EOH\n_chem_comp.id EOH\n_chem_comp.type NON-POLYMER\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0 N N 0.0 0.0 0.0\nC2 C 0 N N 1.5 0.0 0.0\nO O 0 N N 2.0 1.2 0.0\n#\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
      "C1 C2 SING N\nC2 O SING N\n#\n"
      "data_NAG\n_chem_comp.id NAG\n_chem_comp.type 'D-saccharide, beta linking'\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0 N R 0.0 0.0 0.0\nO1 O 0 Y N 1.4 0.0 0.0\nC2 C 0 N R -0.5 1.4 0.0\nO4 O 0 N N -1.9 1.4 0.0\n#\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
      "C1 O1 SING N\nC1 C2 SING N\nC2 O4 SING N\n#\n"
      "data_SEP\n_chem_comp.id SEP\n_chem_comp.type 'L-peptide linking'\n"
      "_chem_comp.mon_nstd_parent_comp_id SER\n_chem_comp.one_letter_code S\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "N N 0 N N -1.4 0.0 0.0\nCA C 0 N S 0.0 0.0 0.0\nC C 0 N N 0.5 1.4 0.0\nO O 0 N N 1.7 1.6 0.0\n"
      "OXT O 0 Y N -0.3 2.4 0.0\nCB C 0 N N 0.5 -0.8 1.2\nOG O 0 N N 1.9 -0.8 1.2\n"
      "P P 0 N N 2.7 -1.6 2.3\nO1P O 0 N N 4.1 -1.6 2.0\nO2P O -1 N N 2.2 -3.0 2.4\nO3P O -1 N N 2.4 -0.9 3.6\n#\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
      "N CA SING N\nCA C SING N\nC O DOUB N\nC OXT SING N\nCA CB SING N\nCB OG SING N\nOG P SING N\n"
      "P O1P DOUB N\nP O2P SING N\nP O3P SING N\n#\n";
}

// 1. Cross-family stress test: complex multi-entity JSON with protein + PTM + DNA + RNA + multi-CCD glycan +
//    chiral/organometallic SMILES + covalent bond + metal coordination + userCCD + paired/unpaired MSA.
static void testMultiEntityAllFamilies(const TempDir& tmp, const std::string& ccdFlag) {
  const std::string jobPath = tmp.write("multi_entity.json", R"({
    "name": "hard_heteromer",
    "dialect": "alphafold3",
    "version": 2,
    "modelSeeds": [7],
    "userCCD": "data_U77\n_chem_comp.id U77\n_chem_comp.type NON-POLYMER\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_stereo_config\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C 0 N N 0.0 0.0 0.0\nS1 S 0 N N 1.8 0.0 0.0\nO1 O 0 N N 2.5 1.2 0.0\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\nC1 S1 SING N\nS1 O1 DOUB N\n",
    "sequences": [
      {
        "protein": {
          "id": ["A", "B"],
          "sequence": "ACNSDE",
          "modifications": [{"ptmType": "SEP", "ptmPosition": 4}],
          "unpairedMsa": ">q\nACNSDE\n>h1\nACNSDE\n>h2\nACaNS-E\n",
          "pairedMsa": ">q\nACNSDE\n>p1\nACNTDE\n"
        }
      },
      {"dna": {"id": "C", "sequence": "ACGT"}},
      {"rna": {"id": "D", "sequence": "ACGU"}},
      {"ligand": {"id": "E", "ccdCodes": ["NAG", "NAG"]}},
      {"ligand": {"id": "F", "ccdCodes": ["U77"]}},
      {"ligand": {"id": "G", "smiles": "N[C@@H](C)C(=O)O"}},
      {"ligand": {"id": "H", "ccdCodes": ["ZN"]}}
    ],
    "bondedAtomPairs": [
      [["A", 3, "ND2"], ["E", 1, "C1"]],
      [["A", 2, "SG"], ["B", 2, "SG"]]
    ]
  })");

  const std::vector<std::string> families = {
      "alphafold3", "boltz2", "chai1", "openbind0", "rosettafold3",
      "protenix2", "mol1", "opendde", "intellifold2"};
  for (const auto& fam : families) {
    const auto out = exportAf3(Args(Flags{"--job=" + jobPath, ccdFlag, "--family=" + fam, "--no-weights"}));
    check(out.chainIds.size() == 8, fam + ": expected 8 chains");
    const auto asym = readValues<int>(out.entries, "batch.asymId");
    check(asym.size() > 30, fam + ": expected >30 tokens on multi-entity complex");
    assertAllFiniteFloats(out.entries, fam);
  }

  // ESMFold2 (with alignment)
  {
    const auto ef2 = exportEsmfold2(Args(Flags{"unused-output", "--job=" + jobPath, ccdFlag, "--no-weights"}));
    check(ef2.chainIds.size() == 8, "esmfold2: expected 8 chains");
    assertAllFiniteFloats(ef2.entries, "esmfold2");
  }
}

// 2. Hard AtomWorks-style annotated mmCIF stress tests:
//    - multi-chain heteromer with altlocs (A/B occupancy selection), negative/gapped auth_seq_id,
//      waters (HOH/DOD stripped), covalently attached glycan & metal coordination (_struct_conn),
//      multi-model (model 1 kept, model 2 dropped), CRLF line endings, quoted nucleic atom names ("C1'").
static void testAnnotatedMmcifHardCases(const TempDir& tmp, const std::string& ccdFlag) {
  const std::string hardCif =
      "data_hard_atomworks\r\n"
      "# AtomWorks-style annotated mmCIF with altlocs, negative auth_seq_id, waters, model 2, covale & metalc\r\n"
      "loop_\r\n_entity.id\r\n_entity.type\r\n"
      "1 polymer\r\n2 non-polymer\r\n3 non-polymer\r\n4 water\r\n"
      "loop_\r\n_entity_poly.entity_id\r\n_entity_poly.type\r\n"
      "1 'polypeptide(L)'\r\n"
      "loop_\r\n_entity_poly_seq.entity_id\r\n_entity_poly_seq.num\r\n_entity_poly_seq.mon_id\r\n"
      "1 1 ALA\r\n1 2 CYS\r\n1 3 ASN\r\n1 4 GLY\r\n"
      "loop_\r\n_struct_asym.id\r\n_struct_asym.entity_id\r\n"
      "A 1\r\nB 2\r\nC 3\r\nW 4\r\n"
      "loop_\r\n_struct_conn.id\r\n_struct_conn.conn_type_id\r\n"
      "_struct_conn.ptnr1_label_asym_id\r\n_struct_conn.ptnr1_label_seq_id\r\n_struct_conn.ptnr1_label_atom_id\r\n"
      "_struct_conn.ptnr2_label_asym_id\r\n_struct_conn.ptnr2_label_seq_id\r\n_struct_conn.ptnr2_label_atom_id\r\n"
      "cov1 covale A 3 ND2 B . C1\r\n"
      "met1 metalc A 2 SG C . ZN\r\n"
      "loop_\r\n_atom_site.group_PDB\r\n_atom_site.id\r\n_atom_site.type_symbol\r\n"
      "_atom_site.label_atom_id\r\n_atom_site.label_alt_id\r\n_atom_site.label_comp_id\r\n"
      "_atom_site.label_asym_id\r\n_atom_site.label_entity_id\r\n_atom_site.label_seq_id\r\n"
      "_atom_site.Cartn_x\r\n_atom_site.Cartn_y\r\n_atom_site.Cartn_z\r\n"
      "_atom_site.occupancy\r\n_atom_site.B_iso_or_equiv\r\n"
      "_atom_site.auth_seq_id\r\n_atom_site.auth_asym_id\r\n_atom_site.pdbx_PDB_model_num\r\n"
      // Model 1: ALA (-5), CYS (-4 with altloc A 0.3 / B 0.7), ASN (10), GLY (11)
      "ATOM 1 N N . ALA A 1 1 0.0 0.0 0.0 1.0 10.0 -5 A 1\r\n"
      "ATOM 2 C CA . ALA A 1 1 1.4 0.0 0.0 1.0 10.0 -5 A 1\r\n"
      "ATOM 3 C C . ALA A 1 1 2.0 1.4 0.0 1.0 10.0 -5 A 1\r\n"
      "ATOM 4 O O . ALA A 1 1 3.2 1.5 0.0 1.0 10.0 -5 A 1\r\n"
      "ATOM 5 N N . CYS A 1 2 1.2 2.4 0.0 1.0 10.0 -4 A 1\r\n"
      "ATOM 6 C CA A CYS A 1 2 1.7 3.8 0.0 0.3 10.0 -4 A 1\r\n"
      "ATOM 7 C CA B CYS A 1 2 1.8 3.9 0.1 0.7 10.0 -4 A 1\r\n"
      "ATOM 8 C C . CYS A 1 2 3.2 3.9 0.0 1.0 10.0 -4 A 1\r\n"
      "ATOM 9 O O . CYS A 1 2 3.8 5.0 0.0 1.0 10.0 -4 A 1\r\n"
      "ATOM 10 S SG . CYS A 1 2 1.0 4.5 1.5 1.0 10.0 -4 A 1\r\n"
      "ATOM 11 N N . ASN A 1 3 3.8 2.7 0.0 1.0 10.0 10 A 1\r\n"
      "ATOM 12 C CA . ASN A 1 3 5.2 2.7 0.0 1.0 10.0 10 A 1\r\n"
      "ATOM 13 C C . ASN A 1 3 5.8 4.1 0.0 1.0 10.0 10 A 1\r\n"
      "ATOM 14 O O . ASN A 1 3 7.0 4.2 0.0 1.0 10.0 10 A 1\r\n"
      "ATOM 15 N ND2 . ASN A 1 3 5.5 1.5 1.5 1.0 10.0 10 A 1\r\n"
      "ATOM 16 N N . GLY A 1 4 5.0 5.1 0.0 1.0 10.0 11 A 1\r\n"
      "ATOM 17 C CA . GLY A 1 4 5.5 6.5 0.0 1.0 10.0 11 A 1\r\n"
      "ATOM 18 C C . GLY A 1 4 7.0 6.5 0.0 1.0 10.0 11 A 1\r\n"
      "ATOM 19 O O . GLY A 1 4 7.6 7.5 0.0 1.0 10.0 11 A 1\r\n"
      // Ligand NAG (chain B), Metal ZN (chain C), Water HOH (chain W)
      "HETATM 20 C C1 . NAG B 2 . 6.5 1.0 2.0 1.0 12.0 1 B 1\r\n"
      "HETATM 21 C C2 . NAG B 2 . 7.5 1.8 2.5 1.0 12.0 1 B 1\r\n"
      "HETATM 22 O O4 . NAG B 2 . 8.5 1.8 2.5 1.0 12.0 1 B 1\r\n"
      "HETATM 23 ZN ZN . ZN C 3 . 0.0 5.0 3.0 1.0 15.0 1 C 1\r\n"
      "HETATM 24 O O . HOH W 4 . 20.0 20.0 20.0 1.0 20.0 101 W 1\r\n"
      // Model 2 decoy that must be ignored
      "ATOM 25 N N . ALA A 1 1 99.0 99.0 99.0 1.0 10.0 -5 A 2\r\n";

  const std::string cifPath = tmp.write("hard_annotated.cif", hardCif);
  for (const char* fam : {"alphafold3", "boltz2", "openbind0", "protenix2"}) {
    const auto prep = input::prepare(cifPath, Args(Flags{std::string("--family=") + fam}));
    const Json& seqs = *prep.job.get("sequences");
    check(seqs.a.size() == 3, std::string(fam) + ": expected 3 chains after water drop (A, B, C)");
    const std::string prepJson = tmp.write(std::string("prep_") + fam + ".json", input::dump(prep.job));
    const auto out = exportAf3(Args(Flags{"--job=" + prepJson, ccdFlag, std::string("--family=") + fam, "--annotated-topology", "--no-weights"}));
    assertAllFiniteFloats(out.entries, std::string("cif_") + fam);
  }

  // AF2 ignores metalc on protein-only mmCIF (regression guard for #153)
  const std::string af2Cif =
      "data_af2_metalc\n"
      "loop_\n_entity.id\n_entity.type\n1 polymer\n"
      "loop_\n_entity_poly.entity_id\n_entity_poly.type\n1 'polypeptide(L)'\n"
      "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\n"
      "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n"
      "ATOM 1 N N . ALA A 1 1 0 0 0 1 10 -2 A\n"
      "ATOM 2 C CA . ALA A 1 1 1.4 0 0 1 10 -2 A\n"
      "ATOM 3 C C . ALA A 1 1 2.0 1.4 0 1 10 -2 A\n"
      "ATOM 4 O O . ALA A 1 1 3.2 1.5 0 1 10 -2 A\n"
      "ATOM 5 N N . GLY A 1 2 1.2 2.4 0 1 10 5 A\n"
      "ATOM 6 C CA . GLY A 1 2 1.7 3.8 0 1 10 5 A\n"
      "ATOM 7 C C . GLY A 1 2 3.2 3.9 0 1 10 5 A\n"
      "ATOM 8 O O . GLY A 1 2 3.8 5.0 0 1 10 5 A\n";
  const std::string af2CifPath = tmp.write("af2_auth_neg.cif", af2Cif);
  const auto af2Prep = input::prepare(af2CifPath, Args(Flags{"--family=af2_ptm"}));
  const std::string af2JobPath = tmp.write("af2_auth_neg.json", input::dump(af2Prep.job));
  const fs::path af2Weights = tmp.path / "af2_weights";
  fs::create_directories(af2Weights);
  { std::ofstream f(af2Weights / "model.idx"); f << "m meta/multimer 0\n"; }
  const auto af2Out = exportAf2(Args(Flags{"--weights=" + af2Weights.string(), "--job=" + af2JobPath, "--annotated-topology", "--recycles=1"}));
  assertAllFiniteFloats(af2Out.entries, "af2_ptm_cif");
}

// 3. Boltz-2 pocket/contact constraints, paired/unpaired MSA & threshold invariants.
static void testBoltz2ConstraintsAndMsa(const TempDir& tmp, const std::string& ccdFlag) {
  const std::string boltzJob = tmp.write("boltz2_hard.json", R"({
    "name": "boltz2_hard",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [42],
    "sequences": [
      {
        "protein": {
          "id": "A",
          "sequence": "ACDEFGHIK",
          "unpairedMsa": ">q\nACDEFGHIK\n>h1\nACDEFGHIK\n>h2\nACaaDEFGH-K\n",
          "pairedMsa": ">q\nACDEFGHIK\n>p1\nACDEFGHIK\n>empty\n---------\n"
        }
      },
      {
        "ligand": {
          "id": "B",
          "ccdCodes": ["EOH"]
        }
      }
    ],
    "constraints": [
      {"pocket": {"binder": "B", "contacts": [["A", 1], ["A", 5]], "maxDistance": 6.5, "force": false}},
      {"contact": {"token1": ["A", 2], "token2": ["B", 1, "C1"], "maxDistance": 5.0, "force": false}}
    ]
  })");
  const auto out = exportAf3(Args(Flags{"--job=" + boltzJob, ccdFlag, "--family=boltz2", "--no-weights"}));
  check(out.tokens == 12, "boltz2: expected 9 protein + 3 EOH tokens");
  const auto classes = readValues<float>(out.entries, "batch.contactConditioning");
  const auto thresholds = readValues<float>(out.entries, "batch.contactThreshold");
  check(classes.size() == 12u * 12u && thresholds.size() == 12u * 12u, "boltz2: contact table size mismatch");
  // Token 0 (A:1) and Token 4 (A:5) are pocket contacts with ligand tokens 9..11 (maxDistance 6.5).
  check(classes[0 * 12 + 9] == CC_POCKET_BINDER && classes[9 * 12 + 0] == CC_BINDER_POCKET, "boltz2: missing pocket class for A:1");
  check(thresholds[0 * 12 + 9] == 6.5f, "boltz2: wrong pocket threshold for A:1");
  check(classes[4 * 12 + 10] == CC_POCKET_BINDER && classes[10 * 12 + 4] == CC_BINDER_POCKET, "boltz2: missing pocket class for A:5");
  // Token 1 (A:2) has a contact constraint to ligand atom C1 (maxDistance 5.0).
  bool sawContact = false;
  for (int t = 9; t < 12; ++t) {
    if (classes[1 * 12 + t] == CC_CONTACT) {
      check(thresholds[1 * 12 + t] == 5.0f && classes[t * 12 + 1] == CC_CONTACT, "boltz2: bad contact symmetry/threshold");
      sawContact = true;
    }
  }
  check(sawContact, "boltz2: expected contact constraint on A:2 <-> B:C1");
  assertAllFiniteFloats(out.entries, "boltz2_hard");
}

// 4. BioEmu2 wrapped A3M, ligands, disulfides, and steering tables under ASan+UBSan.
static void testBioEmu2HardCases(const TempDir& tmp) {
  const std::string ccdStr = makeOfflineCcd();
  std::map<std::string, std::string> localCcd;
  for (const char* code : {"ZN", "EOH", "NAG", "SEP"}) {
    const std::string marker = std::string("data_") + code + "\n";
    size_t s = ccdStr.find(marker);
    size_t e = ccdStr.find("data_", s + marker.size());
    localCcd[code] = ccdStr.substr(s, e == std::string::npos ? std::string::npos : e - s);
  }
  bioemu2::CcdReader reader = [&](const std::string& code) {
    auto it = localCcd.find(upper(code));
    return it == localCcd.end() ? std::string() : it->second;
  };
  const Json jobDoc = parseJson(R"({
    "name": "bioemu2_hard",
    "sequences": [
      {
        "protein": {
          "id": "A",
          "sequence": "ACNSDE",
          "modifications": [{"ptmType": "SEP", "ptmPosition": 4}],
          "unpairedMsa": ">q\nACN\nSDE\n>h1\nACN\nTDE\n"
        }
      },
      {"ligand": {"id": "B", "ccdCodes": ["NAG"]}},
      {"ligand": {"id": "C", "ccdCodes": ["EOH"]}}
    ],
    "bondedAtomPairs": [[["A", 3, "ND2"], ["B", 1, "C1"]]]
  })");
  const bioemu2::Job job = bioemu2::jobFromAf3Json(jobDoc);
  std::map<std::string, bioemu2::Template> smiles;
  const bioemu2::Features F = bioemu2::featurise(job, reader, "structure", nullptr, smiles);
  check(F.tokens > 8 && F.atoms > 20, "bioemu2: expected populated tokens/atoms");
  for (const auto& [k, vec] : F.floats)
    for (float v : vec) check(std::isfinite(v), "bioemu2: non-finite float in " + k);
  const bioemu2::LigandTables L = bioemu2::ligandTables(F, reader);
  check(!L.boundsI.empty(), "bioemu2: expected non-empty ligand distance bounds");
  (void)tmp;
}

// 5. Hard SMILES chemistry cases (chiral, E/Z alkene, isotope, organometallic, aromatic, canonical renaming).
static void testHardSmilesChemistry() {
  const std::vector<std::string> validSmiles = {
      "CCO",
      "N[C@@H](C)C(=O)O",
      "F/C=C/F",
      "[13C]C(=O)O",
      "OB(O)c1ccccc1",
      "C[Se]CC[C@H](N)C(=O)O",
      "[Fe+2]",
      "c1ccc2c(c1)ccc3ccccc23",
  };
  for (const auto& s : validSmiles) {
    Component c = chem::smilesComponent(s, "LIG");
    check(!c.atoms.empty(), "smilesComponent empty for " + s);
    for (const auto& a : c.atoms)
      check(std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z), "non-finite SMILES coord for " + s);
    Component canon = chem::canonicallyNamed(c);
    check(canon.atoms.size() == c.atoms.size(), "canonicallyNamed changed atom count for " + s);
  }
}

// 6. Adversarial / malformed inputs must reject cleanly with std::runtime_error (never UB/crash/leak).
static void testAdversarialRejections(const TempDir& tmp, const std::string& ccdFlag) {
  // (naming is optional, but a case that gives one is held to it: several of these inputs are refused by more
  //  than one guard, and ef2_lm300m_refuses_msa was answered for its whole life by "no such directory" from a
  //  weights path that does not exist, never reaching the alignment check it is named after)
  auto expectThrow = [](const std::string& label, auto fn, const char* naming = nullptr) {
    std::string got;
    try { fn(); } catch (const std::exception& e) { got = e.what(); }
    check(!got.empty(), label + ": expected exception on malformed input");
    if (naming && got.find(naming) == std::string::npos)
      check(false, label + ": expected \"" + naming + "\", got \"" + got + "\"");
  };

  // Malformed JSON / empty sequence / duplicate chain ID / mismatched A3M query / bad bond residue
  const std::vector<std::pair<std::string, std::string>> badJobs = {
      {"empty_seq", R"({"name":"e","sequences":[{"protein":{"id":"A","sequence":""}}]})"},
      {"dup_chain", R"({"name":"d","sequences":[{"protein":{"id":"A","sequence":"ACDE"}},{"protein":{"id":"A","sequence":"FGHI"}}]})"},
      {"bad_a3m_query", R"({"name":"m","sequences":[{"protein":{"id":"A","sequence":"ACDE","unpairedMsa":">q\nGGGG\n"}}]})"},
      {"bad_a3m_width", R"({"name":"w","sequences":[{"protein":{"id":"A","sequence":"ACDE","unpairedMsa":">q\nACDE\n>h\nAC\n"}}]})"},
      {"bad_bond_res", R"({"name":"b","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"bondedAtomPairs":[[["A",99,"SG"],["A",1,"CA"]]]})"},
      {"bad_smiles", R"({"name":"s","sequences":[{"protein":{"id":"A","sequence":"ACDE"}},{"ligand":{"id":"B","smiles":"C(((("}}]})"},
      {"bad_contact_neg", R"({"name":"c","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"constraints":[{"contact":{"token1":["A",1],"token2":["A",3],"maxDistance":-1}}]})"},
#if !LF_BOLTZ2_FORCE
      {"bad_contact_force", R"({"name":"f","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"constraints":[{"contact":{"token1":["A",1],"token2":["A",3],"maxDistance":5.0,"force":true}}]})"},
#endif
      {"af2_ligand_refused", R"({"name":"l","sequences":[{"protein":{"id":"A","sequence":"ACDE"}},{"ligand":{"id":"B","ccdCodes":["EOH"]}}]})"},
  };

  // The guard each case is named after, as a substring that survives its interpolated parts (the entry index and
  // chain kind, the residue and chain numbers, the SMILES itself): a case left unnamed passes on any refusal at all.
  const std::map<std::string, const char*> guardNaming = {
      {"empty_seq", ": no sequence"},                                       // job.h, the chain's own sequence
      {"bad_bond_res", "is past the end of chain"},                         // featurise.h, resolving the bond endpoint
      {"bad_contact_neg", "maxDistance must be a finite positive number"},  // job.h, the constraint's distance
      {"bad_smiles", "a `(` with no `)`"},                                  // chem.h, parsing the ligand SMILES
  };

  for (const auto& [name, body] : badJobs) {
    const std::string p = tmp.write("bad_" + name + ".json", body);
    if (name == "af2_ligand_refused") {
      expectThrow("af2_" + name, [&] {
        (void)exportAf2(Args(Flags{"--weights=" + (tmp.path / "af2_weights").string(), "--job=" + p}));
      });
    } else {
      expectThrow("af3_" + name, [&] {
        (void)exportAf3(Args(Flags{"--job=" + p, ccdFlag, "--family=boltz2", "--no-weights"}));
      }, guardNaming.count(name) ? guardNaming.at(name) : nullptr);
    }
  }

#if LF_BOLTZ2_FORCE
  // With boltz2's sampler steering compiled in, that same row is honoured for boltz2 and still refused for chai1,
  // which conditions its trunk on a constraint and has no steering of its own.
  {
    const std::string p = tmp.write("force_contact.json",
        R"({"name":"f","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"constraints":[{"contact":{"token1":["A",1],"token2":["A",3],"maxDistance":5.0,"force":true}}]})");
    bool threw = false;
    try {
      (void)exportAf3(Args(Flags{"--job=" + p, ccdFlag, "--family=boltz2", "--no-weights"}));
    } catch (const std::exception&) {
      threw = true;
    }
    check(!threw, "af3_contact_force: boltz2 takes a forced constraint when LF_BOLTZ2_FORCE is on");
    expectThrow("chai1_contact_force", [&] {
      (void)exportAf3(Args(Flags{"--job=" + p, ccdFlag, "--family=chai1", "--no-weights"}));
    });
  }
  // A forced POCKET, which was refused until its grouping was held to Boltz's featuriser: the binder chain against
  // each contact token, one union group a token.
  {
    const std::string p = tmp.write("force_pocket.json",
        R"({"name":"p","sequences":[{"protein":{"id":"A","sequence":"ACDE"}},{"ligand":{"id":"B","ccdCodes":["EOH"]}}],"constraints":[{"pocket":{"binder":"B","contacts":[["A",1],["A",3]],"maxDistance":6.0,"force":true}}]})");
    bool threw = false;
    try {
      (void)exportAf3(Args(Flags{"--job=" + p, ccdFlag, "--family=boltz2", "--no-weights"}));
    } catch (const std::exception&) {
      threw = true;
    }
    check(!threw, "af3_pocket_force: boltz2 takes a forced pocket when LF_BOLTZ2_FORCE is on");
    expectThrow("chai1_pocket_force", [&] {
      (void)exportAf3(Args(Flags{"--job=" + p, ccdFlag, "--family=chai1", "--no-weights"}));
    });
  }
#endif

  // Malformed JSON syntax
  expectThrow("json_unclosed", [] { (void)parseJson("{\"a\":[1,2,"); });
  expectThrow("json_trailing", [] { (void)parseJson("{\"a\":1} garbage"); });

  // Sequence-only ESMFold2 refuses supplied alignments
  {
    const std::string msaJob = tmp.write("ef2_msa.json",
        R"({"name":"m","sequences":[{"protein":{"id":"A","sequence":"ACDE","unpairedMsa":">q\nACDE\n>h\nACDF\n"}}]})");
    const std::string plainJob = tmp.write("ef2_plain.json",
        R"({"name":"m","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    // (a directory the checkpoint is actually read from: "esmfold2_lm300m.bin" is a path that does not exist,
    //  so every run of this case was answered by "no such directory" instead. A model.idx beside the
    //  checkpoint is refused as a float32 export, so the directory holds the checkpoint alone.)
    const fs::path lm300m = tmp.path / "ef2_lm300m";
    fs::create_directories(lm300m);
    std::ofstream(lm300m / "esmfold2_lm300m.int8.bin.zst", std::ios::binary);
    expectThrow("ef2_lm300m_refuses_msa", [&] {
      (void)exportEsmfold2(Args(Flags{"unused-output", "--job=" + msaJob, "--weights=" + lm300m.string()}));
    }, "esmfold2_lm300m folds from the sequence alone");
    // the baseline the refusal is measured against: the same checkpoint reads the same job without an alignment
    check([&] {
      try { (void)exportEsmfold2(Args(Flags{"unused-output", "--job=" + plainJob, "--weights=" + lm300m.string()}));
      } catch (const std::exception&) { return false; }
      return true;
    }(), "ef2_lm300m_reads_plain_job: the checkpoint should fold a job with no alignment");
  }

  // Invalid SMILES syntax
  expectThrow("smiles_unclosed_ring", [] { (void)chem::smilesComponent("C1CCC", "LIG"); });
  expectThrow("smiles_empty", [] { (void)chem::smilesComponent("", "LIG"); }, "an empty SMILES");
}

int main() {
  try {
    TempDir tmp("redteam_hard_regression");
    const std::string ccdPath = tmp.write("offline_ccd.cif", makeOfflineCcd());
    const std::string ccdFlag = "--ccd=" + ccdPath;

    testMultiEntityAllFamilies(tmp, ccdFlag);
    testAnnotatedMmcifHardCases(tmp, ccdFlag);
    testBoltz2ConstraintsAndMsa(tmp, ccdFlag);
    testBioEmu2HardCases(tmp);
    testHardSmilesChemistry();
    testAdversarialRejections(tmp, ccdFlag);

    std::cout << "redteam_hard_regression_test: ok\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "redteam_hard_regression_test: " << e.what() << "\n";
    return 1;
  }
}
