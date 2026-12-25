// Regression test for ligand MSA query-row deduplication in featurise.h:
// When ligandMsaUnk or ligandResidueRestype marks row 0 ligand cells as UNK_AATYPE / aatype
// while non-query rows hold MSA_GAP, queryOnce and hf3Features _dedupe_query_row must compare
// polymer tokens so ligands do not suppress query-row deduplication or skew protein profiles.
//
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -pthread -I featurise featurise/hf3_ligand_msa_dedupe_test.cpp -o /tmp/hf3_ligand_msa_dedupe_test && /tmp/hf3_ligand_msa_dedupe_test
#include "featurise.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int gChecks = 0;

void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

lf::Component makeMgLigand() {
  return lf::parseCcdComponent(
      "data_MG\n"
      "_chem_comp.id MG\n"
      "_chem_comp.type NON-POLYMER\n"
      "#\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "MG MG 0.0 0.0 0.0\n"
      "#\n");
}

void testHf3MonomerWithLigandDedupe() {
  // Sequence "ACDE" -> codes A=0, C=4, D=3, E=6; hit "RCDE" -> R=1.
  lf::FeaturiseOptions noLig;
  noLig.hf3Features = true;
  noLig.ligandMsaUnk = true;
  noLig.queryOnce = true;
  noLig.msa = {{0, 4, 3, 6}, {1, 4, 3, 6}};

  lf::FeaturiseOptions withLig = noLig;
  withLig.ligands = {makeMgLigand()};

  const lf::Batch bNoLig = lf::featuriseProtein("ACDE", noLig);
  const lf::Batch bWithLig = lf::featuriseProtein("ACDE", withLig);

  check(bNoLig.sequences == 2, "no-ligand HF3 monomer deduplicates duplicate query row");
  check(bWithLig.sequences == 2, "monomer + MG HF3 deduplicates duplicate query row");
  check(bWithLig.tokens == 5, "monomer + MG has 5 tokens");

  // Protein profile must match no-ligand protein profile identically.
  for (int t = 0; t < 4; ++t) {
    for (int c = 0; c < lf::RESTYPES; ++c) {
      check(bWithLig.profile[(size_t)t * lf::RESTYPES + c] == bNoLig.profile[(size_t)t * lf::RESTYPES + c],
            "protein profile with ligand matches no-ligand profile");
    }
  }
  check(std::fabs(bWithLig.profile[0] - 0.5f) < 1e-6f, "token 0 A frequency is 0.5");
  check(std::fabs(bWithLig.profile[1] - 0.5f) < 1e-6f, "token 0 R frequency is 0.5");

  // Row 0 ligand cell remains UNK_AATYPE (20); row 1 ligand cell remains MSA_GAP (21).
  check(bWithLig.msa[4] == lf::UNK_AATYPE, "row 0 ligand cell is UNK_AATYPE (20)");
  check(bWithLig.msa[5 + 4] == lf::MSA_GAP, "row 1 ligand cell is MSA_GAP (21)");
  for (int c = 0; c < lf::RESTYPES; ++c) {
    const float expected = c == lf::MSA_GAP ? 1.0f : 0.0f;
    check(bWithLig.profile[4 * lf::RESTYPES + c] == expected, "HF3 ligand profile is MSA_GAP one-hot");
  }
}

void testHf3ProteinDnaLigandPreservesDna() {
  // Protein "AC" (A=0, C=4) + DNA "GT" (DG=23, DT=25) + ligand MG.
  lf::FeaturiseOptions o;
  o.chainKinds = {"protein", "dna"};
  o.hf3Features = true;
  o.ligandMsaUnk = true;
  o.queryOnce = true;
  o.ligands = {makeMgLigand()};
  o.msa = {{0, 4}, {1, 4}};

  const lf::Batch b = lf::featuriseProtein("AC:GT", o);
  check(b.tokens == 5, "protein + DNA + MG has 5 tokens");
  check(b.sequences == 2, "protein + DNA + MG deduplicates duplicate query row");
  // DNA query cells keep their restype, and DNA profile is MSA_GAP one-hot.
  check(b.msa[2] == b.aatype[2] && b.msa[3] == b.aatype[3], "HF3 DNA query row keeps aatype");
  check(b.profile[2 * lf::RESTYPES + lf::MSA_GAP] == 1.0f, "HF3 DNA profile is MSA_GAP one-hot");
  check(b.msa[4] == lf::UNK_AATYPE, "row 0 ligand cell is UNK_AATYPE");
  check(b.msa[5 + 4] == lf::MSA_GAP, "row 1 ligand cell is MSA_GAP");
}

void testQueryOnceSelfMsaCollapseWithLigand() {
  // boltz2-style: queryOnce + ligandMsaUnk
  {
    lf::FeaturiseOptions o;
    o.queryOnce = true;
    o.ligandMsaUnk = true;
    o.ligands = {makeMgLigand()};
    o.msa = {{0, 4, 3, 6}};
    const lf::Batch b = lf::featuriseProtein("ACDE", o);
    check(b.sequences == 1, "boltz2-style queryOnce collapses query-only MSA with ligand");
    check(b.msa[4] == lf::UNK_AATYPE, "boltz2-style row 0 ligand cell remains UNK_AATYPE");
  }
  // rosettafold3-style: queryOnce + ligandMsaUnk + ligandResidueRestype
  {
    lf::FeaturiseOptions o;
    o.queryOnce = true;
    o.ligandMsaUnk = true;
    o.ligandResidueRestype = true;
    o.ligands = {makeMgLigand()};
    o.msa = {{0, 4, 3, 6}};
    const lf::Batch b = lf::featuriseProtein("ACDE", o);
    check(b.sequences == 1, "rf3-style queryOnce collapses query-only MSA with ligand");
    check(b.msa[4] == b.aatype[4], "rf3-style row 0 ligand cell remains aatype");
  }
  // helixfold3-style: queryOnce + ligandMsaUnk + hf3Features
  {
    lf::FeaturiseOptions o;
    o.queryOnce = true;
    o.ligandMsaUnk = true;
    o.hf3Features = true;
    o.ligands = {makeMgLigand()};
    o.msa = {{0, 4, 3, 6}};
    const lf::Batch b = lf::featuriseProtein("ACDE", o);
    check(b.sequences == 1, "hf3-style queryOnce collapses query-only MSA with ligand");
    check(b.msa[4] == lf::UNK_AATYPE, "hf3-style row 0 ligand cell remains UNK_AATYPE");
  }
}

void testNonDuplicateSecondRowNotErased() {
  lf::FeaturiseOptions o;
  o.hf3Features = true;
  o.ligandMsaUnk = true;
  o.queryOnce = true;
  o.ligands = {makeMgLigand()};
  o.msa = {{1, 4, 3, 6}};  // "RCDE" != query "ACDE"

  const lf::Batch b = lf::featuriseProtein("ACDE", o);
  check(b.sequences == 2, "genuine non-duplicate 2nd row is preserved");
  check(b.msa[0] == 0 && b.msa[5] == 1, "row 0 and row 1 protein tokens preserved");
  check(b.msa[4] == lf::UNK_AATYPE, "row 0 ligand cell is UNK_AATYPE (20)");
  check(b.msa[5 + 4] == lf::MSA_GAP, "row 1 ligand cell is MSA_GAP (21)");
  check(std::fabs(b.profile[0] - 0.5f) < 1e-6f && std::fabs(b.profile[1] - 0.5f) < 1e-6f,
        "non-duplicate 2nd row contributes to protein profile");
}

}  // namespace

int main() {
  testHf3MonomerWithLigandDedupe();
  testHf3ProteinDnaLigandPreservesDna();
  testQueryOnceSelfMsaCollapseWithLigand();
  testNonDuplicateSecondRowNotErased();
  std::printf("hf3_ligand_msa_dedupe_test: OK (%d checks)\n", gChecks);
  return 0;
}
