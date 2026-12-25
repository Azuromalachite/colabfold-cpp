// Regression test for proteinContext validation in job.h and folding_input.h:
//   - wrapped/whitespace protein sequences clean via cleanSequence() before building retained residues
//   - explicit "proteinContext": null is treated as absent in both JSON and structural CIF paths
//   - userCCD-defined codes (>5 chars or non-standard CCD shape) are accepted in proteinContext
//   - undeclared invalid codes and retained length/residue mismatches remain refused
//
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -pthread -I featurise featurise/protein_context_validation_test.cpp -o /tmp/protein_context_validation_test && /tmp/protein_context_validation_test
#include "folding_input.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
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

template <class Fn>
void expectThrows(Fn&& fn, const char* substr, const char* label) {
  ++gChecks;
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(substr) == std::string::npos) {
      std::fprintf(stderr, "FAIL %s: expected '%s', got '%s'\n", label, substr, e.what());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL %s: did not throw\n", label);
  std::exit(1);
}

std::string jsonEsc(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '\n') out += "\\n";
    else if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else out.push_back(c);
  }
  return out;
}

std::string makeUserCcdMymod1() {
  return
      "data_MYMOD1\n"
      "_chem_comp.id MYMOD1\n"
      "_chem_comp.type 'L-PEPTIDE LINKING'\n"
      "_chem_comp.mon_nstd_parent_comp_id SER\n"
      "_chem_comp.one_letter_code S\n"
      "#\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "MYMOD1 N N 0 N -0.5 1.4 0.0\n"
      "MYMOD1 CA C 0 N 0.0 0.0 0.0\n"
      "MYMOD1 C C 0 N 1.5 0.0 0.0\n"
      "MYMOD1 O O 0 N 2.1 1.0 0.0\n"
      "MYMOD1 CB C 0 N -0.2 -0.8 1.2\n"
      "MYMOD1 OG O 0 N -0.2 -2.2 1.2\n"
      "#\n"
      "loop_\n"
      "_chem_comp_bond.comp_id\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "_chem_comp_bond.pdbx_aromatic_flag\n"
      "MYMOD1 N CA SING N\n"
      "MYMOD1 CA C SING N\n"
      "MYMOD1 C O DOUB N\n"
      "MYMOD1 CA CB SING N\n"
      "MYMOD1 CB OG SING N\n"
      "#\n";
}

void testWrappedSequenceWithPtmAfterNewline() {
  lf::Json j = lf::parseJson(R"({
    "name": "wrapped_ctx",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [{
      "protein": {
        "id": "A",
        "sequence": "AC\nDE",
        "modifications": [{"ptmType": "PCA", "ptmPosition": 4}],
        "proteinContext": {
          "residues": ["GLY", "ALA", "CYS", "ASP", "PCA", "VAL"],
          "indices": [1, 2, 3, 4]
        }
      }
    }]
  })");
  const lf::Job job = lf::jobFromJson(j);
  check(job.entities.size() == 1 && job.entities[0].proteinContext.has_value(),
        "wrapped sequence with PTM after newline accepts matching proteinContext");
  const auto& ctx = *job.entities[0].proteinContext;
  check(ctx.residues == std::vector<std::string>({"GLY", "ALA", "CYS", "ASP", "PCA", "VAL"}),
        "wrapped proteinContext residues preserved");
  check(ctx.indices == std::vector<int>({1, 2, 3, 4}),
        "wrapped proteinContext indices preserved");
  const lf::Expanded expanded = lf::expandEntities(job.entities);
  check(expanded.chains.size() == 1 && expanded.chains[0] == "ACDE",
        "expandEntities cleans wrapped sequence consistently");
}

void testNullProteinContextJsonAndCif() {
  // JSON path
  lf::Json j = lf::parseJson(R"({
    "name": "null_ctx",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [{
      "protein": {
        "id": "A",
        "sequence": "ACDE",
        "proteinContext": null
      }
    }]
  })");
  const lf::Job job = lf::jobFromJson(j);
  check(job.entities.size() == 1 && !job.entities[0].proteinContext.has_value(),
        "JSON proteinContext: null treated as absent");

  // Structural CIF / folding_input path
  const auto tmpPath = std::filesystem::temp_directory_path() / "lf_protein_context_null_test.cif";
  struct Cleanup {
    std::filesystem::path p;
    ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
  } cleanup{tmpPath};
  {
    std::ofstream f(tmpPath, std::ios::binary);
    f << "data_null_ctx_cif\n"
      << "_folding_input.version 1\n"
      << "_folding_input.mode controls\n"
      << "_folding_input.json '{\"chains\":{\"A\":{\"proteinContext\":null}}}'\n"
      << "loop_\n"
      << "_entity.id\n_entity.type\n"
      << "1 polymer\n"
      << "loop_\n"
      << "_entity_poly.entity_id\n_entity_poly.type\n"
      << "1 'polypeptide(L)'\n"
      << "loop_\n"
      << "_struct_asym.id\n_struct_asym.entity_id\n"
      << "A 1\n"
      << "loop_\n"
      << "_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      << "1 1 ALA\n"
      << "1 2 GLY\n"
      << "loop_\n"
      << "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      << "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
      << "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
      << "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      << "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
      << "_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n"
      << "ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 1.0 0.0 1 ALA A N 1\n"
      << "ATOM 2 C CA . ALA A 1 1 ? 1.4 0.0 0.0 1.0 0.0 1 ALA A CA 1\n"
      << "ATOM 3 C C . ALA A 1 1 ? 2.0 1.4 0.0 1.0 0.0 1 ALA A C 1\n"
      << "ATOM 4 O O . ALA A 1 1 ? 1.3 2.4 0.0 1.0 0.0 1 ALA A O 1\n"
      << "ATOM 5 C CB . ALA A 1 1 ? 2.0 -0.8 1.2 1.0 0.0 1 ALA A CB 1\n"
      << "ATOM 6 N N . GLY A 1 2 ? 3.3 1.5 0.0 1.0 0.0 2 GLY A N 1\n"
      << "ATOM 7 C CA . GLY A 1 2 ? 4.0 2.8 0.0 1.0 0.0 2 GLY A CA 1\n"
      << "ATOM 8 C C . GLY A 1 2 ? 5.5 2.8 0.0 1.0 0.0 2 GLY A C 1\n"
      << "ATOM 9 O O . GLY A 1 2 ? 6.1 3.8 0.0 1.0 0.0 2 GLY A O 1\n";
  }
  lf::input::Prepared prep = lf::input::prepare(tmpPath, lf::Args({"out", "--family=alphafold3"}));
  const lf::Job cifJob = lf::jobFromJson(prep.job);
  check(!cifJob.entities.empty() && cifJob.entities[0].type == "protein" && !cifJob.entities[0].proteinContext.has_value(),
        "structural CIF proteinContext: null treated as absent");
}

void testUserCcdCodeInProteinContextJsonAndCif() {
  const std::string userCcd = makeUserCcdMymod1();
  // JSON path: MYMOD1 appears both at retained position 3 and as an unretained flanking residue.
  const std::string rawJson =
      "{\"name\":\"userccd_ctx\",\"dialect\":\"alphafold3\",\"version\":4,\"modelSeeds\":[1],"
      "\"userCCD\":\"" + jsonEsc(userCcd) + "\","
      "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"ACSE\","
      "\"modifications\":[{\"ptmType\":\"MYMOD1\",\"ptmPosition\":3}],"
      "\"proteinContext\":{\"residues\":[\"GLY\",\"ALA\",\"CYS\",\"MYMOD1\",\"GLU\",\"MYMOD1\"],"
      "\"indices\":[1,2,3,4]}}}]}";
  lf::Json j = lf::parseJson(rawJson);
  const lf::Job job = lf::jobFromJson(j);
  check(job.entities.size() == 1 && job.entities[0].proteinContext.has_value(),
        "JSON userCCD code MYMOD1 accepted in proteinContext");
  check(job.entities[0].proteinContext->residues[3] == "MYMOD1" &&
        job.entities[0].proteinContext->residues[5] == "MYMOD1",
        "MYMOD1 preserved in proteinContext residues");

  // Structural CIF / folding_input path with userCCD MYMOD1
  const auto tmpPath = std::filesystem::temp_directory_path() / "lf_protein_context_userccd_test.cif";
  struct Cleanup {
    std::filesystem::path p;
    ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
  } cleanup{tmpPath};
  {
    std::ofstream f(tmpPath, std::ios::binary);
    f << "data_userccd_ctx_cif\n"
      << "_folding_input.version 1\n"
      << "_folding_input.mode controls\n"
      << "_folding_input.json '{\"chains\":{\"A\":{\"proteinContext\":{\"residues\":[\"GLY\",\"ALA\",\"MYMOD1\",\"MYMOD1\"],\"indices\":[1,2]}}}}'\n"
      << "loop_\n"
      << "_entity.id\n_entity.type\n"
      << "1 polymer\n"
      << "loop_\n"
      << "_entity_poly.entity_id\n_entity_poly.type\n"
      << "1 'polypeptide(L)'\n"
      << "loop_\n"
      << "_struct_asym.id\n_struct_asym.entity_id\n"
      << "A 1\n"
      << "loop_\n"
      << "_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      << "1 1 ALA\n"
      << "1 2 MYMOD1\n"
      << "loop_\n"
      << "_chem_comp.id\n_chem_comp.type\n_chem_comp.mon_nstd_parent_comp_id\n_chem_comp.one_letter_code\n"
      << "MYMOD1 'L-PEPTIDE LINKING' SER S\n"
      << "loop_\n"
      << "_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      << "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      << "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      << "MYMOD1 N N 0 N -0.5 1.4 0.0\n"
      << "MYMOD1 CA C 0 N 0.0 0.0 0.0\n"
      << "MYMOD1 C C 0 N 1.5 0.0 0.0\n"
      << "MYMOD1 O O 0 N 2.1 1.0 0.0\n"
      << "MYMOD1 CB C 0 N -0.2 -0.8 1.2\n"
      << "MYMOD1 OG O 0 N -0.2 -2.2 1.2\n"
      << "loop_\n"
      << "_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      << "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
      << "MYMOD1 N CA SING N\n"
      << "MYMOD1 CA C SING N\n"
      << "MYMOD1 C O DOUB N\n"
      << "MYMOD1 CA CB SING N\n"
      << "MYMOD1 CB OG SING N\n"
      << "loop_\n"
      << "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      << "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
      << "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
      << "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      << "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
      << "_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n"
      << "ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 1.0 0.0 1 ALA A N 1\n"
      << "ATOM 2 C CA . ALA A 1 1 ? 1.4 0.0 0.0 1.0 0.0 1 ALA A CA 1\n"
      << "ATOM 3 C C . ALA A 1 1 ? 2.0 1.4 0.0 1.0 0.0 1 ALA A C 1\n"
      << "ATOM 4 O O . ALA A 1 1 ? 1.3 2.4 0.0 1.0 0.0 1 ALA A O 1\n"
      << "ATOM 5 C CB . ALA A 1 1 ? 2.0 -0.8 1.2 1.0 0.0 1 ALA A CB 1\n"
      << "HETATM 6 N N . MYMOD1 A 1 2 ? 3.3 1.5 0.0 1.0 0.0 2 MYMOD1 A N 1\n"
      << "HETATM 7 C CA . MYMOD1 A 1 2 ? 4.0 2.8 0.0 1.0 0.0 2 MYMOD1 A CA 1\n"
      << "HETATM 8 C C . MYMOD1 A 1 2 ? 5.5 2.8 0.0 1.0 0.0 2 MYMOD1 A C 1\n"
      << "HETATM 9 O O . MYMOD1 A 1 2 ? 6.1 3.8 0.0 1.0 0.0 2 MYMOD1 A O 1\n"
      << "HETATM 10 C CB . MYMOD1 A 1 2 ? 3.8 3.6 1.2 1.0 0.0 2 MYMOD1 A CB 1\n"
      << "HETATM 11 O OG . MYMOD1 A 1 2 ? 3.8 5.0 1.2 1.0 0.0 2 MYMOD1 A OG 1\n";
  }
  lf::input::Prepared prep = lf::input::prepare(tmpPath, lf::Args({"out", "--family=alphafold3"}));
  const lf::Job cifJob = lf::jobFromJson(prep.job);
  check(!cifJob.entities.empty() && cifJob.entities[0].type == "protein" && cifJob.entities[0].proteinContext.has_value(),
        "structural CIF userCCD code MYMOD1 accepted in proteinContext");
  check(cifJob.entities[0].proteinContext->residues == std::vector<std::string>({"GLY", "ALA", "MYMOD1", "MYMOD1"}),
        "structural CIF MYMOD1 proteinContext residues preserved");
}

void testNegativeCasesRefused() {
  // Undeclared 6-char code must still be refused.
  expectThrows([] {
    lf::Json j = lf::parseJson(R"({
      "name": "bad_code",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "sequences": [{
        "protein": {
          "id": "A",
          "sequence": "AC",
          "proteinContext": {"residues": ["ALA", "CYS", "UNDECL1"], "indices": [0, 1]}
        }
      }]
    })");
    (void)lf::jobFromJson(j);
  }, "invalid proteinContext CCD code", "undeclared_code");

  // Mismatched retained length on wrapped sequence must still be refused.
  expectThrows([] {
    lf::Json j = lf::parseJson(R"({
      "name": "bad_len",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "sequences": [{
        "protein": {
          "id": "A",
          "sequence": "AC\nDE",
          "proteinContext": {"residues": ["ALA", "CYS", "ASP", "GLU"], "indices": [0, 1, 2]}
        }
      }]
    })");
    (void)lf::jobFromJson(j);
  }, "invalid proteinContext", "mismatched_length");

  // Mismatched retained residue code must still be refused.
  expectThrows([] {
    lf::Json j = lf::parseJson(R"({
      "name": "bad_res",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [1],
      "sequences": [{
        "protein": {
          "id": "A",
          "sequence": "AC\nDE",
          "proteinContext": {"residues": ["GLY", "CYS", "ASP", "GLU"], "indices": [0, 1, 2, 3]}
        }
      }]
    })");
    (void)lf::jobFromJson(j);
  }, "retained residue does not match", "mismatched_residue");
}

}  // namespace

int main() {
  testWrappedSequenceWithPtmAfterNewline();
  testNullProteinContextJsonAndCif();
  testUserCcdCodeInProteinContextJsonAndCif();
  testNegativeCasesRefused();
  std::printf("protein_context_validation_test: OK (%d checks)\n", gChecks);
  return 0;
}
