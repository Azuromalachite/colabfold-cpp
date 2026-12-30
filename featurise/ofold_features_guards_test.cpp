// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/ofold_features_guards_test.cpp -o /tmp/ofold_features_guards_test && /tmp/ofold_features_guards_test
#include "ofold_features.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static std::string makeMinimalUserCcd(const std::string& code, const std::string& elem,
                                      const std::string& x, const std::string& y,
                                      const std::string& z, const std::string& charge) {
  return "data_" + code + "\n"
         "_chem_comp.id " + code + "\n"
         "_chem_comp.type NON-POLYMER\n"
         "loop_\n"
         "_chem_comp_atom.atom_id\n"
         "_chem_comp_atom.type_symbol\n"
         "_chem_comp_atom.charge\n"
         "_chem_comp_atom.pdbx_leaving_atom_flag\n"
         "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
         "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
         "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
         "A1 " + elem + " " + charge + " N " + x + " " + y + " " + z + "\n";
}

static std::string makeTwoResTemplateCif(const std::string& x0, const std::string& x1) {
  return "data_TPL\n"
         "loop_\n"
         "_entity_poly_seq.entity_id\n"
         "_entity_poly_seq.num\n"
         "_entity_poly_seq.mon_id\n"
         "1 1 ALA\n"
         "1 2 ALA\n"
         "loop_\n"
         "_atom_site.group_PDB\n"
         "_atom_site.id\n"
         "_atom_site.label_atom_id\n"
         "_atom_site.label_comp_id\n"
         "_atom_site.label_asym_id\n"
         "_atom_site.label_entity_id\n"
         "_atom_site.label_seq_id\n"
         "_atom_site.Cartn_x\n"
         "_atom_site.Cartn_y\n"
         "_atom_site.Cartn_z\n"
         "_atom_site.pdbx_PDB_model_num\n"
         "ATOM 1 N  ALA A 1 1 " + x0 + " 0.0 0.0 1\n"
         "ATOM 2 CA ALA A 1 1 " + x0 + " 1.4 0.0 1\n"
         "ATOM 3 C  ALA A 1 1 " + x0 + " 2.8 0.0 1\n"
         "ATOM 4 CB ALA A 1 1 " + x0 + " 1.4 1.5 1\n"
         "ATOM 5 N  ALA A 1 2 " + x1 + " 0.0 0.0 1\n"
         "ATOM 6 CA ALA A 1 2 " + x1 + " 1.4 0.0 1\n"
         "ATOM 7 C  ALA A 1 2 " + x1 + " 2.8 0.0 1\n"
         "ATOM 8 CB ALA A 1 2 " + x1 + " 1.4 1.5 1\n";
}

int main() {
  // 1. readA3m / readA3mFlat must preserve '|' (ASCII 124) while dropping lowercase insertions.
  {
    const std::string a3m = ">q\nA|C\n>h\nAa|cC\n";
    auto parsed = lf::ofold::readA3m(a3m);
    assert(parsed.seqs.size() == 2);
    assert(parsed.seqs[0] == "A|C");
    assert(parsed.seqs[1] == "A|C");
    assert(parsed.dels[1].size() == 3);
    assert(parsed.dels[1][0] == 0 && parsed.dels[1][1] == 1 && parsed.dels[1][2] == 1);

    auto flat = lf::ofold::readA3mFlat(a3m);
    assert(flat.rows == 2 && flat.width == 3);
    assert(flat.rowView(0) == "A|C");
    assert(flat.rowView(1) == "A|C");
    assert(flat.delAt(flat.width + 0) == 0 && flat.delAt(flat.width + 1) == 1 && flat.delAt(flat.width + 2) == 1);
  }

  // 2. Hydrogen-only ligand before a protein chain must still produce dense 0-based referenceSpaceId.
  {
    lf::Args emptyArgs({});
    lf::ofold::CcdSource ccd(emptyArgs);
    ccd.addUser(makeMinimalUserCcd("H2X", "H", "0.0", "0.0", "0.0", "0"));

    lf::ofold::Input in;
    lf::ofold::Chain lig;
    lig.kind = "ligand";
    lig.id = "L";
    lig.codes = {"H2X"};
    lf::ofold::Chain prot;
    prot.kind = "protein";
    prot.id = "A";
    prot.codes = {"ALA"};
    in.chains = {lig, prot};

    auto F = lf::ofold::featurise(in, ccd, 8);
    assert(!F.referenceSpaceId.empty());
    for (int sid : F.referenceSpaceId) assert(sid == 0);
  }

  // 3. Valid float32-range template coords (+/-1e20) whose squared distance exceeds FLT_MAX
  //    must not trigger float-cast-overflow UB in distogram calculation.
  {
    lf::Args emptyArgs({});
    lf::ofold::CcdSource ccd(emptyArgs);

    lf::ofold::Input in;
    lf::ofold::Chain prot;
    prot.kind = "protein";
    prot.id = "A";
    prot.codes = {"ALA", "ALA", "ALA", "ALA", "ALA"};
    lf::ofold::Template tpl;
    tpl.mmcif = makeTwoResTemplateCif("1e20", "-1e20");
    tpl.map = {{0, 0}, {1, 1}};
    prot.templates.push_back(tpl);
    in.chains = {prot};

    auto F = lf::ofold::featurise(in, ccd, 8);
    assert(F.T == 5);
    int pbmOnes = 0;
    for (float v : F.pseudoBetaMask) if (v > 0.f) ++pbmOnes;
    assert(pbmOnes >= 4);   // proves both +/-1e20 template residues reached the distogram loop
    for (float v : F.distogram) assert(v == 0.f);
  }

  // 4. Out-of-float32-range CCD coordinates and charges must throw cleanly instead of UB.
  {
    auto expectThrow = [](auto fn, const char* what) {
      bool threw = false;
      try { fn(); } catch (const std::exception&) { threw = true; }
      if (!threw) { std::fprintf(stderr, "expected throw for %s\n", what); assert(false); }
    };

    expectThrow([]() {
      lf::Args emptyArgs({});
      lf::ofold::CcdSource ccd(emptyArgs);
      ccd.addUser(
          "data_BIG\n"
          "_chem_comp.id BIG\n"
          "_chem_comp.type NON-POLYMER\n"
          "loop_\n"
          "_chem_comp_atom.atom_id\n"
          "_chem_comp_atom.type_symbol\n"
          "_chem_comp_atom.charge\n"
          "_chem_comp_atom.pdbx_leaving_atom_flag\n"
          "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
          "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
          "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
          "C1 C 0 N 0.0 0.0 0.0\n"
          "C2 C 0 N 1e300 0.0 0.0\n");
      lf::ofold::Input in;
      lf::ofold::Chain lig;
      lig.kind = "ligand"; lig.id = "L"; lig.codes = {"BIG"};
      in.chains = {lig};
      (void)lf::ofold::featurise(in, ccd, 8);
    }, "CCD coord 1e300");

    expectThrow([]() {
      lf::Args emptyArgs({});
      lf::ofold::CcdSource ccd(emptyArgs);
      ccd.addUser(makeMinimalUserCcd("CHG", "C", "0.0", "0.0", "0.0", "1e300"));
      lf::ofold::Input in;
      lf::ofold::Chain lig;
      lig.kind = "ligand"; lig.id = "L"; lig.codes = {"CHG"};
      in.chains = {lig};
      (void)lf::ofold::featurise(in, ccd, 8);
    }, "CCD charge 1e300");
  }

  std::printf("ofold_features_guards_test: ok\n");
  return 0;
}
