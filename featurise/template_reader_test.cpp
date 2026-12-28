// c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra featurise/template_reader_test.cpp -o template_reader_test
#include "templates.h"
#include "nucleo_templates.h"
#include <cassert>
#include <iostream>

using namespace lf;

static void coordinates() {
  const std::string head =
      "data_coords\nloop_\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.label_seq_id\n_atom_site.occupancy\n";
  const std::string axes = "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n";
  for (char axis : std::string("xyz")) {
    auto columns = axes;
    auto pos = columns.find(std::string("_atom_site.Cartn_") + axis);
    columns.erase(pos, columns.find('\n', pos) + 1 - pos);
    assert(residuesFromCif(head + columns + "CA GLY 1 1 2 3\n", nullptr).residues.empty());

    for (const char* bad : {"?", ".", "NaN", "Infinity", "-Infinity", "1e309", "1e39", "-1e39"}) {
      std::string xyz[] = {"1", "2", "3"};
      xyz[axis - 'x'] = bad;
      BuildOptions o;
      o.text = head + axes + "N GLY 1 1 0 0 0\nC GLY 1 1 2 1 0\nCA GLY 1 1 " +
               xyz[0] + " " + xyz[1] + " " + xyz[2] + "\nCA GLY 2 0 4 5 6\n";
      o.query = "GG"; o.tokens = 2;
      for (bool atom37 : {false, true}) {
        o.atom37 = atom37;
        auto t = buildTemplate(o).slot;
        assert(t.atoms == 3 && t.atomMask[1] == 0 && t.atomMask[t.slots + 1] == 1);
        assert(t.atomPositions[(t.slots + 1) * 3] == 4);  // occupancy zero, all axes present
        for (float v : t.atomPositions) assert(std::isfinite(v));
        if (atom37) continue;
        auto g = templateGeometry(t, {1, 1, 1, 1}, 2, false);
        assert(g.backboneMask2d[0] == 0 && g.pseudoBetaMask2d[0] == 0 && g.pseudoBetaMask2d[3] == 1);
        for (float v : g.unitVector) assert(std::isfinite(v));
      }
    }
  }
  // An invalid alternate must not displace a usable one, even with higher occupancy.
  const auto s = residuesFromCif(head + axes + "_atom_site.label_alt_id\n"
                                 "CA GLY 1 1 1 ? 3 A\nCA GLY 1 0 4 5 6 B\n", nullptr);
  assert(s.sequence == "G" && s.residues[0].atom("CA"));
  assert(s.residues[0].atom("CA")->at(1) == 5);
}

static const std::string poly =
    "data_seq\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n";
static const std::string atoms =
    "loop_\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
    "_atom_site.label_entity_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
    "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n";
static const std::string label = "_atom_site.label_seq_id\n";

static void residueIds() {
  // No label_seq_id column. As in a PDB, 101, 101A, 101B and 102 are four residues.
  BuildOptions o;
  o.text = "data_ins\n" + atoms +
           "CA ALA X 1 A 101 ? 1 0 0\nCA GLY X 1 A 101 A 2 0 0\n"
           "CA SER X 1 A 101 B 3 0 0\nCA THR X 1 A 102 . 4 0 0\n";
  auto s = residuesFromCif(o.text, nullptr);
  assert(s.sequence == "AGST" && s.residues[1].number == "101A" && s.residues[2].number == "101B");
  std::vector<std::pair<int, int>> mapping = {{0, 0}, {1, 1}, {2, 2}, {3, 3}};
  o.query = "AGST"; o.tokens = 4; o.mapping = &mapping;
  auto t = buildTemplate(o).slot;
  for (int i = 0; i < 4; ++i) assert(t.atomPositions[(i * NUM_DENSE + 1) * 3] == i + 1);

  // Non-numeric author IDs with numbered labels, missing values or no column.
  for (std::string mode : {"numbered", ".", "?", ""}) {
    std::string text = "data_auth\n" + atoms + (mode.empty() ? "" : label);
    const char* ids[] = {"101A", "101B", "AA", "BB"};
    const char* names[] = {"ALA", "GLY", "SER", "THR"};
    for (int i = 0; i < 4; ++i) {
      text += std::string("CA ") + names[i] + " X 1 A " + ids[i] + " ? " + std::to_string(i + 1) +
              " 0 0 " + (mode == "numbered" ? std::to_string(i + 1) : mode) + "\n";
    }
    o.text = text;
    auto mapped = buildTemplate(o).slot;
    assert(mapped.aatype == t.aatype && mapped.atomPositions == t.atomPositions && mapped.atomMask == t.atomMask);
  }
  s = residuesFromCif("data_pair\n" + atoms + "CA ALA X 1 A 101A ? 1 0 0\nCA GLY X 1 A 101 A 2 0 0\n", nullptr);
  assert(s.sequence == "AG");

  s = residuesFromCif("data_prime\n" + atoms + "CA ALA X 1 A AA ? 1 0 0\nCA GLY X 1 A AA' ? 2 0 0\n", nullptr);
  assert(s.sequence == "AG" && s.residues[1].number == "AA'");

  // X:1 and Y:1 share one author chain and number. Select alternates independently.
  const std::string split = atoms + label + "_atom_site.label_alt_id\n_atom_site.occupancy\n"
      "CA ALA X 1 A 42 ? 1 0 0 1 A 1\nCA ALA X 1 A 42 ? 2 0 0 1 B 0\n"
      "CA GLY Y 2 A 42 ? 3 0 0 1 A 0\nCA GLY Y 2 A 42 ? 4 0 0 1 B 1\n"
      "N ALA X 1 A 43 B 5 0 0 1 . 1\n";
  o.text = "data_split\n" + split;
  s = residuesFromCif(o.text, nullptr);
  assert(s.sequence == "AG" && s.counted == 2 && s.residues[0].atom("N"));
  mapping.resize(2); o.query = "AG"; o.tokens = 2;
  t = buildTemplate(o).slot;
  assert(t.atomPositions[3] == 1 && t.atomPositions[(NUM_DENSE + 1) * 3] == 4);
  o.text = poly + "1 1 ALA\n1 2 SER\n2 1 GLY\n#\n" + split;
  o.policy.seqres = true; o.query = "ASG"; o.tokens = 3;
  mapping.push_back({2, 2});
  assert((buildTemplate(o).slot.aatype == std::vector<int>{0, 15, 7}));
  o.policy.seqres = false; o.policy.boltzOffsets = true;
  s = residuesFromCif(o.text, nullptr, o.policy);
  assert((s.fullSequence == std::vector<std::string>{"ALA", "SER", "GLY"}));
}

static void quotedSequence() {
  const std::string a = "CA ALA X 1 A 101 ? 1 2 3 1\n";
  const std::string g = "CA GLY X 1 A 102 ? 4 5 6 ";
  BuildOptions o;
  std::vector<std::pair<int, int>> map = {{0, 0}, {1, 1}, {2, 2}};
  o.mapping = &map; o.query = "ASG"; o.tokens = 3; o.policy.seqres = true;
  for (std::string row : {"1 2 SER", "1 2 \"SER\"", "1 2 'SER'", "'1' 2 SER", "1 '2' SER", "1 \"2\" SER"}) {
    o.text = poly + "1 1 ALA\n" + row + "\n1 2 VAL\n1 3 GLY\n#\n" + atoms + label + a + g + "3\n";
    auto t = buildTemplate(o).slot;
    assert((t.aatype == std::vector<int>{0, 15, 7}));  // first monomer at position 2
    assert(t.atomMask[1] && !t.atomMask[NUM_DENSE + 1] && t.atomMask[2 * NUM_DENSE + 1]);
  }
  // #73: Boltz-2 uses the full sequence even when every residue is resolved.
  o.policy.seqres = false; o.policy.boltzOffsets = true;
  o.query = "AG"; o.tokens = 2; o.mapping = nullptr;
  for (std::string rows : {"1 1 ALA\n1 2 \"GLY\"", "\"1\" 1 ALA\n\"1\" 2 GLY", "'1' '1' ALA\n'1' '2' 'GLY'"}) {
    o.text = poly + rows + "\n#\n" + atoms + label + a + g + "2\n";
    auto t = buildTemplate(o).slot;
    assert((t.aatype == std::vector<int>{0, 7}) && t.atoms == 2);
  }
}

int main() {
  // AF3 job IDs are alphabetic. Direct callers can also supply numeric IDs.
  assert(rnaChainKey("1", {"1", "0"}) == 0);
  assert(rnaChainKey("0", {"1", "0"}) == 1);
  assert(rnaChainKey("chain_0", {"1", "0"}) == 0);
  assert(rnaChainKey("A", {"Y", "Z"}) == -1);
  assert(rnaChainKey("A", {"", "Z"}) == -1);
  assert(rnaChainKey("B", {}) == 1);
  for (std::string header : {"loop_ # header\n", "loop_\n# comment\n", "LOOP_ "}) {
    const auto body = header + "_atom_site.label_atom_id # first\n# between tags\n_atom_site.Cartn_x "
                      "_atom_site.Cartn_y _atom_site.Cartn_z\nCA 1 2 3\nN 4 5 6\n";
    const auto block = "data_right\n" + header + "_entity_poly_seq.entity_id _entity_poly_seq.num\n"
                       "# comment\n_entity_poly_seq.mon_id 1 1 ALA\n" + body;
    const auto all = "data_empty\n" + block + "data_next\n";
    assert(cif_detail::firstAtomSiteBlock(all) == block);
    const auto read = parseCifAtoms(all);
    assert(read.size() == 2 && read[0].name == "CA" && read[1].z == 6);
    assert(parseCifPolySeq(block).at("1").at(0) == std::make_pair(1, std::string("ALA")));
    // The last tag is followed by the *first* column's value, not its own scalar value.
    const auto component = header + "_chem_comp.type\n_chem_comp.id NON-POLYMER ABC\n";
    assert(cifValue(component, "_chem_comp.id") == "ABC");
    const auto ccd = loopOf(header + "_chem_comp_atom.atom_id # atom\n# element\n_chem_comp_atom.type_symbol\nC1 C\n", "_chem_comp_atom");
    assert((ccd.rows == std::vector<std::vector<std::string>>{{"C1", "C"}}));
  }
  coordinates();
  residueIds();
  quotedSequence();

  // Regression tests for PR 1 audit findings (#1-#4).
  {
    // #1: Case-insensitive CifLoopView::col and single-row key comparisons.
    const std::string upperLig =
        "DATA_LIG\n"
        "_CHEM_COMP.ID LIG\n"
        "_CHEM_COMP.TYPE NON-POLYMER\n"
        "LOOP_\n"
        "_CHEM_COMP_ATOM.ATOM_ID\n"
        "_CHEM_COMP_ATOM.TYPE_SYMBOL\n"
        "_CHEM_COMP_ATOM.PDBX_MODEL_CARTN_X_IDEAL\n"
        "_CHEM_COMP_ATOM.PDBX_MODEL_CARTN_Y_IDEAL\n"
        "_CHEM_COMP_ATOM.PDBX_MODEL_CARTN_Z_IDEAL\n"
        "FE Fe 0.0 0.0 0.0\n"
        "C1 C 2.0 0.0 0.0\n"
        "LOOP_\n"
        "_CHEM_COMP_BOND.ATOM_ID_1\n"
        "_CHEM_COMP_BOND.ATOM_ID_2\n"
        "_CHEM_COMP_BOND.VALUE_ORDER\n"
        "_CHEM_COMP_BOND.PDBX_METAL_COORDINATION_FLAG\n"
        "FE C1 SING Y\n";
    const auto av = loopViewOf(upperLig, "_chem_comp_atom");
    assert(av.col("atom_id") == 0 && av.col("type_symbol") == 1 && av.numRows() == 2);
    const auto comp = parseCcdComponent(upperLig);
    assert(comp.code == "LIG" && comp.atoms.size() == 2 && comp.atoms[0].name == "FE" && comp.atoms[1].name == "C1");
    bool metalThrew = false;
    try { rejectDeclaredCcdMetalBonds(upperLig); } catch (const std::runtime_error&) { metalThrew = true; }
    assert(metalThrew);

    const std::string singleUpper =
        "DATA_S\n"
        "_CHEM_COMP_ATOM.ATOM_ID\n;C1\n;\n"
        "_CHEM_COMP_ATOM.Type_Symbol C\n";
    const auto sv = loopViewOf(singleUpper, "_chem_comp_atom");
    assert(sv.col("atom_id") == 0 && sv.col("type_symbol") == 1 && sv.numRows() == 1);
    assert(sv.cell(0, 0) == "C1" && sv.cell(0, 1) == "C");
  }
  {
    // #2: loopViewOf rolls back when an empty unrelated loop_ is followed by a scalar tag.
    const std::string emptyLoop =
        "data_X\n"
        "loop_\n"
        "_other.a\n"
        "_chem_comp_atom.atom_id C1\n"
        "_chem_comp_atom.type_symbol C\n";
    const auto lv = loopViewOf(emptyLoop, "_chem_comp_atom");
    assert(lv.columns.size() == 2 && lv.numRows() == 1);
    assert(lv.cell(0, 0) == "C1" && lv.cell(0, 1) == "C");
  }
  {
    // #3: occupancy validation parity between single-line and multiline paths when altLoc is empty.
    const std::string badSingle =
        "data_occ\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.label_alt_id\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
        "ATOM CA ALA A 1 . 0.0 0.0 0.0 1.0junk\n";
    const std::string badMulti =
        "data_occ\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.label_alt_id\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
        "ATOM\n;CA\n;\nALA A 1 . 0.0 0.0 0.0 1.0junk\n";
    for (const std::string& txt : {badSingle, badMulti}) {
      bool threw = false;
      try { (void)residuesFromCif(txt, nullptr); } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("occupancy") != std::string::npos;
      }
      assert(threw);
    }
  }
  {
    // #4a: parseCifAtoms(cif, rnaTemplate=true) with `; loop_` on closing semicolon line.
    const std::string rnaTwoLoops =
        "data_rna\n"
        "loop_\n_atom_site.label_atom_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.pdbx_PDB_ins_code\n"
        "CA 1 2 3\n;note\n; loop_\n"
        "_atom_site.label_atom_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "N 4 5 6\n";
    const auto rnaAtoms = parseCifAtoms(rnaTwoLoops, /*rnaTemplate=*/true);
    assert(rnaAtoms.size() == 2 && rnaAtoms[0].name == "CA" && rnaAtoms[1].name == "N");

    // #4b: scalar tag following closing column-1 ';' on the same line.
    const std::string afterSemi =
        "data_Y\n_other.note\n;hello\n; _chem_comp.id FOO\n";
    assert(cifValue(afterSemi, "_chem_comp.id") == "FOO");
    assert(scanChemCompMeta(afterSemi).code == "FOO");
    const auto cv = loopViewOf(afterSemi, "_chem_comp");
    assert(cv.numRows() == 1 && cv.col("id") == 0 && cv.cell(0, 0) == "FOO");

    // Cleanup: semicolon field with loop_ inside _entity_poly_seq must not truncate bodyEnd.
    const std::string polySemi =
        "data_ps\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
        "1 1 ALA\n;loop_\n_fake.tag\n;\n1 2 GLY\n" +
        atoms + label + "CA ALA X 1 A 1 ? 1 2 3 1\nCA GLY X 1 A 2 ? 4 5 6 2\n";
    assert(parseCifPolySeq(polySemi).at("1").size() == 2);
    TemplatePolicy pol;
    pol.boltzOffsets = true;
    const auto ps = residuesFromCif(polySemi, nullptr, pol);
    assert(ps.sequence == "AG" && (ps.fullSequence == std::vector<std::string>{"ALA", "GLY"}));
  }

  std::cout << "Template reader passed\n";
}
