// c++ -std=c++17 -O2 rfd4p/featurise/cif_inputs_test.cpp -o cif_inputs_test && ./cif_inputs_test
#define RFD4P_FEATURISE_NO_MAIN
#include "featurise.cpp"
#include <cassert>

using namespace rfd4p;
using std::string;
using std::vector;

template <class F> static void rejects(F fn, const string& field) {
  try { fn(); } catch (const std::runtime_error& e) {
    assert(string(e.what()).find(field) != string::npos);
    return;
  }
  assert(false);
}

int main() {
  const string text =
      "DaTa_Ex\nLoOp_\n_ATOM_SITE.LABEL_ATOM_ID\n_atom_SITE.Label_ASYM_id\n"
      "_ATOM_SITE.CARTN_X\n_atom_site.cartn_y\n_Atom_Site.Cartn_Z\n_atom_site.pdbx_pdb_MODEL_num\n"
      "_atom_site.ANNOTATION_SRC-component_1_atom\n_atom_site.CONDITION_coordinategroup_1_ATOM\n"
      "_atom_site.condition_sequence-probability-ala_1_residue\n"
      "Ca aB 4.25 1 2 1 'LoOp_' 7 0.5\nN aB 3 4 5 1 'DaTa_X' 7 0.5\nN aB 9 8 7 2 Q 0 0\nStOp_\n"
      "LoOp_\n_CONDITION_BASEPAIR_2_RESIDUE.IDX0\n_condition_basepair_2_residue.IdX1\n0 1\n";
  const auto block = cif::parseBlock(text);
  const auto site = cif::readAtomSite(block);
  assert(site.n == 2 && site.x[0] == 4.25 && site.y[0] == 1 && site.z[0] == 2);
  assert(site.atomName[0] == "Ca" && site.chainId[0] == "aB");
  const auto ann = cif::readAnnotations(site, block, site.selected);
  assert(ann.strings.at("annotation_src-component_1_atom") == vector<string>({"LoOp_", "DaTa_X"}));
  assert(ann.ints.at("condition_CoordinateGroup_1_atom")[1] == 7);
  assert(ann.floats.at("condition_sequence-probability-ALA_1_residue")[0] == 0.5);
  for (const string key : {"Cartn_x", "Cartn_y", "Cartn_z"}) {
    auto broken = block;
    broken.at("atom_site").erase(key);
    rejects([&] { cif::readAtomSite(broken); }, "_atom_site." + key);
    rejects([&] { fresh::prepareFreshBlock(broken, {}); }, "_atom_site." + key);
  }
  rejects([] { cif::parseBlock("LoOp_\n_X.A\n_x.a\n1 2\n"); }, "_x.a");
  rejects([] { cif::parseBlock("_X.A 1\n_X.a 2\n"); }, "_X.a");
  const auto words = cif::parseBlock(
      "DaTa_Id\nLOOP_\n_Meta.Txt\n'SToP_'\n;LoOp_\nDaTA_Text\n;\nSaVe_Name\n"
      "LOOP_\n_Tag.x\nMiXeD\nSAVE_\nLoOp_\n_Other.X\n'GloBAL_'\nGLOBAL_\n");
  assert(words.at("meta").at("txt") == vector<string>({"SToP_", "LoOp_\nDaTA_Text"}));
  assert(words.at("tag").at("x") == vector<string>({"MiXeD"}));
  assert(words.at("other").at("x") == vector<string>({"GloBAL_"}));

  const string src = "annotation_src-atom-index_1_atom", lists = "condition_basepair-partners_1_atom";
  assert(cif::basepairIndex(" +0 ") == 0 && cif::basepairIndex("-1") == -1);
  auto sparse = block;
  sparse[lists] = {{"idx0", {"2"}}, {"val0", {"0"}}};
  rejects([&] { cif::readAnnotations(site, sparse, site.selected); }, "outside input");
  atoms::AtomArray a;
  a.site = site;
  a.ann = ann;
  auto rejoined = atoms::concat({atoms::slice(a, 1, 2), atoms::slice(a, 0, 1)});
  assert(rejoined.ann.ints.at(src) == vector<int>({1,0}));
  assert(rejoined.ann.strings.at(lists) == vector<string>({"0","1"}));
  auto gap = a;
  gap.ann = {};
  vector<atoms::AtomArray> parts{a, gap, a};
  parts.back().ann.strings[lists][0] = "1,, 0,-1";
  featurise::remapBasepairSources(parts);
  const auto joined = atoms::concat(parts);
  assert(joined.ann.ints.at(src) == vector<int>({0,1,-1,-1,4,5}));
  assert(joined.ann.strings.at(lists) == vector<string>({"1","0","","","5,4","4"}));
  parts = {a, gap, a};
  parts[2].ann.ints[src].resize(1);
  featurise::remapBasepairSources(parts);
  assert(parts[2].ann.ints.at(src) == vector<int>({4,-1}) && parts[2].ann.strings.at(lists)[1].empty());
  for (const string invalid : {"2", "4294967296", "-2", "0x", "+-0", "1,+-0"}) {
    parts = {a, a};
    parts[0].ann.strings[lists][0] = invalid;
    rejects([&] { featurise::remapBasepairSources(parts); }, "atom index");
  }
  parts = {gap, a};
  parts[0].site.n = std::numeric_limits<int>::max();
  rejects([&] { featurise::remapBasepairSources(parts); }, "Too many atoms");
  std::puts("cif_inputs_test: ok");
}
