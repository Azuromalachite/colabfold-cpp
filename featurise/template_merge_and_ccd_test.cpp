// clang++ -std=c++17 -O2 -Wall -Wextra -pthread featurise/template_merge_and_ccd_test.cpp -o template_merge_and_ccd_test
// Exercise prepare-input and the AF3-family exporter offline, without weights or a CCD file.
#include "ccd.h"
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-field-initializers"  // existing partial aggregates in job.h and featurise.h
#endif
#include "featurise.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#include "folding_output.h"
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace lf;
namespace fs = std::filesystem;

void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

template<class T>
std::vector<T> tensor(const Af3Export& out, const std::string& name) {
  for (const auto& e : out.entries.list) if (e.name == name) {
    check(e.kind == (std::is_same_v<T, int> ? 'i' : 't'), "wrong type for " + name);
    std::vector<T> data(e.size());
    if (!data.empty()) std::memcpy(data.data(), e.data(), data.size() * sizeof(T));
    return data;
  }
  throw std::runtime_error("missing " + name);
}

std::string cif(const std::string& sequence, const std::string& rows, bool authorNames = false) {
  return "data_test\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n1 'polypeptide(L)'\n"
         "loop_\n_struct_asym.id\n_struct_asym.entity_id\nX 1\n"
         "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n" + sequence +
         "loop_\n_atom_site.id\n_atom_site.group_PDB\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
         "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
         "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
         "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n" +
         (authorNames ? "_atom_site.auth_atom_id\n" : "") + rows + "#\n";
}

void coordinateTargets(const fs::path& dir) {
  for (const std::string family : {"alphafold3", "boltz2"}) {
    for (const std::string alias : {"CA", "CX", "?", ""}) {
      const std::string suffix = alias.empty() ? "\n" : " " + alias + "\n";
      const auto source = cif("1 1 ALA\n1 2 GLY\n",
          "1 ATOM C CA ALA X 1 1 101 1 0 0 1 0" + suffix +
          "2 ATOM C CA GLY X 1 2 102 5 0 0 1 0" + suffix, !alias.empty());
      input::write(dir / "in.cif", source +
          "loop_\n_condition_CoordinateGroup_1_atom.idx0\n_condition_CoordinateGroup_1_atom.val\n0 7\n1 7\n#\n");
      const auto prepared = input::prepareToDir(dir / "in.cif", dir, Args({"--family=" + family}));
      std::vector<std::vector<JobTemplate>> slots;
      jobFromJson(input::read(prepared.jobPath), &slots);
      const auto& target = slots.at(0).at(0);
      const std::string context = family + " auth_atom_id=" + alias;
      check(target.coordinateTarget && target.mapping == std::vector<std::pair<int, int>>{{0, 0}, {1, 1}}, context);
      const auto sites = input::cif(target.text).at("atom_site");
      check(sites.at("label_atom_id") == std::vector<std::string>{"CA", "CA"}, context + " selected atoms");
      if (alias.empty()) {
        check(!sites.count("auth_atom_id"), "added an absent author column");
      } else {
        check(sites.at("auth_atom_id") == sites.at("label_atom_id"), context + " derived names");
        check(parseCifAtoms(source).at(1).name == alias, context + " external template");
        const auto original = input::cif(input::read(dir / "annotation_source.cif"));
        check(original.at("atom_site").at("auth_atom_id").at(1) == alias, context + " source names");
      }

      std::vector<std::string> args{"unused", "--no-weights", "--family=" + family, "--job=" + prepared.jobPath.string()};
      args.insert(args.end(), prepared.flags.begin(), prepared.flags.end());
      const auto out = exportAf3(Args(args));
      // Only Gly uses CA as its pseudo-beta. Boltz-2 stores that pair mask in sparse column 38.
      if (family == "alphafold3") {
        check(tensor<float>(out, "template.0.pseudoBetaMask2d") == std::vector<float>{0, 0, 0, 1}, context);
      } else {
        const auto idx = tensor<int>(out, "template.0.featuresIdx");
        const auto val = tensor<float>(out, "template.0.featuresVal");
        check(!idx.empty() && idx.size() == val.size() && idx.size() % 4 == 0, context + " sparse shape");
        std::vector<float> mask(4);
        for (size_t i = 0; i < idx.size(); ++i)
          if (idx[i] == 38) mask[i / (idx.size() / 4)] = val[i];
        check(mask == std::vector<float>{0, 0, 0, 1}, context);
      }
    }
  }
}

void templateMerges(const fs::path& dir) {
  const std::string sequence = "1 1 ALA\n1 2 SER\n1 3 GLY\n";
  const std::string alaGly =
      "1 ATOM N N  ALA X 1 1 101 0 0 0 1 0\n"
      "2 ATOM C CA ALA X 1 1 101 1 0 0 1 0\n"
      "3 ATOM C C  ALA X 1 1 101 2 1 0 1 0\n"
      "4 ATOM N N  GLY X 1 3 103 8 0 0 1 0\n"
      "5 ATOM C CA GLY X 1 3 103 9 0 0 1 0\n"
      "6 ATOM C C  GLY X 1 3 103 10 1 0 1 0\n";
  const std::string serine =
      "7 ATOM N N  SER X 1 2 102 4 0 0 1 0\n"
      "8 ATOM C CA SER X 1 2 102 5 0 0 1 0\n"
      "9 ATOM C C  SER X 1 2 102 6 1 0 1 0\n";
  const auto ag = cif(sequence, alaGly);
  const auto ser = cif(sequence, serine);
  input::write(dir / "t.cif", ag);
  input::write(dir / "u.cif", ser);
  const std::string t = (dir / "t.cif").string() + ":X@";
  const std::string u = (dir / "u.cif").string() + ":X@";
  auto fromFiles = [](const std::string& query, const std::string& spec) {
    return exportAf3(Args({"unused", "--no-weights", "--family=alphafold3", "--sequence=" + query, "--template=" + spec}));
  };
  auto fromJob = [&](const std::string& family, const std::string& indices) {
    input::write(dir / "job.json", R"({"name":"packed","modelSeeds":[1],"dialect":"alphafold3","version":4,
        "sequences":[{"protein":{"id":["A","B"],"sequence":"ASG","templates":[{"mmcif":)" + input::dump(input::value(ag)) +
        R"(,"queryIndices":)" + indices + R"(,"templateIndices":)" + indices + "}]}}]}");
    return exportAf3(Args({"unused", "--no-weights", "--family=" + family, "--job=" + (dir / "job.json").string()}));
  };
  const std::vector<int> asg{0, 15, 7}, packed{0, 15, 7, 0, 15, 7}, gaps{0, 21, 7, 0, 21, 7};
  check(tensor<int>(fromFiles("ASG", t + "0"), "template.0.aatype") == asg, "single chain");
  check(tensor<int>(fromJob("alphafold3", "[0,1,2]"), "template.0.aatype") == packed, "mapped Ser");
  check(tensor<int>(fromJob("alphafold3", "[0,2]"), "template.0.aatype") == gaps, "unmapped Ser");
  const auto unresolved = fromJob("alphafold3", "[1]");
  check(tensor<int>(unresolved, "template.0.aatype") == std::vector<int>{21, 15, 21, 21, 15, 21}, "Ser only");
  check(tensor<float>(unresolved, "template.0.backboneMask2d") == std::vector<float>(36, 0), "invented backbone");
  check(tensor<int>(fromJob("boltz2", "[0,1,2]"), "template.0.aatype") == gaps, "resolved-only templates");
  for (char join : {'&', '+'}) {
    const auto out = fromFiles("ASG:ASG", t + "0" + join + t + "1");
    check(tensor<int>(out, "template.0.aatype") == packed, "packed sequence");
    const auto mask = tensor<float>(out, "template.0.backboneMask2d");
    check(mask.size() == 36, "packed backbone shape");
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) {
        const bool visible = i % 3 != 1 && j % 3 != 1 && (join == '+' || i / 3 == j / 3);
        check(mask.at(6 * i + j) == visible, "packed backbone mask");
      }
  }
  for (const auto& spec : {t + "0+" + u + "0", u + "0+" + t + "0"}) {
    const auto out = fromFiles("ASG", spec);
    check(tensor<int>(out, "template.0.aatype") == asg, "complementary fragments");
    check(tensor<float>(out, "template.0.backboneMask2d") == std::vector<float>(9, 1), "incomplete backbone");
  }
  std::string error;
  try { fromFiles("ASG", t + "0+" + t + "0"); }
  catch (const std::runtime_error& e) { error = e.what(); }
  check(error == "two template slots both cover token 0", "wrong overlap diagnostic: " + error);

  BuildOptions options;
  options.query = "ASG"; options.tokens = 3; options.policy.seqres = true;
  options.text = ag;
  const auto left = buildTemplate(options).slot;
  options.text = ser;
  const auto right = buildTemplate(options).slot;
  const auto full = mergeTemplateSlots({left, right}, true);
  check(full.covered == 3 && full.atoms == 9 && full.aatype == asg, "merged coverage");
  options.text = cif(sequence, alaGly + serine);
  const auto whole = buildTemplate(options).slot;
  check(full.atomMask == whole.atomMask && full.atomPositions == whole.atomPositions, "fragment geometry");

  // Two unresolved assignments (Ser and Thr): keep the first, but always defer to actual geometry.
  TemplateSlot other;
  other.aatype = {GAP_AATYPE, 16, GAP_AATYPE};
  other.atomMask.resize(3 * NUM_DENSE);
  other.atomPositions.resize(9 * NUM_DENSE);
  const auto partial = mergeTemplateSlots({left, other}, true);
  check(partial.aatype == asg && partial.atoms == 6 && partial.covered == 2, "sequence-only coverage");
  check(partial.atomMask == left.atomMask && partial.atomPositions == left.atomPositions, "changed geometry");
  check(mergeTemplateSlots({other, left}, true).aatype[1] == 16, "first sequence assignment");
  check(mergeTemplateSlots({other, right}, true).aatype[1] == 15, "geometry takes precedence");
  check(mergeTemplateSlots({left, other}).aatype[1] == GAP_AATYPE, "resolved-only default");
}

void bondOrders(const fs::path& dir) {
  const std::string ccd =
      "data_QQQ\n_chem_comp.id QQQ\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n"
      "C1 C 0 0 0\nC2 C 1.3 0 0\n#\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\nC1 C2 ";
  const std::pair<std::string, float> cases[] = {
      {"SING", 1}, {"sing", 1}, {"DOUB", 2}, {"doub", 2}, {"DoUb", 2}, {"TRIP", 3}, {"trip", 3}};
  for (const auto& [order, n] : cases) {
    input::write(dir / "job.json", R"({"name":"bond","modelSeeds":[1],"dialect":"alphafold3","version":4,
        "sequences":[{"protein":{"id":"A","sequence":"A"}},{"ligand":{"id":"L","ccdCodes":["QQQ"]}}],
        "userCCD":)" + input::dump(input::value(ccd + order + "\n#\n")) + "}");
    const auto out = exportAf3(Args({"unused", "--no-weights", "--family=boltz2", "--job=" + (dir / "job.json").string()}));
    check(tensor<float>(out, "batch.bondOrderMatrix") == std::vector<float>{0, 0, 0, 0, 0, n, 0, n, 0}, "userCCD " + order);
  }
}
}  // namespace

int main() {
  std::string dir = (fs::temp_directory_path() / "template-merge-XXXXXX").string();
  if (!mkdtemp(dir.data())) throw std::runtime_error("cannot create test directory");
  try {
    coordinateTargets(dir);
    templateMerges(dir);
    bondOrders(dir);
  } catch (const std::exception& e) {
    fs::remove_all(dir);
    std::cerr << e.what() << '\n';
    return 1;
  }
  fs::remove_all(dir);
  std::cout << "Coordinate targets, template merging and inline CCD bond orders passed\n";
}
