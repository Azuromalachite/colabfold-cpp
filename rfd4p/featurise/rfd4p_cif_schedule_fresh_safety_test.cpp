// Offline regression test for three RFD4-Proteina real-input safety bugs:
//   1. rfd4p/featurise/featurise.cpp `componentDefinitions` mmCIF 1.1 quoting
//      (newlines, mixed single+double quotes, CIF reserved words, leading '['/']',
//      and unrepresentable semicolon delimiters).
//   2. rfd4p/src/schedule.h & rfd4p/featurise/featurise.cpp negative / non-finite
//      `gt.clamp_val` validation (prevents negative gt[i] -> sqrt(negative) = NaN).
//   3. rfd4p/featurise/fresh.h `prepareFreshBlock` polymer `label_seq_id == -1`
//      sentinel collision (preserving "-1" and struct_conn covalent lookup).
//
// Compile & run (Linux / POSIX):
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -DRFD4P_FEATURISE_NO_MAIN -I. -Ifeaturise -Irfd4p/featurise -Irfd4p/src rfd4p/featurise/rfd4p_cif_schedule_fresh_safety_test.cpp -ldl -o /tmp/rfd4p_cif_schedule_fresh_safety_test && /tmp/rfd4p_cif_schedule_fresh_safety_test
#ifndef RFD4P_FEATURISE_NO_MAIN
#define RFD4P_FEATURISE_NO_MAIN
#endif
#include "rfd4p/featurise/featurise.cpp"
#include "rfd4p/featurise/fresh.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

int gFailed = 0;

void check(bool ok, const std::string& msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++gFailed;
  }
}

struct ChildCase {
  std::string id;
  std::function<int()> fn;
};

std::vector<ChildCase> buildChildCases() {
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kInf = std::numeric_limits<double>::infinity();
  std::vector<ChildCase> cases;

  auto addValidateClamp = [&](const std::string& name, int modIdx, double val) {
    cases.push_back({name, [modIdx, val]() -> int {
      rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
      cfg.m[modIdx].gt.clamp = true;
      cfg.m[modIdx].gt.clampVal = val;
      rfd4p::validateSampler(cfg);
      return 0;
    }});
  };
  addValidateClamp("val_bb_neg1", 0, -1.0);
  addValidateClamp("val_bb_neg_tiny", 0, -1e-9);
  addValidateClamp("val_bb_nan", 0, kNaN);
  addValidateClamp("val_bb_pinf", 0, kInf);
  addValidateClamp("val_bb_ninf", 0, -kInf);
  addValidateClamp("val_ll_neg1", 1, -1.0);
  addValidateClamp("val_ll_nan", 1, kNaN);
  addValidateClamp("val_ll_pinf", 1, kInf);

  auto addBuildClamp = [&](const std::string& name, const std::string& gtMode, double val) {
    cases.push_back({name, [gtMode, val]() -> int {
      rfd4p::ModalityCfg m = rfd4p::defaultSampler().m[0];
      m.gt.mode = gtMode;
      m.gt.clamp = true;
      m.gt.clampVal = val;
      auto sched = rfd4p::buildSchedule(m, 20);
      for (double v : sched.gt) {
        if (!std::isfinite(v) || v < 0.0) return 2;
      }
      return 0;
    }});
  };
  addBuildClamp("sched_tan_neg1", "tan", -1.0);
  addBuildClamp("sched_tan_neg_tiny", "tan", -1e-9);
  addBuildClamp("sched_tan_nan", "tan", kNaN);
  addBuildClamp("sched_tan_pinf", "tan", kInf);
  addBuildClamp("sched_tan_ninf", "tan", -kInf);
  addBuildClamp("sched_ode_neg1", "ode", -1.0);
  addBuildClamp("sched_ode_nan", "ode", kNaN);

  auto addSpec = [&](const std::string& name, const std::string& jsonBody) {
    cases.push_back({name, [name, jsonBody]() -> int {
      namespace fs = std::filesystem;
      const fs::path dir = fs::temp_directory_path() / ("lf_rfd4p_csf_spec_" + name + "_" + std::to_string(getpid()));
      std::error_code ec;
      fs::remove_all(dir, ec);
      fs::create_directories(dir);
      const fs::path spec = dir / "spec.json";
      const fs::path cfg = dir / "config.json";
      const fs::path outDir = dir / "out";
      { std::ofstream(spec) << jsonBody; }
      { std::ofstream(cfg) << "{\"config\":{\"nn\":{},\"autoencoder_config\":{\"nn_ae\":{\"decoder\":{}}}}}"; }
      { std::ofstream(dir / "model.idx") << ""; }
      { std::ofstream(dir / "model.bin", std::ios::binary) << ""; }
      std::string specArg = "--spec=" + spec.string();
      std::string wArg = "--weights=" + dir.string();
      std::string cArg = "--config=" + cfg.string();
      std::string oArg = outDir.string();
      char arg0[] = "rfd4p-featurise";
      char* argv[] = {arg0, specArg.data(), wArg.data(), cArg.data(), oArg.data()};
      const int rc = rfd4p::featurise::run(5, argv);
      fs::remove_all(dir, ec);
      return rc;
    }});
  };
  addSpec("spec_ok_zero", R"({"contig":"10-10","sampling":{"bb_ca":{"gt":{"clamp_val":0.0}}}})");
  addSpec("spec_ok_pos", R"({"contig":"10-10","sampling":{"bb_ca":{"gt":{"clamp_val":5.0}}}})");
  addSpec("spec_ok_null", R"({"contig":"10-10","sampling":{"bb_ca":{"gt":{"clamp_val":null}}}})");
  addSpec("spec_bad_bb_neg", R"({"contig":"10-10","sampling":{"bb_ca":{"gt":{"clamp_val":-1.0}}}})");
  addSpec("spec_bad_ll_neg", R"({"contig":"10-10","sampling":{"local_latents":{"gt":{"clamp_val":-1e-6}}}})");
  addSpec("spec_bad_str", R"({"contig":"10-10","sampling":{"local_latents":{"gt":{"clamp_val":"1.0"}}}})");

  return cases;
}

struct ChildResult {
  int rc = -1;
  std::string out;
};

ChildResult runChildCase(const char* argv0, const std::vector<ChildCase>& cases, const std::string& id) {
  ChildResult res;
#ifdef _WIN32
  (void)cases;
  namespace fs = std::filesystem;
  static std::atomic<int> seq{0};
  const fs::path logPath = fs::temp_directory_path() /
                           ("lf_rfd4p_csf_child_" + std::to_string(_getpid()) + "_" + std::to_string(++seq) + ".log");
  std::error_code ec;
  fs::remove(logPath, ec);
  const std::string logStr = logPath.string();
  const char* args[5] = {argv0, "--child", id.c_str(), logStr.c_str(), nullptr};
  res.rc = _spawnv(_P_WAIT, argv0, args);
  std::ifstream in(logPath, std::ios::binary);
  if (in) {
    std::ostringstream ss;
    ss << in.rdbuf();
    res.out = ss.str();
  }
  fs::remove(logPath, ec);
#else
  (void)argv0;
  const ChildCase* target = nullptr;
  for (const auto& c : cases) if (c.id == id) { target = &c; break; }
  assert(target != nullptr);
  std::fflush(stdout);
  std::fflush(stderr);
  int fds[2];
  assert(pipe(fds) == 0);
  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    close(fds[0]);
    dup2(fds[1], STDERR_FILENO);
    dup2(fds[1], STDOUT_FILENO);
    close(fds[1]);
    _exit(target->fn());
  }
  close(fds[1]);
  char buf[256];
  ssize_t n;
  while ((n = read(fds[0], buf, sizeof(buf))) > 0) res.out.append(buf, (size_t)n);
  close(fds[0]);
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  res.rc = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
  return res;
}

// ---------------------------------------------------------------- Suite 1: componentDefinitions mmCIF 1.1 quoting
void testComponentDefinitionsQuoting() {
  using namespace rfd4p::cif;
  using rfd4p::featurise::componentDefinitions;

  // 1a. Multi-line values, mixed single+double quotes, CIF reserved words,
  //     leading '[' / ']', embedded '#', leading ';' single-line, and
  //     multi-line / mixed-quote cells in loop rows (first, middle, consecutive, last).
  Block b;
  b["chem_comp"]["id"] = {"LIG"};
  b["chem_comp"]["name"] = {"2-(N-morpholino)\nethanesulfonic acid"};
  b["chem_comp"]["pdbx_synonyms"] = {"5'-O-\"alpha\"-phosphate; 'quoted' & \"double\""};
  b["chem_comp"]["type"] = {"NON-POLYMER"};
  b["chem_comp"]["formula"] = {"[Fe4S4]"};
  b["chem_comp"]["mon_nstd_parent_comp_id"] = {"]bracket"};
  b["chem_comp"]["pdbx_type"] = {"data_fake"};
  b["chem_comp"]["pdbx_release_status"] = {"DATA_UPPER"};
  b["chem_comp"]["pdbx_initial_date"] = {"save_frame"};
  b["chem_comp"]["pdbx_modified_date"] = {"loop_"};
  b["chem_comp"]["pdbx_ambiguous_flag"] = {"LOOP_"};
  b["chem_comp"]["pdbx_replaced_by"] = {"stop_"};
  b["chem_comp"]["pdbx_replaces"] = {"global_"};
  b["chem_comp"]["pdbx_formal_charge"] = {"GLOBAL_"};
  b["chem_comp"]["three_letter_code"] = {"foo#bar"};
  b["chem_comp"]["one_letter_code"] = {";leadsemi"};
  b["chem_comp"]["pdbx_subcomponent_list"] = {";a'b"};
  b["chem_comp"]["pdbx_ideal_coordinates_details"] = {"line1\nline2\nline3"};
  b["chem_comp"]["pdbx_model_coordinates_details"] = {""};  // empty -> "?"

  // `_chem_comp_atom`: test loop columns with plain values, single/double quotes,
  // reserved words, leading '[', multi-line values in first/middle/consecutive/last positions.
  // Note: std::map iterates alphabetically by column name:
  //   a_first, alt_atom_id, atom_id, comp_id, type_symbol, z_last
  b["chem_comp_atom"]["a_first"] = {"row0_line1\nrow0_line2", "plain0"};
  b["chem_comp_atom"]["alt_atom_id"] = {"O5' \"alpha\"", "O5'"};
  b["chem_comp_atom"]["atom_id"] = {"C1\"", "loop_"};
  b["chem_comp_atom"]["comp_id"] = {"LIG", "LIG"};
  b["chem_comp_atom"]["type_symbol"] = {"[C]", "N"};
  b["chem_comp_atom"]["z_last"] = {"tail_a\ntail_b", "x' \"y\""};

  b["chem_comp_bond"]["comp_id"] = {"LIG"};
  b["chem_comp_bond"]["atom_id_1"] = {"C1\""};
  b["chem_comp_bond"]["atom_id_2"] = {"loop_"};
  b["chem_comp_bond"]["value_order"] = {"SING"};

  const std::string out = componentDefinitions({b});
  check(!out.empty(), "componentDefinitions produced non-empty mmCIF");

  Block rt;
  bool parsedOk = false;
  try {
    rt = parseBlock(out, /*strict=*/true);
    parsedOk = true;
  } catch (const std::exception& e) {
    check(false, std::string("componentDefinitions strict parseBlock threw: ") + e.what());
  }

  if (parsedOk) {
    check(rt.count("chem_comp") == 1, "round-trip has chem_comp");
    if (rt.count("chem_comp")) {
      for (const auto& [col, vals] : b["chem_comp"]) {
        const std::string expected = vals[0].empty() ? "?" : vals[0];
        auto it = rt["chem_comp"].find(col);
        const bool ok = (it != rt["chem_comp"].end() && it->second.size() == 1 && it->second[0] == expected);
        check(ok, "round-trip chem_comp." + col + " expected='" + expected + "' got='" +
                      (it != rt["chem_comp"].end() && !it->second.empty() ? it->second[0] : "<missing>") + "'");
      }
    }
    check(rt.count("chem_comp_atom") == 1, "round-trip has chem_comp_atom");
    if (rt.count("chem_comp_atom")) {
      for (const auto& [col, vals] : b["chem_comp_atom"]) {
        auto it = rt["chem_comp_atom"].find(col);
        const bool ok = (it != rt["chem_comp_atom"].end() && it->second == vals);
        check(ok, "round-trip chem_comp_atom." + col + " matches exactly");
      }
    }
    check(rt.count("chem_comp_bond") == 1, "round-trip has chem_comp_bond");
    if (rt.count("chem_comp_bond")) {
      for (const auto& [col, vals] : b["chem_comp_bond"]) {
        auto it = rt["chem_comp_bond"].find(col);
        const bool ok = (it != rt["chem_comp_bond"].end() && it->second == vals);
        check(ok, "round-trip chem_comp_bond." + col + " matches exactly");
      }
    }
  }

  // Verify leading '[' / ']' and reserved words were actually quoted in the serialized text.
  check(out.find("_chem_comp.formula '[Fe4S4]'\n") != std::string::npos, "leading '[' value is quoted");
  check(out.find("_chem_comp.mon_nstd_parent_comp_id ']bracket'\n") != std::string::npos, "leading ']' value is quoted");
  check(out.find("_chem_comp.pdbx_type 'data_fake'\n") != std::string::npos, "reserved word data_fake is quoted");
  check(out.find("_chem_comp.pdbx_modified_date 'loop_'\n") != std::string::npos, "reserved word loop_ is quoted");
  check(out.find("_chem_comp.pdbx_formal_charge 'GLOBAL_'\n") != std::string::npos, "reserved word GLOBAL_ is quoted");

  // 1b. Unrepresentable semicolon delimiters in multiline / mixed-quote values must throw cleanly.
  for (const std::string& bad : std::vector<std::string>{
           ";line1\nline2",
           "line1\n;line2",
           "line1\r;line2",
           ";a' \"b\""}) {
    Block badBlock;
    badBlock["chem_comp"]["id"] = {"BAD"};
    badBlock["chem_comp"]["name"] = {bad};
    badBlock["chem_comp_atom"]["comp_id"] = {"BAD"};
    badBlock["chem_comp_atom"]["atom_id"] = {"C1"};
    bool threw = false;
    try {
      (void)componentDefinitions({badBlock});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "componentDefinitions throws on unrepresentable semicolon delimiter: " + bad);
  }
}

// ---------------------------------------------------------------- Suite 2: negative / non-finite gt.clamp_val
void testGtClampValidation(const char* argv0, const std::vector<ChildCase>& cases) {
  // 2a. Positive controls in-process.
  {
    rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
    cfg.m[0].gt.clamp = true;
    cfg.m[0].gt.clampVal = 0.0;
    cfg.m[1].gt.clamp = true;
    cfg.m[1].gt.clampVal = 5.0;
    rfd4p::validateSampler(cfg);
    auto s0 = rfd4p::buildSchedule(cfg.m[0], 20);
    auto s1 = rfd4p::buildSchedule(cfg.m[1], 20);
    check(s0.gt.size() == 20, "clamp_val=0 produces 20 gt steps");
    for (double v : s0.gt) check(std::isfinite(v) && v == 0.0, "clamp_val=0 gives exact 0.0 gt");
    check(s1.gt.size() == 20, "clamp_val=5 produces 20 gt steps");
    for (double v : s1.gt) check(std::isfinite(v) && v >= 0.0 && v <= 5.0, "clamp_val=5 gives finite gt in [0, 5]");

    // Disabled clamp (clamp == false) ignores stale negative clampVal.
    rfd4p::SamplerCfg off = rfd4p::defaultSampler();
    off.m[0].gt.clamp = false;
    off.m[0].gt.clampVal = -5.0;
    rfd4p::validateSampler(off);
    auto sOff = rfd4p::buildSchedule(off.m[0], 20);
    for (double v : sOff.gt) check(std::isfinite(v) && v >= 0.0, "clamp=false ignores negative clampVal");
  }

  // 2b. validateSampler & buildSchedule/noiseSchedule reject negative, NaN, +Inf, -Inf clamp_val.
  for (const char* id : {"val_bb_neg1", "val_bb_neg_tiny", "val_bb_nan", "val_bb_pinf", "val_bb_ninf",
                         "val_ll_neg1", "val_ll_nan", "val_ll_pinf",
                         "sched_tan_neg1", "sched_tan_neg_tiny", "sched_tan_nan", "sched_tan_pinf", "sched_tan_ninf",
                         "sched_ode_neg1", "sched_ode_nan"}) {
    const ChildResult r = runChildCase(argv0, cases, id);
    check(r.rc == 1 && r.out.find("clamp_val") != std::string::npos,
          std::string("case ") + id + " exits 1 with clamp_val msg (rc=" + std::to_string(r.rc) +
              ", out='" + r.out + "')");
  }

  // 2c. featurise::run() spec controls & rejections.
  for (const char* id : {"spec_ok_zero", "spec_ok_pos", "spec_ok_null"}) {
    const ChildResult r = runChildCase(argv0, cases, id);
    check(r.rc == 0, std::string("case ") + id + " succeeds (rc=" + std::to_string(r.rc) + ", out='" + r.out + "')");
  }
  for (const char* id : {"spec_bad_bb_neg", "spec_bad_ll_neg"}) {
    const ChildResult r = runChildCase(argv0, cases, id);
    check(r.rc == 1 && r.out.find("clamp_val") != std::string::npos,
          std::string("case ") + id + " exits 1 with clamp_val msg (rc=" + std::to_string(r.rc) +
              ", out='" + r.out + "')");
  }
  {
    const ChildResult r = runChildCase(argv0, cases, "spec_bad_str");
    check(r.rc == 1 && r.out.find("sampling.local_latents.clamp_val must be a finite number or null") != std::string::npos,
          "spec_bad_str preserves exact type-error message (rc=" + std::to_string(r.rc) + ", out='" + r.out + "')");
  }
}

// ---------------------------------------------------------------- Suite 3: fresh.h polymer label_seq_id == -1
void testFreshPolymerNegOneSeqId() {
  using namespace rfd4p;

  // 3a. Polymer chain A with residues label_seq_id = -1 (auth_seq_id = 99, ALA) and
  //     label_seq_id = 1 (auth_seq_id = 100, GLY), plus:
  //     - crystallization aid GOL on chain B covalently linked via struct_conn to A/-1 (must be KEPT!)
  //     - unbonded crystallization aid GOL on chain C (must be DROPPED!)
  //     - non-polymer non-aid ZN on chain D (must be KEPT with label_seq_id == ".")
  const std::string cifText =
      "data_neg1_poly\n"
      "loop_\n"
      "_entity.id\n"
      "_entity.type\n"
      "1 polymer\n"
      "2 non-polymer\n"
      "3 non-polymer\n"
      "loop_\n"
      "_entity_poly.entity_id\n"
      "_entity_poly.type\n"
      "1 'polypeptide(L)'\n"
      "loop_\n"
      "_struct_conn.id\n"
      "_struct_conn.conn_type_id\n"
      "_struct_conn.ptnr1_label_asym_id\n"
      "_struct_conn.ptnr1_label_seq_id\n"
      "_struct_conn.ptnr1_auth_seq_id\n"
      "_struct_conn.ptnr1_label_atom_id\n"
      "_struct_conn.ptnr2_label_asym_id\n"
      "_struct_conn.ptnr2_label_seq_id\n"
      "_struct_conn.ptnr2_auth_seq_id\n"
      "_struct_conn.ptnr2_label_atom_id\n"
      "covale1 covale A -1 99 CB B . 201 C1\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.id\n"
      "_atom_site.type_symbol\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "ATOM   1 N  N  . ALA A 1 -1 99  0.0 0.0 0.0\n"
      "ATOM   2 C  CA . ALA A 1 -1 99  1.5 0.0 0.0\n"
      "ATOM   3 C  C  . ALA A 1 -1 99  2.0 1.4 0.0\n"
      "ATOM   4 O  O  . ALA A 1 -1 99  1.2 2.4 0.0\n"
      "ATOM   5 C  CB . ALA A 1 -1 99  2.0 -0.8 1.2\n"
      "ATOM   6 N  N  . GLY A 1 1  100 3.3 1.5 0.0\n"
      "ATOM   7 C  CA . GLY A 1 1  100 3.9 2.8 0.0\n"
      "ATOM   8 C  C  . GLY A 1 1  100 5.4 2.8 0.0\n"
      "ATOM   9 O  O  . GLY A 1 1  100 6.0 1.7 0.0\n"
      "HETATM 10 C C1 . GOL B 2 .  201 2.0 -0.8 2.7\n"
      "HETATM 11 C C1 . GOL C 2 .  202 20.0 20.0 20.0\n"
      "HETATM 12 ZN ZN . ZN D 3 .  301 10.0 10.0 10.0\n";

  const cif::Block parsed = cif::parseBlock(cifText, /*strict=*/true);
  const cif::Block prep = fresh::prepareFreshBlock(parsed, {});

  // validateLabelSeqIds must pass on the prepared block (no "." mixed into polymer chain A).
  bool validIds = false;
  try {
    fresh::validateLabelSeqIds(prep);
    validIds = true;
  } catch (const std::exception& e) {
    check(false, std::string("validateLabelSeqIds(prep) threw: ") + e.what());
  }
  check(validIds, "prepared block passes validateLabelSeqIds");

  const auto& as = prep.at("atom_site");
  const auto& chains = as.at("label_asym_id");
  const auto& comps = as.at("label_comp_id");
  const auto& lseqs = as.at("label_seq_id");
  const auto& aseqs = as.at("auth_seq_id");

  int alaCount = 0, glyCount = 0, bondedGolCount = 0, freeGolCount = 0, znCount = 0;
  for (size_t i = 0; i < chains.size(); ++i) {
    if (chains[i] == "A" && comps[i] == "ALA") {
      ++alaCount;
      check(lseqs[i] == "-1", "polymer ALA label_seq_id preserved as '-1' (got '" + lseqs[i] + "')");
      check(aseqs[i] == "99", "polymer ALA auth_seq_id preserved as '99'");
    } else if (chains[i] == "A" && comps[i] == "GLY") {
      ++glyCount;
      check(lseqs[i] == "1", "polymer GLY label_seq_id preserved as '1'");
    } else if (chains[i] == "B" && comps[i] == "GOL") {
      ++bondedGolCount;
      check(lseqs[i] == ".", "bonded non-polymer GOL label_seq_id stays '.'");
    } else if (chains[i] == "C" && comps[i] == "GOL") {
      ++freeGolCount;
    } else if (chains[i] == "D" && comps[i] == "ZN") {
      ++znCount;
      check(lseqs[i] == ".", "non-polymer ZN label_seq_id stays '.'");
    }
  }
  check(alaCount > 0, "polymer ALA at label_seq_id=-1 emitted");
  check(glyCount > 0, "polymer GLY at label_seq_id=1 emitted");
  check(bondedGolCount > 0, "crystallization aid GOL covalently linked to polymer residue -1 is KEPT");
  check(freeGolCount == 0, "unbonded crystallization aid GOL on chain C is DROPPED");
  check(znCount == 1, "non-polymer ZN on chain D is KEPT with label_seq_id='.'");

  // 3b. Polymer chain with negative/zero/positive label_seq_id (-2, -1, 0, 1) and NO crystallization aids.
  const std::string polyOnly =
      "data_neg_seq_range\n"
      "loop_\n"
      "_entity.id\n"
      "_entity.type\n"
      "1 polymer\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.id\n"
      "_atom_site.type_symbol\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "ATOM 1 C CA GLY A 1 -2 -2 0.0 0.0 0.0\n"
      "ATOM 2 C CA GLY A 1 -1 -1 3.8 0.0 0.0\n"
      "ATOM 3 C CA GLY A 1 0  0  7.6 0.0 0.0\n"
      "ATOM 4 C CA GLY A 1 1  1  11.4 0.0 0.0\n";
  const cif::Block prep2 = fresh::prepareFreshBlock(cif::parseBlock(polyOnly, /*strict=*/true), {});
  const auto& lseqs2 = prep2.at("atom_site").at("label_seq_id");
  std::set<std::string> uniqSeqs(lseqs2.begin(), lseqs2.end());
  check(uniqSeqs == std::set<std::string>{"-2", "-1", "0", "1"},
        "polymer residues -2, -1, 0, 1 all keep exact label_seq_id without turning -1 into '.'");
}

}  // namespace

int main(int argc, char** argv) {
  const auto cases = buildChildCases();
#ifdef _WIN32
  if (argc >= 4 && std::string(argv[1]) == "--child") {
    const std::string id = argv[2];
    const char* logPath = argv[3];
    if (std::freopen(logPath, "w", stderr) == nullptr) return 99;
    for (const auto& c : cases) {
      if (c.id == id) return c.fn();
    }
    std::fprintf(stderr, "unknown child case: %s\n", id.c_str());
    return 98;
  }
#else
  (void)argc;
#endif

  testComponentDefinitionsQuoting();
  testGtClampValidation(argv[0], cases);
  testFreshPolymerNegOneSeqId();

  if (gFailed) {
    std::fprintf(stderr, "rfd4p_cif_schedule_fresh_safety_test: FAILED (%d failures)\n", gFailed);
    return 1;
  }
  std::printf("rfd4p_cif_schedule_fresh_safety_test: ok\n");
  return 0;
}
