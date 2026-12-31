// Standalone ASan/UBSan regression test for mean(), aggregate()/aggregateFlat() finishMean,
// optionalTerminalOxt(), and restoreAnnotations() bounds in featurise/folding_output.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -D_USE_MATH_DEFINES -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/folding_output_annotations_bounds_test.cpp -pthread -ldl -o /tmp/folding_output_annotations_bounds_test
#include "chem.h"
#include "folding_output.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using namespace lf::input;
using lf::Json;

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

template <class Fn>
void checkOkIsolated(Fn&& fn, const char* msg) {
#ifndef _WIN32
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid == 0) {
    try {
      const bool ok = fn();
      _exit(ok ? 0 : 2);
    } catch (...) {
      _exit(3);
    }
  }
  int status = 0;
  if (pid < 0 || waitpid(pid, &status, 0) != pid) {
    check(false, msg);
    return;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::fprintf(stderr, "FAIL: %s (child status=%d exited=%d code=%d sig=%d)\n",
                 msg, status, (int)WIFEXITED(status),
                 WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                 WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    ++gFails;
  }
#else
  bool ok = false;
  try {
    ok = fn();
  } catch (...) {
    ok = false;
  }
  check(ok, msg);
#endif
}

Block makeOxtBlock() {
  Block b;
  auto& sites = b["atom_site"];
  auto addAtom = [&](const char* chain, int res, const char* atom, const char* comp, const char* elem) {
    sites["id"].push_back(std::to_string(sites["id"].size() + 1));
    sites["label_asym_id"].push_back(chain);
    sites["label_seq_id"].push_back(std::to_string(res));
    sites["auth_seq_id"].push_back(std::to_string(res));
    sites["label_atom_id"].push_back(atom);
    sites["label_comp_id"].push_back(comp);
    sites["type_symbol"].push_back(elem);
    sites["pdbx_PDB_ins_code"].push_back("?");
  };
  addAtom("A", 1, "C", "ALA", "C");
  addAtom("A", 1, "OXT", "ALA", "O");
  return b;
}

}  // namespace

int main() {
  // 1. mean(): null pointer entry, invalid scale, and overflow to non-finite rounded value.
  {
    const Json v1 = number(50.0);
    const Json vHuge = number(1e308);
    checkOkIsolated([&] {
      const Json r = mean({&v1, nullptr});
      return r.kind == Json::Null;
    }, "mean returns null on nullptr element");

    checkOkIsolated([&] {
      const Json r0 = mean({&v1}, 0.0);
      const Json rNan = mean({&v1}, std::numeric_limits<double>::quiet_NaN());
      const Json rInf = mean({&v1}, std::numeric_limits<double>::infinity());
      return r0.kind == Json::Null && rNan.kind == Json::Null && rInf.kind == Json::Null;
    }, "mean returns null on zero/NaN/Inf scale");

    checkOkIsolated([&] {
      const Json r = mean({&vHuge, &vHuge}, 1.0);
      return r.kind == Json::Null;
    }, "mean returns null when sum overflows to non-finite");

    const Json rValid = mean({&v1}, 100.0);
    check(rValid.isNumber() && std::fabs(rValid.n - 0.5) < 1e-12,
          "mean valid scaled value preserved");
  }

  // 2. aggregate() and aggregateFlat() finishMean overflow guard.
  {
    const double huge = 1e308;
    Json full = object();
    field(full, "token_chain_ids") = json(R"(["A"])");
    field(full, "atom_chain_ids") = json(R"(["A","A"])");
    Json plddts = array();
    plddts.a.push_back(number(huge));
    plddts.a.push_back(number(huge));
    field(full, "atom_plddts") = plddts;
    Json paeRow = array();
    paeRow.a.push_back(number(1e307));
    Json pae = array();
    pae.a.push_back(paeRow);
    field(full, "pae") = pae;

    Json summary = object();
    aggregate(summary, full, true, false);
    const Json* op = summary.get("overall_plddt");
    const Json* opa = summary.get("overall_pae");
    check(op && op->kind == Json::Null,
          "aggregate returns null overall_plddt on non-finite rounded overflow");
    check(opa && opa->kind == Json::Null,
          "aggregate returns null overall_pae on non-finite rounded overflow");

    conf_detail::FastConfDoc doc;
    doc.fieldJson("token_chain_ids") = json(R"(["A"])");
    doc.fieldJson("atom_chain_ids") = json(R"(["A","A"])");
    doc.fieldJson("atom_plddts") = plddts;
    conf_detail::FastConfEntry pe;
    pe.key = "pae";
    pe.isFlat = true;
    pe.mat.rows = 1;
    pe.mat.cols = 1;
    pe.mat.isCenti = false;
    pe.mat.data = {1e307};
    doc.entries.push_back(std::move(pe));

    Json flatSummary = object();
    conf_detail::aggregateFlat(flatSummary, doc, true, false);
    const Json* fop = flatSummary.get("overall_plddt");
    const Json* fopa = flatSummary.get("overall_pae");
    check(fop && fop->kind == Json::Null,
          "aggregateFlat returns null overall_plddt on non-finite rounded overflow");
    check(fopa && fopa->kind == Json::Null,
          "aggregateFlat returns null overall_pae on non-finite rounded overflow");
  }

  // 3. optionalTerminalOxt(): index and bond partner bounds against atoms.{atomName,chainId,resId}.
  {
    const Block b = makeOxtBlock();
    const Json job = json(R"({"sequences":[{"protein":{"id":"A","sequence":"A"}}]})");

    // Case A: selected index out of range of atoms.{atomName,chainId,resId}.
    checkOkIsolated([&] {
      rfd4p::cif::AtomSite atoms;
      atoms.selected = {0, 1};
      atoms.atomName = {"C"};
      atoms.chainId = {"A"};
      atoms.resId = {1};
      std::vector<rfd4p::cif::Bond> bonds = {{0, 1, rfd4p::tables::BT_SINGLE}};
      return !optionalTerminalOxt(b, 1, job, atoms, bonds);
    }, "optionalTerminalOxt rejects out-of-range selected index");

    // Case B: negative bond partner.
    checkOkIsolated([&] {
      rfd4p::cif::AtomSite atoms;
      atoms.selected = {0, 1};
      atoms.atomName = {"C", "OXT"};
      atoms.chainId = {"A", "A"};
      atoms.resId = {1, 1};
      std::vector<rfd4p::cif::Bond> bonds = {{-1, 1, rfd4p::tables::BT_SINGLE}};
      return !optionalTerminalOxt(b, 1, job, atoms, bonds);
    }, "optionalTerminalOxt rejects negative bond partner");

    // Case C: bond partner >= atoms vector size.
    checkOkIsolated([&] {
      rfd4p::cif::AtomSite atoms;
      atoms.selected = {0, 1};
      atoms.atomName = {"C", "OXT"};
      atoms.chainId = {"A", "A"};
      atoms.resId = {1, 1};
      std::vector<rfd4p::cif::Bond> bonds = {{1, 5, rfd4p::tables::BT_SINGLE}};
      return !optionalTerminalOxt(b, 1, job, atoms, bonds);
    }, "optionalTerminalOxt rejects out-of-range bond partner");

    // Valid OXT positive control.
    rfd4p::cif::AtomSite validAtoms;
    validAtoms.selected = {0, 1};
    validAtoms.atomName = {"C", "OXT"};
    validAtoms.chainId = {"A", "A"};
    validAtoms.resId = {1, 1};
    std::vector<rfd4p::cif::Bond> validBonds = {{0, 1, rfd4p::tables::BT_SINGLE}};
    check(optionalTerminalOxt(b, 1, job, validAtoms, validBonds),
          "optionalTerminalOxt valid terminal OXT preserved");
  }

  // 4. restoreAnnotations(): empty source["atom_site"] with another design-annotation category.
  {
    checkOkIsolated([] {
      Block predicted = makeOxtBlock();
      Block source;
      source["atom_site"] = {};  // empty Category map
      source["rfd4p_design_tag"]["label"] = {"motif"};
      const Json job = json(R"({"sequences":[{"protein":{"id":"A","sequence":"A"}}]})");
      restoreAnnotations(predicted, source, job);
      return predicted.at("atom_site").at("id").size() == 2;
    }, "restoreAnnotations safely returns on empty source atom_site with design annotation category");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "folding_output_annotations_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS folding_output_annotations_bounds_test\n");
  return 0;
}
