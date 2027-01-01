// Standalone pure-CPU regression test for signed int32 overflow in featurise/folding_input.h
// structural() modelIndex computation on pure mmCIF inputs:
//   1. r.label - prev.label overflow (prev.label = -1, r.label = 2147483647)
//   2. modelIndex += step overflow across 3 unlinked residues (1, 2147483647, 2)
//   3. Negative label step underflow (prev.label = 2147483647, r.label = -2) clamped cleanly to +1
//   4. Positive boundary control (unlinked residues 1 and 2147483647 -> modelIndex == INT_MAX)
#include "folding_input.h"

#include <chrono>
#include <climits>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

void expectThrowExact(const char* label, const std::string& expected, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()) == expected) return;
    std::cerr << "FAIL (" << label << "): expected exact message '" << expected
              << "', got '" << e.what() << "'\n";
    ++gFails;
    return;
  } catch (const std::exception& e) {
    std::cerr << "FAIL (" << label << "): unexpected exception type with message '" << e.what() << "'\n";
    ++gFails;
    return;
  }
  std::cerr << "FAIL (" << label << "): did not throw (expected '" << expected << "')\n";
  ++gFails;
}

struct TempDir {
  fs::path dir;
  TempDir() {
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = fs::temp_directory_path() / ("lf_fi_modelidx_" + std::to_string(ticks));
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

// Build a minimal pure mmCIF with unlinked ALA residues spaced far apart (10 A apart, so no
// automatic C-N backbone peptide bond is inferred between consecutive residues).
std::string makeUnlinkedProteinCif(const std::vector<int>& labelSeqIds) {
  std::ostringstream os;
  os << "data_modelidx_test\n"
     << "loop_\n_entity_poly.entity_id\n_entity_poly.type\n1 polypeptide(L)\n"
     << "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\n"
     << "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
     << "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
     << "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
     << "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
     << "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  int atomId = 1;
  for (size_t i = 0; i < labelSeqIds.size(); ++i) {
    const int seq = labelSeqIds[i];
    const double x0 = (double)i * 20.0;
    os << "ATOM " << atomId++ << " N N . ALA A 1 " << seq << " " << x0 << " 0.0 0.0 " << seq << " A 1\n";
    os << "ATOM " << atomId++ << " C CA . ALA A 1 " << seq << " " << (x0 + 1.45) << " 0.0 0.0 " << seq << " A 1\n";
    os << "ATOM " << atomId++ << " C C . ALA A 1 " << seq << " " << (x0 + 2.45) << " 1.0 0.0 " << seq << " A 1\n";
  }
  return os.str();
}

lf::input::Prepared runCif(const fs::path& dir, const std::string& name, const std::vector<int>& labelSeqIds) {
  const fs::path p = dir / name;
  {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << makeUnlinkedProteinCif(labelSeqIds);
  }
  return lf::input::prepare(p, lf::Args({"unused", "--family=alphafold3"}));
}

}  // namespace

int main() {
  TempDir tmp;

  // 1. r.label - prev.label signed int32 overflow: prev.label = -1, r.label = INT_MAX (2147483647)
  //    step = 2147483648 -> modelIndex = 1 + 2147483648 > INT_MAX -> must throw cleanly!
  expectThrowExact("r.label - prev.label overflow (-1 -> INT_MAX)",
                   "Model residue numbering exceeds 32-bit integer range in chain A", [&] {
                     (void)runCif(tmp.dir, "diff_overflow.cif", {-1, INT_MAX});
                   });

  // 2. modelIndex += step signed int32 overflow across 3 unlinked residues: 1, INT_MAX, 2
  //    Unpatched: modelIndex reaches INT_MAX then adds 1 -> UBSan crash & negative -2147483648!
  expectThrowExact("modelIndex += step overflow (1 -> INT_MAX -> 2)",
                   "Model residue numbering exceeds 32-bit integer range in chain A", [&] {
                     (void)runCif(tmp.dir, "accum_overflow.cif", {1, INT_MAX, 2});
                   });

  // 3. Negative subtraction underflow: prev.label = INT_MAX, r.label = -2
  //    (-2) - INT_MAX == -2147483649 overflows int32; in int64 clamps to step = 1 -> modelIndex = 2!
  {
    const auto prep = runCif(tmp.dir, "neg_diff_ok.cif", {INT_MAX, -2});
    const auto* m = prep.job.get("modelResidueNumbering");
    const auto* chainA = m ? m->get("A") : nullptr;
    check(chainA && chainA->isArray() && chainA->a.size() == 2 &&
              chainA->a[0].n == 1.0 && chainA->a[1].n == 2.0,
          "INT_MAX -> -2 clamps step to +1 cleanly without signed int32 overflow");
  }

  // 4. Positive exact INT_MAX boundary control: unlinked residues 1 and INT_MAX -> {1, 2147483647}.
  {
    const auto prep = runCif(tmp.dir, "exact_intmax_ok.cif", {1, INT_MAX});
    const auto* m = prep.job.get("modelResidueNumbering");
    const auto* chainA = m ? m->get("A") : nullptr;
    check(chainA && chainA->isArray() && chainA->a.size() == 2 &&
              chainA->a[0].n == 1.0 && chainA->a[1].n == (double)INT_MAX,
          "1 -> INT_MAX reaches exact INT_MAX modelIndex cleanly");
  }

  if (gFails != 0) {
    std::cerr << "folding_input_modelindex_overflow_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "folding_input_modelindex_overflow_test PASSED\n";
  return 0;
}
