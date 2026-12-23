// A cropped BioEmu2 job through the exporter (no CCD files, weights, network or GPU): its modelResidueNumbering's
// internal gaps step residue_index over the deleted stretches, and no peptide or O3'-P link is inferred, expected or
// measured across one - in the bond graph the steering tables are built from, and in the physicality report.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/bioemu2_crop_test.cpp -ldl -o /tmp/bioemu2_crop_test && /tmp/bioemu2_crop_test
#include "bioemu2_export.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace lf;
namespace ph = bioemu2::physicality;

namespace {

using Vec = ph::Point;
Vec sub(Vec a, Vec b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec cross(Vec a, Vec b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
Vec unit(Vec a) { double n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); return {a[0] / n, a[1] / n, a[2] / n}; }
// the atom bonded to c at `length`, angle b-c-d `angle` and torsion a-b-c-d `torsion` (degrees)
Vec place(Vec a, Vec b, Vec c, double length, double angle, double torsion) {
  const double t = angle * M_PI / 180, x = torsion * M_PI / 180;
  Vec bc = unit(sub(c, b)), n = unit(cross(sub(b, a), bc)), m = cross(n, bc);
  double d[3] = {-length * std::cos(t), length * std::sin(t) * std::cos(x), length * std::sin(t) * std::sin(x)};
  return {c[0] + d[0] * bc[0] + d[1] * m[0] + d[2] * n[0], c[1] + d[0] * bc[1] + d[1] * m[1] + d[2] * n[1],
          c[2] + d[0] * bc[2] + d[1] * m[2] + d[2] * n[2]};
}
// an ideal, fully extended glycine backbone of `n` residues (N, CA, C, O), shifted by `shift` along y
std::vector<std::map<std::string, Vec>> extended(int n, double shift) {
  std::vector<std::map<std::string, Vec>> out(n);
  Vec N{0, shift, 0}, CA{1.458, shift, 0};
  Vec C{1.458 - 1.525 * std::cos(111.2 * M_PI / 180), shift + 1.525 * std::sin(111.2 * M_PI / 180), 0};
  for (int r = 0; r < n; ++r) {
    out[r] = {{"N", N}, {"CA", CA}, {"C", C}, {"O", place(N, CA, C, 1.231, 120.5, 0)}};
    Vec next = place(N, CA, C, 1.329, 116.2, 180);
    Vec nextCa = place(CA, C, next, 1.458, 121.7, 180);
    Vec nextC = place(C, next, nextCa, 1.525, 111.2, 180);
    N = next; CA = nextCa; C = nextC;
  }
  return out;
}

struct Run { std::vector<int> residueIndex; Json physicality; };

Run exportJob(const std::string& text) {
  std::string pattern = (std::filesystem::temp_directory_path() / "bioemu2_crop_XXXXXX").string();
  if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot make a temporary directory");
  const std::filesystem::path dir = pattern;
  { std::ofstream out(dir / "job.json"); out << text; }
  Args args({(dir / "out").string(), "--job=" + (dir / "job.json").string(), "--bioemu2", "--physicality"});
  Bioemu2Export exp = exportBioemu2(args);
  std::filesystem::remove_all(dir);
  Run run;
  for (const auto& item : exp.entries.list)
    if (item.name == "residue_index") {
      run.residueIndex.resize(item.size());
      std::memcpy(run.residueIndex.data(), item.data(), item.size() * sizeof(int32_t));
    }
  run.physicality = *parseJson(exp.confidence).get("physicality");
  return run;
}

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) { std::cerr << "FAIL " << what << '\n'; ++failures; }
}

}  // namespace

int main() {
  try {
    // chain A: an 11-residue crop of a 19-residue glycine chain at model positions 2-5, 10-13 and 17-19; chain B five
    // glycines whole; chain C a DNA crop with one gap. The coordinates are the WHOLE chain's, the deleted residues
    // left out, so a link inferred across a gap is a C-N of 14-19 A.
    const std::vector<int> kept{2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 19};
    const std::string base = R"({"name": "crop", "modelSeeds": [1], "sequences": [
      {"protein": {"id": "A", "sequence": "GGGGGGGGGGG", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
      {"protein": {"id": "B", "sequence": "GGGGG", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
      {"dna": {"id": "C", "sequence": "ACGTA"}}])";
    const std::string numbering = R"(, "modelResidueNumbering": {"A": [2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 19], "C": [1, 2, 5, 6, 7]})";
    const auto wholeA = extended(19, 0), wholeB = extended(5, 30);

    for (bool cropped : {false, true}) {
      const std::string name = cropped ? "cropped" : "uncropped";
      Run run = exportJob(base + (cropped ? numbering : "") + "}");
      const Json& t = run.physicality;
      const auto& names = t.get("names")->a;
      const auto& residue = t.get("residueIdx")->a;
      const auto& asym = t.get("atomAsym")->a;
      const auto& keys = t.get("atomKeys")->a;
      // residue_index: each chain keeps its origin and steps over a gap
      std::vector<int> want = cropped ? std::vector<int>{0, 1, 2, 3, 8, 9, 10, 11, 15, 16, 17, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22}
                                      : std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
      expect(run.residueIndex == want, name + ": residue_index");
      expect((t.get("modelResidueIdx") != nullptr) == cropped, name + ": modelResidueIdx present only for a crop");
      // the inferred links: peptide C-N and O3'-P between residues of a chain
      int peptides = 0, phosphodiesters = 0;
      for (const auto& bond : t.get("bonds")->a) {
        int a = (int)bond.a[0].n, b = (int)bond.a[1].n;
        if (residue[a].n == residue[b].n) continue;
        const std::string x = names[a].s, y = names[b].s;
        peptides += (x == "C" && y == "N") || (x == "N" && y == "C");
        phosphodiesters += (x == "O3'" && y == "P") || (x == "P" && y == "O3'");
      }
      expect(peptides == (cropped ? 12 : 14), name + ": " + std::to_string(peptides) + " peptide links");
      expect(phosphodiesters == (cropped ? 3 : 4), name + ": " + std::to_string(phosphodiesters) + " O3'-P links");
      // the protein's coordinates (the DNA is not checked, and is placed far away)
      std::vector<ph::Point> coordinates;
      for (size_t i = 0; i < names.size(); ++i) {
        const int position = (int)keys[i].a[1].n;
        if (asym[i].n == 0) coordinates.push_back(wholeA.at(kept.at(position - 1) - 1).at(names[i].s));
        else if (asym[i].n == 1) coordinates.push_back(wholeB.at(position - 1).at(names[i].s));
        else coordinates.push_back({100.0 + 2.0 * (double)i, 100, 100});
      }
      Json report = ph::check(t, coordinates, "no_violations");
      const Json& stats = *report.get("stats");
      // uncropped, the same coordinates are two broken peptide bonds; cropped, there is nothing to break
      expect(stats.get("bad_bonds_backbone")->n == (cropped ? 0 : 2), name + ": bad_bonds_backbone "
             + jsNumber(stats.get("bad_bonds_backbone")->n));
      expect(stats.get("bonds_mismatch")->n == 0, name + ": bonds_mismatch " + jsNumber(stats.get("bonds_mismatch")->n));
      expect(report.get("status")->s == (cropped ? "passed" : "rejected"), name + ": status " + report.get("status")->s);
      if (cropped) {
        // a real link lost is still a topology mismatch, and a link across a gap an unexpected one
        Json fewer = t, more = t;
        auto& bonds = fewer.o;
        for (auto& [k, v] : bonds)
          if (k == "bonds")
            for (size_t e = 0; e < v.a.size(); ++e) {
              int a = (int)v.a[e].a[0].n, b = (int)v.a[e].a[1].n;
              if (residue[a].n != residue[b].n && asym[a].n == 0) { v.a.erase(v.a.begin() + (long)e); break; }
            }
        expect(ph::topology(ph::Protein(fewer)).at("bonds_mismatch") == 1, "cropped: a lost link is a mismatch");
        int c5 = -1, n10 = -1;    // chain A's model positions 5 and 10: the first gap
        for (size_t i = 0; i < names.size(); ++i) {
          if (asym[i].n == 0 && keys[i].a[1].n == 4 && names[i].s == "C") c5 = (int)i;
          if (asym[i].n == 0 && keys[i].a[1].n == 5 && names[i].s == "N") n10 = (int)i;
        }
        for (auto& [k, v] : more.o)
          if (k == "bonds") { Json row = input::array(); row.a = {input::number(c5), input::number(n10)}; v.a.push_back(row); }
        expect(ph::topology(ph::Protein(more)).at("bonds_mismatch") == 1, "cropped: a link across a gap is a mismatch");
      }
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  if (failures) { std::cerr << failures << " BioEmu2 crop check(s) failed\n"; return 1; }
  std::cout << "BioEmu2 crop tests passed\n";
  return 0;
}
