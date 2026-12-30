// Standalone regression test for readAf2Pdb() and af2Summary() in rfd4p/src/oracle.h.
// Build:
//   g++ -std=c++17 -O2 -g -Wall -Wextra -Wno-missing-field-initializers -fsanitize=address,undefined rfd4p/featurise/oracle_pdb_summary_test.cpp -o oracle_pdb_summary_test
#include "../src/oracle.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL oracle_pdb_summary_test: %s\n", msg);
    return false;
  }
  return true;
}

std::string makeAtomLine(char chain, const std::string& resId4, const std::string& x8,
                         const std::string& y8, const std::string& z8, const std::string& bfac6,
                         bool includeBfac = true) {
  // Columns (1-based): 1-6 "ATOM  ", 7-11 serial, 12 ' ', 13-16 atom, 17 alt, 18-20 resName,
  // 21 ' ', 22 chain, 23-26 resId, 27-30 spaces, 31-38 x, 39-46 y, 47-54 z, 55-60 occ, 61-66 bfac.
  std::string line = "ATOM      1  CA  ALA ";
  line.push_back(chain);
  line += resId4;
  line += "    ";
  line += x8;
  line += y8;
  line += z8;
  if (includeBfac) {
    line += "  1.00";
    line += bfac6;
  }
  return line;
}

}  // namespace

int main() {
  bool ok = true;
  const std::string pid = std::to_string(getpid());

  // 1. Multi-model PDB must stop at ENDMDL and not merge model 2 atoms or chains.
  {
    const std::string p = "/tmp/oracle_pdb_endmdl_" + pid + ".pdb";
    {
      std::ofstream f(p);
      f << "MODEL        1\n"
        << makeAtomLine('A', "   1", "   1.000", "   2.000", "   3.000", " 91.50") << "\n"
        << "ENDMDL\n"
        << "MODEL        2\n"
        << makeAtomLine('A', "   1", "  99.000", "  99.000", "  99.000", " 10.00") << "\n"
        << makeAtomLine('B', "   2", "  50.000", "  50.000", "  50.000", " 20.00") << "\n"
        << "ENDMDL\n";
    }
    const auto atoms = rfd4p::oracle::readAf2Pdb(p, {"A"});
    std::remove(p.c_str());
    ok &= check(atoms.size() == 1 && atoms[0].chain == "A" && atoms[0].resId == 1 &&
                    std::fabs(atoms[0].x - 1.0) < 1e-9 && std::fabs(atoms[0].y - 2.0) < 1e-9 &&
                    std::fabs(atoms[0].z - 3.0) < 1e-9 && std::fabs(atoms[0].b - 91.5) < 1e-9,
                "multi-model PDB did not stop cleanly at ENDMDL");
  }

  // 2. Malformed/non-finite numeric fields in readAf2Pdb must throw std::runtime_error.
  {
    const std::vector<std::pair<const char*, std::string>> badLines = {
        {"blank_resId", makeAtomLine('A', "    ", "   1.000", "   2.000", "   3.000", " 90.00")},
        {"alpha_resId", makeAtomLine('A', "ABCD", "   1.000", "   2.000", "   3.000", " 90.00")},
        {"trail_resId", makeAtomLine('A', " 12X", "   1.000", "   2.000", "   3.000", " 90.00")},
        {"nan_x", makeAtomLine('A', "   1", "     NaN", "   2.000", "   3.000", " 90.00")},
        {"inf_y", makeAtomLine('A', "   1", "   1.000", "     Inf", "   3.000", " 90.00")},
        {"neginf_z", makeAtomLine('A', "   1", "   1.000", "   2.000", "    -inf", " 90.00")},
        {"garbage_x", makeAtomLine('A', "   1", "   1.2xy", "   2.000", "   3.000", " 90.00")},
        {"blank_y", makeAtomLine('A', "   1", "   1.000", "        ", "   3.000", " 90.00")},
        {"nan_bfac", makeAtomLine('A', "   1", "   1.000", "   2.000", "   3.000", "   NaN")},
        {"inf_bfac", makeAtomLine('A', "   1", "   1.000", "   2.000", "   3.000", "   Inf")},
        {"garbage_bfac", makeAtomLine('A', "   1", "   1.000", "   2.000", "   3.000", "  bad!")},
        {"blank_bfac", makeAtomLine('A', "   1", "   1.000", "   2.000", "   3.000", "      ")},
    };
    const std::string p = "/tmp/oracle_pdb_bad_" + pid + ".pdb";
    for (const auto& [name, line] : badLines) {
      {
        std::ofstream f(p);
        f << line << "\n";
      }
      const bool threw = throwsRuntime([&] { (void)rfd4p::oracle::readAf2Pdb(p, {"A"}); });
      std::remove(p.c_str());
      if (!threw) {
        std::fprintf(stderr, "FAIL oracle_pdb_summary_test: bad field '%s' was accepted\n", name);
        ok = false;
      }
    }
  }

  // 3. Valid 54-char ATOM line (no B-factor column) and CRLF line still parse cleanly.
  {
    const std::string p = "/tmp/oracle_pdb_valid54_" + pid + ".pdb";
    {
      std::ofstream f(p, std::ios::binary);
      f << makeAtomLine('A', "  -5", "  -1.250", "   0.000", "  12.500", "", false) << "\r\n";
    }
    const auto atoms = rfd4p::oracle::readAf2Pdb(p, {"A"});
    std::remove(p.c_str());
    ok &= check(atoms.size() == 1 && atoms[0].resId == -5 && std::fabs(atoms[0].x + 1.25) < 1e-9 &&
                    std::fabs(atoms[0].y) < 1e-9 && std::fabs(atoms[0].z - 12.5) < 1e-9 &&
                    std::fabs(atoms[0].b) < 1e-9,
                "valid 54-char CRLF ATOM line failed to parse");
  }

  // 4. af2Summary must refuse if writing <base>_summary_confidences.json fails.
  {
    const std::string base = "/tmp/oracle_summary_writefail_" + pid;
    const std::string rawp = base + "_model_raw_confidences.json";
    const std::string logp = base + "_model_pae_logits.f32";
    const std::string sump = base + "_summary_confidences.json";
    {
      std::ofstream f(rawp);
      f << "{\"plddt\":[90.0],\"pae\":[1.0],\"ptm\":0.85}";
    }
    {
      std::ofstream f(logp, std::ios::binary);
      const std::vector<float> z(64, 0.f);
      f.write(reinterpret_cast<const char*>(z.data()),
              static_cast<std::streamsize>(z.size() * sizeof(float)));
    }
    // Pre-create sump as a directory so std::ofstream(sump) fails deterministically even as root.
    ::rmdir(sump.c_str());
    std::remove(sump.c_str());
    const bool madeDir = (::mkdir(sump.c_str(), 0755) == 0);
    ok &= check(madeDir, "could not create blocker directory for af2Summary write-failure test");
    if (madeDir) {
      const bool threw = throwsRuntime([&] {
        (void)rfd4p::oracle::af2Summary(base, {"A"}, {1}, "model_1_ptm");
      });
      ::rmdir(sump.c_str());
      ok &= check(threw, "af2Summary silently ignored summary write failure");
    }

    // Now verify normal writable path succeeds and produces a non-empty file.
    const auto sum = rfd4p::oracle::af2Summary(base, {"A"}, {1}, "model_1_ptm");
    std::ifstream checkOut(sump);
    std::string written;
    std::getline(checkOut, written);
    std::remove(sump.c_str());
    std::remove(rawp.c_str());
    std::remove(logp.c_str());
    ok &= check(sum.chains == std::vector<std::string>{"A"} && !written.empty() && written.front() == '{',
                "af2Summary normal write path failed");
  }

  // 5. Partial/unpadded B-factor columns (61-65 chars) vs missing B-factor (<=60 chars or trailing spaces).
  {
    const std::string p = "/tmp/oracle_pdb_partial_bfac_" + pid + ".pdb";
    // 5a. Valid unpadded 64-char B-factor ("90.5") must be parsed, not silently zeroed.
    {
      std::ofstream f(p);
      f << makeAtomLine('A', "   1", "   1.000", "   2.000", "   3.000", "90.5") << "\n";
    }
    const auto atoms = rfd4p::oracle::readAf2Pdb(p, {"A"});
    std::remove(p.c_str());
    ok &= check(atoms.size() == 1 && std::fabs(atoms[0].b - 90.5) < 1e-9,
                "valid 64-char unpadded B-factor was not parsed");

    // 5b. Partial non-finite / malformed B-factors on 61-65 char lines must throw.
    for (const char* badPartial : {"  nan", "  inf", " -inf", " 12x"}) {
      {
        std::ofstream f(p);
        f << makeAtomLine('A', "   1", "   1.000", "   2.000", "   3.000", badPartial) << "\n";
      }
      const bool threw = throwsRuntime([&] { (void)rfd4p::oracle::readAf2Pdb(p, {"A"}); });
      std::remove(p.c_str());
      ok &= check(threw, "partial non-finite/malformed B-factor was silently accepted");
    }

    // 5c. 60-char record (occupancy only, no B-factor) and 63-char record (trailing spaces in cols 61-63)
    // must preserve the existing 0.0 convention for missing trailing columns.
    for (const char* emptyTail : {"", "   "}) {
      {
        std::ofstream f(p);
        f << makeAtomLine('A', "   1", "   1.000", "   2.000", "   3.000", emptyTail) << "\n";
      }
      const auto a0 = rfd4p::oracle::readAf2Pdb(p, {"A"});
      std::remove(p.c_str());
      ok &= check(a0.size() == 1 && std::fabs(a0[0].b) < 1e-9,
                  "missing/blank partial B-factor did not preserve 0.0 convention");
    }
  }

  if (!ok) return 1;
  std::printf("PASS oracle_pdb_summary_test\n");
  return 0;
}
