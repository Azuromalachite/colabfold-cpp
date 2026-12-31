// Standalone regression test for energyHost pointer/epsilon/count validation
// and readCif unterminated quoted-string rejection in relax/relax.h.
#include "relax.h"

#include <climits>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

void expectThrow(const char* label, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected std::runtime_error but succeeded\n", label);
  ++gFailed;
}

omm_relax::System makeTwoAtom() {
  omm_relax::System s;
  s.n = 2;
  s.x = {0.0, 0.0, 0.0, 0.3, 0.0, 0.0};
  s.q = {0.1, -0.1};
  s.sig = {0.3, 0.3};
  s.eps = {0.1, 0.2};
  return s;
}

const std::string kCifHeader =
    "data_test\n"
    "loop_\n"
    "_atom_site.group_PDB\n"
    "_atom_site.auth_atom_id\n"
    "_atom_site.type_symbol\n"
    "_atom_site.auth_comp_id\n"
    "_atom_site.auth_asym_id\n"
    "_atom_site.auth_seq_id\n"
    "_atom_site.Cartn_x\n"
    "_atom_site.Cartn_y\n"
    "_atom_site.Cartn_z\n";

}  // namespace

int main() {
  using namespace omm_relax;

  // 1. energyHost null pointer, INT_MAX/3 overflow, and epsilon validation.
  {
    double f[6] = {};
    System s = makeTwoAtom();

    expectThrow("energyHost null x with n > 0", [&] {
      (void)energyHost(s, nullptr, f, {0, 0}, s.x, 0.0);
    });
    expectThrow("energyHost null f with n > 0", [&] {
      (void)energyHost(s, s.x.data(), nullptr, {0, 0}, s.x, 0.0);
    });
    {
      System huge;
      huge.n = INT_MAX / 3 + 1;
      expectThrow("energyHost S.n > INT_MAX/3", [&] {
        (void)energyHost(huge, s.x.data(), f, {}, {}, 0.0);
      });
    }

    // Negative and non-finite eps must fail instead of producing sqrt(-eps) = NaN.
    {
      System negEps = s;
      negEps.eps = {0.1, -0.25};
      expectThrow("energyHost negative eps", [&] {
        (void)energyHost(negEps, negEps.x.data(), f, {0, 0}, negEps.x, 0.0);
      });
    }
    {
      System nanEps = s;
      nanEps.eps = {0.1, std::numeric_limits<double>::quiet_NaN()};
      expectThrow("energyHost NaN eps", [&] {
        (void)energyHost(nanEps, nanEps.x.data(), f, {0, 0}, nanEps.x, 0.0);
      });
    }
    {
      System infEps = s;
      infEps.eps = {std::numeric_limits<double>::infinity(), 0.1};
      expectThrow("energyHost Inf eps", [&] {
        (void)energyHost(infEps, infEps.x.data(), f, {0, 0}, infEps.x, 0.0);
      });
    }

    // Positive controls: valid n==2, n==1 with empty nonbonded arrays, and n==0 with null pointers.
    {
      const Energies e = energyHost(s, s.x.data(), f, {0, 0}, s.x, 0.0);
      check(std::isfinite(e.nonbonded) && std::isfinite(f[0]), "valid two-atom energyHost is finite");
    }
    {
      System s0;
      s0.n = 0;
      const Energies e0 = energyHost(s0, nullptr, nullptr, {}, {}, 0.0);
      check(e0.total() == 0.0, "n==0 with null x/f remains valid");
    }
  }

  // 2. readCif rejects unterminated single/double-quoted tokens in both fast and slow loops.
  {
    // Fast single-line LOOP_DATA path: unterminated single quote at EOL.
    expectThrow("readCif fast loop unterminated single quote", [&] {
      const std::string cif = kCifHeader + "ATOM CA C ALA A 1 1.0 2.0 '3.0\n";
      (void)readCif(cif);
    });
    // Fast single-line LOOP_DATA path: unterminated double quote at EOF (no trailing newline).
    expectThrow("readCif fast loop unterminated double quote", [&] {
      const std::string cif = kCifHeader + "ATOM CA C ALA A 1 1.0 2.0 \"3.0";
      (void)readCif(cif);
    });
    // Fast single-line LOOP_DATA path: unterminated quote in middle of line swallowing fields.
    expectThrow("readCif fast loop mid-line unterminated quote", [&] {
      const std::string cif = kCifHeader + "ATOM 'CA C ALA A 1 1.0 2.0 3.0\n";
      (void)readCif(cif);
    });
    // Slow path (multi-line row where curRow is non-empty on second line): unterminated single quote.
    expectThrow("readCif slow loop multi-line unterminated single quote", [&] {
      const std::string cif = kCifHeader + "ATOM CA C ALA\nA 1 1.0 2.0 '3.0\n";
      (void)readCif(cif);
    });
    // Slow path (multi-line row): unterminated double quote.
    expectThrow("readCif slow loop multi-line unterminated double quote", [&] {
      const std::string cif = kCifHeader + "ATOM CA C ALA\nA 1 1.0 2.0 \"3.0\n";
      (void)readCif(cif);
    });
    // Slow path in SCAN header before loop_: unterminated single quote.
    expectThrow("readCif slow loop header unterminated quote", [&] {
      const std::string cif = "data_test\n_entry.id 'unterminated\n" + kCifHeader +
                              "ATOM CA C ALA A 1 1.0 2.0 3.0\n";
      (void)readCif(cif);
    });

    // Positive controls: valid quoted strings, embedded quotes, unquoted primes (C4'),
    // and apostrophes in # comments must all parse cleanly.
    const std::string validCif =
        "data_ok\n"
        "# comment with don't and \"unmatched\n"
        "_entry.id 'ok'\n" +
        kCifHeader.substr(std::string("data_test\n").size()) +
        "ATOM \"O3'\" O A A 1 10.0 20.0 30.0\n"
        "ATOM C4' C A A 1 11.0 21.0 31.0\n"
        "ATOM 'a'b' C\n"
        "A A 1 12.0 22.0 32.0\n";
    const Structure st = readCif(validCif);
    check(st.chains.size() == 1 && st.chains[0].size() == 1 && st.chains[0][0].atoms.size() == 3,
          "valid quoted/prime/comment mmCIF parses 3 atoms");
    if (st.chains.size() == 1 && st.chains[0].size() == 1 && st.chains[0][0].atoms.size() == 3) {
      check(st.chains[0][0].atoms[0].name == "O3'", "double-quoted O3' preserved");
      check(st.chains[0][0].atoms[1].name == "C4'", "unquoted C4' preserved");
      check(st.chains[0][0].atoms[2].name == "a'b", "multi-line single-quoted embedded apostrophe preserved");
    }
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "relax_bounds_and_cif_quote_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("relax_bounds_and_cif_quote_test passed");
  return 0;
}
