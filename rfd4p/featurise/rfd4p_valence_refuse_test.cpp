// Unit, parity, ODR, and exception-safety tests for shared RDKit valence SSOT
// (featurise/rdkit_valence.inc), O(1) lookup, and throw-based links::refuse / fresh::refuse.
//
// Compile & run (both include orders):
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -I. -Irfd4p/featurise rfd4p/featurise/rfd4p_valence_refuse_test.cpp -o /tmp/valence_test && /tmp/valence_test
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -DVALENCE_TEST_REVERSE_INCLUDE -I. -Irfd4p/featurise rfd4p/featurise/rfd4p_valence_refuse_test.cpp -o /tmp/valence_test_rev && /tmp/valence_test_rev
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef VALENCE_TEST_REVERSE_INCLUDE
#include "rfd4p/featurise/links.h"
#include "rfd4p/featurise/fresh.h"
#include "featurise/rf3_link_chemistry.h"
#else
#include "featurise/rf3_link_chemistry.h"
#include "rfd4p/featurise/links.h"
#include "rfd4p/featurise/fresh.h"
#endif

namespace {

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Fn>
std::string expectRuntimeError(Fn fn, const char* msg) {
  try {
    fn();
  } catch (const std::runtime_error& ex) {
    return ex.what();
  }
  std::cerr << "FAIL (did not throw std::runtime_error): " << msg << "\n";
  std::exit(1);
}

inline uint64_t fnv64Byte(uint64_t h, uint8_t b) {
  h ^= b;
  return h * 1099511628211ULL;
}

std::string toLowerAscii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
  }
  return s;
}

std::string toTitleAscii(std::string s) {
  if (s.size() == 2 && s[1] >= 'A' && s[1] <= 'Z') {
    s[1] = static_cast<char>(s[1] + ('a' - 'A'));
  }
  return s;
}

// Compile-time retirement proof: if rfd4p::tables::RDKIT_VALENCE or
// rfd4p::tables::RDKIT_DEFAULT_VALENCE still existed, unqualified lookup below
// would be ambiguous against retired_probe_fallback.
namespace retired_probe_fallback {
struct AbsentTag {};
inline constexpr AbsentTag RDKIT_VALENCE{};
inline constexpr AbsentTag RDKIT_DEFAULT_VALENCE{};
}  // namespace retired_probe_fallback

void verifyRetiredTablesCompileTime() {
  using namespace retired_probe_fallback;
  using namespace rfd4p::tables;
  static_assert(std::is_same_v<decltype(RDKIT_VALENCE), const retired_probe_fallback::AbsentTag>,
                "rfd4p::tables::RDKIT_VALENCE must be retired");
  static_assert(std::is_same_v<decltype(RDKIT_DEFAULT_VALENCE), const retired_probe_fallback::AbsentTag>,
                "rfd4p::tables::RDKIT_DEFAULT_VALENCE must be retired");
  // Sanity check that rfd4p::tables is genuinely in scope.
  check(!WATER_LIKE_CCDS.empty(), "rfd4p::tables::WATER_LIKE_CCDS still accessible");
}

void testExhaustiveValenceParity() {
  size_t count = 0;
  const lf::RdkitValenceRow* rows = lf::rdkitValenceRows(count);
  check(count == 118, "exactly 118 periodic table elements");

  // Compile-time constexpr verification of O(1) lookup.
  static_assert(lf::findRdkitValenceRow<false>("C") != nullptr, "constexpr C lookup");
  static_assert(lf::findRdkitValenceRow<false>("C")->defaultValence == 4, "constexpr C default valence");
  static_assert(lf::findRdkitValenceRow<false>("Fe") == nullptr, "constexpr case-sensitive Fe miss");
  static_assert(lf::findRdkitValenceRow<true>("Fe") != nullptr, "constexpr case-insensitive Fe hit");
  static_assert(lf::findRdkitValenceRow<true>("XX") == nullptr, "constexpr XX miss");
  static_assert(lf::findRdkitValenceRow<true>("") == nullptr, "constexpr empty miss");
  static_assert(lf::findRdkitValenceRow<true>("ABC") == nullptr, "constexpr len-3 miss");

  uint64_t hRfd4p17 = 14695981039346656037ULL;
  uint64_t hRf313 = 14695981039346656037ULL;
  uint64_t hDv = 14695981039346656037ULL;
  int true17 = 0;
  int true13 = 0;
  int highBits13To16 = 0;

  for (size_t i = 0; i < count; ++i) {
    const std::string el(rows[i].element);
    const std::string elLower = toLowerAscii(el);
    const std::string elTitle = toTitleAscii(el);

    // Upper bits 17..31 must strictly be zero.
    for (int ci = 0; ci < 9; ++ci) {
      check((rows[i].masks[ci] >> 17) == 0u, "mask bits 17..31 must be zero");
    }

    // Default valence parity (case-insensitive for rfd4p).
    const int dvUpper = rfd4p::links::rdkitDefaultValence(el);
    const int dvLower = rfd4p::links::rdkitDefaultValence(elLower);
    const int dvTitle = rfd4p::links::rdkitDefaultValence(elTitle);
    check(dvUpper == rows[i].defaultValence, "defaultValence matches row");
    check(dvLower == dvUpper && dvTitle == dvUpper, "rfd4p defaultValence case-insensitive");

    for (unsigned char ch : el) hDv = fnv64Byte(hDv, ch);
    hDv = fnv64Byte(hDv, static_cast<uint8_t>((dvUpper + 16) & 0xff));

    // Exhaustive 9 charges x 17 valences (0..16) parity.
    for (int c = -4; c <= 4; ++c) {
      for (int v = 0; v <= 16; ++v) {
        const bool gotUpper = rfd4p::links::isValidRdkitValence(el, c, v);
        const bool gotLower = rfd4p::links::isValidRdkitValence(elLower, c, v);
        const bool gotTitle = rfd4p::links::isValidRdkitValence(elTitle, c, v);
        check(gotLower == gotUpper && gotTitle == gotUpper, "rfd4p isValidRdkitValence case-insensitive");
        hRfd4p17 = fnv64Byte(hRfd4p17, gotUpper ? 1u : 0u);
        true17 += gotUpper ? 1 : 0;

        if (v <= 12) {
          const bool gotRf3 = lf::rdkitValidValence(el, c, v);
          check(gotRf3 == gotUpper, "rf3 agrees with rfd4p on valence 0..12");
          hRf313 = fnv64Byte(hRf313, gotRf3 ? 1u : 0u);
          true13 += gotRf3 ? 1 : 0;
          // Case-sensitive rejection for rf3 whenever elLower != el or elTitle != el.
          check(!lf::rdkitValidValence(elLower, c, v), "rf3 rejects lowercase element");
          if (elTitle != el) {
            check(!lf::rdkitValidValence(elTitle, c, v), "rf3 rejects title-case element");
          }
        } else if (gotUpper) {
          ++highBits13To16;
        }
      }
    }
  }

  check(hRfd4p17 == 0xdb15377045b80521ULL, "18,054-point rfd4p 17-bit valence digest matches baseline tables.inc");
  check(hRf313 == 0x2c15f2ea04b872d1ULL, "13,806-point rf3 13-bit valence digest matches baseline rdkit_valence.inc");
  check(hDv == 0x5230113e6b5b2bdfULL, "118-element defaultValence digest matches baseline tables.inc");
  check(true17 == 8810 && true13 == 6642 && highBits13To16 == 2168, "exact bit counts across 0..12 and 13..16");

  // Explicit spot-checks on 17-bit entries (bits 13..16).
  check(rfd4p::links::isValidRdkitValence("H", -2, 16), "H charge -2 valence 16 valid (0x1ffff)");
  check(rfd4p::links::isValidRdkitValence("C", 3, 16), "C charge +3 valence 16 valid (0x1ff82)");
  check(!rfd4p::links::isValidRdkitValence("C", 0, 16), "C charge 0 valence 16 invalid (0x10)");
  check(rfd4p::links::isValidRdkitValence("Fe", 0, 16), "Fe charge 0 valence 16 valid");
  check(rfd4p::links::isValidRdkitValence("Og", 4, 16), "Og charge +4 valence 16 valid");
  check(!rfd4p::links::isValidRdkitValence("Cs", 0, 13), "Cs charge 0 valence 13 invalid (0x2)");
  check(rfd4p::links::isValidRdkitValence("Cs", -4, 13), "Cs charge -4 valence 13 valid (0x1fff8)");
}

void testAdversarialElementFuzzing() {
  const std::vector<std::string> invalidElems = {
      "", " ", "  ", "XX", "ZZ", "AA", "Q", "J", "D", "T", "H2",
      "ABC", "FeO", "C ", " C", "HE ", "1", "C1", "1C", "@", "`",
      "[", "{", "_", "-", ".", "?", "\t", "\n", "\r",
      std::string("\x00", 1), std::string("C\x00", 2), std::string("\x00""C", 2),
      std::string("\xff", 1), std::string("\x80", 1), std::string("C\xff", 2),
      std::string("\xff""C", 2), std::string("\xe1", 1), std::string("\xc1", 1),
  };

  for (const std::string& bad : invalidElems) {
    check(lf::findRdkitValenceRow<true>(bad) == nullptr, "case-insensitive rejects invalid element");
    check(lf::findRdkitValenceRow<false>(bad) == nullptr, "case-sensitive rejects invalid element");
    check(!rfd4p::links::isValidRdkitValence(bad, 0, 1), "rfd4p returns false for invalid element");
    check(!lf::rdkitValidValence(bad, 0, 1), "rf3 returns false for invalid element");
    // Precedence: rfd4p returns false for unknown element BEFORE checking charge/valence bounds.
    check(!rfd4p::links::isValidRdkitValence(bad, 99, 99), "rfd4p unknown element returns false before range check");
    check(!rfd4p::links::isValidRdkitValence(bad, -5, -1), "rfd4p unknown element returns false before negative range");
    const std::string err = expectRuntimeError([&] { (void)rfd4p::links::rdkitDefaultValence(bad); },
                                               "rdkitDefaultValence throws on invalid element");
    const std::string expected = "Element '" + bad + "' not found";
    check(err == std::string(expected.c_str()), "exact rdkitDefaultValence error message");
  }

  // Exhaustive 256-byte sweep for 1-byte and 2-byte strings (signed/unsigned char safety).
  for (int b = 0; b < 256; ++b) {
    const char ch = static_cast<char>(static_cast<unsigned char>(b));
    const std::string s1(1, ch);
    const std::string s2a = std::string("C") + ch;
    const std::string s2b = std::string(1, ch) + "E";
    const bool isUpper = (b >= 'A' && b <= 'Z');
    const bool isAlpha = isUpper || (b >= 'a' && b <= 'z');

    if (!isAlpha) {
      check(lf::findRdkitValenceRow<true>(s1) == nullptr, "non-alpha 1-byte rejected CI");
      check(lf::findRdkitValenceRow<true>(s2a) == nullptr, "non-alpha 2nd-byte rejected CI");
      check(lf::findRdkitValenceRow<true>(s2b) == nullptr, "non-alpha 1st-byte rejected CI");
    }
    if (!isUpper) {
      check(lf::findRdkitValenceRow<false>(s1) == nullptr, "non-upper 1-byte rejected CS");
      check(lf::findRdkitValenceRow<false>(s2a) == nullptr, "non-upper 2nd-byte rejected CS");
      check(lf::findRdkitValenceRow<false>(s2b) == nullptr, "non-upper 1st-byte rejected CS");
    }
  }
}

void testBoundaryPrecedenceAndMessages() {
  // rfd4p::links::isValidRdkitValence out-of-range throws exact message.
  {
    const std::string e1 = expectRuntimeError([] { (void)rfd4p::links::isValidRdkitValence("C", -5, 4); },
                                              "rfd4p charge -5 throws");
    check(e1 == "RDKit valence probe [CH4-5] is outside the generated table (valence.js)", "exact rfd4p charge -5 msg");

    const std::string e2 = expectRuntimeError([] { (void)rfd4p::links::isValidRdkitValence("Fe", 5, 2); },
                                              "rfd4p charge +5 throws");
    check(e2 == "RDKit valence probe [FeH25] is outside the generated table (valence.js)", "exact rfd4p charge +5 msg");

    const std::string e3 = expectRuntimeError([] { (void)rfd4p::links::isValidRdkitValence("O", 0, -1); },
                                              "rfd4p valence -1 throws");
    check(e3 == "RDKit valence probe [OH-10] is outside the generated table (valence.js)", "exact rfd4p valence -1 msg");

    const std::string e4 = expectRuntimeError([] { (void)rfd4p::links::isValidRdkitValence("N", 0, 17); },
                                              "rfd4p valence 17 throws");
    check(e4 == "RDKit valence probe [NH170] is outside the generated table (valence.js)", "exact rfd4p valence 17 msg");
  }

  // lf::rdkitValidValence precedence: valence < 0 returns false FIRST, then range throws BEFORE element lookup.
  check(!lf::rdkitValidValence("C", 0, -1), "rf3 valence -1 -> false");
  check(!lf::rdkitValidValence("XX", 99, -1), "rf3 valence -1 beats out-of-range charge and unknown element");
  check(!lf::rdkitValidValence("C", -5, INT_MIN), "rf3 INT_MIN valence -> false");

  {
    const std::string e1 = expectRuntimeError([] { (void)lf::rdkitValidValence("C", 0, 13); },
                                              "rf3 valence 13 throws");
    check(e1 == "rosettafold3 (atomworks link chemistry): C with charge 0 and bond-order sum 13 is outside the RDKit valence table",
          "exact rf3 valence 13 msg");

    const std::string e2 = expectRuntimeError([] { (void)lf::rdkitValidValence("Fe", 0, 16); },
                                              "rf3 valence 16 throws");
    check(e2 == "rosettafold3 (atomworks link chemistry): Fe with charge 0 and bond-order sum 16 is outside the RDKit valence table",
          "exact rf3 valence 16 msg");

    const std::string e3 = expectRuntimeError([] { (void)lf::rdkitValidValence("XX", 5, 0); },
                                              "rf3 charge 5 throws even for unknown element");
    check(e3 == "rosettafold3 (atomworks link chemistry): XX with charge 5 and bond-order sum 0 is outside the RDKit valence table",
          "exact rf3 charge 5 msg");

    const std::string e4 = expectRuntimeError([] { (void)lf::rdkitValidValence("C", -5, 0); },
                                              "rf3 charge -5 throws");
    check(e4 == "rosettafold3 (atomworks link chemistry): C with charge -5 and bond-order sum 0 is outside the RDKit valence table",
          "exact rf3 charge -5 msg");
  }

  // lf::inferLinkOrder throws when element is missing or lowercase (case-sensitive).
  {
    lf::LinkResidue a, b;
    a.code = "LIG";
    a.names = {"X1", "O1"};
    a.elements = {"Fe", "O"};  // lowercase 'e' -> rejected by case-sensitive RF3 lookup
    a.charges = {0, 0};
    a.leaving = {false, true};
    a.bonds = {{0, 1, 2, false}};  // double bond to leaving atom forces order != 1 -> RDKit default valence lookup
    b.code = "LIG2";
    b.names = {"C1"};
    b.elements = {"C"};
    b.charges = {0};
    b.leaving = {false};
    const std::string err = expectRuntimeError([&] { (void)lf::inferLinkOrder(a, "X1", b, "C1"); },
                                               "rf3 inferLinkOrder rejects non-uppercase element");
    check(err == "Cannot infer link order: RDKit has no element Fe", "exact inferLinkOrder error msg");
  }
}

void testRefuseThrowsAndUnwindsRaii() {
  struct RaiiFlag {
    bool& destroyed;
    ~RaiiFlag() { destroyed = true; }
  };

  // Direct links::refuse throws std::runtime_error and unwinds RAII.
  {
    bool unwound = false;
    const std::string msg = expectRuntimeError([&] {
      RaiiFlag guard{unwound};
      rfd4p::links::refuse("links test failure");
    }, "links::refuse throws std::runtime_error");
    check(unwound, "RAII destructor ran across links::refuse");
    check(msg == "links test failure", "exact links::refuse message");
  }

  // Direct fresh::refuse throws std::runtime_error and unwinds RAII.
  {
    bool unwound = false;
    const std::string msg = expectRuntimeError([&] {
      RaiiFlag guard{unwound};
      rfd4p::fresh::refuse("fresh test failure");
    }, "fresh::refuse throws std::runtime_error");
    check(unwound, "RAII destructor ran across fresh::refuse");
    check(msg == "fresh test failure", "exact fresh::refuse message");
  }

  // Real callers in cif.h & fresh.h now throw catchable std::runtime_error in-process.
  {
    const std::string msg = expectRuntimeError([] {
      (void)rfd4p::cif::parseBlock("data_a\n_x.y 1\ndata_b\n_x.y 2\n");
    }, "cif::parseBlock multi-data throws via links::refuse");
    check(msg == "multiple data_ blocks: split the mmCIF before reading a single structure",
          "exact multi-data error message");
  }
  {
    const rfd4p::cif::Block b = rfd4p::cif::parseBlock(
        "data_x\nloop_\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.label_entity_id\n"
        "A 1 1\nA . 1\n");
    const std::string msg = expectRuntimeError([&] { rfd4p::fresh::validateLabelSeqIds(b); },
                                               "validateLabelSeqIds mixed seq throws via fresh::refuse");
    check(msg.find("mixes defined and missing label_seq_id values") != std::string::npos,
          "expected mixed label_seq_id error message");
  }
  {
    const rfd4p::cif::Block b = rfd4p::cif::parseBlock(
        "data_x\nloop_\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.label_entity_id\n"
        "A 1 1\nA 2 2\n");
    const std::string msg = expectRuntimeError([&] { rfd4p::fresh::validateLabelSeqIds(b); },
                                               "validateLabelSeqIds multi entity throws via fresh::refuse");
    check(msg == "CIF label_asym_id 'A' maps to multiple label_entity_id values.",
          "exact multi-entity error message");
  }
  {
    rfd4p::fresh::Row r;
    r.group = "ATOM"; r.element = "C"; r.atom = "CA"; r.alt = "A";
    r.comp = "ALA"; r.chain = "A"; r.entity = "1"; r.auth = "1";
    r.occupancy = "1"; r.b = "0"; r.charge = "0"; r.seq = 1; r.labelled = true;
    r.xyz[0] = 1e30; r.xyz[1] = 0.0; r.xyz[2] = 0.0;
    rfd4p::cif::Block b;
    rfd4p::fresh::Lookup lookup;
    const std::string msg = expectRuntimeError([&] {
      (void)rfd4p::fresh::selectAltlocsClashAware({r}, b, lookup);
    }, "selectAltlocsClashAware huge coordinate throws via fresh::refuse");
    check(msg == "Coordinates out of range for altloc clash grid",
          "exact altloc coordinate bounds message");
  }
}

}  // namespace

int main() {
  verifyRetiredTablesCompileTime();
  testExhaustiveValenceParity();
  testAdversarialElementFuzzing();
  testBoundaryPrecedenceAndMessages();
  testRefuseThrowsAndUnwindsRaii();
  std::printf("PASS rfd4p_valence_refuse_test\n");
  return 0;
}
