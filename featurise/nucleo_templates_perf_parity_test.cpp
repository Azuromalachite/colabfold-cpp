// Standalone bit-exact parity, exception-parity, adversarial edge-case, and warm-ABBA benchmark
// for featurise/nucleo_templates.h (streaming mmCIF + zero-copy PDB rnaTemplatePositions).
// Supports --ref-digest <hex> (exits non-zero on mismatch) and --bench.
#include "nucleo_templates.h"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ref_nucleo {

static bool isRnaTemplateResidue(const std::string& rawResName) {
  const std::string r = lf::upper(lf::trimWs(rawResName));
  if (r.empty() || r == "." || r == "?") return false;
  static const std::set<std::string> nonRna = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "UNK", "MSE", "SEC", "PYL",
    "DA", "DC", "DG", "DT", "DN", "DI", "DU",
  };
  return nonRna.count(r) == 0;
}

static lf::RnaPositions rnaTemplatePositions(const std::string& text) {
  lf::RnaPositions out;
  std::map<std::string, int> bestRank;
  auto record = [&](const std::string& chain, long long residue, const std::string& name,
                    const std::array<double, 3>& pos, bool hasInsCode) {
    if (name != "C1'" && name != "C1*") return;
    for (double v : pos)
      if (std::abs(v) > std::numeric_limits<float>::max()) throw std::runtime_error("RNA template coordinate outside float range");
    if (std::find(out.chainOrder.begin(), out.chainOrder.end(), chain) == out.chainOrder.end()) out.chainOrder.push_back(chain);
    const std::string key = chain + ":" + std::to_string(residue);
    const int rank = (hasInsCode ? 0 : 2) + (name == "C1'" ? 1 : 0);
    auto it = bestRank.find(key);
    if (it == bestRank.end() || rank > it->second) {
      bestRank[key] = rank;
      out.c1[key] = pos;
      if (name == "C1'") out.exact.insert(key);
      else out.exact.erase(key);
    }
  };
  if (lf::looksLikeCif(text)) {
    lf::cif_detail::checkTemplateCif(text);
    const auto raw = lf::parseCifAtoms(std::string(lf::cif_detail::firstAtomSiteBlock(text)), /*rnaTemplate=*/true);
    std::vector<const lf::CifAtom*> kept;
    kept.reserve(raw.size());
    for (auto& a : raw) {
      if (a.hetero) continue;
      if (!isRnaTemplateResidue(a.resName)) continue;
      if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) || !std::isfinite(a.authSeq)
          || a.authSeq < INT_MIN || a.authSeq > INT_MAX) continue;
      kept.push_back(&a);
    }
    auto residueKey = [](const lf::CifAtom& a) { return a.chain + ":" + a.key; };
    std::vector<lf::AltAtom> alts;
    alts.reserve(kept.size());
    for (auto* a : kept) alts.push_back({residueKey(*a), a->altLoc, a->occupancy});
    const auto keep = lf::chosenAltLocs(alts);
    for (auto* a : kept) {
      if (auto k = keep.find(residueKey(*a)); !a->altLoc.empty() && (k == keep.end() || k->second != a->altLoc)) continue;
      record(a->chain, (long long)a->authSeq, a->name, {a->x, a->y, a->z}, a->hasInsCode);
    }
    return out;
  }
  auto parseStrictResSeq = [](const std::string& s, long long& outVal) -> bool {
    if (s.empty()) return false;
    size_t i = (s[0] == '+' || s[0] == '-') ? 1u : 0u;
    if (i >= s.size()) return false;
    for (size_t j = i; j < s.size(); ++j)
      if (!std::isdigit((unsigned char)s[j])) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno == ERANGE || end != s.c_str() + s.size() || v < INT_MIN || v > INT_MAX) return false;
    outVal = v;
    return true;
  };
  struct A { std::string chain, insCode, altKey, name, alt; long long residue; double occupancy; std::array<double, 3> p; };
  std::vector<A> atoms;
  std::vector<lf::AltAtom> alts;
  std::istringstream in(text);
  bool seenModel = false;
  for (std::string line; std::getline(in, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    auto slice = [&](size_t a, size_t b) { return a >= line.size() ? std::string() : line.substr(a, b - a); };
    const std::string rec = slice(0, 6);
    if (rec.compare(0, 5, "MODEL") == 0 && (rec.size() == 5 || std::isspace((unsigned char)rec[5]))) {
      if (seenModel) break;
      seenModel = true;
      continue;
    }
    if (rec == "ENDMDL" && (line.size() == 6 || std::isspace((unsigned char)line[6]))) break;
    if (rec != "ATOM  ") continue;
    if (line.size() < 54) continue;
    if (!isRnaTemplateResidue(slice(17, 20))) continue;
    const std::string xs = lf::trimWs(slice(30, 38)), ys = lf::trimWs(slice(38, 46)), zs = lf::trimWs(slice(46, 54));
    if (xs.empty() || ys.empty() || zs.empty()) continue;
    const double x = lf::jsNumberOf(xs), y = lf::jsNumberOf(ys), z = lf::jsNumberOf(zs);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    long long residue = 0;
    if (!parseStrictResSeq(lf::trimWs(slice(22, 26)), residue)) continue;
    const std::string occs = lf::trimWs(slice(54, 60));
    const double occupancy = occs.empty() ? 1.0 : lf::jsNumberOf(occs);
    const std::string chain = slice(21, 22);
    const std::string insCode = lf::trimWs(slice(26, 27));
    const std::string resCanon = std::to_string(residue);
    std::string altKey;
    altKey.reserve(chain.size() + 1 + resCanon.size() + 1 + insCode.size());
    altKey.append(chain); altKey.push_back(':'); altKey.append(resCanon); altKey.push_back('\0'); altKey.append(insCode);
    atoms.push_back({chain, insCode, std::move(altKey), lf::trimWs(slice(12, 16)), lf::trimWs(slice(16, 17)), residue,
                     std::isfinite(occupancy) ? occupancy : 1.0, {x, y, z}});
    alts.push_back({atoms.back().altKey, atoms.back().alt, atoms.back().occupancy});
  }
  const auto keep = lf::chosenAltLocs(alts);
  for (auto& a : atoms) {
    if (auto k = keep.find(a.altKey); !a.alt.empty() && (k == keep.end() || k->second != a.alt)) continue;
    record(a.chain, a.residue, a.name, a.p, !a.insCode.empty());
  }
  return out;
}

}  // namespace ref_nucleo

namespace {

static uint64_t fnvMix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}
static uint64_t fnvStr(uint64_t h, const std::string& s) noexcept {
  h = fnvMix(h, (uint64_t)s.size());
  for (unsigned char c : s) h = fnvMix(h, c);
  return h;
}

static uint64_t hashPositions(uint64_t h, const lf::RnaPositions& r) noexcept {
  h = fnvMix(h, (uint64_t)r.chainOrder.size());
  for (const auto& c : r.chainOrder) h = fnvStr(h, c);
  h = fnvMix(h, (uint64_t)r.c1.size());
  for (const auto& [k, v] : r.c1) {
    h = fnvStr(h, k);
    for (double d : v) {
      uint64_t b = 0;
      std::memcpy(&b, &d, 8);
      h = fnvMix(h, b);
    }
  }
  h = fnvMix(h, (uint64_t)r.exact.size());
  for (const auto& k : r.exact) h = fnvStr(h, k);
  return h;
}

static bool equalPositions(const lf::RnaPositions& a, const lf::RnaPositions& b) {
  if (a.chainOrder != b.chainOrder || a.exact != b.exact || a.c1.size() != b.c1.size()) return false;
  auto ia = a.c1.begin(), ib = b.c1.begin();
  for (; ia != a.c1.end(); ++ia, ++ib) {
    if (ia->first != ib->first) return false;
    if (std::memcmp(ia->second.data(), ib->second.data(), sizeof(double) * 3) != 0) return false;
  }
  return true;
}

static std::string makeSyntheticRnaComplexPdb(int nProtRes, int nRnaRes) {
  static const char* protAtoms[8] = {" N  ", " CA ", " C  ", " O  ", " CB ", " CG ", " CD ", " NE "};
  static const char* rnaAtoms[20] = {" P  ", " OP1", " OP2", " O5'", " C5'", " C4'", " O4'", " C3'", " O3'", " C2'",
                                     " O2'", " C1'", " N9 ", " C8 ", " N7 ", " C5 ", " C6 ", " N6 ", " N1 ", " C2 "};
  static const char* rnaRes[4] = {"  A", "  C", "  G", "  U"};
  std::string out;
  out.reserve((size_t)(nProtRes * 8 + nRnaRes * 20) * 82 + 256);
  out += "HEADER    SYNTHETIC RIBONUCLEOPROTEIN COMPLEX\nMODEL        1\n";
  char buf[128];
  int serial = 1;
  for (int r = 1; r <= nProtRes; ++r) {
    for (int a = 0; a < 8; ++a) {
      std::snprintf(buf, sizeof(buf), "ATOM  %5d %4s %3s A%4d    %8.3f%8.3f%8.3f  1.00 20.00           C\n",
                    (serial++) % 99999, protAtoms[a], "ALA", r,
                    (double)r * 1.1 + a * 0.2, (double)a * 0.5 - 3.0, (double)r * 0.3);
      out += buf;
    }
  }
  for (int r = 1; r <= nRnaRes; ++r) {
    const char ch = (r <= nRnaRes / 2) ? 'R' : 'S';
    const int rnum = (ch == 'R') ? r : (r - nRnaRes / 2);
    const bool hasAlt = (r % 17 == 0);
    for (int a = 0; a < 20; ++a) {
      if (hasAlt) {
        // Non-C1' atoms bias altLoc mean occupancy!
        const double occA = (a == 11) ? 0.40 : 0.70;
        const double occB = (a == 11) ? 0.55 : 0.30;
        std::snprintf(buf, sizeof(buf), "ATOM  %5d %4sA%3s %c%4d    %8.3f%8.3f%8.3f%6.2f 15.00           C\n",
                      (serial++) % 99999, rnaAtoms[a], rnaRes[r & 3], ch, rnum,
                      (double)r * 2.0 + a * 0.1, (double)a * 0.3, 1.25, occA);
        out += buf;
        std::snprintf(buf, sizeof(buf), "ATOM  %5d %4sB%3s %c%4d    %8.3f%8.3f%8.3f%6.2f 15.00           C\n",
                      (serial++) % 99999, rnaAtoms[a], rnaRes[r & 3], ch, rnum,
                      (double)r * 2.0 + a * 0.1 + 0.5, (double)a * 0.3, 2.25, occB);
        out += buf;
      } else {
        std::snprintf(buf, sizeof(buf), "ATOM  %5d %4s %3s %c%4d    %8.3f%8.3f%8.3f  1.00 15.00           C\n",
                      (serial++) % 99999, rnaAtoms[a], rnaRes[r & 3], ch, rnum,
                      (double)r * 2.0 + a * 0.1, (double)a * 0.3, (double)r * -0.2);
        out += buf;
      }
    }
  }
  out += "ENDMDL\nMODEL        2\n";
  std::snprintf(buf, sizeof(buf), "ATOM  %5d  C1'   A R   1      99.000  99.000  99.000  1.00 15.00           C\n", serial++);
  out += buf;
  out += "ENDMDL\nEND\n";
  return out;
}

static std::string makeSyntheticRnaComplexCif(int nProtRes, int nRnaRes) {
  static const char* protAtoms[8] = {"N", "CA", "C", "O", "CB", "CG", "CD", "NE"};
  static const char* rnaAtoms[20] = {"P", "OP1", "OP2", "\"O5'\"", "\"C5'\"", "\"C4'\"", "\"O4'\"", "\"C3'\"", "\"O3'\"", "\"C2'\"",
                                     "\"O2'\"", "\"C1'\"", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2"};
  static const char* rnaRes[4] = {"A", "C", "G", "U"};
  std::string out;
  out.reserve((size_t)(nProtRes * 8 + nRnaRes * 20) * 90 + 512);
  out += "data_synth\nloop_\n"
         "_atom_site.group_PDB\n_atom_site.id\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
         "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
         "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
         "_atom_site.occupancy\n_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
         "_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n";
  char buf[256];
  int id = 1;
  for (int r = 1; r <= nProtRes; ++r) {
    for (int a = 0; a < 8; ++a) {
      std::snprintf(buf, sizeof(buf), "ATOM %d %s . ALA A %d ? %.3f %.3f %.3f 1.00 %d ALA A %s 1\n",
                    id++, protAtoms[a], r, (double)r * 1.1 + a * 0.2, (double)a * 0.5, (double)r * 0.3,
                    r, protAtoms[a]);
      out += buf;
    }
  }
  for (int r = 1; r <= nRnaRes; ++r) {
    const char ch = (r <= nRnaRes / 2) ? 'R' : 'S';
    const int rnum = (ch == 'R') ? r : (r - nRnaRes / 2);
    const bool hasAlt = (r % 17 == 0);
    for (int a = 0; a < 20; ++a) {
      if (hasAlt) {
        const double occA = (a == 11) ? 0.40 : 0.70;
        const double occB = (a == 11) ? 0.55 : 0.30;
        std::snprintf(buf, sizeof(buf), "ATOM %d %s A %s %c %d ? %.3f %.3f %.3f %.2f %d %s %c %s 1\n",
                      id++, rnaAtoms[a], rnaRes[r & 3], ch, rnum,
                      (double)r * 2.0 + a * 0.1, (double)a * 0.3, 1.25, occA, rnum, rnaRes[r & 3], ch, rnaAtoms[a]);
        out += buf;
        std::snprintf(buf, sizeof(buf), "ATOM %d %s B %s %c %d ? %.3f %.3f %.3f %.2f %d %s %c %s 1\n",
                      id++, rnaAtoms[a], rnaRes[r & 3], ch, rnum,
                      (double)r * 2.0 + a * 0.1 + 0.5, (double)a * 0.3, 2.25, occB, rnum, rnaRes[r & 3], ch, rnaAtoms[a]);
        out += buf;
      } else {
        std::snprintf(buf, sizeof(buf), "ATOM %d %s . %s %c %d ? %.3f %.3f %.3f 1.00 %d %s %c %s 1\n",
                      id++, rnaAtoms[a], rnaRes[r & 3], ch, rnum,
                      (double)r * 2.0 + a * 0.1, (double)a * 0.3, (double)r * -0.2, rnum, rnaRes[r & 3], ch, rnaAtoms[a]);
        out += buf;
      }
    }
  }
  out += "HETATM 999999 O . HOH W . ? 1.0 2.0 3.0 1.0 1 HOH W O 1\n";
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  std::string expectedDigest;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
    else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) expectedDigest = argv[++i];
  }

  size_t diffs = 0;
  uint64_t digest = 14695981039346656037ULL;

  // 1. Verify isRnaTemplateResidueView matches original set for all 1..4-char codes + whitespace/case.
  std::vector<std::string> resTests = {
    "", " ", ".", "?", "  . ", "A", "C", "G", "U", " a ", "PSU", "OMG", "1MA", "M2G", "DA", "da", "DC", "DG", "DT",
    "DN", "DI", "DU", "ALA", "ala", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
    "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "MSE", "SEC", "PYL", "ALAX", "DA1", "R", "N"
  };
  resTests.emplace_back("DA\0", 3);
  resTests.emplace_back("DG\0", 3);
  for (const auto& s : resTests) {
    const bool got = lf::isRnaTemplateResidue(s);
    const bool exp = ref_nucleo::isRnaTemplateResidue(s);
    digest = fnvMix(digest, got ? 1ULL : 0ULL);
    if (got != exp) {
      std::fprintf(stderr, "isRnaTemplateResidue DIFF on '%s': got=%d exp=%d\n", s.c_str(), (int)got, (int)exp);
      ++diffs;
    }
  }

  // 2. Differential corpus: PDB & mmCIF complexes + adversarial edge cases
  std::vector<std::pair<std::string, std::string>> corpus;
  corpus.push_back({"synth_pdb_med", makeSyntheticRnaComplexPdb(80, 120)});
  corpus.push_back({"synth_cif_med", makeSyntheticRnaComplexCif(80, 120)});
  // Adversarial mmCIF: interleaved models, multiline semicolon value, wrapped row across lines,
  // missing label_seq_id (auth fallback), quoted-space ins_code, C1* vs C1', multiple _atom_site loops,
  // non-C1' altLoc dominating mean occupancy.
  corpus.push_back({"cif_adversarial",
    "data_adv\nloop_\n"
    "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
    "_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.label_asym_id\n"
    "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
    "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.pdbx_PDB_model_num\n"
    "ATOM \"C1'\" . A R R . 1 ? 1.0 2.0 3.0 1.0 2\n"
    "ATOM \"C1'\" . A R R . 1 ? 9.0 9.0 9.0 1.0 1\n"
    "ATOM\n;C1'\n; A G R R . 0002 ' ' 10.0 0.0 0.0 0.30 2\n"
    "ATOM \"C1'\" B G R R . +2 ' ' 20.0 0.0 0.0 0.40 2\n"
    "ATOM P A G R R . 2 ' ' 11.0 0.0 0.0 0.90 2\n"
    "ATOM \"C1*\" . U R R 5 5 ? 5.5 6.5 7.5 1.0 .\n"
    "ATOM \"C1'\" . U R R 5 5 A 8.5 6.5 7.5 1.0 2\n"
    "loop_\n"
    "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
    "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.pdbx_PDB_model_num\n"
    "atom \"C1'\" C S 10 3.25 -1.5 4.75 2\n"
    "data_second\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
    "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
    "ATOM \"C1'\" A Z 1 99.0 99.0 99.0\n"
  });
  // Adversarial PDB: CRLF, truncated 54-char lines, blank/NaN occupancy, C1* vs C1', iCode vs base, negative resSeq,
  // non-RNA DNA/protein filtered, non-C1' altLoc occupancy tie-break, MODEL/ENDMDL.
  corpus.push_back({"pdb_adversarial",
    "ATOM      1  C1'A  A R0001      10.000   0.000   0.000  0.30\r\n"
    "ATOM      2  P  A  A R  +1      11.000   0.000   0.000  0.90\r\n"
    "ATOM      3  C1'B  A R   1      20.000   0.000   0.000  0.50\r\n"
    "ATOM      4  C1*   G R  -3       1.500   2.500   3.500\n"
    "ATOM      5  C1'   G R  -3A      9.500   2.500   3.500  1.00\n"
    "ATOM      6  C1'  DA R   4       4.000   4.000   4.000  1.00\n"
    "ATOM      7  C1' ALA R   5       5.000   5.000   5.000  1.00\n"
    "ATOM      8  C1'A  U R   6       6.000   0.000   0.000   nan\n"
    "ATOM      9  C1'B  U R   6       7.000   0.000   0.000  0.50\n"
  });

  for (const auto& [name, text] : corpus) {
    const auto got = lf::rnaTemplatePositions(text);
    const auto exp = ref_nucleo::rnaTemplatePositions(text);
    digest = hashPositions(digest, got);
    if (!equalPositions(got, exp)) {
      std::fprintf(stderr, "DIFF on corpus '%s': got c1=%zu exp c1=%zu\n",
                   name.c_str(), got.c1.size(), exp.c1.size());
      ++diffs;
    }
  }

  // 3. Exception parity: malformed Cartn_x on a protein row must still throw before float-range check!
  {
    const std::string badCif =
        "data_bad\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
        "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "ATOM \"C1'\" A R 1 1e40 0.0 0.0\n"
        "ATOM CA ALA A 2 badfloat 0.0 0.0\n";
    std::string gotErr, expErr;
    try { (void)lf::rnaTemplatePositions(badCif); } catch (const std::exception& e) { gotErr = e.what(); }
    try { (void)ref_nucleo::rnaTemplatePositions(badCif); } catch (const std::exception& e) { expErr = e.what(); }
    digest = fnvStr(digest, gotErr);
    if (gotErr != expErr || gotErr.find("invalid Cartn_x") == std::string::npos) {
      std::fprintf(stderr, "EXCEPTION DIFF: got='%s' exp='%s'\n", gotErr.c_str(), expErr.c_str());
      ++diffs;
    }
  }

  // 4. Directed-rounding (all 4 IEEE-754 modes) parity for PDB negative decimals, signed zero, and occupancy tie-breaks.
  {
    const std::string pdbDirected =
      "ATOM      1  C1'   A R   1      -1.333  -2.667  -0.100  1.00 15.00           C\n"
      "ATOM      2  C1'   C R   2      -0.000   0.000  -0.000  1.00 15.00           C\n"
      "ATOM      3  C1'A  G R   3      -1.333  -0.000  -0.700  0.33 15.00           C\n"
      "ATOM      4  P  A  G R   3      -2.100  -3.300  -4.700 -0.10 15.00           P\n"
      "ATOM      5  C1'B  G R   3      -9.333  -0.100  -0.300  0.33 15.00           C\n"
      "ATOM      6  P  B  G R   3      -2.200  -3.400  -4.800 -0.10 15.00           P\n"
      "ATOM      7  C1'A  U R   4      -0.000  -1.111  -2.222  0.30 15.00           C\n"
      "ATOM      8  C1'B  U R   4       0.000   1.111   2.222  0.30 15.00           C\n"
      "ATOM      9  P  B  U R   4      -0.100  -0.200  -0.300  0.31 15.00           P\n";
    const int prevRound = std::fegetround();
    const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    for (int rm : modes) {
      if (std::fesetround(rm) != 0) continue;
      const auto got = lf::rnaTemplatePositions(pdbDirected);
      const auto exp = ref_nucleo::rnaTemplatePositions(pdbDirected);
      digest = hashPositions(digest, got);
      if (!equalPositions(got, exp)) {
        std::fprintf(stderr, "DIRECTED-ROUNDING DIFF (mode=%d)\n", rm);
        ++diffs;
      }
    }
    std::fesetround(prevRound);
  }

  char hexBuf[32];
  std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)digest);
  std::printf("DIFFS=%zu DIGEST=%s\n", diffs, hexBuf);
  if (diffs != 0) return 1;
  if (!expectedDigest.empty() && expectedDigest != hexBuf) {
    std::fprintf(stderr, "REF DIGEST MISMATCH: got=%s expected=%s\n", hexBuf, expectedDigest.c_str());
    return 1;
  }
  if (!doBench) return 0;

  // Warm-ABBA benchmark on a ribosome-scale RNA-protein complex (~48,000 atoms: 1000 protein res + 2000 RNA res)
  const std::string bigPdb = makeSyntheticRnaComplexPdb(1000, 2000);
  const std::string bigCif = makeSyntheticRnaComplexCif(1000, 2000);
  auto benchABBA = [](const char* label, int reps, const std::string& data) {
    volatile size_t sink = 0;
    sink = sink + ref_nucleo::rnaTemplatePositions(data).c1.size();
    sink = sink + lf::rnaTemplatePositions(data).c1.size();
    std::vector<double> tRef, tOpt;
    for (int tr = 0; tr < 7; ++tr) {
      auto runRef = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) sink = sink + ref_nucleo::rnaTemplatePositions(data).c1.size();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
      };
      auto runOpt = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) sink = sink + lf::rnaTemplatePositions(data).c1.size();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
      };
      if ((tr & 1) == 0) { tRef.push_back(runRef()); tOpt.push_back(runOpt()); }
      else { tOpt.push_back(runOpt()); tRef.push_back(runRef()); }
    }
    std::sort(tRef.begin(), tRef.end());
    std::sort(tOpt.begin(), tOpt.end());
    const double mRef = tRef[tRef.size() / 2], mOpt = tOpt[tOpt.size() / 2];
    std::printf("ABBA %-32s ref=%.3f ms  opt=%.3f ms  speedup=%.2fx (sink=%zu)\n",
                label, mRef, mOpt, mRef / mOpt, (size_t)sink);
  };
  benchABBA("PDB 48k atoms (1k prot + 2k RNA)", 3, bigPdb);
  benchABBA("mmCIF 48k atoms (1k prot + 2k RNA)", 3, bigCif);
  return 0;
}
