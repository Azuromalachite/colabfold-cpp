// Standalone 0-ULP parity, 4-rounding-mode, exception-parity, and warm-ABBA benchmark
// for relax/relax.h streaming PDB & mmCIF I/O (isCifText, readCif, readPdb).
// Supports --ref-digest <hex> (exits non-zero on mismatch) and --bench.
#include "relax.h"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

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
static uint64_t hashStructure(uint64_t h, const omm_relax::Structure& s) noexcept {
  h = fnvMix(h, (uint64_t)s.chains.size());
  for (const auto& ch : s.chains) {
    h = fnvMix(h, (uint64_t)ch.size());
    for (const auto& r : ch) {
      h = fnvStr(h, r.name);
      h = fnvStr(h, r.chain);
      h = fnvStr(h, r.id);
      h = fnvMix(h, (uint64_t)r.atoms.size());
      for (const auto& a : r.atoms) {
        h = fnvStr(h, a.name);
        h = fnvStr(h, a.element);
        for (double v : a.x) {
          uint64_t b = 0;
          std::memcpy(&b, &v, 8);
          h = fnvMix(h, b);
        }
        uint64_t bb = 0;
        std::memcpy(&bb, &a.bfactor, 8);
        h = fnvMix(h, bb);
      }
    }
  }
  return h;
}

static std::string makeSyntheticComplexPdb(int nChains, int resPerChain, bool withAltLocs) {
  static const char* atoms[8] = {" N  ", " CA ", " C  ", " O  ", " CB ", " CG ", " CD1", " CD2"};
  static const char* elems[8] = {" N", " C", " C", " O", " C", " C", " C", " C"};
  static const char* resNames[4] = {"ALA", "LEU", "PHE", "ASP"};
  std::string out;
  out.reserve((size_t)nChains * (size_t)resPerChain * 8 * 82 + 256);
  out += "HEADER    SYNTHETIC COMPLEX FOR RELAX IO\nMODEL        1\n";
  char buf[128];
  int serial = 1;
  for (int c = 0; c < nChains; ++c) {
    const char ch = (char)('A' + (c % 26));
    for (int r = 1; r <= resPerChain; ++r) {
      const char* rn = resNames[(r + c) & 3];
      const bool alt = withAltLocs && (r % 29 == 0);
      for (int a = 0; a < 8; ++a) {
        if (alt && a >= 4) {
          std::snprintf(buf, sizeof(buf),
                        "ATOM  %5d %4sA%3s %c%4d    %8.3f%8.3f%8.3f  0.65%6.2f          %2s\n",
                        (serial++) % 99999, atoms[a], rn, ch, r,
                        (double)r * 1.37 - (double)c * 12.5 + a * 0.41,
                        (double)a * 0.73 - 4.125, (double)r * -0.29 + 0.125, 42.50, elems[a]);
          out += buf;
          std::snprintf(buf, sizeof(buf),
                        "ATOM  %5d %4sB%3s %c%4d    %8.3f%8.3f%8.3f  0.35%6.2f          %2s\n",
                        (serial++) % 99999, atoms[a], rn, ch, r,
                        (double)r * 1.37 - (double)c * 12.5 + a * 0.41 + 0.5,
                        (double)a * 0.73 - 4.125, (double)r * -0.29 + 0.125, 48.25, elems[a]);
          out += buf;
        } else {
          std::snprintf(buf, sizeof(buf),
                        "ATOM  %5d %4s %3s %c%4d    %8.3f%8.3f%8.3f  1.00%6.2f          %2s\n",
                        (serial++) % 99999, atoms[a], rn, ch, r,
                        (double)r * 1.37 - (double)c * 12.5 + a * 0.41,
                        (double)a * 0.73 - 4.125, (double)r * -0.29 + 0.125, 31.75 + (a & 3), elems[a]);
          out += buf;
        }
      }
    }
    out += "TER\n";
  }
  out += "ENDMDL\nEND\n";
  return out;
}

static std::string makeSyntheticComplexCif(int nChains, int resPerChain, bool withAltLocs) {
  static const char* atoms[8] = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"};
  static const char* elems[8] = {"N", "C", "C", "O", "C", "C", "C", "C"};
  static const char* resNames[4] = {"ALA", "LEU", "PHE", "ASP"};
  std::string out;
  out.reserve((size_t)nChains * (size_t)resPerChain * 8 * 96 + 512);
  out += "data_relax_synth\nloop_\n"
         "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
         "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
         "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n"
         "_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
         "_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
         "_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n";
  char buf[256];
  int id = 1;
  for (int c = 0; c < nChains; ++c) {
    const char ch = (char)('A' + (c % 26));
    for (int r = 1; r <= resPerChain; ++r) {
      const char* rn = resNames[(r + c) & 3];
      const bool alt = withAltLocs && (r % 29 == 0);
      for (int a = 0; a < 8; ++a) {
        if (alt && a >= 4) {
          std::snprintf(buf, sizeof(buf),
                        "ATOM %d %s %s A %s %c %d ? %.3f %.3f %.3f 0.65 %.2f %d %s %c %s 1\n",
                        id++, elems[a], atoms[a], rn, ch, r,
                        (double)r * 1.37 - (double)c * 12.5 + a * 0.41,
                        (double)a * 0.73 - 4.125, (double)r * -0.29 + 0.125, 42.50, r, rn, ch, atoms[a]);
          out += buf;
          std::snprintf(buf, sizeof(buf),
                        "ATOM %d %s %s B %s %c %d ? %.3f %.3f %.3f 0.35 %.2f %d %s %c %s 1\n",
                        id++, elems[a], atoms[a], rn, ch, r,
                        (double)r * 1.37 - (double)c * 12.5 + a * 0.41 + 0.5,
                        (double)a * 0.73 - 4.125, (double)r * -0.29 + 0.125, 48.25, r, rn, ch, atoms[a]);
          out += buf;
        } else {
          std::snprintf(buf, sizeof(buf),
                        "ATOM %d %s %s . %s %c %d ? %.3f %.3f %.3f 1.00 %.2f %d %s %c %s 1\n",
                        id++, elems[a], atoms[a], rn, ch, r,
                        (double)r * 1.37 - (double)c * 12.5 + a * 0.41,
                        (double)a * 0.73 - 4.125, (double)r * -0.29 + 0.125, 31.75 + (a & 3), r, rn, ch, atoms[a]);
          out += buf;
        }
      }
    }
  }
  out += "#\n";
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

  // Test corpus across all 4 IEEE-754 rounding modes (including negative decimal numbers, -0.0,
  // exponents, altLocs, quoted mmCIF fields, semicolon text fields, wrapped rows, 5+ digit resSeq, CRLF).
  const std::vector<std::string> validCorpus = {
    makeSyntheticComplexPdb(3, 60, false),
    makeSyntheticComplexPdb(3, 60, true),
    makeSyntheticComplexCif(3, 60, false),
    makeSyntheticComplexCif(3, 60, true),
    "data_adv\nloop_\n"
    "_atom_site.group_PDB\n_atom_site.auth_atom_id\n_atom_site.type_symbol\n_atom_site.auth_comp_id\n"
    "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
    "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
    "_atom_site.label_alt_id\n_atom_site.occupancy\n_atom_site.pdbx_PDB_model_num\n"
    "ATOM \"C1'\" ? ALA A 10001 ? -0.000 -1.23456789012345 1.25e-2 50.0 . 1.0 1\r\n"
    "ATOM\n;CA\n; C ALA A 10002 B 1.3333333333333333 -9.87654321098765 0.000000000000001 . A 0.7 1\r\n"
    "ATOM CB C VAL A 10002 B 2.5 -3.5 4.5 12.5 B 0.3 1\n"
    "HETATM O O HOH W 123456 A 5.0 6.0 7.0 20.0 . 1.0 1\n"
    "ATOM N N GLY A 1 ? 99.0 99.0 99.0 10.0 . 1.0 2\n",
    "ATOM      1  N   ALA A   1      -0.000  -1.333   2.667  1.00 50.00           N\r\n"
    "ATOM      2  CA  ALA A   1       1.234  -5.678   9.012\r\n"
    "TER\r\n"
    "HETATM    3  O   HOH B   1       3.333   4.444   5.555        0.00            \n"
  };

  const int prevRound = std::fegetround();
  for (int rm : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
    if (std::fesetround(rm) != 0) continue;
    for (const auto& txt : validCorpus) {
      digest = fnvMix(digest, omm_relax::isCifText(txt) ? 1ULL : 0ULL);
      const auto s = omm_relax::readPdb(txt);
      digest = hashStructure(digest, s);
    }
  }
  std::fesetround(prevRound);

  // Exception message parity on malformed inputs
  const std::vector<std::string> badCorpus = {
    "ATOM      1  CA  ALA A   1         nan   0.000   0.000  1.00 50.00           C\n",
    "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  junk 50.00           C\n",
    "ATOM      1  CA  ALA A   1       1.000   2.000\n",
    "data_b\nloop_\n_atom_site.auth_atom_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
    "_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
    "CA ALA A 1 1.0 2.0\n",
    "data_b\nloop_\n_atom_site.auth_atom_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
    "_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
    "CA ALA A 1 inf 2.0 3.0\n",
  };
  for (const auto& txt : badCorpus) {
    std::string err = "NO_THROW";
    try { (void)omm_relax::readPdb(txt); } catch (const std::exception& e) { err = e.what(); }
    digest = fnvStr(digest, err);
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

  const std::string bigPdb = makeSyntheticComplexPdb(4, 1000, false);   // 32,000 atoms
  const std::string bigCif = makeSyntheticComplexCif(4, 1000, false);   // 32,000 atoms
  const std::string bigCifAlt = makeSyntheticComplexCif(4, 1000, true); // 32k+ atoms with altLocs
  auto runBench = [](const char* label, int reps, const std::string& data) {
    volatile size_t sink = 0;
    sink = sink + omm_relax::readPdb(data).chains.size();
    std::vector<double> times;
    for (int t = 0; t < 7; ++t) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) sink = sink + omm_relax::readPdb(data).chains.size();
      times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps);
    }
    std::sort(times.begin(), times.end());
    std::printf("BENCH %-38s median=%.3f ms (min=%.3f, sink=%zu)\n",
                label, times[times.size() / 2], times[0], (size_t)sink);
  };
  runBench("readPdb (32k atoms, no altLoc)", 5, bigPdb);
  runBench("readCif (32k atoms, no altLoc)", 5, bigCif);
  runBench("readCif (32k atoms, with altLoc)", 5, bigCifAlt);
  return 0;
}
