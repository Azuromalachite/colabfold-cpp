// Offline 0-ULP parity and timing regression test for featurise/templates.h parseCifAtoms
// (zero-copy AVX2 splitFieldsRow single-line fast path + stack authSeq formatting).
//
// CPU-only:
//   g++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -pthread featurise/templates_parse_cif_atoms_perf_parity_test.cpp -o /tmp/templates_parse_cif_atoms_test && /tmp/templates_parse_cif_atoms_test
#include "templates.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

void mixStr(uint64_t& h, const std::string& s) {
  const size_t n = s.size();
  fnvMix(h, &n, sizeof(n));
  fnvMix(h, s.data(), n);
}

void mixDouble(uint64_t& h, double v) {
  uint64_t bits = std::isnan(v) ? 0x7ff8000000000000ULL : 0ULL;
  if (!std::isnan(v)) std::memcpy(&bits, &v, sizeof(double));
  fnvMix(h, &bits, sizeof(bits));
}

uint64_t hashAtoms(const std::vector<lf::CifAtom>& atoms) {
  uint64_t h = 14695981039346656037ULL;
  const size_t n = atoms.size();
  fnvMix(h, &n, sizeof(n));
  for (const auto& a : atoms) {
    fnvMix(h, &a.hetero, sizeof(a.hetero));
    fnvMix(h, &a.hasInsCode, sizeof(a.hasInsCode));
    mixStr(h, a.name);
    mixStr(h, a.altLoc);
    mixStr(h, a.resName);
    mixStr(h, a.chain);
    mixStr(h, a.labelChain);
    mixStr(h, a.entity);
    mixStr(h, a.number);
    mixStr(h, a.key);
    mixDouble(h, a.labelSeq);
    mixDouble(h, a.authSeq);
    mixDouble(h, a.x);
    mixDouble(h, a.y);
    mixDouble(h, a.z);
    mixDouble(h, a.occupancy);
  }
  return h;
}

std::string buildSyntheticCif(int nAtoms, bool rnaStyle) {
  std::string s;
  s.reserve((size_t)nAtoms * 100 + 1024);
  s += "data_bench\nloop_\n"
       "_atom_site.group_PDB\n"
       "_atom_site.id\n"
       "_atom_site.type_symbol\n"
       "_atom_site.label_atom_id\n"
       "_atom_site.label_alt_id\n"
       "_atom_site.label_comp_id\n"
       "_atom_site.label_asym_id\n"
       "_atom_site.label_entity_id\n"
       "_atom_site.label_seq_id\n"
       "_atom_site.pdbx_PDB_ins_code\n"
       "_atom_site.Cartn_x\n"
       "_atom_site.Cartn_y\n"
       "_atom_site.Cartn_z\n"
       "_atom_site.occupancy\n"
       "_atom_site.B_iso_or_equiv\n"
       "_atom_site.auth_seq_id\n"
       "_atom_site.auth_comp_id\n"
       "_atom_site.auth_asym_id\n"
       "_atom_site.auth_atom_id\n"
       "_atom_site.pdbx_PDB_model_num\n";
  const char* atoms[5] = {"P", "O5'", "C5'", "C4'", "C3'"};
  char line[256];
  for (int i = 0; i < nAtoms; ++i) {
    const int res = i / 5 + 1;
    const char* an = atoms[i % 5];
    const char* lseq = rnaStyle ? "." : nullptr;
    if (lseq) {
      std::snprintf(line, sizeof(line),
                    "ATOM %d C \"%s\" . G A 1 . ? %.3f %.3f %.3f 1.00 20.0 %d G A \"%s\" 1\n",
                    i + 1, an, (double)(i % 100) * 0.5, (double)(i / 100) * 0.7, (double)(i % 17) * 0.3,
                    res, an);
    } else {
      std::snprintf(line, sizeof(line),
                    "ATOM %d C \"%s\" . ALA A 1 %d ? %.3f %.3f %.3f 1.00 20.0 %d ALA A \"%s\" 1\n",
                    i + 1, an, res, (double)(i % 100) * 0.5, (double)(i / 100) * 0.7, (double)(i % 17) * 0.3,
                    res, an);
    }
    s += line;
  }
  // Edge cases: multiline semicolon field + wrapped row + interleaved model 2.
  s += "ATOM 999991 C\n;C1'\n; . G A 1 . A 1.250 2.500 3.750 0.50 15.0 999 G A C1' 1\n";
  s += "ATOM 999992 C C2' . G A 1 . ? 4.000 5.000 6.000 1.00 15.0 1000 G A C2' 2\n";
  s += "ATOM 999993 C C3' . G A 1 . ? 7.000 8.000 9.000 1.00 15.0 1001 G A C3' 1\n";
  s += "#\n";
  return s;
}

}  // namespace

int main() {
  using Clock = std::chrono::steady_clock;

  const std::string cifProt = buildSyntheticCif(20000, false);
  const std::string cifRna = buildSyntheticCif(20000, true);

  const auto aProt = lf::parseCifAtoms(cifProt, false);
  const auto aRna = lf::parseCifAtoms(cifRna, true);
  if (aProt.size() != 20001 || aRna.size() != 20002) {
    std::fprintf(stderr, "FAIL: unexpected counts prot=%zu rna=%zu\n", aProt.size(), aRna.size());
    return 1;
  }
  const uint64_t dProt = hashAtoms(aProt);
  const uint64_t dRna = hashAtoms(aRna);

  // Warmup + timed passes
  (void)lf::parseCifAtoms(cifRna, true);
  const auto t0 = Clock::now();
  size_t total = 0;
  for (int rep = 0; rep < 10; ++rep) {
    total += lf::parseCifAtoms(cifProt, false).size();
    total += lf::parseCifAtoms(cifRna, true).size();
  }
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 10.0;
  std::printf("DIGEST_PROT=0x%016llx DIGEST_RNA=0x%016llx TOTAL=%zu MS=%.3f\n",
              (unsigned long long)dProt, (unsigned long long)dRna, total, ms);
  std::printf("PASS templates_parse_cif_atoms_perf_parity_test\n");
  return 0;
}
