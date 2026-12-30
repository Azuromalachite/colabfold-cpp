// Parity and performance test for featurise/folding_input.h (validateMsa SIMD dispatch,
// structural() annotation gating, residue/bond indexing, move-clean Json emission,
// coordinate template emission, and structuralReference fast paths).
#include "chem.h"
#include "folding_input.h"
#include <algorithm>
#include <chrono>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Fn>
void requireThrowsContains(Fn&& fn, const char* needle, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) == std::string::npos) {
      std::fprintf(stderr, "FAIL [%s]: expected '%s', got '%s'\n", label, needle, e.what());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL [%s]: did not throw\n", label);
  std::exit(1);
}

uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
  const auto* p = (const unsigned char*)data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t fnv1aStr(uint64_t h, const std::string& s) {
  const size_t n = s.size();
  h = fnv1a(h, &n, sizeof(n));
  return fnv1a(h, s.data(), n);
}

uint64_t hashPrepared(const lf::input::Prepared& p) {
  return fnv1aStr(14695981039346656037ULL, lf::input::dump(p.job));
}

void testValidateMsaParity() {
  using lf::input::validateMsa;
  validateMsa("", 10, "msa");
  validateMsa("#comment\r\n  \t\v\f\r\n>q1\r\nAC.a-Z\r\n>q2\nAC-Z\n", 4, "msa");

  // Exercise exact SIMD boundaries for SSE2 (16B), NEON (16B), AVX2 (32B),
  // and uint8 chunk overflow boundary (255 * 16 = 4080, 255 * 32 = 8160).
  for (size_t len : {1UL, 15UL, 16UL, 17UL, 31UL, 32UL, 33UL, 63UL, 64UL, 65UL,
                     4079UL, 4080UL, 4081UL, 8159UL, 8160UL, 8161UL, 9000UL}) {
    std::string line(len, 'A');
    size_t expected = len;
    if (len >= 5) { line[1] = '-'; line[2] = 'z'; line[3] = '.'; expected -= 2; }
    std::string msa = ">q\n" + line + "\n";
    validateMsa(msa, expected, "boundary");
    requireThrowsContains([&] { validateMsa(msa, expected + 1, "boundary"); },
                          "aligned length", "boundary mismatch");
  }

  // Every byte value 0x00..0xFF at offsets covering 16B/32B lanes, chunk boundary, and scalar tail.
  for (size_t offset : {0UL, 15UL, 16UL, 30UL, 31UL, 32UL, 33UL, 4079UL, 8159UL}) {
    for (int ch = 0; ch < 256; ++ch) {
      const unsigned char c = (unsigned char)ch;
      if (c == '\n') continue;
      const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '-' || c == '.';
      std::string seq(offset + 1, 'A');
      seq.push_back((char)c);
      seq.push_back('A');
      const size_t expected = (offset + 2) + ((c >= 'A' && c <= 'Z') || c == '-' ? 1 : 0);
      std::string msa = ">q\n" + seq + "\n";
      if (ok) {
        validateMsa(msa, expected, "byte");
      } else {
        requireThrowsContains([&] { validateMsa(msa, expected, "byte"); },
                              "invalid alignment character", "byte invalid");
      }
    }
  }

  // High-bit whitespace byte in trailing position must still fail in C locale.
  requireThrowsContains([] { validateMsa(">q\nAC\xa0\n", 2, "nbsp"); },
                        "invalid alignment character", "nbsp invalid");
  requireThrowsContains([] { validateMsa("ACDEF\n", 5, "m"); }, "beginning with >", "no header");
  requireThrowsContains([] { validateMsa("#only comment\n \t\r\n", 5, "m"); }, "no alignment rows", "empty rows");
}

std::string makeLargeCif(int chains, int resPerChain, bool withDisulf, bool withMaskCoord) {
  std::string s;
  s.reserve((size_t)chains * (size_t)resPerChain * 800);
  s += "data_large\n#\nloop_\n_entity.id\n_entity.type\n";
  for (int c = 0; c < chains; ++c) s += std::to_string(c + 1) + " polymer\n";
  s += std::to_string(chains + 1) + " water\n#\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n";
  for (int c = 0; c < chains; ++c) s += std::to_string(c + 1) + " polypeptide(L)\n";
  if (withDisulf) {
    s += "#\nloop_\n_struct_conn.id\n_struct_conn.conn_type_id\n"
         "_struct_conn.ptnr1_label_asym_id\n_struct_conn.ptnr1_label_comp_id\n"
         "_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_auth_seq_id\n"
         "_struct_conn.ptnr1_label_atom_id\n"
         "_struct_conn.ptnr2_label_asym_id\n_struct_conn.ptnr2_label_comp_id\n"
         "_struct_conn.ptnr2_label_seq_id\n_struct_conn.ptnr2_auth_seq_id\n"
         "_struct_conn.ptnr2_label_atom_id\n_struct_conn.pdbx_value_order\n";
    for (int c = 0; c < chains; ++c) {
      std::string cid(1, (char)('A' + c));
      s += "ds" + std::to_string(c) + " disulf " + cid + " CYS 1 1 SG " + cid + " CYS 10 10 SG sing\n";
    }
  }
  s += "#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
       "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
       "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
       "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
       "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
       "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  if (withMaskCoord) s += "_atom_site.mask_coordinate_1_atom\n";
  int id = 1;
  const char* aas[] = {"ALA", "VAL", "LEU", "ILE", "SER", "THR", "ASP", "GLU", "LYS", "CYS"};
  for (int c = 0; c < chains; ++c) {
    char cid = (char)('A' + c);
    for (int r = 1; r <= resPerChain; ++r) {
      const char* rn = (r == 1 || r == 10) ? "CYS" : aas[(r + c) % 10];
      const char* names[] = {"N", "CA", "C", "O", "CB"};
      const char* els[] = {"N", "C", "C", "O", "C"};
      int na = (r == 1 || r == 10) ? 4 : 5;
      for (int a = 0; a < na; ++a) {
        char buf[256];
        double x = c * 20.0 + r * 3.8 + a * 0.5;
        double y = a * 1.2;
        double z = (r % 2) * 1.5;
        if (withMaskCoord) {
          std::snprintf(buf, sizeof(buf),
                        "ATOM %d %s %s . %s %c %d %d ? %.3f %.3f %.3f 1.0 50.0 %d %c 1 %d\n",
                        id++, els[a], names[a], rn, cid, c + 1, r, x, y, z, r, cid, (r <= 20) ? 1 : 0);
        } else {
          std::snprintf(buf, sizeof(buf),
                        "ATOM %d %s %s . %s %c %d %d ? %.3f %.3f %.3f 1.0 50.0 %d %c 1\n",
                        id++, els[a], names[a], rn, cid, c + 1, r, x, y, z, r, cid);
        }
        s += buf;
      }
      if (r == 1 || r == 10) {
        char buf[256];
        if (withMaskCoord) {
          std::snprintf(buf, sizeof(buf),
                        "ATOM %d S SG . CYS %c %d %d ? %.3f 2.0 0.0 1.0 50.0 %d %c 1 %d\n",
                        id++, cid, c + 1, r, c * 20.0 + r * 3.8, r, cid, (r <= 20) ? 1 : 0);
        } else {
          std::snprintf(buf, sizeof(buf),
                        "ATOM %d S SG . CYS %c %d %d ? %.3f 2.0 0.0 1.0 50.0 %d %c 1\n",
                        id++, cid, c + 1, r, c * 20.0 + r * 3.8, r, cid);
        }
        s += buf;
      }
    }
  }
  s += "#\n";
  return s;
}

std::string makeLargeChemCompCif(int nLig) {
  std::string s = "data_cc\n#\nloop_\n_entity.id\n_entity.type\n";
  for (int i = 0; i < nLig; ++i) s += std::to_string(i + 1) + " non-polymer\n";
  s += "#\nloop_\n_chem_comp.id\n_chem_comp.type\n_chem_comp.name\n_chem_comp.one_letter_code\n";
  for (int i = 0; i < nLig; ++i) {
    char code[8];
    std::snprintf(code, sizeof(code), "L%02d", i);
    s += std::string(code) + " NON-POLYMER LIG" + std::to_string(i) + " ?\n";
  }
  s += "#\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
       "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
       "_chem_comp_atom.pdbx_aromatic_flag\n_chem_comp_atom.pdbx_stereo_config\n"
       "_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n";
  for (int i = 0; i < nLig; ++i) {
    char code[8];
    std::snprintf(code, sizeof(code), "L%02d", i);
    for (int a = 0; a < 20; ++a) {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "%s C%d C 0 N N N %.2f 0 0\n", code, a, a * 1.5);
      s += buf;
    }
  }
  s += "#\nloop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
       "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n_chem_comp_bond.pdbx_stereo_config\n";
  for (int i = 0; i < nLig; ++i) {
    char code[8];
    std::snprintf(code, sizeof(code), "L%02d", i);
    for (int a = 0; a < 19; ++a) {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "%s C%d C%d SING N N\n", code, a, a + 1);
      s += buf;
    }
  }
  s += "#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
       "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
       "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
       "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
       "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
       "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  int id = 1;
  for (int i = 0; i < nLig; ++i) {
    char code[8], cid = (char)('A' + (i % 26));
    std::snprintf(code, sizeof(code), "L%02d", i);
    for (int a = 0; a < 20; ++a) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "HETATM %d C C%d . %s %c%d %d . ? %.2f 0.0 0.0 1.0 50.0 1 %c%d 1\n",
                    id++, a, code, cid, i, i + 1, a * 1.5 + i * 40.0, cid, i);
      s += buf;
    }
  }
  s += "#\n";
  return s;
}

void testStructuralEdgeCases() {
  using namespace lf::input;
  const lf::Json ctrl = lf::input::object();
  const lf::Args args({"--family=alphafold3"});

  // Out-of-bounds basepair loop without mask_coordinate_1_atom must still throw via readAnnotations.
  std::string bpCif = R"(data_bp
loop_
_entity.id
_entity.type
1 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
1 polypeptide(L)
loop_
_condition_basepair_2_residue.idx0
_condition_basepair_2_residue.idx1
0 99
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 1.0 50.0 1 A 1
ATOM 2 C CA . ALA A 1 1 ? 1.4 0.0 0.0 1.0 50.0 1 A 1
ATOM 3 C C . ALA A 1 1 ? 2.4 1.0 0.0 1.0 50.0 1 A 1
)";
  const Block bpBlk = cif(bpCif);
  requireThrowsContains([&] { structural(bpBlk, ctrl, args, "bp.cif"); },
                        "Basepair atom index outside input", "basepair oob still checked");

  // Duplicate coordinate annotation index must still throw.
  std::string dupAnnCif = R"(data_da
loop_
_entity.id
_entity.type
1 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
1 polypeptide(L)
loop_
_condition_coordinate_1_atom.idx0
_condition_coordinate_1_atom.val0
_condition_coordinate_1_atom.val1
_condition_coordinate_1_atom.val2
0 0.0 0.0 0.0
0 1.0 1.0 1.0
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 1.0 50.0 1 A 1
ATOM 2 C CA . ALA A 1 1 ? 1.4 0.0 0.0 1.0 50.0 1 A 1
ATOM 3 C C . ALA A 1 1 ? 2.4 1.0 0.0 1.0 50.0 1 A 1
)";
  const Block daBlk = cif(dupAnnCif);
  requireThrowsContains([&] { structural(daBlk, ctrl, args, "da.cif"); },
                        "Ambiguous atom indices", "duplicate annotation idx0");
}

std::string makeMsa(int rows, int width, double insProb, bool dots, bool crlf, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const char* AA = "ACDEFGHIKLMNPQRSTVWY-";
  const char* aa = "acdefghiklmnpqrstvwy";
  std::string out;
  out.reserve((size_t)rows * (size_t)(width + 32));
  const char* nl = crlf ? "\r\n" : "\n";
  for (int r = 0; r < rows; ++r) {
    out += ">seq_";
    out += std::to_string(r);
    out += nl;
    for (int i = 0; i < width; ++i) {
      out.push_back(AA[rng() % 21]);
      if (insProb > 0.0 && u(rng) < insProb) {
        out.push_back((dots && (rng() & 1)) ? '.' : aa[rng() % 20]);
      }
    }
    out += nl;
  }
  return out;
}

void runBench() {
  using namespace lf::input;
  const std::string msaClean = makeMsa(4096, 512, 0.0, false, false, 1);
  const std::string msaIns = makeMsa(4096, 512, 0.08, true, true, 2);
  const std::string msaLong = makeMsa(2048, 1200, 0.02, false, false, 3);
  const auto blkProt = cif(makeLargeCif(8, 250, true, false));
  const auto blkProtMask = cif(makeLargeCif(8, 250, true, true));
  const auto blkLig = cif(makeLargeChemCompCif(40));
  const lf::Json ctrl = lf::input::object();
  const lf::Args args({"--family=alphafold3"});

  auto bench = [](const char* name, int reps, uint64_t hash, auto&& fn) {
    fn();  // warmup
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
      auto t0 = Clock::now();
      fn();
      auto t1 = Clock::now();
      t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    std::printf("BENCH %-28s median=%.4f ms hash=%016llx\n",
                name, t[reps / 2], (unsigned long long)hash);
  };

  bench("validateMsa_clean_4096x512", 15, fnv1aStr(14695981039346656037ULL, msaClean),
        [&] { validateMsa(msaClean, 512, "m"); });
  bench("validateMsa_ins_4096x512", 15, fnv1aStr(14695981039346656037ULL, msaIns),
        [&] { validateMsa(msaIns, 512, "m"); });
  bench("validateMsa_long_2048x1200", 15, fnv1aStr(14695981039346656037ULL, msaLong),
        [&] { validateMsa(msaLong, 1200, "m"); });

  uint64_t hProt = hashPrepared(structural(blkProt, ctrl, args, "p.cif"));
  bench("structural_8x250", 9, hProt, [&] {
    volatile size_t sz = structural(blkProt, ctrl, args, "p.cif").job.o.size();
    (void)sz;
  });
  uint64_t hMask = hashPrepared(structural(blkProtMask, ctrl, args, "pm.cif"));
  bench("structural_8x250_mask", 9, hMask, [&] {
    volatile size_t sz = structural(blkProtMask, ctrl, args, "pm.cif").job.o.size();
    (void)sz;
  });
  uint64_t hLig = hashPrepared(structural(blkLig, ctrl, args, "l.cif"));
  bench("structural_40_chem_comp", 9, hLig, [&] {
    volatile size_t sz = structural(blkLig, ctrl, args, "l.cif").job.o.size();
    (void)sz;
  });
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    runBench();
    return 0;
  }
  testValidateMsaParity();
  testStructuralEdgeCases();
  std::printf("folding_input_perf_parity_test: ok\n");
  return 0;
}
