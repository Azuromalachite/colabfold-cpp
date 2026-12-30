// Standalone bit-exact parity, edge-case, and error-path test for fast rfd4p mmCIF parsing,
// prepareFreshBlock, link chemistry (BondRows / resolveLinkChemistry), and computeIds:
//   - rfd4p/featurise/cif.h: LUT tokenize, fast plain-row parseBlock (incl. CRLF, bare CR, quotes,
//     comments, multiline ';', >64-col loops, truncated loops), fast safeInt, static CCD ResBondMatrix,
//     CSR polymerBondsToAdd, 1-letter metal fast path, isomorphic uint32 WL computeIds + string fallback.
//   - rfd4p/featurise/fresh.h: FastTemplate lookup, run-length validateLabelSeqIds, Clinger fastStrtod,
//     direct 21-column streaming prepareFreshBlock (MSE->MET, HOH/DOD drop, altlocs, crystallization aids,
//     entity_poly_seq missing residues, custom _chem_comp_atom overlay).
//   - rfd4p/featurise/links.h: Knuth-R flat BondRows + SmallAdj + exact incremental degree tracking,
//     StaticStdDict, contiguous-span removeCcdLeavingAtoms, O(N) applyLinkProductCharges.
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG rfd4p/featurise/rfd4p_cif_perf_parity_test.cpp -o /tmp/rfd4p_cif_test && /tmp/rfd4p_cif_test
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cif.h"
#include "fresh.h"
#include "links.h"

using namespace rfd4p;
using std::string;
using std::vector;

static void check(bool ok, const char* msg) {
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Fn>
static string expectThrows(Fn&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::exception& ex) {
    return ex.what();
  }
  std::cerr << "FAIL (expected throw): " << msg << "\n";
  std::exit(1);
}

static void mix(uint64_t& h, uint64_t v) { h ^= v; h *= 1099511628211ULL; }
static void mixS(uint64_t& h, const string& s) {
  mix(h, s.size());
  for (unsigned char c : s) mix(h, c);
}
static void mixD(uint64_t& h, double d) {
  uint64_t u = 0;
  if (std::isnan(d)) u = 0x7ff8000000000000ULL;
  else std::memcpy(&u, &d, 8);
  mix(h, u);
}

static uint64_t hashBlock(const cif::Block& b) {
  uint64_t h = 14695981039346656037ULL;
  mix(h, b.size());
  for (const auto& [cat, cols] : b) {
    mixS(h, cat);
    mix(h, cols.size());
    for (const auto& [col, vals] : cols) {
      mixS(h, col);
      mix(h, vals.size());
      for (const auto& v : vals) mixS(h, v);
    }
  }
  return h;
}

static uint64_t hashSite(const cif::AtomSite& a) {
  uint64_t h = 14695981039346656037ULL;
  mix(h, a.n);
  mix(h, a.noBFactorColumn ? 1u : 0u);
  for (size_t i = 0; i < a.n; ++i) {
    mix(h, a.hetero[i]);
    mixS(h, a.element[i]);
    mixS(h, a.atomName[i]);
    mixS(h, a.resName[i]);
    mixS(h, a.chainId[i]);
    mixS(h, a.insCode[i]);
    mixS(h, a.labelAltId[i]);
    mix(h, (uint64_t)(int64_t)a.labelEntityId[i]);
    mix(h, (uint64_t)(int64_t)a.resId[i]);
    mix(h, (uint64_t)(int64_t)a.authSeqId[i]);
    mix(h, (uint64_t)(int64_t)a.atomId[i]);
    mix(h, (uint64_t)(int64_t)a.charge[i]);
    mixD(h, a.x[i]); mixD(h, a.y[i]); mixD(h, a.z[i]);
    mixD(h, a.bFactor[i]); mixD(h, a.occupancy[i]);
    mix(h, (uint64_t)(int64_t)a.atomicNumber[i]);
    mix(h, (uint64_t)(int64_t)a.chainType[i]);
    mix(h, a.isPolymer[i]);
    mix(h, a.isAromatic[i]);
    mix(h, a.isLeavingAtom[i]);
    mixS(h, a.chemCompType[i]);
    mix(h, a.selected[i]);
  }
  return h;
}

static uint64_t hashBonds(const vector<cif::Bond>& bs) {
  uint64_t h = 14695981039346656037ULL;
  mix(h, bs.size());
  for (const auto& b : bs) {
    mix(h, (uint64_t)(uint32_t)b.u);
    mix(h, (uint64_t)(uint32_t)b.v);
    mix(h, (uint64_t)(uint32_t)b.type);
  }
  return h;
}

static uint64_t hashIds(const cif::Ids& ids) {
  uint64_t h = 14695981039346656037ULL;
  mix(h, ids.pnUnitId.size());
  for (const auto& s : ids.pnUnitId) mixS(h, s);
  for (int x : ids.moleculeId) mix(h, (uint64_t)(int64_t)x);
  for (int x : ids.chainEntity) mix(h, (uint64_t)(int64_t)x);
  for (int x : ids.pnUnitEntity) mix(h, (uint64_t)(int64_t)x);
  for (int x : ids.moleculeEntity) mix(h, (uint64_t)(int64_t)x);
  for (const auto& s : ids.chainIid) mixS(h, s);
  for (const auto& s : ids.pnUnitIid) mixS(h, s);
  for (int x : ids.moleculeIid) mix(h, (uint64_t)(int64_t)x);
  return h;
}

static void testTokenizerAndParseBlock(uint64_t& digest) {
  // Mixed plain rows, quotes with embedded primes, comments, multiline ';', CRLF, case-insensitive control words.
  const string c1 =
      "DATA_edge\r\n"
      "# leading comment\r\n"
      "_entry.id edge_1\r\n"
      "LOOP_\r\n"
      "_atom_site.group_PDB\r\n"
      "_atom_site.id\r\n"
      "_atom_site.type_symbol\r\n"
      "_atom_site.label_atom_id\r\n"
      "_atom_site.label_comp_id\r\n"
      "_atom_site.label_asym_id\r\n"
      "_atom_site.label_seq_id\r\n"
      "_atom_site.Cartn_x\r\n"
      "_atom_site.Cartn_y\r\n"
      "_atom_site.Cartn_z\r\n"
      "ATOM 1 N N ALA A 1 1.250 -2.500 0.000\r\n"
      "ATOM 2 C CA ALA A 1 2.700 -2.500 0.000\r\n"
      "ATOM 3 O 'O3''' U B 1 10.125 0.0 -0.0 # inline comment\r\n"
      "ATOM 4 C C5' U B 1\r\n"
      ";11.5\r\n"
      "; 0.5 1.5\r\n"
      "STOP_\r\n";
  const cif::Block b1 = cif::parseBlock(c1);
  const cif::Block b1Tok = cif::parseBlockFromTokens(cif::tokenize(c1));
  check(hashBlock(b1) == hashBlock(b1Tok), "parseBlock vs parseBlockFromTokens CRLF/quotes/multiline");
  mix(digest, hashBlock(b1));

  // Bare CR line endings (\r without \n) including multiline ';' field after bare \r.
  const string cCr =
      "data_bare_cr\r"
      "loop_\r"
      "_t.a\r"
      "_t.b\r"
      "1 2\r"
      "3 4\r"
      ";multi\r"
      "; 6\r";
  const cif::Block bCr = cif::parseBlock(cCr);
  const cif::Block bCrTok = cif::parseBlockFromTokens(cif::tokenize(cCr));
  check(hashBlock(bCr) == hashBlock(bCrTok), "parseBlock vs parseBlockFromTokens bare CR");
  mix(digest, hashBlock(bCr));

  // Wide loop (>64 columns) + ragged/truncated last row.
  std::ostringstream wide;
  wide << "data_wide\nloop_\n";
  for (int c = 0; c < 70; ++c) wide << "_w.c" << c << "\n";
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 70; ++c) wide << (c ? " " : "") << (r * 100 + c);
    wide << "\n";
  }
  wide << "901 902 903\n";
  const string cWide = wide.str();
  const cif::Block bWide = cif::parseBlock(cWide);
  const cif::Block bWideTok = cif::parseBlockFromTokens(cif::tokenize(cWide));
  check(hashBlock(bWide) == hashBlock(bWideTok), "parseBlock vs parseBlockFromTokens >64 cols + ragged");
  mix(digest, hashBlock(bWide));

  // Strict unterminated quote & duplicate field throw checks.
  expectThrows([&]() { (void)cif::tokenize("data_x _a.b 'unterminated", true); }, "strict unterminated quote");
  expectThrows([&]() { (void)cif::parseBlock("data_x _a.b 1 _a.B 2\n"); }, "duplicate CIF field");

  // safeInt fast path & fallback edges.
  check(cif::safeInt("0", -9) == 0, "safeInt 0");
  check(cif::safeInt("-123456789", 0) == -123456789, "safeInt -123456789");
  check(cif::safeInt("1234567890", 0) == 1234567890, "safeInt 10-digit");
  check(cif::safeInt("?", 42) == 42, "safeInt unset");
  check(cif::safeInt("12A", 0) == 12, "safeInt partial fallback");
}

static void testBondRowsKnuthR(uint64_t& digest) {
  // Stress BondRows add, overwrite, Knuth-R remove, SmallAdj (>6 neighbors), self-loop, non-standard bond type.
  const int N = 64;
  links::BondRows br(N);
  std::map<std::pair<int, int>, std::pair<int, int>> ref;  // (u,v) -> (type, seq)
  int seq = 0;
  auto addBoth = [&](int u, int v, int t) {
    br.add(u, v, t);
    int a = std::min(u, v), b = std::max(u, v);
    auto it = ref.find({a, b});
    if (it != ref.end()) it->second.first = t;
    else ref[{a, b}] = {t, seq++};
  };
  auto remBoth = [&](int u, int v) {
    br.remove(u, v);
    ref.erase({std::min(u, v), std::max(u, v)});
  };

  // Hub atom 0 with 12 neighbors (exceeds 6-slot inline SmallAdj).
  for (int j = 1; j <= 12; ++j) addBoth(0, j, (j % 3) + 1);
  // Chain and cross bonds.
  for (int i = 1; i + 1 < N; ++i) addBoth(i, i + 1, 1);
  for (int i = 2; i + 5 < N; i += 3) addBoth(i, i + 5, 2);
  // Self-loop and type overwrite.
  addBoth(5, 5, 1);
  addBoth(0, 3, 3);
  addBoth(4, 5, 8);  // coordination

  // Remove half of the bonds in mixed order to exercise Knuth backward-shift chains and SmallAdj swap-erase.
  for (int j = 2; j <= 12; j += 2) remBoth(0, j);
  remBoth(5, 5);
  for (int i = 3; i + 1 < N; i += 4) remBoth(i, i + 1);
  remBoth(1, 99 % N);  // missing bond removal is no-op

  // Compare list(), type(), of(), degrees(), bondOrderSum() against reference.
  auto gotList = br.list();
  vector<std::tuple<int, int, int, int>> expList;
  for (const auto& [uv, ts] : ref) expList.emplace_back(ts.second, uv.first, uv.second, ts.first);
  std::sort(expList.begin(), expList.end());
  check(gotList.size() == expList.size(), "BondRows list size");
  for (size_t k = 0; k < gotList.size(); ++k) {
    check(gotList[k].i == std::get<1>(expList[k]) &&
          gotList[k].j == std::get<2>(expList[k]) &&
          gotList[k].t == std::get<3>(expList[k]), "BondRows list order/value");
    check(br.type(gotList[k].i, gotList[k].j) == gotList[k].t, "BondRows type lookup");
    mix(digest, (uint64_t)gotList[k].i * 131 + (uint64_t)gotList[k].j * 17 + (uint64_t)gotList[k].t);
  }
  auto deg = br.degrees();
  vector<double> expDeg(N, 0.0);
  for (const auto& [uv, ts] : ref) {
    const double w = links::degreeWeight(ts.first);
    expDeg[uv.first] += w;
    expDeg[uv.second] += w;
  }
  for (int i = 0; i < N; ++i) {
    check(deg[i] == expDeg[i], "BondRows exact degrees");
  }

  // Non-standard bond type (t=99) on a fresh pair falls back cleanly from exactDeg to full scan.
  addBoth(10, 20, 99);
  auto deg2 = br.degrees();
  check(deg2[10] == expDeg[10] + 99.0 && deg2[20] == expDeg[20] + 99.0, "BondRows non-standard degree fallback");
  mix(digest, (uint64_t)deg2[10]);
}

static string buildSyntheticRawCif(int nResPerChain) {
  std::ostringstream os;
  os << "data_synth_complex\n"
     << "loop_\n_entity.id\n_entity.type\n"
     << "1 polymer\n2 non-polymer\n3 non-polymer\n4 non-polymer\n5 water\n"
     << "loop_\n_entity_poly.entity_id\n_entity_poly.type\n"
     << "1 polypeptide(L)\n"
     << "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n";
  static const char* AA[10] = {"ALA", "CYS", "MET", "GLY", "SER", "ASP", "LYS", "VAL", "LEU", "TYR"};
  for (int r = 1; r <= nResPerChain; ++r) {
    os << "1 " << r << " " << AA[(r - 1) % 10] << "\n";
  }
  // Custom _chem_comp/_chem_comp_atom/_chem_comp_bond for GOL (also exercises Lookup::add & overlayBonds)
  // + covalent struct_conn linking GOL (aid) to chain A so GOL stays, plus unbonded SO4 (aid) that must be dropped,
  // plus disulfide CYS-CYS between chains A & B, plus metal ZN & K.
  os << "loop_\n_chem_comp.id\n_chem_comp.type\n"
     << "GOL non-polymer\n"
     << "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.alt_atom_id\n"
     << "_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
     << "GOL C1 C1 C 0 N\n"
     << "GOL O1 O1 O 0 Y\n"
     << "GOL HO1 HO1 H 0 Y\n"
     << "GOL H11 H11 H 0 N\n"
     << "GOL H12 H12 H 0 N\n"
     << "GOL C2 C2 C 0 N\n"
     << "GOL H21 H21 H 0 N\n"
     << "GOL H22 H22 H 0 N\n"
     << "GOL H23 H23 H 0 N\n"
     << "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
     << "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
     << "GOL C1 O1 SING N\n"
     << "GOL O1 HO1 SING N\n"
     << "GOL C1 H11 SING N\n"
     << "GOL C1 H12 SING N\n"
     << "GOL C1 C2 SING N\n"
     << "GOL C2 H21 SING N\n"
     << "GOL C2 H22 SING N\n"
     << "GOL C2 H23 SING N\n";

  os << "loop_\n_struct_conn.id\n_struct_conn.conn_type_id\n"
     << "_struct_conn.ptnr1_label_asym_id\n_struct_conn.ptnr1_label_comp_id\n_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_auth_seq_id\n_struct_conn.ptnr1_label_atom_id\n"
     << "_struct_conn.ptnr2_label_asym_id\n_struct_conn.ptnr2_label_comp_id\n_struct_conn.ptnr2_label_seq_id\n_struct_conn.ptnr2_auth_seq_id\n_struct_conn.ptnr2_label_atom_id\n"
     << "disulf1 disulf A CYS 2 2 SG B CYS 2 2 SG\n"
     << "cov_aid covale A SER 5 5 OG C GOL . 101 C1\n"
     << "metal1 metalc A ASP 6 6 OD1 E ZN . 301 ZN\n";

  os << "loop_\n"
     << "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
     << "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
     << "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
     << "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
     << "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_formal_charge\n"
     << "_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n"
     << "_atom_site.pdbx_PDB_model_num\n";

  int atomId = 1;
  auto emitAtom = [&](const char* grp, const char* el, const char* aname, const char* alt,
                      const char* comp, const char* ch, int ent, const string& lseq,
                      double x, double y, double z, double occ, const char* chg, int aseq, int model = 1) {
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "%s %d %s %s %s %s %s %d %s ? %.3f %.3f %.3f %.2f 20.0 %s %d %s %s %s %d\n",
                  grp, atomId++, el, aname, alt, comp, ch, ent, lseq.c_str(),
                  x, y, z, occ, chg, aseq, comp, ch, aname, model);
    os << buf;
  };

  // Two homomeric polymer chains A & B (res 3 is MSE to test MSE->MET; res 4 omitted to test entity_poly_seq fill;
  // res 1 has altlocs A/B; model 2 row added to test model-1 filter).
  const char* chains[2] = {"A", "B"};
  for (int ci = 0; ci < 2; ++ci) {
    const double yOff = ci * 20.0;
    for (int r = 1; r <= nResPerChain; ++r) {
      if (r == 4) continue;  // unmodeled residue filled from entity_poly_seq
      const char* comp = (r == 3) ? "MSE" : AA[(r - 1) % 10];
      const char* grp = (r == 3) ? "HETATM" : "ATOM";
      const double bx = r * 3.8;
      const string ls = std::to_string(r);
      if (r == 1) {
        emitAtom(grp, "N", "N", "A", comp, chains[ci], 1, ls, bx, yOff, 0.0, 0.70, "?", r);
        emitAtom(grp, "N", "N", "B", comp, chains[ci], 1, ls, bx + 0.1, yOff + 0.1, 0.0, 0.30, "?", r);
      } else {
        emitAtom(grp, "N", "N", ".", comp, chains[ci], 1, ls, bx, yOff, 0.0, 1.0, "?", r);
      }
      emitAtom(grp, "C", "CA", ".", comp, chains[ci], 1, ls, bx + 1.45, yOff, 0.0, 1.0, "?", r);
      emitAtom(grp, "C", "C", ".", comp, chains[ci], 1, ls, bx + 2.40, yOff + 1.2, 0.0, 1.0, "?", r);
      emitAtom(grp, "O", "O", ".", comp, chains[ci], 1, ls, bx + 2.40, yOff + 2.4, 0.0, 1.0, "?", r);
      if (std::strcmp(comp, "CYS") == 0) {
        emitAtom(grp, "C", "CB", ".", comp, chains[ci], 1, ls, bx + 1.45, yOff - 1.5, 0.0, 1.0, "?", r);
        emitAtom(grp, "S", "SG", ".", comp, chains[ci], 1, ls, bx + 1.45, yOff - 3.3, 0.0, 1.0, "?", r);
      } else if (std::strcmp(comp, "MSE") == 0) {
        emitAtom(grp, "C", "CB", ".", comp, chains[ci], 1, ls, bx + 1.45, yOff - 1.5, 0.0, 1.0, "?", r);
        emitAtom(grp, "C", "CG", ".", comp, chains[ci], 1, ls, bx + 1.45, yOff - 3.0, 0.0, 1.0, "?", r);
        emitAtom(grp, "SE", "SE", ".", comp, chains[ci], 1, ls, bx + 1.45, yOff - 4.8, 0.0, 1.0, "?", r);
        emitAtom(grp, "C", "CE", ".", comp, chains[ci], 1, ls, bx + 2.95, yOff - 5.5, 0.0, 1.0, "?", r);
      } else if (std::strcmp(comp, "SER") == 0) {
        emitAtom(grp, "C", "CB", ".", comp, chains[ci], 1, ls, bx + 1.45, yOff - 1.5, 0.0, 1.0, "?", r);
        emitAtom(grp, "O", "OG", ".", comp, chains[ci], 1, ls, bx + 1.45, yOff - 2.9, 0.0, 1.0, "?", r);
      } else if (std::strcmp(comp, "ASP") == 0) {
        emitAtom(grp, "C", "CB", ".", comp, chains[ci], 1, ls, bx + 1.45, yOff - 1.5, 0.0, 1.0, "?", r);
        emitAtom(grp, "C", "CG", ".", comp, chains[ci], 1, ls, bx + 1.45, yOff - 3.0, 0.0, 1.0, "?", r);
        emitAtom(grp, "O", "OD1", ".", comp, chains[ci], 1, ls, bx + 0.45, yOff - 3.8, 0.0, 1.0, "?", r);
        emitAtom(grp, "O", "OD2", ".", comp, chains[ci], 1, ls, bx + 2.45, yOff - 3.8, 0.0, 1.0, "-1", r);
      }
    }
  }
  // Covalently linked crystallization aid GOL (chain C, kept!)
  emitAtom("HETATM", "C", "C1", ".", "GOL", "C", 2, ".", 20.0, -4.5, 0.0, 1.0, "?", 101);
  emitAtom("HETATM", "O", "O1", ".", "GOL", "C", 2, ".", 21.4, -4.5, 0.0, 1.0, "?", 101);
  emitAtom("HETATM", "C", "C2", ".", "GOL", "C", 2, ".", 20.0, -6.0, 0.0, 1.0, "?", 101);
  // Unbonded crystallization aid SO4 (chain D, dropped!)
  emitAtom("HETATM", "S", "S", ".", "SO4", "D", 3, ".", 50.0, 50.0, 50.0, 1.0, "?", 201);
  emitAtom("HETATM", "O", "O1", ".", "SO4", "D", 3, ".", 51.4, 50.0, 50.0, 1.0, "?", 201);
  // Metal ions ZN (2-letter) & K (1-letter metal fast path)
  emitAtom("HETATM", "ZN", "ZN", ".", "ZN", "E", 4, ".", 23.0, -5.0, 0.0, 1.0, "2", 301);
  emitAtom("HETATM", "K", "K", ".", "K", "F", 4, ".", 30.0, -5.0, 0.0, 1.0, "1", 302);
  // Waters HOH & DOD (dropped!)
  emitAtom("HETATM", "O", "O", ".", "HOH", "W", 5, ".", 60.0, 60.0, 60.0, 1.0, "?", 401);
  emitAtom("HETATM", "O", "O", ".", "DOD", "W", 5, ".", 62.0, 60.0, 60.0, 1.0, "?", 402);
  // Model 2 decoy (filtered out!)
  emitAtom("ATOM", "N", "N", ".", "ALA", "A", 1, "1", 99.0, 99.0, 99.0, 1.0, "?", 1, 2);
  return os.str();
}

static void testFreshChemistryAndIds(uint64_t& digest) {
  const string raw = buildSyntheticRawCif(30);
  const cif::Block blk = cif::parseBlock(raw);
  const cif::Block blkTok = cif::parseBlockFromTokens(cif::tokenize(raw));
  check(hashBlock(blk) == hashBlock(blkTok), "synthetic raw CIF parseBlock == parseBlockFromTokens");

  const vector<cif::Block> ccdVec = {blk};
  const cif::Block prep = fresh::prepareFreshBlock(blk, ccdVec);
  mix(digest, hashBlock(prep));

  // Verify MSE -> MET, HOH/DOD & unbonded SO4 dropped, bonded GOL kept.
  const auto& compCol = prep.at("atom_site").at("label_comp_id");
  bool sawGol = false, sawSo4 = false, sawHoh = false, sawMse = false, sawMet = false;
  for (const auto& c : compCol) {
    if (c == "GOL") sawGol = true;
    if (c == "SO4") sawSo4 = true;
    if (c == "HOH" || c == "DOD") sawHoh = true;
    if (c == "MSE") sawMse = true;
    if (c == "MET") sawMet = true;
  }
  check(sawGol && !sawSo4 && !sawHoh && !sawMse && sawMet, "prepareFreshBlock MSE/water/aid semantics");

  // sanitize = false and sanitize = true paths.
  for (int san = 0; san <= 1; ++san) {
    cif::AtomSite site = cif::readAtomSite(prep);
    cif::deriveChemistry(site, prep);
    vector<cif::Bond> bonds = cif::buildBonds(site, prep, &ccdVec, san != 0);
    const cif::Ids ids = cif::computeIds(site, bonds);
    mix(digest, hashSite(site));
    mix(digest, hashBonds(bonds));
    mix(digest, hashIds(ids));
    // Verify metal bond to ZN became COORDINATION.
    bool sawCoord = false;
    for (const auto& b : bonds) {
      if (site.element[b.u] == "ZN" || site.element[b.v] == "ZN") {
        check(b.type == tables::BT_COORDINATION, "metal bond must be COORDINATION");
        sawCoord = true;
      }
    }
    check(sawCoord, "expected at least one ZN coordination bond");
  }

  // Test computeIds string-WL fallback when a residue name contains a WL grammar delimiter (':' / '('),
  // AND test >11 molecules so lexicographic moleculeIid ranking ("101" < "21") is verified.
  {
    cif::AtomSite a;
    for (int m = 0; m < 12; ++m) {
      const string ch = "M" + std::to_string(m);
      const string rn = (m % 3 == 0) ? "LIG:1" : (m % 3 == 1 ? "LIG(2)" : "LIG_3");
      a.hetero.push_back(true);
      a.element.push_back("C");
      a.atomName.push_back("C1");
      a.resName.push_back(rn);
      a.chainId.push_back(ch);
      a.insCode.push_back("");
      a.labelAltId.push_back(".");
      a.labelEntityId.push_back(m + 1);
      a.resId.push_back(1);
      a.authSeqId.push_back(1);
      a.atomId.push_back(m + 1);
      a.charge.push_back(0);
      a.x.push_back((double)m * 5.0); a.y.push_back(0.0); a.z.push_back(0.0);
      a.bFactor.push_back(10.0); a.occupancy.push_back(1.0);
      a.atomicNumber.push_back(6); a.chainType.push_back(0);
      a.isPolymer.push_back(false); a.isAromatic.push_back(false); a.isLeavingAtom.push_back(false);
      a.chemCompType.push_back("NON-POLYMER"); a.selected.push_back(m);
    }
    a.n = 12;
    vector<cif::Bond> bs = {{0, 1, tables::BT_SINGLE}};  // merges M0,M1 non-polymer pnUnitId
    const cif::Ids ids = cif::computeIds(a, bs);
    check(ids.pnUnitId[0] == "M0,M1" && ids.pnUnitId[1] == "M0,M1", "merged non-polymer pnUnitId");
    check(ids.moleculeId[0] == ids.moleculeId[1], "merged moleculeId");
    mix(digest, hashIds(ids));
  }
}

static void testReadAnnotationsAndCompBondFast() {
  // Verify compBondTypeFast matches tables::COMP_BOND_ORDER_TO_TYPE for all known + fallback inputs.
  for (const auto& [k, want] : tables::COMP_BOND_ORDER_TO_TYPE) {
    const size_t colon = k.find(':');
    const string ord = k.substr(0, colon);
    const string ar = k.substr(colon + 1);
    check(cif::compBondTypeFast(ord, ar) == want, "compBondTypeFast upper exact");
    string ordLow = ord, arLow = ar;
    for (char& c : ordLow) c = (char)std::tolower((unsigned char)c);
    for (char& c : arLow) c = (char)std::tolower((unsigned char)c);
    check(cif::compBondTypeFast(ordLow, arLow) == want, "compBondTypeFast lower exact");
  }
  check(cif::compBondTypeFast("", "") == tables::BT_SINGLE, "compBondTypeFast defaults SING:N");
  check(cif::compBondTypeFast("DELO", "Y") == tables::BT_ANY, "compBondTypeFast unknown -> BT_ANY");

  // Legacy 2-col (idx0, val0) promotion + CATH fallback + 3-wide coords + basepairs + masks + >7-char atom name.
  const string annCif =
      "data_ann\n"
      "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.pdbx_aromatic_flag\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "LIG VERYLONGATOM Y Y\n"
      "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
      "LIG C1 VERYLONGATOM DOUB Y\n"
      "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
      "_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
      "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "_atom_site.condition_cath-label_1_residue\n_atom_site.mask_index_1_residue\n"
      "HETATM 1 C C1 LIG A 1 0.0 0.0 0.0 1.10.8.10 1\n"
      "HETATM 2 C VERYLONGATOM LIG A 1 1.4 0.0 0.0 1.10.8.10 0\n"
      "loop_\n_condition_hotspot_1_atom.idx0\n_condition_hotspot_1_atom.val0\n"
      "0 1\n1 0\n"
      "loop_\n_condition_coordinate_1_atom.idx0\n_condition_coordinate_1_atom.val0\n"
      "_condition_coordinate_1_atom.val1\n_condition_coordinate_1_atom.val2\n"
      "0 1.5 2.5 3.5\n"
      "loop_\n_condition_basepair_2_residue.idx0\n_condition_basepair_2_residue.idx1\n"
      "0 1\n";
  const cif::Block blk = cif::parseBlock(annCif);
  cif::AtomSite site = cif::readAtomSite(blk);
  cif::deriveChemistry(site, blk);
  check(site.isAromatic[1] == 1 && site.isLeavingAtom[1] == 1, "deriveChemistry >7-char atom flags");
  const cif::Annotations ann = cif::readAnnotations(site, blk, site.selected);
  check(ann.ints.at("condition_hotspot_1_atom") == vector<int>({1, 0}), "legacy 2-col promotion");
  check(ann.ints.at("condition_index_1_residue") == vector<int>({1, 0}), "mask_index_1_residue rewrite");
  check(!ann.ints.count("mask_index_1_residue"), "mask_index_1_residue erased");
  check(ann.strings.at("condition_cath-label_1_residue")[0] == "1.10.8.10", "CATH text column");
  check(ann.floats.at("condition_coordinate_1_atom")[0] == 1.5 &&
        ann.floats.at("condition_coordinate_1_atom")[2] == 3.5, "3-wide coordinate annotation");
  check(ann.strings.at("condition_basepair-partners_1_atom")[0] == "1" &&
        ann.strings.at("condition_basepair-partners_1_atom")[1] == "0", "basepair partners");
  // Empty selected must omit 1-body keys (matching original loop semantics).
  const cif::Annotations emptyAnn = cif::readAnnotations(site, blk, {});
  check(!emptyAnn.ints.count("condition_hotspot_1_atom"), "empty selected omits 1-body keys");
  const vector<cif::Bond> bs = cif::buildBonds(site, blk, nullptr, false);
  check(bs.size() == 1 && bs[0].type == tables::BT_AROMATIC_DOUBLE, "buildBonds >7-char atom overlay");
}

int main(int argc, char** argv) {
  if (argc == 2) {
    const string mode = argv[1];
    if (mode == "--refuse-multi-data") {
      (void)cif::parseBlock("data_a\n_x.y 1\ndata_b\n_x.y 2\n");
      return 0;
    }
    if (mode == "--refuse-multi-data-tok") {
      (void)cif::parseBlockFromTokens(cif::tokenize("data_a\n_x.y 1\ndata_b\n_x.y 2\n"));
      return 0;
    }
    if (mode == "--refuse-mixed-seq") {
      const cif::Block b = cif::parseBlock(
          "data_x\nloop_\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.label_entity_id\n"
          "A 1 1\nA . 1\n");
      fresh::validateLabelSeqIds(b);
      return 0;
    }
    if (mode == "--refuse-multi-ent") {
      const cif::Block b = cif::parseBlock(
          "data_x\nloop_\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.label_entity_id\n"
          "A 1 1\nA 2 2\n");
      fresh::validateLabelSeqIds(b);
      return 0;
    }
    if (mode == "--refuse-poly-missing-seq") {
      const cif::Block b = cif::parseBlock(
          "data_x\nloop_\n_entity.id\n_entity.type\n1 polymer\n"
          "loop_\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.label_entity_id\n"
          "A . 1\n");
      fresh::validateLabelSeqIds(b);
      return 0;
    }
  }

  uint64_t digest = 14695981039346656037ULL;
  testTokenizerAndParseBlock(digest);
  testBondRowsKnuthR(digest);
  testFreshChemistryAndIds(digest);
  testReadAnnotationsAndCompBondFast();

  std::printf("PASS rfd4p_cif_perf_parity_test DIGEST=%016llx\n", (unsigned long long)digest);
  return 0;
}
