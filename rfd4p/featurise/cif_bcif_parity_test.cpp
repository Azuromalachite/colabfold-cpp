// Standalone bit-exact parity and safety test for fast rfd4p::cif and rfd4p::bcif parsing:
//   - Single-pass streaming cif::parseBlock vs parseBlockFromTokens(tokenize(...)) across control words,
//     quoted/multiline values, comments, altloc="first", model-1 filtering, label_* vs auth_* numbering,
//     exact-decimal safeFloat fast path, extra annotations, and truncated loops
//   - deriveChemistry residue-run / chain-run caching both with and without _chem_comp/_chem_comp_atom/_entity_poly
//   - bcif::parseBinaryBlock / bcif::decode across all ByteArray types, FixedPoint, IntervalQuantization,
//     Delta, IntegerPacking, RunLength, StringArray, masked/unmasked columns, and #143 depth/cap guards
//
// Compile & run:
//   c++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG rfd4p/featurise/cif_bcif_parity_test.cpp -o /tmp/cif_bcif_parity_test && /tmp/cif_bcif_parity_test
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bcif.h"

using namespace rfd4p;
using std::string;
using std::vector;

static void check(bool ok, const char* msg) {
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class F>
static void expectThrows(F fn, const char* msg) {
  bool threw = false;
  try { fn(); } catch (const std::runtime_error&) { threw = true; }
  check(threw, msg);
}

static void mix(uint64_t& h, uint64_t v) { h ^= v; h *= 1099511628211ULL; }
static void mixS(uint64_t& h, const string& s) { mix(h, s.size()); for (unsigned char c : s) mix(h, c); }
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
  mix(h, a.extra.size());
  for (const auto& [k, v] : a.extra) {
    mixS(h, k);
    mix(h, v.size());
    for (const auto& s : v) mixS(h, s);
  }
  return h;
}

static string mpStr(const string& s) {
  string o;
  size_t n = s.size();
  if (n < 32) o.push_back((char)(0xa0 | n));
  else if (n < 256) { o.push_back((char)0xd9); o.push_back((char)n); }
  else { o.push_back((char)0xda); o.push_back((char)(n >> 8)); o.push_back((char)n); }
  o.append(s);
  return o;
}
static string mpBin(const string& s) {
  string o;
  size_t n = s.size();
  if (n < 256) { o.push_back((char)0xc4); o.push_back((char)n); }
  else { o.push_back((char)0xc5); o.push_back((char)(n >> 8)); o.push_back((char)n); }
  o.append(s);
  return o;
}
static string mpInt(int64_t v) {
  if (v >= 0 && v < 128) return string(1, (char)v);
  if (v >= -32 && v < 0) return string(1, (char)(int8_t)v);
  string o(1, (char)0xd2);
  uint32_t u = (uint32_t)(int32_t)v;
  o.push_back((char)(u >> 24)); o.push_back((char)(u >> 16)); o.push_back((char)(u >> 8)); o.push_back((char)u);
  return o;
}
static string mpBool(bool b) { return string(1, (char)(b ? 0xc3 : 0xc2)); }
static string mpFloat64(double d) {
  uint64_t u = 0; std::memcpy(&u, &d, 8);
  string o(1, (char)0xcb);
  for (int s = 56; s >= 0; s -= 8) o.push_back((char)((u >> s) & 0xff));
  return o;
}
static string mpArr(const vector<string>& xs) {
  string o;
  size_t n = xs.size();
  if (n < 16) o.push_back((char)(0x90 | n));
  else { o.push_back((char)0xdc); o.push_back((char)(n >> 8)); o.push_back((char)n); }
  for (const auto& x : xs) o += x;
  return o;
}
static string mpMap(const vector<std::pair<string, string>>& kvs) {
  string o;
  size_t n = kvs.size();
  if (n < 16) o.push_back((char)(0x80 | n));
  else { o.push_back((char)0xde); o.push_back((char)(n >> 8)); o.push_back((char)n); }
  for (const auto& [k, v] : kvs) o += mpStr(k) + v;
  return o;
}

template <class T>
static string packLe(const vector<T>& xs) {
  string b(xs.size() * sizeof(T), '\0');
  if (!xs.empty()) std::memcpy(b.data(), xs.data(), b.size());
  return b;
}

int main() {
  // 1. Rich mmCIF exercising streaming parseBlock, safeFloat fast+fallback paths, altloc/model filters,
  //    label vs auth numbering, nucleic primes, comments, multiline values, and deriveChemistry (with & without tables).
  const string richCif =
      "DaTa_ParityTest\n"
      "# comment line\n"
      "_meta.note\n;line one\nDaTa_inside_multiline\n;\n"
      "_meta.ctrl STOP_\n"
      "LoOp_\n"
      "_entity.id\n_entity.type\n"
      "1 polymer\n2 polymer\n3 polymer\n4 non-polymer\n"
      "loop_\n"
      "_entity_poly.entity_id\n_entity_poly.type\n_entity_poly.pdbx_strand_id\n"
      "1 polypeptide(L) A\n2 polyribonucleotide B\n3 polydeoxyribonucleotide C\n"
      "loop_\n"
      "_chem_comp.id\n_chem_comp.type\n"
      "HIS 'L-PEPTIDE LINKING'\nGLY 'PEPTIDE LINKING'\nZN 'NON-POLYMER'\n"
      "loop_\n"
      "_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.pdbx_aromatic_flag\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "HIS CG Y N\nHIS ND1 Y N\nHIS OXT N Y\nGLY OXT N Y\n"
      "LoOp_\n"
      "_ATOM_SITE.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
      "_atom_site.pdbx_formal_charge\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_model_num\n"
      "_atom_site.annotation_src-component_1_atom\n"
      // Model 1 protein chain A: altloc B appears before A so 'A' must win; altloc '1' is non-letter and dropped.
      "ATOM 1 N N . HIS A 1 1 1.250 -0.0 1.25e-2 1.00 32.5 0 501 1 'LoOp_'\n"
      "ATOM 2 C CG B HIS A 1 1 2.500 3.125 -4.750 0.40 20.0 ? 501 1 X\n"
      "ATOM 3 C CG A HIS A 1 1 2.501 3.126 -4.751 0.60 21.0 ? 501 1 Y\n"
      "ATOM 4 C ND1 1 HIS A 1 1 2.999 3.000 -4.000 0.10 22.0 ? 501 1 Z\n"
      "ATOM 5 O OXT . GLY A 1 2 123456789012345.0 0.000000000000000123456 9.8765432109876543 . ? 0 502 1 W\n"
      // Model 2 (must be dropped)
      "ATOM 6 N N . HIS A 1 1 99.0 99.0 99.0 1.00 50.0 0 501 2 DROP\n"
      // RNA chain B with prime in atom name and OP3 leaving atom
      "ATOM 7 P P . A B 2 1 10.5 11.25 12.75 1.00 15.0 0 101 1 RNA1\n"
      "ATOM 8 O O5' . A B 2 1 11.5 12.25 13.75 1.00 15.0 0 101 1 RNA2\n"
      "ATOM 9 O OP3 . A B 2 1 12.5 13.25 14.75 1.00 15.0 0 101 1 RNA3\n"
      "ATOM 10 N N9 . A B 2 1 13.5 14.25 15.75 1.00 15.0 0 101 1 RNA4\n"
      // DNA chain C
      "ATOM 11 N N9 . DA C 3 1 -5.25 -6.5 -7.75 1.00 18.0 0 201 1 DNA1\n"
      "ATOM 12 O OP3 . DA C 3 1 -4.25 -5.5 -6.75 1.00 18.0 0 201 1 DNA2\n"
      // Non-polymer metal HETATM (resId must take auth_seq_id=77)
      "HETATM 13 ZN ZN . ZN D 4 . 0.0 0.0 0.0 1.00 10.0 2 77 1 MET1\n"
      // Unlisted / fallback chain E with <M> sentinel and rare element SE
      "ATOM 14 SE SE . <M> E 5 1 1.0 2.0 3.0 1.00 12.0 0 1 1 SENT\n"
      "StOp_\n"
      // Truncated loop followed directly by a tag
      "loop_\n_trunc.a\n_trunc.b\n10\n_after.tag ok\n";

  const cif::Block blkStream = cif::parseBlock(richCif);
  const cif::Block blkTok = cif::parseBlockFromTokens(cif::tokenize(richCif));
  check(blkStream == blkTok, "streaming parseBlock must match parseBlockFromTokens(tokenize(...)) exactly");
  check(blkStream.at("meta").at("ctrl") == vector<string>({"stop_"}), "unquoted control word value normalized");
  check(blkStream.at("after").at("tag") == vector<string>({"ok"}), "tag after truncated loop parsed");

  cif::AtomSite siteFull = cif::readAtomSite(blkStream);
  cif::deriveChemistry(siteFull, blkStream);
  check(siteFull.n == 11, "model 2 and non-selected altlocs filtered (14 - 3 = 11 atoms)");
  check(siteFull.resId[9] == 77 && !siteFull.isPolymer[9], "non-polymer ZN uses auth_seq_id");
  check(siteFull.atomicNumber[9] == 30 && siteFull.atomicNumber[10] == 34, "ZN=30 and SE=34");
  check(siteFull.isAromatic[1] == 1 && siteFull.isLeavingAtom[2] == 1, "HIS:CG aromatic and GLY:OXT leaving");
  check(siteFull.chainType[10] == tables::CT_POLYPEPTIDE_L, "<M> fallback chain typed polypeptide(L)");
  check(std::signbit(siteFull.y[0]), "-0.0 sign bit preserved");

  // Stripped fallback path (no chem_comp / chem_comp_atom / entity / entity_poly)
  cif::Block stripped = blkStream;
  stripped.erase("chem_comp");
  stripped.erase("chem_comp_atom");
  stripped.erase("entity");
  stripped.erase("entity_poly");
  cif::AtomSite siteStripped = cif::readAtomSite(stripped);
  cif::deriveChemistry(siteStripped, stripped);
  check(siteStripped.isAromatic[1] == 1 && siteStripped.isLeavingAtom[2] == 1, "stripped fallback aromatic/leaving");
  check(siteStripped.isLeavingAtom[5] == 1 && siteStripped.isAromatic[6] == 1, "stripped RNA OP3/N9");
  check(siteStripped.isAromatic[7] == 1 && siteStripped.isLeavingAtom[8] == 1, "stripped DNA N9/OP3");

  // 2. safeFloat exact parity vs strtod across tricky numeric strings
  for (const char* raw : {"0", "-0.0", "1.25", "-42.875", "123456789012345", "0.123456789012345",
                          "1.25e-2", "1e20", "0.000000000000000123456789", "9.876543210987654321",
                          "  -3.5", "+7.25"}) {
    const string num(raw);
    const double got = cif::safeFloat(num);
    char* ep = nullptr;
    const double ref = std::strtod(num.c_str(), &ep);
    uint64_t ug = 0, ur = 0;
    std::memcpy(&ug, &got, 8);
    std::memcpy(&ur, &ref, 8);
    check(ug == ur, ("safeFloat bit-exact vs strtod for " + num).c_str());
  }

  // 3. BinaryCIF full encoding + masking + roundtrip parity vs mmCIF + safety guards
  auto encBA = [](int type) { return mpMap({{"kind", mpStr("ByteArray")}, {"type", mpInt(type)}}); };
  auto colBytes = [&](const string& name, int type, const string& raw) {
    return mpMap({{"name", mpStr(name)}, {"data", mpMap({{"data", mpBin(raw)}, {"encoding", mpArr({encBA(type)})}})}});
  };
  auto colStr = [&](const string& name, const vector<string>& vocab, const vector<int8_t>& idxs, const string& maskRaw = "") {
    string text;
    vector<int32_t> offs{0};
    for (const auto& w : vocab) { text += w; offs.push_back((int32_t)text.size()); }
    string sa = mpMap({
      {"kind", mpStr("StringArray")},
      {"stringData", mpStr(text)},
      {"offsets", mpBin(packLe(offs))},
      {"offsetEncoding", mpArr({encBA(3)})},
      {"dataEncoding", mpArr({encBA(1)})},
    });
    vector<std::pair<string, string>> kv{
      {"name", mpStr(name)},
      {"data", mpMap({{"data", mpBin(packLe(idxs))}, {"encoding", mpArr({sa})}})}
    };
    if (!maskRaw.empty()) {
      kv.push_back({"mask", mpMap({{"data", mpBin(maskRaw)}, {"encoding", mpArr({encBA(4)})}})});
    }
    return mpMap(kv);
  };

  // Encode 4 atoms with every BinaryCIF encoding kind: ByteArray (1,2,3,4,5,6,32,33), FixedPoint, Delta,
  // IntegerPacking (signed byteCount=1 with continuation), IntervalQuantization, RunLength, StringArray, and mask.
  const string encCoord = mpArr({
    mpMap({{"kind", mpStr("FixedPoint")}, {"factor", mpInt(1000)}}),
    mpMap({{"kind", mpStr("Delta")}, {"origin", mpInt(1000)}}),
    mpMap({{"kind", mpStr("IntegerPacking")}, {"isUnsigned", mpBool(false)}, {"byteCount", mpInt(1)}}),
    encBA(1),
  });
  // Deltas: 0, +200 (127+73), -200 (-128 + -72), +50 -> coords 1.0, 1.2, 1.0, 1.05
  const vector<int8_t> packedX = {0, 127, 73, -128, -72, 50};
  const string encQuant = mpArr({
    mpMap({{"kind", mpStr("IntervalQuantization")}, {"min", mpFloat64(0.0)}, {"max", mpFloat64(10.0)}, {"numSteps", mpInt(11)}}),
    encBA(4),
  });
  const string encRL = mpArr({mpMap({{"kind", mpStr("RunLength")}}), encBA(3)});
  const vector<uint8_t> maskVals = {0, 1, 2, 0};

  const string bcifBytes = mpMap({{"dataBlocks", mpArr({mpMap({{"categories", mpArr({
    mpMap({
      {"name", mpStr("_atom_site")},
      {"columns", mpArr({
        colStr("group_PDB", {"ATOM", "HETATM"}, {0, 0, 0, 1}),
        colBytes("id", 6, packLe(vector<uint32_t>{1, 2, 3, 4})),
        colStr("type_symbol", {"N", "C", "O", "ZN"}, {0, 1, 2, 3}),
        colStr("label_atom_id", {"N", "CA", "OXT", "ZN"}, {0, 1, 2, 3}),
        colStr("label_alt_id", {"."}, {0, 0, 0, 0}, packLe(maskVals)),
        colStr("label_comp_id", {"HIS", "ZN"}, {0, 0, 0, 1}),
        colStr("label_asym_id", {"A", "B"}, {0, 0, 0, 1}),
        colBytes("label_entity_id", 5, packLe(vector<uint16_t>{1, 1, 1, 2})),
        colBytes("label_seq_id", 2, packLe(vector<int16_t>{1, 1, 1, 0})),
        colBytes("auth_seq_id", 3, packLe(vector<int32_t>{10, 10, 10, 99})),
        mpMap({{"name", mpStr("Cartn_x")}, {"data", mpMap({{"data", mpBin(packLe(packedX))}, {"encoding", encCoord}})}}),
        mpMap({{"name", mpStr("Cartn_y")}, {"data", mpMap({{"data", mpBin(packLe(vector<uint8_t>{0, 2, 5, 10}))}, {"encoding", encQuant}})}}),
        colBytes("Cartn_z", 32, packLe(vector<float>{1.5f, 2.5f, 3.5f, -4.5f})),
        colBytes("occupancy", 33, packLe(vector<double>{1.0, 1.0, 1.0, 0.5})),
        mpMap({{"name", mpStr("B_iso_or_equiv")},
               {"data", mpMap({{"data", mpBin(packLe(vector<int32_t>{25, 3, 40, 1}))}, {"encoding", encRL}})},
               {"mask", mpMap({{"data", mpBin(packLe(maskVals))}, {"encoding", mpArr({encBA(4)})}})}}),
        colBytes("pdbx_formal_charge", 1, packLe(vector<int8_t>{0, 0, -1, 2})),
        colStr("extra_neg_idx", {"ok"}, {0, -1, 0, 0}),
      })}
    })
  })}})})}});

  check(bcif::isBinaryCif(bcifBytes), "isBinaryCif detects BinaryCIF");
  const cif::Block bcifBlk = bcif::parseBinaryBlock(bcifBytes);
  cif::AtomSite bcifSite = cif::readAtomSite(bcifBlk);
  cif::deriveChemistry(bcifSite, bcifBlk);
  check(bcifSite.n == 4, "BinaryCIF parsed 4 atoms");
  check(bcifSite.x[0] == 1.0 && bcifSite.x[1] == 1.2 && bcifSite.x[2] == 1.0 && bcifSite.x[3] == 1.05, "IntegerPacking+Delta+FixedPoint");
  check(bcifSite.y[0] == 0.0 && bcifSite.y[1] == 2.0 && bcifSite.y[2] == 5.0 && bcifSite.y[3] == 10.0, "IntervalQuantization");
  check(bcifSite.z[3] == -4.5 && bcifSite.occupancy[3] == 0.5, "ByteArray float32/float64");
  check(bcifSite.bFactor[0] == 25.0 && std::isnan(bcifSite.bFactor[1]) && std::isnan(bcifSite.bFactor[2]) && bcifSite.bFactor[3] == 40.0, "RunLength + mask");
  check(bcifSite.extra.at("extra_neg_idx")[1].empty(), "StringArray negative index yields empty string");

  // 4. Verify safety guards remain enforced
  expectThrows([] {
    string deep(1024, (char)0x91);
    deep.push_back((char)0xc0);
    (void)bcif::parseBinaryBlock(deep);
  }, "Unpacker DepthGuard rejects >128 nesting");
  expectThrows([] { (void)cif::parseBlock("loop_\n_a.x\n_A.X\n1 2\n"); }, "duplicate CIF field rejected");

  const uint64_t hBlock = hashBlock(blkStream);
  const uint64_t hFull = hashSite(siteFull);
  const uint64_t hStrip = hashSite(siteStripped);
  const uint64_t hBcifBlk = hashBlock(bcifBlk);
  const uint64_t hBcifSite = hashSite(bcifSite);
  check(hBlock == 0x586e0140761c40fbULL, "CIF block hash matches unmodified b3028404 baseline");
  check(hFull == 0x17224d4487f9e82fULL, "CIF full AtomSite+chemistry hash matches unmodified b3028404 baseline");
  check(hStrip == 0x17224d4487f9e82fULL, "CIF stripped fallback hash matches unmodified b3028404 baseline");
  check(hBcifBlk == 0x38efc0c0fa66d988ULL, "BCIF block hash matches unmodified b3028404 baseline");
  check(hBcifSite == 0x1bdc49d0efd9fd62ULL, "BCIF AtomSite+chemistry hash matches unmodified b3028404 baseline");
  printf("PASS: cif_bcif_parity_test (bit-exact vs b3028404)\n");
  return 0;
}
