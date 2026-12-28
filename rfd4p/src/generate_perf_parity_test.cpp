// Standalone bit-exact / byte-exact parity, edge-case fuzz, and optional ABBA benchmark
// for rfd4p/src/generate.cuh (inferElement, buildRecords, jsToFixed, cifCoord, toCif, toPdb).
//
// Compile & run:
//   g++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Werror -D_USE_MATH_DEFINES rfd4p/src/generate_perf_parity_test.cpp -o generate_test && ./generate_test
// Optional ABBA benchmark:
//   ./generate_test --bench
#include "generate.cuh"
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void checkEqStr(const std::string& got, const std::string& ref, const char* what) {
  if (got.size() != ref.size() || (got.size() && std::memcmp(got.data(), ref.data(), got.size()) != 0)) {
    std::fprintf(stderr, "FAIL [%s]: len got=%zu ref=%zu\n", what, got.size(), ref.size());
    size_t pos = 0;
    while (pos < got.size() && pos < ref.size() && got[pos] == ref[pos]) ++pos;
    std::fprintf(stderr, "  first diff at byte %zu:\n  got: \"%.80s\"\n  ref: \"%.80s\"\n",
                 pos, got.c_str() + (pos > 20 ? pos - 20 : 0), ref.c_str() + (pos > 20 ? pos - 20 : 0));
    std::exit(1);
  }
}

// ---- Verbatim upstream reference implementations (pre-optimization) ----

std::string refInferElement(const std::string& atomName, const std::string& resName = "") {
  auto upper = [](std::string v) {
    while (!v.empty() && isspace((unsigned char)v.front())) v.erase(v.begin());
    while (!v.empty() && isspace((unsigned char)v.back())) v.pop_back();
    for (char& c : v) c = (char)toupper((unsigned char)c);
    return v;
  };
  const std::string clean = upper(atomName), res = upper(resName);
  if (clean.empty() || clean == "X") return "C";
  if (clean == res && rfd4p::tables::INFER_ELEMENTS.count(clean)) return clean;
  size_t k = 0;
  while (k < clean.size() && isdigit((unsigned char)clean[k])) ++k;
  const std::string stripped = clean.substr(k);
  auto starts = [&](const char* p) { return stripped.compare(0, strlen(p), p) == 0; };
  if (starts("SE") && (res == "SEC" || res == "MSE" || res == "SEB")) return "SE";
  if (starts("CL")) return "CL";
  if (starts("BR")) return "BR";
  if (starts("AS") && (res == "CAS" || res == "CAF")) return "AS";
  if (!stripped.empty() && rfd4p::tables::INFER_ELEMENTS.count(stripped.substr(0, 1))) return stripped.substr(0, 1);
  return "C";
}

std::string refJsToFixed(double x, int digits) {
  if (!std::isfinite(x)) return x != x ? "NaN" : (x > 0 ? "Infinity" : "-Infinity");
  char buf[512];
  std::snprintf(buf, sizeof buf, "%.60f", std::fabs(x));
  std::string s = buf;
  const size_t dot = s.find('.');
  std::string intPart = s.substr(0, dot), frac = s.substr(dot + 1);
  const bool up = frac.size() > (size_t)digits && frac[digits] >= '5';
  std::string kept = intPart + frac.substr(0, digits);
  if (up) {
    int k = (int)kept.size() - 1;
    while (k >= 0 && kept[k] == '9') kept[k--] = '0';
    if (k < 0) kept.insert(kept.begin(), '1');
    else ++kept[k];
  }
  const std::string ip = kept.substr(0, kept.size() - digits), fp = kept.substr(kept.size() - digits);
  std::string out = (x < 0 ? "-" : "") + ip;
  if (digits > 0) out += "." + fp;
  return out;
}

std::string refCifCoord(float v) {
  const double scaled = (double)v * 1000.0;
  const double fl = std::floor(scaled);
  const double diff = scaled - fl;
  double rounded;
  if (std::fabs(diff - 0.5) < 1e-6) rounded = std::fmod(fl, 2.0) == 0 ? fl : fl + 1;
  else rounded = std::floor(scaled + 0.5);
  return refJsToFixed(rounded / 1000.0, 3);
}

std::string refToCif(const std::vector<rfd4p::AtomRecord>& atoms) {
  static const char* COLUMNS[] = {
      "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id",
      "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "auth_seq_id",
      "auth_comp_id", "auth_asym_id", "auth_atom_id", "B_iso_or_equiv", "occupancy",
      "pdbx_formal_charge", "is_unindexed_insertion",
      "annotation_src-coordinate-conditioned-region_1_atom", "Cartn_x", "Cartn_y", "Cartn_z",
      "pdbx_PDB_model_num"};
  std::string out = "data_rfd4p_design\n#\nloop_\n";
  for (const char* c : COLUMNS) out += std::string("_atom_site.") + c + "\n";
  for (size_t i = 0; i < atoms.size(); ++i) {
    const rfd4p::AtomRecord& a = atoms[i];
    const std::string atomId = rfd4p::cifAtomName(a.atomName);
    const std::string comp = a.resName.empty() ? "UNK" : a.resName;
    const std::string asym = a.chain.empty() ? "A" : a.chain;
    const std::string charge =
        a.charge != 0 ? (a.charge > 0 ? "+" + std::to_string(a.charge) : std::to_string(a.charge)) : "?";
    out += (a.het ? "HETATM " : "ATOM ") + std::to_string(i + 1) + " " +
           (a.element.empty() ? refInferElement(a.atomName) : a.element) + " " + atomId + " . " +
           comp + " " + asym + " " + std::to_string(a.entity) + " " + std::to_string(a.resId) +
           " " + (a.insCode.empty() ? "." : a.insCode) + " " + std::to_string(a.resId) + " " +
           comp + " " + asym + " " + atomId + " " + (std::isfinite(a.b) ? rfd4p::jsNumber(a.b) : "nan") +
           " " + (std::isfinite(a.occ) ? refJsToFixed(a.occ, 1) : "1.0") + " " + charge + " " +
           (a.unindexedInsertion ? "True" : "False") + " " + (a.srcComp.empty() ? "." : a.srcComp) +
           " " + refCifCoord(a.x) + " " + refCifCoord(a.y) + " " + refCifCoord(a.z) + " 1\n";
  }
  out += "#\n";
  return out;
}

std::string refToPdb(const std::vector<rfd4p::AtomRecord>& atoms) {
  auto padStart = [](std::string v, size_t w) { while (v.size() < w) v = " " + v; return v; };
  std::string out = "HEADER    DE NOVO DESIGN                          01-JAN-26   RFD4\n"
                    "TITLE     RFD4-Proteina Design\n";
  std::string prevChain;
  bool havePrev = false, prevHet = false;
  for (size_t i = 0; i < atoms.size(); ++i) {
    const rfd4p::AtomRecord& a = atoms[i];
    const std::string chain = (a.chain.empty() ? std::string("A") : a.chain).substr(0, 1);
    if (havePrev && prevChain != chain && !prevHet) out += "TER\n";
    prevChain = chain;
    prevHet = a.het;
    havePrev = true;
    std::string el = a.element.empty() ? refInferElement(a.atomName) : a.element;
    for (char& c : el) c = (char)toupper((unsigned char)c);
    std::string res = (a.resName.empty() ? std::string("UNK") : a.resName).substr(0, 3);
    std::string seq = std::to_string(a.resId);
    if (seq.size() > 4) seq = seq.substr(seq.size() - 4);
    const std::string ins = a.insCode.empty() ? " " : a.insCode.substr(0, 1);
    out += std::string(a.het ? "HETATM" : "ATOM  ") + padStart(std::to_string((i + 1) % 100000), 5) +
           " " + rfd4p::pdbAtomField(a.atomName, el) + " " + padStart(res, 3) + " " + chain +
           padStart(seq, 4) + ins + "   " + padStart(refJsToFixed(a.x, 3), 8) +
           padStart(refJsToFixed(a.y, 3), 8) + padStart(refJsToFixed(a.z, 3), 8) +
           padStart(refJsToFixed(std::isfinite(a.occ) ? a.occ : 1.0, 2), 6) +
           padStart(refJsToFixed(std::isfinite(a.b) ? a.b : 0.0, 2), 6) + "          " +
           padStart(el.substr(0, 2), 2) + "  \n";
  }
  out += "TER\nEND\n";
  return out;
}

std::vector<rfd4p::AtomRecord> refBuildRecords(const rfd4p::GenOut& g, int n, const std::vector<int>& chainOf,
                                               const rfd4p::OutNaming& naming, const float* condCoord,
                                               const float* condIntCrd,
                                               const std::vector<uint8_t>& isInsertion,
                                               const std::vector<int>& crdSource,
                                               const std::vector<int>& srcAt = {},
                                               const int* coordGroup = nullptr) {
  const rfd4p::OutTables& in = naming.in;
  auto group = [&](int at) { return coordGroup && at >= 0 ? coordGroup[at] : -1; };
  std::vector<rfd4p::AtomRecord> out;
  auto finite3 = [](const float* p, size_t at) {
    return p && std::isfinite(p[at * 3]) && std::isfinite(p[at * 3 + 1]) && std::isfinite(p[at * 3 + 2]);
  };
  auto srcCompOf = [&](int tk) {
    return in.present() ? rfd4p::unpackString(&in.srcComp[(size_t)tk * 4], 4) : std::string(".");
  };
  for (int i = 0; i < n; ++i) {
    if (naming.skip(i)) continue;
    rfd4p::AtomRecord base;
    base.chain = i < (int)naming.chain.size() ? rfd4p::chainFromCode(naming.chain[i])
                                              : rfd4p::chainName(i < (int)chainOf.size() ? chainOf[i] : 0);
    if (base.chain.empty()) base.chain = "A";
    base.resId = i < (int)naming.resId.size() ? naming.resId[i] : i + 1;
    if (in.present()) {
      base.insCode = rfd4p::unpackString(&in.insCode[i], 1);
      base.entity = in.entity[i];
    }
    auto place = [&](rfd4p::AtomRecord& r, int slot) {
      r.x = g.coors[(size_t)i * 111 + slot * 3];
      r.y = g.coors[(size_t)i * 111 + slot * 3 + 1];
      r.z = g.coors[(size_t)i * 111 + slot * 3 + 2];
      if (!isInsertion.empty() && isInsertion[(size_t)i * 37 + slot]) r.unindexedInsertion = true;
    };
    if (in.present() && in.atomize[i]) {
      const size_t at = (size_t)i * 37 + 1;
      rfd4p::AtomRecord r = base;
      r.atomName = rfd4p::unpackString(&in.inName[at], 1);
      r.resName = rfd4p::unpackString(&in.resName[(size_t)i * 2], 2);
      const std::string el = in.inElem[at] ? rfd4p::unpackString(&in.inElem[at], 1) : std::string();
      r.element = el.empty() ? refInferElement(r.atomName) : el;
      r.het = in.hetero[i] != 0;
      r.b = rfd4p::unpackDouble(&in.inB[at * 2]);
      r.occ = 1.0;
      r.charge = in.inCharge[at];
      if (finite3(condCoord, at) || finite3(condIntCrd, at)) r.srcComp = srcCompOf(i);
      r.token = r.resTok = i;
      r.inAt = r.condAt = (int)at;
      r.atomized = true;
      r.crd = finite3(condCoord, at);
      r.internal = group((int)at) != -1 && group((int)at) != 0;
      r.group = group((int)at);
      r.crdAt = finite3(condCoord, at) ? (int)at : -1;
      r.intAt = finite3(condIntCrd, at) ? (int)at : -1;
      r.ownSrc = srcCompOf(i);
      place(r, 1);
      out.push_back(r);
      continue;
    }
    const int rt = g.residueType[i];
    if (rt < 0 || rt >= rfd4p::tables::N_TOKENS) continue;
    const std::string inRes = in.present() ? rfd4p::unpackString(&in.resName[(size_t)i * 2], 2) : "<M>";
    const bool wasMasked = inRes == "<M>" || inRes == "UNK";
    const std::string srcResidue = wasMasked ? "." : srcCompOf(i);
    for (const int slot : rfd4p::tables::TOKEN_ATOM_ORDER()[rt]) {
      const size_t at = (size_t)i * 37 + slot;
      if (!g.atomMask[at]) continue;
      rfd4p::AtomRecord r = base;
      r.atomName = rfd4p::tokenAtomName(rt, slot);
      r.resName = rfd4p::tables::TOKENS[rt];
      int is = -1;
      if (in.present() && r.atomName != "UNK" && r.atomName != "OXT" && r.atomName != "OP3") {
        for (int s2 = 0; s2 < 37; ++s2) {
          const int w = in.inName[(size_t)i * 37 + s2];
          if (w && rfd4p::unpackString(&w, 1) == r.atomName) { is = s2; break; }
        }
      }
      const size_t ia = (size_t)i * 37 + (is < 0 ? 0 : is);
      const bool crd = is >= 0 && (finite3(condCoord, ia) || finite3(condIntCrd, ia));
      r.het = wasMasked ? false : (in.present() && in.hetero[i] != 0);
      if (is >= 0) {
        r.b = rfd4p::unpackDouble(&in.inB[ia * 2]);
        const double occ = rfd4p::unpackDouble(&in.inOcc[ia * 2]);
        r.occ = !wasMasked && occ > 0 ? occ : 1.0;
        r.charge = in.inCharge[ia];
      }
      const std::string el = is >= 0 && in.inElem[ia] ? rfd4p::unpackString(&in.inElem[ia], 1) : std::string();
      r.element = !el.empty() && el != "X" ? el : refInferElement(r.atomName);
      if (crd) r.srcComp = srcResidue;
      if (!crdSource.empty() && crdSource[at] >= 0) r.srcComp = srcCompOf(crdSource[at]);
      const int from = srcAt.empty() ? -1 : srcAt[at];
      r.token = i;
      r.inAt = is >= 0 ? (int)ia : -1;
      r.condAt = from >= 0 ? from : r.inAt;
      r.resTok = from >= 0 ? from / 37 : i;
      r.crd = (is >= 0 && finite3(condCoord, ia)) || (from >= 0 && finite3(condCoord, from));
      const int cg = from >= 0 && group(from) != -1 ? group(from) : group(r.inAt);
      r.internal = cg != -1 && cg != 0;
      r.grafted = from >= 0;
      r.group = cg;
      r.crdAt = from >= 0 && finite3(condCoord, from) ? from : (is >= 0 && finite3(condCoord, ia) ? (int)ia : -1);
      r.intAt = from >= 0 && finite3(condIntCrd, from) ? from : (is >= 0 && finite3(condIntCrd, ia) ? (int)ia : -1);
      r.ownSrc = srcResidue;
      place(r, slot);
      out.push_back(r);
    }
  }
  return out;
}

bool sameBitsF(float a, float b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 4); std::memcpy(&ub, &b, 4);
  return ua == ub;
}
bool sameBitsD(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 8); std::memcpy(&ub, &b, 8);
  return ua == ub;
}

void checkRecordsEq(const std::vector<rfd4p::AtomRecord>& a, const std::vector<rfd4p::AtomRecord>& b) {
  check(a.size() == b.size(), "buildRecords size mismatch");
  for (size_t i = 0; i < a.size(); ++i) {
    const auto &x = a[i], &y = b[i];
    check(x.het == y.het && x.unindexedInsertion == y.unindexedInsertion &&
          x.atomName == y.atomName && x.resName == y.resName && x.chain == y.chain &&
          x.insCode == y.insCode && x.element == y.element && x.srcComp == y.srcComp &&
          x.resId == y.resId && x.entity == y.entity && x.charge == y.charge &&
          sameBitsD(x.b, y.b) && sameBitsD(x.occ, y.occ) &&
          sameBitsF(x.x, y.x) && sameBitsF(x.y, y.y) && sameBitsF(x.z, y.z) &&
          x.token == y.token && x.inAt == y.inAt && x.condAt == y.condAt && x.resTok == y.resTok &&
          x.atomized == y.atomized && x.crd == y.crd && x.internal == y.internal &&
          x.grafted == y.grafted && x.group == y.group && x.crdAt == y.crdAt &&
          x.intAt == y.intAt && x.ownSrc == y.ownSrc,
          "buildRecords record mismatch");
  }
}

void packStr(int* dst, int words, const std::string& s) {
  for (int w = 0; w < words; ++w) dst[w] = 0;
  for (size_t k = 0; k < s.size() && k < (size_t)words * 4; ++k) {
    dst[k / 4] |= (int)((uint32_t)(unsigned char)s[k] << (8 * (k % 4)));
  }
}

void packDbl(int* dst, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, 8);
  dst[0] = (int)(uint32_t)(bits & 0xffffffffu);
  dst[1] = (int)(uint32_t)(bits >> 32);
}

void testInferElementAndEqPacked() {
  // Exhaustive 256-byte single-char parity against tables::INFER_ELEMENTS
  for (int c = 0; c < 256; ++c) {
    std::string s(1, (char)c);
    checkEqStr(rfd4p::inferElement(s), refInferElement(s), "inferElement 1-byte");
    std::string padded = " \t" + s + "\n ";
    checkEqStr(rfd4p::inferElement(padded), refInferElement(padded), "inferElement padded");
    std::string d1 = "1" + s;
    checkEqStr(rfd4p::inferElement(d1), refInferElement(d1), "inferElement digit+byte");
  }
  const std::vector<std::string> names = {
      "", " ", "X", "x", " X ", "123", "CA", "CB", "CD1", "N", "O", "SG", "P", "1HB", "2HD1",
      "CL", "CL1", "1cl2", "BR", "Br1", "SE", "se1", "AS", "as1", "ZN", "MG", "FE", "NA", "CU", "PB",
      "OXT", "OP3", "C1'", "O4*", "unknown"};
  const std::vector<std::string> resNames = {"", "ALA", "SEC", "MSE", "SEB", "CAS", "CAF", "ZN", "MG", "CA", "CL", "FE"};
  for (const auto& nm : names) {
    for (const auto& rn : resNames) {
      checkEqStr(rfd4p::inferElement(nm, rn), refInferElement(nm, rn), "inferElement combo");
    }
  }
  // eqPacked4 edge cases including trailing nonzero bytes after NUL
  const int wNulGarbage = (int)0x410042u;  // 'B', '\0', 'A', '\0' -> unpacks to "B"
  check(rfd4p::gen_detail::eqPacked4(wNulGarbage, "B", 1), "eqPacked4 embedded NUL match");
  check(!rfd4p::gen_detail::eqPacked4(wNulGarbage, "BA", 2), "eqPacked4 embedded NUL reject");
  check(!rfd4p::gen_detail::eqPacked4(wNulGarbage, "", 0), "eqPacked4 non-empty vs empty");
  int w4 = 0;
  packStr(&w4, 1, "HD11");
  check(rfd4p::gen_detail::eqPacked4(w4, "HD11", 4), "eqPacked4 4-char match");
  check(!rfd4p::gen_detail::eqPacked4(w4, "HD1", 3), "eqPacked4 4-char prefix reject");
  check(!rfd4p::gen_detail::eqPacked4(w4, "HD111", 5), "eqPacked4 5-char reject");
}

void testJsToFixedAndCifCoord() {
  const double specials[] = {
      0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5,
      1.005, -1.005, 1.00499999, 1.00500001, 0.005, -0.005, 0.0005, -0.0005,
      0.0015, -0.0015, 0.0025, -0.0025, 0.00049999, -0.00049999, 0.00050001, -0.00050001,
      -0.0003, 0.0003, -0.0001, 0.0001, -1e-10, 1e-10, -1e-60, 1e-60,
      std::numeric_limits<double>::denorm_min(), -std::numeric_limits<double>::denorm_min(),
      DBL_MIN, -DBL_MIN, 9.9995, -9.9995, 99.9995, -99.9995, 999.9999, -999.9999,
      99999999.9994, 99999999.9995, 99999999.9996, -99999999.9995,
      1e8, -1e8, 1e8 + 0.0005, 1e12, -1e12, 1e20, -1e20, 1e100, -1e100, 1e250,
      std::numeric_limits<double>::quiet_NaN(), -std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
  for (double x : specials) {
    for (int d : {0, 1, 2, 3, 4, 5}) {
      checkEqStr(rfd4p::jsToFixed(x, d), refJsToFixed(x, d), "jsToFixed special");
    }
    // Neighborhood around halfway boundaries via std::nextafter
    if (std::isfinite(x) && std::fabs(x) < 1e9) {
      double y = x;
      for (int s = 0; s < 4; ++s) {
        y = std::nextafter(y, std::numeric_limits<double>::infinity());
        for (int d : {1, 2, 3}) checkEqStr(rfd4p::jsToFixed(y, d), refJsToFixed(y, d), "jsToFixed nextafter+");
      }
      y = x;
      for (int s = 0; s < 4; ++s) {
        y = std::nextafter(y, -std::numeric_limits<double>::infinity());
        for (int d : {1, 2, 3}) checkEqStr(rfd4p::jsToFixed(y, d), refJsToFixed(y, d), "jsToFixed nextafter-");
      }
    }
  }
  const float fspecials[] = {
      0.f, -0.f, 0.0001f, -0.0001f, 0.0004999f, -0.0004999f, 0.0005f, -0.0005f,
      0.0005001f, -0.0005001f, 0.0006f, -0.0006f, 0.0015f, -0.0015f, 0.0025f, -0.0025f,
      1.2345f, -1.2345f, 1.2355f, -1.2355f, 999.9995f, -999.9995f,
      1e7f, -1e7f, 1e9f, -1e9f, 1e12f, -1e12f, 1e20f, -1e20f, FLT_MAX, -FLT_MAX,
      FLT_MIN, -FLT_MIN, std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
  for (float v : fspecials) {
    checkEqStr(rfd4p::cifCoord(v), refCifCoord(v), "cifCoord special");
  }
  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> u1(-1000.0, 1000.0);
  std::uniform_real_distribution<double> u2(-1e9, 1e9);
  for (int i = 0; i < 15000; ++i) {
    const double x = (i % 5 == 0) ? u2(rng) : u1(rng);
    const int d = 1 + (i % 3);
    checkEqStr(rfd4p::jsToFixed(x, d), refJsToFixed(x, d), "jsToFixed fuzz");
    const float fv = (float)x;
    checkEqStr(rfd4p::cifCoord(fv), refCifCoord(fv), "cifCoord fuzz");
  }
  // Exact decimal multiples of 0.0005 to hammer tie boundary
  for (int k = -2000; k <= 2000; ++k) {
    const double x = k * 0.0005;
    checkEqStr(rfd4p::jsToFixed(x, 3), refJsToFixed(x, 3), "jsToFixed half-thousandth");
    checkEqStr(rfd4p::cifCoord((float)x), refCifCoord((float)x), "cifCoord half-thousandth");
  }
}

void testToCifAndToPdbEdgeCases() {
  // Empty and 1-atom
  checkEqStr(rfd4p::toCif({}), refToCif({}), "toCif empty");
  checkEqStr(rfd4p::toPdb({}), refToPdb({}), "toPdb empty");

  std::vector<rfd4p::AtomRecord> edge;
  auto add = [&](rfd4p::AtomRecord a) { edge.push_back(std::move(a)); };
  {
    rfd4p::AtomRecord a;
    a.atomName = ""; a.resName = ""; a.chain = ""; a.element = ""; a.insCode = ""; a.srcComp = "";
    a.resId = 0; a.entity = 0; a.charge = 0; a.x = -0.0f; a.y = -0.0003f; a.z = 0.0005f;
    a.occ = NAN; a.b = NAN;
    add(a);
  }
  {
    rfd4p::AtomRecord a;
    a.het = true; a.unindexedInsertion = true;
    a.atomName = "C1'"; a.resName = "LIGAND"; a.chain = "AB"; a.element = "cl"; a.insCode = "AZ"; a.srcComp = "m1";
    a.resId = -12345; a.entity = -3; a.charge = 2; a.x = 1.005f; a.y = -1.005f; a.z = 1e20f;
    a.occ = 0.55; a.b = 0.0;
    add(a);
  }
  {
    rfd4p::AtomRecord a;
    a.het = false; a.atomName = "C 1"; a.resName = "GLY"; a.chain = "B"; a.element = "C"; a.insCode = " ";
    a.resId = INT_MIN; a.entity = INT_MAX; a.charge = -1;
    a.x = std::numeric_limits<float>::quiet_NaN();
    a.y = std::numeric_limits<float>::infinity();
    a.z = -std::numeric_limits<float>::infinity();
    a.occ = std::numeric_limits<double>::infinity();
    a.b = -0.0;
    add(a);
  }
  {
    rfd4p::AtomRecord a;
    a.het = false; a.atomName = "HD11"; a.resName = "LEU"; a.chain = "B"; a.element = "h";
    a.resId = 99999; a.charge = INT_MIN; a.x = -0.0015f; a.y = 0.0025f; a.z = -999.9995f;
    a.occ = -0.05; a.b = 1.005;
    add(a);
  }
  {
    rfd4p::AtomRecord a;
    a.het = false; a.atomName = "ca"; a.resName = "ALA"; a.chain = "C"; a.element = "c";
    a.resId = -1; a.charge = INT_MAX; a.x = 12.345f; a.y = -67.890f; a.z = 0.0f;
    a.occ = 1.0; a.b = -0.003;
    add(a);
  }
  {
    rfd4p::AtomRecord a;
    a.het = false; a.atomName = "ABCDE"; a.resName = "A"; a.chain = "D"; a.element = "SE";
    a.resId = 10000; a.x = 1e-10f; a.y = -1e-10f; a.z = 42.5f;
    a.occ = 1.0; a.b = 123.456789;
    add(a);
  }
  checkEqStr(rfd4p::toCif({edge[0]}), refToCif({edge[0]}), "toCif 1-atom");
  checkEqStr(rfd4p::toPdb({edge[0]}), refToPdb({edge[0]}), "toPdb 1-atom");
  checkEqStr(rfd4p::toCif(edge), refToCif(edge), "toCif edge cases");
  checkEqStr(rfd4p::toPdb(edge), refToPdb(edge), "toPdb edge cases");
}

struct SyntheticDesign {
  rfd4p::GenOut g;
  int n = 0;
  std::vector<int> chainOf;
  rfd4p::OutNaming naming;
  std::vector<float> condCoord, condIntCrd;
  std::vector<uint8_t> isIns;
  std::vector<int> crdSource, srcAt, coordGroup;
};

SyntheticDesign makeSyntheticDesign(int n, bool withTables, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> coordDist(-60.f, 60.f);
  SyntheticDesign d;
  d.n = n;
  d.g.coors.resize((size_t)n * 111, 0.f);
  d.g.atomMask.assign((size_t)n * 37, 0);
  d.g.residueType.resize(n);
  d.chainOf.resize(n);
  d.condCoord.assign((size_t)n * 111, NAN);
  d.condIntCrd.assign((size_t)n * 111, NAN);
  d.isIns.assign((size_t)n * 37, 0);
  d.crdSource.assign((size_t)n * 37, -1);
  d.srcAt.assign((size_t)n * 37, -1);
  d.coordGroup.assign((size_t)n * 37, -1);

  if (withTables) {
    d.naming.resId.resize(n);
    d.naming.chain.resize(n);
    d.naming.emit.assign(n, 1);
    d.naming.in.atomize.assign(n, 0);
    d.naming.in.hetero.assign(n, 0);
    d.naming.in.entity.assign(n, 1);
    d.naming.in.insCode.assign(n, 0);
    d.naming.in.resName.assign((size_t)n * 2, 0);
    d.naming.in.srcComp.assign((size_t)n * 4, 0);
    d.naming.in.inName.assign((size_t)n * 37, 0);
    d.naming.in.inElem.assign((size_t)n * 37, 0);
    d.naming.in.inCharge.assign((size_t)n * 37, 0);
    d.naming.in.inB.assign((size_t)n * 37 * 2, 0);
    d.naming.in.inOcc.assign((size_t)n * 37 * 2, 0);
  }

  for (int i = 0; i < n; ++i) {
    const int ch = (i >= n / 2) ? 1 : 0;
    d.chainOf[i] = ch;
    const int rt = 1 + (i % 20);  // standard amino acids
    d.g.residueType[i] = rt;
    if (withTables) {
      d.naming.resId[i] = i + 1;
      d.naming.chain[i] = ch == 0 ? (int)'A' : (int)'B';
      d.naming.in.entity[i] = ch + 1;
      if (i % 37 == 3) d.naming.emit[i] = 0;  // unindexed skip
      if (i % 29 == 5) {
        d.naming.in.atomize[i] = 1;
        d.naming.in.hetero[i] = 1;
        packStr(&d.naming.in.resName[(size_t)i * 2], 2, "LIG");
        packStr(&d.naming.in.srcComp[(size_t)i * 4], 4, "lig1");
        const size_t at = (size_t)i * 37 + 1;
        packStr(&d.naming.in.inName[at], 1, "CL1");
        packStr(&d.naming.in.inElem[at], 1, (i % 2 == 0) ? "CL" : "");
        d.naming.in.inCharge[at] = -1;
        packDbl(&d.naming.in.inB[at * 2], 42.5);
        d.g.atomMask[at] = 1;
        d.g.coors[(size_t)i * 111 + 3 + 0] = coordDist(rng);
        d.g.coors[(size_t)i * 111 + 3 + 1] = coordDist(rng);
        d.g.coors[(size_t)i * 111 + 3 + 2] = coordDist(rng);
        d.condCoord[at * 3 + 0] = coordDist(rng);
        d.condCoord[at * 3 + 1] = coordDist(rng);
        d.condCoord[at * 3 + 2] = coordDist(rng);
        d.coordGroup[at] = 2;
        continue;
      }
      const bool masked = (i % 3 == 0);
      packStr(&d.naming.in.resName[(size_t)i * 2], 2, masked ? "<M>" : rfd4p::tables::TOKENS[rt]);
      packStr(&d.naming.in.srcComp[(size_t)i * 4], 4, masked ? "." : "motif");
    }
    int inSlot = 0;
    for (int slot : rfd4p::tables::TOKEN_ATOM_ORDER()[rt]) {
      const size_t at = (size_t)i * 37 + slot;
      d.g.atomMask[at] = 1;
      d.g.coors[(size_t)i * 111 + slot * 3 + 0] = coordDist(rng);
      d.g.coors[(size_t)i * 111 + slot * 3 + 1] = coordDist(rng);
      d.g.coors[(size_t)i * 111 + slot * 3 + 2] = coordDist(rng);
      if (withTables && inSlot < 37) {
        const std::string nm = rfd4p::tables::TOKEN_ATOMS[rt][slot];
        const size_t ia = (size_t)i * 37 + inSlot;
        packStr(&d.naming.in.inName[ia], 1, nm);
        if (inSlot % 3 == 0) packStr(&d.naming.in.inElem[ia], 1, "X");
        else if (inSlot % 3 == 1) packStr(&d.naming.in.inElem[ia], 1, nm.substr(0, 1));
        packDbl(&d.naming.in.inB[ia * 2], 80.25 + (double)inSlot * 0.125);
        packDbl(&d.naming.in.inOcc[ia * 2], 0.9);
        if (i % 5 == 0) {
          d.condCoord[ia * 3 + 0] = coordDist(rng);
          d.condCoord[ia * 3 + 1] = coordDist(rng);
          d.condCoord[ia * 3 + 2] = coordDist(rng);
          d.coordGroup[ia] = 1;
        }
        ++inSlot;
      }
    }
  }
  return d;
}

void testBuildRecordsAndFullPipeline() {
  for (bool withTables : {false, true}) {
    // Empty
    SyntheticDesign empty = makeSyntheticDesign(0, withTables, 7);
    auto r0 = rfd4p::buildRecords(empty.g, 0, empty.chainOf, empty.naming, nullptr, nullptr, {}, {});
    auto f0 = refBuildRecords(empty.g, 0, empty.chainOf, empty.naming, nullptr, nullptr, {}, {});
    checkRecordsEq(r0, f0);

    // Realistic N=200 design with mixed chains, motifs, atomized ligands, skipped tokens
    SyntheticDesign d = makeSyntheticDesign(200, withTables, withTables ? 99u : 42u);
    auto got = rfd4p::buildRecords(d.g, d.n, d.chainOf, d.naming, d.condCoord.data(), d.condIntCrd.data(),
                                   d.isIns, d.crdSource, d.srcAt, d.coordGroup.data());
    auto ref = refBuildRecords(d.g, d.n, d.chainOf, d.naming, d.condCoord.data(), d.condIntCrd.data(),
                               d.isIns, d.crdSource, d.srcAt, d.coordGroup.data());
    checkRecordsEq(got, ref);
    checkEqStr(rfd4p::toCif(got), refToCif(ref), withTables ? "toCif withTables" : "toCif contig");
    checkEqStr(rfd4p::toPdb(got), refToPdb(ref), withTables ? "toPdb withTables" : "toPdb contig");
  }
}

void runBench() {
  using Clock = std::chrono::steady_clock;
  auto ms = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  volatile size_t sink = 0;
  for (int n : {500, 1000, 2000}) {
    SyntheticDesign d = makeSyntheticDesign(n, true, (uint32_t)(1000 + n));
    auto rec = rfd4p::buildRecords(d.g, d.n, d.chainOf, d.naming, d.condCoord.data(), d.condIntCrd.data(),
                                   d.isIns, d.crdSource, d.srcAt, d.coordGroup.data());
    // Verify exact parity on benchmark input first
    checkEqStr(rfd4p::toCif(rec), refToCif(rec), "bench toCif parity");
    checkEqStr(rfd4p::toPdb(rec), refToPdb(rec), "bench toPdb parity");

    const int reps = (n >= 2000) ? 3 : 5;
    double refB = 0, optB = 0, refC = 0, optC = 0, refP = 0, optP = 0;
    // Interleaved ABBA timing
    for (int r = 0; r < reps; ++r) {
      auto t0 = Clock::now();
      auto br = refBuildRecords(d.g, d.n, d.chainOf, d.naming, d.condCoord.data(), d.condIntCrd.data(),
                                d.isIns, d.crdSource, d.srcAt, d.coordGroup.data());
      auto t1 = Clock::now();
      auto bo = rfd4p::buildRecords(d.g, d.n, d.chainOf, d.naming, d.condCoord.data(), d.condIntCrd.data(),
                                    d.isIns, d.crdSource, d.srcAt, d.coordGroup.data());
      auto t2 = Clock::now();
      auto bo2 = rfd4p::buildRecords(d.g, d.n, d.chainOf, d.naming, d.condCoord.data(), d.condIntCrd.data(),
                                     d.isIns, d.crdSource, d.srcAt, d.coordGroup.data());
      auto t3 = Clock::now();
      auto br2 = refBuildRecords(d.g, d.n, d.chainOf, d.naming, d.condCoord.data(), d.condIntCrd.data(),
                                 d.isIns, d.crdSource, d.srcAt, d.coordGroup.data());
      auto t4 = Clock::now();
      sink += br.size() + bo.size() + bo2.size() + br2.size();
      refB += ms(t0, t1) + ms(t3, t4);
      optB += ms(t1, t2) + ms(t2, t3);
    }
    for (int r = 0; r < reps; ++r) {
      auto t0 = Clock::now(); std::string s1 = refToCif(rec); auto t1 = Clock::now();
      std::string s2 = rfd4p::toCif(rec); auto t2 = Clock::now();
      std::string s3 = rfd4p::toCif(rec); auto t3 = Clock::now();
      std::string s4 = refToCif(rec); auto t4 = Clock::now();
      sink += s1.size() + s2.size() + s3.size() + s4.size();
      refC += ms(t0, t1) + ms(t3, t4);
      optC += ms(t1, t2) + ms(t2, t3);
    }
    for (int r = 0; r < reps; ++r) {
      auto t0 = Clock::now(); std::string s1 = refToPdb(rec); auto t1 = Clock::now();
      std::string s2 = rfd4p::toPdb(rec); auto t2 = Clock::now();
      std::string s3 = rfd4p::toPdb(rec); auto t3 = Clock::now();
      std::string s4 = refToPdb(rec); auto t4 = Clock::now();
      sink += s1.size() + s2.size() + s3.size() + s4.size();
      refP += ms(t0, t1) + ms(t3, t4);
      optP += ms(t1, t2) + ms(t2, t3);
    }
    const double den = 2.0 * reps;
    std::printf("ABBA N=%4d (%5zu atoms): buildRecords %.2f -> %.2f ms (%.2fx) | toCif %.2f -> %.2f ms (%.2fx) | toPdb %.2f -> %.2f ms (%.2fx)\n",
                n, rec.size(),
                refB / den, optB / den, refB / optB,
                refC / den, optC / den, refC / optC,
                refP / den, optP / den, refP / optP);
  }
  (void)sink;
}

}  // namespace

int main(int argc, char** argv) {
  testInferElementAndEqPacked();
  testJsToFixedAndCifCoord();
  testToCifAndToPdbEdgeCases();
  testBuildRecordsAndFullPipeline();
  std::printf("generate_perf_parity_test: DIFFS=0 OK\n");
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) runBench();
  }
  return 0;
}
