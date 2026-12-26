// Standalone 0-ULP differential parity, fuzz, edge-case, error-precedence, cache-invalidation,
// and concurrency test for featurise/templates.h and featurise/af3_export.h.
//
// Compile & run (examples):
//   g++ -std=c++20 -O3 -mavx2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -pthread -I. featurise/template_cache_align_perf_parity_test.cpp -o template_cache_align_perf_parity_test
//   g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -I. featurise/template_cache_align_perf_parity_test.cpp -o template_cache_align_perf_parity_test_dbg
//   g++ -std=c++20 -O2 -mno-avx2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -pthread -I. featurise/template_cache_align_perf_parity_test.cpp -o template_cache_align_perf_parity_test_rt
//   g++ -std=c++20 -O3 -mno-avx2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -DLF_TEMPLATES_X86_AVX2=0 -DLF_AF3_EXPORT_X86_AVX2=0 -pthread -I. featurise/template_cache_align_perf_parity_test.cpp -o template_cache_align_perf_parity_test_scalar
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -pthread -I. featurise/template_cache_align_perf_parity_test.cpp -o template_cache_align_perf_parity_test_cpp17
//   g++ -fsyntax-only -std=c++17 -Wall -Wextra -D_USE_MATH_DEFINES -D__CUDACC__=1 -I. featurise/template_cache_align_perf_parity_test.cpp
#include "featurise/af3_export.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
using namespace lf;

int gChecks = 0;

void check(bool ok, const std::string& msg) {
  ++gChecks;
  if (!ok) throw std::runtime_error("FAIL: " + msg);
}

uint32_t f32Bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  return u;
}

uint64_t f64Bits(double v) {
  uint64_t u = 0;
  std::memcpy(&u, &v, 8);
  return u;
}

uint64_t fnvBytes(uint64_t h, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= (uint64_t)p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t hashEntries(const Entries& E) {
  uint64_t h = 14695981039346656037ULL;
  const uint64_t n = E.list.size();
  h = fnvBytes(h, &n, sizeof(n));
  for (const auto& e : E.list) {
    h = fnvBytes(h, &e.kind, sizeof(e.kind));
    const uint64_t nl = e.name.size();
    h = fnvBytes(h, &nl, sizeof(nl));
    h = fnvBytes(h, e.name.data(), e.name.size());
    if (e.kind == 'm') {
      const uint64_t vl = e.value.size();
      h = fnvBytes(h, &vl, sizeof(vl));
      h = fnvBytes(h, e.value.data(), e.value.size());
    } else {
      const uint64_t sz = e.size();
      h = fnvBytes(h, &sz, sizeof(sz));
      if (sz > 0) h = fnvBytes(h, e.data(), (size_t)sz * 4);
    }
  }
  return h;
}

struct TempFileGuard {
  std::vector<std::string> paths;
  std::string makePath(const std::string& tag) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t id = ++seq;
    const uint64_t t = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    std::string p = "tmp_tca_parity_" + tag + "_" + std::to_string(t) + "_" + std::to_string(id) + ".cif";
    paths.push_back(p);
    return p;
  }
  void writeText(const std::string& path, const std::string& content) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f || !(f << content)) throw std::runtime_error("failed to write temp file: " + path);
  }
  ~TempFileGuard() {
    for (const auto& p : paths) std::remove(p.c_str());
  }
};

// -------------------- Textbook scalar reference implementations --------------------

std::map<std::string, std::vector<std::pair<int, std::string>>> refParseCifPolySeq(std::string_view text) {
  std::map<std::string, std::vector<std::pair<int, std::string>>> out;
  const size_t n = text.size();
  size_t pos = 0;
  std::vector<std::string_view> row;
  while (pos <= n) {
    std::string_view raw = cif_detail::nextRawLine(text, pos);
    if (!raw.empty() && raw[0] == ';') { cif_detail::skipTextField(text, pos); continue; }
    std::string_view t = cif_detail::trimView(raw);
    if (!cif_detail::ciEq(t, "loop_")) continue;
    std::vector<std::string_view> columns;
    while (pos <= n) {
      size_t saved = pos;
      std::string_view hr = cif_detail::nextRawLine(text, pos);
      if (!hr.empty() && hr[0] == ';') { pos = saved; break; }
      std::string_view h = cif_detail::trimView(hr);
      if (h.empty() || h[0] != '_') { pos = saved; break; }
      size_t sp = 0;
      while (sp < h.size() && !cif_detail::isAsciiWs((unsigned char)h[sp])) ++sp;
      columns.push_back(h.substr(0, sp));
    }
    if (columns.empty() || columns[0].compare(0, 17, "_entity_poly_seq.") != 0) continue;
    int ce = -1, cn = -1, cm = -1;
    for (size_t k = 0; k < columns.size(); ++k) {
      if (columns[k] == "_entity_poly_seq.entity_id") ce = (int)k;
      if (columns[k] == "_entity_poly_seq.num") cn = (int)k;
      if (columns[k] == "_entity_poly_seq.mon_id") cm = (int)k;
    }
    if (ce < 0 || cn < 0 || cm < 0) continue;
    std::unordered_map<std::string, std::unordered_set<int>> seen;
    while (pos <= n) {
      const size_t saved = pos;
      std::string_view line = cif_detail::nextLine(text, pos);
      if (cif_detail::isLoopTerminator(line)) { if (saved < n) pos = saved; break; }
      cif_detail::splitFields(line, row);
      if (row.size() < columns.size()) continue;
      double rawNum = cif_detail::parseInt(row[cn]);
      if (!std::isfinite(rawNum) || rawNum < 1 || rawNum > INT_MAX) continue;
      int num = (int)rawNum;
      std::string ent(row[ce]);
      if (!seen[ent].insert(num).second) continue;
      std::string mon(row[cm]);
      for (char& ch : mon) ch = (char)cif_detail::toUpperAscii((unsigned char)ch);
      out[ent].emplace_back(num, std::move(mon));
    }
  }
  return out;
}

TemplateStructure refResiduesFromCif(const std::string& text, const std::string* chain, const TemplatePolicy& policy) {
  auto isLabelledVal = [](double v) {
    return std::isfinite(v) && std::floor(v) == v && std::fabs(v) < INT_MAX;
  };
  const std::string_view block = cif_detail::firstAtomSiteBlock(text);
  const bool hasPolySeq = cif_detail::hasPolySeqTag(block);
  std::vector<CifAtom> all = parseCifAtoms(text);
  std::unordered_map<std::string, std::unordered_map<std::string, int>> rankByChain;
  if (!hasPolySeq) {
    for (auto& a : all) {
      if (isLabelledVal(a.labelSeq)) {
        auto& r = rankByChain[a.chain];
        a.labelSeq = (double)r.emplace(a.key, (int)r.size() + 1).first->second;
      }
    }
  }
  std::vector<CifAtom> atoms;
  for (auto& a : all) {
    if (a.hetero && a.resName != "MSE" && !(keepsHetero(a.resName) && isLabelledVal(a.labelSeq))) continue;
    if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
        !std::isfinite((float)a.x) || !std::isfinite((float)a.y) || !std::isfinite((float)a.z))
      continue;
    atoms.push_back(std::move(a));
  }
  const bool hasWanted = chain != nullptr || !atoms.empty();
  const std::string wanted = chain ? *chain : (atoms.empty() ? std::string() : atoms[0].chain);
  TemplateStructure s;
  if (!hasPolySeq) {
    auto it = rankByChain.find(wanted);
    s.counted = it != rankByChain.end() ? (int)it->second.size() : 0;
  }
  std::vector<AltAtom> alts;
  for (const auto& a : atoms)
    if (a.chain == wanted && !a.altLoc.empty()) alts.push_back({a.key, a.altLoc, a.occupancy});
  const auto keep = chosenAltLocs(alts, policy.altlocFirst);
  std::unordered_map<std::string, size_t> index;
  struct Part { std::string chain, entity; std::vector<size_t> residues; };
  std::vector<Part> parts;
  for (const auto& a : atoms) {
    if (a.chain != wanted) continue;
    if (!a.altLoc.empty()) {
      auto k = keep.find(a.key);
      if (k == keep.end() || k->second != a.altLoc) continue;
    }
    auto [it, inserted] = index.emplace(a.key, s.residues.size());
    if (inserted) {
      TemplateResidue nr;
      nr.number = a.number;
      nr.hasLabel = isLabelledVal(a.labelSeq);
      nr.labelSeq = nr.hasLabel ? (int)a.labelSeq : 0;
      nr.resName = a.resName;
      nr.code = residueCode(nr.resName);
      s.residues.push_back(std::move(nr));
      auto part = std::find_if(parts.begin(), parts.end(), [&](const Part& p) { return p.chain == a.labelChain; });
      if (part == parts.end()) { parts.push_back({a.labelChain, a.entity, {}}); part = parts.end() - 1; }
      part->residues.push_back(it->second);
    }
    auto& r = s.residues[it->second];
    if (!r.atom(a.name)) r.atoms.push_back({a.name, {a.x, a.y, a.z}});
  }
  for (auto& r : s.residues) finishResidue(r, policy.arginines);
  const bool expand = policy.seqres && std::all_of(s.residues.begin(), s.residues.end(),
                                                   [](const TemplateResidue& r) { return r.hasLabel; });
  if (!s.counted && !parts.empty() && (expand || policy.boltzOffsets || parts.size() > 1)) {
    auto seq = refParseCifPolySeq(block);
    std::vector<std::pair<int, std::string>> full;
    int offset = 0;
    for (const auto& part : parts) {
      int end = offset;
      auto position = [&](int num) {
        if (num > INT_MAX - offset) throw std::runtime_error("template residue index out of range");
        end = std::max(end, offset + num);
        return offset + num;
      };
      for (size_t i : part.residues) {
        auto& r = s.residues[i];
        if (r.hasLabel) r.labelSeq = position(r.labelSeq);
      }
      if (!part.entity.empty()) {
        auto it = seq.find(part.entity);
        if (it != seq.end())
          for (const auto& [num, mon] : it->second) full.emplace_back(position(num), mon);
      }
      offset = end;
    }
    if (expand && !full.empty()) {
      std::unordered_set<int> have;
      for (const auto& r : s.residues) have.insert(r.labelSeq);
      for (const auto& [num, mon] : full) {
        if (have.count(num)) continue;
        TemplateResidue nr;
        nr.number = "seqres:" + std::to_string(num);
        nr.hasLabel = true; nr.labelSeq = num;
        nr.code = residueCode(mon); nr.resName = mon;
        s.residues.push_back(std::move(nr));
      }
      std::stable_sort(s.residues.begin(), s.residues.end(),
                       [](const TemplateResidue& a, const TemplateResidue& b) { return a.labelSeq < b.labelSeq; });
    }
    if (policy.boltzOffsets && !full.empty()) {
      s.hasFullSequence = true;
      for (const auto& mon : full) s.fullSequence.push_back(mon.second);
    }
  }
  s.hasChain = hasWanted;
  s.chain = wanted;
  for (const auto& r : s.residues) s.sequence += r.code;
  return s;
}

void compareStructures(const TemplateStructure& a, const TemplateStructure& b, const std::string& label) {
  check(a.hasChain == b.hasChain, label + ": hasChain mismatch");
  check(a.chain == b.chain, label + ": chain mismatch (" + a.chain + " vs " + b.chain + ")");
  check(a.sequence == b.sequence, label + ": sequence mismatch");
  check(a.counted == b.counted, label + ": counted mismatch (" + std::to_string(a.counted) + " vs " + std::to_string(b.counted) + ")");
  check(a.hasFullSequence == b.hasFullSequence, label + ": hasFullSequence mismatch");
  check(a.fullSequence == b.fullSequence, label + ": fullSequence mismatch");
  check(a.residues.size() == b.residues.size(), label + ": residues size mismatch");
  for (size_t i = 0; i < a.residues.size(); ++i) {
    const auto& ra = a.residues[i];
    const auto& rb = b.residues[i];
    check(ra.number == rb.number, label + ": res number mismatch");
    check(ra.resName == rb.resName, label + ": resName mismatch");
    check(ra.hasLabel == rb.hasLabel && ra.labelSeq == rb.labelSeq, label + ": labelSeq mismatch");
    check(ra.code == rb.code, label + ": code mismatch");
    check(ra.atoms.size() == rb.atoms.size(), label + ": atoms size mismatch");
    for (size_t k = 0; k < ra.atoms.size(); ++k) {
      check(ra.atoms[k].first == rb.atoms[k].first, label + ": atom name mismatch");
      for (int c = 0; c < 3; ++c) {
        check(f64Bits(ra.atoms[k].second[c]) == f64Bits(rb.atoms[k].second[c]), label + ": atom coord bit mismatch");
      }
    }
  }
}

std::string refGemmiMatchString(const std::vector<std::string>& full, const std::vector<TemplateResidue>& residues) {
  std::unordered_map<std::string, int> encoding;
  for (const auto& r : residues) encoding.emplace(r.resName, (int)encoding.size());
  for (const auto& name : full) encoding.emplace(name, (int)encoding.size());
  if (encoding.size() > 255) return "";
  std::vector<int> query, target;
  for (const auto& name : full) query.push_back(encoding.at(name));
  for (const auto& r : residues) target.push_back(encoding.at(r.resName));
  std::vector<int> gapo = {0};
  for (size_t k = 0; k + 1 < residues.size(); ++k) gapo.push_back(gemmiConnected(residues[k], residues[k + 1]) ? -2 : 0);
  gapo.push_back(0);
  const int Q = (int)query.size(), T = (int)target.size();
  const int gape = -1, gapoe = -1 + gape;
  const int32_t gap0 = gapo[0] + gape;
  std::vector<int32_t> H((size_t)Q + 1), E((size_t)Q + 1);
  H[0] = 0; E[0] = gap0 + gapoe;
  for (int j = 1; j <= Q; ++j) { H[j] = gap0 + gape * (j - 1); E[j] = gap0 + gapoe + gape * j; }
  std::vector<uint8_t> z((size_t)Q * (size_t)T, 0);
  for (int i = 0; i < T; ++i) {
    int32_t h1 = gapoe + gape * i, f = gapoe + gapoe + gape * i;
    const int32_t gapx = i + 1 < (int)gapo.size() ? gapo[i + 1] + gape : gapoe;
    for (int j = 0; j < Q; ++j) {
      int32_t h = H[j], e = E[j];
      H[j] = h1;
      h += query[j] == target[i] ? 1 : -1;
      uint8_t direction = 0;
      if (h < e) { direction = 1; h = e; }
      if (h <= f) { direction = 2; h = f; }
      h1 = h;
      h += gapoe;
      e += gape;
      if (e > h) direction |= 0x08; else e = h;
      h = h1 + gapx;
      E[j] = e;
      f += gape;
      if (f > h) direction |= 0x10; else f = h;
      z[(size_t)i * (size_t)Q + (size_t)j] = direction;
    }
    H[Q] = h1;
    E[Q] = -0x40000000;
  }
  std::vector<std::pair<int, int>> cigar;
  auto push = [&](int op, int length) {
    if (cigar.empty() || cigar.back().first != op) cigar.push_back({op, length});
    else cigar.back().second += length;
  };
  int i = T - 1, j = Q - 1, state = 0;
  while (i >= 0 && j >= 0) {
    const uint32_t tmp = z[(size_t)i * (size_t)Q + (size_t)j];
    if (state == 0 || (tmp & (1u << (state + 2))) == 0) state = (int)(tmp & 7);
    if (state == 0) { push(0, 1); --i; --j; }
    else if (state == 1) { push(2, 1); --i; }
    else { push(1, 1); --j; }
  }
  if (i >= 0) push(2, i + 1);
  else if (j >= 0) push(1, j + 1);
  std::reverse(cigar.begin(), cigar.end());
  std::string out;
  int p1 = 0, p2 = 0;
  for (const auto& item : cigar) {
    if (item.first == 0) {
      for (int k = 0; k < item.second; ++k, ++p1, ++p2) out += query[p1] == target[p2] ? '|' : '.';
    } else {
      (item.first == 1 ? p1 : p2) += item.second;
      out.append(item.second, ' ');
    }
  }
  return out;
}

std::vector<std::pair<int, int>> refBoltzLocalStarts(const std::string& query, const std::string& tmpl) {
  static const int8_t M[27][27] = {
    { 4,-2, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-1,-2,-1,-1,-1,-1, 1, 0, 0, 0,-3,-1,-2,-1,-4},
    {-2, 4,-3, 4, 1,-3,-1, 0,-3,-3, 0,-4,-3, 4,-1,-2, 0,-1, 0,-1,-3,-3,-4,-1,-3, 0,-4},
    { 0,-3, 9,-3,-4,-2,-3,-3,-1,-1,-3,-1,-1,-3,-1,-3,-3,-3,-1,-1, 9,-1,-2,-1,-2,-3,-4},
    {-2, 4,-3, 6, 2,-3,-1,-1,-3,-3,-1,-4,-3, 1,-1,-1, 0,-2, 0,-1,-3,-3,-4,-1,-3, 1,-4},
    {-1, 1,-4, 2, 5,-3,-2, 0,-3,-3, 1,-3,-2, 0,-1,-1, 2, 0, 0,-1,-4,-2,-3,-1,-2, 4,-4},
    {-2,-3,-2,-3,-3, 6,-3,-1, 0, 0,-3, 0, 0,-3,-1,-4,-3,-3,-2,-2,-2,-1, 1,-1, 3,-3,-4},
    { 0,-1,-3,-1,-2,-3, 6,-2,-4,-4,-2,-4,-3, 0,-1,-2,-2,-2, 0,-2,-3,-3,-2,-1,-3,-2,-4},
    {-2, 0,-3,-1, 0,-1,-2, 8,-3,-3,-1,-3,-2, 1,-1,-2, 0, 0,-1,-2,-3,-3,-2,-1, 2, 0,-4},
    {-1,-3,-1,-3,-3, 0,-4,-3, 4, 3,-3, 2, 1,-3,-1,-3,-3,-3,-2,-1,-1, 3,-3,-1,-1,-3,-4},
    {-1,-3,-1,-3,-3, 0,-4,-3, 3, 3,-3, 3, 2,-3,-1,-3,-2,-2,-2,-1,-1, 2,-2,-1,-1,-3,-4},
    {-1, 0,-3,-1, 1,-3,-2,-1,-3,-3, 5,-2,-1, 0,-1,-1, 1, 2, 0,-1,-3,-2,-3,-1,-2, 1,-4},
    {-1,-4,-1,-4,-3, 0,-4,-3, 2, 3,-2, 4, 2,-3,-1,-3,-2,-2,-2,-1,-1, 1,-2,-1,-1,-3,-4},
    {-1,-3,-1,-3,-2, 0,-3,-2, 1, 2,-1, 2, 5,-2,-1,-2, 0,-1,-1,-1,-1, 1,-1,-1,-1,-1,-4},
    {-2, 4,-3, 1, 0,-3, 0, 1,-3,-3, 0,-3,-2, 6,-1,-2, 0, 0, 1, 0,-3,-3,-4,-1,-2, 0,-4},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4},
    {-1,-2,-3,-1,-1,-4,-2,-2,-3,-3,-1,-3,-2,-2,-1, 7,-1,-2,-1,-1,-3,-2,-4,-1,-3,-1,-4},
    {-1, 0,-3, 0, 2,-3,-2, 0,-3,-2, 1,-2, 0, 0,-1,-1, 5, 1, 0,-1,-3,-2,-2,-1,-1, 4,-4},
    {-1,-1,-3,-2, 0,-3,-2, 0,-3,-2, 2,-2,-1, 0,-1,-2, 1, 5,-1,-1,-3,-3,-3,-1,-2, 0,-4},
    { 1, 0,-1, 0, 0,-2, 0,-1,-2,-2, 0,-2,-1, 1,-1,-1, 0,-1, 4, 1,-1,-2,-3,-1,-2, 0,-4},
    { 0,-1,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1,-1, 0,-1,-1,-1,-1, 1, 5,-1, 0,-2,-1,-2,-1,-4},
    { 0,-3, 9,-3,-4,-2,-3,-3,-1,-1,-3,-1,-1,-3,-1,-3,-3,-3,-1,-1, 9,-1,-2,-1,-2,-3,-4},
    { 0,-3,-1,-3,-2,-1,-3,-3, 3, 2,-2, 1, 1,-3,-1,-2,-2,-3,-2, 0,-1, 4,-3,-1,-1,-2,-4},
    {-3,-4,-2,-4,-3, 1,-2,-2,-3,-2,-3,-2,-1,-4,-1,-4,-2,-3,-3,-2,-2,-3,11,-1, 2,-2,-4},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4},
    {-2,-3,-2,-3,-2, 3,-3, 2,-1,-1,-2,-1,-1,-2,-1,-3,-1,-2,-2,-2,-2,-1, 2,-1, 7,-2,-4},
    {-1, 0,-3, 1, 4,-3,-2, 0,-3,-3, 1,-3,-1, 0,-1,-1, 4, 0, 0,-1,-3,-2,-2,-1,-2, 4,-4},
    {-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1},
  };
  const int nA = (int)query.size(), nB = (int)tmpl.size();
  if (nA == 0 || nB == 0) return {};
  const std::vector<int> sA = blastpCodes(query, "the query"), sB = blastpCodes(tmpl, "the template");
  const int GAP = -1000;
  const uint8_t H = 0x1, V = 0x2, D = 0x4, START = 0x8, END = 0x10, DONE = 0x3, NONE = 0x7;
  const size_t width = (size_t)nB + 1;
  auto at = [&](int a, int b) { return (size_t)a * width + (size_t)b; };
  std::vector<uint8_t> trace((size_t)(nA + 1) * width, START);
  std::vector<int> prevRow((size_t)nB + 1, 0), curRow((size_t)nB + 1, 0);
  std::vector<std::pair<int, int>> endCells;
  int maximum = 0;
  for (int i = 1; i <= nA; ++i) {
    curRow[0] = 0;
    for (int j = 1; j <= nB; ++j) {
      int score = prevRow[j - 1] + (int)M[sA[i - 1]][sB[j - 1]];
      uint8_t t = D;
      if (i < nA && j < nB) {
        int temp = curRow[j - 1] + GAP;
        if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
        temp = prevRow[j] + GAP;
        if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
      }
      if (score <= 0) {
        score = 0;
        if (i < nA && j < nB) t = START;
      } else if ((t & D) && score >= maximum) {
        if (score > maximum) { maximum = score; endCells.clear(); }
        endCells.push_back({i, j});
      }
      trace[at(i, j)] = t;
      if (score > maximum) maximum = score;
      curRow[j] = score;
    }
    std::swap(prevRow, curRow);
  }
  if (maximum == 0 || endCells.empty()) return {};
  for (const auto& ec : endCells) trace[at(ec.first, ec.second)] |= END;
  std::vector<uint8_t> path((size_t)(nA + 1) * width, 1);
  for (int a = 1; a <= nA; ++a) {
    for (int b = 1; b <= nB; ++b) {
      uint8_t t = trace[at(a, b)];
      if (!path[at(a - 1, b - 1)]) t &= (uint8_t)~D;
      if (!path[at(a, b - 1)]) t &= (uint8_t)~H;
      if (!path[at(a - 1, b)]) t &= (uint8_t)~V;
      if (t & (START | H | V | D)) path[at(a, b)] = (t & END) ? 0 : 1;
      else { path[at(a, b)] = 0; t = 0; }
      trace[at(a, b)] = t;
    }
  }
  std::fill(path.begin(), path.end(), 0);
  std::vector<std::pair<int, int>> starts;
  int iA = 0, iB = 0;
  for (;;) {
    if (path[0] == DONE || path[0] == NONE) break;
    int a = iA, b = iB;
    uint8_t t = 0;
    uint8_t p = path[at(a, b)];
    if (p) {
      for (;;) {
        if (p == H) {
          t = trace[at(a, ++b)];
          if (t & V) { path[at(--a, b)] = V; break; }
          if (t & D) { --a; --b; path[at(a, b)] = D; break; }
        } else if (p == V) {
          t = trace[at(++a, b)];
          if (t & D) { --a; --b; path[at(a, b)] = D; break; }
        } else { ++a; ++b; }
        p = path[at(a, b)];
        if (!p) break;
      }
    }
    if (p) t = trace[at(a, b)];
    else {
      bool found = false;
      for (;;) {
        if (b < nB) ++b;
        else if (a < nA) { ++a; b = 0; }
        else break;
        t = trace[at(a, b)];
        if (t & END) { t &= D; found = true; break; }
      }
      if (!found) { path[0] = DONE; break; }
      path[at(a, b)] = 0;
    }
    for (;;) {
      if (t & H) { --b; path[at(a, b)] = H; }
      else if (t & V) { --a; path[at(a, b)] = V; }
      else if (t & D) { --a; --b; path[at(a, b)] = D; }
      else if (t & START) { iA = a; iB = b; starts.push_back({a, b}); break; }
      else throw std::runtime_error("refBoltzLocalStarts: no start");
      t = trace[at(a, b)];
    }
  }
  return starts;
}

std::vector<std::pair<int, int>> refAlignPositions(const std::string& a, const std::string& b) {
  const int n = (int)a.size(), m = (int)b.size();
  if (n == 0 || m == 0) return {};
  constexpr int OPEN = 12, EXTEND = 1;
  const auto& lut = blosum62Lut();
  const int W = m + 1;
  std::vector<int> score((size_t)(n + 1) * (size_t)W, 0);
  std::vector<int> up((size_t)(n + 1) * (size_t)W, 0);
  std::vector<int> left((size_t)(n + 1) * (size_t)W, 0);
  std::vector<uint8_t> tb((size_t)n * (size_t)m, 0);
  int bestScore = 0, bestI = 0, bestJ = 0;
  for (int i = 1; i <= n; ++i) {
    const int ai = lut[(unsigned char)a[(size_t)i - 1]];
    for (int j = 1; j <= m; ++j) {
      const int bi = lut[(unsigned char)b[(size_t)j - 1]];
      const int sub = (ai >= 0 && bi >= 0) ? (int)BLOSUM62_TABLE[ai][bi]
                                           : (ai >= 0 ? -1 : (b[(size_t)j - 1] == a[(size_t)i - 1] ? 1 : -1));
      const int uOpen = score[(size_t)(i - 1) * (size_t)W + (size_t)j] - OPEN;
      const int uExt = up[(size_t)(i - 1) * (size_t)W + (size_t)j] - EXTEND;
      const int u = uOpen >= uExt ? uOpen : uExt;
      up[(size_t)i * (size_t)W + (size_t)j] = u;
      const int lOpen = score[(size_t)i * (size_t)W + (size_t)(j - 1)] - OPEN;
      const int lExt = left[(size_t)i * (size_t)W + (size_t)(j - 1)] - EXTEND;
      const int l = lOpen >= lExt ? lOpen : lExt;
      left[(size_t)i * (size_t)W + (size_t)j] = l;
      const int d = score[(size_t)(i - 1) * (size_t)W + (size_t)(j - 1)] + sub;
      int s = d > 0 ? d : 0;
      if (u > s) s = u;
      if (l > s) s = l;
      uint8_t dir = 0;
      if (s > 0) {
        if (s == d) dir = 1;
        else if (s == u) dir = 2;
        else dir = 3;
      }
      tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] = (uint8_t)(dir | (u == uOpen ? 4u : 0u) | (l == lOpen ? 8u : 0u));
      score[(size_t)i * (size_t)W + (size_t)j] = s;
      if (s > bestScore) { bestScore = s; bestI = i; bestJ = j; }
    }
  }
  std::vector<std::pair<int, int>> pairs;
  int i = bestI, j = bestJ;
  while (i > 0 && j > 0) {
    const uint8_t c = tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)];
    const uint8_t dir = c & 3u;
    if (dir == 0) break;
    if (dir == 1) { pairs.push_back({i - 1, j - 1}); --i; --j; }
    else if (dir == 2) { while (!(tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] & 4u)) --i; --i; }
    else { while (!(tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] & 8u)) --j; --j; }
  }
  std::reverse(pairs.begin(), pairs.end());
  return pairs;
}

// -------------------- Synthetic mmCIF helper --------------------

std::string res3FromAa(char c) {
  static const char* kMap[26] = {
      "ALA","ASX","CYS","ASP","GLU","PHE","GLY","HIS","ILE","UNK",
      "LYS","LEU","MET","ASN","PYL","PRO","GLN","ARG","SER","THR",
      "SEC","VAL","TRP","UNK","TYR","GLX"};
  if (c >= 'A' && c <= 'Z') return kMap[c - 'A'];
  return "ALA";
}

std::string makeCif(const std::vector<std::pair<std::string, std::string>>& chains,
                    bool withPolySeq = true, bool crlf = false, bool trailingNl = true,
                    double coordOffset = 0.0) {
  std::ostringstream o;
  const std::string nl = crlf ? "\r\n" : "\n";
  o << "data_test" << nl;
  if (withPolySeq) {
    o << "loop_" << nl
      << "_entity_poly_seq.entity_id" << nl
      << "_entity_poly_seq.num" << nl
      << "_entity_poly_seq.mon_id" << nl;
    for (size_t ci = 0; ci < chains.size(); ++ci) {
      for (size_t r = 0; r < chains[ci].second.size(); ++r) {
        o << (ci + 1) << " " << (r + 1) << " " << res3FromAa(chains[ci].second[r]) << nl;
      }
    }
  }
  o << "loop_" << nl
    << "_atom_site.group_PDB" << nl
    << "_atom_site.id" << nl
    << "_atom_site.label_atom_id" << nl
    << "_atom_site.label_alt_id" << nl
    << "_atom_site.label_comp_id" << nl
    << "_atom_site.label_asym_id" << nl
    << "_atom_site.label_entity_id" << nl
    << "_atom_site.label_seq_id" << nl
    << "_atom_site.pdbx_PDB_ins_code" << nl
    << "_atom_site.Cartn_x" << nl
    << "_atom_site.Cartn_y" << nl
    << "_atom_site.Cartn_z" << nl
    << "_atom_site.occupancy" << nl
    << "_atom_site.auth_seq_id" << nl
    << "_atom_site.auth_comp_id" << nl
    << "_atom_site.auth_asym_id" << nl
    << "_atom_site.auth_atom_id" << nl
    << "_atom_site.pdbx_PDB_model_num" << nl;
  int aid = 1;
  static const char* kAtoms[5] = {"N", "CA", "C", "O", "CB"};
  for (size_t ci = 0; ci < chains.size(); ++ci) {
    const std::string& ch = chains[ci].first;
    const std::string& seq = chains[ci].second;
    for (size_t r = 0; r < seq.size(); ++r) {
      const std::string rn = res3FromAa(seq[r]);
      const int nAt = (seq[r] == 'G') ? 4 : 5;
      for (int a = 0; a < nAt; ++a) {
        const double x = coordOffset + (double)ci * 30.0 + (double)r * 3.8 + (double)a * 0.6;
        const double y = (double)(r % 7) * 1.1 + (double)a * 0.4;
        const double z = (double)((r + a) % 5) * 0.9;
        o << "ATOM " << aid++ << " " << kAtoms[a] << " . " << rn << " " << ch << " " << (ci + 1)
          << " " << (r + 1) << " ? " << x << " " << y << " " << z << " 1.00 " << (r + 1)
          << " " << rn << " " << ch << " " << kAtoms[a] << " 1" << nl;
      }
    }
  }
  std::string s = o.str();
  if (!trailingNl) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
  }
  return s;
}

std::string randomSeq(std::mt19937& rng, int len, const char* alphabet = "ACDEFGHIKLMNPQRSTVWY") {
  const size_t n = std::strlen(alphabet);
  std::uniform_int_distribution<size_t> dist(0, n - 1);
  std::string s;
  s.reserve((size_t)len);
  for (int i = 0; i < len; ++i) s.push_back(alphabet[dist(rng)]);
  return s;
}

// -------------------- Test sections --------------------

void testRowTokenizers() {
  std::mt19937 rng(1337);
  std::vector<std::string_view> ref;
  std::string_view stackBuf[64];
  std::vector<std::string_view> fb;
  const char* toks[] = {"ATOM", "12345", "CA", ".", "ALA", "A", "1", "?", "12.345", "-6.789", "0.000", "1.00", "'C1''", "\"A B\""};
  for (int iter = 0; iter < 300; ++iter) {
    std::string line;
    const int nToks = (iter < 10) ? iter : (iter == 10 ? 70 : (int)(rng() % 28));
    const bool allowQuotes = (iter % 7 == 0);
    for (int t = 0; t < nToks; ++t) {
      if (t > 0 || (rng() % 3 == 0)) {
        const int sp = 1 + (int)(rng() % 4);
        for (int s = 0; s < sp; ++s) line.push_back((rng() % 5 == 0) ? '\t' : ' ');
      }
      if (iter % 5 == 1 && t == 3) {
        // Long token spanning > 32 bytes (multiple AVX2 lanes)
        line.append(40, 'X');
      } else {
        const int pick = (int)(rng() % (allowQuotes ? 14 : 12));
        line.append(toks[pick]);
      }
    }
    if (rng() % 3 == 0) line.push_back('\r');
    cif_detail::splitFields(line, ref);

    size_t cntS = 0, cntA = 0;
    const auto* ptrS = cif_detail::splitFieldsRow(line, stackBuf, 64, fb, cntS, false);
    check(cntS == ref.size(), "splitFieldsRow(scalar) count mismatch");
    for (size_t i = 0; i < cntS; ++i) check(ptrS[i] == ref[i], "splitFieldsRow(scalar) token mismatch");

    const auto* ptrA = cif_detail::splitFieldsRow(line, stackBuf, 64, fb, cntA, true);
    check(cntA == ref.size(), "splitFieldsRow(avx2) count mismatch");
    for (size_t i = 0; i < cntA; ++i) check(ptrA[i] == ref[i], "splitFieldsRow(avx2) token mismatch");

    // Verify extractAtomRowKeysScalar and extractAtomRowKeysAvx2 across varied column indices including colA==colB and -1
    const int colPairs[][2] = {{-1, -1}, {0, 0}, {0, 5}, {5, 0}, {15, 17}, {17, 2}, {25, 26}};
    for (const auto& cp : colPairs) {
      std::string_view sA, sB;
      size_t sCnt = 0;
      const bool sOk = cif_detail::extractAtomRowKeysScalar(line, cp[0], cp[1], sA, sB, sCnt);
      if (sOk) {
        check(sCnt == ref.size(), "extractAtomRowKeysScalar count mismatch");
        if (cp[0] >= 0 && (size_t)cp[0] < ref.size()) check(sA == ref[(size_t)cp[0]], "extractScalar colA mismatch");
        if (cp[1] >= 0 && (size_t)cp[1] < ref.size()) check(sB == ref[(size_t)cp[1]], "extractScalar colB mismatch");
      }
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      if (templatesHasAvx2()) {
        std::string_view aA, aB;
        size_t aCnt = 0;
        const bool aOk = cif_detail::extractAtomRowKeysAvx2(line, cp[0], cp[1], aA, aB, aCnt);
        check(aOk == sOk, "extractAtomRowKeysAvx2 vs scalar quote-flag mismatch");
        if (aOk) {
          check(aCnt == ref.size(), "extractAtomRowKeysAvx2 count mismatch");
          if (cp[0] >= 0 && (size_t)cp[0] < ref.size()) check(aA == ref[(size_t)cp[0]], "extractAvx2 colA mismatch");
          if (cp[1] >= 0 && (size_t)cp[1] < ref.size()) check(aB == ref[(size_t)cp[1]], "extractAvx2 colB mismatch");
        }
      }
#endif
    }
  }
  // Exact boundary test: single-char tokens right at offsets 31 and 32
  {
    std::string line(30, ' ');
    line += " A B C";
    std::vector<std::string_view> ref2;
    cif_detail::splitFields(line, ref2);
    check(ref2.size() == 3 && ref2[0] == "A" && ref2[1] == "B" && ref2[2] == "C", "boundary ref");
    std::string_view a, b; size_t cnt = 0;
    check(cif_detail::extractAtomRowKeysScalar(line, 0, 1, a, b, cnt) && cnt == 3 && a == "A" && b == "B", "scalar boundary 31");
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
    if (templatesHasAvx2()) {
      check(cif_detail::extractAtomRowKeysAvx2(line, 0, 1, a, b, cnt) && cnt == 3 && a == "A" && b == "B", "avx2 boundary 31");
    }
#endif
  }
}

void testCifParsingEdgeCases() {
  clearTemplateCaches();
  std::vector<std::pair<std::string, std::string>> cases;

  // 1. Multi-data_ block where block 1 has only poly_seq and block 2 has _atom_site + post-_atom_site poly_seq + model 2
  cases.push_back({"multi_data_post_polyseq_model2",
      "data_header_only\n"
      "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      "1 1 TRP\n"
      "data_real\n"
      ";\ndata_fake\nloop_\n_atom_site.group_PDB\n_entity_poly_seq.num\n;\n"
      "loop_\n"
      "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
      "HETATM O . HOH Z 9 . 0.0 0.0 0.0 1.0 1 Z 1\n"
      "ATOM N . ALA A 1 1 NaN 0.0 0.0 1.0 1 A 1\n"
      "ATOM N A ALA A 1 1 1.0 2.0 3.0 0.4 1 A 1\n"
      "ATOM N B ALA A 1 1 4.0 5.0 6.0 0.6 1 A 1\n"
      "ATOM CA A ALA A 1 1 1.5 2.5 3.5 0.4 1 A 1\n"
      "ATOM CA B ALA A 1 1 4.5 5.5 6.5 0.6 1 A 1\n"
      "ATOM C . ALA A 1 1 2.0 3.0 4.0 1.0 1 A 1\n"
      "ATOM N . GLY B 2 1 10.0 11.0 12.0 1.0 1 B 1\n"
      "HETATM SE . MSE A 1 2 5.0 6.0 7.0 1.0 2 A 1\n"
      "HETATM N . MSE A 1 2 5.2 6.2 7.2 1.0 2 A 1\n"
      "HETATM CA . SEP A 1 3 8.0 9.0 10.0 1.0 3 A 1\n"
      "ATOM N . VAL A 1 1 99.0 99.0 99.0 1.0 1 A 2\n"
      "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      "1 1 ALA\n1 1 GLY\n1 3 SEP\n1 2 MSE\n1 2 TYR\n1 4 SER\n"
      "2 1 GLY\n"
      "data_trailing\n"
      "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      "1 99 TRP\n"});

  // 2. Adjacent loops (no blank line), out-of-order & multi-loop poly_seq duplicates, quoted atom name 'C1'', no trailing newline
  cases.push_back({"adjacent_loops_quoted_no_nl",
      "data_adj\n"
      "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      "1 10 ALA\n1 5 GLY\n1 10 TRP\n1 5 CYS\n1 12 VAL\n1 5 MET\n"
      "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      "1 5 SER\n1 1 THR\n1 5 PRO\n"
      "loop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "ATOM 'C1'' ALA A 1 1 1.0 2.0 3.0\n"
      "ATOM CA ALA A 1 1 2.0 3.0 4.0\n"
      "ATOM N GLY A 1 5 3.0 4.0 5.0"});

  // 3. No poly_seq with ACE cap + non-finite + CRLF
  cases.push_back({"no_polyseq_ace_crlf",
      "data_nopoly\r\n"
      "loop_\r\n_atom_site.group_PDB\r\n_atom_site.label_atom_id\r\n_atom_site.label_comp_id\r\n"
      "_atom_site.auth_asym_id\r\n_atom_site.label_asym_id\r\n_atom_site.label_seq_id\r\n"
      "_atom_site.Cartn_x\r\n_atom_site.Cartn_y\r\n_atom_site.Cartn_z\r\n"
      "HETATM CH3 ACE A A 1 0.0 0.0 0.0\r\n"
      "ATOM CA ALA A A 2 1.0 2.0 3.0\r\n"
      "ATOM CA GLY A A 3 1e39 2.0 3.0\r\n"
      "ATOM CA VAL A A 4 4.0 5.0 6.0\r\n"});

  // 4. Single-line `loop_ _entity_poly_seq.num` (#172)
  cases.push_back({"single_line_loop_polyseq",
      "data_172\n"
      "loop_ _entity_poly_seq.num\n"
      "loop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.auth_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "ATOM CA ALA A 5 1.0 2.0 3.0\n"});

  // 5. >64 columns in _atom_site
  {
    std::ostringstream o;
    o << "data_wide\nloop_\n";
    for (int c = 0; c < 62; ++c) o << "_atom_site.extra_" << c << "\n";
    o << "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      << "_atom_site.auth_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n";
    for (int c = 0; c < 62; ++c) o << "x ";
    o << "ATOM CA ALA W 1 1.25 2.50 3.75\n";
    cases.push_back({"wide_70_cols", o.str()});
  }

  // 6. Semicolon text field with blank line inside _entity_poly_seq loop body before _atom_site
  cases.push_back({"polyseq_semicolon_blank_line",
      "data_semi_poly\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n_entity_poly_seq.note\n"
      "1 1 GLY\n"
      ";note\n"
      "\n"
      "more\n"
      ";\n"
      "loop_\n"
      "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.auth_asym_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "ATOM N GLY A A 1 1 1 0.0 0.0 0.0\n"
      "ATOM CA GLY A A 1 1 1 1.4 0.0 0.0\n"
      "ATOM C GLY A A 1 1 1 2.0 1.2 0.0\n"});

  // 7. Semicolon text field inside _entity_poly_seq containing '#' and 'data_' lines
  cases.push_back({"polyseq_semicolon_data_comment",
      "data_semi_poly2\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n_entity_poly_seq.note\n"
      "1 1 ALA ok\n"
      "1 2 GLY\n"
      ";note\n"
      "# comment inside text field\n"
      "data_fake\n"
      "more\n"
      ";\n"
      "loop_\n"
      "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.auth_asym_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "ATOM CA ALA A A 1 1 1 1.0 2.0 3.0\n"
      "ATOM CA GLY A A 1 2 2 4.0 5.0 6.0\n"});

  // 8. Semicolon text field with blank line inside _atom_site loop body followed by _entity_poly_seq & data_trailing
  cases.push_back({"atom_site_semicolon_blank_line",
      "data_semi_atom\n"
      "loop_\n"
      "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.auth_asym_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "_atom_site.note\n"
      "ATOM N GLY A A 1 1 1 0.0 0.0 0.0 ok\n"
      "ATOM CA GLY A A 1 1 1 1.4 0.0 0.0 ok\n"
      "ATOM C GLY A A 1 1 1 2.0 1.2 0.0\n"
      ";note\n"
      "\n"
      "more\n"
      ";\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      "1 1 GLY\n"
      "1 2 ALA\n"
      "data_trailing\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
      "1 99 TRP\n"});

  // 9. data_1 has _entity_poly_seq with ';' blank-line field; data_2 has _atom_site with no _entity_poly_seq
  cases.push_back({"data1_polyseq_semi_then_data2_atoms",
      "data_first\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n_entity_poly_seq.note\n"
      "1 1 TRP\n"
      ";note\n\nmore\n;\n"
      "data_second\n"
      "loop_\n"
      "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.auth_asym_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "ATOM CA VAL A A 5 1.0 2.0 3.0\n"});

  // 10. Unclosed ';' text field at EOF inside _entity_poly_seq
  cases.push_back({"polyseq_semicolon_unclosed_eof",
      "data_unclosed\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n_entity_poly_seq.note\n"
      "1 1 GLY\n"
      ";unclosed\n\ntrailing"});

  for (const auto& [name, text] : cases) {
    // Check parseCifPolySeq directly
    const auto gotPoly = parseCifPolySeq(text);
    const auto wantPoly = refParseCifPolySeq(text);
    check(gotPoly == wantPoly, name + ": parseCifPolySeq mismatch");

    // Check residuesFromCif across chains and policies (both cold and warm)
    const std::vector<std::string> chainList = {"", "A", "B", "W", "MISSING"};
    for (int polBits = 0; polBits < 8; ++polBits) {
      TemplatePolicy pol;
      pol.altlocFirst = (polBits & 1) != 0;
      pol.seqres = (polBits & 2) != 0;
      pol.boltzOffsets = (polBits & 4) != 0;
      for (const auto& ch : chainList) {
        const std::string* cp = ch.empty() ? nullptr : &ch;
        clearTemplateCaches();
        const auto cold = residuesFromCif(text, cp, pol);
        const auto warm = residuesFromCif(text, cp, pol);
        const auto want = refResiduesFromCif(text, cp, pol);
        compareStructures(cold, want, name + "/cold/" + ch);
        compareStructures(warm, want, name + "/warm/" + ch);
      }
    }
  }
}

void testGemmiMatchStringFuzz() {
  std::mt19937 rng(2026);
  const std::vector<std::string> stdNames = {
      "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
      "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
  auto makeRes = [](const std::string& name, double x, bool withAtoms) {
    TemplateResidue r;
    r.resName = name;
    if (withAtoms) {
      r.atoms.push_back({"N", {x - 0.5, 0.0, 0.0}});
      r.atoms.push_back({"CA", {x, 0.0, 0.0}});
      r.atoms.push_back({"C", {x + 0.5, 0.0, 0.0}});
    }
    return r;
  };

  // Edge case 1: exact identity across boundary lengths
  for (int len : {0, 1, 2, 15, 16, 17, 31, 32, 33, 64, 128}) {
    std::vector<std::string> full;
    std::vector<TemplateResidue> res;
    for (int i = 0; i < len; ++i) {
      const std::string& nm = stdNames[(size_t)(rng() % 20)];
      full.push_back(nm);
      res.push_back(makeRes(nm, (double)i * 1.5, true));
    }
    check(gemmiMatchString(full, res) == refGemmiMatchString(full, res),
          "gemmi exact identity len=" + std::to_string(len));
  }

  // Edge case 2: 255 distinct vs 256 distinct (both identical and non-identical)
  {
    std::vector<std::string> full255, full256;
    std::vector<TemplateResidue> res255, res256;
    for (int i = 0; i < 10; ++i) {
      full255.push_back(stdNames[(size_t)i]); res255.push_back(makeRes(stdNames[(size_t)i], (double)i * 2.0, true));
      full256.push_back(stdNames[(size_t)i]); res256.push_back(makeRes(stdNames[(size_t)i], (double)i * 2.0, true));
    }
    for (int i = 0; i < 245; ++i) {
      std::string nm = "X" + std::to_string(i);
      full255.push_back(nm); res255.push_back(makeRes(nm, (double)(i + 10) * 2.0, true));
      full256.push_back(nm); res256.push_back(makeRes(nm, (double)(i + 10) * 2.0, true));
    }
    full256.push_back("X245"); res256.push_back(makeRes("X245", 520.0, true));
    check(gemmiMatchString(full255, res255) == std::string(255, '|'), "gemmi 255 distinct identical");
    check(gemmiMatchString(full256, res256).empty(), "gemmi 256 distinct identical must return empty");
    res255.pop_back();
    res256.pop_back();
    check(gemmiMatchString(full255, res255) == refGemmiMatchString(full255, res255), "gemmi 255 distinct non-identical");
    check(gemmiMatchString(full256, res256).empty(), "gemmi 256 distinct non-identical must return empty");
  }

  // Edge case 3: exact Q + T == 8000 (int16_t AVX2 boundary) and 8001 (int32_t fallback boundary)
  for (int Q : {7998, 7999}) {
    std::vector<std::string> full((size_t)Q, "ALA");
    full[0] = "GLY";
    full[(size_t)Q / 2] = "TRP";
    full[(size_t)Q - 1] = "VAL";
    std::vector<TemplateResidue> res = {makeRes("GLY", 0.0, true), makeRes("VAL", 10.0, true)};
    const std::string got = gemmiMatchString(full, res);
    const std::string want = refGemmiMatchString(full, res);
    check(got == want, "gemmi Q+T boundary Q=" + std::to_string(Q));
  }
  // Multi-row large negative/gap-mix check still inside int16_t path
  {
    const int Q = 2000, T = 10;
    std::vector<std::string> full((size_t)Q);
    for (int i = 0; i < Q; ++i) full[(size_t)i] = stdNames[(size_t)(i % 20)];
    std::vector<TemplateResidue> res;
    for (int i = 0; i < T; ++i) res.push_back(makeRes(stdNames[(size_t)((i * 3) % 20)], (double)i * (i % 2 ? 1.5 : 9.0), true));
    check(gemmiMatchString(full, res) == refGemmiMatchString(full, res), "gemmi 2000x10 boundary");
  }

  // Random fuzz across lengths 0..180 with mixed connectivity and gaps/mismatches
  for (int tc = 0; tc < 80; ++tc) {
    const int Q = (tc < 12) ? (tc == 0 ? 0 : (tc == 1 ? 1 : 14 + tc)) : (int)(rng() % 160);
    std::vector<std::string> full((size_t)Q);
    for (int i = 0; i < Q; ++i) {
      full[(size_t)i] = (rng() % 15 == 0) ? "MSE" : stdNames[(size_t)(rng() % 20)];
    }
    std::vector<TemplateResidue> res;
    double x = 0.0;
    for (int i = 0; i < Q; ++i) {
      const uint32_t r = rng() % 10;
      if (r == 0) { x += 10.0; continue; }  // deletion -> break connection
      std::string nm = (r == 1) ? stdNames[(size_t)(rng() % 20)] : full[(size_t)i];
      const bool conn = (rng() % 4 != 0);
      x += conn ? 1.5 : 8.0;
      res.push_back(makeRes(nm, x, rng() % 10 != 0));
      if (r == 2) {
        x += 1.5;
        res.push_back(makeRes(stdNames[(size_t)(rng() % 20)], x, true));  // insertion
      }
    }
    const std::string got = gemmiMatchString(full, res);
    const std::string want = refGemmiMatchString(full, res);
    check(got == want, "gemmi fuzz mismatch tc=" + std::to_string(tc));
  }
}

void testBoltzAndBlosumAlignFuzz() {
  std::mt19937 rng(4242);
  // 1. High-score (>1000 triggering gap-active boltzFullRowAvx2I16 with H/V/D ties)
  {
    std::string base = randomSeq(rng, 260);
    std::string q = base.substr(0, 120) + "W" + base.substr(120);
    std::string t = base.substr(0, 120) + base.substr(121);
    check(boltzLocalStarts(q, t) == refBoltzLocalStarts(q, t), "boltz high-score gap-active");
  }
  // 2. Multiple optimal end cells & tie branches (forces full pruning + PathGenerator)
  {
    std::string motif = "WWWWWWWWWW";
    std::string q = motif + "AAAAA" + motif + "CCCCC" + motif;
    std::string t = "GG" + motif + "TT" + motif;
    check(boltzLocalStarts(q, t) == refBoltzLocalStarts(q, t), "boltz multi-end ties");
    // Repeat with high score > 1000 so H/V gaps also compete!
    std::string bigMotif(110, 'W');
    std::string q2 = bigMotif + "A" + bigMotif;
    std::string t2 = bigMotif + "G" + bigMotif;
    check(boltzLocalStarts(q2, t2) == refBoltzLocalStarts(q2, t2), "boltz multi-end high-score");
  }
  // 3. Zero score
  check(boltzLocalStarts("AAAAAAAA", "WWWWWWWW").empty(), "boltz zero score");
  // 4. Random fuzz across boundary lengths (0, 1, 15, 16, 17, 31, 32, 33, 64, up to 240)
  const char* blastpAlpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ*";
  for (int tc = 0; tc < 60; ++tc) {
    const int nA = (tc < 10) ? (tc == 0 ? 0 : (tc == 1 ? 1 : 13 + tc)) : (1 + (int)(rng() % 180));
    const int nB = (tc < 10) ? (tc == 0 ? 5 : (tc == 1 ? 1 : 14 + tc)) : (1 + (int)(rng() % 180));
    std::string q = randomSeq(rng, nA, tc % 5 == 0 ? blastpAlpha : "ACDEFGHIKLMNPQRSTVWY");
    std::string t = (tc % 3 == 0 && nA > 20)
        ? (q.substr(0, (size_t)std::min(nA, nB) / 2) + randomSeq(rng, std::max(0, nB - std::min(nA, nB) / 2)))
        : randomSeq(rng, nB, tc % 5 == 0 ? blastpAlpha : "ACDEFGHIKLMNPQRSTVWY");
    check(boltzLocalStarts(q, t) == refBoltzLocalStarts(q, t), "boltz fuzz tc=" + std::to_string(tc));
    check(alignPositions(q, t) == refAlignPositions(q, t), "alignPositions fuzz tc=" + std::to_string(tc));
  }
  // 5. Invalid alphabet error parity
  {
    bool threw = false;
    try { (void)boltzLocalStarts("ACDE!", "ACDE"); }
    catch (const std::runtime_error& e) {
      threw = true;
      check(std::string(e.what()).find("the query") != std::string::npos, "boltz bad query err text");
    }
    check(threw, "boltz bad query must throw");
  }
  // 6. int16_t -> int32_t overflow-safe fallback gates:
  //    boltzLocalStarts: min(nA, nB) == 2900 (int16_t, max score 31900) vs 2901 (int32_t, max score 31911)
  //    alignPositions:   min(n, m) == 2500 (int16_t, max score 27500) vs 2501 (int32_t, max score 27511)
  for (int len : {2900, 2901}) {
    std::string w((size_t)len, 'W');
    const auto stExact = boltzLocalStarts(w, w);
    check(stExact.size() == 1 && stExact[0].first == 0 && stExact[0].second == 0,
          "boltz gate exact all-W len=" + std::to_string(len));
    std::string wMis = w;
    wMis[(size_t)len / 2] = 'A';
    const auto stMis = boltzLocalStarts(w, wMis);
    check(stMis.size() == 1 && stMis[0].first == 0 && stMis[0].second == 0,
          "boltz gate mismatch len=" + std::to_string(len));
  }
  for (int len : {2500, 2501}) {
    std::string w((size_t)len, 'W');
    const auto ap = alignPositions(w, w);
    check((int)ap.size() == len && ap.front().first == 0 && ap.front().second == 0 &&
              ap.back().first == len - 1 && ap.back().second == len - 1,
          "alignPositions gate exact all-W len=" + std::to_string(len));
  }
}

void testSparseBoltz2Parity() {
  std::mt19937 rng(9999);
  for (int N : {1, 7, 8, 9, 15, 16, 17, 64, 130, 520}) {
    TemplateSlot slot;
    slot.slots = NUM_DENSE;
    slot.aatype.assign((size_t)N, GAP_AATYPE);
    slot.atomPositions.assign((size_t)N * NUM_DENSE * 3, 0.0f);
    slot.atomMask.assign((size_t)N * NUM_DENSE, 0.0f);
    const int coveredN = (N > 10) ? (N * 3 / 4) : N;  // leave tail uncovered (like a binder!) to test zeroGeom
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    for (int i = 0; i < coveredN; ++i) {
      const int aa = (int)(rng() % 21);
      slot.aatype[(size_t)i] = aa;
      const auto bb = backboneSlots(aa);
      const int cb = (aa == 7) ? bb[1] : bb[2] + 2;
      for (int s : {bb[0], bb[1], bb[2], cb < NUM_DENSE ? cb : bb[1]}) {
        if (rng() % 11 == 0) continue;  // sparse missing atoms
        slot.atomMask[(size_t)i * NUM_DENSE + (size_t)s] = 1.0f;
        const size_t base = ((size_t)i * NUM_DENSE + (size_t)s) * 3;
        slot.atomPositions[base + 0] = dist(rng);
        slot.atomPositions[base + 1] = dist(rng);
        slot.atomPositions[base + 2] = dist(rng);
      }
    }
    std::vector<float> mask((size_t)N * (size_t)N, 0.0f);
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < N; ++j) {
        if (i < coveredN && j < coveredN) mask[(size_t)i * (size_t)N + (size_t)j] = 1.0f;
        else if (i >= coveredN && j >= coveredN) mask[(size_t)i * (size_t)N + (size_t)j] = (i == j) ? 0.5f : 0.0f;
      }
    }
    // Reference: dense boltz2Rows + sparseRows
    const FusedRows dense = boltz2Rows(slot, mask, N);
    std::vector<int> refIdx;
    std::vector<float> refVal;
    int refK = 0;
    sparseRows([&](size_t r, std::vector<float>& row) { dense.fill((int)(r / (size_t)N), (int)(r % (size_t)N), row); },
               (size_t)N * (size_t)N, dense.width, refIdx, refVal, refK);

    std::vector<int> gotIdx;
    std::vector<float> gotVal;
    int gotK = 0;
    sparseBoltz2Rows(slot, mask, N, gotIdx, gotVal, gotK);

    check(gotK == refK, "sparseBoltz2 K mismatch N=" + std::to_string(N));
    check(gotIdx == refIdx, "sparseBoltz2 idx mismatch N=" + std::to_string(N));
    check(gotVal.size() == refVal.size(), "sparseBoltz2 val size mismatch N=" + std::to_string(N));
    for (size_t p = 0; p < gotVal.size(); ++p) {
      check(f32Bits(gotVal[p]) == f32Bits(refVal[p]),
            "sparseBoltz2 0-ULP val mismatch N=" + std::to_string(N) + " p=" + std::to_string(p));
    }
  }
}

void testCacheInvalidationEvictionConcurrency() {
  clearTemplateCaches();
  TempFileGuard tmp;

  // 1. Missing file exact error parity + errno preservation + directory parity
  {
    const std::string missing = "nonexistent_tca_parity_987654321.cif";
    std::string eRef, eOpt;
    try { (void)readFile(missing); } catch (const std::exception& e) { eRef = e.what(); }
    errno = EINVAL;
    try { (void)readTemplateFileCached(missing); } catch (const std::exception& e) { eOpt = e.what(); }
    check(eRef == eOpt && !eRef.empty(), "readTemplateFileCached missing-file error mismatch");

    bool dirRefThrew = false, dirOptThrew = false;
    std::string dirRefVal, dirOptVal, dirRefErr, dirOptErr;
    try { dirRefVal = readFile("."); } catch (const std::exception& e) { dirRefThrew = true; dirRefErr = e.what(); }
    try { dirOptVal = *readTemplateFileCached("."); } catch (const std::exception& e) { dirOptThrew = true; dirOptErr = e.what(); }
    check(dirRefThrew == dirOptThrew && dirRefErr == dirOptErr && dirRefVal == dirOptVal,
          "readTemplateFileCached directory parity mismatch");
  }

  // 2. Immediate same-size overwrite (<1ms) MUST return fresh content (TOCTOU guard) + errno preserved
  {
    const std::string p = tmp.makePath("toctou");
    const std::string c1 = makeCif({{"A", "ACDEFYHIKL"}});
    const std::string c2 = makeCif({{"A", "MNPQRSTVWY"}});
    check(c1.size() == c2.size(), "same-size CIF precondition");
    tmp.writeText(p, c1);
    errno = ENOENT;
    auto r1 = readTemplateFileCached(p);
    check(errno == ENOENT, "errno must be preserved after readTemplateFileCached");
    check(*r1 == c1, "first read matches c1");
    // Re-read unchanged fresh file: byte-identical reuse keeps same shared_ptr
    auto r1b = readTemplateFileCached(p);
    check(r1b.get() == r1.get(), "identical fresh re-read should reuse shared_ptr");
    // Immediately overwrite with SAME byte length!
    tmp.writeText(p, c2);
    auto r2 = readTemplateFileCached(p);
    check(*r2 == c2, "immediate same-size overwrite must return fresh c2");
    check(r2.get() != r1.get(), "modified file must return new shared_ptr");
  }

  // 2b. Freshly-read file overwritten in place (same size, same timestamp tick) MUST NOT serve stale content >2s later
  {
    clearTemplateCaches();
    const std::string p = tmp.makePath("same_tick_stale");
    const std::string c1 = makeCif({{"A", "ACDEFYHIKL"}});
    const std::string c2 = makeCif({{"A", "MNPQRSTVWY"}});
    check(c1.size() == c2.size(), "same_tick_stale precondition");
    tmp.writeText(p, c1);
    auto r1 = readTemplateFileCached(p);
    check(*r1 == c1, "same_tick_stale initial read");
    // Overwrite in place without unlinking so inode stays identical within the same timestamp tick.
    {
      FILE* fp = std::fopen(p.c_str(), "r+b");
      check(fp != nullptr, "same_tick_stale fopen r+b");
      const size_t wr = std::fwrite(c2.data(), 1, c2.size(), fp);
      std::fflush(fp);
      std::fclose(fp);
      check(wr == c2.size(), "same_tick_stale fwrite");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2200));
    errno = EAGAIN;
    auto r2 = readTemplateFileCached(p);
    check(errno == EAGAIN, "errno preserved on un-aged re-read");
    check(*r2 == c2 && r2.get() != r1.get(),
          "file rewritten in place within same tick as initial read must not serve stale text after >2s");
    // Now the entry was read when already >= 2s old, so the next hit reuses the cached shared_ptr via stat-only fast path.
    auto r3 = readTemplateFileCached(p);
    check(r3.get() == r2.get() && *r3 == c2, "aged-at-read entry must hit stat-only fast path");
  }

  // 3. Stat-only fast hit after >2s aging + subsequent invalidation on overwrite
  {
    const std::string p = tmp.makePath("aged");
    const std::string c1 = makeCif({{"A", "ACDEFGHIKLMNPQ"}});
    const std::string c2 = makeCif({{"A", "YYYYYYYYYYYYYY"}});
    tmp.writeText(p, c1);
    auto r1 = readTemplateFileCached(p);
    std::this_thread::sleep_for(std::chrono::milliseconds(2200));
    errno = EAGAIN;
    auto r2 = readTemplateFileCached(p);
    check(errno == EAGAIN, "errno preserved on aged re-read promotion");
    check(r2.get() == r1.get() && *r2 == c1, "unchanged file promoted to aged must keep cached shared_ptr");
    errno = EAGAIN;
    auto r2b = readTemplateFileCached(p);
    check(errno == EAGAIN, "errno preserved on aged stat-only hit");
    check(r2b.get() == r1.get() && *r2b == c1, "aged stat-only hit must return cached shared_ptr");
    // Now overwrite -> mtime/ctime changes -> must immediately invalidate!
    tmp.writeText(p, c2);
    auto r3 = readTemplateFileCached(p);
    check(*r3 == c2 && r3.get() != r1.get(), "aged file overwrite must invalidate immediately");
  }

  // 4. Single-residue same-size edits near start and end of _atom_site in DocCache must never collide
  {
    const std::string base = makeCif({{"A", "ACDEFGHIKLMNPQRSTVWY"}});
    const size_t atomOff = base.find("ATOM ");
    check(atomOff != std::string::npos, "find ATOM");
    std::string flipStart = base;
    const size_t posFirst = flipStart.find("ALA", atomOff);
    const size_t posFirst2 = flipStart.find("ALA", posFirst + 3);
    check(posFirst != std::string::npos && posFirst2 != std::string::npos, "find first ATOM ALA");
    std::memcpy(&flipStart[posFirst], "VAL", 3);
    std::memcpy(&flipStart[posFirst2], "VAL", 3);
    std::string flipEnd = base;
    const size_t posLast = flipEnd.find("TYR", atomOff);
    const size_t posLast2 = flipEnd.find("TYR", posLast + 3);
    check(posLast != std::string::npos && posLast2 != std::string::npos, "find ATOM TYR");
    std::memcpy(&flipEnd[posLast], "TRP", 3);
    std::memcpy(&flipEnd[posLast2], "TRP", 3);
    const auto sBase = residuesFromCif(base, nullptr, {});
    const auto sStart = residuesFromCif(flipStart, nullptr, {});
    const auto sEnd = residuesFromCif(flipEnd, nullptr, {});
    check(sBase.sequence != sStart.sequence, "docCache start edit must not return stale structure");
    check(sBase.sequence != sEnd.sequence, "docCache end edit must not return stale structure");
  }

  // 5. >16 files and >16 docs LRU eviction
  {
    clearTemplateCaches();
    std::vector<std::string> paths, contents;
    for (int i = 0; i < 24; ++i) {
      std::string p = tmp.makePath("lru_" + std::to_string(i));
      std::string seq = "ACDEFGHIKL";
      seq[(size_t)(i % 10)] = "MNPQRSTVWY"[(size_t)((i / 2) % 10)];
      std::string c = makeCif({{"A", seq}}, true, false, true, (double)i);
      tmp.writeText(p, c);
      paths.push_back(p);
      contents.push_back(c);
      auto r = readTemplateFileCached(p);
      check(*r == c, "LRU file read");
      auto s = residuesFromCif(*r, nullptr, {});
      check(s.sequence == seq, "LRU doc parse");
    }
    // Re-read evicted item 0
    auto r0 = readTemplateFileCached(paths[0]);
    check(*r0 == contents[0], "evicted file re-read exact");
  }

  // 5b. >32 MB bypass in both FileCache and DocCache (including cached file growing past 32 MB)
  {
    clearTemplateCaches();
    const std::string p = tmp.makePath("over32mb");
    const std::string smallCif = makeCif({{"A", "ACDEFGHIKL"}});
    tmp.writeText(p, smallCif);
    auto rSmall = readTemplateFileCached(p);
    check(*rSmall == smallCif, "small CIF before >32MB growth");
    std::string bigCif = smallCif;
    bigCif.reserve(template_cache_detail::kMaxCachedDocBytes + 128);
    bigCif.append("# ");
    bigCif.append(template_cache_detail::kMaxCachedDocBytes + 64 - bigCif.size(), 'x');
    bigCif.push_back('\n');
    tmp.writeText(p, bigCif);
    auto rBig1 = readTemplateFileCached(p);
    auto rBig2 = readTemplateFileCached(p);
    check(rBig1->size() == bigCif.size() && rBig2->size() == bigCif.size(), ">32MB size mismatch");
    check(rBig1.get() != rBig2.get(), ">32MB file must bypass FileCache");
    check(template_cache_detail::docCache().getOrCreate(*rBig1, rBig1) == nullptr,
          ">32MB doc must bypass DocCache");
    BuildOptions bo;
    bo.sharedText = rBig1;
    bo.query = "ACDEFGHIKL";
    bo.tokens = 10;
    Built built = buildTemplate(bo);
    check(!built.dropped && built.residues == 10, ">32MB uncached buildTemplate failed");
  }

  // 5c. Memory accounting includes indexes, polySeq, parsed structures, and alignments, and enforces the 64 MB budget
  {
    clearTemplateCaches();
    auto checkDocCacheInvariant = [&](const char* stage) {
      auto& dc = template_cache_detail::docCache();
      std::lock_guard<std::mutex> lk(dc.mu);
      size_t sum = 0;
      for (const auto& d : dc.docs) {
        check(d->inCache, std::string(stage) + ": cached doc must have inCache=true");
        sum += d->accountedBytes;
      }
      check(sum == dc.totalBytes, std::string(stage) + ": totalBytes must equal sum of accountedBytes");
      check(dc.totalBytes <= template_cache_detail::kMaxCacheTotalBytes,
            std::string(stage) + ": totalBytes must stay <= kMaxCacheTotalBytes");
    };
    std::mt19937 rngMem(4242);
    const std::string seq = randomSeq(rngMem, 160);
    const std::string p = tmp.makePath("mem_acct");
    const std::string cif = makeCif({{"A", seq}, {"B", seq}}, true, false, true, 1.0);
    tmp.writeText(p, cif);
    auto sharedTxt = readTemplateFileCached(p);
    auto doc = template_cache_detail::docCache().getOrCreate(*sharedTxt, sharedTxt);
    check(doc != nullptr, "mem_acct doc created");
    const size_t bInit = template_cache_detail::docCache().totalBytes;
    check(bInit > cif.size(), "mem_acct initial bytes include text + struct overhead");
    checkDocCacheInvariant("init");

    auto idx = template_cache_detail::ensureCifIndex(doc);
    const size_t bIdx = template_cache_detail::docCache().totalBytes;
    check(bIdx > bInit, "mem_acct cifIndex growth must be counted");
    checkDocCacheInvariant("cifIndex");

    auto poly = template_cache_detail::ensurePolySeq(doc, *idx);
    const size_t bPoly = template_cache_detail::docCache().totalBytes;
    check(bPoly > bIdx, "mem_acct polySeq growth must be counted");
    checkDocCacheInvariant("polySeq");

    const std::string chA = "A";
    TemplatePolicy pol;
    pol.seqres = true;
    auto st = template_cache_detail::getOrBuildStructure(doc, true, &chA, pol);
    const size_t bStruct = template_cache_detail::docCache().totalBytes;
    check(bStruct > bPoly, "mem_acct TemplateStructure growth must be counted");
    checkDocCacheInvariant("structure");

    BuildOptions bo;
    bo.sharedText = sharedTxt;
    bo.chain = &chA;
    bo.query = std::string(40, 'G') + seq;
    bo.tokens = (int)bo.query.size();
    bo.policy = pol;
    Built built = buildTemplate(bo);
    check(!built.dropped && built.residues > 0, "mem_acct buildTemplate");
    const size_t bAlign = template_cache_detail::docCache().totalBytes;
    check(bAlign > bStruct, "mem_acct alignment growth must be counted");
    checkDocCacheInvariant("alignment");

    // Verify derived growth triggers LRU eviction of older docs (and prunes their FileCache entry) to stay <= 64 MB.
    const std::string p2 = tmp.makePath("mem_acct_2");
    const std::string cif2 = makeCif({{"A", seq}}, true, false, true, 2.0);
    tmp.writeText(p2, cif2);
    auto sharedTxt2 = readTemplateFileCached(p2);
    auto doc2 = template_cache_detail::docCache().getOrCreate(*sharedTxt2, sharedTxt2);
    check(doc2 != nullptr, "mem_acct doc2 created");
    template_cache_detail::docCache().accountGrowth(doc, 35u * 1024u * 1024u);
    checkDocCacheInvariant("growth_doc1");
    template_cache_detail::docCache().accountGrowth(doc2, 35u * 1024u * 1024u);
    checkDocCacheInvariant("growth_doc2_evicts_doc1");
    {
      auto& dc = template_cache_detail::docCache();
      std::lock_guard<std::mutex> lk(dc.mu);
      check(!doc->inCache && doc2->inCache && dc.docs.size() == 1,
            "LRU doc1 must be evicted when derived growth exceeds 64 MB budget");
    }
    {
      auto& fc = template_cache_detail::fileCache();
      std::lock_guard<std::mutex> lk(fc.mu);
      bool foundEvicted = false;
      for (const auto& e : fc.entries) if (e.text.get() == sharedTxt.get()) foundEvicted = true;
      check(!foundEvicted, "evicted doc1 text must also be pruned from FileCache");
    }
    // Single doc exceeding 64 MB on its own must evict itself cleanly without underflow.
    template_cache_detail::docCache().accountGrowth(doc2, 40u * 1024u * 1024u);
    checkDocCacheInvariant("self_evict");
    check(template_cache_detail::docCache().totalBytes == 0 && !doc2->inCache,
          "oversized doc2 must self-evict and leave totalBytes == 0");
    // Late growth on an already-evicted doc must be a safe no-op.
    template_cache_detail::docCache().accountGrowth(doc2, 1024u);
    check(template_cache_detail::docCache().totalBytes == 0, "late growth on evicted doc must not change totalBytes");
    clearTemplateCaches();
  }

  // 6. Multi-threaded concurrency stress via detail::parallelFor
  {
    clearTemplateCaches();
    std::vector<std::string> cifs;
    std::vector<std::string> seqs;
    std::mt19937 rng(777);
    for (int i = 0; i < 6; ++i) {
      std::string sA = randomSeq(rng, 60);
      std::string sB = randomSeq(rng, 50);
      seqs.push_back(sA);
      cifs.push_back(makeCif({{"A", sA}, {"B", sB}}, true, false, true, (double)i * 5.0));
    }
    std::atomic<int> failures{0};
    detail::parallelFor(160, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) {
        const size_t idx = k % cifs.size();
        const std::string ch = (k % 2 == 0) ? "A" : "B";
        BuildOptions bo;
        bo.textPtr = &cifs[idx];
        bo.chain = &ch;
        bo.query = seqs[idx];
        bo.tokens = 60;
        bo.policy.boltzOffsets = (k % 3 == 0);
        bo.policy.seqres = true;
        try {
          if (k % 47 == 0) clearTemplateCaches();
          Built b = buildTemplate(bo);
          if (ch == "A" && !b.dropped && b.residues != 60) failures.fetch_add(1);
        } catch (...) {
          failures.fetch_add(1);
        }
      }
    });
    check(failures.load() == 0, "concurrent cache stress had failures");
  }
}

void testAtomSlotMapNulNames() {
  const auto& a37 = slot_detail::atom37SlotMap();
  check(a37.usable, "atom37SlotMap usable");
  check(a37.find("CA") == 1 && a37.find("N") == 0, "atom37SlotMap valid lookups");
  const std::vector<std::string> nulNames = {
      std::string("CA\0", 3),
      std::string("N\0", 2),
      std::string("C\0\0", 3),
      std::string("\0CA", 3),
      std::string("C\0A", 3),
      std::string("CA\0X", 4),
      std::string("\0", 1),
  };
  for (const auto& nm : nulNames) {
    check(a37.find(nm) == -1, "atom37SlotMap must reject atom name with embedded NUL");
  }
  for (char aa : std::string("ARNDCQEGHILKMFPSTWYV")) {
    const auto* dm = slot_detail::denseSlotMapFor(aa);
    check(dm != nullptr && dm->usable, "denseSlotMapFor usable");
    for (const auto& nm : nulNames) {
      check(dm->find(nm) == -1, "denseSlotMap must reject atom name with embedded NUL");
    }
  }
  // End-to-end buildSlotPairs with embedded-NUL atom names must place 0 atoms in both dense-24 and atom37 layouts.
  TemplateStructure s;
  s.hasChain = true;
  s.chain = "A";
  s.sequence = "A";
  TemplateResidue r;
  r.number = "1";
  r.resName = "ALA";
  r.code = 'A';
  r.atoms.push_back({std::string("CA\0", 3), {1.0, 2.0, 3.0}});
  r.atoms.push_back({std::string("N\0", 2), {4.0, 5.0, 6.0}});
  s.residues.push_back(std::move(r));
  const std::vector<std::pair<int, int>> pairs = {{0, 0}};
  for (bool atom37 : {false, true}) {
    TemplateSlot slot = buildSlotPairs(s, 1, pairs, 0, nullptr, atom37);
    check(slot.covered == 1 && slot.atoms == 0, "buildSlotPairs must ignore embedded-NUL atom names");
    for (float m : slot.atomMask) check(m == 0.0f, "embedded-NUL atom name must leave mask 0");
  }
}

void testEndToEndExportAf3ParityAndErrors() {
  clearTemplateCaches();
  TempFileGuard tmp;
  const std::string seqA = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH";
  const std::string seqB = "GSDKIWHFKLGPNQTVRYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQ";
  const std::string cifComplex = makeCif({{"A", seqA}, {"B", seqB}});
  const std::string cifSingle = makeCif({{"A", seqA}}, true, false, true, 12.0);
  const std::string pComplex = tmp.makePath("e2e_complex");
  const std::string pSingle = tmp.makePath("e2e_single");
  tmp.writeText(pComplex, cifComplex);
  tmp.writeText(pSingle, cifSingle);

  const std::string seq = seqA + ":" + seqB;
  const std::vector<std::string> models = {"alphafold3", "boltz2", "protenix2", "rosettafold3"};
  const std::vector<std::string> tmplSpecs = {
      pSingle + ":A@0",
      pComplex + ":A@0+" + pComplex + ":B@1",
      pComplex + ":A@0&" + pComplex + ":B@1",
      pComplex + ":A@0," + pSingle + ":A@0",
  };
  for (const auto& model : models) {
    for (const auto& spec : tmplSpecs) {
      std::vector<std::string> argv = {"--no-weights", "--family=" + model, "--sequence=" + seq, "--template=" + spec};
      Args args(argv);
      clearTemplateCaches();
      Af3Export cold = exportAf3(args);
      Af3Export warm = exportAf3(args);
      check(hashEntries(cold.entries) == hashEntries(warm.entries),
            "exportAf3 cold vs warm hash mismatch (" + model + " / " + spec + ")");
      check(cold.said == warm.said, "exportAf3 cold vs warm said mismatch (" + model + ")");
    }
  }

  // Inline JSON templates (`jobTemplates`) cold vs warm parity
  {
    auto jsonEscape = [](const std::string& s) {
      std::string out;
      out.reserve(s.size() + 64);
      for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
      }
      return out;
    };
    std::string jobJson =
        "{\"name\":\"tca_inline\",\"modelSeeds\":[1],\"sequences\":["
        "{\"protein\":{\"id\":\"A\",\"sequence\":\"" + seqA + "\",\"unpairedMsa\":\"\",\"pairedMsa\":\"\","
        "\"templates\":[{\"mmcif\":\"" + jsonEscape(cifSingle) + "\"}]}},"
        "{\"protein\":{\"id\":\"B\",\"sequence\":\"" + seqB + "\",\"unpairedMsa\":\"\",\"pairedMsa\":\"\"}}]}";
    std::string pJob = tmp.makePath("inline_job");
    tmp.writeText(pJob, jobJson);
    std::vector<std::string> argv = {"--no-weights", "--family=boltz2", "--job=" + pJob};
    Args args(argv);
    clearTemplateCaches();
    Af3Export cold = exportAf3(args);
    Af3Export warm = exportAf3(args);
    check(hashEntries(cold.entries) == hashEntries(warm.entries), "inline jobTemplates cold vs warm hash mismatch");
    check(cold.said == warm.said, "inline jobTemplates cold vs warm said mismatch");

    // Error precedence: both --template and jobTemplates
    std::vector<std::string> argvBoth = {"--no-weights", "--family=boltz2", "--job=" + pJob, "--template=" + pSingle + ":A@0"};
    bool threwBoth = false;
    try { (void)exportAf3(Args(argvBoth)); }
    catch (const std::runtime_error& e) {
      threwBoth = true;
      check(std::string(e.what()) == "the job carries its templates; --template would replace them",
            "unexpected both-templates error: " + std::string(e.what()));
    }
    check(threwBoth, "both --template and jobTemplates must throw");
  }

  // Error precedence checks for --template= parallel builder
  auto expectErrContains = [&](const std::string& spec, const std::string& needle, const std::string& label) {
    std::vector<std::string> argv = {"--no-weights", "--family=alphafold3", "--sequence=" + seq, "--template=" + spec};
    bool threw = false;
    try { (void)exportAf3(Args(argv)); }
    catch (const std::runtime_error& e) {
      threw = true;
      check(std::string(e.what()).find(needle) != std::string::npos,
            label + ": expected '" + needle + "', got '" + e.what() + "'");
    }
    check(threw, label + ": expected exception");
  };

  // Part 0 missing chain must win over Part 1 missing file (sequential order!)
  expectErrContains(pSingle + ":Z@0+no_such_file_999.cif:A@1", "has no chain Z", "part0_chain_beats_part1_missing_file");
  // Missing file must win over bad @queryChain on the same part
  expectErrContains("no_such_file_999.cif:A@notanumber", "cannot read", "missing_file_beats_bad_target");
  // Mixed + and & in slot 0 must throw exact syntax message (even when slot 1 is a missing file)
  expectErrContains(pComplex + ":A@0+" + pComplex + ":B@1&" + pSingle + ":A@0,no_such_file_999.cif:A@1",
                    "joins parts with both \"+\" and \"&\"", "mixed_plus_and_beats_slot1_missing");
  // Single-slot mixed + and & (flatSpecs.size() == 0 path)
  expectErrContains(pComplex + ":A@0+" + pComplex + ":B@1&" + pSingle + ":A@0",
                    "joins parts with both \"+\" and \"&\"", "mixed_plus_and_single_slot");
  // Valid slot 0 + syntax error in slot 1 must throw slot 1 syntax message
  expectErrContains(pSingle + ":A@0," + pComplex + ":A@0+" + pComplex + ":B@1&" + pSingle + ":A@0",
                    "template slot 1 joins parts with both \"+\" and \"&\"", "slot1_syntax_err");
  // Overlapping slot 0 merge error must win over slot 1 missing file
  expectErrContains(pSingle + ":A@0+" + pSingle + ":A@0,no_such_file_999.cif:A@1",
                    "two template slots both cover token 0", "slot0_merge_beats_slot1_missing_file");
}

}  // namespace

int main() {
  try {
    testRowTokenizers();
    testCifParsingEdgeCases();
    testAtomSlotMapNulNames();
    testGemmiMatchStringFuzz();
    testBoltzAndBlosumAlignFuzz();
    testSparseBoltz2Parity();
    testCacheInvalidationEvictionConcurrency();
    testEndToEndExportAf3ParityAndErrors();
    std::printf("PASS: template_cache_align_perf_parity_test (%d checks)\n", gChecks);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
