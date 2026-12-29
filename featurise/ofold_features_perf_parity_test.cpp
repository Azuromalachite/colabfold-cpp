// Bit-exact parity and performance test for OFold's native featuriser (ofold_features.h).
// Default run verifies DIFFS=0 across exhaustive edge cases and randomized fuzz (< 2 s).
// Pass --bench for a short ABBA micro-benchmark comparing stock reference vs optimized paths.
//
//   c++ -O2 -std=c++20 -ffp-contract=off -Wall -Wextra -Werror -D_USE_MATH_DEFINES -pthread -Ifeaturise featurise/ofold_features_perf_parity_test.cpp -o /tmp/ofold_perf_test
#include "ofold_features.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace ref_ofold {

using namespace lf::ofold;

static bool stockPythonFloat(const std::string& raw, double& out) {
  const size_t b = raw.find_first_not_of(" \t\r\n"), e = raw.find_last_not_of(" \t\r\n");
  if (b == std::string::npos) return false;
  const std::string t = raw.substr(b, e - b + 1);
  static const std::regex number(R"(^[+-]?((\d(_?\d)*)(\.(\d(_?\d)*)?)?|\.\d(_?\d)*)([eE][+-]?\d(_?\d)*)?$)");
  static const std::regex special(R"(^[+-]?(nan|inf|infinity)$)", std::regex::icase);
  if (std::regex_match(t, special)) {
    const bool negative = t[0] == '-';
    const char c = (char)std::tolower((unsigned char)t[t[0] == '+' || negative ? 1 : 0]);
    out = c == 'n' ? std::nan("") : (negative ? -INFINITY : INFINITY);
    return true;
  }
  if (!std::regex_match(t, number)) return false;
  std::string digits;
  for (char ch : t) if (ch != '_') digits += ch;
  out = std::strtod(digits.c_str(), nullptr);
  return true;
}

static A3m stockReadA3m(const std::string& text) {
  std::vector<std::pair<std::string, std::string>> records;
  bool have = false;
  std::string header, seq;
  size_t at = 0;
  while (at <= text.size()) {
    size_t end = at;
    while (end < text.size() && !(text[end] == '\n' || text[end] == '\r' || text[end] == '\v' || text[end] == '\f' ||
                                  (text[end] >= 0x1c && text[end] <= 0x1e))) ++end;
    if (end == text.size() && at == text.size()) break;
    const std::string line = pyStrip(text.substr(at, end - at));
    size_t next = end + 1;
    if (end < text.size() && text[end] == '\r' && end + 1 < text.size() && text[end + 1] == '\n') ++next;
    at = next;
    if (line.empty() || line[0] == '#' || line[0] == ';') { if (end >= text.size()) break; continue; }
    if (line[0] == '>') {
      if (have) records.push_back({header, seq});
      header = pyStrip(line.substr(1)); seq.clear(); have = true;
    } else if (have) {
      seq += line;
    }
    if (end >= text.size()) break;
  }
  if (have) records.push_back({header, seq});
  A3m out;
  for (auto& [h, s] : records) {
    std::string rid;
    {
      size_t a = 0;
      while (a < h.size() && std::isspace((unsigned char)h[a])) ++a;
      size_t b = a;
      while (b < h.size() && !std::isspace((unsigned char)h[b])) ++b;
      rid = h.substr(a, b - a);
    }
    if (!rid.empty() && (rid.compare(0, 3, "ss_") == 0 || rid.compare(0, 3, "sa_") == 0 || rid.compare(0, 3, "aa_") == 0 ||
                         (rid.size() >= 10 && rid.compare(rid.size() - 10, 10, "_consensus") == 0)))
      continue;
    std::string row, kept;
    for (char c : s) if (c != '.') row += c;
    std::vector<int> del;
    int pending = 0;
    for (unsigned char c : row) {
      if (c >= 128) throw std::runtime_error("OFold: an A3M row holds a character outside ASCII");
      if (c <= 'Z') { kept += (char)c; del.push_back(pending); pending = 0; }
      else ++pending;
    }
    if (out.seqs.empty() && kept.size() != row.size()) throw std::runtime_error("OFold: an A3M query row carries insertions");
    out.seqs.push_back(kept);
    out.dels.push_back(del);
  }
  if (out.seqs.empty()) throw std::runtime_error("OFold: an A3M holds no rows");
  for (auto& s : out.seqs)
    if (s.size() != out.seqs[0].size()) throw std::runtime_error("OFold: A3M rows differ in aligned width");
  return out;
}

static std::vector<int> stockUniqueRows(const std::vector<std::string>& rows, const std::set<std::string>& exclude = {}) {
  std::set<std::string> seen;
  std::vector<int> out;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (!seen.insert(rows[i]).second) continue;
    if (!exclude.count(rows[i])) out.push_back((int)i);
  }
  return out;
}

static int stockClassMonomer(int t) {
  const std::string& n = tokens()[t];
  if (n.compare(0, 4, "RNA_") == 0) return RNA;
  if (n.compare(0, 4, "DNA_") == 0) return DNA;
  return (n.size() == 1 && std::string("ACDEFGHIKLMNPQRSTVWYXZBJUO").find(n[0]) != std::string::npos) ? PROTEIN : NONE;
}

// Stock reference implementation of _template_geometry for exact bit-for-bit verification (including -0.0f).
struct GeomOut {
  std::vector<float> distogram, pseudoBetaMask, unitVector, backboneFrameMask;
};
static GeomOut stockTemplateGeometry(int NT, int T, const std::vector<double>& tpos, const std::vector<double>& present,
                                     const std::vector<int>& residue, const std::vector<int>& frameOf) {
  std::vector<double> pb((size_t)NT * T * 3), pbm((size_t)NT * T), bbm((size_t)NT * T);
  std::vector<std::array<std::array<double, 3>, 3>> rot((size_t)NT * T);
  for (int s = 0; s < NT; ++s)
    for (int t = 0; t < T; ++t) {
      const size_t st = (size_t)s * T + t;
      const double* n = &tpos[(st * 4 + 0) * 3];
      const double* a = &tpos[(st * 4 + 1) * 3];
      const double* c = &tpos[(st * 4 + 2) * 3];
      const double* b = &tpos[(st * 4 + 3) * 3];
      const bool gly = residue[st] == tok("G");
      for (int x = 0; x < 3; ++x) pb[st * 3 + x] = gly ? a[x] : b[x];
      pbm[st] = gly ? present[st * 4 + 1] : present[st * 4 + 3];
      double first[3], second[3];
      for (int x = 0; x < 3; ++x) { first[x] = c[x] - a[x]; second[x] = n[x] - a[x]; }
      auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
      double e1[3], e2[3], e3[3];
      const double n1 = norm(first) + 1e-06;
      for (int x = 0; x < 3; ++x) e1[x] = first[x] / n1;
      const double dot = second[0] * e1[0] + second[1] * e1[1] + second[2] * e1[2];
      for (int x = 0; x < 3; ++x) e2[x] = second[x] - dot * e1[x];
      const double n2 = norm(e2) + 1e-06;
      for (int x = 0; x < 3; ++x) e2[x] = e2[x] / n2;
      e3[0] = e1[1] * e2[2] - e1[2] * e2[1]; e3[1] = e1[2] * e2[0] - e1[0] * e2[2]; e3[2] = e1[0] * e2[1] - e1[1] * e2[0];
      for (int x = 0; x < 3; ++x) { rot[st][0][x] = e1[x]; rot[st][1][x] = e2[x]; rot[st][2][x] = e3[x]; }
      bbm[st] = present[st * 4 + 0] * present[st * 4 + 1] * present[st * 4 + 2];
    }
  float lower[39], upper[39];
  {
    const double step = (50.75 - 3.25) / 38.0;
    for (int i = 0; i < 39; ++i) {
      const float v = (float)(i == 38 ? 50.75 : (double)i * step + 3.25);
      lower[i] = v * v;
    }
    for (int i = 0; i < 38; ++i) upper[i] = lower[i + 1];
    upper[38] = 1e8f;
  }
  GeomOut g;
  g.distogram.assign((size_t)NT * T * T * 39, 0.f);
  g.pseudoBetaMask.assign((size_t)NT * T * T, 0.f);
  g.unitVector.assign((size_t)NT * T * T * 3, 0.f);
  g.backboneFrameMask.assign((size_t)NT * T * T, 0.f);
  for (int s = 0; s < NT; ++s)
    for (int i = 0; i < T; ++i) {
      const size_t si = (size_t)s * T + i;
      const double* ai = &tpos[(si * 4 + 1) * 3];
      for (int j = 0; j < T; ++j) {
        const size_t sj = (size_t)s * T + j;
        const double same = frameOf[si] == frameOf[sj] && frameOf[si] >= 0 ? 1.0 : 0.0;
        const double pb2 = pbm[si] * pbm[sj] * same, bb2 = bbm[si] * bbm[sj] * same;
        const size_t ij = si * T + j;
        g.pseudoBetaMask[ij] = (float)pb2;
        g.backboneFrameMask[ij] = (float)bb2;
        double d2 = 0;
        for (int x = 0; x < 3; ++x) { const double d = pb[si * 3 + x] - pb[sj * 3 + x]; d2 += d * d; }
        const float d2f = (float)d2;
        for (int k = 0; k < 39; ++k)
          g.distogram[ij * 39 + k] = (float)((d2f > lower[k] && d2f < upper[k] ? 1.0 : 0.0) * pb2);
        const double* aj = &tpos[(sj * 4 + 1) * 3];
        double diff[3], local[3];
        for (int x = 0; x < 3; ++x) diff[x] = aj[x] - ai[x];
        for (int k = 0; k < 3; ++k) local[k] = rot[si][k][0] * diff[0] + rot[si][k][1] * diff[1] + rot[si][k][2] * diff[2];
        const double ln = std::sqrt(local[0] * local[0] + local[1] * local[1] + local[2] * local[2]) + 1e-06;
        for (int k = 0; k < 3; ++k) g.unitVector[ij * 3 + k] = (float)(local[k] / ln * bb2);
      }
    }
  return g;
}

// Stock reference PDB + confidence JSON serializer matching original exportOfold lines 1351-1413.
static std::pair<std::string, std::string> stockExportText(const Features& F, const Input& in) {
  const int A = F.A, T = F.T;
  static const std::string CHAIN_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  bool allSingle = !F.chainIds.empty();
  for (const auto& id : F.chainIds) allSingle &= (id.size() == 1);
  auto letterOf = [&](int c) { return allSingle ? F.chainIds[c] : std::string(1, CHAIN_CHARACTERS[c % CHAIN_CHARACTERS.size()]); };
  auto padStart = [](const std::string& s, size_t n) { return s.size() >= n ? s : std::string(n - s.size(), ' ') + s; };
  auto padEnd = [](const std::string& s, size_t n) { return s.size() >= n ? s : s + std::string(n - s.size(), ' '); };
  auto fixed3 = [](double v) { char b[64]; std::snprintf(b, sizeof b, "%.3f", v); return std::string(b); };
  auto quote = [](const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
      if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
      else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
      else o += (char)c;
    }
    return o + "\"";
  };
  std::string pdb, atomMetadata;
  std::map<AtomKey, int> atomOrder;
  for (int a = 0; a < A; ++a) {
    const int c = F.atomChain[a];
    const std::string& kind = F.chainKinds[c];
    const bool het = F.atomHetero[a];
    std::string resName = F.atomResName[a];
    if (!het && (kind == "dna" || kind == "rna") && resName != "UNK") resName = padStart(resName, 3);
    const int z = F.atomElement[a];
    const std::string element = lf::elementSymbols()[z - 1];
    const std::string symbol = element.size() == 1 ? element : element.substr(0, 1) + [&] {
      std::string r = element.substr(1); for (auto& ch : r) ch = (char)std::tolower((unsigned char)ch); return r; }();
    const std::string& name = F.keys[a].atom;
    const std::string field = name.size() < 4 && symbol.size() == 1 ? padEnd(" " + name, 4) : padEnd(name, 4).substr(0, 4);
    const int molecule = kind == "protein" ? 1 : kind == "dna" ? 2 : kind == "rna" ? 3 : 4;
    atomOrder[F.keys[a]] = a;
    atomMetadata += (a ? "," : "") + std::string("[") + std::to_string(a) + "," + quote(F.keys[a].chain) + "," + std::to_string(F.keys[a].residue)
                  + "," + quote(resName) + "," + quote(name) + "," + quote(element) + "," + std::to_string(molecule) + "," + (het ? "1" : "0") + "]";
    pdb += std::string(het ? "HETATM" : "ATOM  ") + padStart(std::to_string((a + 1) % 100000), 5) + " " + field + " "
         + padStart(resName.substr(0, 3), 3) + " " + letterOf(c) + padEnd(padStart(std::to_string(F.keys[a].residue), 4), 8)
         + padStart(fixed3(std::floor(a / 1000.0)), 8) + padStart(fixed3(a % 1000), 8) + padStart(fixed3(0), 8)
         + "  1.00  0.00          " + padStart(element, 2) + "\n";
    if (a + 1 == A || F.atomChain[a + 1] != c) pdb += "TER\n";
  }
  {
    std::vector<std::pair<lf::LinkEnd, lf::LinkEnd>> bonds;
    auto chainOf = [&](const std::string& id) { for (size_t c = 0; c < F.chainIds.size(); ++c) if (F.chainIds[c] == id) return letterOf((int)c); return id; };
    for (auto& [x, y] : in.bonds) bonds.push_back({lf::LinkEnd{chainOf(x.chain), x.residue, x.atom}, lf::LinkEnd{chainOf(y.chain), y.residue, y.atom}});
    std::vector<std::string> records;
    for (size_t at = 0; at < pdb.size();) {
      size_t end = pdb.find('\n', at);
      records.push_back(pdb.substr(at, end - at));
      at = end == std::string::npos ? pdb.size() : end + 1;
    }
    std::string links;
    for (auto& line : lf::pdbLinkRecords(records, bonds)) links += line + "\n";
    pdb = links + pdb;
  }
  pdb += "END\n";
  std::string conf = "{\"tokens\":[";
  for (int t = 0; t < T; ++t) conf += (t ? "," : "") + std::to_string(t);
  conf += "],\"token_chain_ids\":[";
  for (int t = 0; t < T; ++t) conf += (t ? "," : "") + quote(F.chainIds[F.tokenChain[t]]);
  conf += "],\"token_res_ids\":[";
  for (int t = 0; t < T; ++t) conf += (t ? "," : "") + std::to_string(F.tokenResidue[t] + 1);
  conf += "],\"atoms\":[" + atomMetadata + "],\"bonds\":[";
  for (size_t b = 0; b < in.bonds.size(); ++b)
    conf += (b ? "," : "") + std::string("[") + std::to_string(atomOrder.at(in.bonds[b].first)) + "," + std::to_string(atomOrder.at(in.bonds[b].second)) + "]";
  conf += "]}";
  return {pdb, conf};
}

}  // namespace ref_ofold

static uint64_t gDiffs = 0;

template <class T>
static void checkVecExact(const std::vector<T>& a, const std::vector<T>& b, const char* label) {
  if (a.size() != b.size()) {
    std::cerr << "SIZE MISMATCH " << label << ": " << a.size() << " vs " << b.size() << "\n";
    ++gDiffs;
    return;
  }
  if (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0) {
    for (size_t i = 0; i < a.size(); ++i) {
      if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
        std::cerr << "BIT MISMATCH " << label << " at idx=" << i << "\n";
        break;
      }
    }
    ++gDiffs;
  }
}

static std::string buildTestCcd() {
  std::string out;
  auto add = [&](const std::string& code, const std::string& type, const std::string& parent,
                 const std::vector<std::tuple<std::string, std::string, std::string, double, double, double, double>>& atoms,
                 const std::vector<std::pair<std::string, std::string>>& bonds) {
    out += "data_" + code + "\n#\n";
    out += "_chem_comp.id " + code + "\n";
    out += "_chem_comp.type '" + type + "'\n";
    out += "_chem_comp.mon_nstd_parent_comp_id " + parent + "\n#\n";
    out += "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
           "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
           "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n";
    for (const auto& [nm, el, lv, ch, x, y, z] : atoms) {
      char buf[256];
      std::snprintf(buf, sizeof buf, "%s %s %s %.1f %.3f %.3f %.3f\n", nm.c_str(), el.c_str(), lv.c_str(), ch, x, y, z);
      out += buf;
    }
    out += "#\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n";
    for (const auto& [a, b] : bonds) out += a + " " + b + "\n";
    out += "#\n";
  };
  add("ALA", "L-PEPTIDE LINKING", "?",
      {{"N","N","N",0,-0.966,0.493,1.500},{"CA","C","N",0,0.257,0.418,0.692},{"C","C","N",0,-0.094,0.017,-0.716},
       {"O","O","N",0,-1.056,-0.682,-0.923},{"CB","C","N",0,1.204,-0.620,1.296},{"OXT","O","Y",0,0.661,0.439,-1.742},
       {"H","H","N",0,-1.2,1.4,1.6},{"H2","H","Y",0,-1.7,0.0,1.3}},
      {{"N","CA"},{"CA","C"},{"C","O"},{"CA","CB"},{"C","OXT"},{"N","H"},{"N","H2"}});
  add("GLY", "L-PEPTIDE LINKING", "?",
      {{"N","N","N",0,-0.966,0.493,1.500},{"CA","C","N",0,0.257,0.418,0.692},{"C","C","N",0,-0.094,0.017,-0.716},
       {"O","O","N",0,-1.056,-0.682,-0.923},{"OXT","O","Y",0,0.661,0.439,-1.742}},
      {{"N","CA"},{"CA","C"},{"C","O"},{"C","OXT"}});
  add("CYS", "L-PEPTIDE LINKING", "?",
      {{"N","N","N",0,-0.966,0.493,1.500},{"CA","C","N",0,0.257,0.418,0.692},{"C","C","N",0,-0.094,0.017,-0.716},
       {"O","O","N",0,-1.056,-0.682,-0.923},{"CB","C","N",0,1.204,-0.620,1.296},{"SG","S","N",0,2.500,-0.200,1.900},
       {"OXT","O","Y",0,0.661,0.439,-1.742}},
      {{"N","CA"},{"CA","C"},{"C","O"},{"CA","CB"},{"CB","SG"},{"C","OXT"}});
  add("SER", "L-PEPTIDE LINKING", "?",
      {{"N","N","N",0,-0.966,0.493,1.500},{"CA","C","N",0,0.257,0.418,0.692},{"C","C","N",0,-0.094,0.017,-0.716},
       {"O","O","N",0,-1.056,-0.682,-0.923},{"CB","C","N",0,1.204,-0.620,1.296},{"OG","O","N",0,2.300,-0.100,1.700},
       {"OXT","O","Y",0,0.661,0.439,-1.742}},
      {{"N","CA"},{"CA","C"},{"C","O"},{"CA","CB"},{"CB","OG"},{"C","OXT"}});
  add("VAL", "L-PEPTIDE LINKING", "?",
      {{"N","N","N",0,-0.966,0.493,1.500},{"CA","C","N",0,0.257,0.418,0.692},{"C","C","N",0,-0.094,0.017,-0.716},
       {"O","O","N",0,-1.056,-0.682,-0.923},{"CB","C","N",0,1.204,-0.620,1.296},{"CG1","C","N",0,2.300,-0.100,1.700},
       {"CG2","C","N",0,0.700,-1.800,2.000},{"OXT","O","Y",0,0.661,0.439,-1.742}},
      {{"N","CA"},{"CA","C"},{"C","O"},{"CA","CB"},{"CB","CG1"},{"CB","CG2"},{"C","OXT"}});
  add("SEP", "L-PEPTIDE LINKING", "SER",
      {{"N","N","N",0,-0.966,0.493,1.500},{"CA","C","N",0,0.257,0.418,0.692},{"C","C","N",0,-0.094,0.017,-0.716},
       {"O","O","N",0,-1.056,-0.682,-0.923},{"CB","C","N",0,1.204,-0.620,1.296},{"OG","O","N",0,2.300,-0.100,1.700},
       {"P","P","N",0,3.500,0.200,1.100},{"O1P","O","N",-1,4.6,0.4,1.8},{"OXT","O","Y",0,0.661,0.439,-1.742}},
      {{"N","CA"},{"CA","C"},{"C","O"},{"CA","CB"},{"CB","OG"},{"OG","P"},{"P","O1P"},{"C","OXT"}});
  add("A", "RNA LINKING", "?",
      {{"P","P","N",0,0,0,0},{"OP3","O","Y",0,0,0,1.5},{"O5'","O","N",0,1.4,0,0},{"C5'","C","N",0,2.1,1.1,0},
       {"C4'","C","N",0,3.5,1.0,0.2},{"C3'","C","N",0,4.1,2.2,0.7},{"O3'","O","N",0,5.4,2.1,1.1},
       {"C1'","C","N",0,3.9,-0.2,1.1},{"C4","C","N",0,4.8,-1.2,1.5}},
      {{"P","OP3"},{"P","O5'"},{"O5'","C5'"},{"C5'","C4'"},{"C4'","C3'"},{"C3'","O3'"},{"C4'","C1'"},{"C1'","C4"}});
  add("DA", "DNA LINKING", "?",
      {{"P","P","N",0,0,0,0},{"OP3","O","Y",0,0,0,1.5},{"O5'","O","N",0,1.4,0,0},{"C5'","C","N",0,2.1,1.1,0},
       {"C4'","C","N",0,3.5,1.0,0.2},{"C3'","C","N",0,4.1,2.2,0.7},{"O3'","O","N",0,5.4,2.1,1.1},
       {"C1'","C","N",0,3.9,-0.2,1.1},{"C4","C","N",0,4.8,-1.2,1.5}},
      {{"P","OP3"},{"P","O5'"},{"O5'","C5'"},{"C5'","C4'"},{"C4'","C3'"},{"C3'","O3'"},{"C4'","C1'"},{"C1'","C4"}});
  add("GOL", "NON-POLYMER", "?",
      {{"C1","C","N",0,-1.200,0.300,0.100},{"O1","O","N",0,-2.100,-0.500,0.600},{"C2","C","N",0,0.000,0.100,-0.800},
       {"O2","O","N",0,0.100,1.200,-1.600},{"C3","C","N",0,1.250,-0.100,0.050},{"LONGNAME","O","N",0,2.200,0.600,-0.500}},
      {{"C1","O1"},{"C1","C2"},{"C2","O2"},{"C2","C3"},{"C3","LONGNAME"}});
  return out;
}

static void testPythonFloat() {
  const std::vector<std::string> cases = {
      "", "   ", "\t\r\n", "+", "-", ".", "+.", "-.", "0", "-0", "+0", "0.0", "-0.0",
      "1", "+1", "-1", ".5", "+.5", "-.5", "5.", "+5.", "-5.", "123.456",
      "1e0", "1E0", "1e+5", "1e-5", ".5e2", "5.e-2", "1e-320", "1e308", "1e309", "-1e309",
      "1_000", "1_2_3.4_5_6e+1_2", "+1_0.0_1E-0_2", ".1_2", "1_2.",
      "_1", "1_", "1__0", "1._0", "1_.0", "1e", "1e+", "1e-", "1e_", "1e_1", "1e1_", "1e1__2",
      "nan", "NaN", "+NAN", "-nan", "inf", "+INF", "-inf", "Infinity", "-InFiNiTy", "+INFINITY",
      "  \t -InFiNiTy \r\n ", "  1_2.3_4e-5 \n", "infinit", "nana", "nan1", "1.2.3", "0x10", "?", "1 a", "a1", "1.0f"
  };
  auto checkOne = [](const std::string& s) {
    double a = -999.0, b = -999.0;
    const bool oa = ref_ofold::stockPythonFloat(s, a);
    const bool ob = lf::ofold::pythonFloat(s, b);
    if (oa != ob) {
      std::cerr << "pythonFloat bool mismatch on [" << s << "]: ref=" << oa << " opt=" << ob << "\n";
      ++gDiffs;
      return;
    }
    if (oa) {
      if (std::isnan(a) != std::isnan(b)) {
        std::cerr << "pythonFloat NaN mismatch on [" << s << "]\n";
        ++gDiffs;
      } else if (!std::isnan(a) && std::memcmp(&a, &b, sizeof(double)) != 0) {
        std::cerr << "pythonFloat bit mismatch on [" << s << "]: ref=" << a << " opt=" << b << "\n";
        ++gDiffs;
      }
    }
  };
  for (const auto& s : cases) checkOne(s);
  uint32_t rng = 0x12345678u;
  const char alphabet[] = "0123456789._+-eEinfaNtY \t";
  for (int t = 0; t < 500; ++t) {
    rng = rng * 1664525u + 1013904223u;
    int len = (int)(rng % 14);
    std::string s;
    for (int i = 0; i < len; ++i) {
      rng = rng * 1664525u + 1013904223u;
      s += alphabet[(rng >> 16) % (sizeof(alphabet) - 1)];
    }
    checkOne(s);
  }
}

static void testLutAndElements() {
  using namespace lf::ofold;
  for (int t = 0; t < NUM_TOKENS; ++t) {
    if (classMonomer(t) != ref_ofold::stockClassMonomer(t)) {
      std::cerr << "classMonomer mismatch at " << t << "\n";
      ++gDiffs;
    }
  }
  const auto& dec = decodeTable();
  const auto& decAl = decodeAliasedTable();
  for (int m = 0; m < 4; ++m)
    for (int c = 0; c < 128; ++c)
      if (decAl[m][c] != alias(dec[m][c])) {
        std::cerr << "decodeAliased mismatch m=" << m << " c=" << c << "\n";
        ++gDiffs;
      }
  const auto& syms = lf::elementSymbols();
  for (size_t i = 0; i < syms.size(); ++i) {
    if (atomicNumber(syms[i], "X") != (int)i + 1) ++gDiffs;
    std::string lower = " " + syms[i] + "\t";
    for (char& ch : lower) ch = (char)std::tolower((unsigned char)ch);
    if (atomicNumber(lower, "X") != (int)i + 1) ++gDiffs;
  }
  if (atomicNumber("D", "X") != 1 || atomicNumber("t", "X") != 1) ++gDiffs;
  bool threw = false;
  try { atomicNumber("ZZ", "X"); } catch (const std::runtime_error&) { threw = true; }
  if (!threw) ++gDiffs;
}

static void testA3mAndUnique() {
  using namespace lf::ofold;
  std::string bigIns(300, 'a');
  std::string sample =
      "# comment\r\n"
      "  ; another comment\x1c"
      ">query header\r\n"
      "ACDE\r"
      "FGHI\n"
      ">ss_pred ignored\n"
      "ignored\x80nonascii\n"
      ">sa_1 ignored\n"
      "12345\n"
      ">aa_2 ignored\n"
      "12345\n"
      ">my_consensus ignored\n"
      "12345\n"
      ">hit1\v"
      "A.c.dC" + bigIns + "DE\f"
      "FG-I\x1d"
      ">hit2\x1e"
      "ACDEFGHI\n"
      ">hit3\n"
      "--------\n";
  const A3m ref = ref_ofold::stockReadA3m(sample);
  const A3m opt = readA3m(sample);
  const FlatA3m flat = readA3mFlat(sample);
  if (opt.seqs != ref.seqs || opt.dels != ref.dels) {
    std::cerr << "readA3m mismatch!\n";
    ++gDiffs;
  }
  if (flat.rows != ref.seqs.size() || flat.width != ref.seqs[0].size()) {
    std::cerr << "readA3mFlat shape mismatch!\n";
    ++gDiffs;
  } else {
    for (size_t r = 0; r < flat.rows; ++r) {
      if (flat.rowView(r) != ref.seqs[r]) { std::cerr << "readA3mFlat seq mismatch row=" << r << "\n"; ++gDiffs; }
      for (size_t x = 0; x < flat.width; ++x) {
        if (flat.delAt(r * flat.width + x) != ref.dels[r][x]) {
          std::cerr << "readA3mFlat del mismatch row=" << r << " x=" << x << "\n";
          ++gDiffs;
        }
      }
    }
  }
  // Error & exception priority checks
  const std::vector<std::string> badInputs = {
      "", "# only comment\n", ">q\nACaDE\n", ">q\nACDE\n>h\nA\x80" "DE\n",
      ">q\nACDE\n>h\nACD\n", ">q\nACDE\n>h1\nACD\n>h2\nA\x80" "DE\n"
  };
  for (const auto& bad : badInputs) {
    std::string eRef, eOpt, eFlat;
    try { ref_ofold::stockReadA3m(bad); } catch (const std::exception& e) { eRef = e.what(); }
    try { readA3m(bad); } catch (const std::exception& e) { eOpt = e.what(); }
    try { readA3mFlat(bad); } catch (const std::exception& e) { eFlat = e.what(); }
    if (eRef != eOpt || eRef != eFlat) {
      std::cerr << "A3M error mismatch: ref=[" << eRef << "] opt=[" << eOpt << "] flat=[" << eFlat << "]\n";
      ++gDiffs;
    }
  }
  // uniqueRows randomized parity
  std::vector<std::string> rows;
  std::set<std::string> excl;
  uint32_t rng = 0xCAFEBABEu;
  for (int i = 0; i < 200; ++i) {
    rng = rng * 1664525u + 1013904223u;
    std::string s = "ROW_" + std::to_string((rng >> 16) % 40);
    rows.push_back(s);
    if ((rng & 7) == 0) excl.insert(s);
  }
  if (uniqueRows(rows) != ref_ofold::stockUniqueRows(rows)) { std::cerr << "uniqueRows mismatch\n"; ++gDiffs; }
  if (uniqueRows(rows, excl) != ref_ofold::stockUniqueRows(rows, excl)) { std::cerr << "uniqueRows(excl) mismatch\n"; ++gDiffs; }
}

static void testDistogramBoundariesAndGeometry() {
  using namespace lf::ofold;
  // Build a template CIF with exact distances hitting every single distogram edge lower[k], lower[k]-ulp, lower[k]+ulp,
  // negative coords, -0.0 coords, missing N, missing CB, GLY, and multi-chain frames.
  const int NT = NUM_TEMPLATE_SLOTS;
  float lower[39], upper[39];
  const double step = (50.75 - 3.25) / 38.0;
  for (int i = 0; i < 39; ++i) {
    const float v = (float)(i == 38 ? 50.75 : (double)i * step + 3.25);
    lower[i] = v * v;
  }
  for (int i = 0; i < 38; ++i) upper[i] = lower[i + 1];
  upper[38] = 1e8f;

  // 1) Exhaustive bin check across all 39 boundaries + neighbors + edge floats
  std::vector<float> testD2 = {0.0f, -0.0f, 1.0f, 10.0f, 1e8f, std::nextafter(1e8f, 0.f), std::nextafter(1e8f, INFINITY),
                               1e20f, INFINITY, -INFINITY, NAN};
  for (int k = 0; k < 39; ++k) {
    testD2.push_back(std::nextafter(lower[k], -INFINITY));
    testD2.push_back(lower[k]);
    testD2.push_back(std::nextafter(lower[k], INFINITY));
    if (k < 38) testD2.push_back(0.5f * (lower[k] + lower[k + 1]));
  }
  for (float d2f : testD2) {
    float refBins[39] = {}, optBins[39] = {};
    for (int k = 0; k < 39; ++k) refBins[k] = (float)((d2f > lower[k] && d2f < upper[k] ? 1.0 : 0.0) * 1.0);
    if (d2f > lower[0] && d2f < upper[38]) {
      if (d2f > lower[38]) {
        optBins[38] = 1.0f;
      } else {
        int lo = 0, hi = 38;
        int mid = 19; if (d2f >= lower[mid]) lo = mid; else hi = mid;
        mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
        mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
        mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
        mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
        if (d2f >= lower[lo + 1]) ++lo;
        if (d2f > lower[lo] && d2f < upper[lo]) optBins[lo] = 1.0f;
      }
    }
    if (std::memcmp(refBins, optBins, sizeof(refBins)) != 0) {
      std::cerr << "Distogram boundary mismatch at d2f=" << d2f << "\n";
      ++gDiffs;
    }
  }

  // 2) Full end-to-end featurise() template geometry parity against stockTemplateGeometry (including -0.0f!)
  const std::string ccdText = buildTestCcd();
  lf::Args emptyArgs({});
  CcdSource ccd(emptyArgs);
  ccd.addUser(ccdText);

  // Build adversarial multi-chain template CIF: chain A has negative coords, -0.0, GLY, missing N, missing CB, exact edges
  auto makeAdvCif = [](double baseX, double baseY, double baseZ, bool dropSome) {
    std::string cif =
        "data_adv\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
        "1 1 ALA\n1 2 GLY\n1 3 CYS\n1 4 SER\n1 5 VAL\n1 6 ALA\n1 7 GLY\n1 8 VAL\n#\n"
        "loop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n";
    const char* res[8] = {"ALA", "GLY", "CYS", "SER", "VAL", "ALA", "GLY", "VAL"};
    char buf[256];
    for (int i = 0; i < 8; ++i) {
      double x = baseX + (i == 0 ? 0.0 : (i == 1 ? 3.25 : (i == 2 ? 50.75 : (i - 4) * 4.7)));
      double y = baseY - i * 1.3;
      double z = baseZ + (i % 2 == 0 ? -2.5 : 1.7);
      if (i == 7) { x = -0.0; y = -0.0; z = -0.0; }
      if (!(dropSome && i == 3)) {  // drop N on res 3 -> bbm=0, pbm=1
        std::snprintf(buf, sizeof buf, "ATOM N %s A 1 A %d %d %.4f %.4f %.4f 1.0\n", res[i], i + 1, i + 1, x - 1.2, y + 0.4, z - 0.3);
        cif += buf;
      }
      std::snprintf(buf, sizeof buf, "ATOM CA %s A 1 A %d %d %.4f %.4f %.4f 1.0\n", res[i], i + 1, i + 1, x, y, z);
      cif += buf;
      std::snprintf(buf, sizeof buf, "ATOM C %s A 1 A %d %d %.4f %.4f %.4f 1.0\n", res[i], i + 1, i + 1, x + 1.1, y - 0.5, z + 0.6);
      cif += buf;
      if (i != 1 && i != 6 && !(dropSome && i == 4)) {  // drop CB on res 4 -> pbm=0, bbm=1
        std::snprintf(buf, sizeof buf, "ATOM CB %s A 1 A %d %d %.4f %.4f %.4f 1.0\n", res[i], i + 1, i + 1, x + 0.2, y + 1.3, z - 0.8);
        cif += buf;
      }
    }
    cif += "#\n";
    return cif;
  };

  Input in;
  // Chain A: protein with modified SEP (non-contiguous token layout!), paired+unpaired MSA, 2 templates
  Chain cA; cA.kind = "protein"; cA.id = "A";
  cA.codes = {"ALA", "GLY", "CYS", "SER", "VAL", "SEP", "ALA", "GLY", "VAL", "ALA"};
  std::string qA = "AGCSVSAGVA";
  std::string bigIns(260, 'x');
  cA.hasUnpaired = true;
  cA.unpaired = ">q\n" + qA + "\n>u1\nA" + bigIns + "GCSVBAGVA\n>u2\n" + qA + "\n>u3\nZGCSUJOGVA\n>u4\n--CSV-AG--\n";
  cA.hasPaired = true;
  cA.paired = ">q\n" + qA + "\n>p1\nAGCSVBAGVA\n>p2\n----------\n>p3\nA-C-V-A-V-\n";
  Template tmA0{makeAdvCif(-10.0, -5.0, -8.0, true), {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}, {6, 6}, {7, 7}}};
  Template tmA1{makeAdvCif(5.0, -2.0, -3.0, false), {{0, 0}, {2, 2}, {4, 4}, {8, 6}, {9, 7}}};
  cA.templates = {tmA0, tmA1};

  // Chain B: second distinct protein chain (triggers paired MSA block + cross-chain template frames!)
  Chain cB; cB.kind = "protein"; cB.id = "B";
  cB.codes = {"VAL", "ALA", "GLY", "CYS", "SER", "VAL", "ALA", "GLY"};
  std::string qB = "VAGCSVAG";
  cB.hasUnpaired = true;
  cB.unpaired = ">q\n" + qB + "\n>u1\nVAGCSVA-\n>u2\nVAGCSVA-\n>u3\n-AGCSVAG\n";
  cB.hasPaired = true;
  cB.paired = ">q\n" + qB + "\n>p1\nVAGCSVA-\n>p2\n--------\n>p3\nV-G-S-A-\n";
  Template tmB0{makeAdvCif(-20.0, -10.0, -15.0, true), {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}}};
  cB.templates = {tmB0};

  // Chain C: short chain (< MIN_EVIDENCE_CHAIN_LENGTH -> !used)
  Chain cC; cC.kind = "protein"; cC.id = "C"; cC.codes = {"ALA", "GLY", "VAL"};
  // Chain R: RNA with unpaired MSA (exercises non-protein all-gap fill from row 0)
  Chain cR; cR.kind = "rna"; cR.id = "R"; cR.codes = {"A", "A", "A", "A", "A", "A"};
  cR.hasUnpaired = true; cR.unpaired = ">q\nAAAAAA\n>r1\nAA--AA\n";
  // Chain D: DNA (no MSA)
  Chain cD; cD.kind = "dna"; cD.id = "D"; cD.codes = {"DA", "DA", "DA", "DA", "DA"};
  // Chain L: ligand GOL (with unencodable >4 char atom name LONGNAME) + declared bond
  Chain cL; cL.kind = "ligand"; cL.id = "L"; cL.codes = {"GOL"};

  in.chains = {cA, cB, cC, cR, cD, cL};
  in.bonds = {{{"A", 3, "SG"}, {"L", 1, "C1"}}, {{"A", 1, "C"}, {"A", 2, "N"}}};

  Features F = featurise(in, ccd, 64);

  // Independently rebuild tpos/present/residue/frameOf to verify stockTemplateGeometry bit-for-bit (incl. -0.0f)
  // Note: chain order in F is entity order (here all 6 chains are distinct entities: A, B, C, R, D, L).
  const int T = F.T;
  std::vector<double> tpos((size_t)NT * T * 4 * 3, 0.0), present((size_t)NT * T * 4, 0.0);
  std::vector<int> residue((size_t)NT * T, tok("A")), frameOf((size_t)NT * T, -1);
  for (int t = 0; t < T; ++t) residue[t] = GAP();
  int packed = 0;
  std::map<std::pair<int, int>, int> packedOf;
  for (size_t ci = 0; ci < in.chains.size(); ++ci) {
    const Chain& ch = in.chains[ci];
    if (ch.templates.empty()) continue;
    for (size_t slot = 0; slot < ch.templates.size(); ++slot) {
      for (int t = 0; t < T; ++t) if (F.tokenChain[t] == (int)ci) residue[slot * T + t] = GAP();
      const int frame = packedOf[{ (int)ci, (int)slot }] = packed++;
      lf::TemplatePolicy pol; pol.seqres = true;
      const lf::TemplateStructure s = lf::residuesFromCif(ch.templates[slot].mmcif, nullptr, pol);
      const std::array<std::string, 4> names = {"N", "CA", "C", "CB"};
      for (auto& [q, si] : ch.templates[slot].map) {
        const lf::TemplateResidue& r = s.residues[si];
        const int cls = tok(*standardToken(PROTEIN, r.resName));
        for (int t = 0; t < T; ++t) {
          if (F.tokenChain[t] != (int)ci || F.tokenResidue[t] != q) continue;
          for (int i = 0; i < 4; ++i) {
            const auto* p = r.atom(names[i]);
            const size_t at = ((size_t)slot * T + t) * 4 + i;
            if (p) { for (int x = 0; x < 3; ++x) tpos[at * 3 + x] = (double)(float)(*p)[x]; present[at] = 1.0; }
            else { for (int x = 0; x < 3; ++x) tpos[at * 3 + x] = 0.0; present[at] = 0.0; }
          }
          residue[slot * T + t] = cls;
          frameOf[slot * T + t] = frame;
        }
      }
    }
  }
  const ref_ofold::GeomOut refG = ref_ofold::stockTemplateGeometry(NT, T, tpos, present, residue, frameOf);
  checkVecExact(F.distogram, refG.distogram, "distogram");
  checkVecExact(F.pseudoBetaMask, refG.pseudoBetaMask, "pseudoBetaMask");
  checkVecExact(F.unitVector, refG.unitVector, "unitVector");
  checkVecExact(F.backboneFrameMask, refG.backboneFrameMask, "backboneFrameMask");
  checkVecExact(F.residueTypeIds, residue, "residueTypeIds");

  // Also verify exportOfold PDB + confidence JSON byte-for-byte parity (with and without declared bonds)
  auto quoteJson = [](const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
      if (c == '"' || c == '\\') { o += '\\'; o += c; }
      else if (c == '\n') o += "\\n";
      else o += c;
    }
    return o + "\"";
  };
  for (bool withBonds : {true, false}) {
    const std::string tmpJob = "ofold_perf_parity_tmp.json";
    std::string job = R"({"name":"adv","dialect":"alphafold3","version":2,"modelSeeds":[7],"sequences":[)"
                      R"({"protein":{"id":"A","sequence":"AGCSVSAGVA","modifications":[{"ptmType":"SEP","ptmPosition":6}]}},)"
                      R"({"rna":{"id":"R","sequence":"AAAAAA"}},{"dna":{"id":"D","sequence":"AAAAA"}},)"
                      R"({"ligand":{"id":"L","ccdCodes":["GOL"]}}],)";
    if (withBonds) job += R"("bondedAtomPairs":[[["A",3,"SG"],["L",1,"C1"]],[["A",1,"C"],["A",2,"N"]]],)";
    job += R"("userCCD":)" + quoteJson(ccdText) + "}";
    { std::ofstream f(tmpJob, std::ios::binary); f << job; }
    lf::OfoldExport exp = lf::exportOfold(lf::Args({"out", "--no-weights", "--family=ofold", "--job=" + tmpJob}));
    std::remove(tmpJob.c_str());
    Input parsedIn = inputFromJob(job);
    Features expF = featurise(parsedIn, ccd, MAX_MSA_DEPTH);
    auto [refPdb, refConf] = ref_ofold::stockExportText(expF, parsedIn);
    if (exp.pdb != refPdb) {
      std::cerr << "exportOfold PDB mismatch (withBonds=" << withBonds << ")\n";
      ++gDiffs;
    }
    if (exp.confidence != refConf) {
      std::cerr << "exportOfold confidence JSON mismatch (withBonds=" << withBonds << ")\n";
      ++gDiffs;
    }
  }
}

static void runBench() {
  using namespace lf::ofold;
  using Clock = std::chrono::steady_clock;
  auto msSince = [](Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };

  // 1) pythonFloat ABBA (50k calls)
  std::vector<std::string> nums;
  nums.reserve(50000);
  for (int i = 0; i < 50000; ++i) {
    char b[32];
    std::snprintf(b, sizeof b, " %.3f ", (i - 25000) * 0.013);
    nums.emplace_back(b);
  }
  auto benchPyFloat = [&](bool opt) {
    auto t0 = Clock::now();
    double sum = 0, v = 0;
    for (const auto& s : nums) {
      bool ok = opt ? pythonFloat(s, v) : ref_ofold::stockPythonFloat(s, v);
      if (ok) sum += v;
    }
    double ms = msSince(t0);
    if (sum == 1e300) std::printf("never\n");
    return ms;
  };
  double pfA1 = benchPyFloat(false), pfB1 = benchPyFloat(true), pfB2 = benchPyFloat(true), pfA2 = benchPyFloat(false);
  std::printf("BENCH pythonFloat(50k):  base=%.2f ms  opt=%.2f ms  speedup=%.2fx\n",
              0.5 * (pfA1 + pfA2), 0.5 * (pfB1 + pfB2), (pfA1 + pfA2) / (pfB1 + pfB2));

  // 2) readA3m vs readA3mFlat ABBA (4096 rows x 400 cols)
  std::string q400(400, 'A');
  for (int i = 0; i < 400; ++i) q400[i] = "AGCSV"[i % 5];
  std::string a3m;
  a3m.reserve(4096 * 430);
  a3m += ">q\n" + q400 + "\n";
  uint32_t st = 42;
  for (int r = 1; r < 4096; ++r) {
    a3m += ">s" + std::to_string(r) + "\n";
    for (int i = 0; i < 400; ++i) {
      st = st * 1664525u + 1013904223u;
      if ((st & 31) == 0) a3m += "ab";
      a3m += (st & 256) ? '-' : q400[i];
    }
    a3m += '\n';
  }
  auto benchA3m = [&](bool opt) {
    auto t0 = Clock::now();
    size_t n = 0;
    if (opt) { auto f = readA3mFlat(a3m); n = f.rows; }
    else { auto a = ref_ofold::stockReadA3m(a3m); n = a.seqs.size(); }
    double ms = msSince(t0);
    if (n == 9999999) std::printf("never\n");
    return ms;
  };
  double aA1 = benchA3m(false), aB1 = benchA3m(true), aB2 = benchA3m(true), aA2 = benchA3m(false);
  std::printf("BENCH readA3m(4096x400): base=%.2f ms  opt=%.2f ms  speedup=%.2fx\n",
              0.5 * (aA1 + aA2), 0.5 * (aB1 + aB2), (aA1 + aA2) / (aB1 + aB2));

  // 3) uniqueRows ABBA (4096 x 400)
  const A3m parsed = readA3m(a3m);
  auto benchUniq = [&](bool opt) {
    auto t0 = Clock::now();
    auto u = opt ? uniqueRows(parsed.seqs) : ref_ofold::stockUniqueRows(parsed.seqs);
    double ms = msSince(t0);
    if (u.size() == 9999999) std::printf("never\n");
    return ms;
  };
  double uA1 = benchUniq(false), uB1 = benchUniq(true), uB2 = benchUniq(true), uA2 = benchUniq(false);
  std::printf("BENCH uniqueRows(4096):  base=%.2f ms  opt=%.2f ms  speedup=%.2fx\n",
              0.5 * (uA1 + uA2), 0.5 * (uB1 + uB2), (uA1 + uA2) / (uB1 + uB2));
}

int main(int argc, char** argv) {
  testPythonFloat();
  testLutAndElements();
  testA3mAndUnique();
  testDistogramBoundariesAndGeometry();
  std::printf("ofold_features_perf_parity_test: DIFFS=%llu\n", (unsigned long long)gDiffs);
  if (gDiffs != 0) return 1;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench") runBench();
  }
  return 0;
}
