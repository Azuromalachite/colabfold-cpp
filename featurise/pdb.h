// The PDB the native writer fills: shared/af3/structure/pdb.js toPdb over a batch, with each atom's dense slot
// as its x coordinate (the exporter's template.pdb), so the native writer knows which coordinates go where.
#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "featurise.h"

namespace lf {

inline std::string padStart(const std::string& s, size_t n) { return s.size() >= n ? s : std::string(n - s.size(), ' ') + s; }
inline std::string padEnd(const std::string& s, size_t n) { return s.size() >= n ? s : s + std::string(n - s.size(), ' '); }
// Number.prototype.toFixed: the double's EXACT decimal value rounded at `digits`, a tie going up (away from zero in
// magnitude, which is what "the larger n" means for the absolute value) - printf rounds a tie to even
inline void appendFixed(std::string& out, double v, int digits) {
  if (!std::isfinite(v)) { out += std::isnan(v) ? "NaN" : (v > 0 ? "Infinity" : "-Infinity"); return; }
  const bool negative = v < 0;
  const double av = std::fabs(v);
  if (digits >= 0 && digits <= 6 && av < 1e10) {
    static constexpr uint64_t POW10[7] = {1ULL, 10ULL, 100ULL, 1000ULL, 10000ULL, 100000ULL, 1000000ULL};
    const double scaled = av * (double)POW10[digits];
    if (scaled < 1e10) {
    const double floored = std::floor(scaled);
    const double frac = scaled - floored;
    // Fast path whenever `scaled` is safely away from a half-way tie (1 ULP <= 1.9e-6 << 1e-4).
    if (frac == 0.0 || std::fabs(frac - 0.5) > 1e-4) {
      const uint64_t rounded = (uint64_t)(floored + (frac >= 0.5 ? 1.0 : 0.0));
      if (negative) out.push_back('-');
      char ibuf[32];
      const uint64_t ip = rounded / POW10[digits];
      auto [ptr, ec] = std::to_chars(ibuf, ibuf + sizeof ibuf, ip);
      out.append(ibuf, (size_t)(ptr - ibuf));
      if (digits > 0) {
        out.push_back('.');
        uint64_t fp = rounded % POW10[digits];
        char fbuf[8];
        for (int k = digits - 1; k >= 0; --k) { fbuf[k] = (char)('0' + (fp % 10)); fp /= 10; }
        out.append(fbuf, (size_t)digits);
      }
      return;
    }
    }
  }
  char buf[512];
  snprintf(buf, sizeof buf, "%.80f", av);     // glibc prints the exact binary value
  std::string s(buf);
  size_t dot = s.find('.');
  std::string whole = s.substr(0, dot), frac = s.substr(dot + 1);
  bool up = frac[digits] >= '5';
  std::string kept = whole + frac.substr(0, digits);
  if (up) {
    int i = (int)kept.size() - 1;
    while (i >= 0) { if (kept[i] == '9') { kept[i] = '0'; --i; } else { ++kept[i]; break; } }
    if (i < 0) kept = "1" + kept;
  }
  if (negative) out.push_back('-');
  out.append(kept.data(), kept.size() - digits);
  if (digits > 0) { out.push_back('.'); out.append(kept.data() + kept.size() - digits, (size_t)digits); }
}
inline std::string toFixed(double v, int digits) {
  std::string out;
  appendFixed(out, v, digits);
  return out;
}

// shared/af3/structure/pdb.js linkLine: the LINK record joining two atom records (or their heads) - name 13-16,
// residue name 18-20, chain 22, residue number 23-26, the second end from column 43
inline std::string linkLine(const std::string& a, const std::string& b) {
  auto end = [](const std::string& r) { return r.substr(12, 4) + " " + r.substr(17, 3) + " " + r.substr(21, 6); };
  return "LINK        " + end(a) + std::string(15, ' ') + end(b);
}

// shared/af3/structure/pdb.js pdbLinkRecords: LINK records for declared bonds over a PDB's own atom records, each end
// (chain letter, residue, atom) as the records spell it - BioEmu2's writer, which has no batch
struct LinkEnd { std::string chain; int residue; std::string atom; };
inline std::vector<std::string> pdbLinkRecords(const std::vector<std::string>& records,
                                               const std::vector<std::pair<LinkEnd, LinkEnd>>& bonds) {
  std::vector<std::string> lines;
  if (bonds.empty()) return lines;
  std::map<std::string, std::string> byAtom;
  for (auto& r : records) {
    if (r.rfind("ATOM", 0) != 0 && r.rfind("HETATM", 0) != 0) continue;
    std::string key = r.substr(21, 1) + ":" + std::to_string(std::stoi(r.substr(22, 5))) + ":" + trimWs(r.substr(12, 4));
    byAtom.emplace(key, r);
  }
  for (auto& [from, to] : bonds) {
    auto a = byAtom.find(from.chain + ":" + std::to_string(from.residue) + ":" + from.atom);
    auto c = byAtom.find(to.chain + ":" + std::to_string(to.residue) + ":" + to.atom);
    if (a != byAtom.end() && c != byAtom.end()) lines.push_back(linkLine(a->second, c->second));
  }
  return lines;
}

// toPdb's options.links: a LINK record per declared bond both of whose ends name an atom the batch wrote, keyed by
// (asymId - 1, residue_index, atom name) as shared/af3/structure/pdb.js linkRecords keys them; first, before the atoms
// `ids`: the job's chain ids in asym order (chainIdsByAsym). A record holds one character of chain, so they name the
// chains only when every one is a single letter; otherwise (and for a --sequence input) the positional letters.
inline std::string pdbText(const Batch& b, const std::vector<float>& positions,
                           const std::vector<DeclaredBond>* links = nullptr, const std::vector<std::string>* ids = nullptr) {
  static const std::map<char, std::string> THREE = {{'A', "ALA"}, {'R', "ARG"}, {'N', "ASN"}, {'D', "ASP"}, {'C', "CYS"},
    {'Q', "GLN"}, {'E', "GLU"}, {'G', "GLY"}, {'H', "HIS"}, {'I', "ILE"}, {'L', "LEU"}, {'K', "LYS"}, {'M', "MET"},
    {'F', "PHE"}, {'P', "PRO"}, {'S', "SER"}, {'T', "THR"}, {'W', "TRP"}, {'Y', "TYR"}, {'V', "VAL"}};
  static const std::string CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  bool own = ids && !ids->empty();
  if (own) for (auto& id : *ids) own &= id.size() == 1;
  auto chainChar = [&](int asym) {
    return own && asym >= 1 && asym <= (int)ids->size() ? (*ids)[asym - 1][0] : CHAINS[(asym - 1) % (int)CHAINS.size()];
  };
  const auto& symbols = elementSymbols();
  std::vector<const std::string*> componentOf((size_t)b.tokens, nullptr);
  for (auto& s : b.ligandSpans) for (int k = 0; k < s.count; ++k) if (s.from + k < b.tokens) componentOf[s.from + k] = &s.code;
  for (auto& s : b.modifiedSpans) if (!s.standard) for (int k = 0; k < s.count; ++k) if (s.from + k < b.tokens) componentOf[s.from + k] = &s.code;
  auto atomName = [&](int slot, std::string& name) {
    name.clear();
    for (int c = 0; c < 4; ++c) { int code = b.displayAtomNameChars[slot * 4 + c]; if (code > 0) name.push_back((char)(code + 32)); }
    size_t a = 0, z = name.size();
    while (a < z && std::isspace((unsigned char)name[a])) ++a;
    while (z > a && std::isspace((unsigned char)name[z - 1])) --z;
    if (a > 0 || z < name.size()) name = name.substr(a, z - a);
  };
  auto appendPadStart = [](std::string& dst, const char* s, size_t len, size_t width) {
    if (len < width) dst.append(width - len, ' ');
    dst.append(s, len);
  };
  auto appendPadEnd = [](std::string& dst, const char* s, size_t len, size_t width) {
    dst.append(s, len);
    if (len < width) dst.append(width - len, ' ');
  };
  std::vector<std::string> lines;
  lines.reserve((size_t)b.atomCount + 64);
  std::map<std::string, std::string> headOf;     // (asym, residue, atom) -> its record's head, for the LINK records
  std::map<int, int> serialOfToken;
  int serial = 1;
  std::string name, numBuf, line;
  line.reserve(96);
  for (int token = 0; token < b.tokens; ++token) {
    const std::string* ligand = componentOf[token];
    const int residue = b.residueOfToken[token];
    std::string resName;
    if (ligand) resName = *ligand;
    else {
      const std::string* kind = residue >= 0 ? &b.chainKinds[(int)b.chainOfResidue[residue]] : nullptr;
      char code = residue >= 0 && residue < (int)b.sequence.size() ? b.sequence[residue] : 0;
      if (kind && (*kind == "dna" || *kind == "rna") && code) resName = padStart(*kind == "dna" ? std::string("D") + code : std::string(1, code), 3);
      else {
        auto it = residue >= 0 && residue < (int)b.sequence.size() ? THREE.find(b.sequence[residue]) : THREE.end();
        resName = it == THREE.end() ? "UNK" : it->second;
      }
    }
    const char chChar = chainChar(b.asymId[token]);
    std::string resCol = padEnd(padStart(std::to_string(b.residueIndex[token]), 4), 8);
    std::string res3 = padEnd(resName, 3).substr(0, 3);
    for (int atom = 0; atom < b.dense; ++atom) {
      int slot = token * b.dense + atom;
      if (!b.predDenseAtomMask[slot]) continue;
      if (ligand && atom == 0) serialOfToken[token] = serial;
      atomName(slot, name);
      int element = b.refElement[slot];
      static const std::string DEFAULT_C = "C";
      const std::string& symbol = element >= 1 && element <= (int)symbols.size() ? symbols[element - 1] : DEFAULT_C;
      line.clear();
      line.append(ligand == nullptr ? "ATOM  " : "HETATM", 6);
      char sbuf[16];
      auto [sptr, sec] = std::to_chars(sbuf, sbuf + sizeof sbuf, serial % 100000);
      appendPadStart(line, sbuf, (size_t)(sptr - sbuf), 5);
      line.push_back(' ');
      if (name.size() < 4) {
        line.push_back(' ');
        appendPadEnd(line, name.data(), name.size(), 3);
      } else {
        line.append(name.data(), 4);
      }
      line.push_back(' ');
      line.append(res3);
      line.push_back(' ');
      line.push_back(chChar);
      line.append(resCol);
      if (links) headOf.emplace(std::to_string(b.asymId[token] - 1) + ":" + std::to_string(b.residueIndex[token]) + ":" + name, line);
      for (int axis = 0; axis < 3; ++axis) {
        numBuf.clear();
        appendFixed(numBuf, positions[slot * 3 + axis], 3);
        appendPadStart(line, numBuf.data(), numBuf.size(), 8);
      }
      line.append("  1.00  0.00          ", 22);
      appendPadStart(line, symbol.data(), symbol.size(), 2);
      lines.push_back(line);
      ++serial;
    }
    if (token + 1 < b.tokens && b.asymId[token + 1] != b.asymId[token]) lines.emplace_back("TER");
  }
  std::map<int, std::vector<int>> partners;
  auto bondsOf = [&](int from, const std::vector<CompBond>& bonds) {
    for (auto& bd : bonds) {
      auto a = serialOfToken.find(from + bd.from), c = serialOfToken.find(from + bd.to);
      if (a == serialOfToken.end() || c == serialOfToken.end()) continue;
      partners[a->second].push_back(c->second);
      partners[c->second].push_back(a->second);
    }
  };
  for (auto& s : b.ligandSpans) bondsOf(s.from, s.bonds);
  for (auto& s : b.modifiedSpans) {
    if (!s.oneToken) { bondsOf(s.from, s.bonds); continue; }
    const int first = serialOfToken[s.from];     // (one token: a bond's ends are its slots, not the tokens after it)
    for (auto& bd : s.bonds) {
      if (bd.from >= b.dense || bd.to >= b.dense) continue;
      partners[first + bd.from].push_back(first + bd.to);
      partners[first + bd.to].push_back(first + bd.from);
    }
  }
  for (auto& [atom, bonded] : partners)
    for (size_t start = 0; start < bonded.size(); start += 4) {
      // (a serial is five digits: past 99,999 atoms it wraps - as every serial field here - so the columns stay where
      // readers look; mmCIF holds such a fold whole)
      std::string line = "CONECT" + padStart(std::to_string(atom % 100000), 5);
      for (size_t k = start; k < std::min(bonded.size(), start + 4); ++k) line += padStart(std::to_string(bonded[k] % 100000), 5);
      lines.push_back(line);
    }
  lines.push_back("END");
  if (links) {
    std::vector<std::string> linkLines;
    for (auto& bond : *links) {
      if (!bond.from.hasAtom || bond.from.atom.empty() || !bond.to.hasAtom || bond.to.atom.empty()) continue;
      auto a = headOf.find(std::to_string(bond.from.asym) + ":" + std::to_string(bond.from.residue) + ":" + bond.from.atom);
      auto c = headOf.find(std::to_string(bond.to.asym) + ":" + std::to_string(bond.to.residue) + ":" + bond.to.atom);
      if (a != headOf.end() && c != headOf.end()) linkLines.push_back(linkLine(a->second, c->second));
    }
    lines.insert(lines.begin(), linkLines.begin(), linkLines.end());
  }
  size_t totalBytes = lines.size();
  for (const auto& l : lines) totalBytes += l.size();
  std::string out;
  out.reserve(totalBytes);
  for (size_t i = 0; i < lines.size(); ++i) {
    if (i) out.push_back('\n');
    out.append(lines[i]);
  }
  out.push_back('\n');
  return out;
}

// the exporter's template.pdb: each atom's dense slot as its x coordinate
inline std::string pdbTemplateText(const Batch& b, const std::vector<DeclaredBond>* links = nullptr,
                                   const std::vector<std::string>* ids = nullptr) {
  std::vector<float> slots((size_t)b.tokens * b.dense * 3, 0.0f);
  for (size_t i = 0; i < (size_t)b.tokens * b.dense; ++i) slots[i * 3] = (float)i;
  return pdbText(b, slots, links, ids);
}

// helixfold3's written atoms: of a template.pdb's polymer (ATOM) records, an OXT only at its chain's last residue and an
// OP3 only at its first (colabfold-jax confidences.helixfold3_written_atoms: res_id min / max over the chain's polymer atoms)
inline std::string hf3WrittenAtoms(const std::string& pdb) {
  std::vector<std::string> lines;
  for (size_t at = 0; at < pdb.size();) {
    size_t e = pdb.find('\n', at);
    if (e == std::string::npos) e = pdb.size();
    lines.push_back(pdb.substr(at, e - at));
    at = e + 1;
  }
  std::map<char, std::pair<int, int>> range;           // chain -> (first, last) polymer residue number
  auto residue = [](const std::string& l) { return std::stoi(l.substr(22, 4)); };
  for (auto& l : lines)
    if (l.size() >= 27 && l.compare(0, 6, "ATOM  ") == 0) {
      auto it = range.find(l[21]);
      const int r = residue(l);
      if (it == range.end()) range[l[21]] = {r, r};
      else { it->second.first = std::min(it->second.first, r); it->second.second = std::max(it->second.second, r); }
    }
  std::string out;
  for (auto& l : lines) {
    if (l.size() >= 27 && l.compare(0, 6, "ATOM  ") == 0) {
      const std::string name = l.substr(12, 4);
      const auto& rg = range[l[21]];
      if ((name == " OXT" && residue(l) != rg.second) || (name == " OP3" && residue(l) != rg.first)) continue;
    }
    if (!out.empty() || !l.empty()) out += l + "\n";
  }
  while (out.size() >= 2 && out[out.size() - 1] == '\n' && out[out.size() - 2] == '\n') out.pop_back();
  return out;
}

}  // namespace lf
