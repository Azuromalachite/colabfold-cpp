// Explicit RNA structure templates for nucleo1. Each slot supplies one shared
// coordinate frame. Export C1' coordinates and a mask in token order so the
// backend can evaluate the masked distance features without host pair arrays.
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "ccd.h"
#include "entries.h"
#include "featurise.h"
#include "json.h"
#include "jsnum.h"
#include "templates.h"

namespace lf {

inline constexpr int MAX_RNA_TEMPLATE_SLOTS = 4;
struct RnaPositions {
  std::map<std::string, std::array<double, 3>> c1;            // "chain:residue" (RNA ATOM C1'/C1*, first model only)
  std::set<std::string> exact;                                // the residues whose C1' is a C1' and not a C1*
  std::vector<std::string> chainOrder;                        // RNA chains that yielded >= 1 C1'/C1*, in first-seen file order
};

struct RnaTemplateSpec { std::string text, label; Json options; };

// A job ID wins over an index, even for numeric IDs. A..Z are positional only without job IDs.
inline int rnaChainKey(const std::string& key, const std::vector<std::string>& chainIds) {
  bool named = false;
  for (size_t i = 0; i < chainIds.size(); ++i) {
    if (chainIds[i].empty()) continue;
    if (chainIds[i] == key) return (int)i;
    named = true;
  }
  auto parseIdx = [](const std::string& s) -> int {
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) return -1;
    errno = 0;
    char* stop = nullptr;
    const long long v = std::strtoll(s.c_str(), &stop, 10);
    if (*stop || errno == ERANGE || v > INT_MAX) return INT_MAX;
    return (int)v;
  };
  if (int v = parseIdx(key); v >= 0) return v;
  if (key.rfind("chain_", 0) == 0) {
    if (int v = parseIdx(key.substr(6)); v >= 0) return v;
  }
  if (!named && key.size() == 1 && key[0] >= 'A' && key[0] <= 'Z') return key[0] - 'A';
  return -1;
}

inline bool isRnaTemplateResidue(const std::string& rawResName) {
  const std::string r = upper(trimWs(rawResName));
  if (r.empty() || r == "." || r == "?") return false;
  static const std::set<std::string> nonRna = {
    // 20 standard amino acids + non-canonical/unknown protein residues
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "UNK", "MSE", "SEC", "PYL",
    // standard DNA residues
    "DA", "DC", "DG", "DT", "DN", "DI", "DU",
  };
  return nonRna.count(r) == 0;
}

inline RnaPositions rnaTemplatePositions(const std::string& text) {
  RnaPositions out;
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
  if (looksLikeCif(text)) {
    cif_detail::checkTemplateCif(text);
    // parseCifAtoms already tracks the first observed pdbx_PDB_model_num and skips subsequent models
    const auto raw = parseCifAtoms(std::string(cif_detail::firstAtomSiteBlock(text)), /*rnaTemplate=*/true);
    std::vector<const CifAtom*> kept;
    kept.reserve(raw.size());
    for (auto& a : raw) {
      if (a.hetero) continue;
      if (!isRnaTemplateResidue(a.resName)) continue;
      if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) || !std::isfinite(a.authSeq)
          || a.authSeq < INT_MIN || a.authSeq > INT_MAX) continue;
      kept.push_back(&a);
    }
    auto residueKey = [](const CifAtom& a) { return a.chain + ":" + a.key; };
    std::vector<AltAtom> alts;
    alts.reserve(kept.size());
    for (auto* a : kept) alts.push_back({residueKey(*a), a->altLoc, a->occupancy});
    const auto keep = chosenAltLocs(alts);
    for (auto* a : kept) {
      if (auto k = keep.find(residueKey(*a)); !a->altLoc.empty() && (k == keep.end() || k->second != a->altLoc)) continue;
      record(a->chain, (long long)a->authSeq, a->name, {a->x, a->y, a->z}, a->hasInsCode);
    }
    return out;
  }
  // PDB ATOM records by fixed column (accept atoms before any MODEL or inside the first MODEL,
  // stop recording coordinates once the first ENDMDL or a second MODEL is reached)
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
  std::vector<AltAtom> alts;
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
    const std::string xs = trimWs(slice(30, 38)), ys = trimWs(slice(38, 46)), zs = trimWs(slice(46, 54));
    if (xs.empty() || ys.empty() || zs.empty()) continue;
    const double x = jsNumberOf(xs), y = jsNumberOf(ys), z = jsNumberOf(zs);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    long long residue = 0;
    if (!parseStrictResSeq(trimWs(slice(22, 26)), residue)) continue;
    const std::string occs = trimWs(slice(54, 60));
    const double occupancy = occs.empty() ? 1.0 : jsNumberOf(occs);
    const std::string chain = slice(21, 22);
    const std::string insCode = trimWs(slice(26, 27));
    const std::string resCanon = std::to_string(residue);
    std::string altKey;
    altKey.reserve(chain.size() + 1 + resCanon.size() + 1 + insCode.size());
    altKey.append(chain); altKey.push_back(':'); altKey.append(resCanon); altKey.push_back('\0'); altKey.append(insCode);
    atoms.push_back({chain, insCode, std::move(altKey), trimWs(slice(12, 16)), trimWs(slice(16, 17)), residue,
                     std::isfinite(occupancy) ? occupancy : 1.0, {x, y, z}});
    alts.push_back({atoms.back().altKey, atoms.back().alt, atoms.back().occupancy});
  }
  const auto keep = chosenAltLocs(alts);
  for (auto& a : atoms) {
    if (auto k = keep.find(a.altKey); !a.alt.empty() && (k == keep.end() || k->second != a.alt)) continue;
    record(a.chain, a.residue, a.name, a.p, !a.insCode.empty());
  }
  return out;
}

// Validate all mappings before a search. The final token layout can include
// atomised residues, so map by polymer index and residue, not token offset.
struct RnaTemplateSlot {
  std::string label;
  std::vector<std::string> warnings;
  std::map<std::pair<int, int>, std::array<double, 3>> coords;
};

inline int rnaInteger(const Json& v, const std::string& what) {
  if (!v.isNumber() || !std::isfinite(v.n) || v.n != std::floor(v.n) || v.n < INT_MIN || v.n > INT_MAX)
    throw std::runtime_error("RNA template " + what + " must be an integer");
  return (int)v.n;
}

inline RnaTemplateSlot mapRnaTemplate(const RnaTemplateSpec& spec, const std::vector<std::string>& sequences,
                                      const std::vector<std::string>& kinds, const std::vector<std::string>& ids) {
  const Json& o = spec.options;
  const RnaPositions file = rnaTemplatePositions(spec.text);
  if (file.chainOrder.empty()) throw std::runtime_error("RNA template: no RNA chains with C1' atoms found in template");
  std::vector<int> rna;
  for (int i = 0; i < (int)kinds.size(); ++i) if (kinds[i] == "rna") rna.push_back(i);
  if (rna.empty()) throw std::runtime_error("RNA template: query has no RNA chains");
  auto check = [&](int i) {
    if (i < 0 || i >= (int)kinds.size() || kinds[i] != "rna")
      throw std::runtime_error("RNA template targets non-RNA chain or unknown chain " + std::to_string(i));
    return i;
  };
  std::map<int, std::string> chains;
  auto add = [&](int i, const std::string& id) {
    if (std::find(file.chainOrder.begin(), file.chainOrder.end(), id) == file.chainOrder.end())
      throw std::runtime_error("RNA template has no RNA chain " + id);
    if (!chains.emplace(check(i), id).second) throw std::runtime_error("RNA template maps a query chain twice");
  };
  const Json *chain = o.get("chain"), *query = o.get("queryChain"), *mapping = o.get("chainMap");
  if (mapping) {
    if (chain || query || !mapping->isObject() || mapping->o.empty())
      throw std::runtime_error("RNA template chainMap must be a nonempty object instead of chain/queryChain");
    for (const auto& [name, id] : mapping->o) {
      if (!id.isString()) throw std::runtime_error("RNA template chainMap values must be file chain IDs");
      const int i = rnaChainKey(name, ids);
      if (i < 0) throw std::runtime_error("RNA template chainMap: unknown query chain " + name);
      add(i, id.s);
    }
  } else if (chain || query) {
    if (chain && !chain->isString()) throw std::runtime_error("RNA template chain must be a file chain ID");
    add(query ? rnaInteger(*query, "queryChain") : rna.front(), chain ? chain->s : file.chainOrder.front());
  } else {
    // Match IDs first. Fall back to RNA-only file order only when no IDs match.
    for (int i : rna) {
      std::string id = i < (int)ids.size() && !ids[i].empty() ? ids[i] : i < 26 ? std::string(1, (char)('A' + i)) : "";
      if (!id.empty() && std::find(file.chainOrder.begin(), file.chainOrder.end(), id) != file.chainOrder.end()) add(i, id);
    }
    if (chains.empty())
      for (size_t k = 0; k < std::min(rna.size(), file.chainOrder.size()); ++k) add(rna[k], file.chainOrder[k]);
  }

  // Ranges, offsets and residue maps may be shared by all mapped chains
  // or keyed by query chain. Reject unknown/duplicate keys and mixed forms.
  auto perChain = [&](const std::string& key, bool nested = false) {
    std::map<int, const Json*> values;
    const Json* v = o.get(key);
    if (!v) return values;
    bool keyed = v->isObject() && !nested;
    if (nested) for (const auto& [name, sub] : v->o) keyed = keyed || sub.isObject();
    if (keyed) {
      if (v->o.empty()) throw std::runtime_error("RNA template " + key + " must not be an empty object");
      for (const auto& [name, sub] : v->o) {
        int i = rnaChainKey(name, ids);
        if (!chains.count(i) || !values.emplace(i, &sub).second)
          throw std::runtime_error("RNA template " + key + ": unknown or duplicate query chain " + name);
      }
    } else {
      for (const auto& [i, id] : chains) values.emplace(i, v);
    }
    return values;
  };
  auto ranges = perChain("ranges"), offsets = perChain("residueOffset"), maps = perChain("residueMap", true);
  RnaTemplateSlot slot;
  slot.label = spec.label;
  for (const auto& [i, id] : chains) {
    const int length = (int)sequences[i].size();
    const Json *range = ranges[i], *map = maps[i], *offset = offsets[i];
    if (map && offset) throw std::runtime_error("RNA template cannot combine residueMap and residueOffset for one chain");
    std::vector<bool> use(length + 1, !range);
    size_t clipped = 0, missing = 0;
    if (range) {
      if (!range->isArray()) throw std::runtime_error("RNA template ranges must be a list of [first, last]");
      for (const auto& r : range->a) {
        if (!r.isArray() || r.a.size() != 2) throw std::runtime_error("RNA template ranges must be a list of [first, last]");
        int lo = rnaInteger(r.a[0], "range start"), hi = rnaInteger(r.a[1], "range end");
        if (lo < 1 || hi < lo) throw std::runtime_error("RNA template ranges must be ordered and one-based");
        if (hi > length) ++clipped;
        if (lo <= length) std::fill(use.begin() + lo, use.begin() + std::min(hi, length) + 1, true);
      }
    }
    const long long delta = offset ? rnaInteger(*offset, "residueOffset") : 0;
    std::map<int, int> residues;
    if (map) {
      if (!map->isObject()) throw std::runtime_error("RNA template residueMap must map query to file residue numbers");
      for (const auto& [key, dest] : map->o) {
        double n = jsNumberOf(key);
        if (!std::isfinite(n) || n < 1 || n > length || n != std::floor(n) || key != std::to_string((int)n))
          throw std::runtime_error("RNA template residueMap: invalid query residue " + key);
        residues.emplace((int)n, rnaInteger(dest, "residueMap"));
      }
    }
    const size_t before = slot.coords.size();
    for (int j = 1; j <= length; ++j) {
      if (!use[j] || (map && !residues.count(j))) continue;
      const long long number = map ? residues.at(j) : j - delta;
      auto at = file.c1.find(id + ":" + std::to_string(number));
      if (at != file.c1.end()) slot.coords[{i, j}] = at->second;
      else if (map) ++missing;
    }
    if (slot.coords.size() == before) {
      if (map) throw std::runtime_error("RNA template residueMap matched 0 tokens");
      if (mapping || chain || query)
        throw std::runtime_error("RNA template mapped 0 tokens for chain " + id + "; check numbering and ranges");
    }
    const std::string who = "query chain " + std::to_string(i) + " (file chain " + id + "): ";
    if (clipped) slot.warnings.push_back(who + "clipped " + std::to_string(clipped) + (clipped == 1 ? " range" : " ranges") +
                                         " at query length " + std::to_string(length));
    if (missing) slot.warnings.push_back(who + "skipped " + std::to_string(missing) +
                                         (missing == 1 ? " residueMap entry" : " residueMap entries") + " without a matching C1' atom");
  }
  if (slot.coords.empty()) throw std::runtime_error("RNA template structure mapped 0 tokens; check chain, residue numbering and ranges");
  return slot;
}

// --template= under nucleo1: <file>[:<chain>][@<query chain>][#<lo>-<hi>[+<lo>-<hi>]], comma-separated slots
inline std::vector<RnaTemplateSpec> rnaTemplateSpecs(const std::string& arg) {
  auto text = [](const std::string& s) { Json v; v.kind = Json::String; v.s = s; return v; };
  auto number = [](double n) { Json v; v.kind = Json::Number; v.n = n; return v; };
  std::vector<RnaTemplateSpec> out;
  if (!arg.empty() && arg.back() == ',') throw std::runtime_error("empty RNA template slot");
  std::istringstream slots(arg);
  for (std::string slot; std::getline(slots, slot, ',');) {
    if (slot.empty()) throw std::runtime_error("empty RNA template slot");
    if (out.size() == MAX_RNA_TEMPLATE_SLOTS) throw std::runtime_error("Nucleo supports at most 4 RNA template slots");
    RnaTemplateSpec spec;
    spec.label = slot;
    spec.options.kind = Json::Object;
    if (size_t hash = slot.rfind('#'); hash != std::string::npos && slot.find_first_of("/\\", hash) == std::string::npos) {
      if (hash + 1 == slot.size() || slot.back() == '+') throw std::runtime_error("empty RNA template range");
      Json ranges; ranges.kind = Json::Array;
      std::istringstream list(slot.substr(hash + 1));
      for (std::string r; std::getline(list, r, '+');) {
        errno = 0;
        char* stop = nullptr;
        const long long lo = std::strtoll(r.c_str(), &stop, 10);
        const long long hi = *stop == '-' ? std::strtoll(stop + 1, &stop, 10) : lo;
        if (r.empty() || *stop || errno == ERANGE || lo < 1 || hi < lo || hi > INT_MAX)
          throw std::runtime_error("--template=" + slot + ": a range is <first>-<last>, residues from 1");
        Json one; one.kind = Json::Array; one.a = {number((double)lo), number((double)hi)};
        ranges.a.push_back(one);
      }
      spec.options.o.push_back({"ranges", ranges});
      slot = slot.substr(0, hash);
    }
    if (size_t at = slot.rfind('@'); at != std::string::npos && slot.find_first_of("/\\", at) == std::string::npos) {
      errno = 0;
      char* stop = nullptr;
      const long long query = std::strtoll(slot.c_str() + at + 1, &stop, 10);
      if (at + 1 == slot.size() || *stop || errno == ERANGE || query < 0 || query > INT_MAX)
        throw std::runtime_error("--template=" + slot + ": @<query chain> counts the polymer chains from 0");
      spec.options.o.push_back({"queryChain", number((double)query)});
      slot = slot.substr(0, at);
    }
    if (size_t colon = slot.rfind(':');
        colon != std::string::npos && slot.find_first_of("/\\", colon) == std::string::npos &&
        !(colon == 1 && std::isalpha((unsigned char)slot[0]))) {
      spec.options.o.push_back({"chain", text(slot.substr(colon + 1))});
      slot = slot.substr(0, colon);
    }
    if (slot.empty()) throw std::runtime_error("empty RNA template path");
    spec.text = readFile(slot);
    out.push_back(std::move(spec));
  }
  return out;
}

inline std::vector<RnaTemplateSpec> rnaTemplatesFromJob(const Json& job, const std::string& family, const std::string& jobDir) {
  std::vector<RnaTemplateSpec> out;
  const Json* block = job.get("nucleo");
  if (!block) return out;
  if (family != "nucleo1") throw std::runtime_error("the job's nucleo block requires --model=nucleo1");
  if (!block->isObject()) throw std::runtime_error("nucleo must be an object");
  for (const auto& [key, value] : block->o)
    if (key != "templates") throw std::runtime_error("unsupported nucleo field: " + key);
  static const std::set<std::string> known = {"path", "text", "chain", "queryChain", "chainMap", "residueOffset", "residueMap", "ranges"};
  if (const Json* templates = block->get("templates"); templates) {
    if (!templates->isArray()) throw std::runtime_error("nucleo.templates must be a list");
    if (templates->a.size() > MAX_RNA_TEMPLATE_SLOTS) throw std::runtime_error("Nucleo supports at most 4 RNA template slots");
    for (size_t k = 0; k < templates->a.size(); ++k) {
      const Json& one = templates->a[k];
      const Json* path = one.get("path"), *text = one.get("text");
      if (!one.isObject() || (path != nullptr) == (text != nullptr) || !(path ? path : text)->isString())
        throw std::runtime_error("nucleo.templates[" + std::to_string(k) + "]: a template names its structure by \"path\" or carries it as \"text\"");
      for (const auto& [key, value] : one.o)
        if (!known.count(key)) throw std::runtime_error("RNA template: unsupported field " + key);
      if ((path ? path : text)->s.empty()) throw std::runtime_error("RNA template path or text is empty");
      std::string resolvedPath;
      if (path) {
        const std::filesystem::path p(path->s);
        resolvedPath = (!jobDir.empty() && p.is_relative()) ? (std::filesystem::path(jobDir) / p).string() : path->s;
      }
      out.push_back({path ? readFile(resolvedPath) : text->s, path ? path->s : "the job's template " + std::to_string(k), one});
    }
  }
  return out;
}

inline void nucleoTemplates(Entries& E, std::vector<std::string>& said, const Batch& b, const std::vector<RnaTemplateSlot>& slots) {
  if (slots.empty()) return;
  E.m("batch.rnaTemplates", (double)slots.size());
  for (size_t k = 0; k < slots.size(); ++k) {
    const auto& slot = slots[k];
    for (const auto& w : slot.warnings) said.push_back("warning: RNA template " + std::to_string(k) + ", " + w);
    int covered = 0;
    std::vector<float> coords((size_t)b.tokens * 3, 0.f), mask(b.tokens, 0.f);
    for (int t = 0; t < b.tokens; ++t) {
      auto at = slot.coords.find({b.asymId[t] - 1, b.residueIndex[t]});
      if (at == slot.coords.end()) continue;
      for (int d = 0; d < 3; ++d) coords[(size_t)t * 3 + d] = (float)at->second[d];
      mask[t] = 1.f;
      ++covered;
    }
    if (!covered) throw std::runtime_error("RNA template has no mapped tokens after featurisation");
    const std::string p = "batch.rnaTemplate." + std::to_string(k);
    E.t(p + ".coords", std::move(coords));
    E.t(p + ".mask", std::move(mask));
    said.push_back("rna template " + std::to_string(k) + ": " + slot.label + ", " + std::to_string(covered) + " tokens");
  }
}

}  // namespace lf
