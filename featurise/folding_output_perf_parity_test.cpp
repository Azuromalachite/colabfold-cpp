// Standalone byte-exact parity, edge-case, error-path, and paired ABBA benchmark suite
// for featurise/folding_output.h (against verbatim origin/faster@18d977e baseline):
//   - single-pass userCCD merge + zero-Block unused-component skipping in publishCif()
//   - flat open-addressed MRU StringInterner, FlatEpMap/FlatEpSet, FlatEdgeSet/FlatEdgeMap,
//     0-alloc monotonic ID check, and isFiniteJsNumberFast coordinate validation
//   - lazy source chemistry derivation + flat tables in restoreAnnotations()
//   - buffered 64 KB + parallel-stripe fastSerializeCif(), O(1) modelResidueNumbering index,
//     and centi-LUT parseDoubleFastOrJs() in prepareFinalizeOne() / finalizeAll()
//
// Compile & run (default < 1.5 s; pass --bench [--rounds=7] for paired ABBA timings):
//   g++ -std=c++17 -O2 -ffp-contract=off -pthread -Wall -Wextra -I. -Ifeaturise featurise/folding_output_perf_parity_test.cpp -ldl -o folding_output_perf_parity_test && ./folding_output_perf_parity_test --bench
#include "folding_output.h"
#include <algorithm>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using lf::Json;
using namespace lf::input;

namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

void check(bool ok, const std::string& msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

// Compact self-contained SHA-256 for byte-exact parity digests without external OpenSSL deps.
struct Sha256 {
  static std::string hex(std::string_view data) {
    static constexpr uint32_t K[64] = {
      0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
      0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
      0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
      0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
      0x27b70a85u,0x2e1b2138u,0x4d2c6dfc,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
      0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
      0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
      0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32 - n)); };
    uint32_t h[8] = {
      0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
      0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    const uint64_t bitLen = (uint64_t)data.size() * 8ULL;
    const size_t padLen = ((data.size() + 9 + 63) / 64) * 64;
    std::vector<uint8_t> msg(padLen, 0);
    if (!data.empty()) std::memcpy(msg.data(), data.data(), data.size());
    msg[data.size()] = 0x80u;
    for (int i = 0; i < 8; ++i) msg[padLen - 1 - (size_t)i] = (uint8_t)((bitLen >> (i * 8)) & 0xFFu);

    for (size_t off = 0; off < padLen; off += 64) {
      uint32_t w[64];
      for (int i = 0; i < 16; ++i) {
        const uint8_t* p = msg.data() + off + (size_t)i * 4;
        w[i] = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
      }
      for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
      }
      uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
      for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
        const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
      }
      h[0] += a; h[1] += b; h[2] += c; h[3] += d;
      h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
      for (int b = 0; b < 8; ++b) out[(size_t)i * 8 + (size_t)b] = kHex[(h[i] >> ((7 - b) * 4)) & 0xFu];
    }
    return out;
  }
};

// ---- Verbatim origin/faster@18d977e baseline implementation (post-#395 & #399) ----
namespace base18d977e {

struct PackedEp {
  uint32_t chain, atom;
  int res;
  bool operator==(const PackedEp& o) const noexcept { return chain == o.chain && atom == o.atom && res == o.res; }
};
struct PackedEpHash {
  size_t operator()(const PackedEp& e) const noexcept {
    uint64_t h = ((uint64_t)e.chain << 32) | e.atom;
    h ^= (uint64_t)(uint32_t)e.res * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
    return (size_t)h;
  }
};
struct StringInterner {
  std::deque<std::string> arena;
  std::unordered_map<std::string_view, uint32_t> map;
  uint32_t intern(std::string_view sv) {
    auto it = map.find(sv);
    if (it != map.end()) return it->second;
    const uint32_t id = (uint32_t)arena.size();
    arena.emplace_back(sv);
    map.emplace(arena.back(), id);
    return id;
  }
  bool lookup(std::string_view sv, uint32_t& id) const noexcept {
    auto it = map.find(sv);
    if (it == map.end()) return false;
    id = it->second;
    return true;
  }
};
struct SiteCols {
  const std::vector<std::string> *authSeq = nullptr, *labelSeq = nullptr, *asym = nullptr,
                                 *atomId = nullptr, *compId = nullptr, *elem = nullptr;
  static const std::vector<std::string>* findCol(const Category& cat, const char* k) noexcept {
    auto it = cat.find(k);
    return it == cat.end() ? nullptr : &it->second;
  }
  void bind(const Category& cat) noexcept {
    authSeq = findCol(cat, "auth_seq_id");
    labelSeq = findCol(cat, "label_seq_id");
    asym = findCol(cat, "label_asym_id");
    atomId = findCol(cat, "label_atom_id");
    compId = findCol(cat, "label_comp_id");
    elem = findCol(cat, "type_symbol");
  }
  static const std::string& cell(const std::vector<std::string>* col, size_t i) {
    static const std::string kQmark = "?";
    return col ? col->at(i) : kQmark;
  }
};
inline int parseResidueId(const std::string& raw) {
  const char* p = raw.data();
  const char* e = p + raw.size();
  if (p < e && ((*p >= '0' && *p <= '9') || *p == '-')) {
    int v = 0;
    const auto r = std::from_chars(p, e, v);
    if (r.ec == std::errc{} && r.ptr == e) return v;
  }
  return integer(number(lf::jsNumberOf(raw)), "output residue", INT32_MIN);
}

inline void publishCifBase(Block& predicted, const Json& job, const std::map<std::string,std::string>& chains) {
  for (auto& [name, cat] : predicted) for (auto& [key, values] : cat)
    if ((key.size() >= 7 && key.substr(key.size()-7) == "asym_id") || (name == "struct_asym" && key == "id"))
      for (auto& v : values) {
        auto it = chains.find(v);
        if (it == chains.end()) throw std::runtime_error("Unexpected native output chain " + v);
        v = it->second;
      }
  if (!predicted.count("atom_site")) throw std::runtime_error("Native output has no atom sites");
  const auto& sites = predicted.at("atom_site");
  if (!sites.count("id") || sites.at("id").empty()) throw std::runtime_error("Native output has no atom IDs");
  const auto& colId = sites.at("id");
  const size_t nAtoms = colId.size();
  auto colPtr = [&](const char* k) -> const std::vector<std::string>* {
    auto it = sites.find(k);
    return it == sites.end() ? nullptr : &it->second;
  };
  const auto* pAuthSeq = colPtr("auth_seq_id");
  const auto* pLabelSeq = colPtr("label_seq_id");
  const auto* pAsym = colPtr("label_asym_id");
  const auto* pAtomId = colPtr("label_atom_id");
  const auto* pX = colPtr("Cartn_x");
  const auto* pY = colPtr("Cartn_y");
  const auto* pZ = colPtr("Cartn_z");
  static const std::string kQmark = "?";
  auto cell = [&](const std::vector<std::string>* col, size_t i) -> const std::string& {
    return col ? col->at(i) : kQmark;
  };
  std::unordered_set<std::string_view> ids;
  ids.reserve(nAtoms * 2 + 16);
  StringInterner chainIntern, atomIntern;
  std::unordered_map<PackedEp, size_t, PackedEpHash> atoms;
  atoms.reserve(nAtoms * 2 + 16);
  auto findAtom = [&](const std::string& ch, int res, const std::string& atName) {
    uint32_t cid = 0, aid = 0;
    if (!chainIntern.lookup(ch, cid) || !atomIntern.lookup(atName, aid)) return atoms.end();
    return atoms.find({cid, aid, res});
  };
  auto hasAtom = [&](const Endpoint& ep) {
    return findAtom(std::get<0>(ep), std::get<1>(ep), std::get<2>(ep)) != atoms.end();
  };
  std::map<std::pair<std::string, int>, int> nonpolyToNative;
  std::map<std::string, int> nonpolyNext;
  for (size_t i = 0; i < nAtoms; ++i) {
    const auto& author = cell(pAuthSeq, i);
    const auto& label = cell(pLabelSeq, i);
    const auto& ch = cell(pAsym, i);
    const int res = parseResidueId(absent(author) ? label : author);
    const PackedEp pk{chainIntern.intern(ch), atomIntern.intern(cell(pAtomId, i)), res};
    if (!ids.emplace(colId[i]).second || !atoms.emplace(pk, i).second)
      throw std::runtime_error("Duplicate predicted atom identity");
    if (absent(label)) {
      const std::pair<std::string, int> key{ch, res};
      if (!nonpolyToNative.count(key)) nonpolyToNative[key] = ++nonpolyNext[key.first];
    }
    if (!std::isfinite(lf::jsNumberOf(cell(pX, i))) || !std::isfinite(lf::jsNumberOf(cell(pY, i))) ||
        !std::isfinite(lf::jsNumberOf(cell(pZ, i))))
      throw std::runtime_error("Native output has missing/nonfinite coordinates");
  }
  const auto* jobNumbering = job.get("residueNumbering");
  auto nativeEndpoint = [&](const Endpoint& ep) -> Endpoint {
    if (jobNumbering && jobNumbering->get(std::get<0>(ep))) return ep;
    auto it = nonpolyToNative.find({std::get<0>(ep), std::get<1>(ep)});
    return it == nonpolyToNative.end() ? ep : Endpoint{std::get<0>(ep), it->second, std::get<2>(ep)};
  };
  std::map<Edge, std::pair<std::string,std::string>> declared;
  if (const auto* pairs = job.get("bondedAtomPairs"); !Json::absent(pairs)) {
    const auto *types = job.get("bondedAtomTypes"), *orders = job.get("bondedAtomOrders");
    auto convertedMse = [&](const std::string& chain, int position, int residue) {
      const auto sd = findAtom(chain, residue, "SD");
      if (sd == atoms.end() || at(sites, "label_comp_id", sd->second) != "MET" ||
          findAtom(chain, residue, "SE") != atoms.end()) return false;
      auto mse = [](const Json* v) {
        const auto code = v ? lf::upper(lf::trimWs(v->s)) : "";
        return code == "MSE" || code == "CCD_MSE";
      };
      for (const auto& entry : job.get("sequences")->a) {
        const auto& [kind, body] = entry.o.at(0);
        const auto cids = chainIdsOf(body);
        if (std::find(cids.begin(), cids.end(), chain) == cids.end()) continue;
        if (kind == "ligand") {
          const auto* codes = body.get("ccdCodes");
          if (codes && codes->isArray()) codes = codes->a.size() == 1 ? &codes->a[0] : nullptr;
          return position == 1 && mse(codes);
        }
        if (const auto* mods = body.get("modifications")) for (const auto& mod : mods->a) {
          const auto* type = Json::absent(mod.get("ptmType")) ? mod.get("modificationType") : mod.get("ptmType");
          const auto* pos = Json::absent(mod.get("ptmPosition")) ? mod.get("basePosition") : mod.get("ptmPosition");
          if (mse(type) && lf::jsToNumber(pos) == position) return true;
        }
      }
      return false;
    };
    for (size_t i = 0; i < pairs->a.size(); ++i) {
      auto end = [&](const Json& v) -> Endpoint {
        auto chain = string(&v.a.at(0), "bond chain");
        const int position = integer(v.a.at(1), "bond residue", 1);
        const int residue = numbered(job, "residueNumbering", chain, position);
        auto atom = string(&v.a.at(2), "bond atom");
        if (atom == "SE" && convertedMse(chain, position, residue)) atom = "SD";
        return {chain, residue, atom};
      };
      const auto key = edge(end(pairs->a[i].a.at(0)), end(pairs->a[i].a.at(1)));
      std::pair<std::string,std::string> metadata{Json::absent(types) ? "covale" : types->a.at(i).s,
                                                  Json::absent(orders) ? "?" : orders->a.at(i).s};
      if (declared.count(key) && declared.at(key) != metadata) throw std::runtime_error("Conflicting input bond metadata");
      declared[key] = metadata;
    }
  }
  if (predicted.count("struct_conn")) {
    const auto* topology = job.get("_bondsAreTopology");
    std::set<Edge> backbone;
    for (const auto& entry : job.get("sequences")->a) {
      const auto& [kind, body] = entry.o.at(0);
      if (kind != "protein" && kind != "rna" && kind != "dna") continue;
      const auto* sequence = body.get("sequence");
      if (!sequence || !sequence->isString()) continue;
      for (const auto& chain : chainIdsOf(body)) for (size_t i = 1; i < sequence->s.size(); ++i)
        backbone.insert(edge({chain, numbered(job, "residueNumbering", chain, (int)i), kind == "protein" ? "C" : "O3'"},
                             {chain, numbered(job, "residueNumbering", chain, (int)(i+1)), kind == "protein" ? "N" : "P"}));
    }
    auto& links = predicted.at("struct_conn");
    const size_t n = links.at("id").size();
    if (!links.count("pdbx_value_order")) links["pdbx_value_order"].assign(n, "?");
    std::set<std::string> kinds;
    std::vector<size_t> keep;
    for (size_t i = 0; i < n; ++i) {
      const auto a = endpoint(links, "ptnr1_", i), b = endpoint(links, "ptnr2_", i);
      if (!hasAtom(a) || !hasAtom(b)) throw std::runtime_error("Emitted bond refers to absent atoms");
      auto it = declared.find(edge(nativeEndpoint(a), nativeEndpoint(b)));
      if (it == declared.end()) it = declared.find(edge(a,b));
      if (it != declared.end()) {
        auto& type = links.at("conn_type_id")[i]; auto& order = links.at("pdbx_value_order")[i];
        const auto& [kind, expected] = it->second;
        if (type == "covale" && kind == "metalc" && absent(order)) type = "metalc";
        if (type != kind && !(type == "disulf" && kind == "covale")) throw std::runtime_error("Predicted bond type conflicts with input");
        if (!absent(expected)) {
          std::string current = order;
          std::transform(current.begin(), current.end(), current.begin(), [](unsigned char c) { return (char)std::tolower(c); });
          if (!absent(current) && current != expected) throw std::runtime_error("Predicted bond order conflicts with input");
          order = expected;
        }
      }
      auto& type = links.at("conn_type_id")[i];
      const auto& order = links.at("pdbx_value_order")[i];
      if (type == "covale" && backbone.count(edge(a,b)) && (absent(order) || lf::upper(order) == "SING") &&
          (!topology || !topology->b || it != declared.end())) continue;
      auto cysteineSulfur = [&](const Endpoint& atom) {
        return std::get<2>(atom) == "SG" && at(sites, "label_comp_id", findAtom(std::get<0>(atom), std::get<1>(atom), std::get<2>(atom))->second) == "CYS" &&
               at(sites, "type_symbol", findAtom(std::get<0>(atom), std::get<1>(atom), std::get<2>(atom))->second) == "S";
      };
      if (type == "covale" && cysteineSulfur(a) && cysteineSulfur(b) && (absent(order) || lf::upper(order) == "SING"))
        type = "disulf";
      keep.push_back(i);
      kinds.insert(type);
    }
    for (auto& [name, values] : links) {
      std::vector<std::string> selected;
      for (size_t i : keep) selected.push_back(values.at(i));
      values = std::move(selected);
    }
    if (keep.empty()) predicted.erase("struct_conn");
    if (!kinds.empty()) {
      auto& type = predicted["struct_conn_type"];
      auto& known = type["id"];
      for (const auto& k : kinds) if (std::find(known.begin(), known.end(), k) == known.end()) {
        for (auto& [col, vals] : type) if (col != "id") vals.push_back("?");
        known.push_back(k);
      }
    }
  }
  if (const auto* user = job.get("userCCD"); user && user->isString()) {
    std::unordered_set<std::string_view> present;
    const auto& compCol = sites.at("label_comp_id");
    present.reserve(compCol.size() < 64 ? compCol.size() * 2 + 1 : 128);
    for (const auto& c : compCol) present.insert(c);
    static constexpr std::array<const char*, 3> kCats = {"chem_comp", "chem_comp_atom", "chem_comp_bond"};
    struct PendingCat { std::string code; Category data; size_t rows; };
    std::array<std::vector<PendingCat>, 3> pending;
    std::array<std::unordered_map<std::string, size_t>, 3> lastOwner;
    std::array<std::set<std::string>, 3> extraCols;
    std::array<uint8_t, 3> touched{};
    for (const auto& rawBlock : lf::splitCifDataBlocks(user->s)) {
      auto block = cif(rawBlock);
      const auto ccIt = block.find("chem_comp");
      if (ccIt == block.end()) continue;
      const auto code = at(ccIt->second, "id", 0);
      if (!present.count(code)) continue;
      if (ccIt->second.at("id").size() != 1)
        throw std::runtime_error("Expected one _chem_comp.id per userCCD block");
      for (size_t ci = 0; ci < kCats.size(); ++ci) {
        const char* cat = kCats[ci];
        auto bit = block.find(cat);
        if (bit == block.end()) continue;
        auto& replacement = bit->second;
        const char* id = ci == 0 ? "id" : "comp_id";
        const size_t rows = replacement.begin()->second.size();
        if (!replacement.count(id)) replacement[id].assign(rows, code);
        for (const auto& owner : replacement.at(id))
          if (owner != code) throw std::runtime_error(std::string(cat) + ".comp_id conflicts with _chem_comp.id " + code);
        for (const auto& [k, v] : replacement) {
          if (v.size() != rows) throw std::runtime_error(std::string("Ragged userCCD category ") + cat);
          extraCols[ci].insert(k);
        }
        touched[ci] = 1;
        lastOwner[ci][code] = pending[ci].size();
        pending[ci].push_back({code, std::move(replacement), rows});
      }
    }
    for (size_t ci = 0; ci < kCats.size(); ++ci) {
      if (!touched[ci]) continue;
      const char* cat = kCats[ci];
      const char* id = ci == 0 ? "id" : "comp_id";
      auto& target = predicted[cat];
      std::set<std::string> columns = std::move(extraCols[ci]);
      for (const auto& [k, v] : target) { (void)v; columns.insert(k); }
      std::vector<std::string> colNames(columns.begin(), columns.end());
      std::vector<const std::vector<std::string>*> oldCols(colNames.size(), nullptr);
      for (size_t j = 0; j < colNames.size(); ++j) {
        auto it = target.find(colNames[j]);
        if (it != target.end()) oldCols[j] = &it->second;
      }
      const auto idIt = target.find(id);
      const size_t old = idIt != target.end() ? idIt->second.size() : 0;
      const auto& owners = lastOwner[ci];
      std::vector<uint8_t> keepOld(old, 0);
      size_t totalRows = 0;
      for (size_t i = 0; i < old; ++i) {
        if (!owners.count(idIt->second[i])) { keepOld[i] = 1; ++totalRows; }
      }
      for (size_t idx = 0; idx < pending[ci].size(); ++idx) {
        if (owners.at(pending[ci][idx].code) == idx) totalRows += pending[ci][idx].rows;
      }
      Category merged;
      std::vector<std::vector<std::string>*> dstCols(colNames.size(), nullptr);
      for (size_t j = 0; j < colNames.size(); ++j) {
        auto& dst = merged[colNames[j]];
        dst.reserve(totalRows);
        dstCols[j] = &dst;
      }
      static const std::string kQmarkLocal = "?";
      for (size_t i = 0; i < old; ++i) {
        if (!keepOld[i]) continue;
        for (size_t j = 0; j < colNames.size(); ++j) {
          const auto* src = oldCols[j];
          dstCols[j]->push_back((src && i < src->size()) ? (*src)[i] : kQmarkLocal);
        }
      }
      for (size_t idx = 0; idx < pending[ci].size(); ++idx) {
        if (owners.at(pending[ci][idx].code) != idx) continue;
        const auto& rep = pending[ci][idx].data;
        const size_t rows = pending[ci][idx].rows;
        for (size_t j = 0; j < colNames.size(); ++j) {
          auto rit = rep.find(colNames[j]);
          auto* dst = dstCols[j];
          if (rit != rep.end() && rit->second.size() >= rows) {
            dst->insert(dst->end(), rit->second.begin(), rit->second.begin() + (std::ptrdiff_t)rows);
          } else {
            for (size_t i = 0; i < rows; ++i)
              dst->push_back((rit != rep.end() && i < rit->second.size()) ? rit->second[i] : kQmarkLocal);
          }
        }
      }
      target = std::move(merged);
    }
  }
}

inline void restoreAnnotationsBase(Block& predicted, const Block& source, const Json& job) {
  const auto origIt = source.find("atom_site");
  if (origIt == source.end()) return;
  const auto& original = origIt->second;
  bool annotated = false;
  for (const auto& [name, vals] : original) { (void)vals; annotated |= designAnnotation(name); }
  for (const auto& [name, category] : source) { (void)category; annotated |= designAnnotation(name); }
  if (!annotated) return;
  auto& sites = predicted.at("atom_site");
  const size_t oldCount = original.begin()->second.size();
  size_t newCount = sites.at("id").size();
  bool haveSourceChem = false;
  rfd4p::cif::AtomSite sourceAtoms;
  std::vector<rfd4p::cif::Bond> sourceBonds;
  auto ensureSourceChem = [&] {
    if (!haveSourceChem) {
      sourceAtoms = rfd4p::cif::readAtomSite(source);
      rfd4p::cif::deriveChemistry(sourceAtoms, source);
      sourceBonds = lf::input::structuralBonds(sourceAtoms, source);
      haveSourceChem = true;
    }
  };
  struct LigandChain {
    size_t length = 0;
    std::map<int, std::string> native;
    std::map<int, int> positions;
    bool exact = true, ordinal = true;
  };
  std::map<std::string, LigandChain> ligands;
  if (const auto* seqs = job.get("sequences"); seqs && seqs->isArray()) {
    for (const auto& entry : seqs->a) {
      const auto& [kind, body] = entry.o.at(0);
      if (kind != "ligand") continue;
      const auto* codes = body.get("ccdCodes");
      const size_t count = codes && codes->isArray() ? codes->a.size() : 1;
      for (const auto& c : chainIdsOf(body)) ligands[c].length = count;
    }
  }
  StringInterner chainIntern, atomIntern;
  const uint32_t idCarbon = atomIntern.intern("C");
  SiteCols siteCols, origCols;
  siteCols.bind(sites);
  origCols.bind(original);
  auto readRes = [](const SiteCols& cols, size_t i) {
    const auto& author = SiteCols::cell(cols.authSeq, i);
    const auto& label = SiteCols::cell(cols.labelSeq, i);
    return parseResidueId(absent(author) ? label : author);
  };
  std::unordered_map<PackedEp, size_t, PackedEpHash> destination;
  destination.reserve(newCount * 2 + 16);
  const bool hasLigands = !ligands.empty();
  for (size_t i = 0; i < newCount; ++i) {
    const auto& chain = SiteCols::cell(siteCols.asym, i);
    const int res = readRes(siteCols, i);
    const auto& atom = SiteCols::cell(siteCols.atomId, i);
    const PackedEp key{chainIntern.intern(chain), atomIntern.intern(atom), res};
    if (!destination.emplace(key, i).second) throw std::runtime_error("Duplicate predicted atom identity");
    if (!hasLigands) continue;
    auto ligand = ligands.find(chain);
    if (ligand == ligands.end()) continue;
    const auto& code = SiteCols::cell(siteCols.compId, i);
    const auto entry = ligand->second.native.emplace(res, code).first;
    if (absent(code) || entry->second != code) throw std::runtime_error("Ambiguous predicted ligand component");
  }
  if (hasLigands) for (size_t i = 0; i < oldCount; ++i) {
    const auto& chain = SiteCols::cell(origCols.asym, i);
    const auto it = ligands.find(chain);
    if (it == ligands.end()) continue;
    const int residue = readRes(origCols, i);
    auto& ligand = it->second;
    auto& positions = ligand.positions;
    const int position = positions.emplace(residue, (int)positions.size() + 1).first->second;
    const auto& code = SiteCols::cell(origCols.compId, i);
    const auto& native = ligand.native;
    ligand.exact &= native.count(residue) && native.at(residue) == code;
    ligand.ordinal &= native.count(position) && native.at(position) == code;
  }
  for (const auto& [chain, ligand] : ligands) {
    if (ligand.positions.empty()) continue;
    if (ligand.positions.size() != ligand.length || ligand.native.size() != ligand.length ||
        (!ligand.exact && !ligand.ordinal))
      throw std::runtime_error("Ambiguous ligand residue mapping for annotations on chain " + chain);
    if (ligand.exact && ligand.ordinal) for (const auto& [id, position] : ligand.positions)
      if (id != position) throw std::runtime_error("Conflicting ligand numberings for annotations on chain " + chain);
  }
  std::unordered_set<PackedEp, PackedEpHash> seen;
  seen.reserve(oldCount * 2 + 16);
  std::vector<int> mapping(oldCount, -1);
  for (size_t i = 0; i < oldCount; ++i) {
    const auto& chain = SiteCols::cell(origCols.asym, i);
    int res = readRes(origCols, i);
    const auto& atom = SiteCols::cell(origCols.atomId, i);
    std::map<std::string, LigandChain>::iterator ligand = hasLigands ? ligands.find(chain) : ligands.end();
    if (ligand != ligands.end() && !ligand->second.exact)
      res = ligand->second.positions.at(res);
    const PackedEp key{chainIntern.intern(chain), atomIntern.intern(atom), res};
    if (!seen.insert(key).second) throw std::runtime_error("Ambiguous atom identity for annotation transport");
    const auto found = destination.find(key);
    if (ligand != ligands.end() && found != destination.end()) {
      const auto& element = SiteCols::cell(origCols.elem, i);
      const auto& emitted = SiteCols::cell(siteCols.elem, found->second);
      if (!absent(element) && !absent(emitted) && lf::upper(element) != lf::upper(emitted))
        throw std::runtime_error("Ligand atom element differs from prediction");
    }
    if (found != destination.end()) {
      mapping[i] = (int)found->second;
      continue;
    }
    ensureSourceChem();
    const auto carbon = destination.find({key.chain, idCarbon, key.res});
    if (optionalTerminalOxt(source, i, job, sourceAtoms, sourceBonds) && carbon != destination.end() &&
        at(sites, "label_comp_id", carbon->second) == at(original, "label_comp_id", i)) {
      for (const auto* name : {"B_iso_or_equiv", "occupancy"})
        if (!sites.count(name)) sites[name].assign(newCount, "?");
      size_t next = newCount + 1;
      while (std::find(sites.at("id").begin(), sites.at("id").end(), std::to_string(next)) != sites.at("id").end()) ++next;
      const size_t position = carbon->second + 1;
      for (auto& [name, values] : sites) values.insert(values.begin() + (std::ptrdiff_t)position, values.at(carbon->second));
      for (const auto* name : {"label_atom_id", "auth_atom_id", "type_symbol", "pdbx_formal_charge"})
        if (sites.count(name)) sites.at(name).at(position) = at(original, name, i);
      sites.at("id").at(position) = std::to_string(next);
      for (const auto* name : {"Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv"}) sites.at(name).at(position) = "?";
      sites.at("occupancy").at(position) = "0";
      siteCols.bind(sites);
      for (auto& [identity, index] : destination) if (index >= position) ++index;
      for (auto& index : mapping) if (index >= (int)position) ++index;
      destination.emplace(key, position);
      mapping[i] = (int)position;
      ++newCount;
    }
  }
  for (const auto& [name, vals] : original) if (designAnnotation(name)) {
    if (vals.size() != oldCount) throw std::runtime_error("Annotation column length differs from source atoms");
    auto& column = sites[name]; column.assign(newCount, "?");
    for (size_t i = 0; i < oldCount; ++i) {
      if (mapping[i] >= 0) column[(size_t)mapping[i]] = vals[i];
      else if (!absent(vals[i])) throw std::runtime_error("Annotated source atom is absent from prediction: " + name);
    }
  }
  for (const auto& [name, category] : source) if (designAnnotation(name)) {
    Category restored = category;
    bool indexed = false;
    for (auto& [key, vals] : restored) if (key.rfind("idx", 0) == 0) {
      indexed = true;
      for (auto& val : vals) {
        const int index = integer(number(lf::jsNumberOf(val)), "annotation atom index");
        if (index >= (int)oldCount || mapping[(size_t)index] < 0)
          throw std::runtime_error("Sparse annotation endpoint is absent from prediction: " + name);
        val = std::to_string(mapping[(size_t)index]);
      }
    }
    if (!indexed) throw std::runtime_error("Annotation category has no atom indices: " + name);
    predicted[name] = std::move(restored);
  }
}

inline conf_detail::PreparedSample prepareFinalizeOneBase(
    const Json& job, const Block* annotationSource, const Json* bioemuRef,
    const fs::path& output, const std::string& model, const std::string& physicalityMode = "high_quality",
    bool allowInnerParallel = true, std::mutex* cifMu = nullptr, bool summaryOnly = false) {
  std::string cifRaw = read(output);
  const fs::path stem = output.parent_path() / output.stem();
  const fs::path fullPath = stem.string() + "_confidences.json", summaryPath = stem.string() + "_summary_confidences.json";
  detail_io::MappedReadFile fullMapped;
  std::exception_ptr fullReadErr;
  conf_detail::FastConfDoc fastDoc;
  bool useFastConf = false;
  try {
    fullMapped = detail_io::MappedReadFile::open(fullPath);
    useFastConf = conf_detail::tryParseFastConfDoc(fullMapped.view(), fastDoc, summaryOnly)
        && (model == "bioemu2" || (fastDoc.find("pae") != nullptr && fastDoc.find("pae")->isFlat));
    if (!useFastConf) {
      std::vector<conf_detail::FastConfEntry>{}.swap(fastDoc.entries);
    } else {
      fullMapped.reset();
    }
  } catch (...) {
    fullMapped.reset();
    std::vector<conf_detail::FastConfEntry>{}.swap(fastDoc.entries);
    fullReadErr = std::current_exception();
  }
  Block predicted;
  {
    std::unique_lock<std::mutex> lk;
    if (cifMu) lk = std::unique_lock<std::mutex>(*cifMu);
    predicted = cif(cifRaw);
  }
  std::string{}.swap(cifRaw);
  if (fullReadErr) std::rethrow_exception(fullReadErr);

  Json fullDom;
  if (!useFastConf) {
    fullDom = lf::JsonReader(fullMapped.view(), true).parse();
    fullMapped.reset();
  }
  if (summaryOnly) fs::remove(fullPath);
  auto summary = json(read(summaryPath));
  auto& tokens = useFastConf ? fastDoc.fieldJson("token_chain_ids") : field(fullDom, "token_chain_ids");
  if (!tokens.isArray() || tokens.a.empty()) throw std::runtime_error("Native confidence output has no token identities");
  std::vector<std::string> native;
  for (const auto& c : tokens.a) {
    const auto id = string(&c, "token chain");
    if (std::find(native.begin(), native.end(), id) == native.end()) native.push_back(id);
  }
  const auto chains = mapChains(native, job, model);
  {
    std::unique_lock<std::mutex> lk;
    if (cifMu) lk = std::unique_lock<std::mutex>(*cifMu);
    publishCifBase(predicted, job, chains);
  }
  for (auto& c : tokens.a) c.s = chains.at(c.s);
  auto& resids = useFastConf ? fastDoc.fieldJson("token_res_ids") : field(fullDom, "token_res_ids");
  if (!resids.isArray() || resids.a.size() != tokens.a.size()) throw std::runtime_error("Token residue identities have the wrong length");
  if (!af2(model) && model != "bioemu2") for (size_t i = 0; i < resids.a.size(); ++i) {
    const auto& chain = tokens.a[i].s;
    const auto* byChain = job.get("modelResidueNumbering");
    const auto* modelIds = byChain ? byChain->get(chain) : nullptr;
    int id = integer(resids.a[i], "token residue", INT32_MIN), position = id;
    if (modelIds) {
      auto p = std::find_if(modelIds->a.begin(), modelIds->a.end(), [&](const auto& v) { return v.n == id; });
      if (p == modelIds->a.end()) throw std::runtime_error("Token residue absent from prepared input");
      position = (int)(p - modelIds->a.begin()) + 1;
    }
    resids.a[i] = number(numbered(job, "residueNumbering", chain, position));
  }
  const auto& sites = predicted.at("atom_site");
  const size_t nAtoms = sites.at("id").size();
  const auto itAsym = sites.find("label_asym_id");
  const auto itBfac = sites.find("B_iso_or_equiv");
  const std::vector<std::string>* asymCol = itAsym != sites.end() ? &itAsym->second : nullptr;
  const std::vector<std::string>* bfacCol = itBfac != sites.end() ? &itBfac->second : nullptr;
  const bool isBioemu = (model == "bioemu2");
  Json atomChains = array(), plddts = array();
  atomChains.a.reserve(nAtoms);
  plddts.a.reserve(nAtoms);
  static const std::string kQMark = "?";
  for (size_t i = 0; i < nAtoms; ++i) {
    atomChains.a.push_back(value(asymCol ? asymCol->at(i) : kQMark));
    const std::string& b = bfacCol ? bfacCol->at(i) : kQMark;
    if (isBioemu || absent(b)) {
      plddts.a.emplace_back();
    } else {
      Json& pj = plddts.a.emplace_back();
      pj.kind = Json::Number;
      bool simpleNum = !b.empty() && ((b[0] >= '0' && b[0] <= '9') || b[0] == '-');
      if (simpleNum) {
        for (size_t k = 1; k < b.size(); ++k) {
          const unsigned char ch = (unsigned char)b[k];
          if (!((ch >= '0' && ch <= '9') || ch == '.')) { simpleNum = false; break; }
        }
      }
      if (simpleNum) {
        char* end = nullptr;
        errno = 0;
        const double dv = std::strtod(b.c_str(), &end);
        pj.n = (end && *end == '\0' && end != b.c_str() && errno == 0) ? dv : lf::jsNumberOf(b);
      } else {
        pj.n = lf::jsNumberOf(b);
      }
    }
  }
  if (useFastConf) {
    fastDoc.fieldJson("atom_chain_ids") = std::move(atomChains);
    fastDoc.fieldJson("atom_plddts") = std::move(plddts);
    conf_detail::aggregateFlat(summary, fastDoc, !isBioemu, allowInnerParallel);
  } else {
    field(fullDom, "atom_chain_ids") = std::move(atomChains);
    field(fullDom, "atom_plddts") = std::move(plddts);
    aggregate(summary, fullDom, !isBioemu, allowInnerParallel);
  }
  Json physicality;
  if (model == "bioemu2") {
    const auto* topology = bioemuRef ? bioemuRef->get("physicality") : nullptr;
    if (!topology) throw std::runtime_error("Native BioEmu2 input lacks expected physicality topology; rebuild its featurizer");
    StringInterner chainIntern, atomIntern;
    SiteCols siteCols;
    siteCols.bind(sites);
    const auto* colX = SiteCols::findCol(sites, "Cartn_x");
    const auto* colY = SiteCols::findCol(sites, "Cartn_y");
    const auto* colZ = SiteCols::findCol(sites, "Cartn_z");
    const size_t nSiteAtoms = sites.at("id").size();
    std::unordered_map<PackedEp, lf::bioemu2::physicality::Point, PackedEpHash> emitted;
    emitted.reserve(nSiteAtoms * 2 + 16);
    for (size_t i = 0; i < nSiteAtoms; ++i) {
      const auto& author = SiteCols::cell(siteCols.authSeq, i);
      const auto& label = SiteCols::cell(siteCols.labelSeq, i);
      const int res = parseResidueId(absent(author) ? label : author);
      const PackedEp key{
          chainIntern.intern(SiteCols::cell(siteCols.asym, i)),
          atomIntern.intern(SiteCols::cell(siteCols.atomId, i)),
          res};
      emitted[key] = {lf::jsNumberOf(SiteCols::cell(colX, i)),
                      lf::jsNumberOf(SiteCols::cell(colY, i)),
                      lf::jsNumberOf(SiteCols::cell(colZ, i))};
    }
    const auto* atomKeys = topology->get("atomKeys");
    if (!atomKeys || !atomKeys->isArray())
      throw std::runtime_error("BioEmu2 physicality topology is missing its atom keys");
    std::vector<lf::bioemu2::physicality::Point> coordinates;
    coordinates.reserve(atomKeys->a.size());
    for (const auto& row : atomKeys->a) {
      if (!row.isArray() || row.a.size() < 3 || !row.a[0].isString() || !row.a[2].isString())
        throw std::runtime_error("BioEmu2 physicality topology has an incomplete atom key");
      const int res = integer(row.a.at(1), "physicality residue", INT32_MIN);
      uint32_t cid = 0, aid = 0;
      if (chainIntern.lookup(row.a[0].s, cid) && atomIntern.lookup(row.a[2].s, aid)) {
        const auto found = emitted.find({cid, aid, res});
        coordinates.push_back(found == emitted.end() ? lf::bioemu2::physicality::Point{NAN,NAN,NAN} : found->second);
      } else {
        coordinates.push_back({NAN,NAN,NAN});
      }
    }
    physicality = lf::bioemu2::physicality::check(*topology, coordinates, physicalityMode);
  }
  std::string cifText;
  {
    std::unique_lock<std::mutex> lk;
    if (cifMu) lk = std::unique_lock<std::mutex>(*cifMu);
    if (annotationSource) restoreAnnotationsBase(predicted, *annotationSource, job);
    cifText = serialize(predicted);
    predicted.clear();
  }
  std::string fullText;
  std::unique_ptr<conf_detail::FastConfDoc> deferredFastConf;
  if (!summaryOnly) {
    if (useFastConf) {
      conf_detail::validateFastConfDocFinite(fastDoc);
      deferredFastConf = std::make_unique<conf_detail::FastConfDoc>(std::move(fastDoc));
    } else {
      fullText = dump(fullDom, allowInnerParallel);
    }
  }
  std::vector<conf_detail::FastConfEntry>{}.swap(fastDoc.entries);
  fullDom = Json{};
  auto summaryText = dump(summary, false);
  summary = Json{};
  conf_detail::PreparedSample out;
  out.reserve(model == "bioemu2" ? 4 : 3);
  out.push_back({output, std::move(cifText)});
  if (!summaryOnly) {
    if (deferredFastConf) out.push_back({fullPath, {}, std::move(deferredFastConf), allowInnerParallel});
    else out.push_back({fullPath, std::move(fullText)});
  }
  out.push_back({summaryPath, std::move(summaryText)});
  if (model == "bioemu2") out.push_back({stem.string() + "_physicality.json", dump(physicality, false)});
  return out;
}

inline void finalizeOneBase(const Json& job, const Block* annotationSource, const Json* bioemuRef,
                            const fs::path& output, const std::string& model) {
  auto prepared = prepareFinalizeOneBase(job, annotationSource, bioemuRef, output, model, "high_quality", true, nullptr);
  conf_detail::commitPreparedSample(prepared);
}

inline void finalizeAll5Base(const fs::path& jobPath, const fs::path& primary, const std::vector<fs::path>& sidecars,
                             const std::string& model) {
  const auto job = json(read(jobPath));
  const auto annPath = jobPath.parent_path() / "annotation_source.cif";
  Block ann;
  const Block* annPtr = nullptr;
  if (fs::exists(annPath)) { ann = cif(read(annPath)); annPtr = &ann; }
  const size_t total = 1 + sidecars.size();
  std::vector<conf_detail::PreparedSample> prepared(total);
  std::vector<std::exception_ptr> errs(total);
  lf::detail::parallelFor(total, 1, [&](size_t lo, size_t hi, size_t) {
    for (size_t i = lo; i < hi; ++i) {
      try {
        const auto& path = i == 0 ? primary : sidecars[i - 1];
        prepared[i] = prepareFinalizeOneBase(job, annPtr, nullptr, path, model, "high_quality", false, nullptr, false);
        for (auto& file : prepared[i]) if (file.fastConf) file.fastConfParallel = true;
      } catch (...) {
        errs[i] = std::current_exception();
      }
    }
  });
  for (size_t i = 0; i < total; ++i) {
    if (errs[i]) std::rethrow_exception(errs[i]);
    conf_detail::commitPreparedSample(prepared[i]);
  }
}

}  // namespace base18d977e

// ---- Retained #395 tests (verbatim) ----
void referenceMergeUserCcd(Block& predicted, const Json& job) {
  const auto& sites = predicted.at("atom_site");
  const auto* user = job.get("userCCD");
  if (!user || !user->isString()) return;
  std::set<std::string> present(sites.at("label_comp_id").begin(), sites.at("label_comp_id").end());
  for (const auto& rawBlock : lf::splitCifDataBlocks(user->s)) {
    auto block = cif(rawBlock);
    if (!block.count("chem_comp")) continue;
    const auto code = at(block.at("chem_comp"), "id", 0);
    if (!present.count(code)) continue;
    if (block.at("chem_comp").at("id").size() != 1)
      throw std::runtime_error("Expected one _chem_comp.id per userCCD block");
    for (const auto* cat : {"chem_comp", "chem_comp_atom", "chem_comp_bond"}) {
      if (!block.count(cat)) continue;
      auto& replacement = block.at(cat);
      const auto id = std::string(cat) == "chem_comp" ? "id" : "comp_id";
      const size_t rows = replacement.begin()->second.size();
      if (!replacement.count(id)) replacement[id].assign(rows, code);
      for (const auto& owner : replacement.at(id))
        if (owner != code) throw std::runtime_error(std::string(cat) + ".comp_id conflicts with _chem_comp.id " + code);
      auto& target = predicted[cat];
      std::set<std::string> columns;
      for (const auto& [k, v] : target) { (void)v; columns.insert(k); }
      for (const auto& [k, v] : replacement) {
        if (v.size() != rows) throw std::runtime_error(std::string("Ragged userCCD category ") + cat);
        columns.insert(k);
      }
      Category merged;
      size_t old = target.count(id) ? target.at(id).size() : 0;
      for (size_t i = 0; i < old; ++i)
        if (target.at(id)[i] != code)
          for (const auto& k : columns) merged[k].push_back(at(target, k, i));
      for (size_t i = 0; i < rows; ++i)
        for (const auto& k : columns) merged[k].push_back(at(replacement, k, i));
      target = std::move(merged);
    }
  }
}

template <typename Fn>
void expectThrows(const std::string& label, const std::string& needle, Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (needle.empty() || msg.find(needle) != std::string::npos) return;
    throw std::runtime_error(label + ": wrong error '" + msg + "', expected '" + needle + "'");
  }
  throw std::runtime_error(label + ": expected exception containing '" + needle + "'");
}

void testCifQuoting() {
  const std::string values[] = {"$var", "[Fe4S4]", "]bracket", "a\vb", "a\fb", "foo[1]", "a$b", "a;b", "x_y", ""};
  const std::string expected[] = {"'$var'", "'[Fe4S4]'", "']bracket'", "'a\vb'", "'a\fb'", "foo[1]", "a$b", "a;b", "x_y", "''"};
  std::string rows, want;
  const size_t count = sizeof(values) / sizeof(values[0]);
  static_assert(sizeof(expected) == sizeof(values));
  for (size_t i = 0; i < count; ++i) {
    check(lf::input::quote(values[i]) == expected[i], "CIF quoting case " + std::to_string(i));
    want += expected[i] + " \n";
  }
  lf::input::out_detail::formatCifLoopRows({values}, 0, count, rows);
  check(rows == want, "CIF loop quoting");
}

void testParseResidueId() {
  const std::vector<std::string> cases = {
      "1", "0", "-0", "-5", "01", "42", "2147483647", "-2147483648",
      "2147483648", "-2147483649", "99999999999999999",
      "1.0", "1.5", " 1", "1 ", "1e2", "0x10", "-", "", "?", ".", "abc", "+3",
  };
  for (const auto& s : cases) {
    bool refOk = false, optOk = false;
    int refVal = 0, optVal = 0;
    std::string refErr, optErr;
    try { refVal = integer(number(lf::jsNumberOf(s)), "output residue", INT32_MIN); refOk = true; }
    catch (const std::exception& e) { refErr = e.what(); }
    try { optVal = out_detail::parseResidueId(s); optOk = true; }
    catch (const std::exception& e) { optErr = e.what(); }
    assert(refOk == optOk);
    if (refOk) assert(refVal == optVal);
    else assert(refErr == optErr);
  }
}

void testUserCcdMergeParity() {
  auto makeBase = [] {
    Block b;
    b["atom_site"] = {
        {"id", {"1", "2", "3"}},
        {"label_asym_id", {"A", "L", "L"}},
        {"auth_seq_id", {"1", "1", "2"}},
        {"label_seq_id", {"1", ".", "."}},
        {"label_comp_id", {"ALA", "LG1", "LG2"}},
        {"label_atom_id", {"CA", "C1", "C1"}},
        {"type_symbol", {"C", "C", "C"}},
        {"Cartn_x", {"0", "1", "2"}},
        {"Cartn_y", {"0", "0", "0"}},
        {"Cartn_z", {"0", "0", "0"}},
    };
    b["chem_comp"] = {{"id", {"ALA", "LG1", "LG2"}}, {"name", {"ALANINE", "OLD1", "OLD2"}}};
    b["chem_comp_atom"] = {
        {"comp_id", {"ALA", "LG1", "LG2"}},
        {"atom_id", {"CA", "OLD1", "OLD2"}},
        {"type_symbol", {"C", "C", "C"}},
    };
    return b;
  };
  const std::string userCcd =
      "data_LG1\n"
      "_chem_comp.id LG1\n"
      "_chem_comp.name FIRST_LG1\n"
      "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.foo\n"
      "LG1 C1 C bar\n"
      "data_UNUSED\n"
      "_chem_comp.id UNUSED\n"
      "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n"
      "UNUSED X1\n"
      "data_LG2\n"
      "_chem_comp.id LG2\n"
      "_chem_comp.name NEW_LG2\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "C1 C\nC2 O\n"
      "data_LG1\n"
      "_chem_comp.id LG1\n"
      "_chem_comp.name SECOND_LG1\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "C1 C\nC2 N\nC3 O\n";
  Json job = object();
  field(job, "userCCD") = value(userCcd);
  Block ref = makeBase(), opt = makeBase();
  referenceMergeUserCcd(ref, job);
  publishCif(opt, job, {{"A", "A"}, {"L", "L"}});
  assert(opt["chem_comp"] == ref["chem_comp"]);
  assert(opt["chem_comp_atom"] == ref["chem_comp_atom"]);
  assert(serialize(opt) == serialize(ref));

  Json badConflict = object();
  field(badConflict, "userCCD") = value(
      "data_LG1\n_chem_comp.id LG1\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\nALA C1\n");
  expectThrows("conflict", "conflicts with _chem_comp.id", [&] {
    Block b = makeBase();
    publishCif(b, badConflict, {{"A", "A"}, {"L", "L"}});
  });
  Json badMulti = object();
  field(badMulti, "userCCD") = value(
      "data_LG1\nloop_\n_chem_comp.id\nLG1\nLG2\n");
  expectThrows("multi-id", "Expected one _chem_comp.id", [&] {
    Block b = makeBase();
    publishCif(b, badMulti, {{"A", "A"}, {"L", "L"}});
  });
}

void testRestoreAnnotationsAndOxt() {
  auto makeAla = [](bool withOxt, bool withAnn) {
    Block b;
    auto& s = b["atom_site"];
    auto add = [&](const char* id, const char* atom, const char* el, const char* x, const char* ann) {
      s["id"].push_back(id);
      s["group_PDB"].push_back("ATOM");
      s["label_atom_id"].push_back(atom);
      s["auth_atom_id"].push_back(atom);
      s["label_comp_id"].push_back("ALA");
      s["auth_comp_id"].push_back("ALA");
      s["label_asym_id"].push_back("A");
      s["auth_asym_id"].push_back("A");
      s["label_seq_id"].push_back("1");
      s["auth_seq_id"].push_back("1");
      s["type_symbol"].push_back(el);
      s["Cartn_x"].push_back(x);
      s["Cartn_y"].push_back("0");
      s["Cartn_z"].push_back("0");
      if (withAnn) s["condition_motif"].push_back(ann);
    };
    add("1", "N", "N", "0", "1");
    add("2", "CA", "C", "1.45", "1");
    add("3", "C", "C", "2.8", "1");
    add("4", "O", "O", "3.2", "0");
    add("5", "CB", "C", "1.8", "0");
    if (withOxt) add("6", "OXT", "O", "3.8", "1");
    if (withAnn) {
      b["condition_distance_2_atom"] = {{"idx0", {withOxt ? "5" : "2"}}, {"idx1", {"0"}}, {"val0", {"3.5"}}};
    }
    return b;
  };
  const Json job = json(R"({"sequences":[{"protein":{"id":"A","sequence":"A"}}]})");
  {
    Block src = makeAla(false, true), pred = makeAla(false, false);
    restoreAnnotations(pred, src, job);
    assert(pred["atom_site"]["condition_motif"] == (std::vector<std::string>{"1", "1", "1", "0", "0"}));
    assert(pred["condition_distance_2_atom"]["idx0"] == (std::vector<std::string>{"2"}));
  }
  {
    Block src = makeAla(true, true), pred = makeAla(false, false);
    restoreAnnotations(pred, src, job);
    const auto& s = pred.at("atom_site");
    assert(s.at("id").size() == 6);
    assert(s.at("label_atom_id").at(3) == "OXT");
    assert(s.at("occupancy").at(3) == "0");
    assert(s.at("Cartn_x").at(3) == "?");
    assert(s.at("condition_motif").at(3) == "1");
    assert(s.at("condition_motif").at(4) == "0");
    assert(s.at("condition_motif").at(5) == "0");
    assert(pred["condition_distance_2_atom"]["idx0"] == (std::vector<std::string>{"3"}));
  }
  {
    Block src = makeAla(false, true), pred = makeAla(false, false);
    pred["atom_site"]["label_atom_id"][1] = "N";
    expectThrows("dup-pred", "Duplicate predicted atom identity", [&] {
      restoreAnnotations(pred, src, job);
    });
  }
  {
    Block src = makeAla(false, true), pred = makeAla(false, false);
    for (auto& [k, v] : pred["atom_site"]) v.pop_back();
    src["atom_site"]["condition_motif"][4] = "1";
    expectThrows("missing-cb", "Annotated source atom is absent", [&] {
      restoreAnnotations(pred, src, job);
    });
  }
}

// ---- Extended SHA-256 Differential Parity & Paired ABBA Benchmark Suite vs base@18d977e ----
struct SyntheticComplex {
  Json job;
  std::map<std::string, std::string> chainMap;
  std::string rawCif;
  std::string annCif;
  std::string confJson;
  size_t nAtoms = 0;
  size_t nTokens = 0;
};

SyntheticComplex makeComplexFixture(int nChains, int resPerChain, int atomsPerRes,
                                    bool withStructConn, int nUserCcdBlocks,
                                    bool withAnnotations, bool withModelResNum, uint32_t seed) {
  static constexpr const char* kAa3[20] = {
      "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
      "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
  static constexpr char kAa1[] = "ARNDCQEGHILKMFPSTWYV";
  static constexpr const char* kAtomNames[8] = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CE1"};
  static constexpr const char* kAtomElems[8] = {"N", "C",  "C", "O", "C",  "C",  "C",   "C"};

  std::mt19937 rng(seed);
  SyntheticComplex out;
  out.job = object();
  field(out.job, "name") = value("w29_complex");
  Json seqs = array(), resNum = object(), modResNum = object();
  Json pairs = array(), pairTypes = array(), pairOrders = array();

  auto nativeCid = [](int c) {
    std::string s(1, (char)('A' + (c % 26)));
    if (c >= 26) s.push_back((char)('0' + (c / 26)));
    return s;
  };
  auto reqCid = [](int c) { return "C" + std::to_string(c + 1); };

  std::vector<std::string> chainSeqs((size_t)nChains);
  for (int c = 0; c < nChains; ++c) {
    const std::string nId = nativeCid(c), rId = reqCid(c);
    out.chainMap[nId] = rId;
    std::string s((size_t)resPerChain, 'A');
    for (int r = 0; r < resPerChain; ++r)
      s[(size_t)r] = (r == 2 || r == resPerChain - 3) ? 'C' : kAa1[rng() % 20];
    chainSeqs[(size_t)c] = s;
    Json ent = object(), prot = object();
    field(prot, "id") = value(rId);
    field(prot, "sequence") = value(s);
    field(ent, "protein") = std::move(prot);
    seqs.a.push_back(std::move(ent));

    Json rn = array(), mrn = array();
    for (int r = 0; r < resPerChain; ++r) {
      rn.a.push_back(number((double)(100 + r * 2)));
      mrn.a.push_back(number((double)(r + 10)));
    }
    field(resNum, rId) = std::move(rn);
    if (withModelResNum) field(modResNum, rId) = std::move(mrn);
  }

  const bool hasUserLig = (nUserCcdBlocks > 0);
  const std::string ligNative = nativeCid(nChains), ligReq = "LIG1";
  if (hasUserLig) {
    out.chainMap[ligNative] = ligReq;
    Json ent = object(), lig = object(), codes = array();
    field(lig, "id") = value(ligReq);
    codes.a.push_back(value("U99"));
    field(lig, "ccdCodes") = std::move(codes);
    field(ent, "ligand") = std::move(lig);
    seqs.a.push_back(std::move(ent));
  }

  if (withStructConn && nChains >= 2 && resPerChain >= 6) {
    Json p = array(), e1 = array(), e2 = array();
    e1.a = {value(reqCid(0)), number(3), value("SG")};
    e2.a = {value(reqCid(1)), number(3), value("SG")};
    p.a = {std::move(e1), std::move(e2)};
    pairs.a.push_back(std::move(p));
    pairTypes.a.push_back(value("covale"));
    pairOrders.a.push_back(value("sing"));
  }

  field(out.job, "sequences") = std::move(seqs);
  field(out.job, "residueNumbering") = std::move(resNum);
  if (withModelResNum) field(out.job, "modelResidueNumbering") = std::move(modResNum);
  if (!pairs.a.empty()) {
    field(out.job, "bondedAtomPairs") = std::move(pairs);
    field(out.job, "bondedAtomTypes") = std::move(pairTypes);
    field(out.job, "bondedAtomOrders") = std::move(pairOrders);
  }

  if (nUserCcdBlocks > 0) {
    std::string uccd;
    uccd.reserve((size_t)nUserCcdBlocks * 320);
    for (int b = 0; b < nUserCcdBlocks; ++b) {
      const std::string code = (b == nUserCcdBlocks - 1) ? "U99" : ("U" + std::to_string(b + 10));
      uccd += "data_" + code + "\n_chem_comp.id " + code + "\n_chem_comp.name\n;Component " + code + "\ndata_inner\n;\n"
              "_chem_comp.type NON-POLYMER\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
              "_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n"
              "C1 C 0.0 0.0 0.0\nC2 C 1.5 0.0 0.0\nO1 O 2.4 1.1 0.0\n#\n"
              "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
              "C1 C2 SING\nC2 O1 DOUB\n#\n";
    }
    field(out.job, "userCCD") = value(uccd);
  }

  std::string cifStr;
  cifStr.reserve((size_t)(nChains * resPerChain * atomsPerRes + 16) * 92);
  cifStr += "data_pred\n#\nloop_\n"
            "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
            "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
            "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
            "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
            "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";

  std::string ann;
  if (withAnnotations) {
    ann.reserve(cifStr.capacity() + 32768);
    ann += "data_src\n#\nloop_\n"
           "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
           "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n"
           "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.condition_hotspot_1_atom\n";
  }

  size_t atomId = 1;
  char line[256];
  for (int c = 0; c < nChains; ++c) {
    const std::string nId = nativeCid(c), rId = reqCid(c);
    const std::string& s = chainSeqs[(size_t)c];
    for (int r = 0; r < resPerChain; ++r) {
      const char aa = s[(size_t)r];
      const char* p = std::strchr(kAa1, aa);
      const char* comp = p ? kAa3[p - kAa1] : "ALA";
      const int authRes = 100 + r * 2;
      const int nAt = std::min(8, std::max(4, atomsPerRes));
      for (int a = 0; a < nAt; ++a) {
        const char* aname = (aa == 'C' && a == 4) ? "SG" : kAtomNames[a];
        const char* elem  = (aa == 'C' && a == 4) ? "S"  : kAtomElems[a];
        const double x = (double)c * 25.0 + (double)r * 3.8 + (double)a * 0.5;
        const double y = (double)((r * 7 + a * 3) % 40) - 20.0;
        const double z = (double)((c * 11 + r * 5) % 30) * 0.75;
        const double bfac = 55.0 + (double)((r + a) % 4400) * 0.01;
        int n = std::snprintf(line, sizeof line,
                              "ATOM %zu %s %s . %s %s %d %d ? %.3f %.3f %.3f 1.00 %.2f %d %s 1\n",
                              atomId, elem, aname, comp, nId.c_str(), c + 1, r + 1,
                              x, y, z, bfac, authRes, nId.c_str());
        cifStr.append(line, (size_t)n);
        if (withAnnotations) {
          int na = std::snprintf(line, sizeof line,
                                 "ATOM %zu %s %s %s %s %d %d %.3f %.3f %.3f %d\n",
                                 atomId, elem, aname, comp, rId.c_str(), r + 1, authRes,
                                 x, y, z, (int)((atomId % 5) == 0));
          ann.append(line, (size_t)na);
        }
        ++atomId;
      }
    }
  }
  if (hasUserLig) {
    const char* lNames[3] = {"C1", "C2", "O1"};
    const char* lElems[3] = {"C", "C", "O"};
    for (int a = 0; a < 3; ++a) {
      int n = std::snprintf(line, sizeof line,
                            "HETATM %zu %s %s . U99 %s %d . ? %.3f 1.250 -2.500 1.00 82.50 1 %s 1\n",
                            atomId, lElems[a], lNames[a], ligNative.c_str(), nChains + 1, (double)a * 1.5, ligNative.c_str());
      cifStr.append(line, (size_t)n);
      if (withAnnotations) {
        int na = std::snprintf(line, sizeof line,
                               "HETATM %zu %s %s U99 %s . 1 %.3f 1.250 -2.500 1\n",
                               atomId, lElems[a], lNames[a], ligReq.c_str(), (double)a * 1.5);
        ann.append(line, (size_t)na);
      }
      ++atomId;
    }
  }
  cifStr += "#\n";
  out.nAtoms = atomId - 1;

  if (withAnnotations) {
    ann += "#\nloop_\n_condition_distance_2_atom.idx0\n_condition_distance_2_atom.idx1\n_condition_distance_2_atom.val0\n";
    for (size_t k = 0; k + 7 < out.nAtoms; k += std::max<size_t>(7, out.nAtoms / 64)) {
      int na = std::snprintf(line, sizeof line, "%zu %zu 6.5\n", k, k + 5);
      ann.append(line, (size_t)na);
    }
    ann += "#\n";
    out.annCif = std::move(ann);
  }

  if (withStructConn) {
    cifStr += "loop_\n_struct_conn.id\n_struct_conn.conn_type_id\n"
              "_struct_conn.ptnr1_label_asym_id\n_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_auth_seq_id\n_struct_conn.ptnr1_label_atom_id\n"
              "_struct_conn.ptnr2_label_asym_id\n_struct_conn.ptnr2_label_seq_id\n_struct_conn.ptnr2_auth_seq_id\n_struct_conn.ptnr2_label_atom_id\n"
              "_struct_conn.pdbx_value_order\n";
    size_t cid = 1;
    for (int c = 0; c < nChains; ++c) {
      const std::string nId = nativeCid(c);
      for (int r = 0; r + 1 < resPerChain; ++r) {
        int n = std::snprintf(line, sizeof line, "c%zu covale %s %d %d C %s %d %d N sing\n",
                              cid++, nId.c_str(), r + 1, 100 + r * 2, nId.c_str(), r + 2, 100 + (r + 1) * 2);
        cifStr.append(line, (size_t)n);
      }
      if (resPerChain >= 6) {
        int n = std::snprintf(line, sizeof line, "c%zu covale %s 3 104 SG %s %d %d SG sing\n",
                              cid++, nId.c_str(), nId.c_str(), resPerChain - 2, 100 + (resPerChain - 3) * 2);
        cifStr.append(line, (size_t)n);
      }
    }
    if (nChains >= 2 && resPerChain >= 6) {
      int n = std::snprintf(line, sizeof line, "c%zu covale %s 3 104 SG %s 3 104 SG ?\n",
                            cid++, nativeCid(0).c_str(), nativeCid(1).c_str());
      cifStr.append(line, (size_t)n);
    }
    cifStr += "#\n";
  }

  out.rawCif = std::move(cifStr);
  out.nTokens = (size_t)(nChains * resPerChain) + (hasUserLig ? 3u : 0u);

  std::string conf;
  conf.reserve(out.nTokens * out.nTokens * 5 + out.nTokens * 16 + 256);
  conf += "{\"token_chain_ids\":[";
  size_t tokIdx = 0;
  for (int c = 0; c < nChains; ++c) {
    const std::string nId = nativeCid(c);
    for (int r = 0; r < resPerChain; ++r) {
      if (tokIdx++) conf.push_back(',');
      conf.push_back('"'); conf += nId; conf.push_back('"');
    }
  }
  if (hasUserLig) {
    for (int a = 0; a < 3; ++a) {
      if (tokIdx++) conf.push_back(',');
      conf.push_back('"'); conf += ligNative; conf.push_back('"');
    }
  }
  conf += "],\"token_res_ids\":[";
  tokIdx = 0;
  for (int c = 0; c < nChains; ++c) {
    for (int r = 0; r < resPerChain; ++r) {
      if (tokIdx++) conf.push_back(',');
      conf += std::to_string(withModelResNum ? (r + 10) : (r + 1));
    }
  }
  if (hasUserLig) {
    for (int a = 0; a < 3; ++a) {
      if (tokIdx++) conf.push_back(',');
      conf += "1";
    }
  }
  conf += "],\"pae\":[";
  for (size_t i = 0; i < out.nTokens; ++i) {
    if (i) conf.push_back(',');
    conf.push_back('[');
    for (size_t j = 0; j < out.nTokens; ++j) {
      if (j) conf.push_back(',');
      const int centi = (int)((i * 13 + j * 7) % 3150);
      int n = std::snprintf(line, sizeof line, "%d.%02d", centi / 100, centi % 100);
      conf.append(line, (size_t)n);
    }
    conf.push_back(']');
  }
  conf += "]}";
  out.confJson = std::move(conf);
  return out;
}

void assertBlocksSha256Equal(const Block& got, const Block& want, const std::string& label) {
  check(got == want, label + ": Block map mismatch");
  const std::string sGotPar = out_detail::fastSerializeCif(got, "fold", true);
  const std::string sGotSer = out_detail::fastSerializeCif(got, "fold", false);
  const std::string sWant = serialize(want, "fold");
  check(sGotPar == sWant && Sha256::hex(sGotPar) == Sha256::hex(sWant),
        label + ": parallel fastSerializeCif SHA-256 mismatch vs serialize()");
  check(sGotSer == sWant && Sha256::hex(sGotSer) == Sha256::hex(sWant),
        label + ": serial fastSerializeCif SHA-256 mismatch vs serialize()");
}

void runDifferentialParitySuite(const fs::path& dir) {
  // 1. Complex multimer + 25-block userCCD + struct_conn + annotations + modelResidueNumbering (>32 res)
  {
    const auto fx = makeComplexFixture(4, 48, 7, true, 25, true, true, 101);
    Block bGot = cif(fx.rawCif), bWant = bGot;
    publishCif(bGot, fx.job, fx.chainMap);
    base18d977e::publishCifBase(bWant, fx.job, fx.chainMap);
    assertBlocksSha256Equal(bGot, bWant, "publishCif complex + userCCD + struct_conn");

    const Block ann = cif(fx.annCif);
    restoreAnnotations(bGot, ann, fx.job);
    base18d977e::restoreAnnotationsBase(bWant, ann, fx.job);
    assertBlocksSha256Equal(bGot, bWant, "restoreAnnotations complex");
  }

  // 2. >5,200-row parallel fastSerializeCif + non-monotonic IDs + exotic JS numbers + CIF quoting torture
  {
    const auto fx = makeComplexFixture(4, 220, 6, true, 4, false, false, 202);
    Block bGot = cif(fx.rawCif);
    bGot["atom_site"]["id"][0] = "01";
    bGot["atom_site"]["id"][1] = "1";
    bGot["atom_site"]["id"][2] = "A_2";
    bGot["atom_site"]["auth_seq_id"][0] = " 100 ";
    bGot["atom_site"]["Cartn_x"][0] = " +1.25e-2 ";
    bGot["atom_site"]["Cartn_y"][1] = ".5";
    bGot["atom_site"]["Cartn_z"][2] = "-12.";
    bGot["note_cat"] = {
        {"k1", {"", "plain", "with space", "has'sq", "has\"dq", "both 'sq' and \"dq\"", "multi\nline",
                "loop_", "DATA_foo", "save_bar", "stop_", "GLOBAL_", "_leading_us", ";leading_semi"}}
    };
    Block bWant = bGot;
    publishCif(bGot, fx.job, fx.chainMap);
    base18d977e::publishCifBase(bWant, fx.job, fx.chainMap);
    assertBlocksSha256Equal(bGot, bWant, "nonmonotonic_exotic_quoting_5200atoms");
  }

  // 3. MSE->MET conversion, metalc promotion, overlapping multi-residue ligand, 100%-kept struct_conn, OXT shift
  {
    const auto job = json(R"({
      "sequences": [
        {"protein": {"id": "P", "sequence": "AC", "modifications": [{"ptmPosition": 1, "ptmType": "MSE"}]}},
        {"ligand": {"id": "L", "ccdCodes": ["ZN", "ZN"]}}
      ],
      "bondedAtomPairs": [
        [["P", 1, "SE"], ["L", 1, "ZN"]],
        [["P", 2, "SG"], ["L", 2, "ZN"]]
      ],
      "bondedAtomTypes": ["metalc", "covale"],
      "bondedAtomOrders": ["?", "doub"]
    })");
    const std::string rawText =
        "data_pred\nloop_\n"
        "_atom_site.id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n"
        "_atom_site.label_comp_id\n_atom_site.label_atom_id\n_atom_site.type_symbol\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "1 A 1 1 MET N N 0 0 0\n2 A 1 1 MET CA C 1.4 0 0\n3 A 1 1 MET C C 2.4 1.0 0\n"
        "4 A 1 1 MET SD S 0 1.8 0\n5 A 2 2 CYS N N 3.5 1.0 0\n6 A 2 2 CYS CA C 4.8 1.0 0\n"
        "7 A 2 2 CYS C C 5.9 1.8 0\n8 A 2 2 CYS O O 6.0 3.0 0\n9 A 2 2 CYS SG S 5.0 -0.5 0\n"
        "10 B . 2 ZN ZN ZN 0 3.8 0\n11 B . 3 ZN ZN ZN 5 -2.5 0\n#\nloop_\n"
        "_struct_conn.id\n_struct_conn.conn_type_id\n"
        "_struct_conn.ptnr1_label_asym_id\n_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_auth_seq_id\n_struct_conn.ptnr1_label_atom_id\n"
        "_struct_conn.ptnr2_label_asym_id\n_struct_conn.ptnr2_label_seq_id\n_struct_conn.ptnr2_auth_seq_id\n_struct_conn.ptnr2_label_atom_id\n"
        "1 covale A 1 1 SD B . 2 ZN\n2 covale A 2 2 SG B . 3 ZN\n#\n";
    Block bGot = cif(rawText), bWant = bGot;
    const std::map<std::string, std::string> cmap = {{"A", "P"}, {"B", "L"}};
    publishCif(bGot, job, cmap);
    base18d977e::publishCifBase(bWant, job, cmap);
    assertBlocksSha256Equal(bGot, bWant, "mse_metalc_overlap_100pct_kept");

    const Block oxtSrc = cif(
        "data_src\nloop_\n"
        "_atom_site.id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n"
        "_atom_site.label_comp_id\n_atom_site.label_atom_id\n_atom_site.type_symbol\n_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.condition_hotspot_1_atom\n"
        "1 P 1 1 MET N N ? 0 0 0 0\n2 P 1 1 MET CA C ? 1.4 0 0 0\n3 P 1 1 MET C C ? 2.4 1.0 0 0\n"
        "4 P 1 1 MET SD S ? 0 1.8 0 0\n5 P 2 2 CYS N N ? 3.5 1.0 0 0\n6 P 2 2 CYS CA C ? 4.8 1.0 0 0\n"
        "7 P 2 2 CYS C C ? 5.9 1.8 0 1\n8 P 2 2 CYS O O ? 6.0 3.0 0 0\n9 P 2 2 CYS OXT O ? 6.8 1.2 0 1\n"
        "10 P 2 2 CYS SG S ? 5.0 -0.5 0 0\n11 L . 2 ZN ZN ZN ? 0 3.8 0 1\n12 L . 3 ZN ZN ZN ? 5 -2.5 0 0\n"
        "#\nloop_\n_condition_distance_2_atom.idx0\n_condition_distance_2_atom.idx1\n8 10\n#\n");
    restoreAnnotations(bGot, oxtSrc, job);
    base18d977e::restoreAnnotationsBase(bWant, oxtSrc, job);
    assertBlocksSha256Equal(bGot, bWant, "optionalTerminalOxt_shift_parity");
  }

  // 4. End-to-end finalizeAll + BioEmu2 physicality SHA-256 disk parity vs base@18d977e
  {
    const auto fx = makeComplexFixture(3, 55, 6, true, 5, true, true, 303);
    const fs::path dGot = dir / "fin_got", dWant = dir / "fin_want";
    fs::create_directories(dGot);
    fs::create_directories(dWant);
    write(dGot / "job.json", dump(fx.job, false));
    write(dWant / "job.json", dump(fx.job, false));
    write(dGot / "annotation_source.cif", fx.annCif);
    write(dWant / "annotation_source.cif", fx.annCif);

    const std::vector<std::string> stems = {"pred", "pred_sample1", "pred_sample2"};
    for (const auto& st : stems) {
      for (const auto& d : {dGot, dWant}) {
        write(d / (st + ".cif"), fx.rawCif);
        write(d / (st + "_confidences.json"), fx.confJson);
        write(d / (st + "_summary_confidences.json"), "{\"iptm\":0.85,\"ptm\":0.88}");
      }
    }
    finalizeAll(dGot / "job.json", dGot / "pred.cif", "alphafold3");
    base18d977e::finalizeAll5Base(dWant / "job.json", dWant / "pred.cif",
                                  {dWant / "pred_sample1.cif", dWant / "pred_sample2.cif"}, "alphafold3");
    for (const auto& st : stems) {
      for (const char* suf : {".cif", "_confidences.json", "_summary_confidences.json"}) {
        const std::string g = read(dGot / (st + suf));
        const std::string w = read(dWant / (st + suf));
        check(g == w && Sha256::hex(g) == Sha256::hex(w), "finalizeAll SHA-256 mismatch on " + st + suf);
      }
    }

    const fs::path bGotDir = dir / "bio_got", bWantDir = dir / "bio_want";
    fs::create_directories(bGotDir);
    fs::create_directories(bWantDir);
    const auto bioJob = json(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    const auto bioRef = json(
        R"({"physicality":{"names":["N","CA","C","N","CA","C","N"],)"
        R"("labels":["ALA","ALA","ALA","CYS","CYS","CYS","ASP"],)"
        R"("residueIdx":[1,1,1,2,2,2,3],"atomAsym":[0,0,0,0,0,0,0],"element":[7,6,6,7,6,6,7],)"
        R"("bonds":[[0,1],[1,2],[2,3],[3,4],[4,5]],"declared":[],)"
        R"("atomKeys":[["A",1,"N"],["A",1,"CA"],["A",1,"C"],["A",2,"N"],["A",2,"CA"],["A",2,"C"],["A",3,"N"]]}})");
    const std::string bioCif =
        "data_pred\nloop_\n_atom_site.id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n"
        "_atom_site.label_comp_id\n_atom_site.label_atom_id\n_atom_site.type_symbol\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "1 A 1 1 ALA N N 0.000 0.000 0.000\n2 A 1 1 ALA CA C 1.458 0.000 0.000\n3 A 1 1 ALA C C 2.009 1.420 0.000\n"
        "4 A 2 2 CYS N N 3.320 1.650 0.000\n5 A 2 2 CYS CA C 3.950 2.960 0.000\n6 A 2 2 CYS C C 5.460 2.890 0.000\n#\n";
    const std::string bioConf = R"({"token_chain_ids":["A","A","A","A"],"token_res_ids":[1,2,3,4]})";
    for (const auto& bd : {bGotDir, bWantDir}) {
      write(bd / "ens.cif", bioCif);
      write(bd / "ens_confidences.json", bioConf);
      write(bd / "ens_summary_confidences.json", "{}");
    }
    finalizeOne(bioJob, nullptr, &bioRef, bGotDir / "ens.cif", "bioemu2");
    base18d977e::finalizeOneBase(bioJob, nullptr, &bioRef, bWantDir / "ens.cif", "bioemu2");
    for (const char* f : {"ens.cif", "ens_confidences.json", "ens_summary_confidences.json", "ens_physicality.json"}) {
      const std::string g = read(bGotDir / f), w = read(bWantDir / f);
      check(g == w && Sha256::hex(g) == Sha256::hex(w), std::string("bioemu2 SHA-256 mismatch on ") + f);
    }
  }

  // 5. Negative / exception message parity vs base@18d977e (including malformed unused userCCD blocks!)
  auto verifyThrowsSame = [](const char* label, auto&& fnGot, auto&& fnWant) {
    std::string mGot, mWant;
    bool tGot = false, tWant = false;
    try { fnGot(); } catch (const std::exception& e) { tGot = true; mGot = e.what(); }
    try { fnWant(); } catch (const std::exception& e) { tWant = true; mWant = e.what(); }
    check(tGot && tWant && mGot == mWant,
          std::string(label) + ": exception mismatch got='" + mGot + "' want='" + mWant + "'");
  };

  {
    Block badSer;
    badSer["cat"] = {{"col", {"line1\n;line2"}}};
    verifyThrowsSame("bad_serialize_semi",
                     [&] { (void)out_detail::fastSerializeCif(badSer); },
                     [&] { (void)serialize(badSer); });
  }

  const auto baseJob = json(R"({"sequences":[{"protein":{"id":"A","sequence":"CC"}}]})");
  const Block validPred = cif(
      "data_p\nloop_\n_atom_site.id\n_atom_site.label_asym_id\n_atom_site.auth_seq_id\n"
      "_atom_site.label_comp_id\n_atom_site.label_atom_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "1 A 1 CYS N 0 0 0\n2 A 2 CYS N 1 0 0\n");

  {
    auto pred = validPred;
    auto& links = pred["struct_conn"];
    links["id"] = {"1"};
    links["ptnr1_label_asym_id"] = links["ptnr2_label_asym_id"] = {"A"};
    links["ptnr1_auth_seq_id"] = {"1"};
    links["ptnr2_auth_seq_id"] = {"2"};
    links["ptnr1_label_atom_id"] = {"N"};
    links["ptnr2_label_atom_id"] = {"SG"};
    verifyThrowsSame("absent_endpoint_before_missing_type",
        [&] { auto b = pred; publishCif(b, baseJob, {{"A", "A"}}); },
        [&] { auto b = pred; base18d977e::publishCifBase(b, baseJob, {{"A", "A"}}); });
    links["conn_type_id"] = {"metalc"};
    pred["atom_site"]["label_atom_id"][1] = "SG";
    pred["atom_site"]["type_symbol"] = {"N"};
    verifyThrowsSame("unrelated_ragged_element_column",
        [&] { auto b = pred; publishCif(b, baseJob, {{"A", "A"}}); (void)out_detail::fastSerializeCif(b); },
        [&] { auto b = pred; base18d977e::publishCifBase(b, baseJob, {{"A", "A"}}); (void)serialize(b); });
  }
  verifyThrowsSame("unexpected_chain",
      [&] { auto b = validPred; publishCif(b, baseJob, {{"Z", "A"}}); },
      [&] { auto b = validPred; base18d977e::publishCifBase(b, baseJob, {{"Z", "A"}}); });
  verifyThrowsSame("dup_monotonic_id",
      [&] { auto b = validPred; b["atom_site"]["id"][1] = "1"; publishCif(b, baseJob, {{"A", "A"}}); },
      [&] { auto b = validPred; b["atom_site"]["id"][1] = "1"; base18d977e::publishCifBase(b, baseJob, {{"A", "A"}}); });
  verifyThrowsSame("dup_nonmonotonic_id",
      [&] {
        auto b = validPred;
        b["atom_site"]["id"] = {"5", "3"};
        b["atom_site"]["auth_seq_id"] = {"1", "1"};
        publishCif(b, baseJob, {{"A", "A"}});
      },
      [&] {
        auto b = validPred;
        b["atom_site"]["id"] = {"5", "3"};
        b["atom_site"]["auth_seq_id"] = {"1", "1"};
        base18d977e::publishCifBase(b, baseJob, {{"A", "A"}});
      });
  for (const char* badCoord : {"?", ".", "NaN", "Infinity", "-Infinity", "1e500"}) {
    verifyThrowsSame("nonfinite_coord",
        [&] { auto b = validPred; b["atom_site"]["Cartn_y"][1] = badCoord; publishCif(b, baseJob, {{"A", "A"}}); },
        [&] { auto b = validPred; b["atom_site"]["Cartn_y"][1] = badCoord; base18d977e::publishCifBase(b, baseJob, {{"A", "A"}}); });
  }
  for (const char* badUnusedUccd : {
      "data_UNUSED\n_chem_comp.id UNUSED\nloop_\n_chem_comp_atom.id\n_chem_comp_atom.x\nC1\n",
      "data_UNUSED\n_chem_comp.id UNUSED\n_chem_comp.ID DUP\n",
      "data_UNUSED\n_chem_comp.id 'unterminated\n",
      "data_UNUSED\n_chem_comp.id\n;unterminated\n"}) {
    auto badJob = baseJob;
    field(badJob, "userCCD") = value(badUnusedUccd);
    verifyThrowsSame("malformed_unused_userccd",
        [&] { auto b = validPred; publishCif(b, badJob, {{"A", "A"}}); },
        [&] { auto b = validPred; base18d977e::publishCifBase(b, badJob, {{"A", "A"}}); });
  }
}

template <typename FnBase, typename FnCand>
void runPairedAbba(const char* name, int rounds, int innerIters, FnBase&& fnBase, FnCand&& fnCand) {
  fnBase();
  fnCand();
  std::vector<double> baseTimes, candTimes;
  baseTimes.reserve((size_t)rounds * 2);
  candTimes.reserve((size_t)rounds * 2);
  for (int r = 0; r < rounds; ++r) {
    // A1
    auto t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnBase();
    auto t1 = Clock::now();
    baseTimes.push_back(elapsedMs(t0, t1) / innerIters);
    // B1
    t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnCand();
    t1 = Clock::now();
    candTimes.push_back(elapsedMs(t0, t1) / innerIters);
    // B2
    t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnCand();
    t1 = Clock::now();
    candTimes.push_back(elapsedMs(t0, t1) / innerIters);
    // A2
    t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnBase();
    t1 = Clock::now();
    baseTimes.push_back(elapsedMs(t0, t1) / innerIters);
  }
  std::sort(baseTimes.begin(), baseTimes.end());
  std::sort(candTimes.begin(), candTimes.end());
  const double medBase = baseTimes[baseTimes.size() / 2];
  const double medCand = candTimes[candTimes.size() / 2];
  std::printf("  %-58s  base=%8.2f ms   cand=%8.2f ms   speedup=%6.2fx\n",
              name, medBase, medCand, medBase / std::max(medCand, 1e-6));
}

void runBenchmarks(const fs::path& dir, int rounds) {
  std::printf("\n%d-Round Paired ABBA vs base@18d977e (A1->B1->B2->A2, %d warm samples each, median ms):\n",
              rounds, rounds * 2);
  volatile size_t sink = 0;

  // 1. publishCif: 4,096-atom multimer + struct_conn filtering
  {
    const auto fx4k = makeComplexFixture(4, 128, 8, true, 0, false, false, 901);
    const Block proto4k = cif(fx4k.rawCif);
    {
      Block g = proto4k, w = proto4k;
      publishCif(g, fx4k.job, fx4k.chainMap);
      base18d977e::publishCifBase(w, fx4k.job, fx4k.chainMap);
      assertBlocksSha256Equal(g, w, "bench_4k");
    }
    runPairedAbba("publishCif: 4,096-atom multimer + struct_conn", rounds, 4,
      [&]() { Block b = proto4k; base18d977e::publishCifBase(b, fx4k.job, fx4k.chainMap); sink = sink + b.size(); },
      [&]() { Block b = proto4k; publishCif(b, fx4k.job, fx4k.chainMap); sink = sink + b.size(); });
  }

  // 2. publishCif: 16,003-atom complex + 2,000 struct_conn + 40-block userCCD
  {
    const auto fx16k = makeComplexFixture(8, 250, 8, true, 40, false, false, 902);
    const Block proto16k = cif(fx16k.rawCif);
    {
      Block g = proto16k, w = proto16k;
      publishCif(g, fx16k.job, fx16k.chainMap);
      base18d977e::publishCifBase(w, fx16k.job, fx16k.chainMap);
      assertBlocksSha256Equal(g, w, "bench_16k");
    }
    runPairedAbba("publishCif: 16,003-atom complex + 2k conn + 40 userCCD", rounds, 2,
      [&]() { Block b = proto16k; base18d977e::publishCifBase(b, fx16k.job, fx16k.chainMap); sink = sink + b.size(); },
      [&]() { Block b = proto16k; publishCif(b, fx16k.job, fx16k.chainMap); sink = sink + b.size(); });
  }

  // 3. publishCif: 29,955-atom complex + 3,740 struct_conn + 16-block userCCD
  {
    const auto fx30k = makeComplexFixture(12, 312, 8, true, 16, false, false, 903);
    const Block proto30k = cif(fx30k.rawCif);
    {
      Block g = proto30k, w = proto30k;
      publishCif(g, fx30k.job, fx30k.chainMap);
      base18d977e::publishCifBase(w, fx30k.job, fx30k.chainMap);
      assertBlocksSha256Equal(g, w, "bench_30k");
    }
    runPairedAbba("publishCif: 29,955-atom complex + 3.7k struct_conn", rounds, 1,
      [&]() { Block b = proto30k; base18d977e::publishCifBase(b, fx30k.job, fx30k.chainMap); sink = sink + b.size(); },
      [&]() { Block b = proto30k; publishCif(b, fx30k.job, fx30k.chainMap); sink = sink + b.size(); });
  }

  // 4. serialize vs fastSerializeCif (parallel & serial): 29,955-atom published Block (~2.5 MB mmCIF)
  {
    const auto fx30k = makeComplexFixture(12, 312, 8, true, 4, false, false, 9031);
    Block pub30k = cif(fx30k.rawCif);
    publishCif(pub30k, fx30k.job, fx30k.chainMap);
    const std::string refSer = serialize(pub30k);
    check(out_detail::fastSerializeCif(pub30k, "fold", false) == refSer, "ser30k serial exact");
    check(out_detail::fastSerializeCif(pub30k, "fold", true) == refSer, "ser30k parallel exact");
    runPairedAbba("mmCIF serialize (serial): 29,955-atom published Block", rounds, 2,
      [&]() { auto s = serialize(pub30k); sink = sink + s.size(); },
      [&]() { auto s = out_detail::fastSerializeCif(pub30k, "fold", false); sink = sink + s.size(); });
    runPairedAbba("mmCIF serialize (parallel): 29,955-atom published Block", rounds, 2,
      [&]() { auto s = serialize(pub30k); sink = sink + s.size(); },
      [&]() { auto s = out_detail::fastSerializeCif(pub30k, "fold", true); sink = sink + s.size(); });
  }

  // 5. publishCif + restoreAnnotations + serialize: 12,003-atom annotated RFD4 complex
  {
    const auto fx12k = makeComplexFixture(6, 250, 8, true, 10, true, false, 904);
    const Block proto12k = cif(fx12k.rawCif);
    const Block ann12k = cif(fx12k.annCif);
    {
      Block w = proto12k, g = proto12k;
      base18d977e::publishCifBase(w, fx12k.job, fx12k.chainMap);
      base18d977e::restoreAnnotationsBase(w, ann12k, fx12k.job);
      publishCif(g, fx12k.job, fx12k.chainMap);
      restoreAnnotations(g, ann12k, fx12k.job);
      assertBlocksSha256Equal(g, w, "bench_12k_annotated");
    }
    runPairedAbba("publish+annotations+serialize: 12,003-atom RFD4 complex", rounds, 1,
      [&]() {
        Block b = proto12k;
        base18d977e::publishCifBase(b, fx12k.job, fx12k.chainMap);
        base18d977e::restoreAnnotationsBase(b, ann12k, fx12k.job);
        auto s = serialize(b);
        sink = sink + s.size();
      },
      [&]() {
        Block b = proto12k;
        publishCif(b, fx12k.job, fx12k.chainMap);
        restoreAnnotations(b, ann12k, fx12k.job);
        auto s = out_detail::fastSerializeCif(b, "fold", true);
        sink = sink + s.size();
      });
  }

  // 6. prepareFinalizeOne end-to-end (12,003 atoms + 1,503x1,503 PAE + modelResidueNumbering)
  {
    const auto fxFin = makeComplexFixture(6, 250, 8, true, 8, false, true, 905);
    const fs::path fDir = dir / "bench_fin1";
    fs::create_directories(fDir);
    const fs::path cifPath = fDir / "pred.cif";
    write(cifPath, fxFin.rawCif);
    write(fDir / "pred_confidences.json", fxFin.confJson);
    write(fDir / "pred_summary_confidences.json", "{\"iptm\":0.81,\"ptm\":0.84}");
    {
      auto pRef = base18d977e::prepareFinalizeOneBase(fxFin.job, nullptr, nullptr, cifPath, "alphafold3", "high_quality", true, nullptr);
      auto pCand = prepareFinalizeOne(fxFin.job, nullptr, nullptr, cifPath, "alphafold3", "high_quality", true, nullptr);
      check(pRef.size() == pCand.size(), "bench_fin1 file count");
      check(Sha256::hex(pRef[0].text) == Sha256::hex(pCand[0].text), "bench_fin1 cif SHA-256");
      check(Sha256::hex(pRef[2].text) == Sha256::hex(pCand[2].text), "bench_fin1 summary SHA-256");
    }
    runPairedAbba("prepareFinalizeOne end-to-end (12k atoms + 1.5k PAE)", rounds, 1,
      [&]() {
        auto p = base18d977e::prepareFinalizeOneBase(fxFin.job, nullptr, nullptr, cifPath, "alphafold3", "high_quality", true, nullptr);
        sink = sink + p[0].text.size() + p[2].text.size();
      },
      [&]() {
        auto p = prepareFinalizeOne(fxFin.job, nullptr, nullptr, cifPath, "alphafold3", "high_quality", true, nullptr);
        sink = sink + p[0].text.size() + p[2].text.size();
      });
  }

  // 7. 5-sample finalizeAll end-to-end (5 x 8,003 = 40,015 atoms + 5 x 1,003x1,003 PAE + disk commit)
  {
    const auto fx5 = makeComplexFixture(4, 250, 8, true, 6, false, true, 906);
    const fs::path f5Ref = dir / "bench_fin5_ref", f5Cand = dir / "bench_fin5_cand";
    fs::create_directories(f5Ref);
    fs::create_directories(f5Cand);
    const std::string job5Text = dump(fx5.job, false);
    write(f5Ref / "job.json", job5Text);
    write(f5Cand / "job.json", job5Text);
    auto seed5Dir = [&](const fs::path& d) {
      for (int s = 0; s < 5; ++s) {
        const std::string st = (s == 0) ? "pred" : ("pred_sample" + std::to_string(s));
        write(d / (st + ".cif"), fx5.rawCif);
        write(d / (st + "_confidences.json"), fx5.confJson);
        write(d / (st + "_summary_confidences.json"), "{\"iptm\":0.82,\"ptm\":0.86}");
      }
    };
    const std::vector<fs::path> refSides = {
        f5Ref / "pred_sample1.cif", f5Ref / "pred_sample2.cif", f5Ref / "pred_sample3.cif", f5Ref / "pred_sample4.cif"};
    seed5Dir(f5Ref);
    seed5Dir(f5Cand);
    base18d977e::finalizeAll5Base(f5Ref / "job.json", f5Ref / "pred.cif", refSides, "alphafold3");
    finalizeAll(f5Cand / "job.json", f5Cand / "pred.cif", "alphafold3");
    for (int s = 0; s < 5; ++s) {
      const std::string st = (s == 0) ? "pred" : ("pred_sample" + std::to_string(s));
      for (const char* suf : {".cif", "_confidences.json", "_summary_confidences.json"}) {
        check(Sha256::hex(read(f5Ref / (st + suf))) == Sha256::hex(read(f5Cand / (st + suf))),
              "bench_fin5 SHA-256 mismatch on " + st + suf);
      }
    }
    runPairedAbba("finalizeAll 5-sample bundle (5 x 8k atoms + 5 x 1k PAE)", rounds, 1,
      [&]() {
        seed5Dir(f5Ref);
        base18d977e::finalizeAll5Base(f5Ref / "job.json", f5Ref / "pred.cif", refSides, "alphafold3");
        sink = sink + fs::file_size(f5Ref / "pred.cif");
      },
      [&]() {
        seed5Dir(f5Cand);
        finalizeAll(f5Cand / "job.json", f5Cand / "pred.cif", "alphafold3");
        sink = sink + fs::file_size(f5Cand / "pred.cif");
      });
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    bool bench = false;
    int rounds = 7;
    for (int i = 1; i < argc; ++i) {
      if (std::strcmp(argv[i], "--bench") == 0) bench = true;
      else if (std::strncmp(argv[i], "--rounds=", 9) == 0) rounds = std::max(1, std::atoi(argv[i] + 9));
    }

    testCifQuoting();
    testParseResidueId();
    testUserCcdMergeParity();
    testRestoreAnnotationsAndOxt();

    std::string pattern = (fs::temp_directory_path() / "folding_output_perf_parity_XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot create temp dir");
    const fs::path dir = pattern;
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{dir};

    runDifferentialParitySuite(dir);
    std::cout << "folding_output_perf_parity_test: ALL SHA-256 byte-exact parity & negative refusal checks passed\n";
    if (bench) runBenchmarks(dir, rounds);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
