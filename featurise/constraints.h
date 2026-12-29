// Pocket and contact constraints: the native twin of shared/af3/featurise/constraints.js and of the pocket and
// contact rows in web/entities.js. boltz2's contact conditioning and chai-1's two distance restraints, built on the
// finished batch from each token's chain, residue and atom names (af3-any-model model_features.py _boltz2_constraints,
// _chai1_constraints); and the per-pair term as a table of a few rows and an index into it, which the CUDA and Metal
// trunks add. Ligand constraints use the full atom IDs from the layout, as in model_features.py.
#pragma once
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lf {

// ---------------------------------------------------------------- web/entities.js parsePocket / parseContact
struct ConstraintEnd { std::string chain; int residue; bool hasAtom; std::string atom; };
struct PocketRow { std::string binder; std::vector<ConstraintEnd> contacts; double maxDistance; };
struct ContactRow { ConstraintEnd token1, token2; double maxDistance; };
inline constexpr double DEFAULT_CONSTRAINT_DISTANCE = 6;
// A bound is written as float32: past float32's largest (or not finite) it becomes inf and restrains nothing, so it is
// refused (colabfold-jax #77: folding_input.py's maxDistance check)
inline constexpr double MAX_CONSTRAINT_DISTANCE = 3.4028234663852886e38;
inline bool constraintDistanceOk(double d) { return std::isfinite(d) && d <= MAX_CONSTRAINT_DISTANCE && (float)d > 0.f; }

namespace constraints_detail {

inline std::string_view trimView(std::string_view s) noexcept {
  size_t a = 0, b = s.size();
  while (a < b) {
    const char c = s[a];
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\f' && c != '\v') break;
    ++a;
  }
  while (b > a) {
    const char c = s[b - 1];
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\f' && c != '\v') break;
    --b;
  }
  return s.substr(a, b - a);
}

inline bool isStdProteinAa(unsigned char c) noexcept {
  switch (c) {
    case 'A': case 'R': case 'N': case 'D': case 'C': case 'Q': case 'E': case 'G':
    case 'H': case 'I': case 'L': case 'K': case 'M': case 'F': case 'P': case 'S':
    case 'T': case 'W': case 'Y': case 'V': case 'X':
      return true;
    default:
      return false;
  }
}

inline uint32_t floatBits(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

inline uint64_t loadU64(const float* p) noexcept {
  uint64_t u = 0;
  std::memcpy(&u, p, sizeof(u));
  return u;
}

inline std::optional<ConstraintEnd> parseConstraintEndView(std::string_view text) {
  size_t i = 0;
  const size_t n = text.size();
  auto skipWs = [&]() { while (i < n && std::isspace((unsigned char)text[i])) ++i; };
  skipWs();
  const size_t c0 = i;
  while (i < n && std::isalpha((unsigned char)text[i])) ++i;
  if (i == c0) return std::nullopt;
  const std::string_view chain = text.substr(c0, i - c0);
  skipWs();
  const size_t d0 = i;
  while (i < n && std::isdigit((unsigned char)text[i])) ++i;
  if (i == d0) return std::nullopt;
  const std::string_view digits = text.substr(d0, i - d0);
  skipWs();
  bool hasAtom = false;
  std::string_view atom;
  if (i < n && text[i] == ':') {
    ++i;
    skipWs();
    const size_t a0 = i;
    while (i < n && (std::isalnum((unsigned char)text[i]) || text[i] == '\'')) ++i;
    if (i == a0) return std::nullopt;
    hasAtom = true;
    atom = text.substr(a0, i - a0);
    skipWs();
  }
  if (i != n) return std::nullopt;
  uint64_t num = 0;
  for (char c : digits) {
    num = num * 10u + (uint64_t)(c - '0');
    if (num > (uint64_t)INT32_MAX) return std::nullopt;
  }
  if (num < 1) return std::nullopt;
  std::string chainUp(chain.data(), chain.size());
  for (char& c : chainUp) c = (char)std::toupper((unsigned char)c);
  return ConstraintEnd{std::move(chainUp), (int)num, hasAtom, hasAtom ? std::string(atom) : std::string()};
}

inline std::optional<std::pair<std::string_view, double>> parseConstraintDistView(std::string_view text) {
  const size_t at = text.rfind('@');
  if (at == std::string_view::npos) return std::make_pair(text, DEFAULT_CONSTRAINT_DISTANCE);
  const std::string_view tail = trimView(text.substr(at + 1));
  if (tail.empty()) return std::nullopt;
  double v = 0.0;
  char stackBuf[64];
  char* stop = nullptr;
  if (tail.size() < sizeof(stackBuf)) {
    std::memcpy(stackBuf, tail.data(), tail.size());
    stackBuf[tail.size()] = '\0';
    v = std::strtod(stackBuf, &stop);
    if (stop != stackBuf + tail.size() || !constraintDistanceOk(v)) return std::nullopt;
  } else {
    std::string heap(tail);
    v = std::strtod(heap.c_str(), &stop);
    if (*stop != '\0' || !constraintDistanceOk(v)) return std::nullopt;
  }
  return std::make_pair(text.substr(0, at), v);
}

}  // namespace constraints_detail

inline std::string constraintTrim(const std::string& s) {
  const std::string_view tv = constraints_detail::trimView(s);
  return std::string(tv);
}
inline std::string constraintUpper(std::string s) { for (auto& c : s) c = (char)std::toupper((unsigned char)c); return s; }
inline std::optional<ConstraintEnd> constraintEnd(const std::string& text) {
  return constraints_detail::parseConstraintEndView(text);
}
// the `@ 6` ending a row: (the text before it, the distance), 6 when absent, nullopt when it is not a positive number
inline std::optional<std::pair<std::string, double>> constraintDistance(const std::string& text) {
  auto r = constraints_detail::parseConstraintDistView(text);
  if (!r) return std::nullopt;
  return std::make_pair(std::string(r->first), r->second);
}
inline std::optional<PocketRow> parsePocket(const std::string& value) {
  auto parts = constraints_detail::parseConstraintDistView(constraints_detail::trimView(value));
  if (!parts) return std::nullopt;
  const size_t colon = parts->first.find(':');
  if (colon == std::string_view::npos) return std::nullopt;
  const std::string_view binderView = constraints_detail::trimView(parts->first.substr(0, colon));
  if (binderView.empty()) return std::nullopt;
  std::string binder(binderView.data(), binderView.size());
  for (char& c : binder) {
    c = (char)std::toupper((unsigned char)c);
    if (c < 'A' || c > 'Z') return std::nullopt;
  }
  PocketRow row{std::move(binder), {}, parts->second};
  const std::string_view rest = parts->first.substr(colon + 1);
  size_t s = 0;
  for (;;) {
    const size_t d = rest.find(',', s);
    const std::string_view piece = constraints_detail::trimView(
        d == std::string_view::npos ? rest.substr(s) : rest.substr(s, d - s));
    if (!piece.empty()) {
      auto e = constraints_detail::parseConstraintEndView(piece);
      if (!e) return std::nullopt;
      row.contacts.push_back(std::move(*e));
    }
    if (d == std::string_view::npos) break;
    s = d + 1;
  }
  if (row.contacts.empty()) return std::nullopt;
  return row;
}
inline std::optional<ContactRow> parseContact(const std::string& value) {
  auto parts = constraints_detail::parseConstraintDistView(constraints_detail::trimView(value));
  if (!parts) return std::nullopt;
  const size_t dash = parts->first.find('-');
  if (dash == std::string_view::npos) return std::nullopt;
  if (parts->first.find('-', dash + 1) != std::string_view::npos) return std::nullopt;
  auto a = constraints_detail::parseConstraintEndView(parts->first.substr(0, dash));
  auto b = constraints_detail::parseConstraintEndView(parts->first.substr(dash + 1));
  if (!a || !b) return std::nullopt;
  return ContactRow{std::move(*a), std::move(*b), parts->second};
}

// ---------------------------------------------------------------- resolved (asym numbers), as expandEntities emits them
struct ResolvedEnd { int asym; int residue; bool hasAtom; std::string atom; };
struct Constraint {
  enum Kind { Pocket, Contact } kind = Pocket;
  int binder = -1; std::vector<ResolvedEnd> contacts;       // a pocket
  ResolvedEnd token1{}, token2{};                           // a contact
  double maxDistance = DEFAULT_CONSTRAINT_DISTANCE;
  // the job's `force`: boltz2 steers its sampler toward this constraint as well as conditioning its trunk on it
  // (LF_BOLTZ2_FORCE below; a job asking for it is refused where the feature is compiled out, as it was)
  bool force = false;
};

// boltz2's `force`, compiled out until it is scored: 0 refuses a job that asks for it, as before.
#ifndef LF_BOLTZ2_FORCE
#define LF_BOLTZ2_FORCE 0
#endif

// ---------------------------------------------------------------- shared/af3/featurise/constraints.js
inline const int CC_UNSPECIFIED = 0, CC_UNSELECTED = 1, CC_POCKET_BINDER = 2, CC_BINDER_POCKET = 3, CC_CONTACT = 4;

// what the feature builders read off a finished batch
struct ConstraintTokens {
  int tokens = 0, polymerChains = 0;
  std::vector<int> asym, residue;                 // asym from 0, -1 for a token with no atom
  std::vector<std::string> ligandAtom;            // Boltz-2 has one token per ligand atom
  std::vector<std::string> chains, chainKinds;    // the polymer chains' sequences and kinds
  std::vector<std::vector<int>> atomSlots;        // each token's real atoms, as dense slots (boltz2ForcePairs)
};
template <class Batch> inline ConstraintTokens constraintTokens(const Batch& batch, bool everyAtom = false) {
  ConstraintTokens t;
  t.tokens = batch.tokens; t.polymerChains = (int)batch.chains.size();
  t.chains = batch.chains; t.chainKinds = batch.chainKinds; t.residue = batch.residueIndex;
  t.asym.assign(t.tokens, -1);
  if (everyAtom) t.atomSlots.assign(t.tokens, {});       // (for a forced contact alone)
  for (int i = 0; i < t.tokens; ++i) {
    for (int slot = 0; slot < batch.dense; ++slot) {
      if (batch.refMask[(size_t)i * batch.dense + slot] == 0) continue;
      if (t.asym[i] < 0) t.asym[i] = batch.asymId[i] - 1;
      if (!everyAtom) break;
      // (every real atom, as genuine Boltz-2's constraint features take a token's atom_idx .. atom_idx + atom_num)
      t.atomSlots[i].push_back(i * batch.dense + slot);
    }
  }
  // Decoding the four model characters can collapse distinct CCD atom IDs.
  t.ligandAtom.resize(t.tokens);
  for (const auto& span : batch.ligandSpans)
    std::copy(span.atomNames.begin(), span.atomNames.end(), t.ligandAtom.begin() + span.from);
  return t;
}
inline std::string describeEnd(const ResolvedEnd& e) {
  return "[" + std::to_string(e.asym) + ", " + std::to_string(e.residue) + (e.hasAtom ? ", " + e.atom : "") + "]";
}
inline std::vector<int> boltzTokens(const ConstraintTokens& t, const ResolvedEnd& end, const std::string& where) {
  if (end.asym < 0) throw std::runtime_error(where + " " + describeEnd(end) + " names no token of the input");
  bool ligand = end.asym >= t.polymerChains, hasAtom = end.hasAtom && !end.atom.empty();
  if (ligand && !hasAtom) throw std::runtime_error(where + " " + describeEnd(end) + ": a ligand token is named by its atom");
  if (!ligand && hasAtom)
    throw std::runtime_error(where + " " + describeEnd(end) + ": boltz2 conditions polymer residues, not atoms");
  std::vector<int> hit;
  for (int i = 0; i < t.tokens; ++i)
    if (t.asym[i] == end.asym && t.residue[i] == end.residue && (!ligand || t.ligandAtom[i] == end.atom)) hit.push_back(i);
  if (hit.empty()) throw std::runtime_error(where + " " + describeEnd(end) + " names no token of the input");
  if (ligand && hit.size() > 1)
    throw std::runtime_error(where + " " + describeEnd(end) + ": ambiguous ligand atom matches multiple tokens");
  return hit;
}
inline std::vector<int> binderTokens(const ConstraintTokens& t, int binder, const std::string& where) {
  if (binder < 0) throw std::runtime_error(where + ": binder chain " + std::to_string(binder) + " has no token");
  std::vector<int> out;
  for (int i = 0; i < t.tokens; ++i) if (t.asym[i] == binder) out.push_back(i);
  if (out.empty()) throw std::runtime_error(where + ": binder chain " + std::to_string(binder) + " has no token");
  return out;
}
namespace constraints_detail {

// Single-pass CSR + open-addressing (asym, residue) index over ConstraintTokens.
struct TokenIndex {
  std::vector<int> asymOff, asymToks;
  int minAsym = 0, maxAsym = -1;
  std::vector<int> asymDenseSlot;
  bool denseAsym = false;
  struct ResSlot { uint64_t key = 0; int off = -1; int count = 0; };
  std::vector<ResSlot> resTable;
  std::vector<int> resToks;
  size_t resMask = 0;

  static uint64_t packKey(int asym, int res) noexcept {
    return ((uint64_t)(uint32_t)asym << 32) | (uint32_t)res;
  }
  static size_t hashKey(uint64_t k) noexcept {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ULL;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebULL;
    k ^= k >> 31;
    return (size_t)k;
  }

  explicit TokenIndex(const ConstraintTokens& t) {
    const int n = t.tokens;
    if (n <= 0) return;
    int validCount = 0;
    for (int i = 0; i < n; ++i) {
      const int a = t.asym[i];
      if (a < 0) continue;
      if (validCount == 0) { minAsym = maxAsym = a; }
      else { if (a < minAsym) minAsym = a; if (a > maxAsym) maxAsym = a; }
      ++validCount;
    }
    if (validCount == 0) return;
    const uint64_t span = (uint64_t)maxAsym - (uint64_t)minAsym + 1u;
    int nAsym = 0;
    std::vector<int> tokSlot((size_t)n, -1);
    if (span <= 4096u && span <= (uint64_t)validCount * 4u + 64u) {
      denseAsym = true;
      asymDenseSlot.assign((size_t)span, -1);
      for (int i = 0; i < n; ++i) {
        const int a = t.asym[i];
        if (a < 0) continue;
        int& sl = asymDenseSlot[(size_t)(a - minAsym)];
        if (sl < 0) sl = nAsym++;
        tokSlot[(size_t)i] = sl;
      }
    } else {
      std::map<int, int> slotMap;
      for (int i = 0; i < n; ++i) {
        const int a = t.asym[i];
        if (a < 0) continue;
        auto [it, ins] = slotMap.emplace(a, nAsym);
        if (ins) ++nAsym;
        tokSlot[(size_t)i] = it->second;
      }
      // Re-use asymDenseSlot? Store fallback map in resTable-style lookup only if needed.
      asymDenseSlot.assign((size_t)nAsym * 2u, -1);
      for (const auto& [a, sl] : slotMap) {
        asymDenseSlot[(size_t)sl * 2u] = a;
        asymDenseSlot[(size_t)sl * 2u + 1u] = sl;
      }
    }
    asymOff.assign((size_t)nAsym + 1u, 0);
    for (int i = 0; i < n; ++i) if (tokSlot[(size_t)i] >= 0) ++asymOff[(size_t)tokSlot[(size_t)i] + 1u];
    for (int s = 0; s < nAsym; ++s) asymOff[(size_t)s + 1u] += asymOff[(size_t)s];
    asymToks.resize((size_t)validCount);
    std::vector<int> cur(asymOff.begin(), asymOff.begin() + nAsym);
    for (int i = 0; i < n; ++i) {
      const int sl = tokSlot[(size_t)i];
      if (sl >= 0) asymToks[(size_t)cur[(size_t)sl]++] = i;
    }

    // Build (asym, residue) -> token range (only sorting within each asym if duplicate residues exist).
    size_t cap = 16;
    while (cap < (size_t)validCount * 2u + 1u) cap <<= 1;
    resTable.assign(cap, {});
    resMask = cap - 1u;
    resToks.reserve((size_t)validCount);
    // Group identical (asym, residue) keys in token order via a temp linked list (zero per-key allocs).
    std::vector<int> headIdx(cap, -1);
    std::vector<int> nextTok((size_t)n, -1);
    for (int i = n - 1; i >= 0; --i) {
      const int a = t.asym[i];
      if (a < 0) continue;
      const uint64_t k = packKey(a, t.residue[i]);
      size_t p = hashKey(k) & resMask;
      while (resTable[p].count > 0 && resTable[p].key != k) p = (p + 1u) & resMask;
      resTable[p].key = k;
      resTable[p].count += 1;
      nextTok[(size_t)i] = headIdx[p];
      headIdx[p] = i;
    }
    for (size_t p = 0; p < cap; ++p) {
      if (resTable[p].count == 0) continue;
      resTable[p].off = (int)resToks.size();
      for (int i = headIdx[p]; i >= 0; i = nextTok[(size_t)i]) resToks.push_back(i);
    }
  }

  std::pair<const int*, int> byAsym(int asym) const noexcept {
    if (asym < minAsym || asym > maxAsym) return {nullptr, 0};
    int sl = -1;
    if (denseAsym) {
      sl = asymDenseSlot[(size_t)(asym - minAsym)];
    } else {
      const size_t nAsym = asymOff.size() - 1u;
      for (size_t s = 0; s < nAsym; ++s) {
        if (asymDenseSlot[s * 2u] == asym) { sl = asymDenseSlot[s * 2u + 1u]; break; }
      }
    }
    if (sl < 0) return {nullptr, 0};
    const int off = asymOff[(size_t)sl];
    return {asymToks.data() + off, asymOff[(size_t)sl + 1u] - off};
  }

  std::pair<const int*, int> byAsymRes(int asym, int res) const noexcept {
    if (resMask == 0 || asym < minAsym || asym > maxAsym) return {nullptr, 0};
    const uint64_t k = packKey(asym, res);
    size_t p = hashKey(k) & resMask;
    while (resTable[p].count > 0) {
      if (resTable[p].key == k) return {resToks.data() + resTable[p].off, resTable[p].count};
      p = (p + 1u) & resMask;
    }
    return {nullptr, 0};
  }
};

inline void checkMaxDistance(double d) {
  if (!std::isfinite(d) || !(d > 0) || d > (double)FLT_MAX)
    throw std::runtime_error("constraint maxDistance must be a finite positive float");
  const float fd = (float)d;
  if (!std::isfinite(fd) || !(fd > 0.f))
    throw std::runtime_error("constraint maxDistance must be a finite positive float");
}

}  // namespace constraints_detail

// boltz2's contact_conditioning (classes) and contact_threshold, n x n
inline void boltz2ConstraintFeatures(const ConstraintTokens& t, const std::vector<Constraint>& cs,
                                     std::vector<int>& classes, std::vector<float>& threshold) {
  const int n = t.tokens;
  const size_t nn = (size_t)n * (size_t)n;
  threshold.assign(nn, 0.f);
  if (cs.empty()) {
    classes.assign(nn, CC_UNSPECIFIED);
    return;
  }
  classes.assign(nn, CC_UNSELECTED);
  const constraints_detail::TokenIndex idx(t);
  bool wrote = false;
  auto lookupBoltz = [&](const ResolvedEnd& end, const std::string& where, std::vector<int>& hit) {
    if (end.asym < 0) throw std::runtime_error(where + " " + describeEnd(end) + " names no token of the input");
    const bool ligand = end.asym >= t.polymerChains;
    const bool hasAtom = end.hasAtom && !end.atom.empty();
    if (ligand && !hasAtom) throw std::runtime_error(where + " " + describeEnd(end) + ": a ligand token is named by its atom");
    if (!ligand && hasAtom)
      throw std::runtime_error(where + " " + describeEnd(end) + ": boltz2 conditions polymer residues, not atoms");
    hit.clear();
    const auto [ptr, cnt] = idx.byAsymRes(end.asym, end.residue);
    for (int q = 0; q < cnt; ++q) {
      const int tok = ptr[q];
      if (!ligand || t.ligandAtom[(size_t)tok] == end.atom) hit.push_back(tok);
    }
    if (hit.empty()) throw std::runtime_error(where + " " + describeEnd(end) + " names no token of the input");
    if (ligand && hit.size() > 1)
      throw std::runtime_error(where + " " + describeEnd(end) + ": ambiguous ligand atom matches multiple tokens");
  };
  std::vector<int> hit, hit2;
  int* clsData = classes.data();
  float* thrData = threshold.data();
  for (size_t k = 0; k < cs.size(); ++k) {
    if (cs[k].kind != Constraint::Pocket) continue;
    const std::string where = "constraints[" + std::to_string(k) + "] pocket";
    const auto [bPtr, bCnt] = idx.byAsym(cs[k].binder);
    if (bCnt <= 0) throw std::runtime_error(where + ": binder chain " + std::to_string(cs[k].binder) + " has no token");
    bool checkedDist = false;
    float fd = 0.f;
    for (const auto& end : cs[k].contacts) {
      lookupBoltz(end, where, hit);
      if (!checkedDist) {
        constraints_detail::checkMaxDistance(cs[k].maxDistance);
        fd = (float)cs[k].maxDistance;
        checkedDist = true;
      }
      wrote = true;
      for (int p : hit) {
        const size_t pRow = (size_t)p * (size_t)n;
        for (int bi = 0; bi < bCnt; ++bi) {
          const int b = bPtr[bi];
          const size_t bRow = (size_t)b * (size_t)n;
          clsData[bRow + (size_t)p] = CC_BINDER_POCKET;
          thrData[bRow + (size_t)p] = fd;
          clsData[pRow + (size_t)b] = CC_POCKET_BINDER;
          thrData[pRow + (size_t)b] = fd;
        }
      }
    }
  }
  for (size_t k = 0; k < cs.size(); ++k) {
    if (cs[k].kind != Constraint::Contact) continue;
    lookupBoltz(cs[k].token1, "constraints[" + std::to_string(k) + "] token1", hit);
    lookupBoltz(cs[k].token2, "constraints[" + std::to_string(k) + "] token2", hit2);
    constraints_detail::checkMaxDistance(cs[k].maxDistance);
    const float fd = (float)cs[k].maxDistance;
    const int i = hit[0], j = hit2[0];
    const size_t ij = (size_t)i * (size_t)n + (size_t)j;
    const size_t ji = (size_t)j * (size_t)n + (size_t)i;
    clsData[ij] = CC_CONTACT; thrData[ij] = fd;
    clsData[ji] = CC_CONTACT; thrData[ji] = fd;
    wrote = true;
  }
  if (!wrote) std::fill(classes.begin(), classes.end(), CC_UNSPECIFIED);
}

// The forced constraints as genuine Boltz-2 builds them (boltz/data/feature/featurizerv2.py
// process_contact_feature_constraints), beside the conditioning tables above, which a forced row still writes exactly
// as an unforced one does. Empty unless a row carries `force`, so a job without one exports nothing new.
//
// 🔴 ONE ROW IS NOT ONE PAIR. Boltz takes the CARTESIAN PRODUCT of the two tokens' atoms - torch.cartesian_prod over
// atom_idx .. atom_idx + atom_num of each - and puts the whole product in ONE union group. With the group's softmax
// that asks for the two residues' CLOSEST atoms to come within the bound, not for any particular pair of atoms. A
// contact between a 9-atom and a 6-atom residue is therefore 54 rows here, exactly as Boltz's featuriser emits.
//
//   pairs      two atom slots a pair, two entries a pair (Boltz's contact_pair_index)
//   threshold  the row's maxDistance, repeated over the product (contact_thresholds)
//   group      one group a constraint row (contact_union_index)
//   negation   1 on every forced pair, as Boltz sets it (contact_negation_mask = torch.ones). Measured against
//              Boltz 2.2.1: a pair with this FALSE is pushed apart until it clears the threshold, and one with it
//              TRUE is pulled together until it is within it - so a job's maxDistance is the true one, however the
//              name reads.
inline void boltz2ForcePairs(const ConstraintTokens& t, const std::vector<Constraint>& cs,
                             std::vector<float>& pairs, std::vector<float>& threshold,
                             std::vector<float>& group, std::vector<float>& negation) {
  pairs.clear(); threshold.clear(); group.clear(); negation.clear();
  bool anyForced = false;
  for (const auto& c : cs) if (c.force) { anyForced = true; break; }
  if (!anyForced) return;
  const constraints_detail::TokenIndex idx(t);
  auto lookupBoltz = [&](const ResolvedEnd& end, const std::string& where, std::vector<int>& hit) {
    if (end.asym < 0) throw std::runtime_error(where + " " + describeEnd(end) + " names no token of the input");
    const bool ligand = end.asym >= t.polymerChains;
    const bool hasAtom = end.hasAtom && !end.atom.empty();
    if (ligand && !hasAtom) throw std::runtime_error(where + " " + describeEnd(end) + ": a ligand token is named by its atom");
    if (!ligand && hasAtom)
      throw std::runtime_error(where + " " + describeEnd(end) + ": boltz2 conditions polymer residues, not atoms");
    hit.clear();
    const auto [ptr, cnt] = idx.byAsymRes(end.asym, end.residue);
    for (int q = 0; q < cnt; ++q) {
      const int tok = ptr[q];
      if (!ligand || t.ligandAtom[(size_t)tok] == end.atom) hit.push_back(tok);
    }
    if (hit.empty()) throw std::runtime_error(where + " " + describeEnd(end) + " names no token of the input");
    if (ligand && hit.size() > 1)
      throw std::runtime_error(where + " " + describeEnd(end) + ": ambiguous ligand atom matches multiple tokens");
  };
  int unionIndex = 0;
  std::vector<int> hit, hit2, binderAtoms;
  std::vector<char> wanted;
  auto emitProduct = [&](const std::vector<int>& as, const std::vector<int>& bs, double d) {
    const size_t nAdd = as.size() * bs.size();
    pairs.reserve(pairs.size() + nAdd * 2u);
    threshold.reserve(threshold.size() + nAdd);
    group.reserve(group.size() + nAdd);
    negation.reserve(negation.size() + nAdd);
    const float fd = (float)d;
    const float fg = (float)unionIndex;
    for (int a : as) {
      const float fa = (float)a;
      for (int b : bs) {
        pairs.push_back(fa); pairs.push_back((float)b);
        threshold.push_back(fd); group.push_back(fg); negation.push_back(1.f);
      }
    }
    ++unionIndex;
  };
  for (size_t k = 0; k < cs.size(); ++k) {
    if (!cs[k].force) continue;
    const std::string where = "constraints[" + std::to_string(k) + "]";
    if (cs[k].kind == Constraint::Pocket) {
      const auto [bPtr, bCnt] = idx.byAsym(cs[k].binder);
      if (bCnt <= 0) throw std::runtime_error(where + " pocket: binder chain " + std::to_string(cs[k].binder) + " has no token");
      binderAtoms.clear();
      for (int bi = 0; bi < bCnt; ++bi) {
        const auto& sl = t.atomSlots[(size_t)bPtr[bi]];
        binderAtoms.insert(binderAtoms.end(), sl.begin(), sl.end());
      }
      if (binderAtoms.empty()) throw std::runtime_error(where + ": a forced pocket's binder chain has no atom");
      wanted.assign((size_t)t.tokens, 0);
      for (const auto& end : cs[k].contacts) {
        lookupBoltz(end, where + " pocket", hit);
        for (int p : hit) wanted[(size_t)p] = 1;
      }
      for (int p = 0; p < t.tokens; ++p) {
        if (!wanted[(size_t)p]) continue;
        if (t.atomSlots[(size_t)p].empty()) throw std::runtime_error(where + ": a forced pocket names a token with no atom");
        emitProduct(binderAtoms, t.atomSlots[(size_t)p], cs[k].maxDistance);
      }
      continue;
    }
    lookupBoltz(cs[k].token1, where + " token1", hit);
    lookupBoltz(cs[k].token2, where + " token2", hit2);
    const int i = hit[0], j = hit2[0];
    if (t.atomSlots[(size_t)i].empty() || t.atomSlots[(size_t)j].empty())
      throw std::runtime_error(where + ": a forced contact names a token with no atom");
    emitProduct(t.atomSlots[(size_t)i], t.atomSlots[(size_t)j], cs[k].maxDistance);
  }
}
// boltz2's and protenix2's physical guidance: built in, and on only for a job that asks (--physical-guidance).
#ifndef LF_PHYS_GUIDE
#define LF_PHYS_GUIDE 1
#endif


// chai-1's TokenDistanceRestraint and TokenPairPocketRestraint, n x n, -1 where none
inline void chai1ConstraintFeatures(const ConstraintTokens& t, const std::vector<Constraint>& cs,
                                    std::vector<float>& contact, std::vector<float>& pocket) {
  const int n = t.tokens;
  const size_t nn = (size_t)n * (size_t)n;
  contact.assign(nn, -1.f);
  pocket.assign(nn, -1.f);
  if (cs.empty()) return;
  const constraints_detail::TokenIndex idx(t);
  auto residue = [&](const ResolvedEnd& end, const std::string& where) {
    if (end.hasAtom && !end.atom.empty())
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 conditions residues, not atoms");
    if (end.asym < 0 || end.asym >= t.polymerChains || end.asym >= (int)t.chains.size() || (end.asym < (int)t.chainKinds.size() && t.chainKinds[end.asym] != "protein"))
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 restrains protein residues only (a ligand only as a binder)");
    const std::string& seq = t.chains[(size_t)end.asym];
    if (end.residue < 1 || end.residue > (int)seq.size() ||
        !constraints_detail::isStdProteinAa((unsigned char)seq[(size_t)end.residue - 1]))
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 restrains standard residues only");
    const auto [ptr, cnt] = idx.byAsymRes(end.asym, end.residue);
    if (cnt != 1)
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 wants a residue of exactly one token, found "
                               + std::to_string(cnt));
    return ptr[0];
  };
  float* cData = contact.data();
  float* pData = pocket.data();
  for (size_t k = 0; k < cs.size(); ++k) {
    const std::string where = "constraints[" + std::to_string(k) + "]";
    const float fd = (float)cs[k].maxDistance;
    if (cs[k].kind == Constraint::Contact) {
      const int i = residue(cs[k].token1, where + " token1");
      const int j = residue(cs[k].token2, where + " token2");
      cData[(size_t)i * (size_t)n + (size_t)j] = fd;
    } else {
      const auto [bPtr, bCnt] = idx.byAsym(cs[k].binder);
      if (bCnt <= 0) throw std::runtime_error(where + " pocket: binder chain " + std::to_string(cs[k].binder) + " has no token");
      for (const auto& end : cs[k].contacts) {
        const int p = residue(end, where + " pocket");
        float* row = pData + (size_t)p * (size_t)n;
        for (int bi = 0; bi < bCnt; ++bi) row[bPtr[bi]] = fd;
      }
    }
  }
}
// applyConstraints' checks, for a family that reads them; a family that reads neither refuses the job
inline void checkConstraints(const std::vector<Constraint>& cs, const std::string& family, const std::string& model) {
  if (cs.empty()) return;
  if (family != "boltz2" && family != "chai1")
    throw std::runtime_error(model + " was not trained with pocket or contact conditioning and cannot honour the job's"
                             " constraints; boltz2 and chai1 take pocket and contact constraints");
  for (size_t k = 0; k < cs.size(); ++k) {
    if (!constraintDistanceOk(cs[k].maxDistance))
      throw std::runtime_error("constraints[" + std::to_string(k) + "]: maxDistance must be a finite positive number of Angstrom a float32 holds");
    if (cs[k].kind == Constraint::Pocket && cs[k].contacts.empty())
      throw std::runtime_error("constraints[" + std::to_string(k) + "]: a pocket needs at least one contact residue");
    if (cs[k].force && family != "boltz2")
      throw std::runtime_error("constraints[" + std::to_string(k) + "]: force steers boltz2's own sampler; " + model
                               + " conditions its trunk on the constraint and takes no force");
  }
}

// ---------------------------------------------------------------- the per-pair term as a table (constraints.js)
struct ContactTable { std::vector<float> index, table; int entries = 0; };
// boltz2: the WHOLE contact term per (class, distance) - it replaces the unspecified constant. Weights row-major:
// fourier (1, C) and (C), encoder (3 + 1 + C, C) [in][out] and (C), the two constants (C).
inline ContactTable boltz2ContactTable(const std::vector<float>& classes, const std::vector<float>& threshold,
                                       const float* fourierW, const float* fourierB, const float* encoderW,
                                       const float* encoderB, const float* unspecified, const float* unselected, int C) {
  ContactTable out;
  std::map<std::pair<int, float>, int> keys;
  std::vector<std::pair<int, float>> rows;
  const size_t n = classes.size();
  out.index.resize(n);
  const float* clsData = classes.data();
  float* idxData = out.index.data();
  int hot[2] = {-1, -1};  // cached row slots for CC_UNSPECIFIED (0) and CC_UNSELECTED (1)
  float hotZero = -1.f;   // value mapped to row 0 (no lookup and no write needed)
  uint32_t hotZeroBits = 0u;
  int lastCls = -999;
  uint32_t lastThrBits = 0u;
  int lastAt = 0;
  for (size_t p = 0; p < n; ++p) {
    if (hotZeroBits == 0x3f800000u) {
      constexpr uint64_t kOneX2 = 0x3f8000003f800000ULL;
      while (p + 4 <= n &&
             ((constraints_detail::loadU64(clsData + p) ^ kOneX2) |
              (constraints_detail::loadU64(clsData + p + 2) ^ kOneX2)) == 0ULL) p += 4;
      while (p < n && constraints_detail::floatBits(clsData[p]) == 0x3f800000u) ++p;
      if (p == n) break;
    } else if (hotZero == 0.f) {
      constexpr uint64_t kAbsX2 = 0x7fffffff7fffffffULL;
      while (p + 4 <= n &&
             ((constraints_detail::loadU64(clsData + p) |
               constraints_detail::loadU64(clsData + p + 2)) & kAbsX2) == 0ULL) p += 4;
      while (p < n && (constraints_detail::floatBits(clsData[p]) & 0x7fffffffu) == 0u) ++p;
      if (p == n) break;
    }
    const int cls = (int)clsData[p];
    int at;
    if (cls == CC_UNSPECIFIED || cls == CC_UNSELECTED) {
      at = hot[cls];
      if (at < 0) {
        at = hot[cls] = (int)rows.size();
        rows.push_back({cls, 0.f});
        if (at == 0) {
          hotZero = (float)cls;
          hotZeroBits = constraints_detail::floatBits(hotZero);
        }
      }
    } else {
      const float d = cls >= 2 ? threshold[p] : 0.f;
      const uint32_t dbRaw = constraints_detail::floatBits(d);
      const uint32_t db = (dbRaw & 0x7fffffffu) == 0u ? 0u : dbRaw;
      if (cls == lastCls && db == lastThrBits && !std::isnan(d)) {
        at = lastAt;
      } else {
        auto key = std::make_pair(cls, d);
        auto [it, ins] = keys.emplace(key, (int)rows.size());
        if (ins) rows.push_back(key);
        at = it->second;
        if (!std::isnan(d)) { lastCls = cls; lastThrBits = db; lastAt = at; }
      }
    }
    if (at != 0) idxData[p] = (float)at;
  }
  out.entries = (int)rows.size();
  out.table.assign((size_t)rows.size() * C, 0.f);
  std::vector<double> x, acc;
  for (size_t r = 0; r < rows.size(); ++r) {
    auto [cls, d] = rows[r];
    float* o = out.table.data() + r * C;
    if (cls < 0) continue;
    if (cls == CC_UNSPECIFIED) { for (int c = 0; c < C; ++c) o[c] = unspecified[c]; continue; }
    if (cls == CC_UNSELECTED) { for (int c = 0; c < C; ++c) o[c] = unselected[c]; continue; }
    if (cls < 2 || cls > 4)
      throw std::runtime_error("boltz2ContactTable: unexpected contact class " + std::to_string(cls));
    double tn = ((double)d - 4) / 16;
    x.assign((size_t)(4 + C), 0.0);
    x[cls - 2] = 1; x[3] = tn;
    for (int k = 0; k < C; ++k) x[4 + k] = std::cos(2 * M_PI * (tn * fourierW[k] + fourierB[k]));
    acc.resize((size_t)C);
    for (int c = 0; c < C; ++c) acc[c] = encoderB[c];
    for (int k = 0; k < 4 + C; ++k) {
      const double xk = x[k];
      if (xk == 0.0) continue;
      const float* wRow = encoderW + (size_t)k * (size_t)C;
      for (int c = 0; c < C; ++c) acc[c] += xk * wRow[c];
    }
    for (int c = 0; c < C; ++c) o[c] = (float)acc[c];
  }
  return out;
}
// chai-1: the restraint columns minus their no-restraint value, through chai1_restraint_trunk (14, C); row 0 zero
inline ContactTable chai1RestraintTable(const std::vector<float>& contact, const std::vector<float>& pocket,
                                        const float* weights, int C) {
  ContactTable out;
  auto rbf = [](double d, double lo, double hi, double* f) {
    for (int k = 0; k < 7; ++k) f[k] = 0;
    if (d == -1) return;
    double sigma = (hi - lo) / 5;
    for (int k = 0; k < 6; ++k) {
      const double t = (lo + k * sigma - d) / sigma;
      const double x = std::min(t * t, 16.0);
      f[k] = x == 16 ? 0 : std::exp(-x);
    }
    f[6] = -1;
  };
  std::map<std::pair<float, float>, int> keys;
  std::vector<std::pair<float, float>> rows{{-1.f, -1.f}};
  const size_t n = contact.size();
  out.index.resize(n);
  const float *cData = contact.data(), *pData = pocket.data();
  float* idxData = out.index.data();
  constexpr uint32_t kNeg1 = 0xbf800000u;
  constexpr uint64_t kNeg1X2 = 0xbf800000bf800000ULL;
  uint32_t lastCBits = kNeg1, lastPBits = kNeg1;
  int lastAt = 0;
  for (size_t p = 0; p < n; ++p) {
    while (p + 4 <= n &&
           ((constraints_detail::loadU64(cData + p) ^ kNeg1X2) |
            (constraints_detail::loadU64(cData + p + 2) ^ kNeg1X2) |
            (constraints_detail::loadU64(pData + p) ^ kNeg1X2) |
            (constraints_detail::loadU64(pData + p + 2) ^ kNeg1X2)) == 0ULL) p += 4;
    while (p < n &&
           ((constraints_detail::floatBits(cData[p]) ^ kNeg1) |
            (constraints_detail::floatBits(pData[p]) ^ kNeg1)) == 0u) ++p;
    if (p == n) break;
    const float cv = cData[p], pv = pData[p];
    const uint32_t cbRaw = constraints_detail::floatBits(cv);
    const uint32_t pbRaw = constraints_detail::floatBits(pv);
    const uint32_t cb = (cbRaw & 0x7fffffffu) == 0u ? 0u : cbRaw;
    const uint32_t pb = (pbRaw & 0x7fffffffu) == 0u ? 0u : pbRaw;
    int at;
    if (cb == lastCBits && pb == lastPBits && !std::isnan(cv) && !std::isnan(pv)) {
      at = lastAt;
    } else {
      auto key = std::make_pair(cv, pv);
      auto [it, ins] = keys.emplace(key, (int)rows.size());
      if (ins) rows.push_back(key);
      at = it->second;
      if (!std::isnan(cv) && !std::isnan(pv)) { lastCBits = cb; lastPBits = pb; lastAt = at; }
    }
    idxData[p] = (float)at;
  }
  out.entries = (int)rows.size();
  out.table.assign((size_t)rows.size() * C, 0.f);
  std::vector<double> acc;
  for (size_t r = 1; r < rows.size(); ++r) {
    double f[14];
    rbf(rows[r].first, 6, 30, f);
    rbf(rows[r].second, 6, 20, f + 7);
    acc.assign((size_t)C, 0.0);
    for (int k = 0; k < 14; ++k) {
      const double fk = f[k];
      const float* wRow = weights + (size_t)k * (size_t)C;
      for (int c = 0; c < C; ++c) acc[c] += fk * wRow[c];
    }
    float* o = out.table.data() + r * (size_t)C;
    for (int c = 0; c < C; ++c) o[c] = (float)acc[c];
  }
  return out;
}

}  // namespace lf
