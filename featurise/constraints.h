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
#include <unordered_map>
#include <utility>
#include <vector>

namespace lf {

// ---------------------------------------------------------------- web/entities.js parsePocket / parseContact
struct ConstraintEnd { std::string chain; int residue; bool hasAtom; std::string atom; };
struct PocketRow { std::string binder; std::vector<ConstraintEnd> contacts; double maxDistance; };
struct ContactRow { ConstraintEnd token1, token2; double maxDistance; };
inline constexpr double DEFAULT_CONSTRAINT_DISTANCE = 6;

inline std::string constraintTrim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n\f\v"), b = s.find_last_not_of(" \t\r\n\f\v");
  return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}
inline std::string constraintUpper(std::string s) { for (auto& c : s) c = (char)std::toupper((unsigned char)c); return s; }
inline std::optional<ConstraintEnd> constraintEnd(const std::string& text) {
  size_t i = 0, n = text.size();
  auto skipWs = [&]() { while (i < n && std::isspace((unsigned char)text[i])) ++i; };
  skipWs();
  const size_t c0 = i;
  while (i < n && std::isalpha((unsigned char)text[i])) ++i;
  if (i == c0) return std::nullopt;
  const std::string chain = text.substr(c0, i - c0);
  skipWs();
  const size_t d0 = i;
  while (i < n && std::isdigit((unsigned char)text[i])) ++i;
  if (i == d0) return std::nullopt;
  const std::string digits = text.substr(d0, i - d0);
  skipWs();
  bool hasAtom = false;
  std::string atom;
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
  char* stop = nullptr;
  errno = 0;
  const long long num = std::strtoll(digits.c_str(), &stop, 10);
  if (errno != 0 || stop != digits.c_str() + digits.size() || num < 1 || num > INT32_MAX) return std::nullopt;
  return ConstraintEnd{constraintUpper(chain), (int)num, hasAtom, hasAtom ? atom : ""};
}
// the `@ 6` ending a row: (the text before it, the distance), 6 when absent, nullopt when it is not a positive number
inline std::optional<std::pair<std::string, double>> constraintDistance(const std::string& text) {
  size_t at = text.rfind('@');
  if (at == std::string::npos) return std::make_pair(text, DEFAULT_CONSTRAINT_DISTANCE);
  std::string tail = constraintTrim(text.substr(at + 1));
  char* stop = nullptr;
  double v = tail.empty() ? 0 : std::strtod(tail.c_str(), &stop);
  if (tail.empty() || *stop != '\0' || !std::isfinite(v) || !(v > 0) || v > (double)FLT_MAX) return std::nullopt;
  return std::make_pair(text.substr(0, at), v);
}
inline std::optional<PocketRow> parsePocket(const std::string& value) {
  auto parts = constraintDistance(constraintTrim(value));
  if (!parts) return std::nullopt;
  size_t colon = parts->first.find(':');
  if (colon == std::string::npos) return std::nullopt;
  std::string binder = constraintUpper(constraintTrim(parts->first.substr(0, colon)));
  if (binder.empty()) return std::nullopt;
  for (char c : binder) if (c < 'A' || c > 'Z') return std::nullopt;
  PocketRow row{binder, {}, parts->second};
  std::string rest = parts->first.substr(colon + 1);
  size_t s = 0, d;
  std::vector<std::string> pieces;
  while ((d = rest.find(',', s)) != std::string::npos) { pieces.push_back(rest.substr(s, d - s)); s = d + 1; }
  pieces.push_back(rest.substr(s));
  for (auto& piece : pieces) {
    std::string t = constraintTrim(piece);
    if (t.empty()) continue;
    auto e = constraintEnd(t);
    if (!e) return std::nullopt;
    row.contacts.push_back(*e);
  }
  if (row.contacts.empty()) return std::nullopt;
  return row;
}
inline std::optional<ContactRow> parseContact(const std::string& value) {
  auto parts = constraintDistance(constraintTrim(value));
  if (!parts) return std::nullopt;
  std::vector<std::string> sides;
  size_t s = 0, d;
  while ((d = parts->first.find('-', s)) != std::string::npos) { sides.push_back(parts->first.substr(s, d - s)); s = d + 1; }
  sides.push_back(parts->first.substr(s));
  if (sides.size() != 2) return std::nullopt;
  auto a = constraintEnd(sides[0]), b = constraintEnd(sides[1]);
  if (!a || !b) return std::nullopt;
  return ContactRow{*a, *b, parts->second};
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
  const int dense = batch.dense;
  const auto* maskData = batch.refMask.data();
  const int* asymData = batch.asymId.data();
  for (int i = 0; i < t.tokens; ++i) {
    const auto* row = maskData + (size_t)i * (size_t)dense;
    if (!everyAtom) {
      for (int slot = 0; slot < dense; ++slot) {
        if (row[slot] != 0) { t.asym[i] = asymData[i] - 1; break; }
      }
    } else {
      auto& slots = t.atomSlots[i];
      for (int slot = 0; slot < dense; ++slot) {
        if (row[slot] == 0) continue;
        if (t.asym[i] < 0) t.asym[i] = asymData[i] - 1;
        // (every real atom, as genuine Boltz-2's constraint features take a token's atom_idx .. atom_idx + atom_num)
        slots.push_back(i * dense + slot);
      }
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

inline uint64_t mix64(uint64_t x) noexcept {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

inline uint32_t canonFloatBits(float x) noexcept {
  if (x == 0.0f) return 0u;
  if (std::isnan(x)) return 0x7fc00000u;
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

inline uint64_t packTwoFloats(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return (uint64_t)u | ((uint64_t)u << 32);
}

// Stack-resident linear map for up to 16 distinct keys (zero heap allocations in typical
// constraint workloads), automatically promoting to a flat open-addressed power-of-2 hash
// table when > 16 distinct keys appear.
struct FlatKeyMap {
  static constexpr int kInlineCap = 16;
  uint64_t inlineKeys[kInlineCap];
  int inlineVals[kInlineCap];
  int inlineSize = 0;

  std::vector<uint64_t> tabKeys;
  std::vector<int> tabVals;
  std::vector<uint8_t> tabUsed;
  size_t mask = 0;
  size_t count = 0;

  void insertTable(uint64_t key, int val) {
    size_t s = (size_t)mix64(key) & mask;
    while (tabUsed[s]) s = (s + 1) & mask;
    tabUsed[s] = 1;
    tabKeys[s] = key;
    tabVals[s] = val;
    ++count;
  }

  void promote() {
    const size_t cap = 64;
    tabKeys.assign(cap, 0ULL);
    tabVals.assign(cap, 0);
    tabUsed.assign(cap, 0);
    mask = cap - 1;
    count = 0;
    for (int i = 0; i < inlineSize; ++i) insertTable(inlineKeys[i], inlineVals[i]);
  }

  void grow() {
    const size_t newCap = tabKeys.size() * 2;
    std::vector<uint64_t> ok = std::move(tabKeys);
    std::vector<int> ov = std::move(tabVals);
    std::vector<uint8_t> ou = std::move(tabUsed);
    tabKeys.assign(newCap, 0ULL);
    tabVals.assign(newCap, 0);
    tabUsed.assign(newCap, 0);
    mask = newCap - 1;
    count = 0;
    for (size_t i = 0; i < ok.size(); ++i) {
      if (ou[i]) insertTable(ok[i], ov[i]);
    }
  }

  int findOrInsert(uint64_t key, int newVal, bool& inserted) {
    if (tabUsed.empty()) {
      for (int i = 0; i < inlineSize; ++i) {
        if (inlineKeys[i] == key) { inserted = false; return inlineVals[i]; }
      }
      if (inlineSize < kInlineCap) {
        inlineKeys[inlineSize] = key;
        inlineVals[inlineSize] = newVal;
        ++inlineSize;
        inserted = true;
        return newVal;
      }
      promote();
    }
    if ((count + 1) * 2 >= tabUsed.size()) grow();
    size_t s = (size_t)mix64(key) & mask;
    while (tabUsed[s]) {
      if (tabKeys[s] == key) { inserted = false; return tabVals[s]; }
      s = (s + 1) & mask;
    }
    tabUsed[s] = 1;
    tabKeys[s] = key;
    tabVals[s] = newVal;
    ++count;
    inserted = true;
    return newVal;
  }
};

// CSR index grouping ConstraintTokens by asym id (preserving ascending token index order) with
// per-chain monotonicity flags for O(log L) residue lookup instead of O(T) scans per constraint.
struct TokenAsymIndex {
  int maxAsym = -1;
  bool useDense = false;
  std::vector<int> off;
  std::vector<int> tok;
  std::vector<uint8_t> mono;
  std::unordered_map<int, std::vector<int>> sparse;

  void build(const ConstraintTokens& t) {
    const int n = t.tokens;
    int mx = -1;
    for (int i = 0; i < n; ++i) {
      if (t.asym[i] > mx) mx = t.asym[i];
    }
    maxAsym = mx;
    if (mx < 0) return;
    if (mx <= std::max(n, 4096)) {
      useDense = true;
      off.assign((size_t)mx + 2, 0);
      for (int i = 0; i < n; ++i) {
        const int a = t.asym[i];
        if (a >= 0) ++off[(size_t)a + 1];
      }
      for (int a = 0; a <= mx; ++a) off[(size_t)a + 1] += off[(size_t)a];
      tok.resize((size_t)off[(size_t)mx + 1]);
      std::vector<int> cur(off.begin(), off.begin() + (size_t)mx + 1);
      for (int i = 0; i < n; ++i) {
        const int a = t.asym[i];
        if (a >= 0) tok[(size_t)cur[(size_t)a]++] = i;
      }
      mono.assign((size_t)mx + 1, 1);
      for (int a = 0; a <= mx; ++a) {
        const int beg = off[(size_t)a], end = off[(size_t)a + 1];
        for (int k = beg + 1; k < end; ++k) {
          if (t.residue[tok[(size_t)k]] < t.residue[tok[(size_t)k - 1]]) { mono[(size_t)a] = 0; break; }
        }
      }
    } else {
      useDense = false;
      for (int i = 0; i < n; ++i) {
        if (t.asym[i] >= 0) sparse[t.asym[i]].push_back(i);
      }
    }
  }

  void range(int asym, const int*& ptr, int& len, bool& isMono) const noexcept {
    if (asym < 0 || asym > maxAsym) { ptr = nullptr; len = 0; isMono = false; return; }
    if (useDense) {
      const int beg = off[(size_t)asym], end = off[(size_t)asym + 1];
      ptr = tok.data() + beg;
      len = end - beg;
      isMono = mono[(size_t)asym] != 0;
      return;
    }
    auto it = sparse.find(asym);
    if (it == sparse.end()) { ptr = nullptr; len = 0; isMono = false; return; }
    ptr = it->second.data();
    len = (int)it->second.size();
    isMono = false;
  }

  void collectMatching(const ConstraintTokens& t, int asym, int residue, bool ligand,
                       const std::string& atom, std::vector<int>& hit) const {
    hit.clear();
    const int* ptr = nullptr;
    int len = 0;
    bool isMono = false;
    range(asym, ptr, len, isMono);
    if (len == 0) return;
    if (isMono) {
      const int* lo = std::lower_bound(ptr, ptr + len, residue,
                                       [&](int idx, int val) { return t.residue[idx] < val; });
      for (const int* p = lo; p < ptr + len && t.residue[*p] == residue; ++p) {
        const int i = *p;
        if (!ligand || t.ligandAtom[i] == atom) hit.push_back(i);
      }
    } else {
      for (int k = 0; k < len; ++k) {
        const int i = ptr[k];
        if (t.residue[i] == residue && (!ligand || t.ligandAtom[i] == atom)) hit.push_back(i);
      }
    }
  }

  void resolveBoltz(const ConstraintTokens& t, const ResolvedEnd& end, const std::string& where,
                    std::vector<int>& hit) const {
    if (end.asym < 0) throw std::runtime_error(where + " " + describeEnd(end) + " names no token of the input");
    const bool ligand = end.asym >= t.polymerChains, hasAtom = end.hasAtom && !end.atom.empty();
    if (ligand && !hasAtom) throw std::runtime_error(where + " " + describeEnd(end) + ": a ligand token is named by its atom");
    if (!ligand && hasAtom)
      throw std::runtime_error(where + " " + describeEnd(end) + ": boltz2 conditions polymer residues, not atoms");
    collectMatching(t, end.asym, end.residue, ligand, end.atom, hit);
    if (hit.empty()) throw std::runtime_error(where + " " + describeEnd(end) + " names no token of the input");
    if (ligand && hit.size() > 1)
      throw std::runtime_error(where + " " + describeEnd(end) + ": ambiguous ligand atom matches multiple tokens");
  }

  void resolveBinder(int binder, const std::string& where, const int*& ptr, int& len) const {
    if (binder < 0) throw std::runtime_error(where + ": binder chain " + std::to_string(binder) + " has no token");
    bool isMono = false;
    range(binder, ptr, len, isMono);
    if (len == 0) throw std::runtime_error(where + ": binder chain " + std::to_string(binder) + " has no token");
  }
};

}  // namespace constraints_detail

// boltz2's contact_conditioning (classes) and contact_threshold, n x n
inline void boltz2ConstraintFeatures(const ConstraintTokens& t, const std::vector<Constraint>& cs,
                                     std::vector<int>& classes, std::vector<float>& threshold) {
  const int n = t.tokens;
  const size_t nn = (size_t)n * (size_t)n;
  if (cs.empty()) {
    classes.assign(nn, CC_UNSPECIFIED);
    threshold.assign(nn, 0.f);
    return;
  }
  constraints_detail::TokenAsymIndex index;
  index.build(t);
  struct ResolvedPocket { const int* binderPtr; int binderLen; std::vector<int> pockets; float d; };
  struct ResolvedContact { int i, j; float d; };
  std::vector<ResolvedPocket> pockets;
  std::vector<ResolvedContact> contacts;
  std::vector<int> hit;
  bool anySet = false;
  for (size_t k = 0; k < cs.size(); ++k) {
    if (cs[k].kind != Constraint::Pocket) continue;
    std::string where = "constraints[" + std::to_string(k) + "] pocket";
    const int* binderPtr = nullptr;
    int binderLen = 0;
    index.resolveBinder(cs[k].binder, where, binderPtr, binderLen);
    ResolvedPocket rp{binderPtr, binderLen, {}, (float)cs[k].maxDistance};
    rp.pockets.reserve(cs[k].contacts.size());
    for (const auto& end : cs[k].contacts) {
      index.resolveBoltz(t, end, where, hit);
      for (int p : hit) rp.pockets.push_back(p);
    }
    if (!rp.pockets.empty()) anySet = true;
    pockets.push_back(std::move(rp));
  }
  for (size_t k = 0; k < cs.size(); ++k) {
    if (cs[k].kind != Constraint::Contact) continue;
    index.resolveBoltz(t, cs[k].token1, "constraints[" + std::to_string(k) + "] token1", hit);
    const int i = hit[0];
    index.resolveBoltz(t, cs[k].token2, "constraints[" + std::to_string(k) + "] token2", hit);
    const int j = hit[0];
    contacts.push_back({i, j, (float)cs[k].maxDistance});
    anySet = true;
  }
  classes.assign(nn, anySet ? CC_UNSELECTED : CC_UNSPECIFIED);
  threshold.assign(nn, 0.f);
  if (!anySet) return;
  int* clsPtr = classes.data();
  float* thrPtr = threshold.data();
  for (const auto& rp : pockets) {
    for (int p : rp.pockets) {
      int* clsRowP = clsPtr + (size_t)p * (size_t)n;
      float* thrRowP = thrPtr + (size_t)p * (size_t)n;
      for (int bi = 0; bi < rp.binderLen; ++bi) {
        const int b = rp.binderPtr[bi];
        const size_t bp = (size_t)b * (size_t)n + (size_t)p;
        clsPtr[bp] = CC_BINDER_POCKET; thrPtr[bp] = rp.d;
        clsRowP[b] = CC_POCKET_BINDER; thrRowP[b] = rp.d;
      }
    }
  }
  for (const auto& rc : contacts) {
    const size_t ij = (size_t)rc.i * (size_t)n + (size_t)rc.j;
    const size_t ji = (size_t)rc.j * (size_t)n + (size_t)rc.i;
    clsPtr[ij] = CC_CONTACT; thrPtr[ij] = rc.d;
    clsPtr[ji] = CC_CONTACT; thrPtr[ji] = rc.d;
  }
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
  bool anyForce = false;
  for (const auto& c : cs) if (c.force) { anyForce = true; break; }
  if (!anyForce) return;
  constraints_detail::TokenAsymIndex index;
  index.build(t);
  std::vector<int> hit;
  std::vector<char> wanted;
  std::vector<int> binderAtoms;
  int unionIndex = 0;
  // one row's whole atom product, in one group, as Boltz's cartesian_prod emits it (token1's atoms outermost)
  auto appendProduct = [&](const std::vector<int>& lhs, const std::vector<int>& rhs, float d) {
    const size_t add = lhs.size() * rhs.size();
    const float grp = (float)unionIndex;
    const size_t oldN = threshold.size();
    pairs.reserve(pairs.size() + add * 2);
    threshold.resize(oldN + add, d);
    group.resize(oldN + add, grp);
    negation.resize(oldN + add, 1.f);
    for (int a : lhs) {
      const float fa = (float)a;
      for (int b : rhs) {
        pairs.push_back(fa);
        pairs.push_back((float)b);
      }
    }
    ++unionIndex;
  };
  for (size_t k = 0; k < cs.size(); ++k) {
    if (!cs[k].force) continue;
    const std::string where = "constraints[" + std::to_string(k) + "]";
    if (cs[k].kind == Constraint::Pocket) {
      // A POCKET IS GROUPED PER CONTACT TOKEN, NOT PER ROW, and its first end is the binder CHAIN, whose whole atom
      // range Boltz pairs against each contact token's atoms (featurizerv2.py: binder_chain's atom_idx .. atom_idx +
      // atom_num against the token's). Its loop walks every token and has no `break`, unlike the contact loop below,
      // so one contact row naming several tokens opens several groups - and the groups follow TOKEN order, not the
      // order the row lists its contacts in.
      const int* binderPtr = nullptr;
      int binderLen = 0;
      index.resolveBinder(cs[k].binder, where + " pocket", binderPtr, binderLen);
      binderAtoms.clear();
      size_t binderCount = 0;
      for (int bi = 0; bi < binderLen; ++bi) binderCount += t.atomSlots[binderPtr[bi]].size();
      binderAtoms.reserve(binderCount);
      for (int bi = 0; bi < binderLen; ++bi) {
        const auto& sl = t.atomSlots[binderPtr[bi]];
        binderAtoms.insert(binderAtoms.end(), sl.begin(), sl.end());
      }
      if (binderAtoms.empty()) throw std::runtime_error(where + ": a forced pocket's binder chain has no atom");
      wanted.assign((size_t)t.tokens, 0);
      int minP = t.tokens, maxP = -1;
      for (const auto& end : cs[k].contacts) {
        index.resolveBoltz(t, end, where + " pocket", hit);
        for (int p : hit) {
          wanted[(size_t)p] = 1;
          if (p < minP) minP = p;
          if (p > maxP) maxP = p;
        }
      }
      const float d = (float)cs[k].maxDistance;
      for (int p = minP; p <= maxP; ++p) {
        if (!wanted[(size_t)p]) continue;
        if (t.atomSlots[p].empty()) throw std::runtime_error(where + ": a forced pocket names a token with no atom");
        appendProduct(binderAtoms, t.atomSlots[p], d);
      }
      continue;
    }
    index.resolveBoltz(t, cs[k].token1, where + " token1", hit);
    const int i = hit[0];
    index.resolveBoltz(t, cs[k].token2, where + " token2", hit);
    const int j = hit[0];
    if (t.atomSlots[i].empty() || t.atomSlots[j].empty())
      throw std::runtime_error(where + ": a forced contact names a token with no atom");
    appendProduct(t.atomSlots[i], t.atomSlots[j], (float)cs[k].maxDistance);
  }
}
// boltz2's and protenix2's physical guidance, compiled out until it is scored.
#ifndef LF_PHYS_GUIDE
#define LF_PHYS_GUIDE 0
#endif


// chai-1's TokenDistanceRestraint and TokenPairPocketRestraint, n x n, -1 where none
inline void chai1ConstraintFeatures(const ConstraintTokens& t, const std::vector<Constraint>& cs,
                                    std::vector<float>& contact, std::vector<float>& pocket) {
  const int n = t.tokens;
  const size_t nn = (size_t)n * (size_t)n;
  if (cs.empty()) {
    contact.assign(nn, -1.f);
    pocket.assign(nn, -1.f);
    return;
  }
  static const struct ChaiLetterLut {
    uint8_t ok[256] = {};
    ChaiLetterLut() {
      for (const char* p = "ARNDCQEGHILKMFPSTWYVX"; *p; ++p) ok[(unsigned char)*p] = 1;
    }
  } kLetterLut;
  constraints_detail::TokenAsymIndex index;
  index.build(t);
  std::vector<int> hit;
  auto residue = [&](const ResolvedEnd& end, const std::string& where) {
    if (end.hasAtom && !end.atom.empty())
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 conditions residues, not atoms");
    if (end.asym < 0 || end.asym >= t.polymerChains || end.asym >= (int)t.chains.size() || (end.asym < (int)t.chainKinds.size() && t.chainKinds[end.asym] != "protein"))
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 restrains protein residues only (a ligand only as a binder)");
    const std::string& seq = t.chains[end.asym];
    if (end.residue < 1 || end.residue > (int)seq.size() || !kLetterLut.ok[(unsigned char)seq[end.residue - 1]])
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 restrains standard residues only");
    index.collectMatching(t, end.asym, end.residue, false, "", hit);
    if (hit.size() != 1)
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 wants a residue of exactly one token, found "
                               + std::to_string(hit.size()));
    return hit[0];
  };
  contact.assign(nn, -1.f);
  pocket.assign(nn, -1.f);
  float* cPtr = contact.data();
  float* pPtr = pocket.data();
  for (size_t k = 0; k < cs.size(); ++k) {
    std::string where = "constraints[" + std::to_string(k) + "]";
    if (cs[k].kind == Constraint::Contact) {
      const int i = residue(cs[k].token1, where + " token1"), j = residue(cs[k].token2, where + " token2");
      cPtr[(size_t)i * (size_t)n + (size_t)j] = (float)cs[k].maxDistance;
    } else {
      const int* binderPtr = nullptr;
      int binderLen = 0;
      index.resolveBinder(cs[k].binder, where + " pocket", binderPtr, binderLen);
      const float d = (float)cs[k].maxDistance;
      for (const auto& end : cs[k].contacts) {
        const int p = residue(end, where + " pocket");
        float* rowP = pPtr + (size_t)p * (size_t)n;
        for (int bi = 0; bi < binderLen; ++bi) rowP[binderPtr[bi]] = d;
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
    if (!(cs[k].maxDistance > 0))
      throw std::runtime_error("constraints[" + std::to_string(k) + "]: maxDistance must be a positive number of Angstrom");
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
  const size_t n = classes.size();
  out.index.resize(n);
  std::vector<std::pair<int, float>> rows;
  rows.reserve(16);
  constraints_detail::FlatKeyMap keyMap;
  int slot0 = -1, slot1 = -1;
  float fSlot0 = 0.f, fSlot1 = 0.f;
  const float* const clsPtr = classes.data();
  const float* const thrPtr = threshold.data();
  float* const idxPtr = out.index.data();

  auto processOne = [&](size_t q) {
    const int cls = (int)clsPtr[q];
    if (cls == CC_UNSELECTED) {
      if (slot1 < 0) { slot1 = (int)rows.size(); fSlot1 = (float)slot1; rows.push_back({CC_UNSELECTED, 0.f}); }
      if (slot1 != 0) idxPtr[q] = fSlot1;
      return;
    }
    if (cls == CC_UNSPECIFIED) {
      if (slot0 < 0) { slot0 = (int)rows.size(); fSlot0 = (float)slot0; rows.push_back({CC_UNSPECIFIED, 0.f}); }
      if (slot0 != 0) idxPtr[q] = fSlot0;
      return;
    }
    const float d = cls >= 2 ? thrPtr[q] : 0.f;
    const uint64_t key = ((uint64_t)(uint32_t)cls << 32) | (uint64_t)constraints_detail::canonFloatBits(d);
    bool ins = false;
    const int at = keyMap.findOrInsert(key, (int)rows.size(), ins);
    if (ins) rows.push_back({cls, d});
    if (at != 0) idxPtr[q] = (float)at;
  };

  const uint64_t kOnePair = constraints_detail::packTwoFloats(1.0f);
  const uint64_t kZeroPair = constraints_detail::packTwoFloats(0.0f);

  size_t p = 0;
  if (n > 0) {
    processOne(0);
    p = 1;
    // Fast zero-store path when row 0 is CC_UNSELECTED (1.f) or CC_UNSPECIFIED (0.f):
    // out.index is already value-initialized to 0.f, so matching 8-float chunks need zero stores.
    if (slot1 == 0 || slot0 == 0) {
      const uint64_t hotIn = (slot1 == 0) ? kOnePair : kZeroPair;
      for (; p + 8 <= n; p += 8) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, clsPtr + p, 8);
        std::memcpy(&w1, clsPtr + p + 2, 8);
        std::memcpy(&w2, clsPtr + p + 4, 8);
        std::memcpy(&w3, clsPtr + p + 6, 8);
        if (((w0 ^ hotIn) | (w1 ^ hotIn) | (w2 ^ hotIn) | (w3 ^ hotIn)) == 0ULL) continue;
        for (size_t q = p; q < p + 8; ++q) processOne(q);
      }
      for (; p < n; ++p) processOne(p);
    } else {
      uint64_t hotIn = kOnePair;
      uint64_t hotOut = 0ULL;
      bool hotReady = false;
      auto setHot = [&](uint64_t inBits, float fSlot) {
        hotIn = inBits;
        hotOut = constraints_detail::packTwoFloats(fSlot);
        hotReady = true;
      };
      while (p < n) {
        if (hotReady && p + 8 <= n) {
          uint64_t w0, w1, w2, w3;
          std::memcpy(&w0, clsPtr + p, 8);
          std::memcpy(&w1, clsPtr + p + 2, 8);
          std::memcpy(&w2, clsPtr + p + 4, 8);
          std::memcpy(&w3, clsPtr + p + 6, 8);
          if (((w0 ^ hotIn) | (w1 ^ hotIn) | (w2 ^ hotIn) | (w3 ^ hotIn)) == 0ULL) {
            std::memcpy(idxPtr + p, &hotOut, 8);
            std::memcpy(idxPtr + p + 2, &hotOut, 8);
            std::memcpy(idxPtr + p + 4, &hotOut, 8);
            std::memcpy(idxPtr + p + 6, &hotOut, 8);
            p += 8;
            continue;
          }
          for (size_t q = p; q < p + 8; ++q) processOne(q);
          if (w0 == w1 && w1 == w2 && w2 == w3) {
            if (w0 == kOnePair && slot1 >= 0) setHot(kOnePair, fSlot1);
            else if (w0 == kZeroPair && slot0 >= 0) setHot(kZeroPair, fSlot0);
          }
          p += 8;
          continue;
        }
        processOne(p);
        if (!hotReady) {
          if (slot1 >= 0) setHot(kOnePair, fSlot1);
          else if (slot0 >= 0) setHot(kZeroPair, fSlot0);
        }
        ++p;
      }
    }
  }

  out.entries = (int)rows.size();
  out.table.assign((size_t)rows.size() * (size_t)C, 0.f);
  std::vector<double> acc;
  std::vector<double> fourier;
  bool haveFourier = false;
  double cachedTn = 0.0;
  for (size_t r = 0; r < rows.size(); ++r) {
    auto [cls, d] = rows[r];
    float* o = out.table.data() + r * (size_t)C;
    if (cls < 0) continue;
    if (cls == CC_UNSPECIFIED) { if (C > 0) std::memcpy(o, unspecified, (size_t)C * sizeof(float)); continue; }
    if (cls == CC_UNSELECTED) { if (C > 0) std::memcpy(o, unselected, (size_t)C * sizeof(float)); continue; }
    if (cls < 2 || cls > 4)
      throw std::runtime_error("boltz2ContactTable: unexpected contact class " + std::to_string(cls));
    if (C <= 0) continue;
    const double tn = ((double)d - 4) / 16;
    if ((int)acc.size() < C) { acc.resize((size_t)C); fourier.resize((size_t)C); }
    // Cache Fourier cosines across same-distance rows (e.g., CC_POCKET_BINDER & CC_BINDER_POCKET share d).
    if (!(haveFourier && tn == cachedTn && std::signbit(tn) == std::signbit(cachedTn))) {
      for (int k = 0; k < C; ++k) fourier[(size_t)k] = std::cos(2 * M_PI * (tn * fourierW[k] + fourierB[k]));
      cachedTn = tn;
      haveFourier = std::isfinite(tn);
    }
    double* a = acc.data();
    for (int c = 0; c < C; ++c) a[c] = (double)encoderB[c];
    {
      const float* wRow = encoderW + (size_t)(cls - 2) * (size_t)C;
      for (int c = 0; c < C; ++c) a[c] += 1.0 * (double)wRow[c];
    }
    if (tn != 0.0) {
      const float* wRow = encoderW + (size_t)3 * (size_t)C;
      for (int c = 0; c < C; ++c) a[c] += tn * (double)wRow[c];
    }
    for (int k = 0; k < C; ++k) {
      const double xk = fourier[(size_t)k];
      if (xk != 0.0) {
        const float* wRow = encoderW + (size_t)(4 + k) * (size_t)C;
        for (int c = 0; c < C; ++c) a[c] += xk * (double)wRow[c];
      }
    }
    for (int c = 0; c < C; ++c) o[c] = (float)a[c];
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
      double x = std::min(std::pow((lo + k * sigma - d) / sigma, 2.0), 16.0);
      f[k] = x == 16 ? 0 : std::exp(-x);
    }
    f[6] = -1;
  };
  const size_t n = contact.size();
  out.index.resize(n);
  std::vector<std::pair<float, float>> rows{{-1.f, -1.f}};
  rows.reserve(16);
  constraints_detail::FlatKeyMap keyMap;
  const float* const cPtr = contact.data();
  const float* const pPtr = pocket.data();
  float* const idxPtr = out.index.data();
  auto processOne = [&](size_t q) {
    const float cv = cPtr[q], pv = pPtr[q];
    if (cv == -1.f && pv == -1.f) return;
    const uint64_t key = ((uint64_t)constraints_detail::canonFloatBits(cv) << 32) |
                         (uint64_t)constraints_detail::canonFloatBits(pv);
    bool ins = false;
    const int at = keyMap.findOrInsert(key, (int)rows.size(), ins);
    if (ins) rows.push_back({cv, pv});
    idxPtr[q] = (float)at;
  };
  const uint64_t kNegOnePair = constraints_detail::packTwoFloats(-1.0f);
  size_t p = 0;
  for (; p + 8 <= n; p += 8) {
    uint64_t c0, c1, c2, c3, pk0, pk1, pk2, pk3;
    std::memcpy(&c0, cPtr + p, 8);
    std::memcpy(&c1, cPtr + p + 2, 8);
    std::memcpy(&c2, cPtr + p + 4, 8);
    std::memcpy(&c3, cPtr + p + 6, 8);
    std::memcpy(&pk0, pPtr + p, 8);
    std::memcpy(&pk1, pPtr + p + 2, 8);
    std::memcpy(&pk2, pPtr + p + 4, 8);
    std::memcpy(&pk3, pPtr + p + 6, 8);
    const uint64_t diff = (c0 ^ kNegOnePair) | (c1 ^ kNegOnePair) | (c2 ^ kNegOnePair) | (c3 ^ kNegOnePair) |
                          (pk0 ^ kNegOnePair) | (pk1 ^ kNegOnePair) | (pk2 ^ kNegOnePair) | (pk3 ^ kNegOnePair);
    if (diff == 0ULL) continue;
    for (size_t q = p; q < p + 8; ++q) processOne(q);
  }
  for (; p < n; ++p) processOne(p);

  out.entries = (int)rows.size();
  out.table.assign((size_t)rows.size() * (size_t)C, 0.f);
  std::vector<double> acc;
  if (rows.size() > 1 && C > 0) acc.resize((size_t)C);
  for (size_t r = 1; r < rows.size(); ++r) {
    double f[14];
    rbf(rows[r].first, 6, 30, f);
    rbf(rows[r].second, 6, 20, f + 7);
    if (C <= 0) continue;
    double* a = acc.data();
    std::fill(a, a + C, 0.0);
    for (int k = 0; k < 14; ++k) {
      const double fk = f[k];
      const float* wRow = weights + (size_t)k * (size_t)C;
      for (int c = 0; c < C; ++c) a[c] += fk * (double)wRow[c];
    }
    float* o = out.table.data() + r * (size_t)C;
    for (int c = 0; c < C; ++c) o[c] = (float)a[c];
  }
  return out;
}

}  // namespace lf
