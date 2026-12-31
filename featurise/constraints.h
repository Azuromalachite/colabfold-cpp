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
#include <map>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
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
inline bool constraintDistanceOk(double d) { return std::isfinite(d) && d > 0.0 && d <= MAX_CONSTRAINT_DISTANCE && (float)d > 0.f; }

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
  if (tail.empty() || *stop != '\0' || !constraintDistanceOk(v)) return std::nullopt;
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
  if (batch.tokens < 0 || batch.dense < 0)
    throw std::runtime_error("constraintTokens: negative token or dense slot count");
  ConstraintTokens t;
  t.tokens = batch.tokens; t.polymerChains = (int)batch.chains.size();
  t.chains = batch.chains; t.chainKinds = batch.chainKinds; t.residue = batch.residueIndex;
  const size_t nTok = (size_t)t.tokens;
  const size_t uDense = (size_t)batch.dense;
  if (batch.asymId.size() < nTok || batch.residueIndex.size() < nTok)
    throw std::runtime_error("constraintTokens: token metadata shorter than tokens");
  if (nTok > 0 && uDense > 0 && nTok > batch.refMask.size() / uDense)
    throw std::runtime_error("constraintTokens: refMask shorter than tokens * dense");
  if (everyAtom && nTok > 0 && uDense > 0 && nTok > (size_t)INT_MAX / uDense)
    throw std::runtime_error("constraintTokens: dense atom slot index overflow");
  t.asym.assign(nTok, -1);
  if (everyAtom) t.atomSlots.assign(nTok, {});       // (for a forced contact alone)
  for (int i = 0; i < t.tokens; ++i) {
    const size_t base = (size_t)i * uDense;
    for (int slot = 0; slot < batch.dense; ++slot) {
      if (batch.refMask[base + (size_t)slot] == 0) continue;
      if (t.asym[i] < 0) t.asym[i] = batch.asymId[i] > 0 ? batch.asymId[i] - 1 : -1;
      if (!everyAtom) break;
      // (every real atom, as genuine Boltz-2's constraint features take a token's atom_idx .. atom_idx + atom_num)
      t.atomSlots[i].push_back((int)(base + (size_t)slot));
    }
  }
  // Decoding the four model characters can collapse distinct CCD atom IDs.
  t.ligandAtom.resize(nTok);
  for (const auto& span : batch.ligandSpans) {
    if (span.from < 0 || (size_t)span.from > nTok || span.atomNames.size() > nTok - (size_t)span.from)
      throw std::runtime_error("constraintTokens: ligandSpan atomNames exceed token range");
    std::copy(span.atomNames.begin(), span.atomNames.end(), t.ligandAtom.begin() + span.from);
  }
  return t;
}
inline std::string describeEnd(const ResolvedEnd& e) {
  return "[" + std::to_string(e.asym) + ", " + std::to_string(e.residue) + (e.hasAtom ? ", " + e.atom : "") + "]";
}
inline void validateConstraintTokens(const ConstraintTokens& t, bool needLigandAtom, const char* where) {
  if (t.tokens < 0)
    throw std::runtime_error(std::string(where) + ": invalid token count");
  const size_t nTok = (size_t)t.tokens;
  if (t.asym.size() < nTok || t.residue.size() < nTok)
    throw std::runtime_error(std::string(where) + ": token metadata shorter than tokens");
  if (needLigandAtom && t.ligandAtom.size() < nTok)
    throw std::runtime_error(std::string(where) + ": ligandAtom metadata shorter than tokens");
}
inline std::vector<int> boltzTokens(const ConstraintTokens& t, const ResolvedEnd& end, const std::string& where) {
  const bool ligand = end.asym >= t.polymerChains;
  validateConstraintTokens(t, ligand, "boltzTokens");
  if (end.asym < 0) throw std::runtime_error(where + " " + describeEnd(end) + " names no token of the input");
  const bool hasAtom = end.hasAtom && !end.atom.empty();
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
  validateConstraintTokens(t, false, "binderTokens");
  if (binder < 0) throw std::runtime_error(where + ": binder chain " + std::to_string(binder) + " has no token");
  std::vector<int> out;
  for (int i = 0; i < t.tokens; ++i) if (t.asym[i] == binder) out.push_back(i);
  if (out.empty()) throw std::runtime_error(where + ": binder chain " + std::to_string(binder) + " has no token");
  return out;
}
// boltz2's contact_conditioning (classes) and contact_threshold, n x n
inline void boltz2ConstraintFeatures(const ConstraintTokens& t, const std::vector<Constraint>& cs,
                                     std::vector<int>& classes, std::vector<float>& threshold) {
  validateConstraintTokens(t, false, "boltz2ConstraintFeatures");
  int n = t.tokens;
  if (n > 0 && (size_t)n > std::vector<int>().max_size() / (size_t)n)
    throw std::runtime_error("boltz2ConstraintFeatures: invalid token count");
  classes.assign((size_t)n * n, CC_UNSELECTED);
  threshold.assign((size_t)n * n, 0.f);
  auto set = [&](int i, int j, int c, double d) {
    if (!std::isfinite(d) || !(d > 0) || d > (double)FLT_MAX)
      throw std::runtime_error("constraint maxDistance must be a finite positive float");
    const float fd = (float)d;
    if (!std::isfinite(fd) || !(fd > 0.f))
      throw std::runtime_error("constraint maxDistance must be a finite positive float");
    classes[(size_t)i * n + j] = c;
    threshold[(size_t)i * n + j] = fd;
  };
  for (size_t k = 0; k < cs.size(); ++k) {
    if (cs[k].kind != Constraint::Pocket) continue;
    std::string where = "constraints[" + std::to_string(k) + "] pocket";
    if (!constraintDistanceOk(cs[k].maxDistance))
      throw std::runtime_error("constraint maxDistance must be a finite positive float");
    auto binder = binderTokens(t, cs[k].binder, where);
    for (auto& end : cs[k].contacts)
      for (int p : boltzTokens(t, end, where))
        for (int b : binder) { set(b, p, CC_BINDER_POCKET, cs[k].maxDistance); set(p, b, CC_POCKET_BINDER, cs[k].maxDistance); }
  }
  for (size_t k = 0; k < cs.size(); ++k) {
    if (cs[k].kind != Constraint::Contact) continue;
    if (!constraintDistanceOk(cs[k].maxDistance))
      throw std::runtime_error("constraint maxDistance must be a finite positive float");
    int i = boltzTokens(t, cs[k].token1, "constraints[" + std::to_string(k) + "] token1")[0];
    int j = boltzTokens(t, cs[k].token2, "constraints[" + std::to_string(k) + "] token2")[0];
    set(i, j, CC_CONTACT, cs[k].maxDistance); set(j, i, CC_CONTACT, cs[k].maxDistance);
  }
  bool all = true;
  for (int c : classes) if (c != CC_UNSELECTED) { all = false; break; }
  if (all) std::fill(classes.begin(), classes.end(), CC_UNSPECIFIED);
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
  int unionIndex = 0;
  // one row's whole atom product, in one group, as Boltz's cartesian_prod emits it (token1's atoms outermost)
  auto emitProduct = [&](const std::vector<int>& as, const std::vector<int>& bs, double d) {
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
    if (t.tokens < 0 || t.atomSlots.size() < (size_t)t.tokens)
      throw std::runtime_error(where + ": forced constraints require constraintTokens(batch, everyAtom=true)");
    if (!constraintDistanceOk(cs[k].maxDistance))
      throw std::runtime_error(where + ": maxDistance must be a finite positive number of Angstrom a float32 holds");
    if (cs[k].kind == Constraint::Pocket) {
      // A POCKET IS GROUPED PER CONTACT TOKEN, NOT PER ROW, and its first end is the binder CHAIN, whose whole atom
      // range Boltz pairs against each contact token's atoms (featurizerv2.py: binder_chain's atom_idx .. atom_idx +
      // atom_num against the token's). Its loop walks every token and has no `break`, unlike the contact loop below,
      // so one contact row naming several tokens opens several groups - and the groups follow TOKEN order, not the
      // order the row lists its contacts in.
      const std::vector<int> binder = binderTokens(t, cs[k].binder, where + " pocket");
      std::vector<int> binderAtoms;
      for (int b : binder) binderAtoms.insert(binderAtoms.end(), t.atomSlots[b].begin(), t.atomSlots[b].end());
      if (binderAtoms.empty()) throw std::runtime_error(where + ": a forced pocket's binder chain has no atom");
      std::vector<char> wanted((size_t)t.tokens, 0);
      for (const auto& end : cs[k].contacts)
        for (int p : boltzTokens(t, end, where + " pocket")) wanted[(size_t)p] = 1;
      for (int p = 0; p < t.tokens; ++p) {
        if (!wanted[(size_t)p]) continue;
        if (t.atomSlots[p].empty()) throw std::runtime_error(where + ": a forced pocket names a token with no atom");
        emitProduct(binderAtoms, t.atomSlots[p], cs[k].maxDistance);
      }
      continue;
    }
    const int i = boltzTokens(t, cs[k].token1, where + " token1")[0];
    const int j = boltzTokens(t, cs[k].token2, where + " token2")[0];
    if (t.atomSlots[i].empty() || t.atomSlots[j].empty())
      throw std::runtime_error(where + ": a forced contact names a token with no atom");
    emitProduct(t.atomSlots[i], t.atomSlots[j], cs[k].maxDistance);
  }
}
// boltz2's and protenix2's physical guidance: built in, and on only for a job that asks (--physical-guidance).
#ifndef LF_PHYS_GUIDE
#define LF_PHYS_GUIDE 1
#endif


// chai-1's TokenDistanceRestraint and TokenPairPocketRestraint, n x n, -1 where none
inline void chai1ConstraintFeatures(const ConstraintTokens& t, const std::vector<Constraint>& cs,
                                    std::vector<float>& contact, std::vector<float>& pocket) {
  validateConstraintTokens(t, false, "chai1ConstraintFeatures");
  int n = t.tokens;
  if (n > 0 && (size_t)n > std::vector<float>().max_size() / (size_t)n)
    throw std::runtime_error("chai1ConstraintFeatures: invalid token count");
  static const std::string letters = "ARNDCQEGHILKMFPSTWYVX";
  auto residue = [&](const ResolvedEnd& end, const std::string& where) {
    if (end.hasAtom && !end.atom.empty())
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 conditions residues, not atoms");
    if (end.asym < 0 || end.asym >= t.polymerChains || end.asym >= (int)t.chains.size() || (end.asym < (int)t.chainKinds.size() && t.chainKinds[end.asym] != "protein"))
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 restrains protein residues only (a ligand only as a binder)");
    const std::string& seq = t.chains[end.asym];
    if (end.residue < 1 || end.residue > (int)seq.size() || letters.find(seq[end.residue - 1]) == std::string::npos)
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 restrains standard residues only");
    std::vector<int> hit;
    for (int i = 0; i < n; ++i) if (t.asym[i] == end.asym && t.residue[i] == end.residue) hit.push_back(i);
    if (hit.size() != 1)
      throw std::runtime_error(where + " " + describeEnd(end) + ": chai1 wants a residue of exactly one token, found "
                               + std::to_string(hit.size()));
    return hit[0];
  };
  contact.assign((size_t)n * n, -1.f);
  pocket.assign((size_t)n * n, -1.f);
  for (size_t k = 0; k < cs.size(); ++k) {
    std::string where = "constraints[" + std::to_string(k) + "]";
    if (!constraintDistanceOk(cs[k].maxDistance))
      throw std::runtime_error(where + ": maxDistance must be a finite positive number of Angstrom a float32 holds");
    if (cs[k].kind == Constraint::Contact) {
      int i = residue(cs[k].token1, where + " token1"), j = residue(cs[k].token2, where + " token2");
      contact[(size_t)i * n + j] = (float)cs[k].maxDistance;
    } else {
      auto binder = binderTokens(t, cs[k].binder, where + " pocket");
      for (auto& end : cs[k].contacts) {
        int p = residue(end, where + " pocket");
        for (int b : binder) pocket[(size_t)p * n + b] = (float)cs[k].maxDistance;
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
// Strict weak ordering for float table keys: -0.0f == +0.0f, -Inf < finite < +Inf < NaN (all NaNs equivalent).
// Prevents std::map strict-weak-ordering UB and silent aliasing of NaN keys to existing finite rows.
inline int floatTableKeyCmp(float a, float b) {
  const bool na = std::isnan(a), nb = std::isnan(b);
  if (na || nb) return na == nb ? 0 : (na ? 1 : -1);
  return a < b ? -1 : (b < a ? 1 : 0);
}
struct Boltz2ContactKeyLess {
  bool operator()(const std::pair<int, float>& a, const std::pair<int, float>& b) const {
    return a.first != b.first ? a.first < b.first : floatTableKeyCmp(a.second, b.second) < 0;
  }
};
// boltz2: the WHOLE contact term per (class, distance) - it replaces the unspecified constant. Weights row-major:
// fourier (1, C) and (C), encoder (3 + 1 + C, C) [in][out] and (C), the two constants (C).
inline ContactTable boltz2ContactTable(const std::vector<float>& classes, const std::vector<float>& threshold,
                                       const float* fourierW, const float* fourierB, const float* encoderW,
                                       const float* encoderB, const float* unspecified, const float* unselected, int C) {
  if (C < 0) throw std::runtime_error("boltz2ContactTable: negative channel count");
  ContactTable out;
  std::map<std::pair<int, float>, int, Boltz2ContactKeyLess> keys;
  std::vector<std::pair<int, float>> rows;
  const size_t n = classes.size();
  out.index.resize(n);
  const float* clsData = classes.data();
  float* idxData = out.index.data();
  int last = -1;  // Keep a row index across vector growth.
  int hot[2] = {-1, -1};  // cached row slots for CC_UNSPECIFIED (0) and CC_UNSELECTED (1)
  float hotZero = -1.f;   // value mapped to row 0 (no lookup and no write needed)
  for (size_t p = 0; p < n; ++p) {
    if (hotZero >= 0.f) {
      while (p < n && clsData[p] == hotZero) ++p;
      if (p == n) break;
    }
    const float rawCls = clsData[p];
    if (!std::isfinite(rawCls) || rawCls < -2147483648.0f || rawCls >= 2147483648.0f)
      throw std::runtime_error("boltz2ContactTable: contact class outside representable int range");
    const int cls = (int)rawCls;
    int at;
    if (cls == CC_UNSPECIFIED || cls == CC_UNSELECTED) {
      at = hot[cls];
      if (at < 0) {
        at = hot[cls] = (int)rows.size();
        rows.push_back({cls, 0.f});
        if (at == 0) hotZero = (float)cls;
      }
    } else {
      if (cls >= 2 && p >= threshold.size())
        throw std::runtime_error("boltz2ContactTable: threshold length shorter than classes");
      auto key = std::make_pair(cls, cls >= 2 ? threshold[p] : 0.f);
      if (last >= 0 && rows[last].first == cls && floatTableKeyCmp(rows[last].second, key.second) == 0) {
        at = last;
      } else {
        auto [it, ins] = keys.try_emplace(key, (int)rows.size());
        if (ins) rows.push_back(key);
        at = last = it->second;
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
struct Chai1RestraintKeyLess {
  bool operator()(const std::pair<float, float>& a, const std::pair<float, float>& b) const {
    const int c0 = floatTableKeyCmp(a.first, b.first);
    return c0 != 0 ? c0 < 0 : floatTableKeyCmp(a.second, b.second) < 0;
  }
};
// chai-1: the restraint columns minus their no-restraint value, through chai1_restraint_trunk (14, C); row 0 zero
inline ContactTable chai1RestraintTable(const std::vector<float>& contact, const std::vector<float>& pocket,
                                        const float* weights, int C) {
  if (C < 0) throw std::runtime_error("chai1RestraintTable: negative channel count");
  if (pocket.size() != contact.size())
    throw std::runtime_error("chai1RestraintTable: contact and pocket length mismatch");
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
  std::map<std::pair<float, float>, int, Chai1RestraintKeyLess> keys;
  std::vector<std::pair<float, float>> rows{{-1.f, -1.f}};
  int last = 0;
  const size_t n = contact.size();
  out.index.resize(n);
  const float *cData = contact.data(), *pData = pocket.data();
  float* idxData = out.index.data();
  for (size_t p = 0; p < n; ++p) {
    while (p < n && cData[p] == -1.f && pData[p] == -1.f) ++p;  // row 0; out.index is already zero-initialized
    if (p == n) break;
    auto key = std::make_pair(cData[p], pData[p]);
    if (floatTableKeyCmp(rows[last].first, key.first) || floatTableKeyCmp(rows[last].second, key.second)) {
      auto [it, ins] = keys.try_emplace(key, (int)rows.size());
      if (ins) rows.push_back(key);
      last = it->second;
    }
    idxData[p] = (float)last;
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
