// Helico's contact map (`--contacts=<file>`): a three-state token x token matrix - 0 UNKNOWN, 1 NO CONTACT, 2 CONTACT -
// that the port adds into z_init through Helico's contact table (contact_conditioning/weights). As Helico's own
// inference.py contacts_from_pairs builds it:
//   - an unlisted pair is UNKNOWN, never ABSENT: a top-k list cannot tell "not a contact" from "did not make the cut",
//     and the model was trained on that semantics
//   - a pair closer than 6 in sequence within one chain is DROPPED: pyconfind filters those out of the truth, so the
//     model never saw one asserted
//   - a pair is symmetric, (i, j) and (j, i) the same state
// The file is either
//   - cf-mfold's contacts.json (MarinFold's record: "pairs" ranked, 1-based, highest first), of which the first
//     --contacts-top=<N> pairs are taken as CONTACT - by default L, the polymer residues (the top-L list Helico's
//     benchmark conditions on; the whole ranked list would assert every pair), or
//   - text, a pair a line: `i j` on the first chain, or `A:i B:j` across chains (A the first polymer chain, B the
//     second, ...), optionally followed by `present`/`absent` (or 2/1; default present). Every line is taken unless
//     --contacts-top cuts it. `#` starts a comment.
// Residues are numbered 1.. within their chain. A residue the model atomises (a modified one) takes its first token.
#pragma once
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <fstream>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "featurise.h"
#include "json.h"

namespace lf {

constexpr int HELICO_MIN_SEPARATION = 6;   // helico.contacts.MIN_SEQ_SEPARATION

struct ContactPair { int chainA, resA, chainB, resB, state; };

// The annotated boundary names real chain IDs, independently of the raw file's
// A/B polymer ordinals. Source sequence positions survive crops and renumbering;
// they are neither author labels nor the model's topology-aware residue numbers.
struct HelicoContacts {
  std::vector<ContactPair> pairs;
  std::vector<std::vector<int>> sequencePositions;
};

inline std::optional<HelicoContacts> helicoContactsFromJob(const Json& job, const std::string& family) {
  const Json* control = job.get("helicoContacts");
  if (!control) return std::nullopt;     // absent != an explicitly empty map
  if (family != "helico") throw std::runtime_error("helicoContacts is only supported by helico");
  auto positive = [](const Json& value) {
    if (!value.isNumber() || !std::isfinite(value.n) || value.n != std::floor(value.n) ||
        value.n < 1 || value.n > std::numeric_limits<int>::max())
      throw std::runtime_error("helicoContacts positions must be positive integers");
    return (int)value.n;
  };
  if (!control->isObject()) throw std::runtime_error("helicoContacts requires objects");
  const Json* pairs = nullptr;
  const Json* positions = nullptr;
  for (const auto& [key, item] : control->o) {
    if (key == "pairs") { if (!pairs) pairs = &item; }
    else if (key == "sequencePositions") { if (!positions) positions = &item; }
    else throw std::runtime_error("helicoContacts: unsupported field " + key);
  }
  if (!pairs || !pairs->isArray()) throw std::runtime_error("helicoContacts.pairs must be a list");
  if (positions && !positions->isObject()) throw std::runtime_error("helicoContacts.sequencePositions must map chain IDs to positions");
  const Json* sequences = job.get("sequences");
  if (!sequences || !sequences->isArray()) throw std::runtime_error("helicoContacts requires explicit job sequences");
  HelicoContacts out;
  std::unordered_map<std::string_view, int> chains;
  chains.reserve(sequences->a.size() * 2 + 1);
  for (const auto& entry : sequences->a) {
    if (!entry.isObject() || entry.o.size() != 1) throw std::runtime_error("helicoContacts requires one chain kind per entry");
    const auto& [kind, body] = entry.o.front();
    if (kind == "ligand") continue;
    if (kind != "protein" && kind != "rna" && kind != "dna") throw std::runtime_error("helicoContacts requires a supported polymer kind");
    const auto* ids = body.get("id"), *sequence = body.get("sequence");
    if (!ids || !sequence || !sequence->isString()) throw std::runtime_error("helicoContacts requires explicit polymer IDs and sequences");
    const size_t residueCount = cleanSequence(sequence->s).size();  // same positions as expandEntities
    const bool isArr = ids->isArray();
    const size_t nCopies = isArr ? ids->a.size() : 1u;
    for (size_t ci = 0; ci < nCopies; ++ci) {
      const Json& id = isArr ? ids->a[ci] : *ids;
      if (!id.isString() || id.s.empty() || !chains.emplace(id.s, (int)chains.size()).second)
        throw std::runtime_error("helicoContacts requires unique polymer chain IDs");
      std::vector<int> source;
      source.reserve(residueCount);
      const auto* values = positions ? positions->get(id.s) : nullptr;
      if (values) {
        if (!values->isArray() || values->a.size() != residueCount)
          throw std::runtime_error("helicoContacts.sequencePositions length differs from chain " + id.s);
        for (const auto& value : values->a) {
          int n = positive(value);
          if (!source.empty() && n <= source.back()) throw std::runtime_error("helicoContacts.sequencePositions must be strictly increasing");
          source.push_back(n);
        }
      } else {
        for (size_t i = 0; i < residueCount; ++i) source.push_back((int)i + 1);
      }
      out.sequencePositions.push_back(std::move(source));
    }
  }
  if (positions) for (const auto& [id, values] : positions->o)
    if (!chains.count(id)) throw std::runtime_error("helicoContacts.sequencePositions names absent polymer chain " + id);
  auto endpoint = [&](const Json* value) {
    if (!value || !value->isArray() || value->a.size() != 2 || !value->a[0].isString())
      throw std::runtime_error("helicoContacts endpoints must be [chain, position]");
    auto found = chains.find(value->a[0].s);
    if (found == chains.end()) throw std::runtime_error("helicoContacts endpoint names absent polymer chain " + value->a[0].s);
    int chain = found->second, residue = positive(value->a[1]);
    if ((size_t)residue > out.sequencePositions[(size_t)chain].size()) throw std::runtime_error("helicoContacts endpoint is outside its chain");
    return std::make_pair(chain, residue);
  };
  struct PairKey {
    int c0, r0, c1, r1;
    bool operator==(const PairKey& o) const noexcept {
      return c0 == o.c0 && r0 == o.r0 && c1 == o.c1 && r1 == o.r1;
    }
  };
  struct PairKeyHash {
    size_t operator()(const PairKey& k) const noexcept {
      const uint64_t a = ((uint64_t)(uint32_t)k.c0 << 32) | (uint32_t)k.r0;
      const uint64_t b = ((uint64_t)(uint32_t)k.c1 << 32) | (uint32_t)k.r1;
      uint64_t h = a ^ (b * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL);
      h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
      h ^= h >> 27; h *= 0x94d049bb133111ebULL;
      h ^= h >> 31;
      return (size_t)h;
    }
  };
  std::unordered_map<PairKey, int, PairKeyHash> seen;
  seen.reserve(pairs->a.size() * 2 + 1);
  out.pairs.reserve(pairs->a.size());
  for (const auto& pair : pairs->a) {
    if (!pair.isObject()) throw std::runtime_error("helicoContacts requires objects");
    const Json *r1 = nullptr, *r2 = nullptr, *state = nullptr;
    for (const auto& [key, item] : pair.o) {
      if (key == "residue1") { if (!r1) r1 = &item; }
      else if (key == "residue2") { if (!r2) r2 = &item; }
      else if (key == "state") { if (!state) state = &item; }
      else throw std::runtime_error("helicoContacts: unsupported field " + key);
    }
    auto a = endpoint(r1), b = endpoint(r2);
    if (!state || !state->isString() || (state->s != "present" && state->s != "absent"))
      throw std::runtime_error("helicoContacts state must be present or absent");
    int value = state->s == "present" ? 2 : 1;
    const auto lo = std::min(a, b);
    const auto hi = std::max(a, b);
    auto [previous, added] = seen.emplace(PairKey{lo.first, lo.second, hi.first, hi.second}, value);
    if (!added && previous->second != value) throw std::runtime_error("helicoContacts has contradictory states for a residue pair");
    if (added) out.pairs.push_back({a.first, a.second, b.first, b.second, value});
  }
  return out;
}

inline std::vector<ContactPair> readContactFile(const std::string& path, const std::string& text) {
  std::vector<ContactPair> out;
  size_t first = text.find_first_not_of(" \t\r\n");
  if (first != std::string::npos && text[first] == '{') {
    Json doc = parseJson(text);
    const Json* pairs = doc.get("pairs");
    if (!pairs || !pairs->isArray()) throw std::runtime_error(path + ": a JSON contact file wants a \"pairs\" list (cf-mfold's contacts.json)");
    out.reserve(pairs->a.size());
    for (const Json& p : pairs->a) {
      if (!p.isArray() || p.a.size() < 2 || !p.a[0].isNumber() || !p.a[1].isNumber())
        throw std::runtime_error(path + ": every entry of \"pairs\" is [i, j]");
      const double a = p.a[0].n, b = p.a[1].n;
      if (!jsIsInteger(a) || !jsIsInteger(b) || a < 1 || a > INT_MAX || b < 1 || b > INT_MAX)
        throw std::runtime_error(path + ": \"pairs\" indices must be positive 32-bit integers");
      out.push_back({0, (int)a, 0, (int)b, 2});
    }
    return out;
  }
  auto isWs = [](unsigned char c) noexcept -> bool {
    return c == ' ' || (unsigned)(c - '\t') < 5u || (c >= 0x80u && std::isspace(c));
  };
  const char* const data = text.data();
  const size_t total = text.size();
  out.reserve(total / 16 + 16);
  size_t at = 0;
  int lineNo = 0;
  auto parseResidue = [&](std::string_view field, int& chain, int& res) {
    const size_t colon = field.find(':');
    std::string_view num = field;
    chain = 0;
    if (colon != std::string_view::npos) {
      const std::string_view id = field.substr(0, colon);
      if (id.size() != 1 || id[0] < 'A' || id[0] > 'Z')
        throw std::runtime_error(path + ":" + std::to_string(lineNo) +
            ": a chain is one letter A.. (the polymer chains in order), not " + std::string(id));
      chain = id[0] - 'A';
      num = field.substr(colon + 1);
    }
    size_t idx = (!num.empty() && num[0] == '+') ? 1u : 0u;
    if (idx >= num.size())
      throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": not a residue number: " + std::string(field));
    uint64_t v = 0;
    for (; idx < num.size(); ++idx) {
      const unsigned d = (unsigned)(unsigned char)num[idx] - (unsigned)'0';
      if (d > 9u || v > (uint64_t)INT_MAX)
        throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": not a residue number: " + std::string(field));
      v = v * 10u + d;
    }
    if (v < 1u || v > (uint64_t)INT_MAX)
      throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": not a residue number: " + std::string(field));
    res = (int)v;
  };
  while (at < total) {
    const void* nl = std::memchr(data + at, '\n', total - at);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : total;
    const char* const lineStart = data + at;
    size_t lineLen = lineEnd - at;
    at = nl ? (lineEnd + 1) : total;
    ++lineNo;
    const void* hash = std::memchr(lineStart, '#', lineLen);
    if (hash) lineLen = (size_t)((const char*)hash - lineStart);
    std::string_view w[4];
    int nw = 0;
    size_t pos = 0;
    while (pos < lineLen) {
      while (pos < lineLen && isWs((unsigned char)lineStart[pos])) ++pos;
      if (pos >= lineLen) break;
      const size_t t0 = pos;
      while (pos < lineLen && !isWs((unsigned char)lineStart[pos])) ++pos;
      if (nw == 4) break;
      w[nw++] = std::string_view(lineStart + t0, pos - t0);
    }
    if (nw == 0) continue;
    if (nw != 2 && nw != 3)
      throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": want `i j [present|absent]`");
    ContactPair c{};
    parseResidue(w[0], c.chainA, c.resA);
    parseResidue(w[1], c.chainB, c.resB);
    c.state = 2;
    if (nw == 3) {
      if (w[2] == "present" || w[2] == "2") c.state = 2;
      else if (w[2] == "absent" || w[2] == "1") c.state = 1;
      else throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": a state is present or absent, not " + std::string(w[2]));
    }
    out.push_back(c);
  }
  return out;
}

// the batch's contactState (tokens x tokens, as floats) and a one-line account of what was kept
inline std::string helicoContactPairs(Batch& b, const std::vector<ContactPair>& pairs, size_t top,
                                     const std::string& path, const std::vector<std::vector<int>>* positions = nullptr) {
  if (b.tokens < 0 || (size_t)b.tokens > b.residueOfToken.size())
    throw std::runtime_error("helicoContactPairs: inconsistent token count and residueOfToken");
  if (positions) {
    if (positions->size() != b.chains.size())
      throw std::runtime_error("helicoContactPairs: positions chain count mismatch");
    for (size_t i = 0; i < b.chains.size(); ++i) {
      if ((*positions)[i].size() != b.chains[i].size())
        throw std::runtime_error("helicoContactPairs: positions length mismatch for chain " + std::to_string(i));
    }
  }
  // each polymer chain's first global residue (residueOfToken counts polymer residues in chain order)
  if (b.chains.size() > (size_t)INT_MAX)
    throw std::runtime_error("helicoContactPairs: chain count exceeds INT_MAX");
  const int nChains = (int)b.chains.size();
  std::vector<int> start;
  start.reserve((size_t)nChains);
  int residues = 0;
  for (const auto& c : b.chains) {
    if (c.size() > (size_t)(INT_MAX - residues))
      throw std::runtime_error("helicoContactPairs: total residue count exceeds INT_MAX");
    start.push_back(residues);
    residues += (int)c.size();
  }
  std::vector<int> tokenOf((size_t)residues, -1);
  int* const tokOf = tokenOf.data();
  const int* const resOfTok = b.residueOfToken.data();
  for (int t = 0; t < b.tokens; ++t) {
    const int r = resOfTok[t];
    if (r >= 0 && r < residues && tokOf[r] < 0) tokOf[r] = t;
  }
  const size_t T = (size_t)b.tokens;
  if (T > 0 && T > b.contactState.max_size() / T)
    throw std::runtime_error("helicoContactPairs: contactState size overflow");
  std::vector<float> state(T * T, 0.f);
  float* const cs = state.data();
  const int* const starts = start.data();
  const std::string* const chainPtr = b.chains.data();
  const std::vector<int>* const posPtr = positions ? positions->data() : nullptr;
  int kept = 0, close = 0, outside = 0, present = 0;
  const size_t limit = std::min(top, pairs.size());
  for (size_t k = 0; k < limit; ++k) {
    const ContactPair& p = pairs[k];
    const int ti = (p.chainA >= 0 && p.chainA < nChains && p.resA >= 1 && (size_t)p.resA <= chainPtr[p.chainA].size())
        ? tokOf[starts[p.chainA] + p.resA - 1] : -1;
    const int tj = (p.chainB >= 0 && p.chainB < nChains && p.resB >= 1 && (size_t)p.resB <= chainPtr[p.chainB].size())
        ? tokOf[starts[p.chainB] + p.resB - 1] : -1;
    if (ti < 0 || tj < 0) {
      if (posPtr) throw std::runtime_error("helicoContacts endpoint has no consumed token");
      ++outside; continue;
    }
    if (p.chainA == p.chainB) {
      const int pa = posPtr ? posPtr[p.chainA][(size_t)(p.resA - 1)] : p.resA;
      const int pb = posPtr ? posPtr[p.chainB][(size_t)(p.resB - 1)] : p.resB;
      const int64_t sep = (int64_t)pa - (int64_t)pb;
      if (sep > -HELICO_MIN_SEPARATION && sep < HELICO_MIN_SEPARATION) { ++close; continue; }
    }
    const float st = (float)p.state;
    cs[(size_t)ti * T + (size_t)tj] = st;
    cs[(size_t)tj * T + (size_t)ti] = st;
    ++kept;
    present += (p.state == 2) ? 1 : 0;
  }
  if (outside) throw std::runtime_error(path + ": " + std::to_string(outside) + " pair(s) name a residue the input does not have");
  b.contactState = std::move(state);
  std::string said = "contacts: " + std::to_string(kept) + " pairs from " + path + " (" +
                     std::to_string(present) + " present, " + std::to_string(kept - present) + " absent";
  if (close) said += "; " + std::to_string(close) + " closer than " + std::to_string(HELICO_MIN_SEPARATION) + " in sequence dropped";
  said += "), every other pair unknown";
  return said;
}

inline std::string helicoContactState(Batch& b, const std::string& path, const std::string& text, const std::string& topArg) {
  auto pairs = readContactFile(path, text);
  size_t top = pairs.size();
  if (!topArg.empty()) {
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(topArg.c_str(), &end, 10);
    if (end == topArg.c_str() || *end || errno == ERANGE || v < 0)
      throw std::runtime_error("--contacts-top=" + topArg + ": want a count of pairs");
    top = std::min(top, (size_t)v);
  } else if (size_t first = text.find_first_not_of(" \t\r\n"); first != std::string::npos && text[first] == '{') {
    size_t residues = 0;
    for (const auto& chain : b.chains) residues += chain.size();
    top = std::min(top, residues);   // unchanged raw ranked-list top L policy
  }
  return helicoContactPairs(b, pairs, top, path);
}

inline std::string helicoContactState(Batch& b, const HelicoContacts& contacts) {
  if (contacts.sequencePositions.size() != b.chains.size()) throw std::runtime_error("helicoContacts polymer order changed during featurisation");
  for (size_t i = 0; i < b.chains.size(); ++i)
    if (contacts.sequencePositions[i].size() != b.chains[i].size()) throw std::runtime_error("helicoContacts polymer length changed during featurisation");
  return helicoContactPairs(b, contacts.pairs, contacts.pairs.size(), "helicoContacts", &contacts.sequencePositions);
}

// --contacts=mfold: the map PREDICTED from the sequence by cf-mfold (MarinFold's pairwise readout, colabfold-cuda's
// mfold/), run here as a child process before the batch is read - so `cf-af3 --model=helico --contacts=mfold` folds a
// sequence with no contact file at all. It is a child and not linked in because cf-mfold and cf-af3 each hold their
// weights in their port's one global store, which has no unload: MarinFold's 3 GB would sit beside the fold's.
//   --mfold=<binary>          default: cf-mfold beside this executable, or two directories up (cpp/featurise/ ->
//                             the repository root), else on the PATH
//   --mfold-weights=<dir>     default: cf-mfold's own (weights/mfold/ beside it)
//   --mfold-ensemble=K        realisations averaged (default 8: past K = 8 the curve is flat - colabfold-cuda's README)
// The seed is the fold's, so a job reproduces. One protein chain only: MarinFold predicts a single chain's contacts.
// Returns the contacts.json text; `said` gets a line saying where it came from.
inline std::string shellQuote(const std::string& s) {
  std::string q = "'";
  for (char c : s) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
  return q + "'";
}
inline std::string mfoldBinary(const std::string& given) {
  if (!given.empty()) return given;
#ifndef _WIN32
  char self[4096];
  ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  if (n > 0) {
    std::string dir(self, (size_t)n);
    dir = dir.substr(0, dir.rfind('/'));
    for (const std::string& c : {dir + "/cf-mfold", dir + "/../../cf-mfold"})
      if (access(c.c_str(), X_OK) == 0) return c;
  }
#endif
  return "cf-mfold";      // (the PATH)
}
inline std::string predictedContacts(const Batch& b, const std::string& binaryArg, const std::string& weights,
                                     const std::string& ensembleArg, uint64_t seed, std::string& said) {
  if (b.chains.size() != 1)
    throw std::runtime_error("--contacts=mfold predicts one protein chain's contacts, and this input has " +
                             std::to_string(b.chains.size()) + " chains: give a --contacts file");
  if (!b.chainKinds.empty() && b.chainKinds[0] != "protein")
    throw std::runtime_error("--contacts=mfold predicts a protein chain's contacts, and this chain is " + b.chainKinds[0]);
  int ensemble = 8;
  if (!ensembleArg.empty()) {
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(ensembleArg.c_str(), &end, 10);
    if (end == ensembleArg.c_str() || *end || errno == ERANGE || v < 1 || v > INT_MAX)
      throw std::runtime_error("--mfold-ensemble=" + ensembleArg + ": want a count of realisations");
    ensemble = (int)v;
  }
#ifdef _WIN32
  (void)binaryArg; (void)weights; (void)ensemble; (void)seed; (void)said;
  throw std::runtime_error("--contacts=mfold is not supported on Windows");
#else
  char dirT[] = "/tmp/cf-mfold-XXXXXX";
  if (!mkdtemp(dirT)) throw std::runtime_error("--contacts=mfold: cannot make a temporary directory");
  const std::string dir = dirT, binary = mfoldBinary(binaryArg);
  std::string cmd = shellQuote(binary) + " --seq=" + shellQuote(b.chains[0]) + " --ensemble=" + std::to_string(ensemble) +
                    " --seed=" + std::to_string(seed) + " --out=" + shellQuote(dir) +
                    (weights.empty() ? "" : " --weights=" + shellQuote(weights)) + " 2>&1";
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) throw std::runtime_error("--contacts=mfold: cannot run " + binary);
  std::string log; char line[1024];
  while (fgets(line, sizeof line, p)) { log += line; fprintf(stderr, "mfold: %s", line); }
  const int status = pclose(p);
  std::ifstream in(dir + "/contacts.json");
  std::stringstream text; text << in.rdbuf();
  std::remove((dir + "/contacts.json").c_str()); std::remove((dir + "/score.npy").c_str()); rmdir(dir.c_str());
  if (status != 0 || text.str().empty())
    throw std::runtime_error("--contacts=mfold: " + binary + " failed" + (log.empty() ? std::string() : ": " + log.substr(0, 400)) +
                             " (build it with `bash build.sh mfold`, export its weights with dev/tools/export_mfold.py,"
                             " and name them with --mfold-weights=<dir> if they are not beside it)");
  said = "contacts: predicted by cf-mfold (" + std::to_string(ensemble) + " realisations, seed " + std::to_string(seed) + ")";
  return text.str();
#endif
}

}  // namespace lf
