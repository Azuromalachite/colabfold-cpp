// Standalone bit-exact parity test and benchmark for BioEmu2 featurisation
// (polymer/CCD template setup, A3M parsing, MSA encoding, scatter, deletion
// transform, deletionMean, and profile aggregation in featurise/bioemu2_features.h).
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise/bioemu2_features.h"

namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// Reference implementation matching pre-optimization bioemu2_features.h exactly.
int refProtCode(char c) {
  static const std::string letters = "ARNDCEQGHILKMFPSTWYV";
  static const int codes[] = {2, 3, 4, 5, 6, 8, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  auto at = letters.find(c);
  if (at != std::string::npos) return codes[at];
  if (std::string("XJBZOU").find(c) != std::string::npos) return lf::bioemu2::UNK_PROT;
  if (c == '-') return lf::bioemu2::GAP;
  return -1;
}

template <typename Emit>
void refForEachA3mRecord(const std::string& a3m, Emit emit) {
  std::string header, row;
  for (const auto& raw : lf::splitLines(a3m)) {
    auto line = lf::trimWs(raw);
    if (line.empty() || line[0] == '#') continue;
    if (line[0] == '>') {
      if (!header.empty()) emit(header, row);
      header = std::move(line);
      row.clear();
    } else if (header.empty()) emit(">row", line);
    else row += line;
  }
  if (!header.empty()) emit(header, row);
}

std::vector<std::string> refA3mRows(const std::string& a3m, const lf::bioemu2::Chain* chain = nullptr) {
  std::vector<std::string> out;
  refForEachA3mRecord(a3m, [&](const std::string&, const std::string& row) {
    if (chain)
      lf::bioemu2::detail::checkRowWidth(*chain, out.size() + 1,
                                         row.size() - std::count_if(row.begin(), row.end(), [](char c) {
                                           return lf::bioemu2::detail::a3mInsertion(c) || c == '.';
                                         }));
    out.push_back(row);
  });
  return out;
}

std::vector<lf::bioemu2::detail::Row> refEncodeRows(const std::vector<std::string>& rows, const lf::bioemu2::Chain& chain) {
  std::vector<lf::bioemu2::detail::Row> out;
  for (auto& row : rows) {
    lf::bioemu2::detail::Row r;
    int count = 0;
    for (char c : row) {
      if (lf::bioemu2::detail::a3mInsertion(c)) { count += 1; continue; }
      if (c == '.') continue;
      if (count) { r.dels[(int)r.res.size()] = count; count = 0; }
      int code = refProtCode(c);
      if (code < 0) throw std::runtime_error(std::string("BioEmu2: ") + c + " is not an MSA residue");
      r.res.push_back(code);
    }
    lf::bioemu2::detail::checkRowWidth(chain, out.size() + 1, r.res.size());
    out.push_back(std::move(r));
  }
  return out;
}

void refMsaFeatures(lf::bioemu2::Features& F, const std::vector<lf::bioemu2::detail::ChainInfo>& info, int T,
                    int maxSeqs = lf::bioemu2::MAX_SEQS) {
  using namespace lf::bioemu2;
  using namespace lf::bioemu2::detail;
  std::vector<int> protein;
  for (size_t i = 0; i < info.size(); ++i) if (info[i].kind == "protein") protein.push_back((int)i);
  std::map<int, std::string> seqs;
  for (int i : protein) seqs[i] = info[i].payload;
  auto isProtein = [&](int c) { return std::find(protein.begin(), protein.end(), c) != protein.end(); };
  auto unpairedRows = [&](int i) {
    const auto& chain = info[i].chain;
    std::vector<std::string> rows;
    if (chain.hasUnpaired && !chain.unpairedMsa.empty()) rows = refA3mRows(chain.unpairedMsa, &chain);
    if (rows.empty()) rows = {seqs[i]};
    if (queryOf(rows[0]) != lf::upper(seqs[i])) throw std::runtime_error("MSA query of chain " + chain.id + " is not its sequence");
    return rows;
  };
  std::set<std::string> distinct;
  for (auto& [i, s] : seqs) distinct.insert(s);
  bool heteromeric = distinct.size() > 1;
  int nChains = (int)info.size();
  std::map<int, std::vector<Row>> msas;
  std::vector<std::vector<int>> pairing, isPaired;
  auto all = [&](int v) { return std::vector<int>(nChains, v); };
  if (heteromeric) {
    std::map<int, std::vector<std::string>> pairedRows, unpaired;
    int depth = maxSeqs - 1;
    for (int i : protein) {
      const auto& chain = info[i].chain;
      std::vector<std::string> kept;
      if (chain.hasPaired && !chain.pairedMsa.empty()) {
        auto rows = refA3mRows(chain.pairedMsa, &chain);
        if ((int)rows.size() > MAX_PAIRED_SEQS + 1) rows.resize(MAX_PAIRED_SEQS + 1);
        for (size_t k = 1; k < rows.size(); ++k) if (!noGaps(rows[k]).empty()) kept.push_back(rows[k]);
        if ((int)kept.size() > MAX_PAIRED_SEQS) kept.resize(MAX_PAIRED_SEQS);
      }
      pairedRows[i] = kept;
      auto u = unpairedRows(i);
      if ((int)u.size() > maxSeqs) u.resize(maxSeqs);
      unpaired[i] = u;
    }
    for (int i : protein) depth = std::min(depth, (int)pairedRows[i].size());
    for (int i : protein) {
      std::vector<std::string> combined = {seqs[i]};
      for (int k = 0; k < depth; ++k) combined.push_back(pairedRows[i][k]);
      auto& u = unpaired[i];
      int start = !u.empty() && lf::upper(noGaps(u[0])) == lf::upper(seqs[i]) ? 1 : 0;
      int take = maxSeqs - (int)combined.size();
      for (int k = start; k < (int)u.size() && k < start + take; ++k) combined.push_back(u[k]);
      msas[i] = refEncodeRows(combined, info[i].chain);
    }
    pairing.push_back(all(0));
    isPaired.push_back(all(1));
    for (int k = 1; k <= depth; ++k) {
      std::vector<int> p(nChains), q(nChains);
      for (int c = 0; c < nChains; ++c) { p[c] = isProtein(c) ? k : -1; q[c] = isProtein(c) ? 1 : 0; }
      pairing.push_back(p);
      isPaired.push_back(q);
    }
    int offset = depth + 1;
    int maxUnpaired = INT32_MIN;
    for (int c : protein) maxUnpaired = std::max(maxUnpaired, (int)msas[c].size() - offset);
    for (int k = 0; k < maxUnpaired; ++k) {
      std::vector<int> p(nChains);
      for (int c = 0; c < nChains; ++c) p[c] = isProtein(c) && offset + k < (int)msas[c].size() ? offset + k : -1;
      pairing.push_back(p);
      isPaired.push_back(all(0));
      if ((int)pairing.size() >= maxSeqs) break;
    }
  } else {
    for (int i : protein) {
      const auto& chain = info[i].chain;
      if (chain.hasPaired && !chain.pairedMsa.empty()) refA3mRows(chain.pairedMsa, &chain);
      auto rows = unpairedRows(i);
      if ((int)rows.size() > maxSeqs) rows.resize(maxSeqs);
      msas[i] = refEncodeRows(rows, chain);
    }
    bool homomeric = distinct.size() == 1 && protein.size() > 1;
    int nSeqs = 1;
    if (!protein.empty()) { nSeqs = INT32_MAX; for (int c : protein) nSeqs = std::min(nSeqs, (int)msas[c].size()); }
    nSeqs = std::min(nSeqs, maxSeqs);
    for (int k = 0; k < nSeqs; ++k) {
      int flag = homomeric ? 1 : (k == 0 ? 1 : 0);
      isPaired.push_back(all(flag));
      std::vector<int> p(nChains);
      for (int c = 0; c < nChains; ++c) p[c] = isProtein(c) ? k : (k == 0 ? 0 : -1);
      pairing.push_back(p);
    }
  }
  for (int c = 0; c < nChains; ++c) {
    const size_t expected = info[c].residues.size();
    if (msas.count(c)) {
      for (size_t rowIdx = 0; rowIdx < msas[c].size(); ++rowIdx) {
        if (msas[c][rowIdx].res.size() != expected)
          throw std::runtime_error("BioEmu2: MSA row " + std::to_string(rowIdx) + " of chain " + info[c].chain.id +
                                   " has length " + std::to_string(msas[c][rowIdx].res.size()) +
                                   ", expected " + std::to_string(expected));
      }
      continue;
    }
    Row r;
    for (auto& res : info[c].residues) r.res.push_back(res.restype);
    msas[c] = {r};
  }
  std::vector<int> resAtToken(T, 0);
  for (size_t a = 0; a < F.tokenIdxAtAtom.size(); ++a) resAtToken[F.tokenIdxAtAtom[a]] = F.residueIdx[a];
  std::vector<int> asym(T), local(T);
  for (int c = 0; c < nChains; ++c)
    for (int t = info[c].from; t < info[c].to; ++t) { asym[t] = c; local[t] = resAtToken[t] - resAtToken[info[c].from]; }
  int S = (int)pairing.size();
  std::vector<int> msa((size_t)S * T, GAP), paired((size_t)S * T, 0);
  std::vector<float> deletion((size_t)S * T, 0.f);
  for (int t = 0; t < T; ++t) {
    int c = asym[t], r = local[t];
    for (int s = 0; s < S; ++s) {
      paired[(size_t)s * T + t] = isPaired[s][c];
      int k = pairing[s][c];
      if (k != -1) {
        auto& row = msas[c][k];
        msa[(size_t)s * T + t] = row.res[r];
        auto d = row.dels.find(r);
        deletion[(size_t)s * T + t] = (float)(d == row.dels.end() ? 0 : d->second);
      }
    }
  }
  std::vector<float> value((size_t)S * T);
  float half = (float)(M_PI / 2);
  for (size_t i = 0; i < value.size(); ++i)
    value[i] = (float)((double)half * (double)(float)lf::jsmath::atan((double)(float)((double)deletion[i] / 3)));
  std::vector<int> hasDeletion(value.size());
  for (size_t i = 0; i < value.size(); ++i) hasDeletion[i] = deletion[i] > 0 ? 1 : 0;
  std::vector<float> deletionMean(T), profile((size_t)T * NUM_TOKENS);
  for (int t = 0; t < T; ++t) {
    double sum = 0;
    std::vector<double> counts(NUM_TOKENS, 0.0);
    for (int s = 0; s < S; ++s) { sum += value[(size_t)s * T + t]; counts[msa[(size_t)s * T + t]] += 1; }
    deletionMean[t] = (float)(sum / S);
    for (int k = 0; k < NUM_TOKENS; ++k) profile[(size_t)t * NUM_TOKENS + k] = (float)(counts[k] / S);
  }
  F.ints["msa"] = msa;
  F.ints["msa_paired"] = paired;
  F.floats["deletion_value"] = value;
  F.ints["has_deletion"] = hasDeletion;
  F.floats["deletion_mean"] = deletionMean;
  F.floats["profile"] = profile;
  F.ints["msa_mask"] = std::vector<int>((size_t)S * T, 1);
  F.msaRows = S;
}

void requireBitExactFloats(const std::vector<float>& a, const std::vector<float>& b, const char* name) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL %s size mismatch: %zu vs %zu\n", name, a.size(), b.size());
    std::abort();
  }
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a[i], 4);
    std::memcpy(&bb, &b[i], 4);
    if (ba != bb) {
      std::fprintf(stderr, "FAIL %s[%zu] bit mismatch: %.9g (0x%08x) vs %.9g (0x%08x)\n",
                   name, i, a[i], ba, b[i], bb);
      std::abort();
    }
  }
}

void requireExactInts(const std::vector<int>& a, const std::vector<int>& b, const char* name) {
  if (a != b) {
    std::fprintf(stderr, "FAIL %s mismatch (size %zu vs %zu)\n", name, a.size(), b.size());
    std::abort();
  }
}

void requireSameFeatures(const lf::bioemu2::Features& a, const lf::bioemu2::Features& b, const char* label) {
  if (a.msaRows != b.msaRows) {
    std::fprintf(stderr, "FAIL %s msaRows mismatch: %d vs %d\n", label, a.msaRows, b.msaRows);
    std::abort();
  }
  for (const char* k : {"msa", "msa_paired", "has_deletion", "msa_mask"})
    requireExactInts(a.ints.at(k), b.ints.at(k), k);
  for (const char* k : {"deletion_value", "deletion_mean", "profile"})
    requireBitExactFloats(a.floats.at(k), b.floats.at(k), k);
}

std::string makeSeq(int L, uint32_t seed) {
  static const char AA[] = "ARNDCQEGHILKMFPSTWYVX";
  std::mt19937 rng(seed);
  std::string s;
  s.reserve((size_t)L);
  for (int i = 0; i < L; ++i) s.push_back(AA[rng() % 20]);
  return s;
}

std::string makeA3m(const std::string& query, int depth, double gapProb, double insProb, int wrap,
                    bool crlf, bool comments, bool bigIns, uint32_t seed) {
  static const char AA[] = "ARNDCQEGHILKMFPSTWYVXBZOUJ";
  static const char aa[] = "arndceqghilkmfpstwyv";
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const char* nl = crlf ? "\r\n" : "\n";
  std::string out;
  if (comments) out += std::string("# comment line") + nl + nl;
  out += std::string(">query desc") + nl + query + nl;
  for (int r = 1; r < depth; ++r) {
    out += ">seq" + std::to_string(r) + nl;
    std::string row;
    row.reserve(query.size() + 32);
    for (size_t c = 0; c < query.size(); ++c) {
      if (bigIns && r == 1 && c == 0) {
        row.append(300, 'a');  // >255 insertion length tests exact fallback past LUT.
      } else if (u(rng) < insProb) {
        int k = 1 + (int)(rng() % 5);
        for (int j = 0; j < k; ++j) row.push_back(aa[rng() % 20]);
      }
      if (u(rng) < gapProb) row.push_back('-');
      else if (u(rng) < 0.35) row.push_back(AA[rng() % 26]);
      else row.push_back(query[c]);
    }
    if (bigIns && r == 1) row.append(7, 'z');  // trailing insertion (must be ignored)
    if (wrap > 0) {
      for (size_t i = 0; i < row.size(); i += (size_t)wrap) {
        out.append(row.data() + i, std::min<size_t>((size_t)wrap, row.size() - i));
        out += nl;
      }
    } else {
      out += row;
      out += nl;
    }
  }
  return out;
}

std::vector<lf::bioemu2::detail::ChainInfo> buildChainInfo(lf::bioemu2::Features& F, const lf::bioemu2::Job& job,
                                                           const lf::bioemu2::CcdReader& ccd, int& outT) {
  using namespace lf::bioemu2;
  using namespace lf::bioemu2::detail;
  std::vector<ChainInfo> info;
  int nTokens = 0, nRes = 0;
  for (size_t c = 0; c < job.chains.size(); ++c) {
    const auto& ch = job.chains[c];
    std::vector<Residue> res;
    if (ch.kind == "protein" || ch.kind == "rna" || ch.kind == "dna") {
      res = polymerResidues(ccd, ch.kind, ch.sequence, ch.modifications);
    }
    int from = nTokens;
    for (auto& r : res) {
      int n = (int)r.t.names.size();
      for (int i = 0; i < n; ++i) {
        F.residueIdx.push_back(nRes);
        F.tokenIdxAtAtom.push_back(r.perAtom ? nTokens + i : nTokens);
      }
      nTokens += r.perAtom ? n : 1;
      nRes += 1;
    }
    info.push_back({ch, ch.kind, ch.sequence, ch.ccdCodes, res, from, nTokens});
  }
  outT = nTokens;
  return info;
}

void testProtCodeAllBytes() {
  for (int i = 0; i < 256; ++i) {
    char c = (char)i;
    assert(lf::bioemu2::protCode(c) == refProtCode(c));
  }
}

void testSimdEncoderAndHelperEdgeCases() {
  using namespace lf::bioemu2;
  using namespace lf::bioemu2::detail;
  const bool useAvx2 = lf::detail::hasAvx2();
  // 1. alignedWidth across 0..100 and >8192 bytes (forces 255-iter uint8 accumulator flush on NEON and AVX2).
  for (int len = 0; len <= 100; ++len) {
    std::string s((size_t)len, 'A');
    size_t expected = (size_t)len;
    for (int i = 0; i < len; i += 3) { s[i] = (char)('a' + (i % 26)); --expected; }
    assert(alignedWidth(s, useAvx2) == expected);
  }
  {
    std::string big(9000, 'a');
    for (size_t i = 0; i < big.size(); i += 17) big[i] = 'G';
    size_t exp = 0;
    for (char c : big) exp += a3mInsertion(c) ? 0 : 1;
    assert(alignedWidth(big, useAvx2) == exp);
    assert(hasNonGap(big, useAvx2));
    std::string gaps(9000, '-');
    assert(!hasNonGap(gaps, useAvx2));
    for (int pos : {0, 15, 16, 31, 32, 63, 64, 8999}) {
      gaps[(size_t)pos] = 'A';
      assert(hasNonGap(gaps, useAvx2));
      gaps[(size_t)pos] = '-';
    }
  }
  // 2. Encode parity vs refEncodeRows across awkward widths, boundary-crossing insertions, >256 del flush, trailing ins.
  const std::vector<int> widths = {1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 260};
  std::mt19937 rng(2026048u);
  static const char AA[] = "ARNDCEQGHILKMFPSTWYVXBZOUJ-";
  for (int w : widths) {
    Chain ch; ch.id = "A"; ch.kind = "protein"; ch.sequence.assign((size_t)w, 'A');
    std::vector<std::string> rows;
    // Clean row (n == w)
    std::string clean((size_t)w, 'A');
    for (int i = 0; i < w; ++i) clean[i] = AA[(size_t)(i + w) % 27];
    rows.push_back(clean);
    // Boundary-crossing insertion row
    std::string bnd;
    for (int i = 0; i < w; ++i) {
      if (i == 0 || i == 7 || i == 8 || i == 15 || i == 16 || i == 31 || i == 32 || i == 63 || i == 64 || (i % 13 == 5)) {
        bnd.append((size_t)(1 + (i % 4)), (char)('a' + (i % 26)));
      }
      bnd.push_back(AA[rng() % 27]);
    }
    if (w >= 4) bnd.append(5, 'z');
    rows.push_back(bnd);
    // All-insertion prefix of 40 lowercase chars (>32B AVX2 & >16B NEON all-insertion chunk!)
    rows.push_back(std::string(40, 'k') + clean);
    // Alternating aA... to exercise >256 deletions stack-buffer flush when w >= 260
    std::string alt;
    alt.reserve((size_t)w * 2);
    for (int i = 0; i < w; ++i) { alt.push_back('a'); alt.push_back(AA[i % 27]); }
    rows.push_back(alt);

    auto ref = refEncodeRows(rows, ch);
    PackedMsa pm;
    pm.reserve((int)rows.size(), w);
    for (size_t r = 0; r < rows.size(); ++r) pm.appendEncoded(rows[r], ch, r + 1, nullptr, useAvx2);
    assert(pm.rows == (int)ref.size());
    for (size_t r = 0; r < ref.size(); ++r) {
      for (int c = 0; c < w; ++c) assert(pm.res[r * (size_t)w + (size_t)c] == (int8_t)ref[r].res[(size_t)c]);
      std::map<int, int> gotDels;
      for (int di = pm.delOff[r]; di < pm.delOff[r + 1]; ++di) gotDels[pm.dels[di].first] = pm.dels[di].second;
      assert(gotDels == ref[r].dels);
    }
  }
  // 3. Every single byte value 0..255 in clean (n==width), insertion (n>width), and deferredBadChar paths.
  for (int b = 0; b < 256; ++b) {
    const unsigned char chByte = (unsigned char)b;
    const int expectedCode = refProtCode((char)chByte);
    for (int pos : {0, 15, 16, 31, 32, 47}) {
      for (bool withIns : {false, true}) {
        std::string row(48, 'A');
        row[(size_t)pos] = (char)chByte;
        if (withIns) row.insert(row.begin() + (pos > 0 ? pos - 1 : 0), 2, 'q');
        const int w = 48 - ((a3mInsertion((char)chByte) || chByte == '.') ? 1 : 0);
        Chain ch; ch.id = "A"; ch.kind = "protein"; ch.sequence.assign((size_t)w, 'A');
        PackedMsa pm; pm.reserve(1, w);
        int bad = -1;
        pm.appendEncoded(row, ch, 1, &bad, useAvx2);
        if (expectedCode < 0 && !a3mInsertion((char)chByte) && chByte != '.') {
          assert(bad == b);
        } else {
          assert(bad == -1);
          auto ref = refEncodeRows({row}, ch);
          for (int c = 0; c < w; ++c) assert(pm.res[(size_t)c] == (int8_t)ref[0].res[(size_t)c]);
          std::map<int, int> gotDels;
          for (int di = pm.delOff[0]; di < pm.delOff[1]; ++di) gotDels[pm.dels[di].first] = pm.dels[di].second;
          assert(gotDels == ref[0].dels);
        }
      }
    }
  }
}

void testForEachRecordEdgeCases() {
  std::vector<std::string> inputs = {
      "",
      "# only comment\n   \r\n",
      "ACDE\nFGHI\n",
      ">q\nAC\nDE\n\n# c\r\n>h1\r\nA\r\na\r\nC\r\nD\r\nE\r\n>empty\n>last\n----\n",
      "  >lead  \n  abAC  \n  DE  \n",
  };
  for (const auto& s : inputs) {
    std::vector<std::pair<std::string, std::string>> a, b;
    refForEachA3mRecord(s, [&](const std::string& h, const std::string& r) { a.emplace_back(h, r); });
    lf::bioemu2::detail::forEachA3mRecord(s, [&](const std::string& h, const std::string& r) { b.emplace_back(h, r); });
    assert(a == b);
  }
}

void testMsaParity(const char* name, const lf::bioemu2::Job& job, const lf::bioemu2::CcdReader& ccd, int maxSeqs) {
  lf::bioemu2::Features Fref, Fopt;
  int Tref = 0, Topt = 0;
  auto iref = buildChainInfo(Fref, job, ccd, Tref);
  auto iopt = buildChainInfo(Fopt, job, ccd, Topt);
  assert(Tref == Topt);
  refMsaFeatures(Fref, iref, Tref, maxSeqs);
  lf::bioemu2::msaFeatures(Fopt, iopt, Topt, maxSeqs);
  requireSameFeatures(Fref, Fopt, name);
}

void testErrorOrdering(const lf::bioemu2::CcdReader& ccd) {
  auto captureErr = [&](const lf::bioemu2::Job& job, bool useRef, int maxSeqs) -> std::string {
    lf::bioemu2::Features F;
    int T = 0;
    auto info = buildChainInfo(F, job, ccd, T);
    try {
      if (useRef) refMsaFeatures(F, info, T, maxSeqs);
      else lf::bioemu2::msaFeatures(F, info, T, maxSeqs);
    } catch (const std::exception& e) {
      return e.what();
    }
    return "<NO_ERROR>";
  };
  // 1. Wrong width beyond maxSeqs (row 4 > maxSeqs=2)
  {
    lf::bioemu2::Job job;
    lf::bioemu2::Chain c;
    c.id = "A"; c.kind = "protein"; c.sequence = "ACDE";
    c.hasUnpaired = true;
    c.unpairedMsa = ">q\nACDE\n>r2\nA1DE\n>r3\nACDE\n>r4\nAC\n";
    job.chains.push_back(c);
    assert(captureErr(job, true, 2) == captureErr(job, false, 2));
  }
  // 2. Bad paired width on homomer (ignored for values, still validated)
  {
    lf::bioemu2::Job job;
    lf::bioemu2::Chain c;
    c.id = "A"; c.kind = "protein"; c.sequence = "ACDE";
    c.hasPaired = true; c.pairedMsa = ">q\nACDE\n>bad\nAC\n";
    c.hasUnpaired = true; c.unpairedMsa = ">q\nACDE\n";
    job.chains.push_back(c);
    assert(captureErr(job, true, 16) == captureErr(job, false, 16));
  }
  // 3. Invalid char in dropped paired row on heteromer must NOT throw
  {
    lf::bioemu2::Job job;
    lf::bioemu2::Chain a; a.id = "A"; a.kind = "protein"; a.sequence = "ACDE";
    a.hasPaired = true; a.pairedMsa = ">q\nACDE\n>p1\nACDF\n>p2\nA1DF\n";
    a.hasUnpaired = true; a.unpairedMsa = ">q\nACDE\n>u1\nACDG\n";
    lf::bioemu2::Chain b; b.id = "B"; b.kind = "protein"; b.sequence = "FGHI";
    b.hasPaired = true; b.pairedMsa = ">q\nFGHI\n>p1\nFGHL\n";
    b.hasUnpaired = true; b.unpairedMsa = ">q\nFGHI\n";
    job.chains = {a, b};
    assert(captureErr(job, true, 16) == "<NO_ERROR>");
    assert(captureErr(job, false, 16) == "<NO_ERROR>");
  }
  // 4. Query mismatch on row 0
  {
    lf::bioemu2::Job job;
    lf::bioemu2::Chain c;
    c.id = "A"; c.kind = "protein"; c.sequence = "ACDE";
    c.hasUnpaired = true; c.unpairedMsa = ">q\nWWWW\n";
    job.chains.push_back(c);
    assert(captureErr(job, true, 16) == captureErr(job, false, 16));
  }
}

void testTemplateAndFeaturiseParity(const lf::bioemu2::CcdReader& ccd) {
  // Protein + RNA + DNA + modified residue (per-atom tokens -> non-dense chain path!)
  lf::bioemu2::Job job;
  lf::bioemu2::Chain p; p.id = "A"; p.kind = "protein"; p.sequence = "ACDEFGHIKLMNPQRSTVWY";
  p.modifications.push_back({"MSE", 3});
  p.hasUnpaired = true;
  p.unpairedMsa = makeA3m(p.sequence, 64, 0.1, 0.15, 11, true, true, true, 77);
  lf::bioemu2::Chain r; r.id = "B"; r.kind = "rna"; r.sequence = "ACGU";
  lf::bioemu2::Chain d; d.id = "C"; d.kind = "dna"; d.sequence = "ACGT";
  job.chains = {p, r, d};
  // Custom CCD lookup only for MSE (minimal valid CIF).
  lf::bioemu2::CcdReader mseCcd = [&](const std::string& code) -> std::string {
    if (code == "MSE") {
      return "data_MSE\nloop_\n"
             "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
             "_chem_comp_atom.pdbx_leaving_atom_flag\n"
             "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
             "N N 0 N 0.0 0.0 0.0\nCA C 0 N 1.4 0.0 0.0\nC C 0 N 2.0 1.4 0.0\nO O 0 N 1.3 2.4 0.0\nOXT O 0 Y 3.3 1.4 0.0\n"
             "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\nN CA\nCA C\nC O\nC OXT\n";
    }
    return ccd(code);
  };
  testMsaParity("protein+MSE+RNA+DNA", job, mseCcd, 64);

  // Verify polymerResidues with and without cache produce byte-identical templates.
  auto uncached = lf::bioemu2::polymerResidues(mseCcd, "protein", p.sequence, p.modifications, nullptr);
  std::unordered_map<std::string, lf::bioemu2::Template> cache;
  auto cached1 = lf::bioemu2::polymerResidues(mseCcd, "protein", p.sequence, p.modifications, &cache);
  auto cached2 = lf::bioemu2::polymerResidues(mseCcd, "protein", p.sequence, p.modifications, &cache);
  assert(uncached.size() == cached1.size() && cached1.size() == cached2.size());
  for (size_t i = 0; i < uncached.size(); ++i) {
    assert(uncached[i].restype == cached1[i].restype && cached1[i].restype == cached2[i].restype);
    assert(uncached[i].t.names == cached1[i].t.names && uncached[i].t.element == cached1[i].t.element);
    assert(uncached[i].t.charge == cached1[i].t.charge && uncached[i].t.bonds == cached1[i].t.bonds);
    requireBitExactFloats(uncached[i].t.coords, cached1[i].t.coords, "cached_coords1");
    requireBitExactFloats(uncached[i].t.coords, cached2[i].t.coords, "cached_coords2");
  }
}

void testFullFeaturiseBondsContactsAndUserCcd(const lf::bioemu2::CcdReader& ccd) {
  static const std::map<char, std::string> kRefThree = {
      {'A', "ALA"}, {'R', "ARG"}, {'N', "ASN"}, {'D', "ASP"}, {'C', "CYS"}, {'E', "GLU"}, {'Q', "GLN"}, {'G', "GLY"},
      {'H', "HIS"}, {'I', "ILE"}, {'L', "LEU"}, {'K', "LYS"}, {'M', "MET"}, {'F', "PHE"}, {'P', "PRO"}, {'S', "SER"},
      {'T', "THR"}, {'W', "TRP"}, {'Y', "TYR"}, {'V', "VAL"}};
  for (int i = 0; i < 256; ++i) {
    char c = (char)i;
    auto it = kRefThree.find(c);
    assert(lf::bioemu2::threeOf(c) == (it == kRefThree.end() ? "" : it->second));
  }
  const std::string mseCif =
      "data_MSE\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "N N 0 N 0.0 0.0 0.0\nCA C 0 N 1.4 0.0 0.0\nC C 0 N 2.0 1.4 0.0\nO O 0 N 1.3 2.4 0.0\nOXT O 0 Y 3.3 1.4 0.0\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\nN CA\nCA C\nC O\nC OXT\n";
  lf::bioemu2::CcdReader mseCcd = [&](const std::string& code) -> std::string {
    return code == "MSE" ? mseCif : ccd(code);
  };
  lf::bioemu2::Job job;
  lf::bioemu2::Chain p1;
  p1.id = "A"; p1.kind = "protein"; p1.sequence = "ACDEFGHIKLMNPQRSTVWY";
  p1.cyclic = true;
  p1.modifications.push_back({"MSE", 3});
  p1.hasUnpaired = true;
  p1.unpairedMsa = makeA3m(p1.sequence, 32, 0.1, 0.1, 0, false, false, false, 91);
  lf::bioemu2::Chain p2;
  p2.id = "B"; p2.kind = "protein"; p2.sequence = "YVWTSRQPNMLKIHGFEDCA";
  p2.hasUnpaired = true;
  p2.unpairedMsa = makeA3m(p2.sequence, 24, 0.1, 0.1, 0, false, false, false, 92);
  lf::bioemu2::Chain lig;
  lig.id = "L"; lig.kind = "ligand"; lig.ccdCodes = {"MSE"};
  job.chains = {p1, p2, lig};
  job.bonds.push_back({{"A", 2, "CA"}, {"B", 4, "CA"}});
  job.coordination.push_back({{"A", 5, "N"}, {"L", 1, "O"}});

  std::vector<lf::bioemu2::Contact> contacts = {
      {{"A", 1, false, ""}, {"B", 2, false, ""}, 8.5},
      {{"A", 3, true, "CA"}, {"L", 1, true, "CA"}, 5.0},
      {{"A", 1, false, ""}, {"B", 2, false, ""}, 7.25},  // overwrite same pair
  };
  auto Fno = lf::bioemu2::featurise(job, mseCcd, "structure", nullptr, {}, 32);
  auto Fco = lf::bioemu2::featurise(job, mseCcd, "structure", &contacts, {}, 32);
  assert(Fno.tokens == Fco.tokens && Fno.atoms == Fco.atoms);
  assert(Fno.ints.at("contact_conditioning").size() == (size_t)Fno.tokens * Fno.tokens * 5);
  assert(Fco.ints.at("contact_conditioning").size() == (size_t)Fco.tokens * Fco.tokens * 5);
  for (size_t p = 0; p < (size_t)Fno.tokens * Fno.tokens; ++p) {
    assert(Fno.ints.at("contact_conditioning")[p * 5 + lf::bioemu2::CONTACT_UNSPECIFIED] == 1);
  }
  const int T = Fco.tokens;
  int contactCount = 0;
  for (size_t p = 0; p < (size_t)T * T; ++p) {
    const int u = Fco.ints.at("contact_conditioning")[p * 5 + lf::bioemu2::CONTACT_UNSELECTED];
    const int c = Fco.ints.at("contact_conditioning")[p * 5 + lf::bioemu2::CONTACT_CONTACT];
    assert((u == 1 && c == 0) || (u == 0 && c == 1));
    contactCount += c;
  }
  assert(contactCount == 4);  // 2 distinct symmetric contact pairs
  // Verify userCCD override bypasses standard protein template cache.
  lf::bioemu2::Job ujob;
  lf::bioemu2::Chain up; up.id = "A"; up.kind = "protein"; up.sequence = "AGA";
  ujob.chains = {up};
  ujob.userCcd["ALA"] = mseCif;  // 4 heavy atoms (after OXT drop) instead of ALA's 5
  auto Fu = lf::bioemu2::featurise(ujob, mseCcd, "structure", nullptr, {}, 16);
  assert(Fu.atoms == 4 + 4 + 4);
}

}  // namespace

int main() {
  lf::bioemu2::CcdReader dummyCcd = [](const std::string& code) -> std::string {
    throw std::runtime_error("unexpected CCD lookup: " + code);
  };

  testProtCodeAllBytes();
  testSimdEncoderAndHelperEdgeCases();
  testForEachRecordEdgeCases();
  testErrorOrdering(dummyCcd);
  testTemplateAndFeaturiseParity(dummyCcd);
  testFullFeaturiseBondsContactsAndUserCcd(dummyCcd);

  // Monomer parity (with CRLF, comments, wrapping, >255 insertion, trailing insertion, X/B/Z/O/U/J)
  {
    lf::bioemu2::Job job;
    lf::bioemu2::Chain c;
    c.id = "A"; c.kind = "protein"; c.sequence = makeSeq(80, 1);
    c.hasUnpaired = true;
    c.unpairedMsa = makeA3m(c.sequence, 150, 0.12, 0.10, 37, true, true, true, 2);
    job.chains.push_back(c);
    testMsaParity("monomer_80x150", job, dummyCcd, 128);
  }
  // Homodimer parity
  {
    std::string seq = makeSeq(60, 3);
    lf::bioemu2::Job job;
    lf::bioemu2::Chain a; a.id = "A"; a.kind = "protein"; a.sequence = seq;
    a.hasUnpaired = true; a.unpairedMsa = makeA3m(seq, 120, 0.1, 0.08, 0, false, false, true, 4);
    lf::bioemu2::Chain b; b.id = "B"; b.kind = "protein"; b.sequence = seq;
    b.hasUnpaired = true; b.unpairedMsa = makeA3m(seq, 80, 0.15, 0.12, 25, true, true, false, 5);
    job.chains = {a, b};
    testMsaParity("homodimer_60", job, dummyCcd, 128);
  }
  // Heterodimer parity (including all-gap paired rows, dot/lowercase in query row, maxSeqs=1 & maxSeqs=128)
  {
    std::string sA = makeSeq(50, 10), sB = makeSeq(40, 20);
    lf::bioemu2::Job job;
    lf::bioemu2::Chain a; a.id = "A"; a.kind = "protein"; a.sequence = sA;
    a.hasPaired = true;
    a.pairedMsa = makeA3m(sA, 50, 0.1, 0.09, 29, true, true, true, 11)
                + ">allgap\n" + std::string(sA.size(), '-') + "\n";
    a.hasUnpaired = true;
    std::string tailA = makeA3m(sA, 90, 0.1, 0.07, 40, false, true, false, 12);
    a.unpairedMsa = ">q\n" + sA.substr(0, 10) + "abc" + sA.substr(10) + "\n"
                  + tailA.substr(tailA.find(">seq1"));
    lf::bioemu2::Chain b; b.id = "B"; b.kind = "protein"; b.sequence = sB;
    b.hasPaired = true;
    b.pairedMsa = makeA3m(sB, 60, 0.12, 0.08, 0, false, false, false, 21);
    b.hasUnpaired = true;
    b.unpairedMsa = makeA3m(sB, 110, 0.08, 0.11, 19, true, false, true, 22);
    lf::bioemu2::Chain r; r.id = "C"; r.kind = "rna"; r.sequence = "ACGU";
    job.chains = {a, b, r};
    testMsaParity("heterodimer_plus_rna_max128", job, dummyCcd, 128);
    testMsaParity("heterodimer_plus_rna_max1", job, dummyCcd, 1);
  }
  // No-protein job (RNA + DNA only)
  {
    lf::bioemu2::Job job;
    lf::bioemu2::Chain r; r.id = "A"; r.kind = "rna"; r.sequence = "ACGUACGU";
    lf::bioemu2::Chain d; d.id = "B"; d.kind = "dna"; d.sequence = "ACGTACGT";
    job.chains = {r, d};
    testMsaParity("nucleic_only", job, dummyCcd, 64);
  }
  std::printf("ALL PARITY CHECKS PASSED (0-ULP bit-exact)\n");

  // Realistic benchmarks: ref msaFeatures vs opt msaFeatures (and full opt featurise).
  {
    std::string seq = makeSeq(400, 101);
    lf::bioemu2::Job job;
    lf::bioemu2::Chain c;
    c.id = "A"; c.kind = "protein"; c.sequence = seq;
    c.hasUnpaired = true;
    c.unpairedMsa = makeA3m(seq, 4500, 0.08, 0.05, 0, false, false, false, 102);
    job.chains.push_back(c);

    lf::bioemu2::Features Fref, Fopt;
    int Tref = 0, Topt = 0;
    auto iref = buildChainInfo(Fref, job, dummyCcd, Tref);
    auto iopt = buildChainInfo(Fopt, job, dummyCcd, Topt);
    auto t0 = Clock::now();
    refMsaFeatures(Fref, iref, Tref);
    auto t1 = Clock::now();
    lf::bioemu2::msaFeatures(Fopt, iopt, Topt);
    auto t2 = Clock::now();
    requireSameFeatures(Fref, Fopt, "bench_monomer_400x4092");
    double rMs = elapsedMs(t0, t1), oMs = elapsedMs(t1, t2);
    std::printf("BENCH monomer 400aa x 4092:     ref=%.2f ms  opt=%.2f ms  speedup=%.2fx\n",
                rMs, oMs, rMs / oMs);
  }
  {
    std::string sA = makeSeq(300, 201), sB = makeSeq(250, 202);
    lf::bioemu2::Job job;
    lf::bioemu2::Chain a; a.id = "A"; a.kind = "protein"; a.sequence = sA;
    a.hasPaired = true; a.pairedMsa = makeA3m(sA, 2000, 0.08, 0.05, 0, false, false, false, 203);
    a.hasUnpaired = true; a.unpairedMsa = makeA3m(sA, 4500, 0.08, 0.05, 80, false, false, false, 204);
    lf::bioemu2::Chain b; b.id = "B"; b.kind = "protein"; b.sequence = sB;
    b.hasPaired = true; b.pairedMsa = makeA3m(sB, 2000, 0.08, 0.05, 0, false, false, false, 205);
    b.hasUnpaired = true; b.unpairedMsa = makeA3m(sB, 4500, 0.08, 0.05, 80, false, false, false, 206);
    job.chains = {a, b};

    lf::bioemu2::Features Fref, Fopt;
    int Tref = 0, Topt = 0;
    auto iref = buildChainInfo(Fref, job, dummyCcd, Tref);
    auto iopt = buildChainInfo(Fopt, job, dummyCcd, Topt);
    auto t0 = Clock::now();
    refMsaFeatures(Fref, iref, Tref);
    auto t1 = Clock::now();
    lf::bioemu2::msaFeatures(Fopt, iopt, Topt);
    auto t2 = Clock::now();
    requireSameFeatures(Fref, Fopt, "bench_heterodimer_550x4092");
    double rMs = elapsedMs(t0, t1), oMs = elapsedMs(t1, t2);
    std::printf("BENCH heterodimer 300+250aa:    ref=%.2f ms  opt=%.2f ms  speedup=%.2fx\n",
                rMs, oMs, rMs / oMs);
  }
  return 0;
}
