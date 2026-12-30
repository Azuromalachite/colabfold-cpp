// Standalone parity and paired ABBA benchmark for featurise/chai_msa.h.
// Compile with: c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise -I. featurise/chai_msa_perf_parity_test.cpp
#include "chai_msa.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
  const auto* p = (const unsigned char*)data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t fnv1aStr(uint64_t h, std::string_view s) {
  const size_t n = s.size();
  h = fnv1a(h, &n, sizeof(n));
  return fnv1a(h, s.data(), n);
}

void refTokeniseExactBytes(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  static const std::array<int8_t, 256> lut = [] {
    std::array<int8_t, 256> t;
    t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[(size_t)c] = 20;
    const char* prot = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) t[(unsigned char)prot[i]] = (int8_t)i;
    t[(unsigned char)'-'] = (int8_t)lf::MSA_GAP;
    return t;
  }();
  size_t out = 0;
  int lower = 0;
  for (unsigned char ch : row) {
    const int8_t code = lut[ch];
    if (code >= 0) {
      if (out >= width) return;
      tokOut[out] = (uint8_t)code;
      delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
      ++out;
      lower = 0;
    } else if (ch >= 'a' && ch <= 'z') {
      ++lower;
    }
  }
  while (out < width) {
    tokOut[out] = (uint8_t)lf::MSA_GAP;
    delOut[out] = 0;
    ++out;
  }
}

void refTokeniseUnbounded(std::string_view row, std::vector<int>& tokOut, std::vector<int>& delOut) {
  static const std::array<int8_t, 256> lut = [] {
    std::array<int8_t, 256> t;
    t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[(size_t)c] = 20;
    const char* prot = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) t[(unsigned char)prot[i]] = (int8_t)i;
    t[(unsigned char)'-'] = (int8_t)lf::MSA_GAP;
    return t;
  }();
  tokOut.clear();
  delOut.clear();
  int lower = 0;
  for (unsigned char ch : row) {
    const int8_t code = lut[ch];
    if (code >= 0) {
      tokOut.push_back((int)code);
      delOut.push_back(std::min(lower, 255));
      lower = 0;
    } else if (ch >= 'a' && ch <= 'z') {
      ++lower;
    }
  }
}

void testTokeniseParity() {
  // All byte values 0x00..0xFF at offsets covering 8-byte scalar fast path and 32-byte AVX2 path.
  for (size_t offset : {0UL, 1UL, 7UL, 8UL, 9UL, 15UL, 31UL, 32UL, 33UL}) {
    for (int ch = 0; ch < 256; ++ch) {
      std::string row(offset, 'A');
      row.push_back((char)(unsigned char)ch);
      row.append("ACDEFGHIKLMNPQRSTVWY-BJOUXZ");
      for (size_t width : std::initializer_list<size_t>{0, 1, 7, 8, offset + 10, offset + 40, offset + 80}) {
        std::vector<uint8_t> gt(width, 0xEE), gd(width, 0xEE), rt(width, 0xEE), rd(width, 0xEE);
        lf::chai_detail::chaiTokeniseExactBytes(row, width, gt.data(), gd.data());
        refTokeniseExactBytes(row, width, rt.data(), rd.data());
        require(gt == rt && gd == rd, "chaiTokeniseExactBytes byte parity");

        std::vector<uint8_t> bt, bd;
        lf::chai_detail::chaiTokeniseBytes(row, (long)width, bt, bd);
        require(bt == rt && bd == rd, "chaiTokeniseBytes bounded parity");

        lf::ChaiRow cr = lf::chaiTokenise(row, (long)width);
        require(cr.tokens.size() == width && cr.deletions.size() == width, "chaiTokenise width");
        for (size_t k = 0; k < width; ++k) {
          require(cr.tokens[k] == (int)rt[k] && cr.deletions[k] == (int)rd[k], "chaiTokenise bounded parity");
        }
      }
      std::vector<int> ut, ud;
      refTokeniseUnbounded(row, ut, ud);
      std::vector<uint8_t> bt, bd;
      lf::chai_detail::chaiTokeniseBytes(row, -1, bt, bd);
      require(bt.size() == ut.size() && bd.size() == ud.size(), "chaiTokeniseBytes unbounded size");
      for (size_t k = 0; k < ut.size(); ++k) {
        require((int)bt[k] == ut[k] && (int)bd[k] == ud[k], "chaiTokeniseBytes unbounded parity");
      }
      lf::ChaiRow cr = lf::chaiTokenise(row, -1);
      require(cr.tokens == ut && cr.deletions == ud, "chaiTokenise unbounded parity");
    }
  }

  // >255-byte lowercase insertion run must clamp cleanly to 255 in all three entry points.
  std::string longIns = "ACDEFGHIK" + std::string(310, 'g') + "LMNPQRSTVWY" + std::string(280, 'a');
  for (size_t w : {10UL, 20UL, 30UL, 64UL}) {
    std::vector<uint8_t> gt(w), gd(w), rt(w), rd(w);
    lf::chai_detail::chaiTokeniseExactBytes(longIns, w, gt.data(), gd.data());
    refTokeniseExactBytes(longIns, w, rt.data(), rd.data());
    require(gt == rt && gd == rd, "long insertion exact parity");
    lf::ChaiRow cr = lf::chaiTokenise(longIns, (long)w);
    for (size_t k = 0; k < w; ++k) {
      require(cr.tokens[k] == (int)rt[k] && cr.deletions[k] == (int)rd[k], "long insertion chaiTokenise parity");
    }
  }

  // Random fuzz across mixed clean / inserted / unknown-symbol strings.
  std::mt19937_64 rng(42);
  const char alphabet[] = "ACDEFGHIKLMNPQRSTVWYBJOUXZ-acdefghiklmnpqrstvwy.!0* ";
  for (int trial = 0; trial < 200; ++trial) {
    const size_t len = (size_t)(rng() % 180);
    std::string row(len, 'A');
    for (size_t i = 0; i < len; ++i) row[i] = alphabet[rng() % (sizeof(alphabet) - 1)];
    const size_t w = (size_t)(rng() % 120);
    std::vector<uint8_t> gt(w), gd(w), rt(w), rd(w);
    lf::chai_detail::chaiTokeniseExactBytes(row, w, gt.data(), gd.data());
    refTokeniseExactBytes(row, w, rt.data(), rd.data());
    require(gt == rt && gd == rd, "fuzz chaiTokeniseExactBytes parity");
  }
}

void testRecordsParity() {
  const std::string text =
      "  \r\n"
      ">h1\tmeta\r\n"
      "  ACDEFGHIK  \r\n"
      "LMNPQRSTVWY\n"
      ">empty_header_no_seq\n"
      ">h2\n"
      "a-b-C\r\n"
      "\t\n"
      "DEF";
  const auto recs = lf::chaiRecords(text);
  require(recs.size() == 2, "chaiRecords count");
  require(recs[0] == "ACDEFGHIKLMNPQRSTVWY", "chaiRecords[0]");
  require(recs[1] == "a-b-CDEF", "chaiRecords[1]");

  const auto hrecs = lf::chaiHeadedRecords(text);
  require(hrecs.size() == 2, "chaiHeadedRecords count");
  require(hrecs[0].header == "h1\tmeta" && hrecs[0].row == "ACDEFGHIKLMNPQRSTVWY", "chaiHeadedRecords[0]");
  require(hrecs[1].header == "h2" && hrecs[1].row == "a-b-CDEF", "chaiHeadedRecords[1]");

  require(lf::chaiRecords("").empty(), "chaiRecords empty");
  require(lf::chaiHeadedRecords("").empty(), "chaiHeadedRecords empty");
}

lf::Batch makeBatch(const std::vector<int>& chainWidths, int ligTokens, const std::vector<int>& extraAsym = {}) {
  lf::Batch b;
  int total = 0;
  for (int w : chainWidths) total += w;
  total += ligTokens;
  b.tokens = total;
  b.asymId.reserve((size_t)total);
  b.residueIndex.reserve((size_t)total);
  b.isLigand.assign((size_t)total, 0);
  b.seqMask.assign((size_t)total, 1);
  b.profile.assign((size_t)total * lf::RESTYPES, 0.0f);
  b.deletionMean.assign((size_t)total, 0.0f);
  int t = 0;
  for (size_t c = 0; c < chainWidths.size(); ++c) {
    for (int k = 0; k < chainWidths[c]; ++k, ++t) {
      b.asymId.push_back((int)c + 1);
      b.residueIndex.push_back(k + 1);
    }
  }
  for (int k = 0; k < ligTokens; ++k, ++t) {
    b.asymId.push_back(extraAsym.empty() ? (int)chainWidths.size() + 1 : extraAsym[(size_t)k]);
    b.residueIndex.push_back(1);
    b.isLigand[(size_t)t] = 1;
  }
  return b;
}

std::string makeSeq(int width, uint64_t seed) {
  std::mt19937_64 rng(seed);
  const char* aa = "ARNDCQEGHILKMFPSTWYV";
  std::string s((size_t)width, 'A');
  for (int i = 0; i < width; ++i) s[(size_t)i] = aa[rng() % 20];
  return s;
}

std::vector<std::string> makeRows(const std::string& query, int depth, double insProb, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const char* aa = "ARNDCQEGHILKMFPSTWYV-";
  const char* lo = "arndcqeghilkmfpstwyv";
  std::vector<std::string> rows;
  rows.reserve((size_t)depth);
  rows.push_back(query);
  for (int r = 1; r < depth; ++r) {
    std::string s;
    s.reserve(query.size() + 16);
    for (size_t i = 0; i < query.size(); ++i) {
      s.push_back((u(rng) < 0.25) ? aa[rng() % 21] : query[i]);
      if (insProb > 0.0 && u(rng) < insProb) s.push_back(lo[rng() % 20]);
    }
    rows.push_back(std::move(s));
  }
  return rows;
}

lf::ChaiFlatTable makeFlatTable(const std::vector<std::string>& rows) {
  lf::ChaiFlatTable tbl;
  tbl.rows.reserve(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    tbl.storage.push_back(rows[i]);
    lf::ChaiFlatRow fr;
    fr.seq = tbl.storage.back();
    fr.sourceSlot = (i == 0) ? 0 : 1;
    fr.keyInt = (int)i;
    tbl.rows.push_back(fr);
  }
  return tbl;
}

template <typename... Args>
std::vector<lf::ChaiFlatTable> vecOfFlat(lf::ChaiFlatTable t) {
  std::vector<lf::ChaiFlatTable> v;
  v.push_back(std::move(t));
  return v;
}

void verifyProfileWrapAndBatching() {
  // Serial path (< 262144 cells) with >256 rows so uint8 wraparound mod 256 is verified.
  {
    const int w = 48, depth = 300;
    std::string q = makeSeq(w, 101);
    q[0] = 'R';
    q[16] = q[17] = 'A';
    std::vector<std::string> rows;
    rows.reserve((size_t)depth);
    rows.push_back(q);
    for (int r = 1; r < depth; ++r) {
      std::string s = q;
      // A single repeated symbol normalises to 1 both with and without wrapping.
      s[0] = r % 256 ? 'A' : 'R';
      s[16] = "ARNDCQEGHILKMFPSTWYV"[r % 20];
      s[17] = "ARNDCQEGHILKMFPSTWYV"[r / 20];
      if (r % 3 == 0) s.insert(s.begin(), 'g');
      rows.push_back(std::move(s));
    }
    lf::Batch b = makeBatch({w}, 2);
    std::vector<lf::ChaiChain> chains{{q, "protein"}};
    std::vector<lf::ChaiFlatTable> tables = vecOfFlat(makeFlatTable(rows));
    const bool ok = lf::applyChaiMsaFlat(b, chains, tables, true);
    require(ok, "serial applyChaiMsaFlat returned true");

    // Verify column 0 independently (exact uint8 wraparound).
    int counts[lf::RESTYPES] = {};
    int64_t delSum = 0;
    std::vector<uint8_t> tk((size_t)w), dl((size_t)w);
    for (const auto& r : rows) {
      refTokeniseExactBytes(r, (size_t)w, tk.data(), dl.data());
      counts[tk[0]] += 1;
      delSum += dl[0];
    }
    long total = 0;
    for (int qv = 0; qv < lf::RESTYPES; ++qv) { counts[qv] %= 256; total += counts[qv]; }
    const double denom = (double)std::max(total, 1L);
    for (int qv = 0; qv < lf::RESTYPES; ++qv) {
      const float exp = (float)((double)counts[qv] / denom);
      require(std::memcmp(&b.profile[(size_t)qv], &exp, 4) == 0, "serial col0 exact uint8 wrap");
    }
    const float expDel = (float)((double)delSum / (double)depth);
    require(std::memcmp(&b.deletionMean[0], &expDel, 4) == 0, "serial delMean exact");

    // Ligand token profile must have 1.0f at index 20.
    for (int k = 0; k < lf::RESTYPES; ++k) {
      const float exp = (k == 20) ? 1.f : 0.f;
      require(b.profile[(size_t)w * lf::RESTYPES + (size_t)k] == exp, "ligand profile");
    }
  }

  // Three column tiles, including a partial tile, after quota and deduplication.
  {
    constexpr int w = 137, depth = 2049;
    static_assert(w * depth >= 262144 && depth <= 20 * 20 * 20);
    std::string q = makeSeq(w, 202);
    q.replace(1, 4, "AAAR");
    std::vector<std::string> rows;
    std::vector<unsigned> counts((size_t)w * lf::RESTYPES);
    std::vector<int64_t> sums(w);
    std::vector<uint8_t> tok(w), del(w);
    for (int r = 0; r < depth; ++r) {
      std::string row = q;
      // Encode the row in three visible columns. Lowercase runs alone would deduplicate.
      for (int i = 1, v = r; i <= 3; ++i, v /= 20) row[(size_t)i] = "ARNDCQEGHILKMFPSTWYV"[v % 20];
      row[4] = r % 256 ? 'A' : 'R';
      row.insert(w - 1, (size_t)(r % 257), 'g');
      row.insert(64, (size_t)(r % 3), 'a');
      row.insert(31, (size_t)(r % 2), 'g');
      refTokeniseExactBytes(row, w, tok.data(), del.data());
      for (int k = 0; k < w; ++k) {
        ++counts[(size_t)k * lf::RESTYPES + tok[k]];
        sums[k] += del[k];
      }
      rows.push_back(std::move(row));
    }
    lf::Batch b = makeBatch({w}, 3, {1, 2, 1});  // ligNeedsFix=true + interleaved asym ids!
    std::vector<lf::ChaiChain> chains{{q, "protein"}};
    std::vector<lf::ChaiFlatTable> tables = vecOfFlat(makeFlatTable(rows));
    const bool ok = lf::applyChaiMsaFlat(b, chains, tables, true);
    require(ok, "tiled applyChaiMsaFlat returned true");
    for (int k = 0; k < w; ++k) {
      const size_t base = (size_t)k * lf::RESTYPES;
      unsigned total = 0;
      for (int i = 0; i < lf::RESTYPES; ++i) total += counts[base + i] % 256;
      for (int i = 0; i < lf::RESTYPES; ++i) {
        const float expected = (float)((double)(counts[base + i] % 256) / std::max(1u, total));
        require(b.profile[base + i] == expected, "tiled profile after count wrap");
      }
      require(b.deletionMean[k] == (float)((double)sums[k] / depth), "tiled deletion mean");
    }
  }

  // Query-only alignment must return false and leave batch untouched.
  {
    const int w = 32;
    const std::string q = makeSeq(w, 303);
    lf::Batch b = makeBatch({w}, 0);
    b.profile[0] = 123.45f;
    std::vector<lf::ChaiChain> chains{{q, "protein"}};
    std::vector<lf::ChaiFlatTable> tables = vecOfFlat(makeFlatTable({q}));
    const bool ok = lf::applyChaiMsaFlat(b, chains, tables, true);
    require(!ok && b.profile[0] == 123.45f, "query-only returns false");
  }
}

uint64_t hashBatch(const lf::Batch& b) {
  uint64_t h = 14695981039346656037ULL;
  h = fnv1a(h, &b.sequences, sizeof(b.sequences));
  h = fnv1a(h, &b.tokens, sizeof(b.tokens));
  h = fnv1a(h, b.profile.data(), b.profile.size() * sizeof(float));
  h = fnv1a(h, b.deletionMean.data(), b.deletionMean.size() * sizeof(float));
  h = fnv1a(h, b.msa.data(), b.msa.size() * sizeof(int8_t));
  h = fnv1a(h, b.msaMask.data(), b.msaMask.size() * sizeof(uint8_t));
  h = fnv1a(h, b.deletionMatrix.data(), b.deletionMatrix.size() * sizeof(uint8_t));
  h = fnv1a(h, b.msaSource.data(), b.msaSource.size() * sizeof(int));
  h = fnv1a(h, b.msaPaired.data(), b.msaPaired.size() * sizeof(int));
  return h;
}

void runBench() {
  const std::string q512 = makeSeq(512, 11);
  const auto cleanRows = makeRows(q512, 4096, 0.0, 12);
  const auto insRows = makeRows(q512, 4096, 0.05, 13);
  const auto ins25Rows = makeRows(q512, 4096, 0.25, 14);

  auto wrapA3m = [](const std::vector<std::string>& rows) {
    std::string out;
    out.reserve(rows.size() * 540);
    for (size_t i = 0; i < rows.size(); ++i) {
      out += ">h" + std::to_string(i) + "\n";
      const auto& r = rows[i];
      for (size_t p = 0; p < r.size(); p += 80) {
        out.append(r, p, std::min<size_t>(80, r.size() - p));
        out.push_back('\n');
      }
    }
    return out;
  };
  const std::string wrappedA3m = wrapA3m(insRows);

  const std::string q200 = makeSeq(200, 21);
  const auto serRows = makeRows(q200, 400, 0.05, 22);
  std::vector<lf::ChaiFlatTable> serTables = vecOfFlat(makeFlatTable(serRows));

  const std::string q400 = makeSeq(400, 31);
  const auto tileRows = makeRows(q400, 1500, 0.05, 32);
  std::vector<lf::ChaiFlatTable> tileTables = vecOfFlat(makeFlatTable(tileRows));

  auto bench = [](const char* name, int reps, uint64_t hash, auto&& fn) {
    fn();  // warmup
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
      auto t0 = Clock::now();
      fn();
      auto t1 = Clock::now();
      t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    std::printf("BENCH %-30s median=%.4f ms hash=%016llx\n",
                name, t[reps / 2], (unsigned long long)hash);
  };

  std::vector<uint8_t> tok(512), del(512);
  auto benchTokExact = [&](const char* name, const std::vector<std::string>& rows) {
    uint64_t h = 14695981039346656037ULL;
    for (const auto& r : rows) {
      lf::chai_detail::chaiTokeniseExactBytes(r, 512, tok.data(), del.data());
      h = fnv1a(h, tok.data(), 512);
      h = fnv1a(h, del.data(), 512);
    }
    bench(name, 15, h, [&] {
      for (const auto& r : rows) lf::chai_detail::chaiTokeniseExactBytes(r, 512, tok.data(), del.data());
    });
  };
  benchTokExact("tokExact_clean_4096x512", cleanRows);
  benchTokExact("tokExact_ins05_4096x512", insRows);
  benchTokExact("tokExact_ins25_4096x512", ins25Rows);

  {
    uint64_t h = 14695981039346656037ULL;
    for (const auto& r : cleanRows) {
      lf::chai_detail::chaiTokeniseBytes(r, -1, tok, del);
      h = fnv1a(h, tok.data(), tok.size());
    }
    bench("tokBytes_unb_clean_4096x512", 15, h, [&] {
      for (const auto& r : cleanRows) lf::chai_detail::chaiTokeniseBytes(r, -1, tok, del);
    });
  }
  {
    uint64_t h = 14695981039346656037ULL;
    for (const auto& r : cleanRows) {
      lf::ChaiRow cr = lf::chaiTokenise(r, 512);
      h = fnv1a(h, cr.tokens.data(), cr.tokens.size() * sizeof(int));
      h = fnv1a(h, cr.deletions.data(), cr.deletions.size() * sizeof(int));
    }
    bench("chaiTokenise_clean_4096x512", 11, h, [&] {
      volatile int sink = 0;
      for (const auto& r : cleanRows) {
        lf::ChaiRow cr = lf::chaiTokenise(r, 512);
        sink += cr.tokens[0];
      }
      (void)sink;
    });
  }
  {
    uint64_t h = 14695981039346656037ULL;
    for (const auto& s : lf::chaiRecords(wrappedA3m)) h = fnv1aStr(h, s);
    bench("chaiRecords_wrap80_4096x512", 11, h, [&] {
      volatile size_t sz = lf::chaiRecords(wrappedA3m).size();
      (void)sz;
    });
  }
  {
    uint64_t h = 14695981039346656037ULL;
    for (const auto& r : lf::chaiHeadedRecords(wrappedA3m)) {
      h = fnv1aStr(h, r.header);
      h = fnv1aStr(h, r.row);
    }
    bench("chaiHeaded_wrap80_4096x512", 11, h, [&] {
      volatile size_t sz = lf::chaiHeadedRecords(wrappedA3m).size();
      (void)sz;
    });
  }
  {
    std::vector<lf::ChaiChain> chains{{q200, "protein"}};
    lf::Batch ref = makeBatch({200}, 2);
    require(lf::applyChaiMsaFlat(ref, chains, serTables, true), "bench serial");
    bench("applyFlat_serial_400x200", 11, hashBatch(ref), [&] {
      lf::Batch b = makeBatch({200}, 2);
      require(lf::applyChaiMsaFlat(b, chains, serTables, true), "bench serial");
    });
  }
  {
    std::vector<lf::ChaiChain> chains{{q400, "protein"}};
    lf::Batch ref = makeBatch({400}, 4);
    require(lf::applyChaiMsaFlat(ref, chains, tileTables, true), "bench tiled");
    bench("applyFlat_tiled_1500x400", 9, hashBatch(ref), [&] {
      lf::Batch b = makeBatch({400}, 4);
      require(lf::applyChaiMsaFlat(b, chains, tileTables, true), "bench tiled");
    });
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    runBench();
    return 0;
  }
  testTokeniseParity();
  testRecordsParity();
  verifyProfileWrapAndBatching();
  std::printf("chai_msa_perf_parity_test: ok\n");
  return 0;
}
