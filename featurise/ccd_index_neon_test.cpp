// Bit-exact parity and throughput benchmark for parallel SIMD/NEON CCD indexing (featurise/ccd.h).
// clang++ -std=c++17 -O2 -Wall -Wextra -Ifeaturise featurise/ccd_index_neon_test.cpp -o /tmp/ccd_index_neon_test && /tmp/ccd_index_neon_test
#include "ccd.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void assertSameIndex(const char* tag, const char* data, size_t size,
                            const lf::CcdBlockIndex& a, const lf::CcdBlockIndex& b,
                            const std::vector<std::string>& codes) {
  if (a.count != b.count || a.slots.size() != b.slots.size()) {
    std::fprintf(stderr, "FAIL %s: CcdBlockIndex size mismatch (count %zu vs %zu)\n", tag, a.count, b.count);
    std::exit(1);
  }
  for (size_t i = 0; i < a.slots.size(); ++i) {
    const auto& x = a.slots[i];
    const auto& y = b.slots[i];
    if (x.start != y.start || x.end != y.end || x.inlineKey != y.inlineKey ||
        x.nameLen != y.nameLen || x.hash != y.hash) {
      std::fprintf(stderr, "FAIL %s: slot %zu mismatch\n", tag, i);
      std::exit(1);
    }
  }
  for (const auto& code : codes) {
    size_t sa = 0, ea = 0, sb = 0, eb = 0;
    const bool fa = a.find(data, size, code, sa, ea);
    const bool fb = b.find(data, size, code, sb, eb);
    if (fa != fb || sa != sb || ea != eb) {
      std::fprintf(stderr, "FAIL %s: lookup mismatch for '%s'\n", tag, code.c_str());
      std::exit(1);
    }
  }
}

int main() {
  // 1. Adversarial boundary & multiline semicolon parity across all 64 alignment offsets and thread counts 1..16.
  {
    const auto& stdTexts = lf::standardComponentTexts();
    std::string body;
    std::vector<std::string> codes = {"FAKE", "INDENTED", "SEMI1", "SEMI2", "DUP", "TAIL"};
    for (const auto& kv : stdTexts) {
      codes.push_back(kv.first);
      body += kv.second;
      if (body.back() != '\n') body += '\n';
    }
    body += "data_SEMI1\n_chem_comp.id SEMI1\n_chem_comp.name\n;\ndata_FAKE\n ;not_col0\nstill inside multiline\n;\n";
    const size_t dupFirstRel = body.size();
    body += "data_DUP\n_chem_comp.id DUP\n_chem_comp.name 'first'\n";
    body += "data_SEMI2\n_chem_comp.id SEMI2\n;\n;\n  data_INDENTED\n";
    const size_t dupSecondRel = body.size();
    body += "data_DUP\n_chem_comp.id DUP\n_chem_comp.name 'second_wins'\n";
    const size_t tailRel = body.size();
    body += "data_TAIL\n_chem_comp.id TAIL\ndata_";  // truncated trailing "data_" with empty code

    auto assertExpectedSemantics = [&](const char* tag, const std::string& buf, size_t pad, const lf::CcdBlockIndex& idx) {
      size_t s = 0, e = 0;
      if (idx.find(buf.data(), buf.size(), "FAKE", s, e) || idx.find(buf.data(), buf.size(), "INDENTED", s, e)) {
        std::fprintf(stderr, "FAIL %s: unexpected FAKE or INDENTED hit at pad=%zu\n", tag, pad);
        std::exit(1);
      }
      if (!idx.find(buf.data(), buf.size(), "SEMI1", s, e) || !idx.find(buf.data(), buf.size(), "SEMI2", s, e)) {
        std::fprintf(stderr, "FAIL %s: missing SEMI1 or SEMI2 at pad=%zu\n", tag, pad);
        std::exit(1);
      }
      if (!idx.find(buf.data(), buf.size(), "DUP", s, e) || s != pad + dupSecondRel || s == pad + dupFirstRel) {
        std::fprintf(stderr, "FAIL %s: DUP did not resolve to second occurrence at pad=%zu (got %zu, expected %zu)\n",
                     tag, pad, s, pad + dupSecondRel);
        std::exit(1);
      }
      if (!idx.find(buf.data(), buf.size(), "TAIL", s, e) || s != pad + tailRel) {
        std::fprintf(stderr, "FAIL %s: TAIL missing or wrong offset at pad=%zu (got %zu, expected %zu)\n",
                     tag, pad, s, pad + tailRel);
        std::exit(1);
      }
    };

    for (size_t pad = 0; pad < 65; ++pad) {
      std::string buf(pad, '#');
      if (pad > 0) buf.back() = '\n';
      buf += body;
      const auto ref = lf::detail::ccdIndexBuffer(buf.data(), buf.size(), 1, /*forceScalar=*/true);
      assertExpectedSemantics("ref_semantics", buf, pad, ref);
      for (size_t th : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(7), size_t(13), size_t(16)}) {
        const auto simd = lf::detail::ccdIndexBuffer(buf.data(), buf.size(), th, /*forceScalar=*/false);
        assertExpectedSemantics("simd_semantics", buf, pad, simd);
        assertSameIndex("boundary_sweep", buf.data(), buf.size(), ref, simd, codes);
      }
    }
  }

  // 2. Large 48 MB synthetic CCD corpus benchmark (scalar vs SIMD, 1-thread and multi-thread).
  std::string big;
  const size_t nComps = 12000;
  big.reserve(48u << 20);
  std::vector<std::string> sampleCodes;
  for (size_t i = 0; i < nComps; ++i) {
    char id[16];
    std::snprintf(id, sizeof(id), "L%04zu", i);
    if (i % 97 == 0) sampleCodes.emplace_back(id);
    big += "data_";
    big += id;
    big += "\n#\n_chem_comp.id ";
    big += id;
    big += "\n_chem_comp.name\n;\nSynthetic multi-line description for ";
    big += id;
    if (i % 17 == 0) big += "\ndata_IGNORED_INSIDE_SEMI";
    big += "\n;\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
           "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
           "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n";
    for (int a = 0; a < 42; ++a) {
      char row[96];
      std::snprintf(row, sizeof(row), "%s C%02d C %6.3f %6.3f %6.3f\n", id, a, a * 1.31, (a % 5) * 0.77, (a % 3) * -0.52);
      big += row;
    }
  }
  sampleCodes.emplace_back("IGNORED_INSIDE_SEMI");

  const auto ref1 = lf::detail::ccdIndexBuffer(big.data(), big.size(), 1, true);
  const auto simd1 = lf::detail::ccdIndexBuffer(big.data(), big.size(), 1, false);
  const auto simdMt = lf::detail::ccdIndexBuffer(big.data(), big.size(), 0, false);
  assertSameIndex("big_1t", big.data(), big.size(), ref1, simd1, sampleCodes);
  assertSameIndex("big_mt", big.data(), big.size(), ref1, simdMt, sampleCodes);

  auto medianMs = [&](size_t threads, bool scalar) {
    std::vector<double> times;
    for (int r = 0; r < 7; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      auto idx = lf::detail::ccdIndexBuffer(big.data(), big.size(), threads, scalar);
      auto t1 = std::chrono::steady_clock::now();
      if (idx.count != nComps) std::abort();
      times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
  };

  const double s1 = medianMs(1, true);
  const double n1 = medianMs(1, false);
  const double smt = medianMs(0, true);
  const double nmt = medianMs(0, false);

  std::printf("PASS ccd_index_neon_test (LF_CCD_NEON=%d, LF_CCD_AVX2=%d, %.2f MiB, %zu blocks)\n",
              LF_CCD_NEON, LF_CCD_AVX2, big.size() / (1024.0 * 1024.0), ref1.count);
  std::printf("  1-thread:     scalar %7.2f ms -> SIMD %7.2f ms (%.2fx)\n", s1, n1, s1 / n1);
  std::printf("  multi-thread: scalar %7.2f ms -> SIMD %7.2f ms (%.2fx, %.2fx vs 1T scalar)\n",
              smt, nmt, smt / nmt, s1 / nmt);
  return 0;
}
