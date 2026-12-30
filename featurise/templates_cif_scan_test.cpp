// Compare host template row counting against the scalar reader at block boundaries.
#include "templates.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
// Reference scalar checkTemplateCif (exact copy of d798c4f algorithm).
static std::string refCheckTemplateCif(std::string_view text) {
  const size_t n = text.size();
  auto eol = [](char c) { return c == '\n' || c == '\r'; };
  auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  size_t width = 0, used = 0;
  bool headers = false;
  auto endLoop = [&]() -> std::string {
    if (used)
      return "Incomplete template mmCIF loop row: " + std::to_string(used) +
             " of " + std::to_string(width) + " values";
    width = 0;
    headers = false;
    return "";
  };
  for (size_t i = 0; i < n;) {
    const char c = text[i];
    if (space(c)) { ++i; continue; }
    if (c == '#') {
      while (i < n && !eol(text[i])) ++i;
      continue;
    }
    if (c == ';' && (i == 0 || eol(text[i - 1]))) {
      ++i;
      while (i < n && !(text[i] == ';' && eol(text[i - 1]))) ++i;
      if (i == n) return "Unterminated template mmCIF semicolon field";
      ++i;
    } else if (c == '\'' || c == '"') {
      ++i;
      while (i < n && !eol(text[i]) && !(text[i] == c && (i + 1 == n || space(text[i + 1])))) ++i;
      if (i == n || eol(text[i])) return "Unterminated template mmCIF quote";
      ++i;
    } else {
      const size_t start = i++;
      while (i < n && !space(text[i])) ++i;
      if (c == '_') {
        if (headers) ++width;
        else { auto e = endLoop(); if (!e.empty()) return e; }
        continue;
      }
      if (i - start >= 5 && (text[start + 4] == '_' || i - start == 7)) {
        const auto token = text.substr(start, i - start);
        const bool loop = lf::cif_detail::ciEq(token, "loop_");
        if (loop || lf::cif_detail::ciEq(token, "stop_") || lf::cif_detail::ciEq(token, "global_") ||
            lf::cif_detail::ciStartsWith(token, "data_") || lf::cif_detail::ciStartsWith(token, "save_")) {
          auto e = endLoop();
          if (!e.empty()) return e;
          headers = loop;
          continue;
        }
      }
    }
    headers = false;
    if (width && ++used == width) used = 0;
  }
  return endLoop();
}

static std::string runCheckTemplateCif(std::string_view text) {
  try {
    lf::cif_detail::checkTemplateCif(text);
    return "";
  } catch (const std::exception& e) {
    return e.what();
  }
}

static void testCheckTemplateCifParity() {
  // 1. Exhaustive alignment sweep across 16/32/64-byte SIMD chunk boundaries for every special construct.
  const std::string hdr =
      "data_one\nloop_\n_a.c1\n_a.c2\n_a.c3\n_a.c4\n_a.c5\n_a.c6\n";
  const std::vector<std::string> payloads = {
      "ATOM 1 N ALA A 1\nATOM 2 CA ALA A 1\n",
      "ATOM 1 N ALA A 1\nATOM 2 CA ALA A\n",
      "ATOM 1 C1' ALA A 1\nATOM 2 'O5''' ALA A 1\n",
      "ATOM 1 'unterminated ALA A 1\n",
      "ATOM 1 \"unterminated ALA A 1\n",
      "ATOM 1 N ALA A 1\n;multiline\ndata_fake\n;\n1 2 3 4 5\n",
      "ATOM 1 N ALA A 1\n;unterminated\n# still text\n",
      "ATOM 1 N ALA A 1\nloop_\n_b.x\n_b.y\n10 20\n30\n",
      "ATOM 1 N ALA A 1\nstop_\n",
      "ATOM 1 N ALA A 1\nGLOBAL_\n",
      "ATOM 1 N ALA A 1\nsave_foo\n",
      "ATOM 1 N ALA A 1\n# comment with 'quote and _tag\nATOM 2 CA ALA A 2\n",
      "ATOM 1 N ALA A 1\r;semi after cr\r;\r1 2 3 4 5\r",
      "ATOM 1 foo#bar ALA A 1\nATOM 2 bar_baz ALA A 2\n",
      "ATOM 1 N ALA A 1\n_single.tag val\n",
      "ATOM 1 N ALA A 1\nATOM 2 CA",
  };
  int checks = 0;
  for (int pad = 0; pad <= 72; ++pad) {
    const std::string prefix(pad, ' ');
    for (const auto& body : payloads) {
      std::string doc = hdr + prefix + body;
      const std::string ref = refCheckTemplateCif(doc);
      const std::string got = runCheckTemplateCif(doc);
      if (ref != got) {
        std::fprintf(stderr, "FAIL checkTemplateCif pad=%d:\n  ref=%s\n  got=%s\n", pad, ref.c_str(), got.c_str());
        std::exit(1);
      }
      ++checks;
    }
  }
  // 2. Randomized fuzzing including mid-chunk keywords, quotes, NUL bytes, and truncated tails.
  std::mt19937 rng(20261229u);
  const std::vector<std::string> toks = {
      "ATOM", "123", "1.234", "-5.678", "ALA", "C1'", "A_1", "'q1'", "\"q2\"",
      "#cmt\n", "loop_", "stop_", "global_", "data_x", "save_y", "_t.a", "a#b",
      "\n;txt\n;\n", " ", "   ", "\t", "\r\n", "\n"
  };
  for (int trial = 0; trial < 250; ++trial) {
    std::string doc = hdr;
    const int nTok = 20 + (int)(rng() % 90);
    for (int k = 0; k < nTok; ++k) {
      doc += toks[rng() % toks.size()];
      if (rng() % 3 != 0) doc.push_back(' ');
    }
    if (trial % 7 == 0 && !doc.empty()) doc[rng() % doc.size()] = '\0';
    for (int cut = 0; cut < 3; ++cut) {
      const size_t len = cut == 0 ? doc.size() : (size_t)(rng() % (doc.size() + 1));
      std::string_view sv(doc.data(), len);
      const std::string ref = refCheckTemplateCif(sv);
      const std::string got = runCheckTemplateCif(sv);
      if (ref != got) {
        std::fprintf(stderr, "FAIL checkTemplateCif fuzz trial=%d cut=%d:\n  ref=%s\n  got=%s\n",
                     trial, cut, ref.c_str(), got.c_str());
        std::exit(1);
      }
      ++checks;
    }
  }
  std::printf("  checkTemplateCif differential parity: %d cases OK\n", checks);
}
}  // namespace

int main() {
  testCheckTemplateCifParity();
  return 0;
}
