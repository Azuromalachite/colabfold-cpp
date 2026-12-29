// Differential parity & edge-case test comparing streaming strict lf::input::cif()
// against the original tokenize(strict=true) + validate + parseBlockFromTokens path.
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//       -I. -Ifeaturise -Irfd4p/featurise featurise/cif_strict_perf_parity_test.cpp -pthread -o /tmp/cif_strict_pp && /tmp/cif_strict_pp
#include "input_files.h"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace lf::input;

namespace {

Block referenceCif(const std::string& text) {
  auto tokens = rfd4p::cif::tokenize(text, true);
  size_t blocks = 0, i = 0;
  std::unordered_set<std::string_view> fields;
  auto control = [](const auto& t) {
    return !t.quoted && (t.value == "loop_" || t.value == "stop_" || t.value == "global_" ||
                         t.value.rfind("data_", 0) == 0 || t.value.rfind("save_", 0) == 0 || t.value.rfind("_", 0) == 0);
  };
  auto header = [&](const std::string& h) {
    if (h.find('.') == std::string::npos || !fields.emplace(h).second)
      throw std::runtime_error("Invalid or duplicate CIF field " + h);
  };
  while (i < tokens.size()) {
    const auto& t = tokens[i++];
    if (!t.quoted && t.value.rfind("data_", 0) == 0) { ++blocks; continue; }
    if (!blocks) throw std::runtime_error("Expected a CIF data block before " + t.value);
    if (!t.quoted && t.value == "loop_") {
      size_t width = 0;
      while (i < tokens.size() && !tokens[i].quoted && tokens[i].value.rfind("_", 0) == 0) {
        header(tokens[i++].value); ++width;
      }
      size_t count = 0;
      while (i < tokens.size() && !control(tokens[i])) { ++i; ++count; }
      if (!width || !count || count % width) throw std::runtime_error("Incomplete CIF loop");
    } else if (!t.quoted && t.value.rfind("_", 0) == 0) {
      header(t.value);
      if (i == tokens.size() || control(tokens[i])) throw std::runtime_error("Missing CIF value for " + t.value);
      ++i;
    } else {
      throw std::runtime_error("Unexpected CIF token " + t.value);
    }
  }
  if (blocks != 1) throw std::runtime_error("Folding input must contain exactly one CIF data block");
  return rfd4p::cif::parseBlockFromTokens(std::move(tokens));
}

void checkCase(const std::string& label, const std::string& text) {
  bool refOk = false, optOk = false;
  Block refB, optB;
  std::string refErr, optErr;
  try { refB = referenceCif(text); refOk = true; } catch (const std::exception& e) { refErr = e.what(); }
  try { optB = cif(text); optOk = true; } catch (const std::exception& e) { optErr = e.what(); }
  if (refOk != optOk) {
    throw std::runtime_error(label + ": ok mismatch ref=" + std::to_string(refOk) + " opt=" + std::to_string(optOk) +
                             " refErr='" + refErr + "' optErr='" + optErr + "'");
  }
  if (refOk) {
    if (optB != refB) throw std::runtime_error(label + ": block mismatch");
  } else {
    if (optErr != refErr) {
      throw std::runtime_error(label + ": error mismatch ref='" + refErr + "' opt='" + optErr + "'");
    }
  }
}

}  // namespace

int main() {
  try {
    checkCase("valid_basic", "data_x\n_a.b 1\nloop_\n_c.d\n_c.e\n1 2\n3 4\n");
    checkCase("valid_crlf_comments", "data_x\r\n# comment\r\n_a.b 'hello world'\r\nloop_\r\n_c.d\r\n_c.e\r\n1\t2 # tail\r\n3 4\r\n");
    checkCase("valid_multiline", "data_x\n_a.note\n;line1\ndata_fake\n;\nloop_\n_c.d\n_c.e\n;v1\n; '_tag'\n");
    checkCase("valid_multiline_crlf", "data_x\r\n_a.note\r\n;l1\r\nl2\r\n;\r\n");
    checkCase("valid_wrapped_loop", "data_x\nloop_\n_c.d\n_c.e\n1\n2\n3\n4");
    checkCase("valid_quoted_control", "data_x\n_a.b 'data_y'\n_a.c \"loop_\"\n_a.d '_x.y'\n");
    checkCase("valid_internal_quote", "data_x\n_a.b 'it's ok'\n_a.c \"a\"b\"\n");
    checkCase("valid_case_upper", "DATA_X\nLOOP_\n_C.D\n_C.E\n1 2\n");
    checkCase("valid_plain_then_quoted", "data_x\nloop_\n_c.d\n_c.e\n1 2\n3 4\n5 '6 7'\n8 9\n");
    checkCase("valid_plain_underscore_mid", "data_x\nloop_\n_c.d\n_c.e\nabcd_ef ghij_kl\n1 2\n");
    checkCase("valid_msa_paths_case", "data_x\n_msa_paths_by_chain_id.A foo.a3m\n_msa_paths_by_chain_id.B bar.a3m\n");
    checkCase("valid_empty_quote", "data_x\n_a.b ''\n_a.c \"\"\n");

    // Malformed / strict refusal cases
    checkCase("err_empty", "");
    checkCase("err_comment_only", "# only comment\n");
    checkCase("err_two_blocks", "data_a\n_x.y 1\ndata_b\n_x.z 2\n");
    checkCase("err_two_blocks_dup", "data_a\n_x.y 1\ndata_b\n_x.y 2\n");
    checkCase("err_before_data", "_x.y 1\ndata_a\n");
    checkCase("err_no_dot_scalar", "data_a\n_xy 1\n");
    checkCase("err_no_dot_loop", "data_a\nloop_\n_xy\n1\n");
    checkCase("err_dup_case_exact", "data_a\n_x.y 1\n_x.y 2\n");
    checkCase("err_dup_case_ci", "data_a\n_x.y 1\n_x.Y 2\n");
    checkCase("err_loop_empty_hdr", "data_a\nloop_\n");
    checkCase("err_loop_no_vals", "data_a\nloop_\n_x.y\n_x.z\n");
    checkCase("err_loop_ragged", "data_a\nloop_\n_x.y\n_x.z\n1 2\n3\n");
    checkCase("err_loop_ragged_data", "data_a\nloop_\n_x.y\n_x.z\n1 data_b\n");
    checkCase("err_scalar_eof", "data_a\n_x.y\n");
    checkCase("err_scalar_tag", "data_a\n_x.y _x.z\n");
    checkCase("err_scalar_loop", "data_a\n_x.y loop_\n");
    checkCase("err_scalar_data", "data_a\n_x.y data_b\n");
    checkCase("err_scalar_stop", "data_a\n_x.y stop_\n");
    checkCase("err_scalar_global", "data_a\n_x.y global_\n");
    checkCase("err_scalar_save", "data_a\n_x.y save_foo\n");
    checkCase("err_unexpected_word", "data_a\nbare\n");
    checkCase("err_unexpected_save", "data_a\nsave_foo\n");
    checkCase("err_unexpected_global", "data_a\nglobal_\n");
    checkCase("err_unexpected_stop", "data_a\nstop_\n");
    checkCase("err_unterm_sq", "data_a\n_x.y 'abc\n");
    checkCase("err_unterm_dq", "data_a\n_x.y \"abc\n");
    checkCase("err_unterm_semi", "data_a\n_x.y\n;abc\ndef\n");
    checkCase("err_loop_extra_col", "data_a\nloop_\n_x.y\n_x.z\n1 2\n3 4 5\n");

    std::cout << "cif_strict_perf_parity_test: ok\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
