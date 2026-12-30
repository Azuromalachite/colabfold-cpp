/* Regression tests for EOF null-deref/OOB and opening-quote guards in
 * featurise/json.h (JsonReader::readNumber() and JsonReader::readString()).
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -I. -Ifeaturise \
 *     featurise/json_reader_eof_safety_test.cpp -o /tmp/jr_eof && /tmp/jr_eof
 */
#include "json.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class F>
void expectThrows(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  require(false, msg);
}

}  // namespace

int main() {
  // 1. JsonReader::readNumber() at EOF on empty (null-data) view and sub-view with trailing '-'.
  {
    lf::JsonReader rEmpty(std::string_view{});
    expectThrows([&] { (void)rEmpty.readNumber(); }, "readNumber() on empty view must throw, not deref null");

    const std::string backing = "1-2";
    lf::JsonReader rSub(std::string_view(backing.data(), 1));
    rSub.setPos(1);
    expectThrows([&] { (void)rSub.readNumber(); }, "readNumber() at sub-view EOF must throw");
    require(rSub.pos() == 1, "readNumber() at EOF must not read or advance past view end");

    // Control: valid numbers still parse cleanly.
    lf::JsonReader rOk("-42.5");
    require(rOk.readNumber() == -42.5, "valid negative number");
  }
  std::printf("PASS JsonReader::readNumber EOF guard\n");

  // 2. JsonReader::readString() at EOF (null-pointer offset UB) and non-quoted text
  {
    lf::JsonReader rEmpty(std::string_view{});
    expectThrows([&] { (void)rEmpty.readString(); }, "readString() on empty view must throw without null-offset UB");

    lf::JsonReader rNoQuote("xhello\"");
    expectThrows([&] { (void)rNoQuote.readString(); }, "readString() on non-quoted text must throw");

    // Control: valid strings (empty, plain, escaped) still parse cleanly.
    lf::JsonReader rOk("\"hello\\nworld\"");
    require(rOk.readString() == "hello\nworld", "valid escaped JSON string");
    lf::JsonReader rEmptyStr("\"\"");
    require(rEmptyStr.readString().empty(), "empty JSON string");
  }
  std::printf("PASS JsonReader::readString EOF & opening-quote guard\n");
  return 0;
}
