#include "json.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

int main() {
  // Moderate nesting within limit parses cleanly.
  {
    std::string ok(128, '[');
    ok.append(128, ']');
    lf::Json v = lf::parseJson(ok);
    assert(v.isArray());
  }

  // Deeply nested arrays/objects must throw instead of overflowing the stack.
  {
    std::string deepArr(100000, '[');
    deepArr.append(100000, ']');
    bool threw = false;
    try {
      (void)lf::parseJson(deepArr);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("depth") != std::string::npos;
    }
    assert(threw);
  }
  {
    std::string deepObj;
    for (int i = 0; i < 400; ++i) deepObj += "{\"a\":";
    deepObj += "1";
    deepObj.append(400, '}');
    bool threw = false;
    try {
      (void)lf::parseJson(deepObj);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("depth") != std::string::npos;
    }
    assert(threw);
  }

  std::printf("json_depth_test: ok\n");
  return 0;
}
