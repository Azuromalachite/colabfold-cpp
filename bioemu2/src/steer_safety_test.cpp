#include "potentials_yaml.h"
#include "steer.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
  // 1. groupedSoftmax with non-multiple size previously read/wrote past logw.end() (ASan heap OOB).
  {
    const std::vector<double> logw = {0.0, 1.0, 2.0, 0.5, 1.5};
    const auto out = be2steer::groupedSoftmax(logw, 3);
    assert(out.size() == 5);
    assert(std::fabs((out[0] + out[1] + out[2]) - 1.0) < 1e-12);
    assert(std::fabs((out[3] + out[4]) - 1.0) < 1e-12);

    bool threw = false;
    try { (void)be2steer::groupedSoftmax(logw, 0); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
  }

  // 2. Exponential schedule with large alpha previously returned NaN via exp(alpha) overflow.
  {
    be2steer::Param p;
    p.kind = be2steer::Param::EXPONENTIAL;
    p.start = 1.0;
    p.end = 5.0;
    p.alpha = 1000.0;
    const double mid = p.at(0.5);
    assert(std::isfinite(mid) && mid >= 1.0 && mid <= 5.0);
  }

  // 3. Deeply nested YAML flow lists must throw cleanly instead of overflowing the stack.
  {
    std::string deep = "a: " + std::string(300, '[') + "1" + std::string(300, ']') + "\n";
    bool threw = false;
    try { (void)be2steer::parseSimpleYaml(deep); }
    catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("depth") != std::string::npos;
    }
    assert(threw);
  }

  // 4. Long numeric scalar must not trigger libstdc++ std::regex stack overflow.
  {
    std::string yaml = "k: " + std::string(40000, '1') + "\n";
    lf::Json doc = be2steer::parseSimpleYaml(yaml);
    assert(doc.get("k") != nullptr);
  }

  std::printf("steer_safety_test: ok\n");
  return 0;
}
