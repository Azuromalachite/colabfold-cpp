// Parity & paired-ABBA benchmark for BioEmu2 --potentials YAML parser and spec validator.
#include "potentials_yaml.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline uint64_t fnvMix(uint64_t h, uint64_t x) {
  h ^= x;
  return h * 1099511628211ULL;
}

inline uint64_t fnvBytes(uint64_t h, const char* data, size_t n) {
  for (size_t i = 0; i < n; ++i) h = fnvMix(h, static_cast<unsigned char>(data[i]));
  return fnvMix(h, 0xff000000ULL | static_cast<uint64_t>(n));
}

inline uint64_t hashDouble(uint64_t h, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return fnvMix(h, bits);
}

inline uint64_t hashJson(uint64_t h, const lf::Json& j) {
  h = fnvMix(h, static_cast<uint64_t>(j.kind));
  switch (j.kind) {
    case lf::Json::Null:
      return fnvMix(h, 0x1111ULL);
    case lf::Json::Bool:
      return fnvMix(h, j.b ? 0x2222ULL : 0x3333ULL);
    case lf::Json::Number:
      if (std::isnan(j.n)) return fnvMix(h, 0x7ff8000000000000ULL);
      return hashDouble(h, j.n);
    case lf::Json::String:
      return fnvBytes(h, j.s.data(), j.s.size());
    case lf::Json::Array:
      h = fnvMix(h, j.a.size());
      for (const auto& x : j.a) h = hashJson(h, x);
      return h;
    case lf::Json::Object:
      h = fnvMix(h, j.o.size());
      for (const auto& kv : j.o) {
        h = fnvBytes(h, kv.first.data(), kv.first.size());
        h = hashJson(h, kv.second);
      }
      return h;
  }
  return h;
}

inline uint64_t hashSpecs(const std::vector<be2steer::Spec>& specs) {
  uint64_t h = 1469598103934665603ULL;
  h = fnvMix(h, specs.size());
  for (const auto& s : specs) {
    h = fnvBytes(h, s.kind.data(), s.kind.size());
    h = std::isnan(s.sigmaTolerance) ? fnvMix(h, 0x7ff8000000000000ULL) : hashDouble(h, s.sigmaTolerance);
    h = fnvMix(h, s.params.size());
    for (const auto& kv : s.params) {
      h = fnvBytes(h, kv.first.data(), kv.first.size());
      const auto& p = kv.second;
      h = fnvMix(h, static_cast<uint64_t>(p.kind));
      h = hashDouble(h, p.value);
      h = hashDouble(h, p.start);
      h = hashDouble(h, p.end);
      h = hashDouble(h, p.alpha);
      h = hashDouble(h, p.startT);
      h = hashDouble(h, p.endT);
      h = hashDouble(h, p.startVal);
      h = hashDouble(h, p.endVal);
      h = fnvMix(h, p.thresholds.size());
      for (double t : p.thresholds) h = hashDouble(h, t);
      h = fnvMix(h, p.values.size());
      for (double v : p.values) h = hashDouble(h, v);
    }
  }
  return h;
}

template <class F>
void expectError(F fn, const char* needle) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(needle) == std::string::npos) {
      std::cerr << "Expected error containing \"" << needle << "\", got \"" << e.what() << "\"\n";
      std::abort();
    }
    return;
  }
  std::cerr << "Expected error containing \"" << needle << "\", but succeeded\n";
  std::abort();
}

void runParityTests() {
  using namespace be2steer;

  // Helpers.
  assert(yamlTrim("  \t\r\nhello world \r\n ") == "hello world");
  assert(yamlTrim("   ") == "");
  assert(yamlUncomment("a: 1 # inline comment") == "a: 1 ");
  assert(yamlUncomment("a: \"#not comment\" # real") == "a: \"#not comment\" ");
  assert(yamlUncomment("a: 'it''s #fine' # real") == "a: 'it''s #fine' ");
  assert(yamlUncomment("a: foo#bar") == "a: foo#bar");
  assert(yamlUncomment("# full comment") == "");

  // Numeric edges incl. -0.0, exact integers, Clinger decimals, overflow fallback, inf, nan.
  {
    const auto jNegZero = yamlScalar("-0.0", "t");
    assert(jNegZero.isNumber() && jNegZero.n == 0.0 && std::signbit(jNegZero.n));
    const auto jPosZero = yamlScalar("+0", "t");
    assert(jPosZero.isNumber() && jPosZero.n == 0.0 && !std::signbit(jPosZero.n));
    const auto jInt = yamlScalar("9007199254740991", "t");
    assert(jInt.isNumber() && jInt.n == 9007199254740991.0);
    const auto jBig = yamlScalar("9007199254740993.0", "t");
    assert(jBig.isNumber() && jBig.n == std::strtod("9007199254740993.0", nullptr));
    const auto jTiny = yamlScalar("1.23456789012345678901e-250", "t");
    assert(jTiny.isNumber() && jTiny.n == std::strtod("1.23456789012345678901e-250", nullptr));
    const auto jSub = yamlScalar("5e-324", "t");
    assert(jSub.isNumber() && jSub.n == std::strtod("5e-324", nullptr));
    const auto jHugeExp = yamlScalar("0e9999999999999999999", "t");
    assert(jHugeExp.isNumber() && jHugeExp.n == 0.0);
    assert(yamlScalar(".inf", "t").n == std::numeric_limits<double>::infinity());
    assert(yamlScalar("+.Inf", "t").n == std::numeric_limits<double>::infinity());
    assert(yamlScalar("-.INF", "t").n == -std::numeric_limits<double>::infinity());
    assert(std::isnan(yamlScalar(".nan", "t").n));
    assert(std::isnan(yamlScalar(".NaN", "t").n));
    assert(std::isnan(yamlScalar(".NAN", "t").n));
    assert(yamlScalar("true", "t").kind == lf::Json::Bool && yamlScalar("TRUE", "t").b);
    assert(yamlScalar("false", "t").kind == lf::Json::Bool && !yamlScalar("False", "t").b);
    assert(yamlScalar("~", "t").isNull() && yamlScalar("Null", "t").isNull() && yamlScalar("", "t").isNull());
    assert(!yamlIsNumber(".") && !yamlIsNumber("1e") && !yamlIsNumber("1e+") && yamlIsNumber(".5") && yamlIsNumber("1."));
    assert(yamlIsInf("-.inf") && !yamlIsInf("inf"));
    assert(yamlIsNan(".nan") && !yamlIsNan("nan"));
  }

  // Long number (> 128 chars) exercises heap fallback path cleanly.
  {
    const std::string longNum = "1." + std::string(140, '0') + "5";
    const auto j = yamlScalar(longNum, "t");
    assert(j.isNumber() && j.n == std::strtod(longNum.c_str(), nullptr));
  }

  // Quoted strings & escapes.
  {
    assert(yamlScalar("\"plain\"", "t").s == "plain");
    assert(yamlScalar("\"a\\nb\\tc\\r\\\"\\\\\\z\"", "t").s == "a\nb\tc\r\"\\\\z");
    assert(yamlScalar("'plain'", "t").s == "plain");
    assert(yamlScalar("'it''s a ''test'''", "t").s == "it's a 'test'");
    assert(yamlScalar("\"\"", "t").s.empty());
    assert(yamlScalar("''", "t").s.empty());
  }

  // Forbidden YAML constructs.
  for (const char* bad : {"&anchor", "*alias", "!tag", "|", ">"}) {
    expectError([&] { (void)yamlScalar(bad, "line 7"); }, "does not use");
  }

  // Flow lists & mappings including nesting in list, trailing commas, quoted colons/commas.
  {
    const auto fl = yamlScalar("[1, [2, 3], {a: \"x:y,z\", 'b:c': 'd''e',}, ]", "line 1");
    assert(fl.isArray() && fl.a.size() == 3);
    assert(fl.a[1].isArray() && fl.a[1].a.size() == 2);
    assert(fl.a[2].isObject() && fl.a[2].get("a")->s == "x:y,z" && fl.a[2].get("b:c")->s == "d'e");
    assert(yamlScalar("[]", "t").a.empty());
    assert(yamlScalar("{}", "t").o.empty());
    assert(yamlSplitFlow("1, 'a,b', [2,3],", "t", false).size() == 3);
  }

  // Large mapping (> 32 keys) exercises unordered_set duplicate detector.
  {
    std::string bigMap;
    for (int i = 0; i < 64; ++i) bigMap += "k" + std::to_string(i) + ": " + std::to_string(i) + "\n";
    const auto parsed = parseSimpleYaml(bigMap);
    assert(parsed.isObject() && parsed.o.size() == 64);
    assert(parsed.get("k63")->n == 63.0);

    std::string dupMap = bigMap + "k17: 999\n";
    expectError([&] { (void)parseSimpleYaml(dupMap); }, "given twice");

    std::string bigFlow = "{";
    for (int i = 0; i < 48; ++i) {
      if (i) bigFlow += ", ";
      bigFlow += "f" + std::to_string(i) + ": " + std::to_string(i * 0.5);
    }
    bigFlow += "}";
    const auto pf = yamlScalar(bigFlow, "line 1");
    assert(pf.isObject() && pf.o.size() == 48 && pf.get("f47")->n == 23.5);
    expectError([&] { (void)yamlScalar(bigFlow.substr(0, bigFlow.size() - 1) + ", f12: 1}", "line 1"); }, "given twice");
  }

  // Preserve #454 when the fast path scans directly in the input buffer.
  // A separator inside a quote can precede an escaped or doubled quote.
  {
    const auto doc = parseSimpleYaml(R"yaml(items:
- "a: \"key\"": 1
  'don''t: split': 2
- 'still: a scalar'
- "says \"x: y\""
-
  "tail: key": 3
)yaml");
    const lf::Json* items = doc.get("items");
    assert(items && items->isArray() && items->a.size() == 4);
    const auto& a = items->a;
    assert(a[0].get("a: \"key\"") && a[0].get("a: \"key\"")->n == 1);
    assert(a[0].get("don't: split") && a[0].get("don't: split")->n == 2);
    assert(a[1].isString() && a[1].s == "still: a scalar");
    assert(a[2].isString() && a[2].s == "says \"x: y\"");
    assert(a[3].get("tail: key") && a[3].get("tail: key")->n == 3);
    expectError([] { (void)parseSimpleYaml("a: 1\n-\n  b: 2\n"); }, "unexpected \"-\"");
    expectError([] { (void)parseSimpleYaml("a:\n- \"x: y\": 1\n  'x: y': 2\n"); }, "given twice");
  }

  // Block YAML: ---, CRLF, PyYAML same-indent sequence, quoted keys, tabs, bad indent, max depth.
  {
    const std::string doc =
        "---\r\n"
        "# header comment\r\n"
        "potentials:\r\n"
        "- _target_: bioemu2.steering.BondLengthPotential\r\n"
        "  sigma_tolerance: 0.25 # tol\r\n"
        "  parameters:\r\n"
        "    guidance_interval: 4\r\n"
        "    guidance_weight: 0.5\r\n"
        "    resampling_weight: 1.0\r\n"
        "- _target_: bioemu2.steering.PoseBustersPotential\r\n"
        "  parameters:\r\n"
        "    bond_buffer:\r\n"
        "      _target_: bioemu2.steering.ExponentialInterpolation\r\n"
        "      start: 1.0\r\n"
        "      end: 5.0\r\n"
        "      alpha: -2.0\r\n"
        "    angle_buffer:\r\n"
        "      _target_: bioemu2.steering.PiecewiseStepFunction\r\n"
        "      thresholds: [0.4, 0.8]\r\n"
        "      values: [0.25, 0.125, 0.0]\r\n"
        "    clash_buffer:\r\n"
        "      _target_: bioemu2.steering.LinearInterpolation\r\n"
        "      start_t: 1.0\r\n"
        "      end_t: 0.0\r\n"
        "      start_val: 2.0\r\n"
        "      end_val: 0.0\r\n";
    const auto parsed = parseSimpleYaml(doc);
    const auto specs = potentialSpecs(parsed);
    assert(specs.size() == 2);
    assert(specs[0].kind == "BondLengthPotential" && specs[0].sigmaTolerance == 0.25);
    assert(specs[1].kind == "PoseBustersPotential" && specs[1].params.size() == 3);
    assert(hashSpecs(specs) != 0);
  }
  expectError([] { (void)parseSimpleYaml("a: 1\n\tb: 2\n"); }, "a tab");
  expectError([] { (void)parseSimpleYaml("a: 1\n  b: 2\n"); }, "unexpected indentation");
  expectError([] { (void)parseSimpleYaml("a: 1\nno_colon_here\n"); }, "expected \"key: value\"");
  expectError([] {
    std::string deep(140, '[');
    deep += std::string(140, ']');
    (void)yamlScalar(deep, "t");
  }, "maximum depth");
  // Empty document returns empty object.
  assert(parseSimpleYaml("---\n# empty\n").isObject() && parseSimpleYaml("").o.empty());

  // Error precedence in potentialSpecs: missing _target_, unknown potential, missing required, unknown key.
  expectError([] { (void)potentialSpecs(parseSimpleYaml("foo: 1\n")); }, "no potentials:");
  expectError([] { (void)potentialSpecs(parseSimpleYaml("potentials: []\n")); }, "empty");
  expectError([] { (void)potentialSpecs(parseSimpleYaml("potentials:\n  - parameters: {}\n")); }, "without _target_");
  expectError([] { (void)potentialSpecs(parseSimpleYaml("potentials:\n  - _target_: FooPotential\n")); }, "is not one of BioEmu2");
  expectError([] { (void)potentialSpecs(parseSimpleYaml("potentials:\n  - _target_: BondLengthPotential\n    extra: 1\n")); }, "needs sigma_tolerance");
  expectError([] { (void)potentialSpecs(parseSimpleYaml("potentials:\n  - _target_: BondLengthPotential\n    sigma_tolerance: 0.5\n    extra: 1\n")); }, "takes no extra");
  expectError([] { (void)potentialSpecs(parseSimpleYaml("potentials:\n  - _target_: PoseBustersPotential\n    parameters:\n      bond_buffer: 1.0\n")); }, "angle_buffer");
  expectError([] { (void)potentialSpecs(parseSimpleYaml("potentials:\n  - _target_: BondAnglePotential\n    sigma_tolerance: 0.5\n    parameters:\n      guidance_interval: 0\n")); }, "guidance_interval");
  expectError([] { (void)potentialSpecs(parseSimpleYaml("potentials:\n  - _target_: SymmetricChainCOMPotential\n    parameters:\n      buffer: 1.0\n      guidance_weight:\n        _target_: BadSched\n")); }, "unknown schedule BadSched");
}

std::string buildBlockDoc(int nEntries) {
  static const char* const kKinds[4] = {
      "bioemu2.steering.SymmetricChainCOMPotential",
      "bioemu2.steering.PoseBustersPotential",
      "bioemu2.steering.BondLengthPotential",
      "bioemu2.steering.PolymerLocalClashPotential"};
  std::string out;
  out.reserve(static_cast<size_t>(nEntries) * 260);
  out += "---\r\n# synthetic BioEmu2 steering preset\r\npotentials:\r\n";
  for (int i = 0; i < nEntries; ++i) {
    const int k = i & 3;
    out += "  - _target_: ";
    out += kKinds[k];
    out += " # entry ";
    out += std::to_string(i);
    out += "\r\n";
    if (k == 2) {
      out += "    sigma_tolerance: ";
      out += std::to_string(0.125 + (i % 7) * 0.0625);
      out += "\r\n";
    }
    out += "    parameters:\r\n";
    out += "      guidance_interval: ";
    out += std::to_string((i % 8) + 1);
    out += "\r\n";
    out += "      guidance_weight: ";
    out += std::to_string(0.25 + (i % 5) * 0.1);
    out += "\r\n";
    if (k == 0) {
      out += "      buffer:\r\n"
             "        _target_: bioemu2.steering.ExponentialInterpolation\r\n"
             "        start: 1.0\r\n"
             "        end: 5.0\r\n"
             "        alpha: -2.0\r\n";
    } else if (k == 1) {
      out += "      bond_buffer:\r\n"
             "        _target_: bioemu2.steering.PiecewiseStepFunction\r\n"
             "        thresholds: [0.25, 0.5, 0.75]\r\n"
             "        values: [0.5, 0.25, 0.125, 0.0]\r\n"
             "      angle_buffer: 0.15\r\n"
             "      clash_buffer:\r\n"
             "        _target_: bioemu2.steering.LinearInterpolation\r\n"
             "        start_t: 1.0\r\n"
             "        end_t: 0.0\r\n"
             "        start_val: 2.0\r\n"
             "        end_val: 0.0\r\n";
    } else if (k == 3) {
      out += "      minimum_distance: 2.5\r\n";
    }
  }
  return out;
}

std::string buildFlowDoc(int nEntries) {
  std::string out;
  out.reserve(static_cast<size_t>(nEntries) * 110);
  out += "potentials:\n";
  for (int i = 0; i < nEntries; ++i) {
    out += "  - {_target_: \"bioemu2.steering.BondLengthPotential\", sigma_tolerance: ";
    out += std::to_string(0.125 + (i % 13) * 0.03125);
    out += ", }\n";
  }
  return out;
}

template <class Fn>
double medianMs(Fn fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> samples;
  samples.reserve(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void runBench() {
  const std::string blockDoc = buildBlockDoc(1000);
  const std::string flowDoc = buildFlowDoc(2000);
  const lf::Json parsedBlock = be2steer::parseSimpleYaml(blockDoc);
  std::vector<std::string> scalars;
  scalars.reserve(20000);
  for (int i = 0; i < 20000; ++i) {
    switch (i % 8) {
      case 0: scalars.push_back("0.125"); break;
      case 1: scalars.push_back(std::to_string(i)); break;
      case 2: scalars.push_back("1.5e-3"); break;
      case 3: scalars.push_back("true"); break;
      case 4: scalars.push_back("false"); break;
      case 5: scalars.push_back("\"bioemu2.steering.BondLengthPotential\""); break;
      case 6: scalars.push_back("'it''s_quoted'"); break;
      case 7: scalars.push_back("plain_identifier"); break;
    }
  }

  uint64_t sink = 0;
  const double tBlock = medianMs([&] {
    const auto j = be2steer::parseSimpleYaml(blockDoc);
    sink ^= hashJson(1469598103934665603ULL, j);
  }, 3, 11);
  const uint64_t hBlock = hashJson(1469598103934665603ULL, be2steer::parseSimpleYaml(blockDoc));

  const double tFlow = medianMs([&] {
    const auto j = be2steer::parseSimpleYaml(flowDoc);
    sink ^= hashJson(1469598103934665603ULL, j);
  }, 3, 11);
  const uint64_t hFlow = hashJson(1469598103934665603ULL, be2steer::parseSimpleYaml(flowDoc));

  const double tSpecs = medianMs([&] {
    const auto s = be2steer::potentialSpecs(parsedBlock);
    sink ^= hashSpecs(s);
  }, 3, 11);
  const uint64_t hSpecs = hashSpecs(be2steer::potentialSpecs(parsedBlock));

  const std::string where = "line 1";
  uint64_t hScalars = 1469598103934665603ULL;
  const double tScalars = medianMs([&] {
    uint64_t h = 1469598103934665603ULL;
    for (const auto& s : scalars) h = hashJson(h, be2steer::yamlScalar(s, where));
    hScalars = h;
    sink ^= h;
  }, 3, 11);

  std::cout << "parseSimpleYaml_block_1k " << tBlock << " ms hash=" << std::hex << hBlock << std::dec << "\n";
  std::cout << "parseSimpleYaml_flow_2k  " << tFlow << " ms hash=" << std::hex << hFlow << std::dec << "\n";
  std::cout << "potentialSpecs_1k        " << tSpecs << " ms hash=" << std::hex << hSpecs << std::dec << "\n";
  std::cout << "yamlScalar_mixed_20k     " << tScalars << " ms hash=" << std::hex << hScalars << std::dec << "\n";
  if (sink == 0xdeadbeefcafebabeULL) std::cout << "sink\n";
}

}  // namespace

int main(int argc, char** argv) {
  runParityTests();
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    runBench();
  } else {
    std::cout << "potentials_yaml_perf_parity_test: ALL PASS\n";
  }
  return 0;
}
