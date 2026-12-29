// Offline regression for BioEmu2 --potentials YAML flow-mapping list items and schedule edge cases.
// c++ -std=c++17 -O2 bioemu2/src/potentials_yaml_test.cpp -o /tmp/potentials_yaml_test && /tmp/potentials_yaml_test
#include "potentials_yaml.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

template <class F>
static void expectThrows(F fn, const std::string& needle) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    assert(std::string(e.what()).find(needle) != std::string::npos);
    return;
  }
  assert(false);
}

int main() {
  // 1. Flow-mapping sequence items parse as objects rather than being misrouted to block mapping().
  const auto flow = be2steer::potentialSpecs(be2steer::parseSimpleYaml(
      "potentials:\n"
      "  - {_target_: bioemu2.steering.BondLengthPotential, sigma_tolerance: 0.25}\n"));
  assert(flow.size() == 1 && flow[0].kind == "BondLengthPotential" && flow[0].sigmaTolerance == 0.25);

  // Nested flow collection in a list item produces the intended nested-flow diagnostic.
  expectThrows([] {
    be2steer::parseSimpleYaml(
        "potentials:\n"
        "  - {_target_: SymmetricChainCOMPotential, parameters: {buffer: 1.0}}\n");
  }, "nested flow collection");

  // Duplicate keys in flow mappings, non-mapping parameters:, and non-finite/negative sigma_tolerance are refused.
  expectThrows([] {
    be2steer::parseSimpleYaml("x: {a: 1, a: 2}\n");
  }, "given twice");
  expectThrows([] {
    be2steer::potentialSpecs(be2steer::parseSimpleYaml(
        "potentials:\n"
        "  - _target_: BondLengthPotential\n"
        "    sigma_tolerance: 1.0\n"
        "    parameters: 123\n"));
  }, "parameters must be a mapping");
  expectThrows([] {
    be2steer::potentialSpecs(be2steer::parseSimpleYaml(
        "potentials:\n"
        "  - _target_: BondLengthPotential\n"
        "    sigma_tolerance: -.inf\n"));
  }, "sigma_tolerance");
  expectThrows([] {
    be2steer::potentialSpecs(be2steer::parseSimpleYaml(
        "potentials:\n"
        "  - _target_: BondLengthPotential\n"
        "    sigma_tolerance: -0.5\n"));
  }, "sigma_tolerance");
  // Trailing comma in flow list/mapping does not append a phantom null.
  {
    const auto trailing = be2steer::parseSimpleYaml("a: [1, 2,]\nb: {x: 1,}\n");
    assert(trailing.get("a")->a.size() == 2);
    assert(trailing.get("b")->o.size() == 1);
  }

  // 2. PiecewiseStepFunction validates values.size() == thresholds.size() + 1 at parse time.
  expectThrows([] {
    be2steer::potentialSpecs(be2steer::parseSimpleYaml(
        "potentials:\n"
        "  - _target_: SymmetricChainCOMPotential\n"
        "    parameters:\n"
        "      buffer:\n"
        "        _target_: PiecewiseStepFunction\n"
        "        thresholds: [0.4, 0.8]\n"
        "        values: [0.1, 0.0]\n"));
  }, "values.size() == thresholds.size() + 1");

  expectThrows([] {
    be2steer::potentialSpecs(be2steer::parseSimpleYaml(
        "potentials:\n"
        "  - _target_: SymmetricChainCOMPotential\n"
        "    parameters:\n"
        "      buffer:\n"
        "        _target_: PiecewiseStepFunction\n"
        "        thresholds: []\n"
        "        values: []\n"));
  }, "values.size() == thresholds.size() + 1");

  // Valid PiecewiseStepFunction continues to resolve identically.
  const auto validPw = be2steer::potentialSpecs(be2steer::parseSimpleYaml(
      "potentials:\n"
      "  - _target_: SymmetricChainCOMPotential\n"
      "    parameters:\n"
      "      buffer:\n"
      "        _target_: PiecewiseStepFunction\n"
      "        thresholds: [0.4]\n"
      "        values: [0.125, 0.0]\n"));
  assert(validPw[0].params.at("buffer").at(0.2) == 0.125);
  assert(validPw[0].params.at("buffer").at(0.6) == 0.0);

  // 3. LinearInterpolation with start_t == end_t evaluates finite start_val at t == start_t instead of NaN.
  const auto degLin = be2steer::potentialSpecs(be2steer::parseSimpleYaml(
      "potentials:\n"
      "  - _target_: SymmetricChainCOMPotential\n"
      "    parameters:\n"
      "      buffer:\n"
      "        _target_: LinearInterpolation\n"
      "        start_t: 0.5\n"
      "        end_t: 0.5\n"
      "        start_val: 2.0\n"
      "        end_val: 0.5\n"));
  const auto& lin = degLin[0].params.at("buffer");
  assert(std::isfinite(lin.at(0.5)) && lin.at(0.5) == 2.0);
  assert(lin.at(0.6) == 0.0 && lin.at(0.4) == 0.0);

  // Non-degenerate LinearInterpolation is unchanged.
  be2steer::Param normal;
  normal.kind = be2steer::Param::LINEAR;
  normal.startT = 1.0; normal.endT = 0.0; normal.startVal = 2.0; normal.endVal = 0.0;
  assert(std::fabs(normal.at(0.25) - 0.5) < 1e-12);

  // Unbalanced/mismatched flow delimiters and malformed quoted scalars must throw.
  for (const char* bad : {
      "a: [1], 2]\n",
      "a: [1 [2, 3]\n",
      "a: [1, {2: 3]]\n",
      "a: \"abc\\\"\n",
      "a: \"foo\" \"bar\"\n",
  }) {
    bool threw = false;
    try { (void)be2steer::parseSimpleYaml(bad); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
  }
  {
    const auto d1 = be2steer::parseSimpleYaml("a: \"abc\\\\\"\n");
    assert(d1.get("a") && d1.get("a")->isString() && d1.get("a")->s == "abc\\");
    const auto d2 = be2steer::parseSimpleYaml("a: 'it''s'\n");
    assert(d2.get("a") && d2.get("a")->isString() && d2.get("a")->s == "it's");
  }

  // 4. Quote-aware block keys containing ": ", escapes, and plain keys containing apostrophes.
  {
    const auto qk = be2steer::parseSimpleYaml(
        "\"a: b\": 1\n"
        "'c: d': 2\n"
        "'it''s: ok': 3\n"
        "\"q\\\" : r\": 4\n"
        "C1': 5\n");
    assert(qk.get("a: b") && qk.get("a: b")->n == 1.0);
    assert(qk.get("c: d") && qk.get("c: d")->n == 2.0);
    assert(qk.get("it's: ok") && qk.get("it's: ok")->n == 3.0);
    assert(qk.get("q\" : r") && qk.get("q\" : r")->n == 4.0);
    assert(qk.get("C1'") && qk.get("C1'")->n == 5.0);
  }

  // 5. Quoted-key inline sequence mappings and quoted scalars with ": " in sequences.
  {
    const auto dq = be2steer::potentialSpecs(be2steer::parseSimpleYaml(
        "potentials:\n"
        "  - \"_target_\": BondLengthPotential\n"
        "    \"sigma_tolerance\": 0.5\n"));
    assert(dq.size() == 1 && dq[0].kind == "BondLengthPotential" && dq[0].sigmaTolerance == 0.5);

    const auto sq = be2steer::potentialSpecs(be2steer::parseSimpleYaml(
        "potentials:\n"
        "  - '_target_': BondLengthPotential\n"
        "    'sigma_tolerance': 0.75\n"));
    assert(sq.size() == 1 && sq[0].kind == "BondLengthPotential" && sq[0].sigmaTolerance == 0.75);

    // Quoted scalar sequence item containing ": " stays a string scalar (not misrouted to mapping).
    const auto qs = be2steer::parseSimpleYaml(
        "items:\n"
        "  - \"foo: bar\"\n"
        "  - 'baz: qux'\n");
    const auto* arr = qs.get("items");
    assert(arr && arr->isArray() && arr->a.size() == 2 &&
           arr->a[0].isString() && arr->a[0].s == "foo: bar" &&
           arr->a[1].isString() && arr->a[1].s == "baz: qux");

    // Bare "-" at mapping indent stops mapping cleanly (consistent with "- item").
    expectThrows([] {
      (void)be2steer::parseSimpleYaml("a: 1\n-\n  b: 2\n");
    }, "unexpected \"-\"");
  }

  std::cout << "BioEmu2 potentials YAML and schedule tests passed\n";
  return 0;
}
