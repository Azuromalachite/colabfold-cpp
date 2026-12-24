// Additional admission/transport rules for explicit structural inputs only.
// Ordinary JSON continues to use the native dialect table unchanged.
#pragma once
#include <map>
#include <string>
namespace lf {
struct AnnotatedPolicy {
  bool polymerLinks = false, atomizeLinks = false, oneResiduePairEdge = false;
  bool singleInterResidue = false, templates = true, fixedLigandReference = false;
};
inline AnnotatedPolicy annotatedPolicy(std::string model) {
  if (model == "af3") model = "alphafold3";
  static const std::map<std::string, AnnotatedPolicy> policies{
    {"alphafold3", {true}}, {"intellifold2", {true}},
    {"openbind0", {false, true}}, {"openfold3", {false, true}},
    {"boltz2", {false, false, true}}, {"chai1", {false, false, true}},
    {"bioemu2", {false, false, true, false, false, true}},
    {"esmfold2", {false, false, false, true, false}},
    {"esmfold2_fast", {false, false, false, true, false}},
    {"esmfold2_1", {false, false, false, true, false}},
    {"esmfold2_1_fast", {false, false, false, true, false}},
    {"esmfold2_lm300m", {false, false, false, true, false}},
    {"esmfold2_lm600m", {false, false, false, true, false}},
  };
  const auto it = policies.find(model);
  return it == policies.end() ? AnnotatedPolicy{} : it->second;
}
}  // namespace lf
