#pragma once
#include <string>
#include <cstdio>

namespace lf {
namespace standalone {
inline bool CONFIDENCE_OUTPUT = false;   // Set only on entry to a supporting standalone frontend.
}
enum class ConfidenceMode { Full, Summary, None, PreparedSummary, PreparedNone };

inline bool parseConfidence(const std::string& value, ConfidenceMode& mode) {
  if (value == "full") mode = ConfidenceMode::Full;
  else if (value == "summary") mode = ConfidenceMode::Summary;
  else if (value == "none") mode = ConfidenceMode::None;
  else return false;
  return true;
}

inline bool unscored(ConfidenceMode mode) {
  return mode == ConfidenceMode::None || mode == ConfidenceMode::PreparedNone;
}

// Only the frontend prepares a private output directory. Raw inputs never opt in.
inline bool parseFoldConfidence(const std::string& value, ConfidenceMode& mode, bool& seen) {
  if (!seen) {
    seen = true;
    if (parseConfidence(value, mode)) return true;
    if (standalone::CONFIDENCE_OUTPUT && (value == "prepared-summary" || value == "prepared-none")) {
      mode = value == "prepared-summary" ? ConfidenceMode::PreparedSummary : ConfidenceMode::PreparedNone;
      return true;
    }
  }
  std::fprintf(stderr, "expected one --confidence=full|summary|none\n");
  return false;
}
}  // namespace lf
