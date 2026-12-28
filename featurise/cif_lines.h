// Line-oriented CIF readers share the same token-based STAR loop header scanner.
#pragma once
#include <cctype>
#include <string_view>
#include <vector>

namespace lf::cif_detail {
inline bool ciStartsWith(std::string_view s, std::string_view pfx) {
  if (s.size() < pfx.size()) return false;
  for (size_t i = 0; i < pfx.size(); ++i)
    if (std::tolower((unsigned char)s[i]) != std::tolower((unsigned char)pfx[i])) return false;
  return true;
}
inline std::string_view trimView(std::string_view s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace((unsigned char)s[a])) ++a;
  while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}
inline std::string_view nextRawLine(std::string_view text, size_t& pos) {
  const size_t n = text.size();
  size_t e = text.find('\n', pos);
  if (e == std::string_view::npos) e = n;
  std::string_view line = text.substr(pos, e - pos);
  pos = e < n ? e + 1 : n + 1;
  return line;
}
inline std::string_view nextLine(std::string_view text, size_t& pos) {
  return trimView(nextRawLine(text, pos));
}
// Advance past a CIF 1.1 semicolon-delimited text field (§17-18) whose opening column-1 ';' line was just consumed.
inline void skipTextField(std::string_view text, size_t& pos) {
  const size_t n = text.size();
  while (pos <= n) {
    std::string_view raw = nextRawLine(text, pos);
    if (!raw.empty() && raw[0] == ';') break;
  }
}
// STAR loop headers are whitespace-separated tokens, not one tag per line. Leave pos at the
// first value, even if it follows the last tag on the same line.
inline bool loopColumns(std::string_view text, std::string_view raw, size_t& pos, std::vector<std::string_view>& columns) {
  const std::string_view line = trimView(raw);
  if (!ciStartsWith(line, "loop_") || (line.size() > 5 && !std::isspace((unsigned char)line[5]))) return false;
  size_t i = (size_t)(line.data() - text.data()) + 5;
  while (i < text.size()) {
    if (std::isspace((unsigned char)text[i])) { ++i; continue; }
    if (text[i] == '#') { nextRawLine(text, i); continue; }
    if (text[i] != '_') break;
    const size_t tag = i++;
    while (i < text.size() && !std::isspace((unsigned char)text[i])) ++i;
    columns.push_back(text.substr(tag, i - tag));
  }
  // Only a column-one semicolon starts a text field. Retain its leading space otherwise.
  pos = i < text.size() && text[i] == ';' && i && text[i - 1] != '\n' ? i - 1 : i;
  return true;
}
}  // namespace lf::cif_detail
