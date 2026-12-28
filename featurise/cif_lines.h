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
inline bool ciEq(std::string_view a, std::string_view b) {
  return a.size() == b.size() && ciStartsWith(a, b);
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
// If non-comment tokens follow the closing column-1 ';' on the same line, rewind pos right after ';'.
inline void skipTextField(std::string_view text, size_t& pos) {
  const size_t n = text.size();
  while (pos <= n) {
    const size_t lineStart = pos;
    std::string_view raw = nextRawLine(text, pos);
    if (!raw.empty() && raw[0] == ';') {
      const std::string_view tail = trimView(raw.substr(1));
      if (!tail.empty() && tail[0] != '#' && (lineStart + 1 >= n || text[lineStart + 1] != ';'))
        pos = lineStart + 1;
      break;
    }
  }
}
// If an empty loop_ header consumed a following different-category scalar tag with an inline value
// on the same line (e.g. `loop_\n_other.a\n_chem_comp.id FOO`), rewind pos to that scalar tag.
inline bool rewindEmptyLoopTrailingScalar(std::string_view text, const std::vector<std::string_view>& tags, size_t& pos) {
  if (tags.size() < 2) return false;
  auto tagCategory = [](std::string_view tag) -> std::string_view {
    const size_t d = tag.find('.');
    return d == std::string_view::npos ? tag : tag.substr(0, d + 1);
  };
  const std::string_view firstCat = tagCategory(tags.front());
  const std::string_view lastTag = tags.back();
  const std::string_view lastCat = tagCategory(lastTag);
  if (ciEq(firstCat, lastCat)) return false;
  const size_t lastEnd = (size_t)(lastTag.data() - text.data()) + lastTag.size();
  size_t eol = text.find('\n', lastEnd);
  if (eol == std::string_view::npos) eol = text.size();
  const std::string_view tail = trimView(text.substr(lastEnd, eol - lastEnd));
  if (tail.empty() || tail[0] == '#') return false;
  pos = (size_t)(lastTag.data() - text.data());
  return true;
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
