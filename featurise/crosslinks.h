// Crosslinks (af3x's `crosslinks`): the native twin of the crosslink row in web/entities.js and of
// shared/chem/crosslinkers.js. A crosslinker is its reacted bridge, a component of its own (XL-<name>), bonded to the
// two residues it joined: an NHS-ester end to K NZ / S OG / T OG1 / Y OH or residue 1's N, a diazirine end to the
// residue's last side-chain atom. The data is generated (crosslinkers.inc, tools/gen-native-featuriser-tables.mjs).
#pragma once
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lf {

struct CrosslinkerEntry {
  std::string name, code, end1, end2, attach1, attach2;
  std::string component;    // its mmCIF block
};
#include "crosslinkers.inc"

inline std::string crosslinkUpper(std::string s) { for (auto& c : s) c = (char)std::toupper((unsigned char)c); return s; }

// a crosslinker by name, as af3x and the suppliers write them (sulfo-SDA, BS(PEG)5, ...) - or null
inline const CrosslinkerEntry* crosslinker(const std::string& name) {
  std::string key = crosslinkUpper(name);
  size_t a = key.find_first_not_of(" \t\r\n"), b = key.find_last_not_of(" \t\r\n");
  key = a == std::string::npos ? std::string() : key.substr(a, b - a + 1);
  for (auto& [alias, to] : crosslinkerAliases()) if (alias == key) { key = to; break; }
  for (auto& e : crosslinkerTable()) if (e.name == key) return &e;
  return nullptr;
}
// a built-in bridge component's mmCIF block by its code, or null
inline const std::string* crosslinkerComponent(const std::string& code) {
  std::string key = crosslinkUpper(code);
  for (auto& e : crosslinkerTable()) if (e.code == key) return &e.component;
  return nullptr;
}
inline const std::string* crosslinkLookup(const std::vector<std::pair<std::string, std::string>>& table,
                                          const std::string& key) {
  for (auto& [k, v] : table) if (k == key) return &v;
  return nullptr;
}

struct CrosslinkRowEnd { std::string chain; int residue; };
struct CrosslinkRow { std::string name; CrosslinkRowEnd from, to; };
// web/entities.js parseCrosslink: "DSSO: A2 - B30"
inline std::optional<CrosslinkRow> parseCrosslink(const std::string& value) {
  auto isWs = [](char c) { return std::isspace((unsigned char)c) != 0; };
  size_t i = 0, n = value.size();
  while (i < n && isWs(value[i])) ++i;
  size_t colon = value.find(':', i);
  if (colon == std::string::npos) return std::nullopt;
  size_t nameEnd = colon;
  while (nameEnd > i && isWs(value[nameEnd - 1])) --nameEnd;
  if (nameEnd == i) return std::nullopt;
  std::string name = value.substr(i, nameEnd - i);

  auto parseEnd = [&](size_t& pos) -> std::optional<CrosslinkRowEnd> {
    while (pos < n && isWs(value[pos])) ++pos;
    size_t c0 = pos;
    while (pos < n && ((value[pos] >= 'A' && value[pos] <= 'Z') || (value[pos] >= 'a' && value[pos] <= 'z'))) ++pos;
    if (pos == c0) return std::nullopt;
    std::string chain = crosslinkUpper(value.substr(c0, pos - c0));
    while (pos < n && isWs(value[pos])) ++pos;
    size_t d0 = pos;
    while (pos < n && value[pos] >= '0' && value[pos] <= '9') ++pos;
    if (pos == d0) return std::nullopt;
    std::string digits = value.substr(d0, pos - d0);
    errno = 0;
    char* stop = nullptr;
    long long num = std::strtoll(digits.c_str(), &stop, 10);
    if (errno != 0 || stop != digits.c_str() + digits.size() || num < 1 || num > INT_MAX) return std::nullopt;
    return CrosslinkRowEnd{std::move(chain), (int)num};
  };

  size_t pos = colon + 1;
  auto from = parseEnd(pos);
  if (!from) return std::nullopt;
  while (pos < n && isWs(value[pos])) ++pos;
  if (pos >= n || value[pos] != '-') return std::nullopt;
  ++pos;
  auto to = parseEnd(pos);
  if (!to) return std::nullopt;
  while (pos < n && isWs(value[pos])) ++pos;
  if (pos != n) return std::nullopt;
  return CrosslinkRow{std::move(name), std::move(*from), std::move(*to)};
}

}  // namespace lf
