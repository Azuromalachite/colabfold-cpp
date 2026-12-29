// A BioEmu2 `--potentials` file, natively: shared/bioemu2/potentials-yaml.js's parseSimpleYaml (the YAML subset the
// vendor's preset files use, anything else refused by name) into an lf::Json tree, then potentials.js's
// potentialSpecs. Both transcribed; the refusals say the same things.
#pragma once
#include <regex>
#include <string>
#include <vector>

#include "../../featurise/json.h"
#include "steer.h"

namespace be2steer {

inline std::string yamlTrim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
inline lf::Json yamlNumber(double v) { lf::Json j; j.kind = lf::Json::Number; j.n = v; return j; }
inline lf::Json yamlString(const std::string& v) { lf::Json j; j.kind = lf::Json::String; j.s = v; return j; }

inline bool yamlIsNumber(const std::string& t) {
  size_t i = 0, n = t.size();
  if (i < n && (t[i] == '+' || t[i] == '-')) ++i;
  size_t digits = 0;
  while (i < n && t[i] >= '0' && t[i] <= '9') { ++i; ++digits; }
  if (i < n && t[i] == '.') {
    ++i;
    while (i < n && t[i] >= '0' && t[i] <= '9') { ++i; ++digits; }
  }
  if (digits == 0) return false;
  if (i < n && (t[i] == 'e' || t[i] == 'E')) {
    ++i;
    if (i < n && (t[i] == '+' || t[i] == '-')) ++i;
    size_t expDigits = 0;
    while (i < n && t[i] >= '0' && t[i] <= '9') { ++i; ++expDigits; }
    if (expDigits == 0) return false;
  }
  return i == n;
}
inline bool yamlIsInf(const std::string& t) {
  size_t i = (!t.empty() && (t[0] == '+' || t[0] == '-')) ? 1 : 0;
  const std::string tail = t.substr(i);
  return tail == ".inf" || tail == ".Inf" || tail == ".INF";
}
inline bool yamlIsNan(const std::string& t) {
  return t == ".nan" || t == ".NaN" || t == ".NAN";
}
inline size_t yamlFindColon(const std::string& s) {
  size_t i = 0;
  if (!s.empty() && (s[0] == '"' || s[0] == '\'')) {
    const char q = s[0];
    ++i;
    while (i < s.size()) {
      if (q == '"' && s[i] == '\\') { i += 2; continue; }
      if (s[i] == q) {
        if (q == '\'' && i + 1 < s.size() && s[i + 1] == '\'') { i += 2; continue; }
        ++i;
        break;
      }
      ++i;
    }
  }
  for (; i < s.size(); ++i)
    if (s[i] == ':' && (i + 1 == s.size() || isspace((unsigned char)s[i + 1]))) return i;
  return std::string::npos;
}

inline std::vector<std::string> yamlSplitFlow(const std::string& inner, const std::string& where, bool forbidNested) {
  std::vector<std::string> parts;
  size_t start = 0;
  char quote = 0;
  std::vector<char> stack;
  for (size_t i = 0; i < inner.size(); ++i) {
    const char c = inner[i];
    if (quote) {
      if (quote == '"' && c == '\\') {
        if (i + 1 >= inner.size()) throw std::runtime_error(where + ": an unclosed quoted string");
        ++i;
        continue;
      }
      if (c == quote) {
        if (quote == '\'' && i + 1 < inner.size() && inner[i + 1] == '\'') { ++i; continue; }
        quote = 0;
      }
      continue;
    }
    if (c == '"' || c == '\'') { quote = c; continue; }
    if (c == '[' || c == '{') {
      if (forbidNested) throw std::runtime_error(where + ": a nested flow collection; write it as a block");
      stack.push_back(c);
      continue;
    }
    if (c == ']' || c == '}') {
      if (forbidNested) throw std::runtime_error(where + ": a nested flow collection; write it as a block");
      const char expected = (c == ']') ? '[' : '{';
      if (stack.empty() || stack.back() != expected)
        throw std::runtime_error(where + ": unbalanced flow collection");
      stack.pop_back();
      continue;
    }
    if (c == ',' && stack.empty()) {
      parts.push_back(inner.substr(start, i - start));
      start = i + 1;
    }
  }
  if (quote) throw std::runtime_error(where + ": an unclosed quoted string");
  if (!stack.empty()) throw std::runtime_error(where + ": unbalanced flow collection");
  const std::string tail = inner.substr(start);
  if (!yamlTrim(tail).empty() || parts.empty()) parts.push_back(tail);
  return parts;
}

inline size_t yamlFindFlowColon(const std::string& part) {
  int depth = 0;
  char quote = 0;
  for (size_t i = 0; i < part.size(); ++i) {
    const char c = part[i];
    if (quote) {
      if (quote == '"' && c == '\\') { ++i; continue; }
      if (c == quote) {
        if (quote == '\'' && i + 1 < part.size() && part[i + 1] == '\'') { ++i; continue; }
        quote = 0;
      }
      continue;
    }
    if (c == '"' || c == '\'') { quote = c; continue; }
    if (c == '[' || c == '{') ++depth;
    else if (c == ']' || c == '}') --depth;
    else if (c == ':' && depth == 0) return i;
  }
  return std::string::npos;
}

inline bool yamlUnquoteScalar(const std::string& t, std::string& out, const std::string& where) {
  if (t.empty() || (t.front() != '"' && t.front() != '\'')) return false;
  const char q = t.front();
  out.clear();
  out.reserve(t.size() > 2 ? t.size() - 2 : 0);
  if (q == '"') {
    for (size_t i = 1; i < t.size(); ++i) {
      if (t[i] == '\\') {
        if (i + 1 >= t.size()) throw std::runtime_error(where + ": an unclosed quoted string");
        const char next = t[++i];
        if (next == '"' || next == '\\') out.push_back(next);
        else if (next == 'n') out.push_back('\n');
        else if (next == 't') out.push_back('\t');
        else if (next == 'r') out.push_back('\r');
        else { out.push_back('\\'); out.push_back(next); }
      } else if (t[i] == '"') {
        if (i + 1 != t.size()) throw std::runtime_error(where + ": unexpected trailing characters after quoted string");
        return true;
      } else {
        out.push_back(t[i]);
      }
    }
    throw std::runtime_error(where + ": an unclosed quoted string");
  }
  for (size_t i = 1; i < t.size(); ++i) {
    if (t[i] == '\'') {
      if (i + 1 < t.size() && t[i + 1] == '\'') {
        out.push_back('\'');
        ++i;
      } else if (i + 1 == t.size()) {
        return true;
      } else {
        throw std::runtime_error(where + ": unexpected trailing characters after quoted string");
      }
    } else {
      out.push_back(t[i]);
    }
  }
  throw std::runtime_error(where + ": an unclosed quoted string");
}

inline lf::Json yamlScalar(const std::string& text, const std::string& where, int depth = 0) {
  constexpr int MAX_YAML_DEPTH = 128;
  if (depth > MAX_YAML_DEPTH) throw std::runtime_error(where + ": YAML nesting exceeds maximum depth");
  const std::string t = yamlTrim(text);
  lf::Json j;
  if (t == "" || t == "~" || t == "null" || t == "Null" || t == "NULL") return j;
  if (t == "true" || t == "True" || t == "TRUE") { j.kind = lf::Json::Bool; j.b = true; return j; }
  if (t == "false" || t == "False" || t == "FALSE") { j.kind = lf::Json::Bool; j.b = false; return j; }
  if (yamlIsNumber(t)) return yamlNumber(std::strtod(t.c_str(), nullptr));
  if (yamlIsInf(t)) return yamlNumber(t[0] == '-' ? -INF : INF);
  if (yamlIsNan(t)) return yamlNumber(std::numeric_limits<double>::quiet_NaN());
  std::string unquoted;
  if (yamlUnquoteScalar(t, unquoted, where)) return yamlString(unquoted);
  if (t[0] == '[') {
    if (t.back() != ']') throw std::runtime_error(where + ": an unclosed flow list");
    const std::string inner = yamlTrim(t.substr(1, t.size() - 2));
    j.kind = lf::Json::Array;
    if (inner.empty()) return j;
    for (const std::string& part : yamlSplitFlow(inner, where, /*forbidNested=*/false))
      j.a.push_back(yamlScalar(part, where, depth + 1));
    return j;
  }
  if (t[0] == '{') {
    if (t.back() != '}') throw std::runtime_error(where + ": an unclosed flow mapping");
    const std::string inner = yamlTrim(t.substr(1, t.size() - 2));
    j.kind = lf::Json::Object;
    if (inner.empty()) return j;
    for (const std::string& part : yamlSplitFlow(inner, where, /*forbidNested=*/true)) {
      const size_t colon = yamlFindFlowColon(part);
      if (colon == std::string::npos) throw std::runtime_error(where + ": \"" + yamlTrim(part) + "\" in a flow mapping is not \"key: value\"");
      const std::string rawKey = yamlTrim(part.substr(0, colon));
      std::string key;
      if (!yamlUnquoteScalar(rawKey, key, where)) key = rawKey;
      if (j.get(key)) throw std::runtime_error(where + ": " + key + " given twice");
      j.o.push_back({key, yamlScalar(part.substr(colon + 1), where, depth + 1)});
    }
    return j;
  }
  if (std::string("&*!|>").find(t[0]) != std::string::npos)
    throw std::runtime_error(where + ": \"" + t + "\" is a YAML construct a potentials file does not use");
  return yamlString(t);
}

inline std::string yamlUncomment(const std::string& line) {
  char quote = 0;
  for (size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (quote) {
      if (quote == '"' && c == '\\') { ++i; continue; }
      if (c == quote) {
        if (quote == '\'' && i + 1 < line.size() && line[i + 1] == '\'') { ++i; continue; }
        quote = 0;
      }
      continue;
    }
    if (c == '"' || c == '\'') quote = c;
    else if (c == '#' && (i == 0 || isspace((unsigned char)line[i - 1]))) return line.substr(0, i);
  }
  return line;
}

inline lf::Json parseSimpleYaml(const std::string& text) {
  struct Line { int indent; std::string text; int number; };
  std::vector<Line> lines;
  int number = 0;
  size_t at0 = 0;
  while (at0 <= text.size()) {
    size_t end = text.find('\n', at0);
    std::string raw = text.substr(at0, end == std::string::npos ? std::string::npos : end - at0);
    if (!raw.empty() && raw.back() == '\r') raw.pop_back();
    ++number;
    if (raw.find('\t') != std::string::npos) throw std::runtime_error("line " + std::to_string(number) + ": a tab; YAML indents with spaces");
    std::string line = yamlUncomment(raw);
    while (!line.empty() && isspace((unsigned char)line.back())) line.pop_back();
    const std::string trimmed = yamlTrim(line);
    if (!(trimmed.empty() || trimmed == "---")) {
      int indent = (int)(line.size() - line.substr(line.find_first_not_of(' ')).size());
      lines.push_back({indent, trimmed, number});
    }
    if (end == std::string::npos) break;
    at0 = end + 1;
  }
  size_t at = 0;
  constexpr int MAX_YAML_DEPTH = 128;
  auto where = [](const Line& l) { return "line " + std::to_string(l.number); };
  auto startsDash = [](const std::string& s) { return s.rfind("- ", 0) == 0 || s == "-"; };
  std::function<lf::Json(int, int)> block, mapping, sequence;
  auto keyValue = [&](const Line& line, const std::string& t) {
    const size_t colon = yamlFindColon(t);
    if (colon == std::string::npos) throw std::runtime_error(where(line) + ": expected \"key: value\", got \"" + t + "\"");
    const std::string rawKey = yamlTrim(t.substr(0, colon));
    std::string key;
    if (!yamlUnquoteScalar(rawKey, key, where(line))) key = rawKey;
    return std::pair<std::string, std::string>{key, yamlTrim(t.substr(colon + 1))};
  };
  block = [&](int indent, int depth) -> lf::Json {
    if (depth > MAX_YAML_DEPTH) throw std::runtime_error("YAML nesting exceeds maximum depth");
    if (at >= lines.size()) return lf::Json();
    const Line& first = lines[at];
    if (first.indent < indent) return lf::Json();
    if (startsDash(first.text)) return sequence(first.indent, depth + 1);
    return mapping(first.indent, depth + 1);
  };
  mapping = [&](int indent, int depth) -> lf::Json {
    if (depth > MAX_YAML_DEPTH) throw std::runtime_error("YAML nesting exceeds maximum depth");
    lf::Json out; out.kind = lf::Json::Object;
    while (at < lines.size() && lines[at].indent == indent && lines[at].text.rfind("- ", 0) != 0) {
      const Line line = lines[at];
      auto [key, rest] = keyValue(line, line.text);
      ++at;
      if (out.get(key)) throw std::runtime_error(where(line) + ": " + key + " given twice");
      // a block below it - or a sequence at the key's own indent (`potentials:` then `- _target_: ...`), as the JavaScript reads it
      if (rest.empty()) out.o.push_back({key, at < lines.size() && lines[at].indent > indent ? block(lines[at].indent, depth + 1)
                                             : at < lines.size() && lines[at].indent == indent && startsDash(lines[at].text) ? sequence(indent, depth + 1)
                                                                                                                     : lf::Json()});
      else out.o.push_back({key, yamlScalar(rest, where(line), depth + 1)});
    }
    if (at < lines.size() && lines[at].indent > indent) throw std::runtime_error(where(lines[at]) + ": unexpected indentation");
    return out;
  };
  sequence = [&](int indent, int depth) -> lf::Json {
    if (depth > MAX_YAML_DEPTH) throw std::runtime_error("YAML nesting exceeds maximum depth");
    lf::Json out; out.kind = lf::Json::Array;
    while (at < lines.size() && lines[at].indent == indent && startsDash(lines[at].text)) {
      const Line line = lines[at];
      const std::string rest = line.text == "-" ? "" : yamlTrim(line.text.substr(2));
      if (rest.empty()) {
        ++at;
        out.a.push_back(at < lines.size() && lines[at].indent > indent ? block(lines[at].indent, depth + 1) : lf::Json());
      } else if (yamlFindColon(rest) != std::string::npos && rest[0] != '[' && rest[0] != '{' && rest[0] != '"' && rest[0] != '\'') {
        const std::string after = line.text.substr(2);
        const int childIndent = indent + 2 + (int)(after.size() - after.substr(after.find_first_not_of(' ')).size());
        lines[at] = {childIndent, rest, line.number};
        out.a.push_back(mapping(childIndent, depth + 1));
      } else {
        ++at;
        out.a.push_back(yamlScalar(rest, where(line), depth + 1));
      }
    }
    return out;
  };
  lf::Json result = block(0, 0);
  if (at < lines.size()) throw std::runtime_error(where(lines[at]) + ": unexpected \"" + lines[at].text + "\"");
  if (result.kind == lf::Json::Null) { result.kind = lf::Json::Object; }
  return result;
}

// potentials.js potentialSpecs over the parsed file
inline std::vector<Spec> potentialSpecs(const lf::Json& raw) {
  const lf::Json* list = raw.get("potentials");
  if (raw.kind != lf::Json::Object || !list) throw std::runtime_error("no potentials: list");
  if (list->kind != lf::Json::Array || list->a.empty()) throw std::runtime_error("the potentials list is empty; use the edm sampler");
  static const std::map<std::string, std::vector<std::string>> required = {
      {"SymmetricChainCOMPotential", {"buffer"}}, {"InterChainVDWOverlapPotential", {"buffer"}},
      {"IntraChainVDWOverlapPotential", {"buffer"}}, {"PoseBustersPotential", {"bond_buffer", "angle_buffer", "clash_buffer"}},
      {"ChiralAtomPotential", {"buffer"}}, {"StereoBondPotential", {"buffer"}}, {"PlanarBondPotential", {"buffer"}},
      {"PolymerLocalClashPotential", {"minimum_distance"}}};
  auto numberOf = [](const lf::Json& v, const std::string& what) {
    if (v.kind == lf::Json::Number && std::isfinite(v.n)) return v.n;
    throw std::runtime_error(what + " must be a finite number");
  };
  std::vector<Spec> out;
  for (auto& entry : list->a) {
    if (entry.kind != lf::Json::Object) throw std::runtime_error("each potential entry must be a mapping");
    const lf::Json* target = entry.get("_target_");
    if (!target || target->kind != lf::Json::String || yamlTrim(target->s).empty())
      throw std::runtime_error("a potential without _target_");
    const std::string kind = target->s.substr(target->s.rfind('.') + 1);
    if (std::find(types().begin(), types().end(), kind) == types().end()) {
      std::string all;
      for (auto& t : types()) all += (all.empty() ? "" : ",") + t;
      throw std::runtime_error(kind + " is not one of BioEmu2's ported potentials " + all);
    }
    Spec s; s.kind = kind;
    const lf::Json* params = entry.get("parameters");
    if (params && params->kind != lf::Json::Null && params->kind != lf::Json::Object)
      throw std::runtime_error(kind + " parameters must be a mapping");
    if (params && params->kind == lf::Json::Object)
      for (auto& kv : params->o) {
        const std::string& k = kv.first;
        const lf::Json& v = kv.second;
        if (v.kind == lf::Json::Object) {
          const lf::Json* sched = v.get("_target_");
          const std::string name = sched && sched->kind == lf::Json::String ? sched->s.substr(sched->s.rfind('.') + 1) : "";
          auto arg = [&](const char* a) {
            const lf::Json* x = v.get(a);
            if (!x) throw std::runtime_error(name + " needs " + a);
            return numberOf(*x, std::string(a));
          };
          auto list = [&](const char* a) {
            const lf::Json* x = v.get(a);
            if (!x || x->kind != lf::Json::Array) throw std::runtime_error(name + " needs a list " + a);
            std::vector<double> o; for (auto& y : x->a) o.push_back(numberOf(y, a)); return o;
          };
          if (name == "ExponentialInterpolation") s.params[k] = Param::exponential(arg("start"), arg("end"), arg("alpha"));
          else if (name == "PiecewiseStepFunction") {
            auto thresholds = list("thresholds"), values = list("values");
            if (values.size() != thresholds.size() + 1)
              throw std::runtime_error("PiecewiseStepFunction needs values.size() == thresholds.size() + 1");
            s.params[k] = Param::piecewise(std::move(thresholds), std::move(values));
          } else if (name == "LinearInterpolation") {
            Param p; p.kind = Param::LINEAR; p.startT = arg("start_t"); p.endT = arg("end_t");
            p.startVal = arg("start_val"); p.endVal = arg("end_val"); s.params[k] = p;
          } else throw std::runtime_error("unknown schedule " + name);
        } else {
          const double val = numberOf(v, kind + "." + k);
          if (k == "guidance_interval") {
            const double tr = std::trunc(val);
            if (tr < 1.0 || tr > (double)INT32_MAX)
              throw std::runtime_error(kind + ".guidance_interval must be >= 1 and <= INT32_MAX");
          }
          s.params[k] = Param::constant(val);
        }
      }
    auto need = required.find(kind);
    if (need != required.end())
      for (auto& r : need->second) if (!s.has(r)) throw std::runtime_error(kind + " needs parameters[" + r + "]");
    const lf::Json* tol = entry.get("sigma_tolerance");
    if ((kind == "BondLengthPotential" || kind == "BondAnglePotential") && !tol) throw std::runtime_error(kind + " needs sigma_tolerance");
    if (tol) {
      s.sigmaTolerance = numberOf(*tol, "sigma_tolerance");
      if (!(s.sigmaTolerance >= 0.0) || !std::isfinite(s.sigmaTolerance) ||
          s.sigmaTolerance > (double)std::numeric_limits<float>::max() ||
          !std::isfinite(static_cast<float>(s.sigmaTolerance)))
        throw std::runtime_error("sigma_tolerance must be a finite nonnegative float32");
    }
    for (auto& [k, v] : entry.o)
      if (k != "_target_" && k != "parameters" && k != "sigma_tolerance") throw std::runtime_error(kind + " takes no " + k);
    out.push_back(s);
  }
  return out;
}

}  // namespace be2steer
