// BioEmu2's features from cpp/featurise/bioemu2_features.h, as JSON: every array the JavaScript featuriser
// returns, floats by their bit patterns, so tools/check-native-bioemu2.mjs compares bytes and not decimals.
//
//   bioemu2-probe --job=<AF3 job.json> [--mode=structure|equilibrium] [--contacts=<contacts.json>]
//                 [--smiles-templates=<{chain: {names, element, charge, coords, bonds}} json>] [--ccd-dir=<dir>]
//                 [--steering=<stereo_chemistry.yaml>]   (and the steering tables, hostTables applied)
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "bioemu2_steering.h"

using namespace lf;

static std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char hex[7];
          std::snprintf(hex, sizeof hex, "\\u%04x", static_cast<unsigned>(c));
          out += hex;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

static int requireNonNegInt(const Json& v, int upperExclusive, const std::string& what) {
  if (!v.isNumber() || !std::isfinite(v.n) || std::trunc(v.n) != v.n ||
      v.n < 0.0 || v.n >= static_cast<double>(upperExclusive)) {
    throw std::runtime_error("bioemu2-probe: " + what + " must be an integer in [0, " +
                             std::to_string(upperExclusive) + ")");
  }
  return static_cast<int>(v.n);
}

static int requireElementInt(const Json& v, const std::string& what) {
  if (!v.isNumber() || !std::isfinite(v.n) || std::trunc(v.n) != v.n ||
      v.n < 0.0 || v.n > static_cast<double>(INT_MAX)) {
    throw std::runtime_error("bioemu2-probe: " + what + " must be a non-negative 32-bit integer");
  }
  return static_cast<int>(v.n);
}

static double requireFiniteDouble(const Json& v, const std::string& what) {
  if (!v.isNumber() || !std::isfinite(v.n)) {
    throw std::runtime_error("bioemu2-probe: " + what + " must be a finite number");
  }
  return v.n;
}

static float requireFiniteFloat(const Json& v, const std::string& what) {
  const double d = requireFiniteDouble(v, what);
  const float f = static_cast<float>(d);
  if (!std::isfinite(f)) {
    throw std::runtime_error("bioemu2-probe: " + what + " overflows float32");
  }
  return f;
}

static std::map<std::string, bioemu2::Template> parseSmilesTemplates(const Json& all) {
  if (!all.isObject()) {
    throw std::runtime_error("bioemu2-probe: --smiles-templates must be a JSON object");
  }
  std::map<std::string, bioemu2::Template> smiles;
  for (const auto& [cid, t] : all.o) {
    if (!t.isObject()) {
      throw std::runtime_error("bioemu2-probe: smiles template for chain '" + cid + "' must be a JSON object");
    }
    auto requireArray = [&](const char* key) -> const Json& {
      const Json* p = t.get(key);
      if (!p || !p->isArray()) {
        throw std::runtime_error("bioemu2-probe: smiles template for chain '" + cid +
                                 "' requires array '" + key + "'");
      }
      return *p;
    };
    const Json& namesArr = requireArray("names");
    const Json& elemArr = requireArray("element");
    const Json& chargeArr = requireArray("charge");
    const Json& coordsArr = requireArray("coords");
    const Json& bondsArr = requireArray("bonds");

    const size_t n = namesArr.a.size();
    if (n > static_cast<size_t>(INT_MAX) || n > SIZE_MAX / 3) {
      throw std::runtime_error("bioemu2-probe: smiles template for chain '" + cid + "' has too many atoms");
    }
    if (elemArr.a.size() != n) {
      throw std::runtime_error("bioemu2-probe: smiles template for chain '" + cid +
                               "' element length does not match names length");
    }
    if (chargeArr.a.size() != n) {
      throw std::runtime_error("bioemu2-probe: smiles template for chain '" + cid +
                               "' charge length does not match names length");
    }
    if (coordsArr.a.size() != n * 3) {
      throw std::runtime_error("bioemu2-probe: smiles template for chain '" + cid +
                               "' coords length must be 3 * names length");
    }

    bioemu2::Template tt;
    tt.names.reserve(n);
    tt.element.reserve(n);
    tt.charge.reserve(n);
    tt.coords.reserve(n * 3);
    tt.bonds.reserve(bondsArr.a.size());

    for (const auto& v : namesArr.a) {
      if (!v.isString()) {
        throw std::runtime_error("bioemu2-probe: smiles template for chain '" + cid +
                                 "' names entries must be strings");
      }
      tt.names.push_back(v.s);
    }
    for (const auto& v : elemArr.a) {
      tt.element.push_back(requireElementInt(v, "smiles template '" + cid + "' element"));
    }
    for (const auto& v : chargeArr.a) {
      const double q = requireFiniteDouble(v, "smiles template '" + cid + "' charge");
      if (!std::isfinite(static_cast<float>(q))) {
        throw std::runtime_error("bioemu2-probe: smiles template '" + cid + "' charge overflows float32");
      }
      tt.charge.push_back(q);
    }
    for (const auto& v : coordsArr.a) {
      tt.coords.push_back(requireFiniteFloat(v, "smiles template '" + cid + "' coord"));
    }
    for (const auto& v : bondsArr.a) {
      if (!v.isArray() || v.a.size() != 2) {
        throw std::runtime_error("bioemu2-probe: smiles template for chain '" + cid +
                                 "' each bond must be a 2-element array");
      }
      const int a = requireNonNegInt(v.a[0], static_cast<int>(n), "smiles template '" + cid + "' bond[0]");
      const int b = requireNonNegInt(v.a[1], static_cast<int>(n), "smiles template '" + cid + "' bond[1]");
      tt.bonds.push_back({a, b});
    }
    smiles[cid] = std::move(tt);
  }
  return smiles;
}

int main(int argc, char** argv) {
  try {
    std::string jobPath, mode, contactsPath, smilesPath, ccdDir, stereoPath;
    for (int i = 1; i < argc; ++i) {
      const std::string_view a(argv[i]);
      if (a.size() < 3 || a[0] != '-' || a[1] != '-') {
        throw std::runtime_error("bioemu2-probe: unexpected argument: " + std::string(a));
      }
      const size_t eq = a.find('=');
      if (eq == std::string_view::npos) {
        throw std::runtime_error("bioemu2-probe: unknown or malformed flag: " + std::string(a));
      }
      const std::string_view key = a.substr(2, eq - 2);
      const std::string val(a.substr(eq + 1));
      if (key == "job") jobPath = val;
      else if (key == "mode") mode = val;
      else if (key == "contacts") contactsPath = val;
      else if (key == "smiles-templates") smilesPath = val;
      else if (key == "ccd-dir") ccdDir = val;
      else if (key == "steering") stereoPath = val;
      else throw std::runtime_error("bioemu2-probe: unknown flag: --" + std::string(key));
    }
    if (jobPath.empty()) {
      throw std::runtime_error("bioemu2-probe: --job=<path> is required");
    }

    bioemu2::Job job = bioemu2::jobFromAf3Json(parseJobJson(readFile(jobPath)));
    bioemu2::CcdReader ccd = [&](const std::string& raw) {
      const std::string code = upper(raw);
      auto u = job.userCcd.find(code);
      if (u != job.userCcd.end()) return u->second;
      auto& standard = standardComponentTexts();
      auto s = standard.find(code);
      if (s != standard.end()) return s->second;
      if (const std::string* bridge = crosslinkerComponent(code)) return *bridge;
      const std::string safeCode = ccdCode(raw);
      if (!ccdDir.empty()) {
        std::string path = ccdDir + "/" + safeCode + ".cif";
        if (FILE* f = std::fopen(path.c_str(), "r")) { std::fclose(f); return readFile(path); }
      }
      return ccdText(safeCode);
    };
    std::vector<bioemu2::Contact> contacts;
    if (!contactsPath.empty()) contacts = bioemu2::parseContacts(parseJson(readFile(contactsPath)));
    std::map<std::string, bioemu2::Template> smiles;
    if (!smilesPath.empty()) {
      smiles = parseSmilesTemplates(parseJson(readFile(smilesPath)));
    }
    bioemu2::Features F = bioemu2::featurise(job, ccd, mode.empty() ? "structure" : mode,
                                             contactsPath.empty() ? nullptr : &contacts, smiles);
    std::optional<bioemu2::SteeringTables> T;
    if (!stereoPath.empty()) {
      T = bioemu2::steeringTables(F, bioemu2::parseStereoTables(readFile(stereoPath)), &ccd, 10.0, &job.userCcd);
      for (const auto& [k, v] : T->doubles) {
        for (double d : v) {
          if (!std::isfinite(d)) {
            throw std::runtime_error("bioemu2-probe: non-finite double in steering output '" + k + "'");
          }
        }
      }
    }

    std::cout << "{\"tokens\":" << F.tokens << ",\"atoms\":" << F.atoms << ",\"msaRows\":" << F.msaRows << ",\"ints\":{";
    bool first = true;
    for (auto& [k, v] : F.ints) {
      std::cout << (first ? "" : ",") << "\"" << jsonEscape(k) << "\":[";
      for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
      std::cout << "]";
      first = false;
    }
    std::cout << "},\"floats\":{";
    first = true;
    for (auto& [k, v] : F.floats) {
      std::cout << (first ? "" : ",") << "\"" << jsonEscape(k) << "\":[";
      for (size_t i = 0; i < v.size(); ++i) { uint32_t bits; std::memcpy(&bits, &v[i], 4); std::cout << (i ? "," : "") << bits; }
      std::cout << "]";
      first = false;
    }
    std::cout << "},\"atomKeys\":[";
    for (size_t i = 0; i < F.atomKeys.size(); ++i) {
      auto& [c, r, n] = F.atomKeys[i];
      std::cout << (i ? "," : "") << "[\"" << jsonEscape(c) << "\"," << r << ",\"" << jsonEscape(n) << "\"]";
    }
    std::cout << "]";
    if (T) {
      std::cout << ",\"steering\":{\"ints\":{";
      bool f1 = true;
      for (auto& [k, v] : T->ints) {
        std::cout << (f1 ? "" : ",") << "\"" << jsonEscape(k) << "\":[";
        for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
        std::cout << "]";
        f1 = false;
      }
      std::cout << "},\"floats\":{";
      f1 = true;
      for (auto& [k, v] : T->floats) {
        std::cout << (f1 ? "" : ",") << "\"" << jsonEscape(k) << "\":[";
        for (size_t i = 0; i < v.size(); ++i) { uint32_t bits; std::memcpy(&bits, &v[i], 4); std::cout << (i ? "," : "") << bits; }
        std::cout << "]";
        f1 = false;
      }
      std::cout << "},\"doubles\":{";
      f1 = true;
      char buf[40];
      for (auto& [k, v] : T->doubles) {
        std::cout << (f1 ? "" : ",") << "\"" << jsonEscape(k) << "\":[";
        for (size_t i = 0; i < v.size(); ++i) {
          if (!std::isfinite(v[i])) {
            throw std::runtime_error("bioemu2-probe: non-finite double in steering output '" + k + "'");
          }
          std::snprintf(buf, sizeof buf, "%.17g", v[i]);
          std::cout << (i ? "," : "") << buf;
        }
        std::cout << "]";
        f1 = false;
      }
      std::cout << "}}";
    }
    std::cout << "}\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
