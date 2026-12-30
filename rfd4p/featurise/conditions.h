// `applyConditions`: a spec's `conditions:` written onto a real atom array.
//
// 🔴 THE SELECTIONS ARE EVALUATED AGAINST THE INPUT'S OWN RESIDUE NUMBERS, NOT THE ASSEMBLED
// ONES. `applyContig` renumbers every preserved segment from 1, so by the time conditions are
// applied the array no longer carries the numbers the job was written against. The reference
// swaps `res_id` for `originalResId` for the whole of this function and puts it back in a
// `finally` - so a condition naming residue 54 of the input means residue 54 OF THE INPUT, not
// whatever is 54th in the output. Getting this wrong silently conditions the wrong residues.
#pragma once
#include "atoms.h"
#include "selection.h"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>
#include <unordered_map>

namespace rfd4p {
namespace conditions {

using std::string;
using std::vector;

struct Entry {
  string select;
  string group;
  bool hasGroup = false;
  size_t keys = 0;   // how many fields the entry named, which `C_CRDGRP` holds to `select` alone
};
// 🔴 INSERTION ORDER, NOT SORTED. Two arms of one condition can touch the same atoms - a
// `C_CRD` with a `true` arm over a chain and a `false` arm over two of its residues is exactly
// that - and the LAST one applied wins. The reference walks the JSON object, which is insertion
// order; a `std::map` sorts, so "false" came before "true" and the false arm was overwritten
// instead of overwriting. Measured: 48 coordinates and 16 groups wrong on every structure.
using Arms = vector<std::pair<string, vector<Entry>>>;   // condition value -> entries, in order
using Spec = vector<std::pair<string, Arms>>;            // annotation name -> arms, in order

inline bool coerceBool(const string& v, const char* what) {
  string low = v;
  for (char& c : low) c = (char)tolower((unsigned char)c);
  if (low == "true") return true;
  if (low == "false") return false;
  fprintf(stderr, "%s: expected a boolean condition value (true/false), got '%s'\n", what,
          v.c_str());
  exit(1);
}

/** `getDefaultCoordinateGroups`: 0 where the conditioned coordinate is finite, -1 where not. */
inline vector<int> defaultCoordinateGroups(const atoms::AtomArray& a) {
  const size_t n = a.n();
  vector<int> groups(n, -1);
  auto it = a.ann.floats.find("condition_coordinate_1_atom");
  if (it == a.ann.floats.end() || it->second.size() != n * 3) return groups;
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(it->second[i * 3]) && std::isfinite(it->second[i * 3 + 1]) &&
        std::isfinite(it->second[i * 3 + 2])) {
      groups[i] = 0;
    }
  }
  return groups;
}

/** `CoordinateGroup.set_annotation`'s checks, as spec.js's `assertCoordinateGroups` has them. */
inline void assertCoordinateGroups(atoms::AtomArray& a, const vector<int>& groups,
                                   const vector<int>& old) {
  const size_t n = a.n();
  auto refuse = [](const char* why) {
    fprintf(stderr, "%s\n", why);
    exit(1);
  };
  if (groups.size() != n || old.size() != n) {
    refuse("Coordinate group annotation length does not match atom count.");
  }
  auto it = a.ann.floats.find("condition_coordinate_1_atom");
  const vector<double>* absolute = it != a.ann.floats.end() && it->second.size() == n * 3 ? &it->second : nullptr;
  auto finite3 = [](const double* v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); };
  auto unset3 = [](const double* v) { return std::isnan(v[0]) && std::isnan(v[1]) && std::isnan(v[2]); };
  for (size_t i = 0; i < n; ++i) {
    if (absolute && !finite3(&(*absolute)[i * 3]) && !unset3(&(*absolute)[i * 3])) {
      refuse("Absolute coordinate targets must be entirely finite or entirely unset (NaN) per atom.");
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if ((absolute && finite3(&(*absolute)[i * 3])) != (groups[i] == 0)) {
      refuse("Coordinate group 0 must match absolute coordinate conditioning; modify C_CRD first.");
    }
  }
  auto pit = a.ann.floats.find("condition_InternalCoordinate_1_atom");
  if (pit == a.ann.floats.end() || pit->second.size() != n * 3) return;
  // Exact O(n) group-preservation test: a positive new group `gid` matches an old positive group `p`
  // iff every atom in `gid` had `old[i] == p` AND `countNew[gid] == countOld[p]`.
  int maxNew = 0, maxOld = 0;
  for (size_t i = 0; i < n; ++i) {
    if (groups[i] > maxNew) maxNew = groups[i];
    if (old[i] > maxOld) maxOld = old[i];
  }
  double* intcrd = pit->second.data();
  if (maxNew <= 65536 && maxOld <= 65536) {
    vector<int> oldCnt((size_t)maxOld + 1, 0);
    vector<int> newCnt((size_t)maxNew + 1, 0);
    // firstOld[gid]: 0 = unseen, >0 = unique positive old group, -1 = invalid/mixed/non-positive
    vector<int> firstOld((size_t)maxNew + 1, 0);
    for (size_t i = 0; i < n; ++i) {
      const int p = old[i];
      if (p > 0) ++oldCnt[(size_t)p];
      const int g = groups[i];
      if (g > 0) {
        ++newCnt[(size_t)g];
        int& f = firstOld[(size_t)g];
        if (f == 0) f = (p > 0) ? p : -1;
        else if (f != p) f = -1;
      }
    }
    // A group whose members changed loses its saved targets, and takes new ones from the structure.
    for (size_t i = 0; i < n; ++i) {
      const int g = groups[i];
      const bool keep = g > 0 && firstOld[(size_t)g] > 0 &&
                        newCnt[(size_t)g] == oldCnt[(size_t)firstOld[(size_t)g]];
      if (!keep) {
        intcrd[i * 3] = NAN;
        intcrd[i * 3 + 1] = NAN;
        intcrd[i * 3 + 2] = NAN;
      }
    }
  } else {
    std::unordered_map<int, int> oldCnt, newCnt, firstOld;
    for (size_t i = 0; i < n; ++i) {
      const int p = old[i];
      if (p > 0) ++oldCnt[p];
      const int g = groups[i];
      if (g > 0) {
        ++newCnt[g];
        auto [itF, ins] = firstOld.emplace(g, (p > 0) ? p : -1);
        if (!ins && itF->second != p) itF->second = -1;
      }
    }
    for (size_t i = 0; i < n; ++i) {
      const int g = groups[i];
      bool keep = false;
      if (g > 0) {
        const int f = firstOld[g];
        keep = f > 0 && newCnt[g] == oldCnt[f];
      }
      if (!keep) {
        intcrd[i * 3] = NAN;
        intcrd[i * 3 + 1] = NAN;
        intcrd[i * 3 + 2] = NAN;
      }
    }
  }
}

/**
 * `separate_coordinate_groups` (spec.js): each input's internal-coordinate groups renumbered into
 * one namespace, so two files' group 1 do not become one rigid group. In place.
 */
inline void separateCoordinateGroups(vector<atoms::AtomArray>& arrays) {
  int next = 1;
  for (atoms::AtomArray& a : arrays) {
    const size_t n = a.n();
    auto have = a.ann.ints.find("condition_CoordinateGroup_1_atom");
    auto intcrd = a.ann.floats.find("condition_InternalCoordinate_1_atom");
    const bool hasIntCrd = (intcrd != a.ann.floats.end() && intcrd->second.size() == n * 3);
    if (have == a.ann.ints.end() || have->second.size() != n) {
      // defaultCoordinateGroups only produces -1 or 0 (never > 0), so no renumbering occurs.
      if (hasIntCrd) {
        for (size_t i = 0; i < n; ++i) {
          for (int c = 0; c < 3; ++c) {
            if (std::isfinite(intcrd->second[i * 3 + c])) {
              fprintf(stderr, "Internal coordinate targets exist outside internal coordinate groups.\n");
              exit(1);
            }
          }
        }
      }
      continue;
    }
    vector<int>& groups = have->second;
    if (hasIntCrd) {
      for (size_t i = 0; i < n; ++i) {
        if (groups[i] > 0) continue;
        for (int c = 0; c < 3; ++c) {
          if (std::isfinite(intcrd->second[i * 3 + c])) {
            fprintf(stderr, "Internal coordinate targets exist outside internal coordinate groups.\n");
            exit(1);
          }
        }
      }
    }
    int maxG = 0;
    for (size_t i = 0; i < n; ++i) if (groups[i] > maxG) maxG = groups[i];
    if (maxG <= 0) continue;
    if (maxG <= 65536) {
      vector<int> remap((size_t)maxG + 1, 0);
      for (size_t i = 0; i < n; ++i) {
        const int g = groups[i];
        if (g > 0) remap[(size_t)g] = 1;
      }
      for (int gid = 1; gid <= maxG; ++gid) {
        if (remap[(size_t)gid]) remap[(size_t)gid] = next++;
      }
      for (size_t i = 0; i < n; ++i) {
        const int g = groups[i];
        if (g > 0) groups[i] = remap[(size_t)g];
      }
    } else {
      vector<int> ids;
      for (const int g : groups) if (g > 0) ids.push_back(g);
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      std::unordered_map<int, int> remap;
      remap.reserve(ids.size());
      for (const int gid : ids) remap[gid] = next++;
      for (size_t i = 0; i < n; ++i) {
        const int g = groups[i];
        if (g > 0) groups[i] = remap[g];
      }
    }
  }
}

// `set_cath_condition` (shared/rfd4p/conditions.js `normalizeCatLabel`): a C.A.T label from the
// model's own vocabulary - `x.x.x`, `C.x.x`, `C.A.x` or `C.A.T` - with a fourth `.x` accepted and
// dropped, stored with a trailing `.x`. This appended `.x` to anything, so `3.40.50.20` became a
// five-field code and a typo became a label nothing maps.
inline string normalizeCatLabel(const string& value) {
  std::string_view label = value;
  std::string_view parts[4];
  size_t nParts = 0;
  bool tooMany = false;
  {
    size_t at = 0;
    while (true) {
      const size_t dot = label.find('.', at);
      const std::string_view seg = label.substr(at, dot == std::string_view::npos ? std::string_view::npos : dot - at);
      if (nParts < 4) parts[nParts++] = seg;
      else { tooMany = true; break; }
      if (dot == std::string_view::npos) break;
      at = dot + 1;
    }
  }
  if (!tooMany && nParts == 4 && parts[3] == "x") {
    label.remove_suffix(2);
    --nParts;
  }
  bool valid = false;
  if (!tooMany) {
    if (label == "x.x.x") {
      valid = true;
    } else if (nParts == 3) {
      if (parts[1] == "x" && parts[2] == "x") {
        valid = tables::CATH_C.count(string(parts[0])) > 0;
      } else if (parts[2] == "x") {
        string ca;
        ca.reserve(parts[0].size() + 1 + parts[1].size());
        ca.append(parts[0]);
        ca.push_back('.');
        ca.append(parts[1]);
        valid = tables::CATH_A.count(ca) > 0;
      } else {
        valid = tables::CATH_T.count(string(label)) > 0;
      }
    }
  }
  if (!valid) {
    fprintf(stderr, "Unknown CAT label '%s'; choose a C/A/T label from the model vocabulary, or "
                    "'x.x.x' to clear.\n", value.c_str());
    exit(1);
  }
  string out;
  out.reserve(label.size() + 2);
  out.append(label);
  out.append(".x");
  return out;
}

inline bool isBooleanText(const string& v) {
  string low = v;
  for (char& c : low) c = (char)tolower((unsigned char)c);
  return low == "true" || low == "false";
}

inline void applyConditions(atoms::AtomArray& a, const Spec& conditions,
                            const vector<int>& originalResId) {
  const size_t n = a.n();
  // 🔴 UPSTREAM'S CHECKS BEFORE ANYTHING IS WRITTEN (`condition_spec._apply_conditions`; spec.js
  // has the same), in its words: a direct `C_INTCRD`, a two-body name, a pipeline annotation, and
  // a `C_CRDGRP` value that is not a positive group id or entries naming more than `select`.
  for (const auto& [annotationName, values] : conditions) {
    auto it = tables::CONDITION_REGISTRY.find(annotationName);
    if (it == tables::CONDITION_REGISTRY.end()) continue;   // refused by name below
    const string& dtype = it->second.dtype;
    if (dtype == "intcrd") {
      fprintf(stderr, "C_INTCRD is a saved payload; edit C_CRDGRP instead.\n");
      exit(1);
    }
    if (dtype == "twobody") {
      fprintf(stderr, "'%s' resolves to 'basepair', a 2-body condition -- condition_spec has no "
                      "selection-pair grammar, so only 1-body conditions (per-atom or per-residue) "
                      "can be set here.\n", annotationName.c_str());
      exit(1);
    }
    if (dtype == "internal") {
      fprintf(stderr, "'%s' names %s, which the pipeline writes itself; this port does not take "
                      "it from a job.\n", annotationName.c_str(), it->second.fullName);
      exit(1);
    }
    if (dtype == "crdgrp") {
      for (const auto& [value, entries] : values) {
        if (value != "null" && !value.empty()) {
          bool digits = true;
          for (char c : value) digits = digits && isdigit((unsigned char)c);
          const long v = digits && value.size() < 9 ? atol(value.c_str()) : -1;
          if (!digits || !(v > 0 && v <= 32767)) {
            fprintf(stderr, "C_CRDGRP requires an integer ID from 1 to 32767; reserved IDs are not "
                            "editable.\n");
            exit(1);
          }
        }
        for (const Entry& e : entries) {
          if (e.keys != 1 || e.select.empty()) {
            fprintf(stderr, "C_CRDGRP entries must contain only select; the value is the group "
                            "ID.\n");
            exit(1);
          }
        }
      }
    }
  }
  const bool swapResId = (originalResId.size() == n);
  vector<int> realResId;
  if (swapResId) {
    realResId = std::move(a.site.resId);
    a.site.resId = originalResId;
  }
  // 🔴 ORDERED, because a later group's id depends on how many came before it.
  vector<std::pair<string, vector<int>>> pendingIndexGroups;
  std::unordered_map<string, size_t> pendingPos;
  vector<int> indices;

  for (const auto& [annotationName, values] : conditions) {
    // The registry, then the `C_SEQ_PROB_<token>` family (`resolveConditionSpec`):
    // upstream registers one sequence-probability condition per standard residue, under names
    // a fixed table does not hold.
    string full, dtype;
    double resolvedDefault = 0;
    try {
      const selection::query::Resolved r = selection::query::resolve(annotationName);
      full = r.fullName;
      dtype = r.dtype;
      if (r.def.t == selection::query::Q::NUM) resolvedDefault = r.def.d;
    } catch (const std::exception&) {
      fprintf(stderr, "condition '%s' is not in the registry\n", annotationName.c_str());
      exit(1);
    }
    const auto specIt = tables::CONDITION_REGISTRY.find(annotationName);
    const string enumName = specIt == tables::CONDITION_REGISTRY.end() ? "" : specIt->second.enumName;
    auto annSpec = tables::ANNOTATIONS_1BODY.find(full);
    // A column the table does not describe takes the condition's own default: NaN for a
    // sequence probability, which is "unspecified" - a 0 there would constrain every residue.
    const double fallback =
        annSpec == tables::ANNOTATIONS_1BODY.end() ? resolvedDefault : annSpec->second.fallback;
    const string fallbackText =
        annSpec == tables::ANNOTATIONS_1BODY.end() ? string() : string(annSpec->second.text);

    if (dtype == "crdgrp") {
      // 🔴 A COORDINATE GROUP IS ASSIGNED OVER THE WHOLE CONDITION AT ONCE and `null` means
      // "back to the default", which is 0 where the coordinate is conditioned and -1 where it
      // is not - not the literal -1, and not zero.
      const vector<int> defaults = defaultCoordinateGroups(a);
      auto git = a.ann.ints.find(full);
      if (git == a.ann.ints.end()) git = a.ann.ints.emplace(full, defaults).first;
      else if (git->second.size() != n) git->second = defaults;
      vector<int> groups = git->second;
      for (const auto& [value, entries] : values) {
        const bool isNull = value.empty() || value == "null";
        const int parsedVal = isNull ? 0 : atoi(value.c_str());
        for (const Entry& e : entries) {
          const vector<uint8_t> mask = selection::evalSelection(a, e.select);
          for (size_t i = 0; i < n; ++i) {
            if (!mask[i]) continue;
            groups[i] = isNull ? defaults[i] : parsedVal;
          }
        }
      }
      assertCoordinateGroups(a, groups, git->second);
      git->second = std::move(groups);
      continue;
    }

    for (const auto& [value, entries] : values) {
      vector<std::pair<string, vector<int>>> groupedIndices;
      std::unordered_map<string, size_t> groupedPos;
      for (const Entry& e : entries) {
        const vector<uint8_t> mask = selection::evalSelection(a, e.select);
        indices.clear();
        for (size_t i = 0; i < n; ++i) if (mask[i]) indices.push_back((int)i);

        const bool unindexedGroup =
            full == "condition_index_1_residue" && !coerceBool(value, annotationName.c_str());
        if (!unindexedGroup && e.hasGroup) {
          fprintf(stderr, "%s: `group:` is only meaningful for C_IDX (value false), not \"%s\".\n",
                  annotationName.c_str(), value.c_str());
          exit(1);
        }
        if (unindexedGroup) {
          if (!e.hasGroup) {
            fprintf(stderr, "%s: value %s requires a 'group:' field alongside 'select:'\n",
                    annotationName.c_str(), value.c_str());
            exit(1);
          }
          auto [pit, ins] = groupedPos.emplace(e.group, groupedIndices.size());
          if (ins) groupedIndices.push_back({e.group, {}});
          auto& dst = groupedIndices[pit->second].second;
          dst.insert(dst.end(), indices.begin(), indices.end());
          continue;
        }
        if (dtype == "coord") {
          const bool active = coerceBool(value, annotationName.c_str());
          auto fit = a.ann.floats.find(full);
          if (fit == a.ann.floats.end()) fit = a.ann.floats.emplace(full, vector<double>(n * 3, NAN)).first;
          else if (fit->second.size() != n * 3) fit->second.assign(n * 3, NAN);
          vector<double>& crd = fit->second;
          for (const int idx : indices) {
            crd[idx * 3] = active ? a.site.x[idx] : NAN;
            crd[idx * 3 + 1] = active ? a.site.y[idx] : NAN;
            crd[idx * 3 + 2] = active ? a.site.z[idx] : NAN;
          }
          // 🔴 AND THE COORDINATE GROUP IS RE-SYNCED, because `condition_coordinate` having
          // changed moves what the DEFAULT group is - but only where the condition was turned
          // ON, or where the group was not already a positive one somebody chose.
          const vector<int> defGrp = defaultCoordinateGroups(a);
          auto git = a.ann.ints.find("condition_CoordinateGroup_1_atom");
          vector<int> crdGrp = (git != a.ann.ints.end() && git->second.size() == n) ? git->second : defGrp;
          const vector<int> before = crdGrp;
          for (const int idx : indices) {
            if (active || crdGrp[idx] <= 0) crdGrp[idx] = defGrp[idx];
          }
          // `set_absolute_coordinate_conditioning` (spec.js has the note).
          assertCoordinateGroups(a, crdGrp, before);
          if (git != a.ann.ints.end()) git->second = std::move(crdGrp);
          else a.ann.ints.emplace("condition_CoordinateGroup_1_atom", std::move(crdGrp));
        } else if (dtype == "seq") {
          // 🔴 TRUE OR FALSE AND NOTHING ELSE: a sequence condition copies the residue's own
          // identity (upstream's `ground_truth_value`) or masks it. This also took a literal
          // residue name - `C_SEQ: {ALA: ...}` - which upstream refuses as not a boolean.
          auto sit = a.ann.strings.find(full);
          if (sit == a.ann.strings.end()) sit = a.ann.strings.emplace(full, vector<string>(n, "<M>")).first;
          else if (sit->second.size() != n) sit->second.assign(n, "<M>");
          vector<string>& seq = sit->second;
          const bool on = coerceBool(value, annotationName.c_str());
          for (const int idx : indices) seq[idx] = on ? a.site.resName[idx] : string("<M>");
        } else if (dtype == "bool") {
          auto iit = a.ann.ints.find(full);
          if (iit == a.ann.ints.end()) iit = a.ann.ints.emplace(full, vector<int>(n, (int)fallback)).first;
          else if (iit->second.size() != n) iit->second.assign(n, (int)fallback);
          vector<int>& col = iit->second;
          const int bv = coerceBool(value, annotationName.c_str()) ? 1 : 0;
          for (const int idx : indices) col[idx] = bv;
        } else if (dtype == "enum") {
          auto iit = a.ann.ints.find(full);
          if (iit == a.ann.ints.end()) iit = a.ann.ints.emplace(full, vector<int>(n, (int)fallback)).first;
          else if (iit->second.size() != n) iit->second.assign(n, (int)fallback);
          vector<int>& col = iit->second;
          int enumVal = 0;
          const size_t start = (!value.empty() && value[0] == '-') ? 1u : 0u;
          bool numeric = start < value.size();
          for (size_t k = start; k < value.size(); ++k) {
            if (!isdigit((unsigned char)value[k])) { numeric = false; break; }
          }
          if (numeric) {
            // `coerce_enum_value`: an integer must BE a member's value.
            auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), enumVal);
            if (ec != std::errc{} || ptr != value.data() + value.size()) {
              fprintf(stderr, "Invalid enum value %s for %s\n", value.c_str(),
                      annotationName.c_str());
              exit(1);
            }
            auto members = tables::CONDITION_ENUMS.find(enumName);
            bool member = false;
            if (members != tables::CONDITION_ENUMS.end()) {
              for (const auto& [name, v] : members->second) member = member || v == enumVal;
            }
            if (!member) {
              fprintf(stderr, "Invalid enum value %s for %s\n", value.c_str(),
                      annotationName.c_str());
              exit(1);
            }
          } else {
            auto members = tables::CONDITION_ENUMS.find(enumName);
            if (members == tables::CONDITION_ENUMS.end()) {
              fprintf(stderr, "condition '%s' names enum '%s', which is not a table here\n",
                      annotationName.c_str(), enumName.c_str());
              exit(1);
            }
            auto hit = members->second.find(value);
            if (hit == members->second.end()) {
              fprintf(stderr, "Invalid enum value %s for %s\n", value.c_str(),
                      annotationName.c_str());
              exit(1);
            }
            enumVal = hit->second;
          }
          for (const int idx : indices) col[idx] = enumVal;
        } else if (dtype == "centroid") {
          auto fit = a.ann.floats.find(full);
          if (fit == a.ann.floats.end()) fit = a.ann.floats.emplace(full, vector<double>(n * 3, NAN)).first;
          else if (fit->second.size() != n * 3) fit->second.assign(n * 3, NAN);
          vector<double>& col = fit->second;
          vector<double> parts;
          bool ok = true;
          for (const string& p : selection::splitTopLevel(value, ',')) {
            const string t = selection::trim(p);
            char* end = nullptr;
            const double v = strtod(t.c_str(), &end);
            if (t.empty() || !end || *end != '\0' || !std::isfinite(v)) ok = false;
            parts.push_back(v);
          }
          // 🔴 EXACTLY THREE, AS UPSTREAM'S `parse_centroid_value` REQUIRES. Fewer was refused
          // here as a deliberate divergence from the page, which stored `slice(0, 3)` - two
          // numbers as a two-element "point" - and more were truncated on both sides. Upstream
          // refuses anything but three, and now so do both ports.
          if (parts.size() != 3 || !ok) {
            fprintf(stderr, "ChainCentroid value must have exactly 3 components (x, y, z), got "
                            "'%s'.\n", value.c_str());
            exit(1);
          }
          for (const int idx : indices) {
            col[idx * 3] = parts[0];
            col[idx * 3 + 1] = parts[1];
            col[idx * 3 + 2] = parts[2];
          }
        } else if (dtype == "cath") {
          // `set_cath_condition`: a label from the model's vocabulary, see `normalizeCatLabel`.
          // (This appended `.x` to whatever it was given, as the page did - so `3.40.50.20`
          // became a five-field code and a one-level `3` became `3.x`, both labels upstream
          // refuses and nothing maps.)
          auto sit = a.ann.strings.find(full);
          if (sit == a.ann.strings.end()) sit = a.ann.strings.emplace(full, vector<string>(n, "x.x.x.x")).first;
          else if (sit->second.size() != n) sit->second.assign(n, "x.x.x.x");
          vector<string>& col = sit->second;
          const string cath = normalizeCatLabel(value);
          for (const int idx : indices) col[idx] = cath;
        } else if (dtype == "int") {   // C_IDXGRP: the atoms not selected keep their default groups
          int group = 0;
          const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), group);
          if (ec != std::errc{} || ptr != value.data() + value.size() || std::to_string(group) != value) {
            fprintf(stderr, "%s takes a group number, not \"%s\".\n", annotationName.c_str(), value.c_str());
            exit(1);
          }
          auto iit = a.ann.ints.find(full);
          if (iit == a.ann.ints.end()) iit = a.ann.ints.emplace(full, atoms::defaultIndexGroups(a)).first;
          else if (iit->second.size() != n) iit->second = atoms::defaultIndexGroups(a);
          vector<int>& col = iit->second;
          for (const int idx : indices) col[idx] = group;
        } else if (dtype == "float") {
          // A number, which a boolean is not and NaN is not either (`Number('abc')` wrote NaN,
          // which for a sequence probability means "unspecified", silently).
          const string num = selection::trim(value);   // `Number()` ignores surrounding space
          char* end = nullptr;
          const double f = strtod(num.c_str(), &end);
          if (isBooleanText(num) || num.empty() || (end && *end) || !std::isfinite(f)) {
            fprintf(stderr, "%s writes a number, so it cannot take \"%s\".\n",
                    annotationName.c_str(), value.c_str());
            exit(1);
          }
          auto fit = a.ann.floats.find(full);
          if (fit == a.ann.floats.end()) fit = a.ann.floats.emplace(full, vector<double>(n, fallback)).first;
          else if (fit->second.size() != n) fit->second.assign(n, fallback);
          vector<double>& col = fit->second;
          for (const int idx : indices) col[idx] = f;
        } else {
          if (isBooleanText(value)) {
            fprintf(stderr, "%s writes a value, so it cannot take \"%s\".\n", full.c_str(),
                    value.c_str());
            exit(1);
          }
          auto sit = a.ann.strings.find(full);
          if (sit == a.ann.strings.end()) sit = a.ann.strings.emplace(full, vector<string>(n, fallbackText)).first;
          else if (sit->second.size() != n) sit->second.assign(n, fallbackText);
          vector<string>& col = sit->second;
          for (const int idx : indices) col[idx] = value;
        }
      }

      if (!groupedIndices.empty()) {
        auto iit = a.ann.ints.find("condition_index_1_residue");
        if (iit == a.ann.ints.end()) iit = a.ann.ints.emplace("condition_index_1_residue", vector<int>(n, 1)).first;
        else if (iit->second.size() != n) iit->second.assign(n, 1);
        vector<int>& isIdxCol = iit->second;
        for (const auto& [label, idxs] : groupedIndices) {
          for (const int idx : idxs) isIdxCol[idx] = 0;
          auto [pit, ins] = pendingPos.emplace(label, pendingIndexGroups.size());
          if (ins) pendingIndexGroups.push_back({label, {}});
          auto& dst = pendingIndexGroups[pit->second].second;
          dst.insert(dst.end(), idxs.begin(), idxs.end());
        }
      }
    }
  }

  // 🔴 A GROUP IS NUMBERED AFTER EVERY DEFAULT GROUP, AND AN EMPTY ONE TAKES NO NUMBER. The ids
  // start past the highest the default grouping produced, and a label whose atoms all turned
  // out to be indexed anyway is SKIPPED rather than given an id nothing carries - which would
  // shift every later group by one.
  if (!pendingIndexGroups.empty()) {
    vector<int> groupIds = atoms::defaultIndexGroups(a);
    const vector<int>& isIndexed = a.ann.ints["condition_index_1_residue"];
    // `sync_index_groups` (RFD4-Proteina conditions_reporting.py:309-329, preserve_manual_edits): two atoms share a
    // group iff they share both the default group and the current one - for every atom, a contig's new segment too,
    // which carries the group upstream's sentinel is given (contig.h; atomworks expandable_segment.py:70-88)
    if (const auto given = a.ann.ints.find("condition_index-group_1_token");
        given != a.ann.ints.end() && given->second.size() == n) {
      struct KeyIdx { uint64_t key; size_t idx; };
      vector<KeyIdx> items(n);
      for (size_t i = 0; i < n; ++i) {
        const uint64_t hi = (uint64_t)((uint32_t)groupIds[i] ^ 0x80000000u);
        const uint64_t lo = (uint64_t)((uint32_t)given->second[i] ^ 0x80000000u);
        items[i] = {(hi << 32) | lo, i};
      }
      std::sort(items.begin(), items.end(), [](const KeyIdx& x, const KeyIdx& y) { return x.key < y.key; });
      int count = -1;
      uint64_t prevKey = 0;
      for (size_t i = 0; i < n; ++i) {
        if (i == 0 || items[i].key != prevKey) {
          ++count;
          prevKey = items[i].key;
        }
        groupIds[items[i].idx] = count;
      }
    }
    int nextId = -1;
    for (const int v : groupIds) nextId = std::max(nextId, v);
    ++nextId;
    for (const auto& [label, idxs] : pendingIndexGroups) {
      bool any = false;
      for (const int idx : idxs) {
        if (!isIndexed[idx]) {
          groupIds[idx] = nextId;
          any = true;
        }
      }
      if (any) ++nextId;
    }
    a.ann.ints["condition_index-group_1_token"] = std::move(groupIds);
  }

  if (swapResId) a.site.resId = std::move(realResId);
  a.ids = cif::computeIds(a.site, a.bonds);
}

}  // namespace conditions
}  // namespace rfd4p
