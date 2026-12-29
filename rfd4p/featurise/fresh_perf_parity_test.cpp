#include "fresh.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace rfd4p;
using namespace rfd4p::fresh;
using Clock = std::chrono::steady_clock;

static double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

static void mix(uint64_t& h, const void* p, size_t n) noexcept {
  const auto* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

static uint64_t hashBlock(const cif::Block& blk) {
  uint64_t h = 14695981039346656037ULL;
  for (const auto& [cat, cols] : blk) {
    mix(h, cat.data(), cat.size());
    for (const auto& [colName, vals] : cols) {
      mix(h, colName.data(), colName.size());
      const size_t sz = vals.size();
      mix(h, &sz, sizeof(sz));
      for (const auto& v : vals) {
        const size_t vl = v.size();
        mix(h, &vl, sizeof(vl));
        mix(h, v.data(), vl);
      }
    }
  }
  return h;
}

static std::string fmt3(double v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.3f", v);
  return buf;
}

static cif::Block makeRawProtein(int chains, int lenPerChain, bool withAltlocs, bool withAids, bool withMissingSeq) {
  static const char* const res20[20] = {
      "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
      "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
  cif::Block blk;
  auto& as = blk["atom_site"];
  auto& ent = blk["entity"];
  auto& ep = blk["entity_poly"];
  auto& eps = blk["entity_poly_seq"];

  auto pushAtom = [&](const char* grp, const char* elem, const char* atom, const char* alt,
                      const char* comp, const std::string& ch, const std::string& entId,
                      const std::string& lseq, const std::string& aseq,
                      double x, double y, double z, const char* occ, const char* bfac, const char* chg) {
    as["group_PDB"].push_back(grp);
    as["type_symbol"].push_back(elem);
    as["label_atom_id"].push_back(atom);
    as["auth_atom_id"].push_back(atom);
    as["label_alt_id"].push_back(alt);
    as["label_comp_id"].push_back(comp);
    as["auth_comp_id"].push_back(comp);
    as["label_asym_id"].push_back(ch);
    as["auth_asym_id"].push_back(ch);
    as["label_entity_id"].push_back(entId);
    as["label_seq_id"].push_back(lseq);
    as["auth_seq_id"].push_back(aseq);
    as["Cartn_x"].push_back(fmt3(x));
    as["Cartn_y"].push_back(fmt3(y));
    as["Cartn_z"].push_back(fmt3(z));
    as["occupancy"].push_back(occ);
    as["B_iso_or_equiv"].push_back(bfac);
    as["pdbx_formal_charge"].push_back(chg);
    as["pdbx_PDB_model_num"].push_back("1");
  };

  for (int c = 0; c < chains; ++c) {
    const std::string ch(1, static_cast<char>('A' + c));
    const std::string entId = std::to_string(c + 1);
    ent["id"].push_back(entId);
    ent["type"].push_back("polymer");
    ep["entity_id"].push_back(entId);
    ep["type"].push_back("polypeptide(L)");
    for (int i = 0; i < lenPerChain; ++i) {
      const int seqNum = i + 1;
      const char* comp = res20[i % 20];
      eps["entity_id"].push_back(entId);
      eps["num"].push_back(std::to_string(seqNum));
      eps["mon_id"].push_back(comp);
      if (withMissingSeq && (i % 17 == 5)) continue;  // unmodeled residue gap
      const std::string seqS = std::to_string(seqNum);
      const double bx = c * 35.0 + i * 3.8;
      const double by = 2.0 * std::sin(i * 0.2);
      const double bz = 2.0 * std::cos(i * 0.2);
      const auto it = tables::CCD_TEMPLATES.find(comp);
      if (it == tables::CCD_TEMPLATES.end()) continue;
      const auto& tmpl = it->second;
      int ai = 0;
      for (const auto& ta : tmpl.atoms) {
        if (std::strcmp(ta.element, "H") == 0) continue;
        const bool altRes = withAltlocs && (i % 3 == 0) && (ai >= 4) && (ai <= 6);
        const double ox = bx + 0.4 * (ai % 4);
        const double oy = by + 0.4 * (ai / 4);
        const double oz = bz;
        if (altRes) {
          pushAtom("ATOM", ta.element, ta.name, "A", comp, ch, entId, seqS, seqS, ox, oy, oz, "0.6", "20.0", "?");
          pushAtom("ATOM", ta.element, ta.name, "B", comp, ch, entId, seqS, seqS, ox + 0.8, oy + 0.3, oz, "0.4", "22.0", "?");
        } else {
          const char* useGrp = "ATOM";
          const char* useComp = comp;
          const char* useAtom = ta.name;
          const char* useEl = ta.element;
          if (std::strcmp(comp, "MET") == 0 && std::strcmp(ta.name, "SD") == 0 && !withAltlocs && (i % 24 == 12)) {
            useGrp = "HETATM"; useComp = "MSE"; useAtom = "SE"; useEl = "SE";
          }
          pushAtom(useGrp, useEl, useAtom, ".", useComp, ch, entId, seqS, seqS, ox, oy, oz, "1.0", "18.5", "?");
        }
        ++ai;
      }
    }
  }
  // Add a few waters
  const std::string wEnt = std::to_string(chains + 1);
  ent["id"].push_back(wEnt);
  ent["type"].push_back("water");
  for (int w = 0; w < 20; ++w) {
    pushAtom("HETATM", "O", "O", ".", w % 2 ? "HOH" : "DOD", "W", wEnt, ".", std::to_string(w + 1),
             10.0 + w, 5.0, 5.0, "1.0", "30.0", "?");
  }
  // Optional crystallization aids (1 covalently bound, others free)
  if (withAids) {
    static const char* const aidCodes[] = {"SO4", "GOL", "EDO", "PO4", "DMS", "CL", "NA"};
    for (int a = 0; a < 18; ++a) {
      const char* code = aidCodes[a % 7];
      const std::string ch = std::string("Z") + std::to_string(a);
      const std::string entId = std::to_string(chains + 2 + a);
      ent["id"].push_back(entId);
      ent["type"].push_back("non-polymer");
      const std::string aseq = std::to_string(a + 1);
      const auto it = tables::CCD_TEMPLATES.find(code);
      if (it != tables::CCD_TEMPLATES.end()) {
        int ai = 0;
        for (const auto& ta : it->second.atoms) {
          if (std::strcmp(ta.element, "H") == 0) continue;
          pushAtom("HETATM", ta.element, ta.name, ".", code, ch, entId, ".", aseq,
                   50.0 + a * 6.0 + ai * 0.5, 10.0, 10.0, "1.0", "35.0", "?");
          ++ai;
        }
      } else {
        pushAtom("HETATM", code[0] == 'C' ? "CL" : "NA", code, ".", code, ch, entId, ".", aseq,
                 50.0 + a * 6.0, 10.0, 10.0, "1.0", "35.0", "?");
      }
    }
    auto& sc = blk["struct_conn"];
    sc["conn_type_id"].push_back("covale");
    sc["ptnr1_label_asym_id"].push_back("A");
    sc["ptnr1_label_seq_id"].push_back("1");
    sc["ptnr1_label_atom_id"].push_back("OG");
    sc["ptnr1_auth_seq_id"].push_back("1");
    sc["ptnr2_label_asym_id"].push_back("Z0");
    sc["ptnr2_label_seq_id"].push_back(".");
    sc["ptnr2_label_atom_id"].push_back("S");
    sc["ptnr2_auth_seq_id"].push_back("1");
  }
  return blk;
}

template <class Fn>
static bool throwsContains(Fn&& fn, const char* needle) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
  return false;
}

int main(int argc, char** argv) {
  bool dump = false, bench = false;
  int scale = 1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--dump")) dump = true;
    else if (!std::strcmp(argv[i], "--bench")) bench = true;
    else if (!std::strcmp(argv[i], "--scale") && i + 1 < argc) scale = std::stoi(argv[++i]);
  }

  const cif::Block bLarge = makeRawProtein(2, 400, false, false, true);
  const cif::Block bAlt = makeRawProtein(2, 120, true, false, false);
  const cif::Block bAids = makeRawProtein(2, 200, false, true, false);
  const cif::Block bBoth = makeRawProtein(2, 160, true, true, true);

  if (dump || !bench) {
    std::printf("large=%016llx\n", (unsigned long long)hashBlock(prepareFreshBlock(bLarge, {})));
    std::printf("alt=%016llx\n", (unsigned long long)hashBlock(prepareFreshBlock(bAlt, {})));
    std::printf("aids=%016llx\n", (unsigned long long)hashBlock(prepareFreshBlock(bAids, {})));
    std::printf("both=%016llx\n", (unsigned long long)hashBlock(prepareFreshBlock(bBoth, {})));

    // Custom chem_comp_atom + chem_comp template path
    cif::Block bCust = makeRawProtein(1, 3, false, false, false);
    auto& ca = bCust["chem_comp_atom"];
    ca["comp_id"] = {"ZZZ", "ZZZ"};
    ca["atom_id"] = {"C1", "O1"};
    ca["alt_atom_id"] = {"C1", "O1"};
    ca["type_symbol"] = {"c", "o"};
    ca["charge"] = {"0", "-1"};
    ca["pdbx_leaving_atom_flag"] = {"N", "N"};
    auto& cc = bCust["chem_comp"];
    cc["id"] = {"ZZZ"};
    cc["type"] = {"non-polymer"};
    auto& as = bCust["atom_site"];
    as["group_PDB"].push_back("HETATM"); as["type_symbol"].push_back("c");
    as["label_atom_id"].push_back("O1"); as["auth_atom_id"].push_back("O1");
    as["label_alt_id"].push_back("."); as["label_comp_id"].push_back("ZZZ");
    as["auth_comp_id"].push_back("ZZZ"); as["label_asym_id"].push_back("L");
    as["auth_asym_id"].push_back("L"); as["label_entity_id"].push_back("9");
    as["label_seq_id"].push_back("."); as["auth_seq_id"].push_back("1");
    as["Cartn_x"].push_back("1.000"); as["Cartn_y"].push_back("2.000"); as["Cartn_z"].push_back("3.000");
    as["occupancy"].push_back("1.0"); as["B_iso_or_equiv"].push_back("10.0");
    as["pdbx_formal_charge"].push_back("?"); as["pdbx_PDB_model_num"].push_back("1");
    std::printf("custom=%016llx\n", (unsigned long long)hashBlock(prepareFreshBlock(bCust, {})));

    // Error paths
    cif::Block empty;
    if (!throwsContains([&] { (void)prepareFreshBlock(empty, {}); }, "_atom_site")) return 1;
    cif::Block badMix = makeRawProtein(1, 2, false, false, false);
    badMix["atom_site"]["label_seq_id"][0] = ".";
    if (!throwsContains([&] { (void)prepareFreshBlock(badMix, {}); }, "mixes defined and missing")) return 1;
    cif::Block badX = makeRawProtein(1, 3, false, false, false);
    badX["atom_site"]["type_symbol"][0] = "X";
    if (!throwsContains([&] { (void)prepareFreshBlock(badX, {}); }, "Unresolved link valence")) return 1;
    std::printf("errors=OK\n");
  }

  if (bench) {
    // Warm static CCD template tables once
    (void)prepareFreshBlock(bLarge, {});
    auto run = [](const char* name, int reps, auto fn) {
      auto t0 = Clock::now();
      size_t sink = 0;
      for (int r = 0; r < reps; ++r) sink += fn();
      auto t1 = Clock::now();
      std::printf("%-22s %8.3f ms (reps=%d sink=%zu)\n", name, elapsedMs(t0, t1) / reps, reps, sink);
    };
    run("prepare_large_800r", 10 * scale, [&] { return prepareFreshBlock(bLarge, {}).at("atom_site").at("id").size(); });
    run("prepare_alt_240r", 10 * scale, [&] { return prepareFreshBlock(bAlt, {}).at("atom_site").at("id").size(); });
    run("prepare_aids_400r", 8 * scale, [&] { return prepareFreshBlock(bAids, {}).at("atom_site").at("id").size(); });
    run("prepare_both_320r", 8 * scale, [&] { return prepareFreshBlock(bBoth, {}).at("atom_site").at("id").size(); });
    run("validateSeq_800r", 100 * scale, [&] { validateLabelSeqIds(bLarge); return 1; });
  }
  return 0;
}
