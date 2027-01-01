// Offline regression for float-cast-overflow, column bounds, and null-deref guards in rfd4p/src/oracle.h.
// Compile & run:
//   g++ -std=c++20 -O0 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise rfd4p/featurise/oracle_float_and_transfer_bounds_test.cpp -o /tmp/oracle_flt_test && /tmp/oracle_flt_test
#include "../src/oracle.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

void expectThrow(const char* msg, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL (expected throw): %s\n", msg);
  ++gFails;
}

using rfd4p::metrics::Array;

void addAtom(Array& a, const std::string& chain, int resId, const std::string& resName,
             const std::string& atomName, const std::string& elem, bool isPolymer, bool isProtein,
             float x, float y, float z) {
  const int idx = a.n++;
  a.coord.push_back(x);
  a.coord.push_back(y);
  a.coord.push_back(z);
  a.resName.push_back(resName);
  a.atomName.push_back(atomName);
  a.element.push_back(elem);
  a.chainId.push_back(chain);
  a.insCode.push_back("");
  a.chainIid.push_back(chain + "_1");
  a.compType.push_back(isPolymer ? "L-PEPTIDE LINKING" : "NON-POLYMER");
  a.cSeq.push_back(resName);
  a.resId.push_back(resId);
  a.tokenId.push_back(idx);
  a.cSec.push_back(0);
  a.isPolymer.push_back(isPolymer ? 1 : 0);
  a.isProtein.push_back(isProtein ? 1 : 0);
  a.atomize.push_back(0);
  a.crd.push_back(0);
  a.internal.push_back(0);
  a.hot.push_back(0);
  a.uii.push_back(0);
  a.hasInput.push_back(0);
  a.seqProb.push_back({});
  a.charge.push_back(0);
  a.coordGroup.push_back(0);
  a.molIid.push_back(0);
  a.molEntity.push_back(0);
  a.condAt.push_back(-1);
  a.crdsrc.push_back(0);
  a.grafted.push_back(0);
  a.pnUnit.push_back(chain);
  a.crdValue.push_back({NAN, NAN, NAN});
  a.intCrd.push_back({NAN, NAN, NAN});
}

Array makeTwoChainDesign() {
  Array d;
  addAtom(d, "A", 1, "ALA", "N", "N", true, true, 0.f, 0.f, 0.f);
  addAtom(d, "A", 1, "ALA", "CA", "C", true, true, 1.45f, 0.f, 0.f);
  addAtom(d, "B", 1, "GLY", "N", "N", true, true, 5.f, 0.f, 0.f);
  addAtom(d, "B", 1, "GLY", "CA", "C", true, true, 6.45f, 0.f, 0.f);
  return d;
}

}  // namespace

int main() {
  const std::string pid = std::to_string(getpid());

  // 1. detail::parseFloatVec rejects values outside float range instead of UB.
  {
    std::vector<float> out;
    lf::JsonReader r("[1.0, 1e40]");
    check(!rfd4p::oracle::detail::parseFloatVec(r, out), "parseFloatVec rejects 1e40");

    out.clear();
    lf::JsonReader rOk("[1.25, -2.5]");
    check(rfd4p::oracle::detail::parseFloatVec(rOk, out) && out.size() == 2 && out[0] == 1.25f && out[1] == -2.5f,
          "parseFloatVec accepts finite in-range floats");
  }

  // 2. af3Summary rejects >FLT_MAX values in atom_plddts and pae (both fast path and fallback).
  {
    const std::string sump = "/tmp/oracle_flt_af3_sum_" + pid + ".json";
    const std::string confp = "/tmp/oracle_flt_af3_conf_" + pid + ".json";
    { std::ofstream f(sump); f << "{\"ptm\":0.5}"; }
    {
      std::ofstream f(confp);
      f << "{\"atom_plddts\":[1e40],\"atom_chain_ids\":[\"A\"],\"token_chain_ids\":[\"A\"],\"pae\":[[0.0]]}";
    }
    expectThrow("af3Summary rejects >FLT_MAX atom_plddts", [&] {
      (void)rfd4p::oracle::af3Summary(sump, confp, {});
    });
    {
      std::ofstream f(confp);
      f << "{\"atom_plddts\":[90.0],\"atom_chain_ids\":[\"A\"],\"token_chain_ids\":[\"A\"],\"pae\":[[1e40]]}";
    }
    expectThrow("af3Summary rejects >FLT_MAX pae", [&] {
      (void)rfd4p::oracle::af3Summary(sump, confp, {});
    });
    std::remove(sump.c_str());
    std::remove(confp.c_str());
  }

  // 3. af2Summary rejects >FLT_MAX values in plddt and pae.
  {
    const std::string base = "/tmp/oracle_flt_af2_" + pid;
    const std::string rawp = base + "_model_raw_confidences.json";
    const std::string logp = base + "_model_pae_logits.f32";
    {
      std::ofstream f(logp, std::ios::binary);
      const std::vector<float> z(64, 0.f);
      f.write(reinterpret_cast<const char*>(z.data()), (std::streamsize)(z.size() * sizeof(float)));
    }
    {
      std::ofstream f(rawp);
      f << "{\"plddt\":[1e40],\"pae\":[0.0],\"ptm\":0.5}";
    }
    expectThrow("af2Summary rejects >FLT_MAX plddt", [&] {
      (void)rfd4p::oracle::af2Summary(base, {"A"}, {1}, "model_1_ptm");
    });
    {
      std::ofstream f(rawp);
      f << "{\"plddt\":[90.0],\"pae\":[1e40],\"ptm\":0.5}";
    }
    expectThrow("af2Summary rejects >FLT_MAX pae", [&] {
      (void)rfd4p::oracle::af2Summary(base, {"A"}, {1}, "model_1_ptm");
    });
    std::remove(rawp.c_str());
    std::remove(logp.c_str());
  }

  // 4. chainOfInterestOf: negative n, n==0 with stale chainIid, and short parallel columns.
  {
    Array neg = makeTwoChainDesign();
    neg.n = -1;
    expectThrow("chainOfInterestOf rejects negative n", [&] {
      (void)rfd4p::oracle::chainOfInterestOf(neg);
    });

    // n == 0 with non-empty stale chainIid previously divided 0/0 -> NaN -> empty least -> OOB *min_element.
    Array stale;
    stale.n = 0;
    stale.chainIid = {"A_1", "B_1"};
    const auto [coiEmpty, unambEmpty] = rfd4p::oracle::chainOfInterestOf(stale);
    check(coiEmpty.empty() && unambEmpty, "chainOfInterestOf with n==0 ignores stale chainIid");

    Array shortIsProt = makeTwoChainDesign();
    shortIsProt.isProtein.pop_back();
    expectThrow("chainOfInterestOf rejects short isProtein", [&] {
      (void)rfd4p::oracle::chainOfInterestOf(shortIsProt);
    });

    Array shortCseq = makeTwoChainDesign();
    shortCseq.cSeq.pop_back();
    expectThrow("chainOfInterestOf rejects short cSeq", [&] {
      (void)rfd4p::oracle::chainOfInterestOf(shortCseq);
    });

    Array shortCrd = makeTwoChainDesign();
    shortCrd.crd.pop_back();
    expectThrow("chainOfInterestOf rejects short crd", [&] {
      (void)rfd4p::oracle::chainOfInterestOf(shortCrd);
    });
  }

  // 5. transfer & refoldCif bounds checks.
  {
    rfd4p::oracle::Prepared p;
    p.design = makeTwoChainDesign();
    p.foldChain = {"A", "A", "B", "B"};
    std::vector<double> plddt;

    {
      rfd4p::oracle::Prepared bad = p;
      bad.design.n = -1;
      expectThrow("transfer rejects negative n", [&] {
        (void)rfd4p::oracle::transfer(bad, {}, plddt);
      });
    }
    {
      rfd4p::oracle::Prepared bad = p;
      bad.foldChain.pop_back();
      expectThrow("transfer rejects short foldChain", [&] {
        (void)rfd4p::oracle::transfer(bad, {}, plddt);
      });
    }
    {
      rfd4p::oracle::Prepared bad = p;
      bad.design.coord.pop_back();
      expectThrow("transfer rejects short design coord", [&] {
        (void)rfd4p::oracle::transfer(bad, {}, plddt);
      });
    }
    {
      rfd4p::oracle::Prepared bad = p;
      bad.design.atomName.pop_back();
      expectThrow("transfer rejects short atomName", [&] {
        (void)rfd4p::oracle::transfer(bad, {}, plddt);
      });
    }

    Array badCif = makeTwoChainDesign();
    badCif.element.pop_back();
    const std::vector<double> coords(badCif.coord.begin(), badCif.coord.end());
    expectThrow("refoldCif rejects short element column", [&] {
      (void)rfd4p::oracle::refoldCif(badCif, coords, {});
    });
  }

  // 6. refoldingMetrics: >FLT_MAX refold coord, NaN coord preservation, and null/missing refolds map entries.
  {
    rfd4p::oracle::Refold r;
    r.design = makeTwoChainDesign();
    r.coord.assign((size_t)r.design.n * 3, 0.0);
    r.coord[0] = 1.0e40;
    expectThrow("refoldingMetrics rejects >FLT_MAX refold coord", [&] {
      (void)rfd4p::oracle::refoldingMetrics(r, {}, {});
    });

    // Missing residue NaN coordinates must still be accepted cleanly.
    r.coord[0] = std::numeric_limits<double>::quiet_NaN();
    const auto emptyMetrics = rfd4p::oracle::refoldingMetrics(r, {}, {});
    check(emptyMetrics.empty(), "refoldingMetrics accepts NaN missing coordinates");

    // Null pointer in refolds map for refolded_apo_holo_rmsd must throw instead of SIGSEGV.
    r.coord[0] = 0.0;
    const std::vector<std::string> apoTags = {"is_refold:apo", "exists_refold:untransformed"};
    const std::map<std::string, const rfd4p::oracle::Refold*> nullMap = {
        {"apo", nullptr},
        {"untransformed", &r},
    };
    expectThrow("refoldingMetrics rejects null apo pointer", [&] {
      (void)rfd4p::oracle::refoldingMetrics(r, apoTags, nullMap);
    });
    const std::map<std::string, const rfd4p::oracle::Refold*> missingMap = {
        {"apo", &r},
    };
    expectThrow("refoldingMetrics rejects missing untransformed key", [&] {
      (void)rfd4p::oracle::refoldingMetrics(r, apoTags, missingMap);
    });
  }

  if (gFails != 0) return 1;
  std::printf("PASS oracle_float_and_transfer_bounds_test\n");
  return 0;
}
