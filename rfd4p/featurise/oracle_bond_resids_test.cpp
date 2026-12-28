// Offline regression for 1-based chain-local residue indices in rfd4p::oracle::prepare bondedAtomPairs.
// Run from repo root using the CPU generate.cuh stub:
//   d=$(mktemp -d) && mkdir -p "$d/rfd4p/src" "$d/rfd4p/featurise" "$d/featurise" && \
//   ln -s "$PWD"/featurise/* "$d/featurise/" && ln -s "$PWD"/rfd4p/featurise/* "$d/rfd4p/featurise/" && \
//   ln -s "$PWD"/rfd4p/src/{oracle.h,metrics.h,metrics_tags.h,superpose.h,symmetry.h} "$d/rfd4p/src/" && \
//   ln -s "$PWD"/rfd4p/featurise/oracle_test_cpu/generate.cuh "$d/rfd4p/src/generate.cuh" && \
//   c++ -std=c++17 -O2 "$d/rfd4p/featurise/oracle_bond_resids_test.cpp" -o "$d/test" && "$d/test" && rm -rf "$d"
#include "../src/oracle.h"
#include "../../featurise/job.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using rfd4p::metrics::Array;

static int addAtom(Array& a, const std::string& chain, int resId, const std::string& ins,
                   const std::string& resName, const std::string& atomName, const std::string& elem,
                   bool isPolymer, bool isProtein, float x) {
  const int idx = a.n++;
  a.coord.push_back(x); a.coord.push_back(0.0f); a.coord.push_back(0.0f);
  a.resName.push_back(resName);
  a.atomName.push_back(atomName);
  a.element.push_back(elem);
  a.chainId.push_back(chain);
  a.insCode.push_back(ins);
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
  a.coordGroup.push_back(-1);
  a.molIid.push_back(0);
  a.molEntity.push_back(0);
  a.condAt.push_back(-1);
  a.crdsrc.push_back(0);
  a.grafted.push_back(0);
  a.pnUnit.push_back(chain);
  a.crdValue.push_back({NAN, NAN, NAN});
  a.intCrd.push_back({NAN, NAN, NAN});
  return idx;
}

int main() {
  Array d;
  // Polymer chain A with offset/gapped/insertion-coded PDB residue numbers: 16, 18, 18A.
  const int a16 = addAtom(d, "A", 16, "", "CYS", "SG", "S", true, true, 0.0f);
  addAtom(d, "A", 18, "", "ALA", "CA", "C", true, true, 3.8f);
  const int a18a = addAtom(d, "A", 18, "A", "CYS", "SG", "S", true, true, 2.0f);

  // Multi-residue glycan/ligand chain B with non-1-based PDB residue numbers: 377, 378.
  const int b377 = addAtom(d, "B", 377, "", "NAG", "C1", "C", false, false, 10.0f);
  const int b378 = addAtom(d, "B", 378, "", "NAG", "O4", "O", false, false, 11.4f);

  // Inter-residue bonds: disulfide between A:16 (AF3 pos 1) and A:18A (AF3 pos 3),
  // and glycosidic bond between B:377 (AF3 pos 1) and B:378 (AF3 pos 2).
  d.bonds.push_back({a16, a18a});
  d.bondType.push_back(1);
  d.bonds.push_back({b377, b378});
  d.bondType.push_back(1);

  rfd4p::oracle::Spec spec;
  spec.key = "oracle";
  spec.name = "af3";
  const auto prep = rfd4p::oracle::prepare(d, spec, "bond_resids", 1, {});

  // 1. Validate emitted JSON parses cleanly through lf::jobFromJson (rejects out-of-range ligand resId 377/378).
  const auto job = lf::jobFromJson(prep.job);
  const auto expanded = lf::expandEntities(job.entities);
  assert(expanded.bonds.size() == 2);

  // 2. Verify exact 1-based chain-local residue indices in bondedAtomPairs.
  const lf::Json parsed = lf::parseJson(prep.job);
  const lf::Json* pairs = parsed.get("bondedAtomPairs");
  assert(pairs && pairs->isArray() && pairs->a.size() == 2);

  const auto& p0 = pairs->a[0].a;
  assert(p0[0].a[0].s == "A" && p0[0].a[1].n == 1 && p0[0].a[2].s == "SG");
  assert(p0[1].a[0].s == "A" && p0[1].a[1].n == 3 && p0[1].a[2].s == "SG");

  const auto& p1 = pairs->a[1].a;
  assert(p1[0].a[0].s == "B" && p1[0].a[1].n == 1 && p1[0].a[2].s == "C1");
  assert(p1[1].a[0].s == "B" && p1[1].a[1].n == 2 && p1[1].a[2].s == "O4");

  // 3. predictedTmScore returns 0.0 on empty index lists, and af2Summary refuses empty plddt /
  //    zero-length chains cleanly without crashing or OOB reads.
  assert(rfd4p::oracle::predictedTmScore({}, 0, {}, nullptr) == 0.0);
  {
    char dirTmpl[] = "/tmp/oracle_af2_zero_XXXXXX";
    char* dir = mkdtemp(dirTmpl);
    assert(dir != nullptr);
    const std::string base = std::string(dir) + "/job";
    {
      FILE* f = fopen((base + "_model_raw_confidences.json").c_str(), "wb");
      assert(f != nullptr);
      const char* js = "{\"plddt\":[],\"pae\":[],\"ptm\":0.0,\"iptm\":0.0}";
      assert(fwrite(js, 1, std::strlen(js), f) == std::strlen(js));
      fclose(f);
    }
    {
      FILE* f = fopen((base + "_model_pae_logits.f32").c_str(), "wb");
      assert(f != nullptr);
      fclose(f);
    }
    bool refused = false;
    try {
      (void)rfd4p::oracle::af2Summary(base, {"A"}, {0}, "af2");
    } catch (const std::runtime_error&) {
      refused = true;
    }
    assert(refused);
    std::remove((base + "_model_raw_confidences.json").c_str());
    std::remove((base + "_model_pae_logits.f32").c_str());
    std::remove((base + "_summary_confidences.json").c_str());
    rmdir(dir);
  }

  std::cout << "rfd4p oracle bondedAtomPairs 1-based residue index test passed\n";
  return 0;
}
