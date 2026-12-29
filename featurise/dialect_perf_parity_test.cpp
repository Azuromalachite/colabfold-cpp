// Standalone parity, edge-case, and paired ABBA benchmark test for featurise/dialect.h
// (dialectRowIndex O(1) lookup, RowKeyIndex in familyFlagsOf, zero-copy list/number
// parsing, O(1) length-switched featuriserOnlyKey, reserved dialectWalk).
// Compatible with both unmodified HEAD and optimized dialect.h.
//
// Compile & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Ifeaturise featurise/dialect_perf_parity_test.cpp -o /tmp/t && /tmp/t
//   clang++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Ifeaturise featurise/dialect_perf_parity_test.cpp -o /tmp/t_asan && /tmp/t_asan
#include "tables.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

static void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

static void mixInt(uint64_t& h, int v) { fnvMix(h, &v, sizeof(v)); }
static void mixBool(uint64_t& h, bool v) { int b = v ? 1 : 0; mixInt(h, b); }
static void mixStr(uint64_t& h, const std::string& s) {
  const size_t n = s.size();
  fnvMix(h, &n, sizeof(n));
  fnvMix(h, s.data(), n);
}

static void mixFamilyFlags(uint64_t& h, const lf::FamilyFlags& f) {
  mixStr(h, f.name);
  mixStr(h, f.base);
  mixBool(h, f.symmetriseBonds);
  mixBool(h, f.centreRefConformers);
  mixBool(h, f.paddedAtomKeys);
  mixBool(h, f.qblockAtomKeys);
  mixInt(h, f.dropTerminalAtoms);
  mixInt(h, f.dedupeSelfMsa);
  mixBool(h, f.atomizedElementNames);
  mixInt(h, f.atomizedUnknownRestype);
  mixBool(h, f.atomizedUnknownMsa);
  mixInt(h, f.atomizedBackboneBonds);
  mixBool(h, f.modifiedAsOneToken);
  mixBool(h, f.chaiMsaFeatures);
  mixInt(h, f.entityKey);
  mixInt(h, f.fusedDistogramBins);
  mixInt(h, f.fusedRestypes);
  mixBool(h, f.boltz2TemplateFeatures);
  mixBool(h, f.rosettafold3TemplateFeatures);
  mixBool(h, f.templateFeatureMeanOnePass);
  mixInt(h, f.emptyTemplateAatype);
  mixBool(h, f.templateVisibilityByCoverage);
  mixBool(h, f.chaiTemplates);
  mixBool(h, f.templateStackOuterResidual);
  mixBool(h, f.chaiTokenEmbedding);
  mixBool(h, f.structuralTokens);
  mixBool(h, f.chiralCentres);
  mixInt(h, f.emptyColumnsState);
  mixInt(h, (int)f.emptyColumns.size());
  for (int x : f.emptyColumns) mixInt(h, x);
  mixBool(h, f.rawLastConformer);
  mixInt(h, f.declaredPolymerBonds);
  mixBool(h, f.templateGapWhereNoAtoms);
  mixInt(h, f.ccdUnknownResidue);
  mixInt(h, f.mainMsaCap);
  mixBool(h, f.mainMsaKeepRepeats);
  mixBool(h, f.declaredBondFeature);
  mixBool(h, f.chaiConformers);
  mixBool(h, f.nativeNonproteinMsa);
  mixInt(h, f.translateConformers);
  mixBool(h, f.declaredBondLeavingAtoms);
  mixBool(h, f.keepLigandLeavingAtoms);
  mixBool(h, f.dnaGapMsa);
  mixBool(h, f.modifiedLeavingAtEnds);
  mixBool(h, f.modifiedNucleotideKeepsOp3);
  mixBool(h, f.modifiedProteinLetter);
  mixBool(h, f.unresolvedLeavingAtoms);
  mixInt(h, f.mseResidue);
  mixBool(h, f.ligandResidueRestype);
  mixBool(h, f.ligandMsaUnk);
  mixBool(h, f.proteinOnlyMsa);
  mixBool(h, f.zeroDeletions);
  mixBool(h, f.profileOverAllRows);
  mixBool(h, f.protenixUnpairedMsa);
  mixBool(h, f.atomizeLigandBonded);
  mixBool(h, f.declaredBondCharge);
  mixBool(h, f.rf3ProfileMsa);
  mixBool(h, f.if2ProfileMsa);
  mixInt(h, f.templateModified);
  mixBool(h, f.templateAltlocFirst);
  mixBool(h, f.templateBoltzOffsets);
  mixStr(h, f.constraintFamily);
  mixBool(h, f.protenixConformers);
  mixBool(h, f.boltz2ConformerSets);
  mixBool(h, f.helixfold3Conformers);
  mixBool(h, f.dedupeUnpairedMsa);
  mixBool(h, f.hf3Features);
  mixBool(h, f.hf3TemplateFeatures);
  mixBool(h, f.hf3EmptyTemplates);
  mixBool(h, f.intellifold2Conformers);
  mixBool(h, f.canonicalSmilesNames);
  mixBool(h, f.emptyTemplateGapAll);
  mixBool(h, f.unknownMasked);
  mixBool(h, f.msaFree);
  mixBool(h, f.ccdIdealConformers);
  mixBool(h, f.nucleicUnknownRepC1);
  mixBool(h, f.noTemplateEmbedder);
  mixBool(h, f.templateResolvedOnly);
  mixBool(h, f.templateUncoveredChainGap);
  mixBool(h, f.protenixTemplateSlots);
  mixBool(h, f.rdkitCcdBonds);
  mixBool(h, f.ccdRestype);
  mixBool(h, f.targetDnClass);
  mixBool(h, f.protenixDnClass);
  mixStr(h, f.familyMsa);
  mixBool(h, lf::guidanceFamily(f));
}

static double medianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  using namespace lf;
  bool verify = true;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) { bench = true; verify = true; }
    else if (std::strcmp(argv[i], "--bench-only") == 0) { bench = true; verify = false; }
  }

  const auto& rows = dialectRows();
  const auto& aliases = familyAliases();
  const auto& allKeys = dialectKeys();

  std::vector<std::string> lookupNames;
  for (const auto& r : rows) lookupNames.push_back(r.name);
  for (const auto& [al, _] : aliases) lookupNames.push_back(al);

  std::vector<std::string> keyNames;
  for (const auto& dk : allKeys) keyNames.emplace_back(dk.key);
  keyNames.emplace_back("notAKey123");
  keyNames.emplace_back("ccdRestypX");
  keyNames.emplace_back("templateUncoveredChainGaX");
  keyNames.emplace_back("");

  if (verify) {
    uint64_t hRows = 14695981039346656037ULL;
    uint64_t hFlags = 14695981039346656037ULL;
    uint64_t hWalk = 14695981039346656037ULL;
    uint64_t hOnly = 14695981039346656037ULL;

    for (const auto& r : rows) {
      mixStr(hRows, r.name);
      mixStr(hRows, r.base);
      mixInt(hRows, (int)r.values.size());
      for (const auto& [k, v] : r.values) {
        mixStr(hRows, k);
        mixStr(hRows, v);
        check(r.value(k) == v, "DialectRow::value mismatch");
      }
      mixFamilyFlags(hFlags, familyFlagsOf(r));
      const auto walk = dialectWalk(r);
      mixInt(hWalk, (int)walk.size());
      for (const auto& [k, v] : walk) { mixStr(hWalk, k); mixStr(hWalk, v); }
    }

    for (const auto& nm : lookupNames) {
      const auto& r = dialectRow(nm);
      const auto& f = familyFor(nm);
      check(r.name == f.name, "dialectRow/familyFor name match");
      mixStr(hRows, r.name);
      mixStr(hRows, familyBase(nm));
      mixFamilyFlags(hFlags, f);
    }

    for (const auto& kn : keyNames) {
      mixBool(hOnly, featuriserOnlyKey(kn));
    }

    // Verify all 22 featuriser-only keys explicitly
    const char* const only22[] = {
      "protenixConformers", "boltz2ConformerSets", "intellifold2Conformers",
      "canonicalSmilesNames", "emptyTemplateGapAll", "unknownMasked", "ccdIdealConformers",
      "protenixDnClass", "ligandResidueRestype", "templateBoltzOffsets",
      "mainMsaKeepRepeats", "helixfold3Conformers", "hf3EmptyTemplates", "hf3Features",
      "dedupeUnpairedMsa", "hf3TemplateFeatures", "nucleicUnknownRepC1",
      "templateResolvedOnly", "templateUncoveredChainGap",
      "protenixTemplateSlots", "rdkitCcdBonds", "ccdRestype"
    };
    for (const char* k : only22) check(featuriserOnlyKey(k), "featuriserOnlyKey true check");
    check(!featuriserOnlyKey("symmetriseBonds"), "featuriserOnlyKey false check");

    // Verify unknown model exception
    bool threw = false;
    try { (void)dialectRow("no_such_model_xyz"); } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("no AF3 dialect for model \"no_such_model_xyz\"; known: ") == 0;
    }
    check(threw, "unknown dialectRow throws expected message");

    std::string errMsg;
    try { (void)familyFor("no_such_model_xyz"); } catch (const std::runtime_error& e) { errMsg = e.what(); }
    check(errMsg.find("no AF3 dialect for model \"no_such_model_xyz\"; known: ") == 0,
          "unknown familyFor throws expected message");

    // Synthetic list & error checks in familyFlagsOf
    {
      DialectRow bad = rows[0];
      for (auto& kv : bad.values) if (kv.first == "symmetriseBonds") kv.second = "maybe";
      bool badThrew = false;
      try { (void)familyFlagsOf(bad); } catch (const std::runtime_error& e) {
        badThrew = std::string(e.what()).find("is maybe, which the featuriser does not read") != std::string::npos;
      }
      check(badThrew, "invalid flag refuses cleanly");
    }

    // Synthetic duplicate key check (first value wins)
    {
      DialectRow dup = rows[0];
      const bool orig = familyFlagsOf(rows[0]).symmetriseBonds;
      dup.values.push_back({"symmetriseBonds", orig ? "false" : "true"});
      check(familyFlagsOf(dup).symmetriseBonds == orig, "first duplicate key must win");
    }

    std::printf("DIGESTS rows=%016llx flags=%016llx walk=%016llx only=%016llx\n",
                (unsigned long long)hRows, (unsigned long long)hFlags,
                (unsigned long long)hWalk, (unsigned long long)hOnly);
  }

  if (bench) {
    const int kSamples = 7;
    volatile size_t sink = 0;
    auto runBench = [&](const char* name, int iters, auto&& fn) {
      fn();
      std::vector<double> times;
      times.reserve(kSamples);
      for (int s = 0; s < kSamples; ++s) {
        const auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) fn();
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      }
      const double med = medianMs(times);
      std::printf("BENCH %-22s median_ms=%.4f  min_ms=%.4f\n", name, med, times.front());
    };

    runBench("dialectRow", 20000, [&] {
      size_t acc = 0;
      for (const auto& nm : lookupNames) acc += dialectRow(nm).values.size();
      sink += acc;
    });
    runBench("familyFor", 20000, [&] {
      size_t acc = 0;
      for (const auto& nm : lookupNames) acc += (size_t)familyFor(nm).entityKey;
      sink += acc;
    });
    runBench("familyFlagsOf", 200, [&] {
      size_t acc = 0;
      for (const auto& r : rows) acc += (size_t)familyFlagsOf(r).symmetriseBonds;
      sink += acc;
    });
    runBench("dialectWalk", 2000, [&] {
      size_t acc = 0;
      for (const auto& r : rows) acc += dialectWalk(r).size();
      sink += acc;
    });
    runBench("featuriserOnlyKey", 5000, [&] {
      size_t acc = 0;
      for (const auto& kn : keyNames) acc += (size_t)featuriserOnlyKey(kn);
      sink += acc;
    });
    (void)sink;
  }

  return 0;
}
