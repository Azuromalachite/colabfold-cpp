// Offline regression for boundary, null-deref, div-by-zero, and overflow guards in rfd4p/src/oracle.h.
#include "../src/oracle.h"
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

static bool throwsRuntime(const std::function<void()>& fn) {
  try { fn(); return false; } catch (const std::runtime_error&) { return true; }
}
static bool throwsRuntimeContaining(const std::function<void()>& fn, const char* needle) {
  try { fn(); return false; } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
}

int main() {
  // 1. meanCorner32 with rows == 0 and stride > 0 must refuse instead of SIGFPE (8192 / 0).
  if (!throwsRuntime([] { (void)rfd4p::oracle::meanCorner32({}, 0, 64); })) {
    std::fprintf(stderr, "FAIL case1: meanCorner32({}, 0, 64) did not throw\n");
    return 1;
  }

  // 2. predictedTmScore with empty idx must return 0.0 instead of reading perAlignment[0] OOB.
  if (rfd4p::oracle::predictedTmScore({}, 0, {}, nullptr) != 0.0) {
    std::fprintf(stderr, "FAIL case2: predictedTmScore empty did not return 0.0\n");
    return 1;
  }

  // 3. chainOrderKey overflow & empty string must throw cleanly without signed long overflow UB.
  // 14 'A's overflows unpatched trailing `scale *= 26` on LP64, while 15 'A's genuinely exceeds LONG_MAX.
  if (rfd4p::oracle::chainOrderKey("AAAAAAAAAAAAAA") <= 0) {
    std::fprintf(stderr, "FAIL case3a: 14-char chainOrderKey unexpected non-positive result\n");
    return 1;
  }
  if (!throwsRuntime([] { (void)rfd4p::oracle::chainOrderKey(""); }) ||
      !throwsRuntime([] { (void)rfd4p::oracle::chainOrderKey("AAAAAAAAAAAAAAA"); })) {
    std::fprintf(stderr, "FAIL case3: chainOrderKey invalid/overflowing ID did not throw\n");
    return 1;
  }
  if (rfd4p::oracle::chainOrderKey("A") != 1 || rfd4p::oracle::chainOrderKey("AA") != 27) {
    std::fprintf(stderr, "FAIL case3b: valid chainOrderKey mismatch\n");
    return 1;
  }

  // 4. readAf2Pdb on truncated ATOM line must throw instead of OOB line[21] / substr(60, 6).
  {
    std::string p = "/tmp/oracle_safety_short_" + std::to_string(getpid()) + ".pdb";
    { std::ofstream f(p); f << "ATOM\n"; }
    bool ok = throwsRuntime([&] { (void)rfd4p::oracle::readAf2Pdb(p, {"A"}); });
    std::remove(p.c_str());
    if (!ok) {
      std::fprintf(stderr, "FAIL case4: truncated ATOM line did not throw\n");
      return 1;
    }
  }

  // 5. af2Summary on JSON missing plddt/pae/ptm must throw instead of null dereference SIGSEGV.
  {
    std::string base = "/tmp/oracle_safety_json_" + std::to_string(getpid());
    std::string rawp = base + "_model_raw_confidences.json";
    { std::ofstream f(rawp); f << "{}"; }
    bool ok = throwsRuntime([&] { (void)rfd4p::oracle::af2Summary(base, {"A"}, {1}, "model_1_ptm"); });
    std::remove(rawp.c_str());
    if (!ok) {
      std::fprintf(stderr, "FAIL case5: missing keys in raw confidences did not throw\n");
      return 1;
    }
  }

  // 6. readRefold on ragged _atom_site loop must refuse instead of OOB column reads.
  {
    std::string p = "/tmp/oracle_safety_ragged_" + std::to_string(getpid()) + ".cif";
    {
      std::ofstream f(p);
      f << "data_ragged\nloop_\n"
        << "_atom_site.label_asym_id\n_atom_site.label_comp_id\n_atom_site.label_atom_id\n"
        << "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n"
        << "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
        << "A ALA CA 1 1 0.0 0.0 0.0 10.0\n"
        << "A ALA\n";
    }
    bool ok = throwsRuntime([&] { (void)rfd4p::oracle::readRefold(p); });
    std::remove(p.c_str());
    if (!ok) {
      std::fprintf(stderr, "FAIL case6: ragged _atom_site did not throw\n");
      return 1;
    }
  }

  // 7. extractConfidenceMetrics with undersized pair matrices or chain vectors must refuse instead of OOB.
  {
    rfd4p::oracle::Summary s;
    s.chains = {"A", "B"};
    s.chainPlddt = {0.9, 0.8};
    s.chainPae = {1.0, 2.0};
    s.pairPaeMin = {{1.0}};  // 1x1 matrix for 2 chains
    const std::map<std::string, std::string> toIid = {{"A", "A_1"}, {"B", "B_1"}};
    if (!throwsRuntime([&] { (void)rfd4p::oracle::extractConfidenceMetrics(s, toIid, "A_1"); })) {
      std::fprintf(stderr, "FAIL case7a: undersized pairPaeMin did not throw\n");
      return 1;
    }
    s.pairPaeMin.clear();
    s.chainPlddt = {0.9};  // shorter than 2 chains (must throw even when coi == "A_1" at index 0)
    if (!throwsRuntime([&] { (void)rfd4p::oracle::extractConfidenceMetrics(s, toIid, "A_1"); })) {
      std::fprintf(stderr, "FAIL case7b: short chainPlddt did not throw\n");
      return 1;
    }
  }

  // 8. predictedTmScore with OOB idx, undersized logits, or mismatched asym must refuse instead of OOB read.
  {
    const std::vector<float> logits(64, 0.f);
    if (!throwsRuntime([&] { (void)rfd4p::oracle::predictedTmScore(logits, 1, {5}, nullptr); })) {
      std::fprintf(stderr, "FAIL case8a: predictedTmScore OOB idx did not throw\n");
      return 1;
    }
    if (!throwsRuntime([&] { (void)rfd4p::oracle::predictedTmScore(logits, 2, {0}, nullptr); })) {
      std::fprintf(stderr, "FAIL case8b: predictedTmScore short logits did not throw\n");
      return 1;
    }
    const std::vector<int> shortAsym = {0};
    if (!throwsRuntime([&] { (void)rfd4p::oracle::predictedTmScore(logits, 1, {0, 0}, &shortAsym); })) {
      std::fprintf(stderr, "FAIL case8c: predictedTmScore mismatched asym did not throw\n");
      return 1;
    }
  }

  // 9. af2Summary fallback DOM parser must reject non-numeric plddt / pae / iptm entries
  //    (with a valid logits file present so unpatched code would not fail on missing logits first).
  {
    std::string base = "/tmp/oracle_safety_badnum_" + std::to_string(getpid());
    std::string rawp = base + "_model_raw_confidences.json";
    std::string logp = base + "_model_pae_logits.f32";
    {
      std::ofstream f(logp, std::ios::binary);
      const std::vector<float> z(64, 0.f);
      f.write(reinterpret_cast<const char*>(z.data()), (std::streamsize)(z.size() * sizeof(float)));
    }
    for (const char* payload : {
             "{\"plddt\":[\"bad\"],\"pae\":[0.0],\"ptm\":0.5}",
             "{\"plddt\":[90.0],\"pae\":[\"bad\"],\"ptm\":0.5}",
             "{\"plddt\":[90.0],\"pae\":[0.0],\"ptm\":0.5,\"iptm\":\"bad\"}"}) {
      { std::ofstream f(rawp); f << payload; }
      bool ok = throwsRuntimeContaining([&] { (void)rfd4p::oracle::af2Summary(base, {"A"}, {1}, "model_1_ptm"); },
                                        "non-numeric");
      std::remove(rawp.c_str());
      if (!ok) {
        std::remove(logp.c_str());
        std::fprintf(stderr, "FAIL case9: non-numeric AF2 raw confidence payload not rejected by type guard: %s\n", payload);
        return 1;
      }
    }
    std::remove(logp.c_str());
  }

  // 10. af3Summary DOM fallback must reject non-string chain ids, non-numeric pae, and non-numeric summary scalars.
  {
    std::string confp = "/tmp/oracle_safety_af3_conf_" + std::to_string(getpid()) + ".json";
    std::string sump = "/tmp/oracle_safety_af3_sum_" + std::to_string(getpid()) + ".json";
    { std::ofstream f(sump); f << "{\"ptm\":0.5}"; }
    { std::ofstream f(confp); f << "{\"atom_plddts\":[90.0],\"atom_chain_ids\":[\"A\"],\"token_chain_ids\":[\"A\"],\"pae\":[[\"bad\"]]}"; }
    bool ok1 = throwsRuntimeContaining([&] { (void)rfd4p::oracle::af3Summary(sump, confp, {}); }, "non-numeric");
    { std::ofstream f(confp); f << "{\"atom_plddts\":[90.0],\"atom_chain_ids\":[123],\"token_chain_ids\":[\"A\"],\"pae\":[[0.0]]}"; }
    bool ok2 = throwsRuntimeContaining([&] { (void)rfd4p::oracle::af3Summary(sump, confp, {}); }, "non-string");
    { std::ofstream f(confp); f << "{\"atom_plddts\":[90.0],\"atom_chain_ids\":[\"A\"],\"token_chain_ids\":[\"A\"],\"pae\":[[0.0]]}"; }
    { std::ofstream f(sump); f << "{\"ptm\":\"bad\"}"; }
    bool ok3 = throwsRuntimeContaining([&] { (void)rfd4p::oracle::af3Summary(sump, confp, {}); }, "non-numeric");
    std::remove(confp.c_str());
    std::remove(sump.c_str());
    if (!ok1 || !ok2 || !ok3) {
      std::fprintf(stderr, "FAIL case10: af3Summary non-numeric/non-string guard failed (%d %d %d)\n", ok1, ok2, ok3);
      return 1;
    }
  }

  std::printf("PASS oracle_safety_test\n");
  return 0;
}
