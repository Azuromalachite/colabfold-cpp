// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/esmfold2_msa_job_test.cpp -ldl -o /tmp/esmfold2_msa_job_test && /tmp/esmfold2_msa_job_test
#include "esmfold2_export.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <cstdlib>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
using namespace lf;

// a temporary file under $TMPDIR (else /tmp), made by mkstemp
static std::string tempFile(const std::string& stem) {
  const char* dir = std::getenv("TMPDIR");
  std::string tmpl = std::string(dir && *dir ? dir : "/tmp") + "/" + stem + "-XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back(0);
  int fd = mkstemp(buf.data()); assert(fd >= 0); close(fd);
  return std::string(buf.data());
}

const Entries::E& field(const Entries& entries, const std::string& name) {
  for (const auto& entry : entries.list) if (entry.name == name) return entry;
  throw std::runtime_error("missing " + name);
}
template<class T> std::vector<T> values(const Entries& entries, const std::string& name) {
  const auto& entry = field(entries, name);
  std::vector<T> out(entry.size());
  if (!out.empty()) std::memcpy(out.data(), entry.data(), out.size() * sizeof(T));
  return out;
}

int main() {
  const std::string path = tempFile("esmfold2-msa");

  // 1. Inline unpairedMsa with gap and insertion must be consumed without --a3m.
  {
    std::ofstream(path) << R"({"name":"ef2-msa","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
                        << R"({"protein":{"id":"A","sequence":"AG","unpairedMsa":">query\nAG\n>hit\nAaa-\n","pairedMsa":"","templates":[]}}]})";
    auto out = exportEsmfold2(Args({"unused-output", "--job=" + path}));
    assert(field(out.entries, "meta/msa_depth").value == "2");
    const auto rows = values<int>(out.entries, "msa/rows");
    // ESM protein codes: GAP=1, A=2, G=9.
    assert((rows == std::vector<int>{2, 9, 2, 1}));
    const auto profile = values<float>(out.entries, "profile");
    assert(std::fabs(profile[0 * 33 + 2] - 1.0f) < 1e-6f);
    assert(std::fabs(profile[1 * 33 + 9] - 0.5f) < 1e-6f);
    assert(std::fabs(profile[1 * 33 + 1] - 0.5f) < 1e-6f);
    const auto delMean = values<float>(out.entries, "deletion_mean");
    const float expectedDel = (float)((M_PI / 2.0) * std::atan(2.0 / 3.0) / 2.0);
    assert(std::fabs(delMean[0]) < 1e-6f);
    assert(std::fabs(delMean[1] - expectedDel) < 1e-5f);
  }

  // 2. Inline pairedMsa + unpairedMsa must deduplicate the shared query row.
  {
    std::ofstream(path) << R"({"name":"ef2-paired","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
                        << R"({"protein":{"id":"A","sequence":"AG","pairedMsa":">query\nAG\n>p1\nSG\n","unpairedMsa":">query\nAG\n>u1\nA-\n","templates":[]}}]})";
    auto out = exportEsmfold2(Args({"unused-output", "--job=" + path}));
    assert(field(out.entries, "meta/msa_depth").value == "3");
    const auto rows = values<int>(out.entries, "msa/rows");
    // S = 17, A = 2, G = 9, GAP = 1.
    assert((rows == std::vector<int>{2, 9, 17, 9, 2, 1}));
  }

  // 3. Non-protein inline RNA MSA must still be refused.
  {
    std::ofstream(path) << R"({"name":"ef2-rna-msa","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
                        << R"({"rna":{"id":"R","sequence":"AC","unpairedMsa":">query\nAC\n>hit\nAU\n"}}]})";
    bool refused = false;
    try {
      exportEsmfold2(Args({"unused-output", "--job=" + path}));
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find("RNA") != std::string::npos
             || std::string(e.what()).find("rna") != std::string::npos;
    }
    assert(refused);
  }

  // 4. The experimental tier (esmfold2_lm600m / _lm300m) reads no alignment: one is refused, whichever way it comes,
  //    and nothing else is - an empty inline alignment, another checkpoint, a float32 export (which names none).
  {
    const std::string root = tempFile("esmfold2-weights");
    std::remove(root.c_str());
    const std::string lm = root + "-lm", fast = root + "-fast", f32 = root + "-f32", a3m = root + ".a3m";
    for (const auto& d : {lm, fast, f32}) assert(mkdir(d.c_str(), 0700) == 0);
    std::ofstream(lm + "/esmfold2_lm600m.int8.bin.zst") << "";
    std::ofstream(fast + "/esmfold2_fast.int8.bin.zst") << "";
    std::ofstream(f32 + "/model.idx") << "";
    std::ofstream(a3m) << ">query\nAG\n>hit\nSG\n";
    const std::string withMsa = R"({"name":"ef2-lm","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
                                R"({"protein":{"id":"A","sequence":"AG","unpairedMsa":">query\nAG\n>hit\nSG\n","pairedMsa":""}}]})";
    const std::string emptyMsa = R"({"name":"ef2-lm","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
                                 R"({"protein":{"id":"A","sequence":"AG","unpairedMsa":"","pairedMsa":""}}]})";
    auto attempt = [&](const std::string& job, std::vector<std::string> extra) -> std::string {
      std::ofstream(path) << job;
      std::vector<std::string> a = {"unused-output", "--job=" + path};
      for (auto& e : extra) a.push_back(e);
      try { exportEsmfold2(Args(a)); return ""; } catch (const std::runtime_error& e) { return e.what(); }
    };
    const std::string refusal = "esmfold2_lm600m folds from the sequence alone (it reads no alignment)";
    assert(attempt(withMsa, {"--weights=" + lm}) == refusal);
    assert(attempt(emptyMsa, {"--weights=" + lm, "--a3m=" + a3m}) == refusal);
    assert(attempt(emptyMsa, {"--weights=" + lm}).empty());
    assert(attempt(withMsa, {"--weights=" + fast}).empty());
    assert(attempt(withMsa, {"--weights=" + f32}).empty());
    assert(attempt(withMsa, {}).empty());
    std::remove((lm + "/esmfold2_lm600m.int8.bin.zst").c_str()); std::remove((fast + "/esmfold2_fast.int8.bin.zst").c_str());
    std::remove((f32 + "/model.idx").c_str()); std::remove(a3m.c_str());
    for (const auto& d : {lm, fast, f32}) rmdir(d.c_str());
  }

  std::remove(path.c_str());
  std::cout << "ESMFold2 inline job MSA tests passed\n";
}
