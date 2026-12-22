// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/opendde_v2_restype_test.cpp -ldl -lz -o /tmp/opendde_v2_restype_test
// Regression: opendde_v2 must keep typedQueryRow and ccdLigandRestype enabled
// (matching Stock OpenDDE 2.0.0, opendde v1, and colabfold-jax), rather than gating them off
// via !D.unknownMasked in af3_export.h.
#include "af3_export.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <string>
#include <vector>
using namespace lf;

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

int main(int argc, char** argv) {
  const char* tmp = getenv("TMPDIR");
  std::string pattern = std::string(tmp && *tmp ? tmp : "/tmp") + "/opendde-v2-restype-XXXXXX";
  std::vector<char> path(pattern.begin(), pattern.end()); path.push_back(0);
  int fd = mkstemp(path.data()); assert(fd >= 0); close(fd);
  std::ofstream(path.data()) << R"({
    "name": "probe_pca_gdp_msa",
    "dialect": "alphafold3",
    "version": 2,
    "modelSeeds": [1],
    "sequences": [
      {
        "protein": {
          "id": "A",
          "sequence": "AEAG",
          "modifications": [{"ptmType": "PCA", "ptmPosition": 2}],
          "unpairedMsa": ">q\nAEAG\n>h1\nAQAG\n",
          "pairedMsa": "",
          "templates": []
        }
      },
      {"ligand": {"id": "B", "ccdCodes": ["ALA"]}},
      {"ligand": {"id": "C", "ccdCodes": ["GDP"]}}
    ]
  })";

  std::string ccd;
  if (argc > 1) ccd = argv[1];
  else if (const char* env = std::getenv("LOCALFOLD_TEST_CCD")) ccd = env;
  else if (const char* env = std::getenv("LOCALFOLD_CCD")) ccd = env;

  std::vector<std::string> args_v1{"unused", "--job=" + std::string(path.data()), "--no-weights", "--family=opendde"};
  std::vector<std::string> args_v2{"unused", "--job=" + std::string(path.data()), "--no-weights", "--family=opendde_v2"};
  if (!ccd.empty()) {
    args_v1.push_back("--ccd=" + ccd);
    args_v2.push_back("--ccd=" + ccd);
  }
  auto out_v1 = exportAf3(Args(args_v1));
  auto out_v2 = exportAf3(Args(args_v2));
  unlink(path.data());

  const int r_v1 = out_v1.tokens;
  const int r_v2 = out_v2.tokens;
  const int s_v1 = std::stoi(field(out_v1.entries, "sbatch.tokens").value);
  const int s_v2 = std::stoi(field(out_v2.entries, "sbatch.tokens").value);
  auto aa_v1 = values<int>(out_v1.entries, "batch.aatype");
  auto aa_v2 = values<int>(out_v2.entries, "batch.aatype");
  auto msa_v1 = values<int32_t>(out_v1.entries, "batch.msaPacked");
  auto msa_v2 = values<int32_t>(out_v2.entries, "batch.msaPacked");

  std::cout << "v1 R=" << r_v1 << " S=" << s_v1 << " | v2 R=" << r_v2 << " S=" << s_v2
            << " | free_ALA_aa=" << aa_v2[11] << " GDP_aa=" << aa_v2[12]
            << " PCA_msa_q0=" << (msa_v2[1] & 0xFF) << std::endl;

  // Free ALA is 1 token (aa=0), GDP atoms get RNA G restype (aa=23), PCA query MSA row is typed 'E' (6, not CCD parent 'Q'=5).
  assert(r_v2 == 40 && r_v2 == r_v1);
  assert(s_v2 == 43 && s_v2 == s_v1);
  assert(aa_v2 == aa_v1);
  assert(msa_v2 == msa_v1);
  assert(aa_v2[11] == 0);                   // free ALA ligand: ALA (0)
  for (int t = 12; t < 40; ++t) assert(aa_v2[t] == 23);  // GDP (28 heavy atoms): G (23)
  assert((msa_v2[1] & 0xFF) == 6);          // PCA position 2 query MSA row: typed 'E' (6), not CCD parent 'Q' (5)
  std::cout << "PASS opendde_v2_restype_test" << std::endl;
  return 0;
}
