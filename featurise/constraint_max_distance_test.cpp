// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/constraint_max_distance_test.cpp -ldl -o /tmp/constraint_max_distance_test && /tmp/constraint_max_distance_test
//
// A constraint's maxDistance is written as float32 (boltz2's contactThreshold), so a bound past float32's largest - or
// not finite - became inf and restrained nothing, and was accepted (colabfold-jax #77, folding_input.py). It is refused
// now, in the job and in a constraint row; float32's largest itself is still a bound.
#include "af3_export.h"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace lf;

int main() try {
  char dir[] = "/tmp/constraint-max-distance-XXXXXX";
  if (!mkdtemp(dir)) throw std::runtime_error("cannot create temporary directory");
  struct Cleanup { std::string path; ~Cleanup() { std::filesystem::remove_all(path); } } cleanup{dir};
  const std::string job = std::string(dir) + "/job.json";
  auto run = [&](const std::string& distance) -> std::string {
    std::ofstream(job) << R"({"name":"c","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
                          R"({"protein":{"id":"A","sequence":"MKTAYIAKQR"}},{"protein":{"id":"B","sequence":"GSKELAAKLG"}}],)"
                          R"("constraints":[{"contact":{"token1":["A",3],"token2":["B",2],"maxDistance":)" << distance << "}}]}";
    try { exportAf3(Args({"--family=boltz2", "--no-weights", "--job=" + job})); return ""; }
    catch (const std::exception& e) { return e.what(); }
  };
  for (const char* bad : {"1e39", "1e308", "3.5e38", "-1", "0"}) {
    const std::string said = run(bad);
    if (said.find("maxDistance must be a finite positive number of Angstrom a float32 holds") == std::string::npos)
      throw std::runtime_error(std::string("maxDistance ") + bad + " was not refused: " + (said.empty() ? "accepted" : said));
  }
  for (const char* good : {"8", "3.4028234663852886e38"})
    if (const std::string said = run(good); !said.empty()) throw std::runtime_error(std::string("maxDistance ") + good + " refused: " + said);
  // the row form, `A3 - B2 @ <d>`
  assert(constraintDistance("A3 - B2 @ 8").has_value());
  assert(!constraintDistance("A3 - B2 @ 1e39").has_value());
  assert(!constraintDistance("A3 - B2 @ inf").has_value());
  assert(constraintDistanceOk(MAX_CONSTRAINT_DISTANCE) && !constraintDistanceOk(std::nextafter(MAX_CONSTRAINT_DISTANCE, 1e300)));
  std::cout << "constraint maxDistance: ok\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "FAIL: " << e.what() << "\n";
  return 1;
}
