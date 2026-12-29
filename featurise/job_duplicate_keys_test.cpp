// The job must be validated before the JSON decoder loses duplicate keys.
#include "job.h"
#include <stdexcept>
#include <string>

static void reject(const std::string& text, const std::string& key) {
  try {
    (void)lf::jobFromJson(text);
  } catch (const lf::Refusal& e) {
    if (std::string(e.what()).find("Duplicate JSON key: " + key) != std::string::npos) return;
    throw;
  }
  throw std::runtime_error("accepted duplicate key " + key);
}

int main() {
  reject(R"({"name":"x","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"MAAA","sequence":"MKK"}}]})",
         "sequence");
  reject(R"({"name":"x","modelSeeds":[1],"sequences":[],"sequences":[{"protein":{"id":"A","sequence":"MKK"}}]})",
         "sequences");
  reject(R"({"name":"x","n\u0061me":"x"})", "name");
  const std::string input =
      R"({"dialect":"alphafold3","version":2,"name":"x","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"MAAA"}},)"
      R"({"protein":{"id":"B","sequence":"MKK"}}]})";
  (void)lf::jobFromJson(input);

  // Generic documents retain the JSON.parse semantics used outside the job path.
  const auto doc = lf::parseJson(R"({"x":"a","x":"b"})");
  if (!doc.get("x") || doc.get("x")->s != "b") throw std::runtime_error("generic JSON semantics changed");
}
