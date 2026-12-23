// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/boltz_template_offsets_test.cpp -ldl -o /tmp/boltz_template_offsets_test
// Every expectation is stock Boltz 2.2.1's own: get_local_alignments (Biopython 1.84) for the starts, and
// process_template_features's offset walk for the map. colabfold-js test/boltz-template-offsets.test.js is the twin.
#include "templates.h"
#include <cassert>
#include <iostream>

using namespace lf;
using Pairs = std::vector<std::pair<int, int>>;

static Pairs sorted(Pairs p) { std::sort(p.begin(), p.end()); return p; }
static Pairs range(int from, int to, int offset = 0) {
  Pairs out;
  for (int k = from; k < to; ++k) out.push_back({k, k + offset});
  return out;
}
static std::string lcg(int n, long long seed) {
  const std::string aa = "ACDEFGHIKLMNPQRSTVWY";
  long long x = seed;
  std::string out;
  for (int k = 0; k < n; ++k) { x = (x * 1103515245 + 12345) % (1LL << 31); out += aa[(x >> 16) % 20]; }
  return out;
}

int main() {
  assert((boltzLocalStarts("WWW", "WA") == Pairs{{0, 0}, {1, 0}, {2, 0}}));
  assert((boltzLocalStarts("AACDEFW", "VACDEFL") == Pairs{{1, 1}}));
  assert((boltzLocalStarts("AC", "ACAC") == Pairs{{0, 0}, {0, 2}}));
  assert((boltzLocalStarts("MKXXLV", "MKSELV") == Pairs{{0, 0}}));
  assert(boltzLocalStarts("A", "W").empty());

  assert(sorted(boltzOffsetMap("AACDEFW", "VACDEFL")) == range(0, 7));
  assert(sorted(boltzOffsetMap("ACDEF", "CDE")) == range(1, 4, -1));
  assert(sorted(boltzOffsetMap("CDE", "ACDEF")) == range(0, 3, 1));
  assert((sorted(boltzOffsetMap("AC", "ACAC")) == Pairs{{0, 2}, {1, 3}}));
  assert((sorted(boltzOffsetMap("WWW", "WA")) == Pairs{{0, 0}, {1, 0}, {2, 0}}));
  assert(boltzOffsetMap("A", "W").empty());

  // a -1000 gap where two 260-residue blocks pay for it; only its start's offset is read
  const std::string a = lcg(260, 1), b = lcg(260, 2);
  assert((boltzLocalStarts(a + b, a + "G" + b) == Pairs{{0, 0}}));
  assert(sorted(boltzOffsetMap(a + b, a + "G" + b)) == range(0, 520));

  // gemmi 0.6.5's own match strings: an unresolved residue between two that are not bonded, and one where they are
  auto residue = [](const std::string& name, double x) {
    TemplateResidue r; r.resName = name;
    r.atoms = {{"N", {x, 0, 0}}, {"CA", {x + 1.46, 0, 0}}, {"C", {x + 2.5, 0, 0}}};
    return r;
  };
  auto chainOf = [&](const std::vector<std::string>& names, int gapAt, double step) {
    std::vector<TemplateResidue> out;
    for (int k = 0; k < (int)names.size(); ++k) out.push_back(residue(names[k], k * 3.83 + (k >= gapAt ? step : 0)));
    return out;
  };
  assert(gemmiMatchString({"ALA", "GLY", "SER", "THR", "VAL"}, chainOf({"ALA", "GLY", "THR", "VAL"}, 2, 4)) == "|| ||");
  assert(gemmiMatchString({"MET", "ALA", "GLY"}, chainOf({"ALA", "GLY"}, 9, 0)) == " ||");
  assert(gemmiMatchString({"ALA", "GLY"}, chainOf({"ALA", "TRP"}, 9, 0)) == "|.");

  bool refused = false;
  try { boltzLocalStarts("AC1", "AC"); } catch (const std::runtime_error& e) {
    refused = std::string(e.what()).find("outside Boltz-2's BLASTP alphabet") != std::string::npos;
  }
  assert(refused);

  // boltz2's policy alone, and a hit with nothing aligned dropped
  assert(familyFor("boltz2").templateBoltzOffsets && !familyFor("alphafold3").templateBoltzOffsets);
  std::string text;
  int serial = 1;
  for (int r = 0; r < 3; ++r)
    for (int s = 0; s < 5; ++s) {
      const char* names[5] = {"N   ", "CA  ", "C   ", "O   ", "CB  "};
      char line[100];
      std::snprintf(line, sizeof line, "ATOM  %5d %s ALA A%4d    %8.3f%8.3f%8.3f  1.00 90.00\n", serial++, names[s], r + 1, r * 3.8 + s * 0.1, 0.0, 0.0);
      text += line;
    }
  text += "END\n";
  BuildOptions o;
  std::string chain = "A";
  // (Boltz-2 reads a template through its SEQRES, and its parse_polymer fails on a PDB without one)
  o.text = text; o.chain = &chain; o.query = "AAA"; o.tokens = 3; o.policy.boltzOffsets = true;
  bool noSequence = false;
  try { buildTemplate(o); } catch (const std::runtime_error& e) { noSequence = std::string(e.what()).find("lists no sequence") != std::string::npos; }
  assert(noSequence);
  std::string seqres = "SEQRES   1 A    3  ALA ALA ALA";
  seqres.resize(80, ' ');
  o.text = seqres + "\n" + text; o.query = "WWW";
  Built none = buildTemplate(o);
  assert(none.dropped && none.dropReason == "no local alignment to its query chain");
  o.query = "WAAA"; o.tokens = 4;
  Built built = buildTemplate(o);
  assert(!built.dropped && (built.slot.aatype == std::vector<int>{GAP_AATYPE, 0, 0, 0}));
  std::cout << "Boltz-2 template offsets passed\n";
}
