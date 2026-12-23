// Offline CLI regression. Build featurise.cpp as /tmp/featurise, then:
// c++ -std=c++17 -O2 -pthread featurise/bioemu2_wrapped_a3m_test.cpp -ldl -o /tmp/wrapped && /tmp/wrapped /tmp/featurise
#include "input_files.h"
#include <cstdlib>
#include <iostream>
#include <sys/wait.h>

namespace fs = std::filesystem;
using lf::search::shellQuote;

static std::string protein(const std::string& id, const std::string& seq, const std::string& hit,
                           const std::string& paired = "") {
  auto msa = [&](const std::string& row) {
    return lf::input::dump(lf::input::value(row.empty() ? "" : ">q\n" + seq + "\n>h\n" + row + "\n"));
  };
  return "{\"protein\":{\"id\":\"" + id + "\",\"sequence\":\"" + seq + "\",\"unpairedMsa\":" + msa(hit)
       + ",\"pairedMsa\":" + msa(paired) + ",\"templates\":[]}}";
}

int main(int argc, char** argv) {
  if (argc != 2) { std::cerr << "Usage: bioemu2_wrapped_a3m_test /path/to/featurise\n"; return 2; }
  std::string pattern = (fs::temp_directory_path() / "bioemu2_wrapped_XXXXXX").string();
  if (!mkdtemp(pattern.data())) { std::cerr << "Cannot create test directory\n"; return 1; }
  const fs::path dir = pattern;
  int failures = 0;
  try {
    auto run = [&](const std::vector<std::string>& args, const std::string& error = "") {
      std::string command = shellQuote(argv[1]);
      for (const auto& arg : args) command += " " + shellQuote(arg);
      int status;
      const auto log = lf::search::runCapture(command + " 2>&1", status);
      if (!WIFEXITED(status) || WEXITSTATUS(status) != (error.empty() ? 0 : 1) || log.find(error) == std::string::npos)
        throw std::runtime_error(command + (error.empty() ? "" : " expected " + error) + "\n" + log);
    };
    auto check = [&](const std::string& name, auto test) {
      try { test(); }
      catch (const std::exception& e) { std::cerr << "FAIL " << name << " " << e.what() << '\n'; ++failures; }
    };
    auto job = [&](const std::string& chains, bool prepare = false) {
      const auto path = dir / "in.json";
      lf::input::write(path, "{\"name\":\"wrapped\",\"modelSeeds\":[1],\"sequences\":[" + chains + "]}");
      if (!prepare) return path;
      const auto out = dir / "prepared";
      run({"prepare-input", "--family=bioemu2", "--input=" + path.string(), "--out=" + out.string()});
      return out / "job.json";
    };
    int serial = 0;
    auto features = [&](const fs::path& path, const std::vector<std::string>& flags = {}, const std::string& error = "") {
      const auto out = dir / std::to_string(++serial);
      std::vector<std::string> args = {"bioemu2-featurise", out.string(), "--job=" + path.string()};
      args.insert(args.end(), flags.begin(), flags.end());
      run(args, error);
      return out;
    };
    auto identical = [](const fs::path& a, const fs::path& b) {
      for (const char* file : {"model.idx", "model.bin"}) {
        const auto bytes = lf::readFile((a / file).string());
        if (bytes.empty() || bytes != lf::readFile((b / file).string()))
          throw std::runtime_error(std::string(file) + " differs");
      }
    };
    auto compare = [&](const std::string& name, const std::string& plain, const std::string& wrapped) {
      for (bool prepare : {false, true}) check(name + (prepare ? " prepared" : " direct"), [&] {
        const auto expected = features(job(plain, prepare));
        identical(expected, features(job(wrapped, prepare)));
      });
    };
    compare("single", protein("A", "AGTG", "CATV"), protein("A", "AGTG", "CA\nTV"));
    // CaaTV has three aligned columns. CAaaTV exercises the same insertion with a four-column query.
    compare("insertion", protein("A", "ATG", "CaaTV"), protein("A", "ATG", "Caa\nTV"));
    compare("four columns", protein("A", "AGTG", "CAaaTV"), protein("A", "AGTG", "CAaa\nTV"));
    compare("split insertion", protein("A", "AGTG", "CAaaTV"), protein("A", "AGTG", "CAa\naTV"));
    const auto heteromer = protein("A", "AG", "SG", "TqW") + "," + protein("B", "CTV", "W-T", "CaST");
    compare("paired and unpaired", heteromer,
            protein("A", "AG", "S\nG", "Tq\nW") + "," + protein("B", "CTV", "W-\nT", "Ca\nST"));
    const auto homomer = protein("A", "AG", "SG") + "," + protein("B", "AG", "SG");
    compare("homomer", homomer, protein("A", "AG", "S\nG") + "," + protein("B", "AG", "S\nG"));
    check("merged", [&] {
      const auto expected = features(job(heteromer));
      const auto path = job(protein("A", "AG", "") + "," + protein("B", "CTV", ""));
      auto merged = [&](const std::string& query, const std::string& u, const std::string& p) {
        const std::string prefix = "\r\n#2,3\t1,1\r\n>q\r\n" + query + "\r\n>h\r\n";
        lf::input::write(dir / "u.a3m", prefix + u + "\r\n\r\n");
        lf::input::write(dir / "p.a3m", prefix + p);
        return features(path, {"--a3m=" + (dir / "u.a3m").string(), "--paired-a3m=" + (dir / "p.a3m").string()});
      };
      identical(expected, merged("AGCTV", "SGW-T", "TqWCaST"));
      identical(expected, merged("AGC\r\nTV", "S\r\n# comment\r\nGW-\r\nT", "Tq\r\nWCa\r\nST"));
    });
    check("one-copy homomer", [&] {
      const auto expected = features(job(homomer));
      const auto path = job(protein("A", "AG", "") + "," + protein("B", "AG", ""));
      lf::input::write(dir / "h.a3m", "#2\t2\n>q\nA\nG\n>h\nS\nG\n");
      identical(expected, features(path, {"--a3m=" + (dir / "h.a3m").string()}));
    });
    auto reject = [&](const std::string& name, const std::string& chains, const std::string& error,
                      const std::vector<std::string>& flags = {}) {
      check(name, [&] { features(job(chains), flags, error); });
    };
    reject("short", protein("A", "AGTG", "CA"), "chain A row 2 has aligned length 2, expected 4");
    reject("wide", protein("A", "AGTG", "AGTGA"), "chain A row 2 has aligned length 5, expected 4");
    reject("short insertion", protein("A", "AGTG", "Caa\nTV"), "chain A row 2 has aligned length 3, expected 4");
    reject("wide unpaired", protein("A", "CTV", "W-T", "CaST") + "," + protein("B", "AG", "SGW", "TW"),
           "chain B row 2 has aligned length 3, expected 2");
    reject("wide paired", protein("A", "CTV", "W-T", "CaST") + "," + protein("B", "AG", "SG", "SGW"),
           "chain B row 2 has aligned length 3, expected 2");
    reject("short homomer", protein("A", "AG", "SG") + "," + protein("B", "AG", "S"),
           "chain B row 2 has aligned length 1, expected 2");
    reject("filtered paired", protein("A", "AG", "SG", "---") + "," + protein("B", "CTV", "W-T", "CaST"),
           "chain A row 2 has aligned length 3, expected 2");
    reject("capped", protein("A", "AG", "SGW"), "chain A row 2 has aligned length 3, expected 2", {"--max-msa=1"});
    lf::input::write(dir / "short.a3m", "#2,3\t1,1\n>q\nAGCTV\n>h\nSG\n");
    reject("missing merged piece", heteromer, "chain B row 2 has aligned length 0, expected 3",
           {"--a3m=" + (dir / "short.a3m").string()});
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; ++failures; }
  fs::remove_all(dir);
  if (failures) return 1;
  std::cout << "BioEmu2 wrapped A3M and aligned width checks passed\n";
}
