// Regression test: --dump-cif runs ONE diagnostic stage, and refuses a second one by name rather
// than dropping it. The stages are a chain of `if (asked) { ...; return 0; }`, so whichever came
// first won and the rest - `--realize` / `--atomize` included - vanished, byte for byte, rc=0.
// Compile & run:
//   g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//       -DRFD4P_FEATURISE_NO_MAIN -I. -Ifeaturise -Irfd4p/featurise -Irfd4p/src
//       rfd4p/featurise/dump_one_stage_test.cpp -ldl -o /tmp/dump_one_stage_test && /tmp/dump_one_stage_test
#ifndef RFD4P_FEATURISE_NO_MAIN
#define RFD4P_FEATURISE_NO_MAIN
#endif
#include "rfd4p/featurise/featurise.cpp"
// The checks include process control, in particular waitpid.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static const char* TINY_CIF =
    "data_TINY\n"
    "loop_\n"
    "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
    "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
    "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
    "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n"
    "ATOM 1 N N   GLY A 1 0.000 0.000 0.000 1.00 1 A\n"
    "ATOM 2 C CA  GLY A 1 1.458 0.000 0.000 1.00 1 A\n"
    "ATOM 3 C C   GLY A 1 2.009 1.420 0.000 1.00 1 A\n"
    "ATOM 4 O O   GLY A 1 1.251 2.390 0.000 1.00 1 A\n"
    "ATOM 5 N N   ALA A 2 3.332 1.552 0.000 1.00 2 A\n"
    "ATOM 6 C CA  ALA A 2 3.999 2.843 0.000 1.00 2 A\n"
    "ATOM 7 C C   ALA A 2 5.507 2.669 0.000 1.00 2 A\n"
    "ATOM 8 O O   ALA A 2 6.010 1.545 0.000 1.00 2 A\n"
    "ATOM 9 C CB  ALA A 2 3.586 3.650 1.221 1.00 2 A\n";

// stdout is the dump itself, so capture it to a file the parent reads back: the child _exits and
// never flushes stdio, which is exactly how the dropped stages used to go unnoticed.
static int call(std::vector<std::string> args, const fs::path& log, std::string* text) {
  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    FILE* f = freopen(log.c_str(), "w", stdout);
    assert(f);
    assert(dup2(STDOUT_FILENO, STDERR_FILENO) >= 0);
    std::string arg0 = "rfd4p-featurise";
    std::vector<char*> argv{arg0.data()};
    for (std::string& a : args) argv.push_back(a.data());
    const int rc = rfd4p::featurise::run((int)argv.size(), argv.data());
    std::fflush(nullptr);
    _exit(rc);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status));
  std::ifstream in(log);
  text->assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  return WEXITSTATUS(status);
}

int main() {
  const fs::path dir = fs::temp_directory_path() / ("lf_rfd_one_stage_" + std::to_string(getpid()));
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  const fs::path log = dir / "log";
  { std::ofstream(dir / "tiny.cif") << TINY_CIF; }
  const std::string out = (dir / "out").string();
  const std::string d = "--dump-cif=" + (dir / "tiny.cif").string();
  const std::string cond = R"JSON(--conditions={"C_SEQ":{"true":[{"select":"sel('A')"}]}})JSON";
  const std::string sel = "--select=sel('A')";
  // A1-1 keeps one of the two residues, so composing it with --conditions= is visible in the dump.
  const std::string contig = "--contig=A1-1";

  std::string text;
  auto stage = [&](std::vector<std::string> args) {
    const int rc = call(args, log, &text);
    assert(rc == 0);
    return text;
  };
  auto refused = [&](std::vector<std::string> args, const char* expected) {
    const int rc = call(args, log, &text);
    if (rc == 0 || text.find(expected) == std::string::npos) {
      std::fprintf(stderr, "expected refusal '%s', got rc=%d out='%s'\n", expected, rc, text.c_str());
      assert(false);
    }
  };

  // Each stage alone still runs, and the five are genuinely different dumps - so a dropped one was
  // never a harmless duplicate.
  const std::string plain = stage({out, d});
  const std::string unann = stage({out, d, "--unannotated"});
  const std::string onlySel = stage({out, d, sel});
  const std::string onlyCond = stage({out, d, cond});
  const std::string onlyContig = stage({out, d, contig});
  const std::string realized = stage({out, d, "--realize"});
  const std::string atomized = stage({out, d, "--atomize"});
  for (const std::string* s : {&plain, &unann, &onlySel, &onlyCond, &onlyContig, &realized, &atomized})
    assert(!s->empty());
  assert(unann != plain && onlySel != plain && onlyCond != plain && onlyContig != plain);
  assert(realized != plain && atomized != plain && atomized != realized);
  // --contig= composes with --conditions= (applyContig runs first) and is not a second stage there.
  assert(stage({out, d, cond, contig}) != onlyCond);
  assert(stage({out, d, "--split=1"}) == plain);
  assert(stage({out, d, "--split=0", sel}) == onlySel);
  refused({out, d, sel, "--split=1"}, "--split is read by --dump-cif's plain dump only");

  // 🔴 TWO STAGES: refused by name. Each of these used to print the winner's dump and exit 0 -
  // `--unannotated --select=...` was byte-identical to `--unannotated` alone.
  refused({out, d, "--unannotated", sel}, "--dump-cif runs one stage");
  refused({out, d, "--unannotated", cond}, "--dump-cif runs one stage");
  refused({out, d, "--unannotated", contig}, "--dump-cif runs one stage");
  refused({out, d, sel, cond}, "--dump-cif runs one stage");
  refused({out, d, sel, contig}, "--dump-cif runs one stage");
  refused({out, d, "--unannotated", sel}, "--unannotated, --select=");

  // 🔴 --realize / --atomize are read by the plain dump only. A stage flag silently ate them.
  refused({out, d, "--unannotated", "--realize"}, "--realize is read by --dump-cif's plain dump only");
  refused({out, d, sel, "--atomize"}, "--atomize is read by --dump-cif's plain dump only");
  refused({out, d, cond, "--realize"}, "--realize is read by --dump-cif's plain dump only");
  refused({out, d, contig, "--realize"}, "--realize is read by --dump-cif's plain dump only");
  // --atomize implies --realize, so it is the one named.
  refused({out, d, contig, "--atomize"}, "--atomize is read by");

  fs::remove_all(dir, ec);
  std::printf("dump_one_stage_test: ok\n");
  return 0;
}
