// Regression test: an empty value for one of rfd4p/featurise's valued flags is a value the caller
// meant to give and did not, refused by name - not read as a flag left out (#426, #560).
// Compile & run:
//   g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//       -DRFD4P_FEATURISE_NO_MAIN -I. -Ifeaturise -Irfd4p/featurise -Irfd4p/src
//       rfd4p/featurise/blank_flag_values_test.cpp -ldl -o /tmp/blank_flag_values_test && /tmp/blank_flag_values_test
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

// Nine atoms over two residues: enough for every --dump-cif stage to have something to print.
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

struct Run {
  int rc;
  std::string out;
};

// run() writes its diagnostics with fprintf and returns, so drive it in a child with both streams
// on one pipe, exactly as spec_field_types_test.cpp does.
static Run call(std::vector<std::string> args) {
  int fds[2];
  assert(pipe(fds) == 0);
  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    close(fds[0]);
    dup2(fds[1], STDERR_FILENO);
    dup2(fds[1], STDOUT_FILENO);
    close(fds[1]);
    std::string arg0 = "rfd4p-featurise";
    std::vector<char*> argv{arg0.data()};
    for (std::string& a : args) argv.push_back(a.data());
    _exit(rfd4p::featurise::run((int)argv.size(), argv.data()));
  }
  close(fds[1]);
  std::string out;
  char buf[4096];
  ssize_t n;
  while ((n = read(fds[0], buf, sizeof(buf))) > 0) out.append(buf, (size_t)n);
  close(fds[0]);
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  if (!WIFEXITED(status)) {
    std::fprintf(stderr, "crashed status=%d out=%s\n", status, out.c_str());
    assert(false);
  }
  return {WEXITSTATUS(status), out};
}

static void refuses(std::vector<std::string> args, const char* expected) {
  const Run r = call(args);
  if (r.rc == 0 || r.out.find(expected) == std::string::npos) {
    std::fprintf(stderr, "expected refusal '%s', got rc=%d out='%s'\n", expected, r.rc, r.out.c_str());
    assert(false);
  }
}

static void accepts(std::vector<std::string> args) {
  const Run r = call(args);
  if (r.rc != 0) {
    std::fprintf(stderr, "expected ok, got rc=%d out='%s'\n", r.rc, r.out.c_str());
    assert(false);
  }
}

int main() {
  const fs::path dir = fs::temp_directory_path() / ("lf_rfd_blank_flags_" + std::to_string(getpid()));
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  const std::string cif = (dir / "tiny.cif").string();
  const std::string spec = (dir / "spec.json").string();
  const std::string cfg = (dir / "config.json").string();
  const std::string out = (dir / "out").string();
  { std::ofstream(cif) << TINY_CIF; }
  { std::ofstream(spec) << R"({"contig":"10-10"})"; }
  { std::ofstream(cfg) << R"({"config":{"nn":{},"autoencoder_config":{"nn_ae":{"decoder":{}}}}})"; }
  { std::ofstream(dir / "model.idx") << ""; }
  const std::string w = "--weights=" + dir.string();
  const std::string c = "--config=" + cfg;
  const std::string d = "--dump-cif=" + cif;

  // 🔴 THE FOUR THAT EXITED 0. --dump-cif's stage selector tested each value with .empty(), so a
  // blank ran a DIFFERENT diagnostic and reported success: `--select=` was byte-identical to no
  // --select at all. A blank --ccd= likewise fell back to RCSB mid-dump.
  refuses({out, d, "--select="}, "--select= names no selection");
  refuses({out, d, "--contig="}, "--contig= names no contig");
  refuses({out, d, "--conditions="}, "--conditions= names no conditions");
  refuses({out, d, "--ccd=", "--unannotated"}, "--ccd= names no file");

  // A blank --dump-cif= left diagnostic mode altogether and ran the featuriser's export path.
  refuses({out, w, c, "--spec=" + spec, "--dump-cif="}, "--dump-cif= names no file");

  // The rest reported a wrong reason: the generic usage, or - for --example= - "name one with
  // --example=" at a caller who had just named one, and the sole example picked silently when a
  // spec had only one.
  refuses({out, w, c, "--spec="}, "--spec= names no file");
  refuses({out, w, "--config=", "--length=10"}, "--config= names no file");
  refuses({out, "--weights=", "--length=10"}, "--weights= names no directory");
  refuses({out, w, c, "--spec=" + spec, "--example="}, "--example= names no example");
  refuses({out, w, c, "--spec=" + spec, "--recycle="}, "--recycle= names no schedule");
  // Guarded since it landed; the others now read the same way.
  refuses({out, d, "--ccd-dir="}, "--ccd-dir= names no directory");

  // 🔴 A SINGLE SPACE WAS ALWAYS REFUSED, by the evaluator the blank never reached. The refusals
  // above close the gap between "one character of nothing" and "no characters of nothing".
  refuses({out, d, "--select= "}, "invalid selection");
  refuses({out, d, "--contig= "}, "Empty contig token");

  // Positive controls: a value that is present still reaches its stage, and a value that is
  // present but wrong is still refused by the stage, not by the parser.
  accepts({out, d});
  accepts({out, d, "--unannotated"});
  accepts({out, d, "--select=sel('A')"});
  accepts({out, d, "--contig=A1-2"});
  accepts({out, d, R"JSON(--conditions={"C_SEQ":{"true":[{"select":"sel('A')"}]}})JSON"});
  accepts({out, d, "--realize"});
  accepts({out, d, "--atomize"});
  accepts({out, d, "--ccd=" + cif, "--unannotated"});
  refuses({out, d, "--select=NOPE"}, "selection 'NOPE'");
  refuses({out, d, "--contig=ZZZ"}, "Malformed preserved-segment token");
  refuses({out, d, "--dump-cif=/nonexistent.cif"}, "no /nonexistent.cif");

  fs::remove_all(dir, ec);
  std::printf("blank_flag_values_test: ok\n");
  return 0;
}
