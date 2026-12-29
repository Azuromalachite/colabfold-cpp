// Regression test for wrong-type spec JSON field refusals in rfd4p/featurise/featurise.cpp.
// Compile & run:
//   g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//       -DRFD4P_FEATURISE_NO_MAIN -I. -Ifeaturise -Irfd4p/featurise -Irfd4p/src
//       rfd4p/featurise/spec_field_types_test.cpp -ldl -o /tmp/spec_field_types_test && /tmp/spec_field_types_test
#ifndef RFD4P_FEATURISE_NO_MAIN
#define RFD4P_FEATURISE_NO_MAIN
#endif
#include "rfd4p/featurise/featurise.cpp"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

static void runSpec(const char* jsonBody, bool expectOk, const char* expectedErr) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("lf_rfd_spec_test_" + std::to_string(getpid()));
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  const fs::path spec = dir / "spec.json";
  const fs::path cfg = dir / "config.json";
  const fs::path outDir = dir / "out";
  { std::ofstream(spec) << jsonBody; }
  { std::ofstream(cfg) << "{\"config\":{\"nn\":{},\"autoencoder_config\":{\"nn_ae\":{\"decoder\":{}}}}}"; }
  { std::ofstream(dir / "model.idx") << ""; }
  { std::ofstream(dir / "model.bin", std::ios::binary) << ""; }
  int fds[2];
  assert(pipe(fds) == 0);
  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    close(fds[0]);
    dup2(fds[1], STDERR_FILENO);
    dup2(fds[1], STDOUT_FILENO);
    close(fds[1]);
    std::string specArg = "--spec=" + spec.string();
    std::string wArg = "--weights=" + dir.string();
    std::string cArg = "--config=" + cfg.string();
    std::string oArg = outDir.string();
    char arg0[] = "rfd4p-featurise";
    char* argv[] = {arg0, specArg.data(), wArg.data(), cArg.data(), oArg.data()};
    _exit(rfd4p::featurise::run(5, argv));
  }
  close(fds[1]);
  std::string out;
  char buf[256];
  ssize_t n;
  while ((n = read(fds[0], buf, sizeof(buf))) > 0) out.append(buf, (size_t)n);
  close(fds[0]);
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  fs::remove_all(dir, ec);
  if (!WIFEXITED(status)) {
    std::fprintf(stderr, "json=%s crashed status=%d out=%s\n", jsonBody, status, out.c_str());
    assert(false);
  }
  const int rc = WEXITSTATUS(status);
  if (expectOk && rc != 0) {
    std::fprintf(stderr, "expected ok for %s, got rc=%d out=%s\n", jsonBody, rc, out.c_str());
    assert(false);
  }
  if (!expectOk && (rc == 0 || out.find(expectedErr) == std::string::npos)) {
    std::fprintf(stderr, "json=%s: rc=%d out='%s' expected='%s'\n", jsonBody, rc, out.c_str(), expectedErr);
    assert(false);
  }
}

int main() {
  // Positive controls
  runSpec(R"({"contig":"10-10"})", true, "");
  runSpec(R"({"contig":"10-10","specMode":true,"sampling":{"guidance_w":1.0,"bb_ca":{"schedule":{"mode":"power","p":2.0},"gt":{"clamp_val":null},"step":{"center_every_step":false}}}})", true, "");
  // Flat jobs accept local options and aliases. Named examples still
  // accept only the four upstream fields after merging global_args.
  runSpec(R"({"contig":"10-10","nsteps":5,"recycle_schedule":1,"couplePartialT":false})", true, "");
  runSpec(R"({"global_args":{"contig":"10-10"},"one":{}})", true, "");
  runSpec(R"({"one":{"contig":"10-10","nsteps":5}})", false, R"(unrecognized condition_spec field(s) ["nsteps"])");
  runSpec(R"({"contig":"10-10","extra":1})", false, R"(unrecognized condition_spec field(s) ["extra"])");
  runSpec("contig: 10-10\nzz: 1\naa: 2\n", false, R"(unrecognized condition_spec field(s) ["aa", "zz"])");
  for (const char* spec : {R"({"contig":"A1-68,"})", R"({"contig":"A1-68,/0,"})",
                           R"({"contig":",10-10"})", R"({"contig":"10-10,  ,5-5"})", R"({"contig":"10-10,  "})"})
    runSpec(spec, false, "Empty contig token");
  // Wrong-type refusals
  runSpec(R"({"contig":123})", false, "contig must be a string");
  runSpec(R"({"input":123})", false, "input must be a string or a list of strings");
  runSpec(R"({"input":["missing.cif",123]})", false, "input must be a string or a list of strings");
  runSpec(R"({"contig":"10-10","specMode":"true"})", false, "specMode must be a boolean");
  runSpec(R"({"contig":"10-10","input_as_annotated_cif":[]})", false, "input_as_annotated_cif must be a boolean");
  runSpec(R"({"contig":"10-10","partial_t_backbone":"0.5"})", false, "partial_t_backbone must be a finite number");
  runSpec(R"({"contig":"10-10","couple_partial_t":"true"})", false, "couple_partial_t must be a boolean");
  runSpec(R"({"contig":"10-10","inverse_folding_method":123})", false, "inverse_folding_method must be a string");
  runSpec(R"({"contig":"10-10","sampling":{"guidance_w":"1.0"}})", false, "sampling.guidance_w must be a finite number");
  runSpec(R"({"contig":"10-10","sampling":{"bb_ca":123}})", false, "sampling.bb_ca must be a mapping");
  runSpec(R"({"contig":"10-10","sampling":{"bb_ca":{"schedule":[]}}})", false, "sampling.bb_ca.schedule must be a mapping");
  runSpec(R"({"contig":"10-10","sampling":{"bb_ca":{"schedule":{"p":"2"}}}})", false, "sampling.bb_ca.p must be a finite number");
  runSpec(R"({"contig":"10-10","sampling":{"local_latents":{"gt":{"clamp_val":"1.0"}}}})", false, "sampling.local_latents.clamp_val must be a finite number or null");
  runSpec(R"({"contig":"10-10","sampling":{"bb_ca":{"step":{"center_every_step":"yes"}}}})", false, "sampling.bb_ca.center_every_step must be a boolean");
  std::printf("spec_field_types_test: ok\n");
  return 0;
}
