// Regression test for TSR parameter validation in rfd4p::validateSampler and rfd4p::buildSchedule.
// Compile & run:
//   g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined,float-cast-overflow \
//       -fno-sanitize-recover=all -DRFD4P_FEATURISE_NO_MAIN -I. -Ifeaturise -Irfd4p/featurise -Irfd4p/src \
//       rfd4p/featurise/schedule_tsr_validation_test.cpp -ldl -o /tmp/opencode/schedule_tsr_validation_test \
//       && /tmp/opencode/schedule_tsr_validation_test
#ifndef RFD4P_FEATURISE_NO_MAIN
#define RFD4P_FEATURISE_NO_MAIN
#endif
#include "rfd4p/featurise/featurise.cpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

static void expectChildExit1(const std::function<void()>& fn, const char* expectedErr, const char* label) {
  std::fflush(stdout);
  std::fflush(stderr);
  int fds[2];
  assert(pipe(fds) == 0);
  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    close(fds[0]);
    dup2(fds[1], STDERR_FILENO);
    dup2(fds[1], STDOUT_FILENO);
    close(fds[1]);
    fn();
    _exit(0);
  }
  close(fds[1]);
  std::string out;
  char buf[256];
  ssize_t n;
  while ((n = read(fds[0], buf, sizeof(buf))) > 0) out.append(buf, (size_t)n);
  close(fds[0]);
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 1 || out.find(expectedErr) == std::string::npos) {
    std::fprintf(stderr, "FAIL [%s]: status=%d rc=%d out='%s' expected='%s'\n",
                 label, status, WIFEXITED(status) ? WEXITSTATUS(status) : -1, out.c_str(), expectedErr);
    std::exit(1);
  }
}

static void runSpec(const char* jsonBody, bool expectOk, const char* expectedErr) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("lf_rfd_tsr_test_" + std::to_string(getpid()));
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
  std::fflush(stdout);
  std::fflush(stderr);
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
    std::fprintf(stderr, "FAIL spec=%s crashed status=%d out='%s'\n", jsonBody, status, out.c_str());
    std::exit(1);
  }
  const int rc = WEXITSTATUS(status);
  if (expectOk && rc != 0) {
    std::fprintf(stderr, "FAIL spec=%s expected rc=0 got rc=%d out='%s'\n", jsonBody, rc, out.c_str());
    std::exit(1);
  }
  if (!expectOk && (rc != 1 || out.find(expectedErr) == std::string::npos)) {
    std::fprintf(stderr, "FAIL spec=%s expected rc=1/'%s' got rc=%d out='%s'\n",
                 jsonBody, expectedErr, rc, out.c_str());
    std::exit(1);
  }
}

int main() {
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kInf = std::numeric_limits<double>::infinity();

  // 1. Positive controls: default schedules and tsr_sigma == 0 limit.
  {
    rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
    rfd4p::validateSampler(cfg);
    auto bb = rfd4p::buildSchedule(cfg.m[0], 60);
    auto ll = rfd4p::buildSchedule(cfg.m[1], 60);
    assert(bb.ts.size() == 61 && bb.gt.size() == 60);
    assert(ll.ts.size() == 61 && ll.gt.size() == 60);
    for (double v : bb.gt) assert(std::isfinite(v) && v >= 0.0);
    for (double v : ll.gt) assert(std::isfinite(v) && v >= 0.0);

    cfg.m[0].step.tsrSigma = 0.0;
    rfd4p::validateSampler(cfg);
    auto bbZeroSigma = rfd4p::buildSchedule(cfg.m[0], 20);
    for (double v : bbZeroSigma.gt) assert(std::isfinite(v) && v >= 0.0);
  }

  // 2. validateSampler rejects invalid tsr_k (<= 0, non-finite, float32 overflow).
  for (double badK : {0.0, -1.0, -1e-6, kNaN, kInf, -kInf, 1e40}) {
    expectChildExit1([&] {
      rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
      cfg.m[0].step.tsrK = badK;
      rfd4p::validateSampler(cfg);
    }, "tsr_k", "validateSampler bad tsr_k");
  }

  // 3. validateSampler rejects invalid tsr_sigma (< 0, non-finite, squaring overflow).
  for (double badSigma : {-1e-9, -3.0, kNaN, kInf, -kInf, 1e200}) {
    expectChildExit1([&] {
      rfd4p::SamplerCfg cfg = rfd4p::defaultSampler();
      cfg.m[1].step.tsrSigma = badSigma;
      rfd4p::validateSampler(cfg);
    }, "tsr_sigma", "validateSampler bad tsr_sigma");
  }

  // 4. buildSchedule directly (without validateSampler) rejects bad tsr_k, bad tsr_sigma,
  //    and late-step snr * sigma^2 overflow (1e153^2 = 1e306 finite, snr * 1e306 = Inf -> Inf/Inf = NaN).
  for (double badK : {0.0, -2.0, kNaN, kInf, 1e40}) {
    expectChildExit1([&] {
      rfd4p::ModalityCfg m = rfd4p::defaultSampler().m[0];
      m.step.tsrK = badK;
      (void)rfd4p::buildSchedule(m, 20);
    }, "tsr_k", "buildSchedule bad tsr_k");
  }
  expectChildExit1([&] {
    rfd4p::ModalityCfg m = rfd4p::defaultSampler().m[0];
    m.step.tsrK = 1e-25;  // finite double r, but gt = v / r^2 overflows float32
    (void)rfd4p::buildSchedule(m, 20);
  }, "vf_tsr", "buildSchedule tiny tsr_k float32 gt overflow");
  for (double badSigma : {-1.0, kNaN, kInf, 1e200}) {
    expectChildExit1([&] {
      rfd4p::ModalityCfg m = rfd4p::defaultSampler().m[0];
      m.step.tsrSigma = badSigma;
      (void)rfd4p::buildSchedule(m, 20);
    }, "tsr_sigma", "buildSchedule bad tsr_sigma");
  }
  expectChildExit1([&] {
    rfd4p::ModalityCfg m = rfd4p::defaultSampler().m[0];
    m.step.tsrSigma = 1e153;  // sigma^2 finite, snr * sigma^2 overflows at late t
    (void)rfd4p::buildSchedule(m, 60);
  }, "vf_tsr", "buildSchedule late-step snr*sigma^2 overflow");
  expectChildExit1([&] {
    rfd4p::ModalityCfg m = rfd4p::defaultSampler().m[0];
    m.gt.mode = "ode";
    m.step.tsrSigma = 1e153;  // must still reject even when gt.mode == "ode"
    (void)rfd4p::buildSchedule(m, 60);
  }, "vf_tsr", "buildSchedule ode mode late-step overflow");

  // 5. End-to-end featurise::run() on job specs.
  runSpec(R"({"contig":"10-10","sampling":{"bb_ca":{"simulation_step_params":{"tsr_k":8,"tsr_sigma":0}}}})",
          true, "");
  runSpec(R"({"contig":"10-10","sampling":{"bb_ca":{"simulation_step_params":{"tsr_k":0}}}})",
          false, "tsr_k");
  runSpec(R"({"contig":"10-10","sampling":{"bb_ca":{"simulation_step_params":{"tsr_k":-2}}}})",
          false, "tsr_k");
  runSpec(R"({"contig":"10-10","sampling":{"local_latents":{"step":{"tsr_sigma":-1}}}})",
          false, "tsr_sigma");
  runSpec(R"({"contig":"10-10","sampling":{"bb_ca":{"simulation_step_params":{"tsr_sigma":1e200}}}})",
          false, "tsr_sigma");
  runSpec(R"({"contig":"10-10","sampling":{"bb_ca":{"simulation_step_params":{"tsr_sigma":1e153}}}})",
          false, "vf_tsr");

  std::printf("schedule_tsr_validation_test: ok\n");
  return 0;
}
