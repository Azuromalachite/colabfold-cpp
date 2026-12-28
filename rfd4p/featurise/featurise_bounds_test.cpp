// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -DRFD4P_FEATURISE_NO_MAIN -Irfd4p/featurise rfd4p/featurise/featurise_bounds_test.cpp -o /tmp/rfd4p_featurise_test && /tmp/rfd4p_featurise_test
#ifndef RFD4P_FEATURISE_NO_MAIN
#define RFD4P_FEATURISE_NO_MAIN
#endif
#include "featurise.cpp"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sys/wait.h>
#include <unistd.h>

static void expectForkExit(void (*fn)(), const char* what) {
  pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    fn();
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  if (!WIFEXITED(status) || WEXITSTATUS(status) == 0) {
    std::fprintf(stderr, "expected non-zero clean exit for %s (status=%d)\n", what, status);
    assert(false);
  }
}

int main() {
  using namespace rfd4p::featurise;

  // 1. Variable latent_z_dim is respected by seqFeatureDim (non-32 checkpoint variants),
  //    and Config defaults preserve noiseAlignChirality == true when omitted from config.json.
  assert(Config{}.noiseAlignChirality == true);
  assert(Config{}.noiseAlignChiralityTranslate == false);
  assert(seqFeatureDim("xt_local_latents", 16) == 16);
  assert(seqFeatureDim("xt_local_latents", 32) == 32);

  // 2. alignedChirality with empty chiralFrameAtoms (F == 0 < 2) must return cleanly without OOB.
  {
    Batch b;
    b.resize(2);
    std::vector<float> xBb(6, 0.f);
    auto out = alignedChirality(b, xBb, /*translate=*/true);
    assert(out.size() == b.chirality.size());
  }

  // 3. readWeights must reject negative or overflowing offsets/lengths in model.idx cleanly.
  expectForkExit([]() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "lf_rfd4p_bad_idx";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    {
      std::ofstream idx(dir / "model.idx");
      idx << "t bad.weight -100 16\n";
    }
    {
      std::ofstream bin(dir / "model.bin", std::ios::binary);
      bin.write("\0\0\0\0", 4);
    }
    (void)readWeights(dir.string(), {"bad.weight"});
  }, "negative model.idx offset");

  // 4. embedRow must reject out-of-range embedding indices cleanly instead of OOB read.
  expectForkExit([]() {
    Weights w;
    w.blob.assign(8, 1.f);
    w.index["emb"] = {0, 8};  // 2 rows of dim 4
    float dst[4] = {};
    embedRow(w, "emb", 4, 5, dst);
  }, "embedRow out-of-range index");

  // 5. outputTables with empty starts must not underflow (int)starts.size() - 1 into a huge allocation.
  {
    rfd4p::atoms::AtomArray emptyAtoms;
    Batch emptyBatch;
    auto tables = outputTables(emptyAtoms, {}, emptyBatch);
    assert(tables["g/inName"].empty());
    assert(tables["g/inElem"].empty());
    assert(tables["g/inB"].empty());
    assert(tables["g/inOcc"].empty());
    assert(tables["g/inCharge"].empty());
    assert(tables["g/mHot"].empty());
  }

  std::printf("rfd4p_featurise_bounds_test: ok\n");
  return 0;
}
