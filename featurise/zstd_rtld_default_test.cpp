// Regression test for Linux RTLD_DEFAULT (nullptr) in lf::zstd::loadApi.
// Compile & run:
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -rdynamic -Ifeaturise featurise/zstd_rtld_default_test.cpp -ldl -o /tmp/zstd_rtld_default_test && /tmp/zstd_rtld_default_test
#include "zstd.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <string>

namespace {
int g_createCalls = 0;
int g_stepCalls = 0;
int g_sentinel = 42;
}  // namespace

extern "C" {
void* ZSTD_createDStream() {
  ++g_createCalls;
  return &g_sentinel;
}
size_t ZSTD_initDStream(void*) { return 0; }
size_t ZSTD_decompressStream(void*, lf::zstd::Out* out, lf::zstd::In* in) {
  ++g_stepCalls;
  const char payload[] = "INPROC_OK";
  const size_t n = sizeof(payload) - 1;
  assert(out->size - out->pos >= n);
  std::memcpy(static_cast<char*>(out->dst) + out->pos, payload, n);
  out->pos += n;
  in->pos = in->size;
  return 0;
}
unsigned ZSTD_isError(size_t) { return 0; }
const char* ZSTD_getErrorName(size_t) { return "none"; }
size_t ZSTD_freeDStream(void*) { return 0; }
}

int main() {
  const auto api = lf::zstd::loadApi("inproc");
  assert(api.create == &ZSTD_createDStream);
  assert(api.init == &ZSTD_initDStream);
  assert(api.step == &ZSTD_decompressStream);
  assert(api.isError == &ZSTD_isError);
  assert(api.errName == &ZSTD_getErrorName);
  assert(api.release == &ZSTD_freeDStream);

  const std::string fakeFrame = "\x28\xb5\x2f\xfd\x00";
  const std::string out = lf::zstd::decompress(fakeFrame, "inproc");
  assert(out == "INPROC_OK");
  assert(g_createCalls == 1 && g_stepCalls == 1);
  std::cout << "zstd_rtld_default_test: ok\n";
  return 0;
}
