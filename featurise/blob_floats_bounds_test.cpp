// c++ -std=c++17 -O2 -Wall -Wextra featurise/blob_floats_bounds_test.cpp -o blob_floats_bounds_test
#include "blob.h"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace lf;

static void expectThrows(const BlobRecord& r, const std::string& payload) {
  bool threw = false;
  try {
    auto v = blobFloats(r, payload, "test.bin.zst");
    (void)v;
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);
}

int main() {
  // Unaligned float32 payload previously allocated (r.bytes / 4) * 4 bytes and memcpy'd r.bytes (heap buffer overflow).
  expectThrows({"layer", "weight", "float32", {1}, 5}, std::string("\x01\x02\x03\x04\x55", 5));
  expectThrows({"layer", "weight", "float32", {1}, 1}, std::string("\x55", 1));

  // Odd-byte float16 payload must be rejected instead of silently dropping the trailing byte.
  expectThrows({"layer", "weight", "float16", {1}, 3}, std::string("\x00\x3c\x77", 3));
  expectThrows({"layer", "weight", "float16", {1}, 1}, std::string("\x77", 1));

  // Payload shorter or longer than r.bytes must be rejected rather than over-reading payload.
  expectThrows({"layer", "weight", "float32", {4}, 16}, std::string(4, '\0'));
  expectThrows({"layer", "weight", "float16", {4}, 8}, std::string(2, '\0'));
  expectThrows({"layer", "weight", "float32", {1}, 4}, std::string(8, '\0'));

  // Valid float32, float16, and empty records still decode identically.
  {
    const float expected = 1.5f;
    std::string p(4, '\0');
    std::memcpy(p.data(), &expected, 4);
    const auto v = blobFloats({"l", "w", "float32", {1}, 4}, p, "test.bin.zst");
    assert(v.size() == 1 && v[0] == 1.5f);
  }
  {
    const uint16_t one = 0x3c00u;
    std::string p(2, '\0');
    std::memcpy(p.data(), &one, 2);
    const auto v = blobFloats({"l", "w", "float16", {1}, 2}, p, "test.bin.zst");
    assert(v.size() == 1 && v[0] == 1.0f);
  }
  {
    const auto v32 = blobFloats({"l", "empty", "float32", {0}, 0}, "", "test.bin.zst");
    const auto v16 = blobFloats({"l", "empty", "float16", {0}, 0}, "", "test.bin.zst");
    assert(v32.empty() && v16.empty());
  }

  std::cout << "blobFloats bounds test passed\n";
  return 0;
}
