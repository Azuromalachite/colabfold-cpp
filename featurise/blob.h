// af3-any-model's blob format read on the host, a record at a time: each record a 20-byte header (scope, name and dtype
// lengths, rank, payload bytes), the three strings, the shape (int32 each) and the payload - alphafold3.model.params'
// encode_record. For a reader that wants a few small records of a large blob: the file is streamed (zstd.h's
// decompressFile) and abandoned once `fn` says it has what it wants, and a payload it does not want is never held.
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "zstd.h"

namespace lf {

struct BlobRecord { std::string scope, name, dtype; std::vector<int32_t> shape; size_t bytes; };

// an IEEE float16's bits as a float (every value exact: float32 holds all of float16)
inline float halfToFloat(uint16_t h) noexcept {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  const uint32_t exp = (uint32_t)(h >> 10) & 0x1fu;
  const uint32_t man = (uint32_t)(h & 0x3ffu);
  // Half subnormals are integer multiples of 2^-24, all exactly representable
  // as normal floats. Keep the sign (including -0) and NaN payloads as bits.
  const float sub = (float)man * 0x1p-24f;
  uint32_t subBits = 0;
  std::memcpy(&subBits, &sub, 4);
  const uint32_t normal = ((exp == 0x1fu ? 0xffu : exp + 112u) << 23) | (man << 13);
  const uint32_t bits = sign | (exp ? normal : subBits);
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// a float32 or float16 record's payload as floats; a coded (int8) one or any other dtype is refused by name
inline std::vector<float> blobFloats(const BlobRecord& r, const std::string& payload, const std::string& path) {
  if (payload.size() != r.bytes)
    throw std::runtime_error(r.scope + "/" + r.name + " payload size mismatch in " + path);
  std::vector<float> out;
  if (r.dtype == "float32") {
    if (r.bytes % 4 != 0)
      throw std::runtime_error(r.scope + "/" + r.name + " has unaligned float32 byte count in " + path);
    out.resize(r.bytes / 4);
    if (r.bytes) std::memcpy(out.data(), payload.data(), r.bytes);
  } else if (r.dtype == "float16") {
    if (r.bytes % 2 != 0)
      throw std::runtime_error(r.scope + "/" + r.name + " has odd float16 byte count in " + path);
    const size_t n = r.bytes / 2;
    out.resize(n);
    const char* data = payload.data();
    float* const dst = out.data();
    for (size_t i = 0; i < n; ++i) {
      uint16_t h;
      std::memcpy(&h, data + 2 * i, 2);
      dst[i] = halfToFloat(h);
    }
  } else throw std::runtime_error(r.scope + "/" + r.name + " is " + r.dtype + " in " + path + ", not float32 or float16");
  return out;
}

// `fn(record, payload)` for each record of the .bin.zst at `path`, in file order; `wants(record)` says whether its payload
// is to be read (else `payload` is empty), and `fn` returns false to stop
inline void forEachBlobRecord(const std::string& path, const std::function<bool(const BlobRecord&)>& wants,
                              const std::function<bool(const BlobRecord&, const std::string&)>& fn) {
  std::string buf;                       // leftover unconsumed bytes across chunk boundaries
  std::string payload;                   // reusable buffer for wanted payloads
  static const std::string kEmpty;
  BlobRecord rec;
  size_t skip = 0;                       // payload bytes still to pass over
  bool inPayload = false, keep = false, done = false;
  zstd::decompressFile(path, [&](const char* p, size_t n) {
    bool fromBuf = false;
    const char* src = p;
    size_t srcLen = n;
    if (!buf.empty()) {
      buf.append(p, n);
      src = buf.data();
      srcLen = buf.size();
      fromBuf = true;
    }
    size_t at = 0;
    for (;;) {
      if (inPayload) {
        if (!keep) {
          const size_t take = std::min(skip, srcLen - at);
          at += take; skip -= take;
          if (skip) break;
          inPayload = false;
          continue;
        }
        if (srcLen - at < rec.bytes) break;
        inPayload = false;
        payload.assign(src + at, rec.bytes);
        if (!fn(rec, payload)) { done = true; break; }
        at += rec.bytes;
        continue;
      }
      if (srcLen - at < 20) break;
      int32_t h[5];
      std::memcpy(h, src + at, 20);
      if (h[0] < 0 || h[1] < 0 || h[2] < 0 || h[3] < 0) throw std::runtime_error(path + ": a malformed record header");
      const size_t head = 20 + (size_t)h[0] + (size_t)h[1] + (size_t)h[2] + 4u * (size_t)h[3];
      if (srcLen - at < head) break;
      const char* q = src + at + 20;
      rec.scope.assign(q, (size_t)h[0]); q += h[0];
      rec.name.assign(q, (size_t)h[1]); q += h[1];
      rec.dtype.assign(q, (size_t)h[2]); q += h[2];
      rec.shape.resize((size_t)h[3]);
      if (h[3] > 0) std::memcpy(rec.shape.data(), q, 4u * (size_t)h[3]);
      rec.bytes = (size_t)(uint32_t)h[4];
      at += head;
      keep = wants(rec);
      inPayload = true; skip = rec.bytes;
      if (!keep && !fn(rec, kEmpty)) { done = true; break; }
    }
    if (fromBuf) {
      if (at == buf.size()) buf.clear();
      else if (at > 0) buf.erase(0, at);
    } else if (at < n) {
      buf.assign(p + at, n - at);
    }
    return !done;
  });
  if (!done && (inPayload || !buf.empty())) throw std::runtime_error(path + ": a truncated record");
}

}  // namespace lf
