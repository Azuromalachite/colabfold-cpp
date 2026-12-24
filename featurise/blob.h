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
inline float halfToFloat(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
  uint32_t bits;
  if (exp == 0x1f) bits = sign | 0x7f800000 | (man << 13);                 // inf, nan
  else if (exp) bits = sign | ((exp + 112) << 23) | (man << 13);           // normal
  else if (!man) bits = sign;                                              // zero
  else {                                                                   // subnormal: normalise
    int e = -1; uint32_t m = man;
    do { m <<= 1; ++e; } while (!(m & 0x400));
    bits = sign | ((uint32_t)(112 - e) << 23) | ((m & 0x3ff) << 13);
  }
  float f; memcpy(&f, &bits, 4); return f;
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
    if (r.bytes) memcpy(out.data(), payload.data(), r.bytes);
  } else if (r.dtype == "float16") {
    if (r.bytes % 2 != 0)
      throw std::runtime_error(r.scope + "/" + r.name + " has odd float16 byte count in " + path);
    out.resize(r.bytes / 2);
    for (size_t i = 0; i < out.size(); ++i) { uint16_t h; memcpy(&h, payload.data() + 2 * i, 2); out[i] = halfToFloat(h); }
  } else throw std::runtime_error(r.scope + "/" + r.name + " is " + r.dtype + " in " + path + ", not float32 or float16");
  return out;
}

// `fn(record, payload)` for each record of the .bin.zst at `path`, in file order; `wants(record)` says whether its payload
// is to be read (else `payload` is empty), and `fn` returns false to stop
inline void forEachBlobRecord(const std::string& path, const std::function<bool(const BlobRecord&)>& wants,
                              const std::function<bool(const BlobRecord&, const std::string&)>& fn) {
  std::string buf;                       // the bytes not yet parsed
  BlobRecord rec;
  size_t skip = 0;                       // payload bytes still to pass over
  bool inPayload = false, keep = false, done = false;
  zstd::decompressFile(path, [&](const char* p, size_t n) {
    buf.append(p, n);
    size_t at = 0;
    for (;;) {
      if (inPayload) {
        if (!keep) {
          size_t take = std::min(skip, buf.size() - at);
          at += take; skip -= take;
          if (skip) break;
          inPayload = false;
          continue;
        }
        if (buf.size() - at < rec.bytes) break;
        inPayload = false;
        if (!fn(rec, buf.substr(at, rec.bytes))) { done = true; break; }
        at += rec.bytes;
        continue;
      }
      if (buf.size() - at < 20) break;
      int32_t h[5];
      memcpy(h, buf.data() + at, 20);
      if (h[0] < 0 || h[1] < 0 || h[2] < 0 || h[3] < 0) throw std::runtime_error(path + ": a malformed record header");
      const size_t head = 20 + (size_t)h[0] + h[1] + h[2] + 4 * (size_t)h[3];
      if (buf.size() - at < head) break;
      const char* q = buf.data() + at + 20;
      rec.scope.assign(q, h[0]); q += h[0];
      rec.name.assign(q, h[1]); q += h[1];
      rec.dtype.assign(q, h[2]); q += h[2];
      rec.shape.resize(h[3]);
      memcpy(rec.shape.data(), q, 4 * (size_t)h[3]);
      rec.bytes = (size_t)(uint32_t)h[4];
      at += head;
      keep = wants(rec);
      inPayload = true; skip = rec.bytes;
      if (!keep && !fn(rec, std::string())) { done = true; break; }
    }
    buf.erase(0, at);
    return !done;
  });
  if (!done && (inPayload || !buf.empty())) throw std::runtime_error(path + ": a truncated record");
}

}  // namespace lf
