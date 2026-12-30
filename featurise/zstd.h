// Zstandard decompression, in memory, through the system's libzstd.
//
// 🔴 `dlopen`, NOT A LINK-TIME DEPENDENCY. `af3/src/common.cuh` already reads af3-any-model's
// published blobs this way and for the same reason: libzstd is on every machine that matters and
// on none of their build images, so linking it would make the featuriser unbuildable where it is
// merely unused. A caller that never meets a compressed file never loads the library.
//
// 🔴 AND THE FOUR MAGIC BYTES ARE THE TEST, NOT THE FILE EXTENSION. The page's examples are
// `.cif.zst`, but a reader that trusted the name would refuse a decompressed copy under its
// original name and accept a plain file somebody renamed.
#pragma once
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

namespace lf {
namespace zstd {

struct In { const void* src; size_t size, pos; };
struct Out { void* dst; size_t size, pos; };

// (a stream may open with a skippable frame, 0x184D2A50 to 0x184D2A5F: pzstd and seekable files do)
inline bool isCompressed(const void* data, size_t size) {
  if (!data || size < 4) return false;
  const auto* p = static_cast<const unsigned char*>(data);
  return (p[0] == 0x28 && p[1] == 0xb5 && p[2] == 0x2f && p[3] == 0xfd) ||
         ((p[0] & 0xf0) == 0x50 && p[1] == 0x2a && p[2] == 0x4d && p[3] == 0x18);
}
inline bool isCompressed(const std::string& bytes) {
  return isCompressed(bytes.data(), bytes.size());
}

struct Api {
  void* (*create)(); size_t (*init)(void*); size_t (*step)(void*, Out*, In*); unsigned (*isError)(size_t);
  const char* (*errName)(size_t); size_t (*release)(void*);
};
// libzstd's streaming entry points, found once (`what` names the input in the refusal when none is found)
inline Api loadApi(const char* what) {
  Api a{};
  // 🔴 THE PROCESS ITSELF FIRST, THEN THE SYSTEM, AND BOTH PLATFORMS' NAMES. macOS ships no libzstd at all and
  // has no `.so` even where one is installed, so `libzstd.so.1` alone made every compressed structure
  // unreadable on a Mac - which is a refusal in the middle of a job rather than at its build. A port that
  // statically links the decompressor (metal/build.sh does, for exactly that reason) exports these symbols into
  // its own image, and `RTLD_DEFAULT` finds them there; a Mac with Homebrew's zstd has `libzstd.1.dylib`; Linux
  // keeps `libzstd.so.1`. The comment above still holds for the Linux case: nothing is linked at build time.
  bool found = dlsym(RTLD_DEFAULT, "ZSTD_createDStream") != nullptr;
  void* lib = RTLD_DEFAULT;
  for (const char* name : {"libzstd.so.1", "libzstd.so", "libzstd.1.dylib", "libzstd.dylib"}) {
    if (found) break;
    lib = dlopen(name, RTLD_NOW);
    found = lib != nullptr;
  }
  if (!found) {
    fprintf(stderr, "%s is zstd and this needs libzstd (libzstd.so.1 / libzstd.1.dylib), or a port that links "
                    "the decompressor: %s\n", what, dlerror());
    exit(1);
  }
  auto sym = [&](const char* n) {
    void* f = dlsym(lib, n);
    if (!f) { fprintf(stderr, "libzstd has no %s\n", n); exit(1); }
    return f;
  };
  a.init = (size_t(*)(void*))sym("ZSTD_initDStream");
  a.step = (size_t(*)(void*, Out*, In*))sym("ZSTD_decompressStream");
  a.isError = (unsigned (*)(size_t))sym("ZSTD_isError");
  a.errName = (const char* (*)(size_t))sym("ZSTD_getErrorName");
  a.release = (size_t(*)(void*))sym("ZSTD_freeDStream");
  a.create = (void* (*)())sym("ZSTD_createDStream");
  return a;
}
// (built once, under C++'s guarantee for a function-local static: two threads decompressing at once - cf-ef2 --batch's
// featuriser and its reporter - never see a half-filled table)
inline const Api& api(const char* what) {
  static const Api a = loadApi(what);
  return a;
}

struct DStreamGuard {
  void* ds = nullptr;
  size_t (*release)(void*) = nullptr;
  DStreamGuard(void* d, size_t (*rel)(void*)) noexcept : ds(d), release(rel) {}
  DStreamGuard(const DStreamGuard&) = delete;
  DStreamGuard& operator=(const DStreamGuard&) = delete;
  ~DStreamGuard() { if (ds) release(ds); }
  void reset() noexcept { if (ds) { void* d = ds; ds = nullptr; release(d); } }
};
struct FileGuard {
  FILE* f = nullptr;
  explicit FileGuard(FILE* fp) noexcept : f(fp) {}
  FileGuard(const FileGuard&) = delete;
  FileGuard& operator=(const FileGuard&) = delete;
  ~FileGuard() { if (f) fclose(f); }
  void reset() noexcept { if (f) { FILE* fp = f; f = nullptr; fclose(fp); } }
};

/**
 * The whole stream, decompressed into a string.
 *
 * 🔴 STREAMING RATHER THAN `ZSTD_getFrameContentSize`, because a frame need not declare its
 * size - a stream written without one reports UNKNOWN and a reader that trusted the field would
 * allocate nothing and silently return an empty structure.
 */
inline std::string decompress(const std::string& in, const char* what = "input",
                              size_t maxBytes = (size_t)1ULL << 30) {
  const Api& z = api(what);
  auto create = z.create; auto init = z.init; auto step = z.step; auto isError = z.isError; auto errName = z.errName;
  auto release = z.release;

  void* ds = create();
  if (!ds) throw std::runtime_error(std::string(what) + ": zstd: out of memory");
  DStreamGuard guard(ds, release);
  const size_t initRc = init(ds);
  if (isError(initRc)) {
    throw std::runtime_error(std::string(what) + ": zstd: " + errName(initRc));
  }
  std::string out;
  // Leave the buffer uninitialized. Both appends read only the zo.pos bytes written by step.
  constexpr size_t chunk = 1u << 20;
  std::unique_ptr<char[]> buf(new char[chunk]);
  In zi{in.data(), in.size(), 0};
  size_t lastRc = 0;
  auto appendBounded = [&](size_t n) {
    if (n > maxBytes || out.size() > maxBytes - n) {
      throw std::runtime_error(std::string(what) + ": zstd: decompressed size exceeds limit (" +
                               std::to_string(maxBytes) + " bytes)");
    }
    out.append(buf.get(), n);
  };
  while (zi.pos < zi.size) {
    const size_t before = zi.pos;
    Out zo{buf.get(), chunk, 0};
    lastRc = step(ds, &zo, &zi);
    if (isError(lastRc)) {
      throw std::runtime_error(std::string(what) + ": zstd: " + errName(lastRc));
    }
    appendBounded(zo.pos);
    // Stop only when neither input nor output moved; an empty frame advances zi.pos with zo.pos == 0.
    if (zi.pos == before && zo.pos == 0) break;
  }
  // Drain buffered output only while the last frame has not finished (an extra empty-input call after
  // rc == 0 asks for the next frame header and returns non-zero).
  for (In none{nullptr, 0, 0}; lastRc != 0;) {
    Out zo{buf.get(), chunk, 0};
    lastRc = step(ds, &zo, &none);
    if (isError(lastRc)) {
      throw std::runtime_error(std::string(what) + ": zstd: " + errName(lastRc));
    }
    appendBounded(zo.pos);
    if (zo.pos == 0) break;
  }
  guard.reset();
  // The in-memory reader can run on a batch worker. Fail just that input.
  if (lastRc != 0 || zi.pos < zi.size)
    throw std::runtime_error(std::string(what) + ": zstd: truncated stream");
  return out;
}

/**
 * A zstd file decompressed a piece at a time into `sink(bytes, n)`, which returns false to stop early: a reader that
 * wants a few records of a large blob never holds the rest.
 */
inline void decompressFile(const std::string& path, const std::function<bool(const char*, size_t)>& sink) {
  const Api& z = api(path.c_str());
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "no %s\n", path.c_str()); exit(1); }
  FileGuard fileGuard(f);
  void* ds = z.create();
  if (!ds) { fprintf(stderr, "%s: zstd: out of memory\n", path.c_str()); exit(1); }
  DStreamGuard dsGuard(ds, z.release);
  const size_t initRc = z.init(ds);
  if (z.isError(initRc)) { fprintf(stderr, "%s: zstd: %s\n", path.c_str(), z.errName(initRc)); exit(1); }
  // The decoder reads only got bytes from fread. The sink reads only zo.pos bytes from step.
  constexpr size_t chunk = 1u << 20;
  std::unique_ptr<char[]> in(new char[chunk]);
  std::unique_ptr<char[]> out(new char[chunk]);
  bool more = true, stalled = false;
  size_t got, lastRc = 0;
  while (more && !stalled && (got = fread(in.get(), 1, chunk, f)) > 0) {
    In zi{in.get(), got, 0};
    while (more && zi.pos < zi.size) {
      const size_t before = zi.pos;
      Out zo{out.get(), chunk, 0};
      lastRc = z.step(ds, &zo, &zi);
      if (z.isError(lastRc)) { fprintf(stderr, "%s: zstd: %s\n", path.c_str(), z.errName(lastRc)); exit(1); }
      if (zo.pos) more = sink(out.get(), zo.pos);
      if (zi.pos == before && zo.pos == 0) { stalled = true; break; }
    }
  }
  if (more && ferror(f)) {
    fprintf(stderr, "%s: read error\n", path.c_str());
    exit(1);
  }
  // Drain buffered output only while the last frame has not finished.
  for (In none{nullptr, 0, 0}; more && !stalled && lastRc != 0;) {
    Out zo{out.get(), chunk, 0};
    lastRc = z.step(ds, &zo, &none);
    if (z.isError(lastRc)) { fprintf(stderr, "%s: zstd: %s\n", path.c_str(), z.errName(lastRc)); exit(1); }
    if (zo.pos) more = sink(out.get(), zo.pos);
    if (zo.pos == 0) break;
  }
  dsGuard.reset();
  fileGuard.reset();
  if (more && (lastRc != 0 || stalled)) {
    fprintf(stderr, "%s: zstd: truncated stream\n", path.c_str());
    exit(1);
  }
}

/** The file's text, decompressed if it is a zstd frame and returned as it is if it is not. */
inline std::string readTextOrCompressed(const std::string& path, bool* ok = nullptr) {
  std::string text;
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    if (ok) { *ok = false; return text; }
    fprintf(stderr, "no %s\n", path.c_str());
    exit(1);
  }
  FileGuard fileGuard(f);
  char buf[65536];
  size_t got;
  while ((got = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, got);
  const bool readErr = ferror(f) != 0;
  fileGuard.reset();
  if (readErr) {
    if (ok) { *ok = false; return {}; }
    fprintf(stderr, "cannot read %s\n", path.c_str());
    exit(1);
  }
  if (ok) *ok = true;
  return isCompressed(text) ? decompress(text, path.c_str()) : text;
}

}  // namespace zstd
}  // namespace lf
