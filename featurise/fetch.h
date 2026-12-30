// The published weights, fetched natively, so a fold needs no Python either.
//
//   lf::fetch::model(root, "boltz2")    what a model's binary reads, by the --model name: the one table of them
//                                       (below), every port and python/localfold/worker.py going through it
//   lf::fetch::blob(root, "boltz2")     af3-any-model's file for a checkpoint (huggingface.co/sokrypton/af3-any-model,
//                                       pinned below; int8 unless only another storage is published) into root/af3am-<name>/
//                                       - every model's weights come from there
//
// `root` is the weights directory: a command's --weights-dir, else home() below.
// Each prints "  <name>: <file> (k/n)" as a piece lands and "<name> -> <dir>" when whole (python/localfold/worker.py turns the
// first into the page's download status). Every file lands through a `.part` renamed when whole - an interrupted
// download leaves nothing that reads as finished. One fetch a model at a time (flock), since the notebook prefetches
// the default model while a fold may already be asking for it.
//
// AlphaFold 3's blob is Google DeepMind's, for academic non-commercial use: it is fetched only once its terms are
// accepted - the command's --accept-model-terms=alphafold3, or a yes at a terminal's prompt.
//
// 🔴 NO LIBRARY, AS search.h: curl runs as a child, eight at a time (one connection to Hugging Face is ~21 MB/s
// from here, eight 112 - AF3's 277 MB in 2.5 s against 13.5).
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ccd.h"
#include "json.h"
#include "search.h"

namespace lf::fetch {


// af3-any-model's files. 🔴 EVERY ONE IS DOWNLOADED FROM ONE REVISION, AF3_ANY_MODEL_REVISION - the single pin every
// port (and anything reading `featurise dump-tables`) shares; moving it is the one edit that moves them all. Each entry
// also names `since`: the commit at which that file's bytes last changed, which is its IDENTITY in the cache (the
// .source a fetched blob keeps), so re-pinning to a revision that leaves a file's bytes alone re-downloads nothing.
// featurise/check_blob_pins.py holds the table to Hugging Face: each file (and companion) the same bytes at the
// revision as at its `since` - run it after moving either.
inline const std::string AF3_ANY_MODEL = "https://huggingface.co/sokrypton/af3-any-model/resolve/";
inline const std::string AF3_ANY_MODEL_REVISION = "254b52faad9d24f1c5e8e9d5791ff5213c221fe9";
inline const std::string AF3_ANY_MODEL_R2 = "98f787eacd6e49cdba88e044622773a8702f03fe";   // (a blob with no .source)
struct BlobEntry { std::string name, file, since, companion = ""; };   // (companion: a file beside it, fetched with it)
inline const std::vector<BlobEntry>& blobTable() {
  static const std::string r2 = AF3_ANY_MODEL_R2, r3 = "e9da26e648c80d7127d4fe31cd41deb288eb2c3a",
                           // boltz2 with Boltz's DN rows (ba282d31) and, after every one of its records, Boltz-2's
                           // affinity head (af3/src/affinity.cuh)
                           boltzAffinity = "e576f94acc4282f6ef868fc6a08ff54b5293cd6a",
                           // chai1 with the trunk half of its restraint columns, for a job's pocket and contact
                           // constraints (af3-any-model PR #11; every r3 tensor unchanged, af3/src/constraints.cuh)
                           chaiRestraints = "409646dfb573f2b008a2c96537cf2d5aca82908a",
                           // Protenix-2, Mol-1 and both OpenDDE releases with the DNA unknown's two target_feat rows
                           // (protenix_dn / opendde_dn: a 449-wide target_feat, af3_weights.h withDnRows) and
                           // per-layer int8 row blocks (colabfold-jax #47)
                           protenix2Dn = "a801e597dc925ed648742ea2e5b06f3988b5c196",
                           protenix1Dn = "0c7d5e70c412fec5f9dd8c3dbfa2d4fabe82c0b2", mol1Dn = "19e02f1a7c8998dc8b76fd91bf7a01e4bc221261",
                           openddeDn = "47c4b67e37ed606c959f91502bf260087de28a43", opendde2Dn = "6174971c32c33c5b33ae57cc1d7b1a623b663854",
                           rf3Absent = "535beb5f1c0f3849d23dcdc9c28a3d2338173266",
                           // biohub's ESMFold2 and ESMFold2-Fast at blob convention 4 (451 s_inputs rows, DN kept),
                           // float32 - the walk's (ef2/make_walk.py) - with each one's language-model shim beside it
                           ef2c4 = "6527d516857d9006063536809505951e2c30df9f",
                           // ...and their int8 forms (225 and 181 MB against 868 and 698), decoded on the device as
                           // ESMFold2.1's are: the default since 2026-12-16
                           ef2Int8 = "03af70e16f4f9f007fb5ae06f7f22c6434b8fca0",
                           ef2FastInt8 = "3c26c53945b62a0ad3d02b2cd9ee2f94560f033d",
                           // biohub's ESMFold2.1 and ESMFold2.1-Fast (2026-12-03): the two above with a retrained
                           // confidence head, every other record theirs (colabfold-jax converters/esmfold2.py)
                           ef21 = "a6d5b4833d57d5707dd1c22653e9de9e5da186be",
                           af2 = "522ab4089e8ce7776f7aa023f337d6b0c312277a",
                           rfd4pBlob = "43ae45d2be12a7832c4105858ddf92a6277d25b2",
                           // ESM3 Small Open (biohub/esm3-sm-open-v1, MIT) with its structure encoder, written by
                           // colabfold-cuda's dev/tools/export_esm3.py; int8 in each block's four projections
                           esm3 = "e469ca1e7cb5c2fe0a86d80aeb873b2f4ded5438",
                           // OFold (OTeam-AI4S, AGPL-3.0; redistributed with the OFold authors' permission): float32,
                           // its default until fp16/int8 are measured against it (colabfold-jax converters/ofold.py)
                           ofold = "254b52faad9d24f1c5e8e9d5791ff5213c221fe9";
  static const std::vector<BlobEntry> t = {
    {"af3", "alphafold3/af3.int8.bin.zst", r2},     // (Google DeepMind's: academic, non-commercial use, terms first)
    {"chai1", "chai1/chai1.int8.bin.zst", chaiRestraints},
    {"boltz2", "boltz2/boltz2.int8.bin.zst", boltzAffinity},
    {"protenix2", "protenix/protenix2.int8.bin.zst", protenix2Dn},
    // Protenix-v1 (ByteDance, Apache-2.0): Protenix v1.0.0's checkpoint (af3-any-model converters/protenix2.py)
    {"protenix1", "protenix/protenix1.int8.bin.zst", protenix1Dn},
    {"intellifold2", "intellifold2/intellifold2.int8.bin.zst", r2},
    {"rosettafold3", "rosettafold3/rosettafold3.int8.bin.zst", rf3Absent},   // (its absent s_inputs rows)
    {"openbind0", "openfold3/openbind0.int8.bin.zst", r2},
    // OpenFold3 preview-2 (AlQuraishi Lab, Apache-2.0): the release before openbind0 (OpenFold3 0.4.5)
    {"openfold3", "openfold3/openfold3.int8.bin.zst", r2},
    {"opendde", "opendde/opendde.int8.bin.zst", openddeDn},
    // (OpenDDE-v2: Aureka, the OpenDDE-v2 Community License; colabfold-jax converters/opendde.py)
    {"opendde_v2", "opendde/opendde_v2.int8.bin.zst", opendde2Dn},
    // Helico (Open-Athena, Apache-2.0): int8 at the commit that published it (af3-any-model converters/helico.py)
    {"helico", "helico/helico.int8.bin.zst", "033ef45e33bfad72476e240ece6a8c78630399bb"},
    // HelixFold3 (Baidu PaddleHelix, the 2025-07-14 weights; colabfold-jax converters/helixfold3.py). NON-COMMERCIAL:
    // HelixFold3's code and weights are licensed for non-commercial use only, under Attribution-NonCommercial-ShareAlike
    // terms that also forbid incorporating it into unauthorised automated systems (screening or design workflows) -
    // https://github.com/PaddlePaddle/PaddleHelix/tree/dev/apps/protein_folding/helixfold3 (said again on fetching it)
    {"helixfold3", "helixfold3/helixfold3.int8.bin.zst", "6174971c32c33c5b33ae57cc1d7b1a623b663854"},
    // Mol-1 (Molence Bio, Apache-2.0)
    {"mol1", "mol1/mol1.int8.bin.zst", mol1Dn},
    // OFold (OTeam-AI4S, AGPL-3.0, redistributed with the OFold authors' permission; ofold.fp16/int8 beside it)
    {"ofold", "ofold/ofold.bin.zst", ofold},
    {"esm2", "lm/esm2.bin.zst", r2},                // (chai-1's ESM2 3B: int8 as published, its only form)
    {"esmc", "lm/esmc.bin.zst", ef2c4},             // (ESMFold2's ESM-C 6B: int8 as published, its only form)
    // (ESMFold2-fast's ESM-C 300M and 600M, int8 as published - 1.6e-2 relRMS from the float model)
    {"esmc_300m", "lm/esmc_300m.bin.zst", ef2c4},
    {"esmc_600m", "lm/esmc_600m.bin.zst", ef2c4},
    {"esm3", "lm/esm3.int8.bin.zst", esm3},       // (cf-plm --model=esm3-small; lm/esm3.bin.zst the float one)
    {"esmfold2", "esmfold2/esmfold2.int8.bin.zst", ef2Int8, "esmfold2/esmfold2.lm.npz"},
    {"esmfold2_fast", "esmfold2/esmfold2_fast.int8.bin.zst", ef2FastInt8, "esmfold2/esmfold2_fast.lm.npz"},
    // ESMFold2-fast 600M and 300M (Synthyra's releases, on ESM-C 600M and 300M): int8 as the 2.1 releases are, read
    // through ef2's small walk (small_walk.cuh)
    // RFD4-Proteina (nvidia/RFD4-Proteina, BSD 3-Clause): its state dict as records, re-stored int8, and its config.json
    {"rfd4p", "rfd4p/rfd4p.int8.bin.zst", rfd4pBlob, "rfd4p/config.json"},
    // AlphaFold 2 (DeepMind's, CC BY 4.0): its .npz arrays as records, re-stored int8 - the walk converts at load
    {"model_1_ptm", "alphafold2/model_1_ptm.int8.bin.zst", af2},
    {"model_2_ptm", "alphafold2/model_2_ptm.int8.bin.zst", af2},
    {"model_3_ptm", "alphafold2/model_3_ptm.int8.bin.zst", af2},
    {"model_4_ptm", "alphafold2/model_4_ptm.int8.bin.zst", af2},
    {"model_5_ptm", "alphafold2/model_5_ptm.int8.bin.zst", af2},
    {"model_1_multimer_v3", "alphafold2/model_1_multimer_v3.int8.bin.zst", af2},
    {"model_2_multimer_v3", "alphafold2/model_2_multimer_v3.int8.bin.zst", af2},
    {"model_3_multimer_v3", "alphafold2/model_3_multimer_v3.int8.bin.zst", af2},
    {"model_4_multimer_v3", "alphafold2/model_4_multimer_v3.int8.bin.zst", af2},
    {"model_5_multimer_v3", "alphafold2/model_5_multimer_v3.int8.bin.zst", af2},
    {"esmfold2_lm600m", "esmfold2/esmfold2_lm600m.int8.bin.zst", ef2c4, "esmfold2/esmfold2_lm600m.lm.npz"},
    {"esmfold2_lm300m", "esmfold2/esmfold2_lm300m.int8.bin.zst", ef2c4, "esmfold2/esmfold2_lm300m.lm.npz"},
    // (ESMFold2.1: int8 as the AF3 lineage's are - 225 and 181 MB against 868 and 698 float32 - decoded on the device)
    {"esmfold2_1", "esmfold2/esmfold2_1.int8.bin.zst", ef21, "esmfold2/esmfold2_1.lm.npz"},
    {"esmfold2_1_fast", "esmfold2/esmfold2_1_fast.int8.bin.zst", ef21, "esmfold2/esmfold2_1_fast.lm.npz"},
    // BioEmu2 (microsoft/bioemu2-preview, MIT; bioemu2): int8 at the commit that published it
    {"bioemu2", "bioemu2/bioemu2.int8.bin.zst", "cd1c01aa9a963a5e4e45782f456680b299c63fcb"},
  };
  return t;
}

inline const char* AF3_TERMS =
    "AlphaFold 3's parameters are Google DeepMind's, for academic, non-commercial use only, under the\n"
    "AlphaFold 3 Model Parameters Terms of Use and Prohibited Use Policy:\n"
    "  https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md\n"
    "  https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_PROHIBITED_USE_POLICY.md\n";

inline bool exists(const std::string& path) { struct stat st; return stat(path.c_str(), &st) == 0; }
inline long long fileSize(const std::string& path) { struct stat st; return stat(path.c_str(), &st) == 0 ? (long long)st.st_size : -1; }
inline void makeDirs(const std::string& dir) {
  if (system(("mkdir -p -- " + search::shellQuote(dir)).c_str()) != 0) throw std::runtime_error("cannot create " + dir);
}

// Where the weights live by default (a command's --weights-dir names another): ~/.cache/localfold, for every binary
// wherever it sits - a checkout, a wheel, either backend - so all of them share one copy of each model.
inline std::string home() {
  const char* user = std::getenv("HOME");
  if (!user || !*user) throw std::runtime_error("no HOME to keep the weights under: name a directory with --weights-dir");
  return std::string(user) + "/.cache/localfold";
}

struct Lock {          // one fetch of a directory at a time
  int fd;
  explicit Lock(const std::string& dir) {
    fd = open((dir + "/.fetch.lock").c_str(), O_WRONLY | O_CREAT, 0644);
    if (fd < 0 || flock(fd, LOCK_EX) != 0) throw std::runtime_error("cannot lock " + dir);
  }
  ~Lock() { if (fd >= 0) close(fd); }
};

// one URL to one file through a `.part` (a byte range of it when `range` is given)
inline void download(const std::string& url, const std::string& path, const std::string& range = "") {
  if (!search::isHttpUrl(url)) throw std::runtime_error("unsupported URL scheme: " + url);
  std::string part = path + ".part";
  std::string command = "curl -s -f -L --proto =https,http --proto-redir =https,http" + search::CURL_AGENT +
                        " --retry 3 --max-time 3600" + (range.empty() ? "" : " -r " + search::shellQuote(range)) +
                        " -o " + search::shellQuote(part) + " -- " + search::shellQuote(url);
  // 🔴 FOUR ATTEMPTS, NOT ONE: curl's --retry retries a timeout or a 5xx, not a connection dropped mid-transfer - and
  // ESM-C 6B is 5.5 GB in eight ranges of ~680 MB, one of which failed on a Colab T4's first fetch, failing the fold
  for (int attempt = 0;; ++attempt) {
    if (system(command.c_str()) == 0) break;
    std::remove(part.c_str());
    if (attempt == 3) throw std::runtime_error("could not download " + url);
    std::this_thread::sleep_for(std::chrono::seconds(2 << attempt));
  }
  if (rename(part.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + part);
}

// a file's size from its headers, after any redirect (the last Content-Length curl saw)
inline long long remoteSize(const std::string& url) {
  if (!search::isHttpUrl(url)) throw std::runtime_error("unsupported URL scheme: " + url);
  int status = 0;
  std::string headers = search::runCapture("curl -s -f -L -I --proto =https,http --proto-redir =https,http" + search::CURL_AGENT + " --retry 3 -- " + search::shellQuote(url), status);
  if (status != 0) throw std::runtime_error("could not reach " + url);
  long long size = -1;
  size_t at = 0;
  while ((at = headers.find('\n', at)) != std::string::npos) {
    ++at;
    if (headers.size() - at > 15 && strncasecmp(headers.c_str() + at, "content-length:", 15) == 0) size = atoll(headers.c_str() + at + 15);
  }
  if (size < 0) throw std::runtime_error(url + " gave no Content-Length");
  return size;
}

// `jobs` run on up to eight threads, each said as it finishes
inline void inParallel(const std::vector<std::function<void()>>& jobs, const std::function<void(size_t done)>& said) {
  if (jobs.empty()) return;
  std::atomic<size_t> next{0};
  size_t done = 0;
  std::mutex m;
  std::exception_ptr failure;
  auto work = [&] {
    for (size_t k; (k = next++) < jobs.size();) {
      std::exception_ptr error;
      try { jobs[k](); } catch (...) { error = std::current_exception(); }
      std::lock_guard<std::mutex> g(m);
      if (error && !failure) failure = error;
      try { said(++done); } catch (...) { if (!failure) failure = std::current_exception(); }
    }
  };
  // The caller also drains the queue, even if no helper could start.
  std::vector<std::thread> pool;
  pool.reserve(7);
  for (size_t w = 1; w < 8 && w < jobs.size(); ++w) {
    try { pool.emplace_back(work); }
    catch (...) { break; }
  }
  work();
  for (auto& t : pool) t.join();
  if (failure) std::rethrow_exception(failure);
}

// --accept-model-terms=<model>[,...]: the models whose weight terms the command accepts without the prompt (set once,
// at startup, before any fetch). One has terms to accept: alphafold3. Any other name is refused rather than ignored.
namespace fetch_detail {
inline const BlobEntry* findBlobEntry(std::string_view name) {
  static const std::unordered_map<std::string_view, const BlobEntry*> kMap = [] {
    const auto& t = blobTable();
    std::unordered_map<std::string_view, const BlobEntry*> m;
    m.reserve(t.size() * 2);
    for (const auto& b : t) m[b.name] = &b;
    return m;
  }();
  auto it = kMap.find(name);
  return it == kMap.end() ? nullptr : it->second;
}

inline std::string_view trimView(std::string_view s) noexcept {
  auto isWs = [](char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
  };
  size_t a = 0, b = s.size();
  while (a < b && isWs(s[a])) ++a;
  while (b > a && isWs(s[b - 1])) --b;
  return s.substr(a, b - a);
}

// Single POSIX open+read for small identity files (.source), avoiding stat() + FILE*/ifstream setup.
enum class SourceRead { Ok, Missing, Failed };
inline SourceRead tryReadSourceFile(const std::string& path, std::string& out) {
  int flags = O_RDONLY;
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif
  out.clear();
  int fd;
  do { fd = ::open(path.c_str(), flags); } while (fd < 0 && errno == EINTR);
  if (fd < 0) return errno == ENOENT ? SourceRead::Missing : SourceRead::Failed;
  struct CloseSource {
    int fd;
    ~CloseSource() { ::close(fd); }
  } closer{fd};
  char buf[256];
  for (;;) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n > 0) { out.append(buf, (size_t)n); continue; }
    if (n < 0 && errno == EINTR) continue;
    if (n == 0) return SourceRead::Ok;
    out.clear();
    return SourceRead::Failed;
  }
}

inline bool sourceMatchesIdentity(const std::string& sourcePath, std::string_view since,
                                  std::string_view file, std::string& scratch) {
  const auto status = tryReadSourceFile(sourcePath, scratch);
  if (status == SourceRead::Ok) {
    const size_t baseLen = AF3_ANY_MODEL.size();
    if (scratch.size() != baseLen + since.size() + 1 + file.size()) return false;
    return std::memcmp(scratch.data(), AF3_ANY_MODEL.data(), baseLen) == 0 &&
           std::memcmp(scratch.data() + baseLen, since.data(), since.size()) == 0 &&
           scratch[baseLen + since.size()] == '/' &&
           std::memcmp(scratch.data() + baseLen + since.size() + 1, file.data(), file.size()) == 0;
  }
  return status == SourceRead::Missing && since == AF3_ANY_MODEL_R2;
}

inline const char* portOfOrNull(std::string_view name) noexcept {
  switch (name.size()) {
    case 3:
      if (name == "af3") return "af3";
      if (name == "ef2") return "ef2";
      return nullptr;
    case 4:
      return (name == "mol1") ? "af3" : nullptr;
    case 5:
      if (name == "chai1" || name == "ofold") return "af3";
      if (name == "ef2.1") return "ef2";
      if (name == "rfd4p") return "rfd4p";
      return nullptr;
    case 6:
      return (name == "boltz2" || name == "helico") ? "af3" : nullptr;
    case 7:
      if (name == "nucleo1" || name == "opendde") return "af3";
      if (name == "bioemu2") return "bioemu2";
      return nullptr;
    case 8:
      return (name == "ef2-fast") ? "ef2" : nullptr;
    case 9:
      return (name == "protenix2" || name == "protenix1" || name == "openbind0" || name == "openfold3") ? "af3" : nullptr;
    case 10:
      if (name == "opendde_v2" || name == "helixfold3") return "af3";
      if (name == "ef2.1-fast") return "ef2";
      return nullptr;
    case 11:
      return (name.substr(0, 6) == "model_" && name[6] >= '1' && name[6] <= '5' && name.substr(7, 4) == "_ptm")
                 ? "af2"
                 : nullptr;
    case 12:
      return (name == "intellifold2" || name == "rosettafold3") ? "af3" : nullptr;
    case 13:
      return (name == "ef2-fast-600m" || name == "ef2-fast-300m") ? "ef2" : nullptr;
    case 19:
      return (name.substr(0, 6) == "model_" && name[6] >= '1' && name[6] <= '5' && name.substr(7, 12) == "_multimer_v3")
                 ? "af2"
                 : nullptr;
    default:
      return nullptr;
  }
}
}  // namespace fetch_detail

inline std::set<std::string>& acceptedModelTerms() { static std::set<std::string> names; return names; }
inline void acceptModelTerms(const std::string& list) {
  const std::string_view sv(list);
  size_t at = 0;
  bool hasAf3 = false;
  for (;;) {
    const size_t end = sv.find(',', at);
    const std::string_view tok = fetch_detail::trimView(
        sv.substr(at, end == std::string_view::npos ? std::string_view::npos : end - at));
    if (tok != "alphafold3")
      throw std::runtime_error("--accept-model-terms= takes alphafold3 (the one model whose terms are asked), not '" +
                               std::string(tok) + "'");
    hasAf3 = true;
    if (end == std::string_view::npos) break;
    at = end + 1;
  }
  auto& names = acceptedModelTerms();
  if (hasAf3) {
    if (names.size() != 1 || *names.begin() != "alphafold3") {
      names.clear();
      names.insert("alphafold3");
    }
  } else {
    names.clear();
  }
}
inline bool acceptedAf3Terms() {
  if (acceptedModelTerms().count("alphafold3")) return true;
  std::cerr << AF3_TERMS;
  if (!isatty(0)) return false;
  std::cerr << "Do you accept these terms? [y/N] " << std::flush;
  std::string answer;
  std::getline(std::cin, answer);
  answer = trimWs(answer);
  return answer == "y" || answer == "Y" || answer == "yes" || answer == "Yes";
}

inline std::string blob(const std::string& root, const std::string& name) {
  const BlobEntry* entry = fetch_detail::findBlobEntry(name);
  if (!entry) throw std::runtime_error("af3-any-model has no blob named " + name);
  const std::string& file = entry->file;
  const std::string_view fileBase = std::string_view(file).substr(file.rfind('/') + 1);
  std::string dest;
  dest.reserve(root.size() + 7 + name.size());
  dest.append(root); dest.append("/af3am-", 7); dest.append(name);
  std::string path;
  path.reserve(dest.size() + 1 + fileBase.size());
  path.append(dest); path.push_back('/'); path.append(fileBase);
  std::string source;
  source.reserve(dest.size() + 8);
  source.append(dest); source.append("/.source", 8);
  // 🔴 A BLOB REMEMBERS WHICH BYTES IT HOLDS (<dir>/.source, the identity): a new revision keeps the file name,
  // so without it a re-pin would fold with the old bytes for ever. A blob with no .source predates it and is r2's.
  std::string companion;
  if (!entry->companion.empty()) {
    const std::string_view compBase = std::string_view(entry->companion).substr(entry->companion.rfind('/') + 1);
    companion.reserve(dest.size() + 1 + compBase.size());
    companion.append(dest); companion.push_back('/'); companion.append(compBase);
  }
  std::string sourceScratch;
  auto current = [&] {
    return exists(path) && (companion.empty() || exists(companion)) &&
           fetch_detail::sourceMatchesIdentity(source, entry->since, file, sourceScratch);
  };
  if (current()) return dest;
  // url: where it is fetched from (the one revision); identity: which bytes those are (the commit they date from)
  std::string url = AF3_ANY_MODEL + AF3_ANY_MODEL_REVISION + "/" + file, identity = AF3_ANY_MODEL + entry->since + "/" + file;
  if (name == "af3" && !acceptedAf3Terms())
    throw std::runtime_error("AlphaFold 3's parameters need its terms accepted first: pass --accept-model-terms=alphafold3");
  if (name == "helixfold3")
    std::cerr << "HelixFold3: its code and weights are licensed for non-commercial use only (Attribution-NonCommercial-"
                 "ShareAlike), and its terms forbid incorporating it into unauthorised automated systems (screening or "
                 "design workflows): https://github.com/PaddlePaddle/PaddleHelix/tree/dev/apps/protein_folding/helixfold3\n";
  makeDirs(dest);
  Lock lock(dest);
  if (current()) return dest;
  // what goes before a fetch: this blob and its companion, and the blob the LAST fetch wrote (the file its .source
  // names) - a re-pin may change the file's NAME (esmfold2_1.bin.zst -> esmfold2_1.int8.bin.zst).
  // 🔴 NOTHING ELSE: a *.bin.zst this fetch did not write is somebody's own (a float32 blob dropped in beside ours, #19)
  // and was deleted as "stale". It stays, and the loader still selects ours by .source (findBlob).
  std::vector<std::string> stale = {path, companion};
  if (exists(source)) {
    std::string previous = trimWs(readFile(source));
    previous = dest + "/" + previous.substr(previous.rfind('/') + 1);
    if (previous != path) stale.push_back(previous);
  }
  for (const std::string& old : stale) {
    if (old.empty() || !exists(old)) continue;
    if (old == path || old != companion) { printf("  %s: af3-any-model's blob has a newer revision; fetching it afresh\n", name.c_str()); fflush(stdout); }
    // (and the old one's decompressed shards go with it: the loader reads <file>.raw/ once it has a `done`)
    // (under the decompressed cache's own lock, the one the ports' loaders take - <blob>.raw.lock - so no loader reads a
    // half-deleted cache)
    std::string raw = old + ".raw";
    int lockFd = open((raw + ".lock").c_str(), O_CREAT | O_RDWR, 0644);
    if (lockFd >= 0) flock(lockFd, LOCK_EX);
    if (DIR* d = opendir(raw.c_str())) {
      while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n != "." && n != "..") std::remove((raw + "/" + n).c_str()); }
      closedir(d);
      rmdir(raw.c_str());
    }
    if (lockFd >= 0) { flock(lockFd, LOCK_UN); close(lockFd); }
    std::remove(old.c_str());
  }
  long long size = remoteSize(url);
  const int parts = 8;
  long long step = (size + parts - 1) / parts;
  std::vector<std::function<void()>> jobs;
  int count = 0;
  for (int k = 0; k < parts && k * step < size; ++k, ++count) {
    long long lo = k * step, hi = std::min(size, (k + 1) * step) - 1;
    std::string piece = path + ".part" + std::to_string(k);
    jobs.push_back([=] {
      download(url, piece, std::to_string(lo) + "-" + std::to_string(hi));
      if (fileSize(piece) != hi - lo + 1) throw std::runtime_error(url + ": range " + std::to_string(k) + " came back short");
    });
  }
  std::string base = path.substr(path.rfind('/') + 1);
  inParallel(jobs, [&](size_t done) { printf("  %s: %s (%zu/%d)\n", name.c_str(), base.c_str(), done, count); fflush(stdout); });
  {
    std::string joined = path + ".part";
    FILE* out = fopen(joined.c_str(), "wb");
    if (!out) throw std::runtime_error("cannot write " + joined);
    std::vector<char> buf(1 << 24);
    for (int k = 0; k < count; ++k) {
      std::string piece = path + ".part" + std::to_string(k);
      FILE* in = fopen(piece.c_str(), "rb");
      if (!in) throw std::runtime_error("cannot read " + piece);
      for (size_t n; (n = fread(buf.data(), 1, buf.size(), in)) > 0;) fwrite(buf.data(), 1, n, out);
      fclose(in);
      std::remove(piece.c_str());
    }
    fclose(out);
    if (fileSize(joined) != size) throw std::runtime_error(url + ": " + std::to_string(fileSize(joined)) + " bytes, not " + std::to_string(size));
    if (rename(joined.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + joined);
    if (!companion.empty()) {
      download(AF3_ANY_MODEL + AF3_ANY_MODEL_REVISION + "/" + entry->companion, companion + ".part");
      if (rename((companion + ".part").c_str(), companion.c_str()) != 0) throw std::runtime_error("cannot rename " + companion + ".part");
    }
    FILE* f = fopen(source.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + source);
    fwrite(identity.data(), 1, identity.size(), f); fclose(f);
  }
  printf("%s -> %s\n", name.c_str(), dest.c_str()); fflush(stdout);
  return dest;
}

// ---------------------------------------------------------------- the CCD, whole
// wwPDB's chemical component dictionary (every component, 51,000-odd, updated weekly), stored UNCOMPRESSED in
// <root>/ccd/components.cif: a lookup in the plain file is ~0.1 s, where inflating the 114 MB .gz is ~3 s a run. A
// binary given no --ccd reads this one when it is there (cpp/featurise/standalone.h), and the RCSB a component at
// a time when it is not.
inline const std::string CCD_URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz";
inline std::string ccdPath(const std::string& root) { return root + "/ccd/components.cif"; }
inline std::string ccd(const std::string& root) {
  std::string dir = root + "/ccd", path = ccdPath(root);
  if (exists(path)) return path;
  makeDirs(dir);
  Lock lock(dir);
  if (exists(path)) return path;
  printf("  ccd: components.cif.gz (wwPDB, ~114 MB)\n"); fflush(stdout);
  download(CCD_URL, path + ".gz");
  if (system(("gzip -dc < " + search::shellQuote(path + ".gz") + " > " + search::shellQuote(path + ".part")).c_str()) != 0) {
    std::remove((path + ".part").c_str());
    throw std::runtime_error("components.cif.gz did not decompress");
  }
  std::remove((path + ".gz").c_str());
  if (rename((path + ".part").c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + path + ".part");
  printf("ccd -> %s\n", path.c_str()); fflush(stdout);
  return path;
}

// ---------------------------------------------------------------- by model: what each binary reads
// Every model reads af3-any-model's file for it: the AF3 lineage its int8 blob (OFold float32), chai-1 with ESM2 3B;
// AlphaFold 2's ten models DeepMind's arrays re-stored int8, each whole; ESMFold2 a trunk and its ESM-C tower - the
// released ESMFold2, ESMFold2.1 and Fast models as int8 blobs with their ESM-C tower, every one read as published.
struct ModelWeights { std::string port; std::vector<std::string> dirs; };
inline const std::vector<std::string>& af3Models() {
  static const std::vector<std::string> m = {"af3", "boltz2", "chai1", "protenix2", "protenix1", "intellifold2", "rosettafold3", "opendde", "opendde_v2", "openbind0", "openfold3", "mol1", "helico", "helixfold3", "nucleo1", "ofold"};
  return m;
}
inline std::string modelNames() {
  return "af3, boltz2, chai1, protenix2, protenix1, intellifold2, rosettafold3, opendde, opendde_v2, openbind0, openfold3, mol1, helico, helixfold3, nucleo1, ofold (af3); model_1_ptm ... model_5_ptm, "
         "model_1_multimer_v3 ... model_5_multimer_v3 (af2); ef2-fast-600m, ef2-fast-300m, ef2-fast, ef2, ef2.1-fast, ef2.1 (ef2); bioemu2 (bioemu2); rfd4p (rfd4p)";
}
// which binary folds a model, by name alone - nothing fetched (a binary asks this before downloading anything)
inline std::string portOf(const std::string& name) {
  const char* p = fetch_detail::portOfOrNull(name);
  if (p) return p;
  throw std::runtime_error("no model " + name + ": " + modelNames());
}
inline ModelWeights model(const std::string& root, const std::string& name) {
  const char* p = fetch_detail::portOfOrNull(name);
  if (!p) throw std::runtime_error("no model " + name + ": " + modelNames());
  // (nucleo1: af3-any-model publishes no blob of it yet - its converted checkpoint is named, never fetched)
  if (name == "nucleo1") throw std::runtime_error("nucleo1 has no published weights yet: pass its converted checkpoint's directory, --weights=<dir>");
  if (p[0] == 'a' && p[2] == '3') {
    ModelWeights w{"af3", {blob(root, name)}};
    if (name == "chai1") w.dirs.push_back(blob(root, "esm2"));
    return w;
  }
  if (p[0] == 'a') return {"af2", {blob(root, name)}};          // (each model whole, as DeepMind published it)
  if (p[0] == 'b') return {"bioemu2", {blob(root, "bioemu2")}};     // (af3-any-model's blob, read as it is)
  if (p[0] == 'r') return {"rfd4p", {blob(root, "rfd4p")}};     // (and its config.json, beside it)
  // (af3-any-model's blobs, read as published)
  if (name == "ef2-fast-600m") return {"ef2", {blob(root, "esmfold2_lm600m"), blob(root, "esmc_600m")}};
  if (name == "ef2-fast-300m") return {"ef2", {blob(root, "esmfold2_lm300m"), blob(root, "esmc_300m")}};
  if (name == "ef2" || name == "ef2-fast")          // biohub's released ESMFold2 and ESMFold2-Fast, on ESM-C 6B
    return {"ef2", {blob(root, name == "ef2" ? "esmfold2" : "esmfold2_fast"), blob(root, "esmc")}};
  return {"ef2", {blob(root, name == "ef2.1" ? "esmfold2_1" : "esmfold2_1_fast"), blob(root, "esmc")}};
}

}  // namespace lf::fetch
