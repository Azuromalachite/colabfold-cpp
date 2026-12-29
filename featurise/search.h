// The alignment search, as the page runs it: shared/input/mmseqs2-api.js against the ColabFold MMseqs2 server -
// one chain's search (env: UniRef plus the environmental databases), a complex's (each distinct chain searched, the
// distinct chains PAIRED, the per-chain blocks merged the way the WEIGHTS read them), the template hits it reports
// and the structures it serves - and shared/input/chains.js's merges. It sends the sequences to api.colabfold.com,
// so a caller asks for it; nothing here searches unasked.
//
// 🔴 NO LIBRARY: curl and gzip, the two programs every Linux box and every Colab runtime has, run as children - so a
// native fold depends on nothing a fresh runtime has to install.
#pragma once
#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <regex>
#include <set>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "json.h"
#include "msa.h"

namespace lf::search {

// the MMseqs2 server: a command's --msa-server=<url> (set once, at startup, before any search), else ColabFold's
inline std::string& msaServer() { static std::string url; return url; }
inline void setMsaServer(const std::string& url) {
  if (url.compare(0, 7, "http://") != 0 && url.compare(0, 8, "https://") != 0)
    throw std::runtime_error("--msa-server= takes an http:// or https:// URL, not '" + url + "'");
  msaServer() = url;
}
inline std::string apiUrl() {
  std::string u = !msaServer().empty() ? msaServer() : "https://api.colabfold.com";
  if (u.back() != '/') u += '/';
  return u;
}

// every request's User-Agent (as curl flags): AlphaFold DB answers curl's own with a 403 on its files and a
// bare name with a 403 on its API (measured 2026-10-12); a compatible-style name gets through to every host this calls
inline const std::string CURL_AGENT = " -A 'Mozilla/5.0 (compatible; localfold)'";
inline std::string shellQuote(const std::string& s) {
  std::string out = "'";
  for (char c : s) { if (c == '\'') out += "'\\''"; else out += c; }
  return out + "'";
}

inline std::string runCapture(const std::string& command, int& status, size_t maxBytes = 0) {
  struct PopenGuard {
    FILE* p = nullptr;
    ~PopenGuard() { if (p) pclose(p); }
  } guard{popen(command.c_str(), "r")};
  if (!guard.p) throw std::runtime_error("cannot run: " + command);
  std::string out;
  char buf[65536];
  size_t n;
  while ((n = fread(buf, 1, sizeof buf, guard.p)) > 0) {
    if (maxBytes && (n > maxBytes || out.size() > maxBytes - n))
      throw std::runtime_error("command output exceeds limit (" + std::to_string(maxBytes) + " bytes)");
    out.append(buf, n);
  }
  FILE* p = guard.p;
  guard.p = nullptr;
  status = pclose(p);
  return out;
}

struct Response { int status = 0; std::string body; };

inline bool isHttpUrl(const std::string& url) {
  auto startsCi = [&](const char* pfx) {
    const size_t n = std::strlen(pfx);
    if (url.size() <= n) return false;
    for (size_t i = 0; i < n; ++i)
      if (std::tolower((unsigned char)url[i]) != (unsigned char)pfx[i]) return false;
    return true;
  };
  if (!startsCi("https://") && !startsCi("http://")) return false;
  for (unsigned char c : url) if (c <= 0x20 || c == 0x7f) return false;
  return true;
}

// one HTTP request through curl: the body, and the status it came back with (0 when it never connected, or when curl
// did not finish: a truncated body is not a body). No overall time cap: a long chain's result is ~100 MB and the server
// sends it slowly enough that a 600 s cap cut bacillaene's chain 5 short twice (2026-10-13); a stall (under 1 KB/s for
// two minutes) is what ends a request instead
inline Response httpOnce(const std::string& url, const std::vector<std::pair<std::string, std::string>>* form) {
  if (!isHttpUrl(url)) throw std::runtime_error("unsupported URL scheme: " + url);
  char tmpl[] = "/tmp/localfold-http-XXXXXX";
  int fd = mkstemp(tmpl);
  if (fd < 0) throw std::runtime_error("cannot make a temporary file");
  close(fd);
  struct TempFileGuard {
    const char* path;
    ~TempFileGuard() { if (path) std::remove(path); }
  } guard{tmpl};
  std::string command = "curl -s -L --proto =https,http --proto-redir =https,http" + CURL_AGENT +
                        " --connect-timeout 60 --speed-limit 1024 --speed-time 120 -o " + shellQuote(tmpl) + " -w '%{http_code}'";
  if (form) {
    command += " -H 'Content-Type: application/x-www-form-urlencoded;charset=UTF-8'";
    for (auto& [k, v] : *form) command += " --data-urlencode " + shellQuote(k + "=" + v);
  }
  command += " -- " + shellQuote(url);
  int status = 0;
  std::string code = runCapture(command, status);
  Response r;
  r.status = status == 0 ? std::atoi(code.c_str()) : 0;
  r.body = readFile(tmpl);
  return r;
}

// request(): five attempts, retrying 429 and 5xx (and a connection that failed) with 0.5, 1, 2, 4, 8 s between
inline std::string request(const std::string& url, const std::vector<std::pair<std::string, std::string>>* form, const std::string& label) {
  std::string last;
  for (int attempt = 0; attempt < 5; ++attempt) {
    Response r = httpOnce(url, form);
    if (r.status >= 200 && r.status < 300) return r.body;
    if (r.status != 0 && r.status != 429 && r.status != 500 && r.status != 502 && r.status != 503 && r.status != 504) {
      last = label + " failed: HTTP " + std::to_string(r.status);
      break;
    }
    last = r.status == 0 ? label + " failed: could not reach " + url : label + " failed: HTTP " + std::to_string(r.status);
    std::this_thread::sleep_for(std::chrono::milliseconds(500 << attempt));
  }
  throw std::runtime_error(last.empty() ? label + " failed" : last);
}

inline std::string gunzip(const std::string& bytes) {
  char tmpl[] = "/tmp/localfold-gz-XXXXXX";
  int fd = mkstemp(tmpl);
  if (fd < 0) throw std::runtime_error("cannot make a temporary file");
  if (write(fd, bytes.data(), bytes.size()) != (ssize_t)bytes.size()) { close(fd); std::remove(tmpl); throw std::runtime_error("short write"); }
  close(fd);
  int status = 0;
  constexpr size_t MAX_DECOMPRESSED_BYTES = (size_t)1ULL << 30;
  std::string out;
  try {
    out = runCapture("gzip -dc < " + shellQuote(tmpl), status, MAX_DECOMPRESSED_BYTES);
  } catch (...) {
    std::remove(tmpl);
    throw;
  }
  std::remove(tmpl);
  if (status != 0) throw std::runtime_error("the MMseqs2 result did not decompress");
  return out;
}

// readTarFiles: a ustar archive's regular files, by path ("./" stripped), in archive order
inline std::vector<std::pair<std::string, std::string>> readTarFiles(const std::string& bytes) {
  std::vector<std::pair<std::string, std::string>> files;
  std::vector<size_t> pathSlots;
  auto hashTarPath = [](std::string_view sv) noexcept -> size_t {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)sv.size();
    for (unsigned char c : sv) { h ^= c; h *= 1099511628211ULL; }
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
    return (size_t)h;
  };
  auto rehashTar = [&](size_t newCap) {
    pathSlots.assign(newCap, 0);
    const size_t mask = newCap - 1;
    for (size_t idx = 0; idx < files.size(); ++idx) {
      size_t s = hashTarPath(files[idx].first) & mask;
      while (pathSlots[s] != 0) s = (s + 1) & mask;
      pathSlots[s] = idx + 1;
    }
  };
  auto field = [&](size_t start, size_t length) {
    size_t end = start;
    while (end < start + length && bytes[end] != 0) ++end;
    return bytes.substr(start, end - start);
  };
  for (size_t offset = 0; offset + 512 <= bytes.size();) {
    bool zero = true;
    for (size_t k = 0; k < 512; ++k) if (bytes[offset + k] != 0) { zero = false; break; }
    if (zero) break;
    std::string name = field(offset, 100), prefix = field(offset + 345, 155);
    std::string path = prefix.empty() ? name : prefix + "/" + name;
    std::string size8 = trimWs(field(offset + 124, 12));
    uint64_t size = 0;
    for (char c : size8) {
      if (c < '0' || c > '7') throw std::runtime_error("MMseqs2 result contains an invalid tar entry size");
      if (size > (UINT64_MAX - (uint64_t)(c - '0')) / 8)
        throw std::runtime_error("MMseqs2 result contains an invalid tar entry size");
      size = size * 8 + (uint64_t)(c - '0');
    }
    const size_t dataStart = offset + 512;
    if (path.empty() || size > bytes.size() - dataStart)
      throw std::runtime_error("MMseqs2 result contains a truncated tar entry");
    const size_t entrySize = (size_t)size;
    const size_t dataEnd = dataStart + entrySize;
    unsigned char type = (unsigned char)bytes[offset + 156];
    if (type == 0 || type == '0') {
      std::string clean = path.compare(0, 2, "./") == 0 ? path.substr(2) : path;
      bool replaced = false;
      if (pathSlots.empty() && files.size() < 32) {
        for (auto& f : files) {
          if (f.first == clean) { f.second = bytes.substr(dataStart, entrySize); replaced = true; }
        }
        if (!replaced) files.emplace_back(std::move(clean), bytes.substr(dataStart, entrySize));
      } else {
        if (pathSlots.empty()) rehashTar(128);
        else if ((files.size() + 1) * 2 >= pathSlots.size()) rehashTar(pathSlots.size() * 2);
        const size_t mask = pathSlots.size() - 1;
        size_t s = hashTarPath(clean) & mask;
        while (pathSlots[s] != 0) {
          const size_t idx = pathSlots[s] - 1;
          if (files[idx].first == clean) {
            files[idx].second = bytes.substr(dataStart, entrySize);
            replaced = true;
            break;
          }
          s = (s + 1) & mask;
        }
        if (!replaced) {
          pathSlots[s] = files.size() + 1;
          files.emplace_back(std::move(clean), bytes.substr(dataStart, entrySize));
        }
      }
    }
    const size_t rem = entrySize % 512;
    const size_t pad = rem ? 512 - rem : 0;
    if (pad > bytes.size() - dataEnd) break;
    offset = dataEnd + pad;
  }
  return files;
}

inline const std::string* findFile(const std::vector<std::pair<std::string, std::string>>& files, const std::string& suffix) {
  for (auto& [path, bytes] : files)
    if (path == suffix || (path.size() > suffix.size() && path.compare(path.size() - suffix.size() - 1, std::string::npos, "/" + suffix) == 0))
      return &bytes;
  return nullptr;
}

// queryBlock: the \0-separated block whose first line is >id
inline std::string queryBlock(const std::string& contents, int queryId) {
  const std::string head = ">" + std::to_string(queryId);
  for (size_t start = 0; start < contents.size();) {
    size_t end = contents.find('\0', start);
    if (end == std::string::npos) end = contents.size();
    size_t first = start;
    while (first < end && std::isspace((unsigned char)contents[first])) ++first;
    // Match as if all CRs had been removed, without copying unrelated blocks.
    size_t pos = first, k = 0;
    while (pos < end) {
      if (contents[pos] == '\r') { ++pos; continue; }
      if (k == head.size() || contents[pos] != head[k]) break;
      ++k; ++pos;
    }
    if (k == head.size() && (pos == end || std::isspace((unsigned char)contents[pos]))) {
      while (end > first && std::isspace((unsigned char)contents[end - 1])) --end;
      std::string block = contents.substr(first, end - first);
      if (auto cr = block.find('\r'); cr != std::string::npos)
        block.erase(std::remove(block.begin() + cr, block.end(), '\r'), block.end());
      return block;
    }
    start = end + 1;
  }
  throw std::runtime_error("MMseqs2 result does not contain query " + std::to_string(queryId));
}

struct Hit { std::string id, chain, target; double identity, evalue, bits, queryStart, templateStart; std::string cigar; };
using Hits = std::map<int, std::vector<Hit>>;

inline Hits extractTemplateHits(const std::vector<std::pair<std::string, std::string>>& files) {
  Hits hits;
  const std::string* m8 = findFile(files, "pdb70.m8");
  if (!m8) return hits;
  for (auto& raw : splitLines(*m8)) {
    std::vector<std::string> parts;
    std::string line = trimWs(raw), cur;
    for (char c : line) { if (std::isspace((unsigned char)c)) { if (!cur.empty()) parts.push_back(cur), cur.clear(); } else cur += c; }
    if (!cur.empty()) parts.push_back(cur);
    if (parts.size() < 12) continue;
    double chainIndex = jsNumberOf(parts[0]) - 101;
    if (!(std::isfinite(chainIndex) && std::floor(chainIndex) == chainIndex) || chainIndex < 0 || chainIndex > (double)INT_MAX) continue;
    std::string target = parts[1];
    size_t us = target.find('_');
    Hit h;
    std::string id = target.substr(0, us);
    for (auto& c : id) c = (char)std::tolower((unsigned char)c);
    h.id = id;
    h.chain = us == std::string::npos ? "A" : target.substr(us + 1, target.find('_', us + 1) - us - 1);
    h.target = target;
    h.identity = jsNumberOf(parts[2]); h.evalue = jsNumberOf(parts[10]); h.bits = jsNumberOf(parts[11]);
    h.queryStart = jsNumberOf(parts[6]); h.templateStart = jsNumberOf(parts[8]);
    h.cigar = parts.size() > 12 ? parts[12] : "";
    hits[(int)chainIndex].push_back(h);
  }
  return hits;
}

inline std::string normalizedSequence(const std::string& s) {
  std::string v;
  for (char c : s) if (!std::isspace((unsigned char)c)) v += (char)std::toupper((unsigned char)c);
  if (v.empty() || v.find_first_not_of("ARNDCQEGHILKMFPSTWYVX") != std::string::npos)
    throw std::runtime_error("Sequence must contain only standard amino-acid letters or X");
  return v;
}

// runMmseqs2Job / generateMmseqs2Msa's loop: submit, wait while the server is busy, download, decompress
inline std::string runJob(const std::string& query, const std::string& endpoint, const std::string& mode,
                          const std::function<void(const std::string&)>& say) {
  std::string base = apiUrl();
  std::vector<std::pair<std::string, std::string>> form = {{"q", query}, {"mode", mode}};
  std::mt19937 rng(std::random_device{}());
  auto pause = [&]() { std::this_thread::sleep_for(std::chrono::milliseconds(5000 + (int)(rng() % 5000))); };
  auto parseTicket = [](const std::string& body, std::string& id) {
    Json j = parseJson(body);
    const Json* s = j.get("status");
    const Json* i = j.get("id");
    id = i && i->isString() ? i->s : "";
    return s && s->isString() ? upper(s->s) : std::string("ERROR");
  };
  std::string ticket, status = "UNKNOWN";
  while (ticket.empty()) {
    say("submitting");
    status = parseTicket(request(base + "ticket/" + endpoint, &form, "MMseqs2 submission"), ticket);
    if (status == "UNKNOWN" || status == "RATELIMIT") { ticket.clear(); say("retrying (" + status + ")"); pause(); continue; }
    if (status == "ERROR") throw std::runtime_error("MMseqs2 rejected the sequence or is temporarily unavailable");
    if (status == "MAINTENANCE") throw std::runtime_error("The MMseqs2 API is undergoing maintenance; try again later");
    if (ticket.empty()) throw std::runtime_error("MMseqs2 returned " + status + " without a ticket");
  }
  while (status == "UNKNOWN" || status == "PENDING" || status == "RUNNING" || status == "RATELIMIT") {
    say(status == "RUNNING" ? "running" : "queued");
    pause();
    std::string ignored;
    status = parseTicket(request(base + "ticket/" + ticket, nullptr, "MMseqs2 status"), ignored);
  }
  if (status != "COMPLETE") throw std::runtime_error("MMseqs2 search ended with status " + status);
  say("downloading");
  return gunzip(request(base + "result/download/" + ticket, nullptr, "MMseqs2 result download"));
}

struct Searched { std::string a3m; Hits hits; };

// generateMmseqs2Msa: one chain - UniRef's block and the environmental one, each opening with its own query
inline Searched searchOne(const std::string& sequenceValue, const std::function<void(const std::string&)>& say) {
  std::string sequence = normalizedSequence(sequenceValue);
  auto files = readTarFiles(runJob(">101\n" + sequence + "\n", "msa", "env", say));
  const std::string* uniref = findFile(files, "uniref.a3m");
  if (!uniref) throw std::runtime_error("MMseqs2 result is missing uniref.a3m");
  const std::string* env = findFile(files, "bfd.mgnify30.metaeuk30.smag30.a3m");
  if (!env) throw std::runtime_error("MMseqs2 result is missing the environmental A3M");
  Searched s;
  s.a3m = queryBlock(*uniref, 101) + "\n" + queryBlock(*env, 101) + "\n";
  if (parseA3m(s.a3m).sequences[0] != sequence) throw std::runtime_error("MMseqs2 returned an A3M for a different query sequence");
  s.hits = extractTemplateHits(files);
  return s;
}

// generateMmseqs2PairedMsa: the distinct chains' paired rows, one A3M each
inline std::vector<std::string> searchPaired(const std::vector<std::string>& unique, const std::function<void(const std::string&)>& say) {
  std::string query;
  for (size_t i = 0; i < unique.size(); ++i) query += ">" + std::to_string(101 + i) + "\n" + unique[i] + "\n";
  auto files = readTarFiles(runJob(query, "pair", "pairgreedy", say));
  const std::string* pair = findFile(files, "pair.a3m");
  if (!pair) throw std::runtime_error("MMseqs2 pairing result is missing pair.a3m");
  std::vector<std::string> out;
  size_t depth = 0;
  for (size_t i = 0; i < unique.size(); ++i) {
    out.push_back(queryBlock(*pair, 101 + (int)i) + "\n");
    A3m a = parseA3m(out.back());
    if (a.sequences[0] != unique[i]) throw std::runtime_error("MMseqs2 returned a paired A3M for a different query sequence");
    if (i == 0) depth = a.sequences.size();
    else if (a.sequences.size() != depth) throw std::runtime_error("MMseqs2 paired A3Ms do not have aligned row counts");
  }
  return out;
}

// fetchMmseqs2Templates: the server's mmCIF for each "<pdb>_<chain>" target, by lower-case name
inline std::map<std::string, std::string> fetchTemplates(const std::vector<std::string>& targets) {
  std::vector<std::string> wanted;
  static const std::regex SHAPE(R"(^[A-Za-z0-9]{4}_[A-Za-z0-9]+$)");
  for (auto& t : targets) if (std::regex_match(t, SHAPE) && std::find(wanted.begin(), wanted.end(), t) == wanted.end()) wanted.push_back(t);
  std::map<std::string, std::string> structures;
  if (wanted.empty()) return structures;
  std::string list;
  for (size_t i = 0; i < wanted.size(); ++i) list += (i ? "," : "") + wanted[i];
  for (auto& [path, bytes] : readTarFiles(gunzip(request(apiUrl() + "template/" + list, nullptr, "MMseqs2 template download")))) {
    std::string name = path.substr(path.rfind('/') == std::string::npos ? 0 : path.rfind('/') + 1);
    if (name.size() < 4 || name.compare(name.size() - 4, 4, ".cif") != 0) continue;
    std::string key = name.substr(0, name.size() - 4);
    for (auto& c : key) c = (char)std::tolower((unsigned char)c);
    structures[key] = bytes;
  }
  return structures;
}

namespace search_detail {

inline uint64_t hashView(std::string_view sv) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(sv.data());
  size_t n = sv.size();
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n * 0xbf58476d1ce4e5b9ULL;
  while (n >= 8) {
    uint64_t w = 0;
    std::memcpy(&w, p, 8);
    h ^= w;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    p += 8;
    n -= 8;
  }
  if (n > 0) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, n);
    h ^= tail;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
  }
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return h ? h : 1ULL;
}

inline std::string_view stripSeq(std::string_view raw, int expectedLen, std::vector<char>& scratch) {
  if (raw.size() == (size_t)expectedLen) return raw;
  scratch.clear();
  scratch.reserve((size_t)expectedLen);
  for (char c : raw) {
    if (!((c >= 'a' && c <= 'z') || c == '.')) scratch.push_back(c);
  }
  return {scratch.data(), scratch.size()};
}

inline bool isNonGappedRaw(std::string_view raw) noexcept {
  for (char c : raw) if (c >= 'A' && c <= 'Z') return true;
  return false;
}

inline std::vector<int> dedupUnpairedRows(const detail::RawA3m& u, const detail::RawA3m* p, int maxKeep) {
  std::vector<int> kept;
  const int uDepth = u.depth();
  if (uDepth <= 0 || maxKeep == 0) return kept;
  const int capLimit = maxKeep >= 0 ? std::min(uDepth, maxKeep) : uDepth;
  kept.reserve((size_t)capLimit);
  if (!p || p->depth() <= 0) {
    for (int r = 0; r < capLimit; ++r) kept.push_back(r);
    return kept;
  }
  // Build a flat hash set of p's stripped uppercase sequences (zero per-row std::string allocations).
  const int pDepth = p->depth();
  std::vector<char> pPool;
  struct ViewRef { size_t off; size_t len; uint8_t inPool; };
  std::vector<ViewRef> pRefs((size_t)pDepth);
  std::vector<char> scratch;
  size_t extraBytes = 0;
  for (int r = 0; r < pDepth; ++r) {
    const auto raw = p->raw(r);
    if (raw.size() != (size_t)p->length) extraBytes += (size_t)p->length;
  }
  if (extraBytes) pPool.reserve(extraBytes);
  struct Slot { uint64_t hash = 0; int idx = -1; };
  size_t cap = 16;
  while (cap < (size_t)pDepth * 2 + 1) cap <<= 1;
  std::vector<Slot> table(cap);
  const size_t mask = cap - 1;
  auto viewOfP = [&](int idx) noexcept -> std::string_view {
    const auto& vr = pRefs[(size_t)idx];
    return vr.inPool ? std::string_view(pPool.data() + vr.off, vr.len) : p->raw(idx);
  };
  for (int r = 0; r < pDepth; ++r) {
    const auto raw = p->raw(r);
    std::string_view sv;
    if (raw.size() == (size_t)p->length) {
      pRefs[(size_t)r] = {0, raw.size(), 0};
      sv = raw;
    } else {
      const size_t off = pPool.size();
      for (char c : raw) {
        if (!((c >= 'a' && c <= 'z') || c == '.')) pPool.push_back(c);
      }
      pRefs[(size_t)r] = {off, pPool.size() - off, 1};
      sv = {pPool.data() + off, pPool.size() - off};
    }
    const uint64_t h = hashView(sv);
    size_t pos = (size_t)h & mask;
    while (table[pos].idx >= 0) {
      if (table[pos].hash == h) {
        const auto cur = viewOfP(table[pos].idx);
        if (cur.size() == sv.size() && (sv.empty() || std::memcmp(cur.data(), sv.data(), sv.size()) == 0)) break;
      }
      pos = (pos + 1) & mask;
    }
    if (table[pos].idx < 0) table[pos] = {h, r};
  }
  kept.push_back(0);
  for (int r = 1; r < uDepth && (int)kept.size() < capLimit; ++r) {
    const auto sv = stripSeq(u.raw(r), u.length, scratch);
    const uint64_t h = hashView(sv);
    size_t pos = (size_t)h & mask;
    bool dup = false;
    while (table[pos].idx >= 0) {
      if (table[pos].hash == h) {
        const auto cur = viewOfP(table[pos].idx);
        if (cur.size() == sv.size() && (sv.empty() || std::memcmp(cur.data(), sv.data(), sv.size()) == 0)) {
          dup = true;
          break;
        }
      }
      pos = (pos + 1) & mask;
    }
    if (!dup) kept.push_back(r);
  }
  return kept;
}

inline void appendRowAlignedRaw(std::string& out, const std::vector<detail::RawA3m>& al,
                                const std::vector<const std::vector<int>*>* rowIdx,
                                const std::vector<int>* limitDepths, bool includeQuery) {
  const size_t nChains = al.size();
  int depth = 0;
  std::vector<int> depths(nChains);
  std::vector<std::string> chainPrefix(nChains);
  for (size_t c = 0; c < nChains; ++c) {
    depths[c] = rowIdx ? (int)(*rowIdx)[c]->size()
                       : (limitDepths ? std::min(al[c].depth(), (*limitDepths)[c]) : al[c].depth());
    depth = std::max(depth, depths[c]);
    chainPrefix[c] = (c ? " " : "") + std::to_string(c + 1) + ":";
  }
  auto rowAt = [&](size_t c, int pos) noexcept -> int {
    return rowIdx ? (*(*rowIdx)[c])[(size_t)pos] : pos;
  };
  size_t addBytes = 0;
  const int rStart = includeQuery ? 0 : 1;
  for (int row = rStart; row < depth; ++row) {
    size_t sz = (row == 0) ? 8 : 3;
    if (row > 0) {
      for (size_t c = 0; c < nChains; ++c) {
        sz += chainPrefix[c].size();
        sz += (row < depths[c]) ? al[c].desc(rowAt(c, row)).size() : 1;
      }
    }
    for (size_t c = 0; c < nChains; ++c) {
      if (row < depths[c]) {
        const int r = rowAt(c, row);
        sz += (c + 1 < nChains) ? al[c].rawTrimmed(r).size() : al[c].raw(r).size();
      } else {
        sz += (size_t)al[c].length;
      }
    }
    addBytes += sz;
  }
  out.reserve(out.size() + addBytes);
  for (int row = rStart; row < depth; ++row) {
    if (row == 0) {
      out.append(">query\n", 7);
    } else {
      out.push_back('>');
      for (size_t c = 0; c < nChains; ++c) {
        out.append(chainPrefix[c]);
        if (row < depths[c]) out.append(al[c].desc(rowAt(c, row)));
        else out.push_back('-');
      }
      out.push_back('\n');
    }
    for (size_t c = 0; c < nChains; ++c) {
      if (row < depths[c]) {
        const int r = rowAt(c, row);
        out.append((c + 1 < nChains) ? al[c].rawTrimmed(r) : al[c].raw(r));
      } else {
        out.append((size_t)al[c].length, '-');
      }
    }
    out.push_back('\n');
  }
}

inline void appendUnpairedRaw(std::string& out, const std::vector<detail::RawA3m>& al,
                              const std::vector<std::vector<int>>* rowIdx, bool includeQuery) {
  const size_t nChains = al.size();
  std::vector<char> scratch;
  size_t addBytes = 0;
  if (includeQuery) {
    addBytes += 8;
    for (size_t c = 0; c < nChains; ++c) addBytes += (size_t)al[c].length;
  }
  std::vector<int> lefts(nChains, 0), rights(nChains, 0);
  std::vector<std::string> headers(nChains);
  for (size_t c = 0; c < nChains; ++c) {
    for (size_t k = 0; k < nChains; ++k) {
      if (k < c) lefts[c] += al[k].length;
      else if (k > c) rights[c] += al[k].length;
    }
    headers[c] = ">chain_" + std::to_string(c + 1) + "|";
    const size_t nRows = rowIdx ? (*rowIdx)[c].size() : (size_t)al[c].depth();
    const size_t start = nChains > 1 ? 0 : 1;
    for (size_t pos = start; pos < nRows; ++pos) {
      const int r = rowIdx ? (*rowIdx)[c][pos] : (int)pos;
      const auto sv = rights[c] ? al[c].rawTrimmed(r) : al[c].raw(r);
      addBytes += headers[c].size() + al[c].desc(r).size() + 1 + (size_t)lefts[c] + sv.size() + (size_t)rights[c] + 1;
    }
  }
  out.reserve(out.size() + addBytes);
  if (includeQuery) {
    out.append(">query\n", 7);
    for (size_t c = 0; c < nChains; ++c) out.append(stripSeq(al[c].raw(0), al[c].length, scratch));
    out.push_back('\n');
  }
  for (size_t c = 0; c < nChains; ++c) {
    const size_t nRows = rowIdx ? (*rowIdx)[c].size() : (size_t)al[c].depth();
    const size_t start = nChains > 1 ? 0 : 1;
    for (size_t pos = start; pos < nRows; ++pos) {
      const int r = rowIdx ? (*rowIdx)[c][pos] : (int)pos;
      out.append(headers[c]);
      out.append(al[c].desc(r));
      out.push_back('\n');
      if (lefts[c]) out.append((size_t)lefts[c], '-');
      out.append(rights[c] ? al[c].rawTrimmed(r) : al[c].raw(r));
      if (rights[c]) out.append((size_t)rights[c], '-');
      out.push_back('\n');
    }
  }
}

inline void appendMultimerRaw(std::string& out, const std::vector<detail::RawA3m>& al,
                              const std::vector<std::vector<int>>* rowIdx, bool includeQuery) {
  const size_t nChains = al.size();
  std::vector<std::string> qSeq(nChains);
  std::vector<char> scratch;
  for (size_t c = 0; c < nChains; ++c) {
    const auto sv = stripSeq(al[c].raw(0), al[c].length, scratch);
    qSeq[c].assign(sv.data(), sv.size());
  }
  std::vector<std::pair<std::string, std::vector<int>>> groups;
  for (size_t c = 0; c < nChains; ++c) {
    auto g = std::find_if(groups.begin(), groups.end(), [&](const auto& e) { return e.first == qSeq[c]; });
    if (g == groups.end()) groups.push_back({qSeq[c], {(int)c}});
    else g->second.push_back((int)c);
  }
  std::vector<size_t> depths(nChains);
  for (size_t c = 0; c < nChains; ++c) depths[c] = rowIdx ? (*rowIdx)[c].size() : (size_t)al[c].depth();
  auto rowAt = [&](size_t c, size_t pos) noexcept -> int { return rowIdx ? (*rowIdx)[c][pos] : (int)pos; };

  size_t addBytes = 0;
  if (includeQuery) {
    addBytes += 8;
    for (size_t c = 0; c < nChains; ++c) addBytes += qSeq[c].size();
  }
  struct GroupMeta { std::string hdr; size_t depth; };
  std::vector<GroupMeta> metas;
  metas.reserve(groups.size());
  for (const auto& [q, chains] : groups) {
    size_t depth = 0;
    std::string label;
    for (int c : chains) {
      depth = std::max(depth, depths[(size_t)c]);
      label += (label.empty() ? "" : "+") + std::to_string(c + 1);
    }
    std::string hdr = ">chain_" + label + "|";
    for (size_t pos = 1; pos < depth; ++pos) {
      std::string_view desc;
      for (size_t c = 0; c < nChains; ++c) {
        if (qSeq[c] == q && pos < depths[c]) {
          const int r = rowAt(c, pos);
          if (desc.empty()) desc = al[c].desc(r);
          addBytes += (c + 1 < nChains) ? al[c].rawTrimmed(r).size() : al[c].raw(r).size();
        } else {
          addBytes += (size_t)al[c].length;
        }
      }
      addBytes += hdr.size() + desc.size() + 2;
    }
    metas.push_back({std::move(hdr), depth});
  }
  out.reserve(out.size() + addBytes);
  if (includeQuery) {
    out.append(">query\n", 7);
    for (size_t c = 0; c < nChains; ++c) out.append(qSeq[c]);
    out.push_back('\n');
  }
  for (size_t gi = 0; gi < groups.size(); ++gi) {
    const auto& q = groups[gi].first;
    const auto& meta = metas[gi];
    for (size_t pos = 1; pos < meta.depth; ++pos) {
      std::string_view desc;
      for (size_t c = 0; c < nChains; ++c) {
        if (qSeq[c] == q && pos < depths[c]) {
          desc = al[c].desc(rowAt(c, pos));
          break;
        }
      }
      out.append(meta.hdr);
      out.append(desc);
      out.push_back('\n');
      for (size_t c = 0; c < nChains; ++c) {
        if (qSeq[c] == q && pos < depths[c]) {
          const int r = rowAt(c, pos);
          out.append((c + 1 < nChains) ? al[c].rawTrimmed(r) : al[c].raw(r));
        } else {
          out.append((size_t)al[c].length, '-');
        }
      }
      out.push_back('\n');
    }
  }
}

inline void appendForRaw(std::string& out, const std::string& model, const std::vector<detail::RawA3m>& al,
                         const std::vector<std::vector<int>>* rowIdx, bool includeQuery) {
  if (model == "monomer") appendUnpairedRaw(out, al, rowIdx, includeQuery);
  else if (model == "multimer") appendMultimerRaw(out, al, rowIdx, includeQuery);
  else {
    if (!rowIdx) {
      appendRowAlignedRaw(out, al, nullptr, nullptr, includeQuery);
    } else {
      std::vector<const std::vector<int>*> ptrs(al.size());
      for (size_t c = 0; c < al.size(); ++c) ptrs[c] = &(*rowIdx)[c];
      appendRowAlignedRaw(out, al, &ptrs, nullptr, includeQuery);
    }
  }
}

inline std::string stripJoinedQuery(const std::vector<detail::RawA3m>& al) {
  std::string q;
  size_t total = 0;
  for (const auto& a : al) total += (size_t)a.length;
  q.reserve(total);
  std::vector<char> scratch;
  for (const auto& a : al) q.append(stripSeq(a.raw(0), a.length, scratch));
  return q;
}

}  // namespace search_detail

// ---------------------------------------------------------------- shared/input/chains.js
inline std::string mergeUnpairedChainA3ms(const std::vector<std::string>& texts) {
  if (texts.empty()) throw std::runtime_error("at least one chain A3M is required");
  std::vector<detail::RawA3m> raw;
  std::vector<uint8_t> ok;
  detail::parseRawChainsParallel(texts, false, raw, ok);
  bool allOk = true;
  for (uint8_t f : ok) if (!f) { allOk = false; break; }
  if (allOk) {
    std::string out;
    search_detail::appendUnpairedRaw(out, raw, nullptr, true);
    return out;
  }
  std::vector<A3m> al;
  for (auto& t : texts) al.push_back(parseA3m(t));
  std::string query;
  for (auto& a : al) query += a.sequences[0];
  std::string out = ">query\n" + query;
  for (size_t c = 0; c < al.size(); ++c) {
    int left = 0, right = 0;
    for (size_t k = 0; k < al.size(); ++k) { if (k < c) left += al[k].length; else if (k > c) right += al[k].length; }
    // (each chain's own query row too, as ColabFold pads it - but one chain's IS the joined row, not written twice)
    for (size_t row = al.size() > 1 ? 0 : 1; row < al[c].raw.size(); ++row) {
      if (right) trimTrailingInsertions(al[c].raw[row]);
      out += "\n>chain_" + std::to_string(c + 1) + "|" + al[c].descriptions[row] + "\n" + std::string(left, '-') + al[c].raw[row] + std::string(right, '-');
    }
  }
  return out + "\n";
}
inline std::string mergeChainA3ms(const std::vector<std::string>& texts) {
  if (texts.empty()) throw std::runtime_error("at least one chain A3M is required");
  std::vector<detail::RawA3m> raw;
  std::vector<uint8_t> ok;
  detail::parseRawChainsParallel(texts, false, raw, ok);
  bool allOk = true;
  for (uint8_t f : ok) if (!f) { allOk = false; break; }
  if (allOk) {
    std::string out;
    search_detail::appendMultimerRaw(out, raw, nullptr, true);
    return out;
  }
  std::vector<A3m> al;
  for (auto& t : texts) al.push_back(parseA3m(t));
  std::string query;
  for (auto& a : al) query += a.sequences[0];
  std::string out = ">query\n" + query;
  std::vector<std::pair<std::string, std::vector<int>>> groups;
  for (size_t c = 0; c < al.size(); ++c) {
    auto g = std::find_if(groups.begin(), groups.end(), [&](auto& e) { return e.first == al[c].sequences[0]; });
    if (g == groups.end()) groups.push_back({al[c].sequences[0], {(int)c}});
    else g->second.push_back((int)c);
  }
  for (auto& [q, chains] : groups) {
    // Keep the dense entity block, padding copies shortened by their own deduplication or crop.
    size_t depth = 0;
    std::string label;
    for (int c : chains) {
      depth = std::max(depth, al[c].raw.size());
      label += (label.empty() ? "" : "+") + std::to_string(c + 1);
    }
    for (size_t row = 1; row < depth; ++row) {
      std::string parts, description;
      for (size_t c = 0; c < al.size(); ++c) {
        trimTrailingInsertions(parts);
        if (al[c].sequences[0] == q && row < al[c].raw.size()) {
          parts += al[c].raw[row];
          if (description.empty()) description = al[c].descriptions[row];
        } else parts.append(al[c].length, '-');
      }
      out += "\n>chain_" + label + "|" + description + "\n" + parts;
    }
  }
  return out + "\n";
}
inline std::string concatenateA3mBlocks(const std::string& pairedText, const std::string& unpairedText) {
  detail::RawA3m pr, ur;
  if (detail::tryParseA3mRaw(pairedText, false, pr, 8) && detail::tryParseA3mRaw(unpairedText, false, ur, 8)) {
    std::vector<char> sp, su;
    if (search_detail::stripSeq(pr.raw(0), pr.length, sp) != search_detail::stripSeq(ur.raw(0), ur.length, su))
      throw std::runtime_error("the paired and unpaired A3M blocks describe different queries");
    size_t total = 0;
    for (int r = 0; r < pr.depth(); ++r) total += 3 + pr.desc(r).size() + pr.raw(r).size();
    for (int r = 1; r < ur.depth(); ++r) total += 3 + ur.desc(r).size() + ur.raw(r).size();
    std::string out;
    out.reserve(total);
    for (int r = 0; r < pr.depth(); ++r) {
      out.push_back('>'); out.append(pr.desc(r)); out.push_back('\n'); out.append(pr.raw(r)); out.push_back('\n');
    }
    for (int r = 1; r < ur.depth(); ++r) {
      out.push_back('>'); out.append(ur.desc(r)); out.push_back('\n'); out.append(ur.raw(r)); out.push_back('\n');
    }
    return out;
  }
  A3m p = parseA3m(pairedText), u = parseA3m(unpairedText);
  if (p.sequences[0] != u.sequences[0]) throw std::runtime_error("the paired and unpaired A3M blocks describe different queries");
  std::string out;
  for (size_t r = 0; r < p.raw.size(); ++r) out += (out.empty() ? "" : "\n") + (">" + p.descriptions[r]) + "\n" + p.raw[r];
  for (size_t r = 1; r < u.raw.size(); ++r) out += "\n>" + u.descriptions[r] + "\n" + u.raw[r];
  return out + "\n";
}
inline std::string deduplicateUnpairedAgainstPaired(const std::string& unpairedText, const std::string& pairedText) {
  if (pairedText.empty()) return unpairedText;
  detail::RawA3m pr, ur;
  if (detail::tryParseA3mRaw(pairedText, false, pr, 8) && detail::tryParseA3mRaw(unpairedText, false, ur, 8)) {
    const auto kept = search_detail::dedupUnpairedRows(ur, &pr, -1);
    size_t total = 0;
    for (int r : kept) total += 3 + ur.desc(r).size() + ur.raw(r).size();
    std::string out;
    out.reserve(total);
    for (int r : kept) {
      out.push_back('>'); out.append(ur.desc(r)); out.push_back('\n'); out.append(ur.raw(r)); out.push_back('\n');
    }
    return out;
  }
  A3m p = parseA3m(pairedText), u = parseA3m(unpairedText);
  std::set<std::string> seen(p.sequences.begin(), p.sequences.end());
  std::string out;
  for (size_t r = 0; r < u.raw.size(); ++r) {
    if (r > 0 && seen.count(u.sequences[r])) continue;
    out += (out.empty() ? "" : "\n") + (">" + u.descriptions[r]) + "\n" + u.raw[r];
  }
  return out + "\n";
}

// cropA3mRows / nonGappedRows / MULTIMER_MSA_CROP (shared/input/chains.js): AF-Multimer's crop_chains
const int MULTIMER_MSA_CROP = 2048;
inline std::string cropA3mRows(const std::string& text, int rows) {
  detail::RawA3m raw;
  if (detail::tryParseA3mRaw(text, false, raw, 8)) {
    const int n = std::min(std::max(rows, 0), raw.depth());
    if (n == 0) return "\n";
    size_t total = 0;
    for (int r = 0; r < n; ++r) total += 3 + raw.desc(r).size() + raw.raw(r).size();
    std::string out;
    out.reserve(total);
    for (int r = 0; r < n; ++r) {
      out.push_back('>'); out.append(raw.desc(r)); out.push_back('\n'); out.append(raw.raw(r)); out.push_back('\n');
    }
    return out;
  }
  A3m a = parseA3m(text);
  std::string out;
  for (size_t r = 0; r < std::min((size_t)std::max(rows, 0), a.raw.size()); ++r)
    out += (out.empty() ? "" : "\n") + (">" + a.descriptions[r]) + "\n" + a.raw[r];
  return out + "\n";
}
inline int nonGappedRows(const std::string& text) {
  detail::RawA3m raw;
  if (detail::tryParseA3mRaw(text, false, raw, 8)) {
    int n = 0;
    for (int r = 0; r < raw.depth(); ++r) if (search_detail::isNonGappedRaw(raw.raw(r))) ++n;
    return n;
  }
  A3m a = parseA3m(text);
  int n = 0;
  for (auto& s : a.sequences) if (s.find_first_not_of('-') != std::string::npos) ++n;
  return n;
}

// "monomer" (block-diagonal), "multimer" (dense within an entity), or an AF3 family (row by row)
inline std::string mergeFor(const std::string& model, const std::vector<std::string>& texts) {
  if (model == "monomer") return mergeUnpairedChainA3ms(texts);
  if (model == "multimer") return mergeChainA3ms(texts);
  return mergeRowAlignedChainA3ms(texts);
}

struct Merged { std::string a3m; bool hasPaired = false; std::string paired, unpaired, unpairedProfile; };
template <class PairedAt>
inline Merged mergeByChain(const std::vector<std::string>& chainA3ms, const std::string& model,
                           bool hasPairing, PairedAt pairedAt, bool wantSplitBlocks = true) {
  Merged m;
  m.hasPaired = hasPairing && model != "monomer";
  const bool crop = model == "multimer";      // (the JavaScript's graphFamily(model) === "multimer")
  const size_t nChains = chainA3ms.size();
  // Fast single-pass path via detail::RawA3m: parses each chain and paired A3M once instead of up to 8x,
  // avoiding per-row std::vector<int> deletion allocations and intermediate string serializations.
  if (nChains > 0) {
    std::vector<detail::RawA3m> uRaw;
    std::vector<uint8_t> uOk;
    detail::parseRawChainsParallel(chainA3ms, false, uRaw, uOk);
    bool fastOk = true;
    for (uint8_t f : uOk) if (!f) { fastOk = false; break; }
    std::vector<detail::RawA3m> pRaw;
    if (fastOk && m.hasPaired) {
      pRaw.resize(nChains);
      for (size_t c = 0; c < nChains; ++c) {
        const auto& full = pairedAt(c);
        if (full.empty() || !detail::tryParseA3mRaw(full, false, pRaw[c], 8)) { fastOk = false; break; }
      }
    }
    if (fastOk) {
      if (m.hasPaired) {
        if (search_detail::stripJoinedQuery(pRaw) != search_detail::stripJoinedQuery(uRaw))
          throw std::runtime_error("the paired and unpaired A3M blocks describe different queries");
      }
      if (wantSplitBlocks) search_detail::appendForRaw(m.unpairedProfile, model, uRaw, nullptr, true);
      std::vector<int> pLimits(nChains, 0);
      std::vector<std::vector<int>> uKeep(nChains);
      for (size_t c = 0; c < nChains; ++c) {
        int used = 1;
        if (m.hasPaired) {
          const int pLim = crop ? std::min(pRaw[c].depth(), MULTIMER_MSA_CROP / 2) : pRaw[c].depth();
          pLimits[c] = pLim;
          if (crop) {
            used = 0;
            for (int r = 0; r < pLim; ++r) if (search_detail::isNonGappedRaw(pRaw[c].raw(r))) ++used;
          }
          const int uCap = crop ? 1 + std::max(0, MULTIMER_MSA_CROP - used) : -1;
          uKeep[c] = search_detail::dedupUnpairedRows(uRaw[c], &pRaw[c], uCap);
        } else {
          const int uCap = crop ? 1 + std::max(0, MULTIMER_MSA_CROP - used) : -1;
          uKeep[c] = search_detail::dedupUnpairedRows(uRaw[c], nullptr, uCap);
        }
      }
      if (wantSplitBlocks) {
        if (m.hasPaired) search_detail::appendRowAlignedRaw(m.paired, pRaw, nullptr, &pLimits, true);
        search_detail::appendForRaw(m.unpaired, model, uRaw, &uKeep, true);
        if (m.hasPaired) {
          const size_t nl1 = m.unpaired.find('\n');
          const size_t nl2 = nl1 != std::string::npos ? m.unpaired.find('\n', nl1 + 1) : std::string::npos;
          const size_t tailOff = nl2 != std::string::npos ? nl2 + 1 : m.unpaired.size();
          m.a3m.reserve(m.paired.size() + (m.unpaired.size() - tailOff));
          m.a3m.append(m.paired);
          m.a3m.append(m.unpaired, tailOff, std::string::npos);
        } else {
          m.a3m = m.unpaired;
        }
      } else {
        if (m.hasPaired) {
          search_detail::appendRowAlignedRaw(m.a3m, pRaw, nullptr, &pLimits, true);
          search_detail::appendForRaw(m.a3m, model, uRaw, &uKeep, false);
        } else {
          search_detail::appendForRaw(m.a3m, model, uRaw, &uKeep, true);
        }
      }
      return m;
    }
  }
  m.unpairedProfile = mergeFor(model, chainA3ms);
  std::vector<std::string> paired, dedup;
  for (size_t c = 0; c < chainA3ms.size(); ++c) {
    int used = 1;
    if (m.hasPaired) {
      // Deduplicate against all paired rows, but charge only retained non-gap rows to this copy's crop.
      const auto& full = pairedAt(c);
      dedup.push_back(deduplicateUnpairedAgainstPaired(chainA3ms[c], full));
      paired.push_back(crop ? cropA3mRows(full, MULTIMER_MSA_CROP / 2) : full);
      if (crop) used = nonGappedRows(paired.back());
    } else dedup.push_back(chainA3ms[c]);
    if (crop) dedup.back() = cropA3mRows(dedup.back(), 1 + std::max(0, MULTIMER_MSA_CROP - used));
  }
  if (m.hasPaired) m.paired = mergeRowAlignedChainA3ms(paired);
  m.unpaired = mergeFor(model, dedup);
  m.a3m = m.hasPaired ? concatenateA3mBlocks(m.paired, m.unpaired) : m.unpaired;
  return m;
}

// Automatic search shares the result of a single search across all copies of a sequence.
inline Merged mergeSearchedChains(const std::vector<std::string>& sequences, const std::vector<std::string>& chainA3ms,
                                  const std::map<std::string, std::string>& pairedA3ms, const std::string& model) {
  return mergeByChain(chainA3ms, model, !pairedA3ms.empty(),
                      [&](size_t c) -> const std::string& { return pairedA3ms.at(sequences[c]); });
}

struct ComplexSearched { Merged merged; Hits hits; std::vector<std::string> chainA3ms; };
// generateMmseqs2ComplexMsa: each distinct chain searched once, paired when the model reads pairs
// (a sequence in noMsa keeps its own row alone, and is sent only where template hits are wanted)
inline ComplexSearched searchComplex(const std::vector<std::string>& values, const std::string& model,
                                     const std::function<void(const std::string&)>& say,
                                     const std::set<std::string>& noMsa = {}, bool wantHits = false) {
  if (values.size() < 2) throw std::runtime_error("a complex MSA requires at least two chain sequences");
  std::vector<std::string> sequences, unique;
  for (auto& v : values) sequences.push_back(normalizedSequence(v));
  for (auto& s : sequences) if (!noMsa.count(s) && std::find(unique.begin(), unique.end(), s) == unique.end()) unique.push_back(s);
  std::map<std::string, Searched> bySequence;
  for (auto& s : noMsa) bySequence[s] = {">101\n" + s + "\n", wantHits ? searchOne(s, say).hits : Hits{}};
  for (size_t i = 0; i < unique.size(); ++i)
    bySequence[unique[i]] = searchOne(unique[i], [&](const std::string& m) { say("chain search " + std::to_string(i + 1) + " of " + std::to_string(unique.size()) + ": " + m); });
  ComplexSearched out;
  for (auto& s : sequences) out.chainA3ms.push_back(bySequence[s].a3m);
  std::map<std::string, std::string> paired;
  if (model != "monomer" && unique.size() > 1) {
    auto list = searchPaired(unique, [&](const std::string& m) { say("paired search: " + m); });
    for (size_t i = 0; i < unique.size(); ++i) paired[unique[i]] = list[i];
    for (auto& s : noMsa) paired[s] = bySequence[s].a3m;
  }
  out.merged = mergeSearchedChains(sequences, out.chainA3ms, paired, model);
  for (size_t i = 0; i < sequences.size(); ++i) {
    auto& h = bySequence[sequences[i]].hits;
    out.hits[(int)i] = h.count(0) ? h.at(0) : std::vector<Hit>{};
  }
  return out;
}

}  // namespace lf::search
