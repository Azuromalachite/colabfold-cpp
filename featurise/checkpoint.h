// Which checkpoint a model directory holds (af3-any-model's published file):
// the native loader's findBlob rule (one *.bin.zst, or the one its .source names), shared by every featuriser.
#pragma once

#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace lf {

// the selected checkpoint's path in `dir` (one *.bin.zst, or the one its .source names); throws when it selects none
inline std::string checkpointPath(const std::string& dir) {
  std::vector<std::string> found;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.size() > 8 && !n.compare(n.size() - 8, 8, ".bin.zst")) found.push_back(n);
    }
    closedir(d);
  }
  if (found.size() > 1) {
    std::ifstream src(dir + "/.source");
    std::string url((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
    while (!url.empty() && (url.back() == '\n' || url.back() == '\r' || url.back() == ' ')) url.pop_back();
    const std::string named = url.substr(url.rfind('/') + 1);
    for (const std::string& n : found) if (n == named) { found = {n}; break; }
  }
  if (found.size() != 1)
    throw std::runtime_error(dir + " holds " + (found.empty() ? "no *.bin.zst" : "more than one *.bin.zst") +
                             "; select one checkpoint with .source");
  return dir + "/" + found[0];
}

// the checkpoint's file name with its storage suffix gone (`model_1_multimer_v3`, `esmfold2_lm600m`): the
// selected file, a symlink's target included
inline std::string checkpointName(const std::string& dir) {
  const std::string selected = checkpointPath(dir);
  char* real = realpath(selected.c_str(), nullptr);
  const std::string path = real ? real : selected;
  free(real);
  std::string base = path.substr(path.rfind('/') + 1);
  if (base.size() <= 8 || base.compare(base.size() - 8, 8, ".bin.zst"))
    throw std::runtime_error(path + ": a selected checkpoint must end in .bin.zst");
  base.resize(base.size() - 8);
  for (const char* s : {".int8", ".fp16", ".bf16"}) {
    size_t n = std::string(s).size();
    if (base.size() > n && !base.compare(base.size() - n, n, s)) { base.resize(base.size() - n); break; }
  }
  return base;
}

}  // namespace lf
