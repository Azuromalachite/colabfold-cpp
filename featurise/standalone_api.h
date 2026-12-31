// The one declaration a port's .cu needs to run as a standalone command (cpp/featurise/standalone.cpp, compiled by
// g++ exactly as the featuriser binary is and linked in): `port` is "af3", "af2", "ef2" or "bioemu2", `fold` the port's
// own main over a featurised input directory. See cpp/featurise/standalone.h.
#pragma once
#include <functional>
#include "confidence_mode.h"
#include <string>
namespace lf::standalone {
int main(const char* port, int argc, char** argv, int (*fold)(int, char**));
inline bool AF2_DROPOUT = false;   // set by an AF2 port that implements inference-time dropout
inline bool AF3_SAMPLE_CAP = false;  // set by an AF3 backend implementing --max-parallel-samples
inline bool BOLTZ2_METHOD = false;  // set by a backend consuming batch.method in its Boltz-2 embedding
inline bool WIDE_TOKENS = false;
// Whether this process's own featuriser has ended. A port waiting for its input asks BEFORE it looks for model.idx and
// model.failed: ended and neither there, the input was removed, and waiting on would be for ever. False where the input is
// another process's (a second GPU's rank, a featurised directory still being written).
bool inputMade();
// The job queue a --batch made for its own server, before the server starts: gone when the server first looks is removed,
// where another process's --serve directory may be made later.
inline std::string OWN_QUEUE;
// Boltz-2's affinity pass (cpp/featurise/boltz_affinity.h): the input folded in `first` featurised again, cropped around
// `binder` from the first fold's best sample (`coords`, float32 tokens x dense x 3), from the flags its featurisation
// recorded there (affinity.args: any featurisation given --affinity writes it) - so a cold fold, a resident server and a
// featurised directory all take the pass. Returns the directory it wrote; throws, naming why, where it cannot. With no
// `coords` it featurises nothing: it only checks that `first` can take the pass for `binder` (before the first fold).
std::string affinityFeaturise(const std::string& first, const std::string& coords, const std::string& binder);
}
