// Pure string checks for the Helico grouping rule. Expected results from
// difflib.SequenceMatcher(None, a, b).ratio() >= .95, with its default autojunk.
#include "helico_entities.h"
#include <cassert>
#include <string>

int main() {
  const std::string key = "0123456789!@#$%^&*()";
  assert(lf::helicoSameEntity(key, key));
  assert(lf::helicoSameEntity(key, "012345678?!@#$%^&*()"));  // 19/20
  assert(!lf::helicoSameEntity(key, "01234567?~!@#$%^&*()"));
  assert(lf::helicoSameEntity(key, key.substr(1)));
  assert(!lf::helicoSameEntity(key, key.substr(2)));

  // At 200 characters a frequent symbol cannot seed a block. The second
  // argument alone controls this heuristic, and existing blocks can extend.
  const std::string repeated(199, '0');
  assert(!lf::helicoSameEntity(repeated, "!" + repeated));
  assert(lf::helicoSameEntity("!" + repeated, repeated));
  assert(lf::helicoSameEntity(repeated, repeated + "!"));
}
