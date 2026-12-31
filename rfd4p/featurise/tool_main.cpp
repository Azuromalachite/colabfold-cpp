// rfd4p-featurise's entry point. build.sh links it to the object cf-rfd4p links too (featurise.cpp without its main), so
// that the featuriser compiles once. featurise.cpp includes this file when it is compiled as a whole program.
#include <cstdio>
#include <exception>

namespace rfd4p { namespace featurise { int run(int argc, char** argv); } }

int main(int argc, char** argv) {
  try {
    return rfd4p::featurise::run(argc, argv);
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
