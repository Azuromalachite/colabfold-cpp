// The CUDA ports link standalone.o. Give the command-line tools the same compiled front end.
// Include standalone first so its process settings and flags have the port's usual defaults.
// There is no global main in this object. The small tool entry point lives in tool_main.cpp.
#include "standalone.cpp"
#define LF_FEATURISE_TOOLS_OBJECT 1
#include "featurise.cpp"
#undef LF_FEATURISE_TOOLS_OBJECT
