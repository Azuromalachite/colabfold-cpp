#pragma once
// The featurisers compile in several objects at once (standalone_tools.cpp and standalone_part1..4.cpp, each with its
// LF_FEAT_PART). All read the same headers; the body of a large function stands in one part only, and what it alone
// calls goes with it. Without LF_FEAT_PART (one-file programs, tests, other ports) these are inline functions as ever.
//     LF_PART_FN(2) int f(int x)
//     #if LF_PART_HAS(2)
//     { ... }
//     #else
//     ;
//     #endif
// (never a function that reads a variable of its own source file: each part has its own copy of those)
#ifdef LF_FEAT_PART
#define LF_PART_FN(n)
#define LF_PART_HAS(n) (LF_FEAT_PART == (n))
#else
#define LF_PART_FN(n) inline
#define LF_PART_HAS(n) 1
#endif
