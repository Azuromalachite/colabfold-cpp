// Offline regression test for AF2 CLI / template flag safety in featurise/af2_export.h:
//   1. --a3m=<file> --template=<file> without --sequence decodes monomer query from F.aatype
//      instead of throwing "template 0: no query chain 0" (while keeping output_residue_index
//      omitted and still refusing out-of-range @1 or complex A3M without --sequence).
//   2. --paired-a3m with more comma-separated entries than chains is refused instead of silently
//      dropping trailing entries.
//   3. Duplicate identical --template=X --template=X flags are refused instead of silently
//      collapsing to a single template slot (while --template=X,X in one flag still yields 2 slots).
//
// Compile & run:
//   g++ -O2 -std=c++20 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -pthread -I featurise featurise/af2_template_cli_safety_test.cpp -ldl -o /tmp/af2_template_cli_safety_test && /tmp/af2_template_cli_safety_test
#include "af2_export.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

bool throwsWith(const std::function<void()>& fn, const char* substr, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string what = e.what();
    if (!substr || what.find(substr) != std::string::npos) return true;
    std::fprintf(stderr, "FAIL (%s): unexpected error \"%s\" (expected substring \"%s\")\n",
                 label, what.c_str(), substr);
    ++gFailed;
    return false;
  }
  std::fprintf(stderr, "FAIL (%s): expected exception containing \"%s\" but succeeded\n",
               label, substr ? substr : "");
  ++gFailed;
  return false;
}

void writeFile(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + p.string());
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
  if (!out) throw std::runtime_error("failed writing " + p.string());
}

const lf::Entries::E* findEntry(const lf::Entries& e, const std::string& name) {
  for (const auto& entry : e.list) {
    if (entry.name == name) return &entry;
  }
  return nullptr;
}

bool entryBytesEqual(const lf::Entries& a, const lf::Entries& b, const std::string& name) {
  const lf::Entries::E* ea = findEntry(a, name);
  const lf::Entries::E* eb = findEntry(b, name);
  if (!ea || !eb) return false;
  if (ea->kind != eb->kind || ea->size() != eb->size()) return false;
  if (ea->size() == 0) return true;
  return std::memcmp(ea->data(), eb->data(), ea->bytes()) == 0;
}

bool hasMeta(const lf::Entries& e, const std::string& name, const std::string& expected) {
  for (const auto& entry : e.list) {
    if (entry.kind == 'm' && entry.name == name && entry.value == expected) return true;
  }
  return false;
}

}  // namespace

int main() {
  const fs::path origCwd = fs::current_path();
  const fs::path tmp = fs::temp_directory_path() / ("af2_tpl_cli_safety_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp / "w_mono");
  fs::create_directories(tmp / "w_multi");
  fs::current_path(tmp);
  struct Cleanup {
    fs::path cwd;
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::current_path(cwd, ec);
      fs::remove_all(dir, ec);
    }
  } cleanup{origCwd, tmp};

  writeFile("w_mono/model.idx", "m meta/multimer 0\n");
  writeFile("w_mono/model.bin", "");
  writeFile("w_multi/model.idx", "m meta/multimer 1\n");
  writeFile("w_multi/model.bin", "");

  const std::string tpl1 = "tpl1.cif";
  writeFile(tpl1,
            "data_tpl1\nloop_\n"
            "_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
            "_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "CA GLY A 1 1.0 2.0 3.0\n"
            "CA SER A 2 4.0 5.0 6.0\n"
            "CA ALA A 3 7.0 8.0 9.0\n#\n");
  const std::string tpl2 = "tpl2.cif";
  writeFile(tpl2,
            "data_tpl2\nloop_\n"
            "_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
            "_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "CA GLY A 1 2.0 3.0 4.0\n"
            "CA SER A 2 5.0 6.0 7.0\n"
            "CA ALA A 3 8.0 9.0 10.0\n#\n");

  const std::string monoA3m = "mono.a3m";
  writeFile(monoA3m, ">query\nGSA\n>hit1\nGTA\n");

  const std::string monoXA3m = "mono_x.a3m";
  writeFile(monoXA3m, ">query\nGXA\n>hit1\nGSA\n");

  const std::string complexA3m = "complex.a3m";
  writeFile(complexA3m, "#2,2\t1,1\n>101\t102\nGSAG\n");

  const std::string chainA = "a.a3m";
  const std::string chainB = "b.a3m";
  const std::string pairA = "pa.a3m";
  const std::string pairB = "pb.a3m";
  const std::string pairExtra = "pc.a3m";
  writeFile(chainA, ">q\nGS\n>h\nGT\n");
  writeFile(chainB, ">q\nAC\n>h\nAD\n");
  writeFile(pairA, ">q\nGS\n>h\nAS\n");
  writeFile(pairB, ">q\nAC\n>h\nSC\n");
  writeFile(pairExtra, ">q\nVV\n>h\nVI\n");

  const std::string wMono = "--weights=w_mono";
  const std::string wMulti = "--weights=w_multi";
  const std::string outArg = "out";

  // --- Bug 1: --a3m=<file> --template=<file> without --sequence ---
  {
    const auto ref = lf::exportAf2(lf::Args({
        outArg, wMono, "--recycles=0", "--sequence=GSA",
        "--a3m=" + monoA3m, "--template=" + tpl1 + ":A@0"}));
    try {
      const auto a3mOnly = lf::exportAf2(lf::Args({
          outArg, wMono, "--recycles=0",
          "--a3m=" + monoA3m, "--template=" + tpl1 + ":A@0"}));
      check(hasMeta(a3mOnly.entries, "meta/templates", "1"), "Bug1: meta/templates == 1");
      check(entryBytesEqual(a3mOnly.entries, ref.entries, "t/aatype"), "Bug1: t/aatype parity with --sequence");
      check(entryBytesEqual(a3mOnly.entries, ref.entries, "t/positions"), "Bug1: t/positions parity with --sequence");
      check(entryBytesEqual(a3mOnly.entries, ref.entries, "t/mask"), "Bug1: t/mask parity with --sequence");
      check(findEntry(a3mOnly.entries, "output_residue_index") == nullptr,
            "Bug1: --a3m alone still omits output_residue_index");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL (Bug1 --a3m + --template without --sequence): %s\n", e.what());
      ++gFailed;
    }

    // Shorthand without @0 also works on --a3m alone.
    try {
      const auto shorthand = lf::exportAf2(lf::Args({
          outArg, wMono, "--recycles=0",
          "--a3m=" + monoA3m, "--template=" + tpl1 + ":A"}));
      check(entryBytesEqual(shorthand.entries, ref.entries, "t/aatype"), "Bug1: shorthand :A t/aatype parity");
      check(entryBytesEqual(shorthand.entries, ref.entries, "t/positions"), "Bug1: shorthand :A t/positions parity");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL (Bug1 shorthand :A): %s\n", e.what());
      ++gFailed;
    }

    // Monomer A3M containing unknown residue 'X' (aatype == 20) decodes cleanly.
    const auto refX = lf::exportAf2(lf::Args({
        outArg, wMono, "--recycles=0", "--sequence=GXA",
        "--a3m=" + monoXA3m, "--template=" + tpl1 + ":A@0"}));
    try {
      const auto a3mOnlyX = lf::exportAf2(lf::Args({
          outArg, wMono, "--recycles=0",
          "--a3m=" + monoXA3m, "--template=" + tpl1 + ":A@0"}));
      check(entryBytesEqual(a3mOnlyX.entries, refX.entries, "t/aatype"), "Bug1: X residue t/aatype parity");
      check(entryBytesEqual(a3mOnlyX.entries, refX.entries, "t/positions"), "Bug1: X residue t/positions parity");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL (Bug1 --a3m with X): %s\n", e.what());
      ++gFailed;
    }

    // Multimer checkpoint with monomer --a3m alone + --template also works.
    const auto refMulti = lf::exportAf2(lf::Args({
        outArg, wMulti, "--recycles=0", "--sequence=GSA",
        "--a3m=" + monoA3m, "--template=" + tpl1 + ":A@0"}));
    try {
      const auto a3mOnlyMulti = lf::exportAf2(lf::Args({
          outArg, wMulti, "--recycles=0",
          "--a3m=" + monoA3m, "--template=" + tpl1 + ":A@0"}));
      check(entryBytesEqual(a3mOnlyMulti.entries, refMulti.entries, "t/aatype"), "Bug1: multimer ckpt t/aatype parity");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL (Bug1 multimer ckpt): %s\n", e.what());
      ++gFailed;
    }

    // Out-of-range query chain @1 on monomer --a3m alone is still refused.
    throwsWith([&] {
      (void)lf::exportAf2(lf::Args({
          outArg, wMono, "--recycles=0",
          "--a3m=" + monoA3m, "--template=" + tpl1 + ":A@1"}));
    }, "no query chain 1", "Bug1: @1 still refused on monomer --a3m");

    // Complex ColabFold A3M without --sequence is still refused.
    throwsWith([&] {
      (void)lf::exportAf2(lf::Args({
          outArg, wMulti, "--recycles=0",
          "--a3m=" + complexA3m, "--template=" + tpl1 + ":A@0"}));
    }, "complex's alignment", "Bug1: complex A3M without --sequence still refused");
  }

  // --- Bug 2: --paired-a3m with extra comma-separated entries ---
  {
    const std::string twoA3m = "--a3m=" + chainA + "," + chainB;

    // Extra 3rd path for 2 chains must throw.
    throwsWith([&] {
      (void)lf::exportAf2(lf::Args({
          outArg, wMulti, "--recycles=0", "--sequence=GS:AC", twoA3m,
          "--paired-a3m=" + pairA + "," + pairB + "," + pairExtra}));
    }, "paired alignments", "Bug2: 3 paired entries for 2 chains refused");

    // Trailing comma yielding 3 entries (3rd empty) for 2 chains must throw.
    throwsWith([&] {
      (void)lf::exportAf2(lf::Args({
          outArg, wMulti, "--recycles=0", "--sequence=GS:AC", twoA3m,
          "--paired-a3m=" + pairA + "," + pairB + ","}));
    }, "paired alignments", "Bug2: trailing comma 3rd paired entry for 2 chains refused");

    // 2 paired entries for 1 chain must throw.
    throwsWith([&] {
      (void)lf::exportAf2(lf::Args({
          outArg, wMulti, "--recycles=0", "--sequence=GS", "--a3m=" + chainA,
          "--paired-a3m=" + pairA + "," + pairB}));
    }, "paired alignments", "Bug2: 2 paired entries for 1 chain refused");

    // Positive controls: omitted --paired-a3m, 2-for-2, and 1-for-1 all succeed.
    try {
      (void)lf::exportAf2(lf::Args({outArg, wMulti, "--recycles=0", "--sequence=GS:AC", twoA3m}));
      (void)lf::exportAf2(lf::Args({outArg, wMulti, "--recycles=0", "--sequence=GS:AC", twoA3m,
                                    "--paired-a3m=" + pairA + "," + pairB}));
      (void)lf::exportAf2(lf::Args({outArg, wMulti, "--recycles=0", "--sequence=GS",
                                    "--a3m=" + chainA, "--paired-a3m=" + pairA}));
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL (Bug2 positive controls): %s\n", e.what());
      ++gFailed;
    }
  }

  // --- Bug 3: duplicate identical --template=X --template=X ---
  {
    const std::string t1 = tpl1 + ":A@0";
    const std::string t2 = tpl2 + ":A@0";

    // Identical duplicate --template=X --template=X must be refused.
    throwsWith([&] {
      (void)lf::af2TemplateSpecs(lf::Args({"--template=" + t1, "--template=" + t1}));
    }, "given twice", "Bug3: af2TemplateSpecs identical duplicate --template");

    throwsWith([&] {
      (void)lf::exportAf2(lf::Args({
          outArg, wMono, "--recycles=0", "--sequence=GSA",
          "--template=" + t1, "--template=" + t1}));
    }, "given twice", "Bug3: exportAf2 identical duplicate --template");

    // Identical empty duplicate --template= --template= must also be refused.
    throwsWith([&] {
      (void)lf::af2TemplateSpecs(lf::Args({"--template=", "--template="}));
    }, "given twice", "Bug3: af2TemplateSpecs duplicate empty --template=");

    // Distinct duplicates and bare --template remain refused.
    throwsWith([&] {
      (void)lf::af2TemplateSpecs(lf::Args({"--template=" + t1, "--template=" + t2}));
    }, "given twice", "Bug3: distinct duplicate --template still refused");

    throwsWith([&] {
      (void)lf::af2TemplateSpecs(lf::Args({"--template"}));
    }, "takes a value", "Bug3: bare --template still refused");

    // Positive control: comma-separated duplicate in a SINGLE flag still yields 2 template slots.
    try {
      const auto specs = lf::af2TemplateSpecs(lf::Args({"--template=" + t1 + "," + t1}));
      check(specs.size() == 2 && specs[0] == t1 && specs[1] == t1,
            "Bug3: single comma-separated --template=X,X yields 2 slots");
      const auto dupSlot = lf::exportAf2(lf::Args({
          outArg, wMono, "--recycles=0", "--sequence=GSA",
          "--template=" + t1 + "," + t1}));
      check(hasMeta(dupSlot.entries, "meta/templates", "2"),
            "Bug3: exportAf2 --template=X,X exports meta/templates == 2");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL (Bug3 positive control --template=X,X): %s\n", e.what());
      ++gFailed;
    }
  }

  if (gFailed) {
    std::fprintf(stderr, "af2_template_cli_safety_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("af2_template_cli_safety_test: ok\n");
  return 0;
}
