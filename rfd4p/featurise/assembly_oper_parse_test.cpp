// Standalone ASan/UBSan regression for strict transform parsing in biologicalAssemblyOne().
// Build and run from repository root:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/featurise rfd4p/featurise/assembly_oper_parse_test.cpp -o /tmp/assembly_oper_parse_test && /tmp/assembly_oper_parse_test
#include <atoms.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace {

rfd4p::atoms::AtomArray oneAtom() {
  rfd4p::atoms::AtomArray a;
  a.site.n = 1;
  a.site.chainId = {"A"};
  a.site.resName = {"ALA"};
  a.site.atomName = {"CA"};
  a.site.element = {"C"};
  a.site.labelAltId = {"."};
  a.site.insCode = {""};
  a.site.labelEntityId = {1};
  a.site.resId = {1};
  a.site.authSeqId = {1};
  a.site.atomId = {1};
  a.site.charge = {0};
  a.site.hetero = {0};
  a.site.x = {2.0};
  a.site.y = {3.0};
  a.site.z = {4.0};
  a.site.occupancy = {1.0};
  a.site.bFactor = {20.0};
  a.site.atomicNumber = {6};
  a.site.chainType = {rfd4p::tables::TT_PROTEIN};
  a.site.isPolymer = {1};
  a.site.isAromatic = {0};
  a.site.isLeavingAtom = {0};
  a.site.chemCompType = {"L-PEPTIDE LINKING"};
  a.ids = rfd4p::cif::computeIds(a.site, a.bonds);
  return a;
}

rfd4p::cif::Block makeBlock(const std::string& m11 = "1", const std::string& m12 = "0",
                            const std::string& m13 = "0", const std::string& m21 = "0",
                            const std::string& m22 = "1", const std::string& m23 = "0",
                            const std::string& m31 = "0", const std::string& m32 = "0",
                            const std::string& m33 = "1", const std::string& v1 = "1.5",
                            const std::string& v2 = "-2.0", const std::string& v3 = "3.25",
                            bool omitV3 = false, bool addUnusedBadOp = false,
                            bool addDupBadOp1 = false) {
  rfd4p::cif::Block b;
  b["pdbx_struct_assembly_gen"]["assembly_id"] = {"1"};
  b["pdbx_struct_assembly_gen"]["oper_expression"] = {"1"};
  b["pdbx_struct_assembly_gen"]["asym_id_list"] = {"A"};
  auto& op = b["pdbx_struct_oper_list"];
  op["id"] = {"1"};
  op["matrix[1][1]"] = {m11}; op["matrix[1][2]"] = {m12}; op["matrix[1][3]"] = {m13};
  op["matrix[2][1]"] = {m21}; op["matrix[2][2]"] = {m22}; op["matrix[2][3]"] = {m23};
  op["matrix[3][1]"] = {m31}; op["matrix[3][2]"] = {m32}; op["matrix[3][3]"] = {m33};
  op["vector[1]"] = {v1}; op["vector[2]"] = {v2};
  if (!omitV3) op["vector[3]"] = {v3};
  auto pushRow = [&](const std::string& id, const std::string& bad11) {
    op["id"].push_back(id);
    op["matrix[1][1]"].push_back(bad11); op["matrix[1][2]"].push_back("0"); op["matrix[1][3]"].push_back("0");
    op["matrix[2][1]"].push_back("0"); op["matrix[2][2]"].push_back("1"); op["matrix[2][3]"].push_back("0");
    op["matrix[3][1]"].push_back("0"); op["matrix[3][2]"].push_back("0"); op["matrix[3][3]"].push_back("1");
    op["vector[1]"].push_back("0"); op["vector[2]"].push_back("0");
    if (!omitV3) op["vector[3]"].push_back("0");
  };
  if (addUnusedBadOp) pushRow("2", "?");
  if (addDupBadOp1) pushRow("1", "abc");
  return b;
}

void expectStop(const rfd4p::cif::Block& block, const char* needle, const char* label) {
  int fds[2];
  assert(pipe(fds) == 0);
  pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    close(fds[0]);
    dup2(fds[1], STDERR_FILENO);
    close(fds[1]);
    (void)rfd4p::atoms::biologicalAssemblyOne(oneAtom(), block);
    _exit(0);
  }
  close(fds[1]);
  std::string err;
  char buf[512];
  ssize_t n;
  while ((n = read(fds[0], buf, sizeof(buf))) > 0) err.append(buf, (size_t)n);
  close(fds[0]);
  int st = 0;
  assert(waitpid(pid, &st, 0) == pid);
  if (!(WIFEXITED(st) && WEXITSTATUS(st) == 1 && err.find(needle) != std::string::npos)) {
    fprintf(stderr, "%s failed: status=%d stderr=%s\n", label, st, err.c_str());
    assert(false);
  }
}

}  // namespace

int main() {
  // Positive 1: valid transform shifts coordinates cleanly.
  {
    auto out = rfd4p::atoms::biologicalAssemblyOne(oneAtom(), makeBlock());
    assert(out.n() == 1);
    assert(std::fabs(out.site.x[0] - 3.5) < 1e-12);
    assert(std::fabs(out.site.y[0] - 1.0) < 1e-12);
    assert(std::fabs(out.site.z[0] - 7.25) < 1e-12);
  }
  // Positive 2: unused operator with "?" is ignored.
  {
    auto out = rfd4p::atoms::biologicalAssemblyOne(
        oneAtom(), makeBlock("1", "0", "0", "0", "1", "0", "0", "0", "1", "0", "0", "0", false, true));
    assert(out.n() == 1);
    assert(std::fabs(out.site.x[0] - 2.0) < 1e-12);
  }
  // Positive 3: a number with its uncertainty in brackets, as CIF writes one.
  {
    auto out = rfd4p::atoms::biologicalAssemblyOne(
        oneAtom(), makeBlock("1.000(2)", "0", "0", "0", "1", "0", "0", "0", "1", "1.5(3)", "-20.(1)e-1", "3.25"));
    assert(std::fabs(out.site.x[0] - 3.5) < 1e-12);
    assert(std::fabs(out.site.y[0] - 1.0) < 1e-12);
  }
  expectStop(makeBlock("1.0(x)"), "has invalid matrix[1][1]: '1.0(x)'", "matrix bad uncertainty");
  expectStop(makeBlock("1(2)3"), "has invalid matrix[1][1]: '1(2)3'", "matrix digits after uncertainty");
  expectStop(makeBlock("1(2).3"), "has invalid matrix[1][1]: '1(2).3'", "matrix point after uncertainty");
  expectStop(makeBlock("0x1p2"), "has invalid matrix[1][1]: '0x1p2'", "matrix hexadecimal");
  expectStop(makeBlock("(4)"), "has invalid matrix[1][1]: '(4)'", "matrix uncertainty alone");
  // Refusals: malformed, missing, non-finite, trailing/leading junk, empty, and last-row-wins duplicate.
  expectStop(makeBlock("abc"), "has invalid matrix[1][1]: 'abc'", "matrix abc");
  expectStop(makeBlock("1", "0", "0", "0", "1", "?"), "has invalid matrix[2][3]: '?'", "matrix ?");
  expectStop(makeBlock("1", "0", "0", "0", "1", "0", "."), "has invalid matrix[3][1]: '.'", "matrix .");
  expectStop(makeBlock("1", "1.0xyz"), "has invalid matrix[1][2]: '1.0xyz'", "matrix trailing");
  expectStop(makeBlock(" 1"), "has invalid matrix[1][1]: ' 1'", "matrix leading space");
  expectStop(makeBlock("1", "0", "0", "0", "NaN"), "has invalid matrix[2][2]: 'NaN'", "matrix NaN");
  expectStop(makeBlock("1", "0", "0", "0", "1", "0", "0", "0", "1e500"), "has invalid matrix[3][3]: '1e500'", "matrix overflow");
  expectStop(makeBlock("1", "0", "0", "0", "1", "0", "0", "0", "1", "0", "abc"), "has invalid vector[2]: 'abc'", "vector abc");
  expectStop(makeBlock("1", "0", "0", "0", "1", "0", "0", "0", "1", "0", "0", "0", true), "is missing vector[3]", "missing vector[3]");
  expectStop(makeBlock(""), "has invalid matrix[1][1]: ''", "matrix empty");
  expectStop(makeBlock("1", "0", "0", "0", "1", "0", "0", "0", "1", "   "), "has invalid vector[1]: '   '", "vector spaces");
  expectStop(makeBlock("1", "0", "0", "0", "1", "0", "0", "0", "1", "0", "0", "0", false, false, true),
             "has invalid matrix[1][1]: 'abc'", "dup op 1 last-row-wins");
  // Valid subnormal float must not be falsely rejected by ERANGE.
  {
    auto out = rfd4p::atoms::biologicalAssemblyOne(
        oneAtom(), makeBlock("1", "0", "0", "0", "1", "0", "0", "0", "1", "1e-310", "0", "0"));
    assert(out.n() == 1 && std::isfinite(out.site.x[0]));
  }
  puts("assembly_oper_parse_test: ok");
  return 0;
}
