// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Irelax relax/relax_io_test.cpp -o /tmp/relax_io_test && /tmp/relax_io_test
#include "relax.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

static void expectRejected(const std::string& text, const char* what) {
  pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    try {
      (void)omm_relax::readPdb(text);
    } catch (const std::exception&) {
      _exit(2);
    }
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  if (!WIFEXITED(status) || WEXITSTATUS(status) == 0) {
    std::fprintf(stderr, "expected clean rejection for %s (status=%d)\n", what, status);
    assert(false);
  }
}

int main() {
  // 1. PDB with NaN/Inf coordinates must be rejected instead of silently propagating NaN into relax.
  expectRejected(
      "ATOM      1  CA  ALA A   1         nan   0.000   0.000  1.00 50.00           C\n",
      "PDB NaN coordinate");
  expectRejected(
      "ATOM      1  CA  ALA A   1         inf   0.000   0.000  1.00 50.00           C\n",
      "PDB Inf coordinate");

  // 2. CRLF line endings + bare MODEL records on duplicate models.
  expectRejected(
      "MODEL\r\n"
      "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 50.00           C\r\n"
      "ENDMDL\r\n"
      "MODEL\r\n"
      "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 50.00           C\r\n"
      "ENDMDL\r\n",
      "duplicate bare MODEL records");

  // 3. Valid mmCIF _atom_site input is parsed directly by readPdb (in nm, first model only).
  const std::string cif =
      "data_test\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.auth_atom_id\n"
      "_atom_site.type_symbol\n"
      "_atom_site.auth_comp_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.B_iso_or_equiv\n"
      "_atom_site.pdbx_PDB_model_num\n"
      "ATOM CA C ALA A 1 10.0 20.0 30.0 75.5 1\n"
      "ATOM CA C ALA A 1 99.0 99.0 99.0 10.0 2\n"
      "#\n";
  auto s = omm_relax::readPdb(cif);
  assert(s.chains.size() == 1 && s.chains[0].size() == 1 && s.chains[0][0].atoms.size() == 1);
  const auto& a = s.chains[0][0].atoms[0];
  assert(a.name == "CA" && a.element == "C");
  assert(std::fabs(a.x[0] - 1.0) < 1e-9 && std::fabs(a.x[1] - 2.0) < 1e-9 && std::fabs(a.x[2] - 3.0) < 1e-9);
  assert(std::fabs(a.bfactor - 75.5) < 1e-9);

  // 4. Malformed mmCIF (non-finite coordinate or incomplete row) must be rejected.
  expectRejected(
      "data_bad\nloop_\n_atom_site.auth_atom_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "CA ALA A 1 nan 0.0 0.0\n",
      "mmCIF NaN coordinate");
  expectRejected(
      "data_bad\nloop_\n_atom_site.auth_atom_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
      "_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "CA ALA A 1 1.0\n",
      "mmCIF incomplete row");

  // 5. Malformed PDB B-factor must be rejected; blank B-factor stays 0.0.
  expectRejected(
      "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 42junk          N\n",
      "PDB malformed B-factor");
  {
    auto blankB = omm_relax::readPdb(
        "ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00                 N\n");
    assert(blankB.chains.size() == 1 && blankB.chains[0].size() == 1 && blankB.chains[0][0].atoms.size() == 1);
    assert(blankB.chains[0][0].atoms[0].bfactor == 0.0);
  }

  std::printf("relax_io_test: ok\n");
  return 0;
}
