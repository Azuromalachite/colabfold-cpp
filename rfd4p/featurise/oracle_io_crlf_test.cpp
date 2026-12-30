#include "../src/oracle.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

rfd4p::metrics::Array makeMinimalProteinDesign() {
  rfd4p::metrics::Array a;
  auto addAtom = [&](const char* atom, const char* elem, float x, float y, float z) {
    ++a.n;
    a.coord.push_back(x);
    a.coord.push_back(y);
    a.coord.push_back(z);
    a.resName.push_back("ALA");
    a.atomName.push_back(atom);
    a.element.push_back(elem);
    a.chainId.push_back("A");
    a.insCode.push_back("");
    a.chainIid.push_back("A_1");
    a.compType.push_back("L-PEPTIDE LINKING");
    a.cSeq.push_back("A");
    a.resId.push_back(1);
    a.tokenId.push_back(0);
    a.cSec.push_back(0);
    a.isPolymer.push_back(1);
    a.isProtein.push_back(1);
    a.atomize.push_back(0);
    a.crd.push_back(0);
    a.internal.push_back(0);
    a.hot.push_back(0);
    a.uii.push_back(0);
    a.hasInput.push_back(0);
    a.seqProb.push_back({});
    a.charge.push_back(0);
    a.coordGroup.push_back(0);
    a.molIid.push_back(0);
    a.molEntity.push_back(0);
    a.condAt.push_back(-1);
    a.crdsrc.push_back(0);
    a.grafted.push_back(0);
    a.pnUnit.push_back("A_1");
    a.crdValue.push_back({NAN, NAN, NAN});
    a.intCrd.push_back({NAN, NAN, NAN});
  };
  addAtom("N", "N", 0.0f, 0.0f, 0.0f);
  addAtom("CA", "C", 1.45f, 0.0f, 0.0f);
  addAtom("C", "C", 2.0f, 1.4f, 0.0f);
  addAtom("O", "O", 2.0f, 2.5f, 0.0f);
  return a;
}

void writeRaw(const fs::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f.write(s.data(), (std::streamsize)s.size());
}

void testReadComponentsCrlfAndEof(const fs::path& tmpDir) {
  // 1. CRLF line endings must register "LIG", not "LIG\r".
  {
    const fs::path p = tmpDir / "crlf_components.cif";
    writeRaw(p, "data_LIG\r\n_chem_comp.id LIG\r\n#\r\ndata_ATP  \r\n_chem_comp.id ATP\r\n");
    const auto comps = rfd4p::oracle::readComponents(p.string());
    check(comps.count("LIG") == 1, "readComponents registers CRLF data_LIG as 'LIG'");
    check(comps.count("LIG\r") == 0, "readComponents does not keep trailing '\\r' in key");
    check(comps.count("ATP") == 1, "readComponents trims trailing whitespace before CRLF");
  }
  // 2. Single-line EOF without trailing '\n' must register cleanly.
  {
    const fs::path p = tmpDir / "eof_components.cif";
    writeRaw(p, "data_NOEOL\r");
    const auto comps = rfd4p::oracle::readComponents(p.string());
    check(comps.count("NOEOL") == 1, "readComponents handles EOF without newline and trims '\\r'");
  }
}

void testRefoldDesignMkdirChecks(const fs::path& tmpDir) {
  const auto design = makeMinimalProteinDesign();
  const std::vector<std::string> tags = {"unconditional_refolding"};
  const rfd4p::metrics::Values prior;

  // 1. run.dir is an existing regular file -> mkdir fails with EEXIST + !S_ISDIR -> must refuse before running oracle.
  {
    const fs::path filePath = tmpDir / "not_a_dir";
    writeRaw(filePath, "regular file\n");
    rfd4p::oracle::Run run;
    run.oracle = "af3";
    run.binary = "/bin/true";
    run.dir = filePath.string();
    run.name = "d1";
    bool refused = false;
    std::string msg;
    try {
      (void)rfd4p::oracle::refoldDesign(design, {}, run, tags, prior);
    } catch (const std::runtime_error& e) {
      msg = e.what();
      refused = msg.find("cannot create oracle directory") != std::string::npos;
    }
    check(refused, "refoldDesign refuses when run.dir is a regular file");
  }

  // 2. run.dir parent does not exist -> mkdir fails with ENOENT -> must refuse.
  {
    rfd4p::oracle::Run run;
    run.oracle = "af3";
    run.binary = "/bin/true";
    run.dir = (tmpDir / "no_such_parent" / "child").string();
    run.name = "d2";
    bool refused = false;
    std::string msg;
    try {
      (void)rfd4p::oracle::refoldDesign(design, {}, run, tags, prior);
    } catch (const std::runtime_error& e) {
      msg = e.what();
      refused = msg.find("cannot create oracle directory") != std::string::npos;
    }
    check(refused, "refoldDesign refuses when run.dir parent is missing");
  }
}

void testRefoldDesignCheckedWrites(const fs::path& tmpDir) {
  const auto design = makeMinimalProteinDesign();
  const std::vector<std::string> tags = {"unconditional_refolding"};
  const rfd4p::metrics::Values prior;

  // 1. Unwritable _job.json (pre-created as a directory so std::ofstream open fails) must refuse BEFORE running oracle.
  {
    const fs::path dir = tmpDir / "bad_job_write";
    fs::create_directories(dir / "d3_af3_job.json");
    const fs::path marker = tmpDir / "oracle_ran_marker";
    const fs::path fakeBin = tmpDir / "fake_oracle_marker.sh";
    writeRaw(fakeBin, "#!/bin/sh\ntouch \"" + marker.string() + "\"\nexit 1\n");
    chmod(fakeBin.c_str(), 0755);

    rfd4p::oracle::Run run;
    run.oracle = "af3";
    run.binary = fakeBin.string();
    run.dir = dir.string();
    run.name = "d3";
    bool refused = false;
    try {
      (void)rfd4p::oracle::refoldDesign(design, {}, run, tags, prior);
    } catch (const std::runtime_error& e) {
      const std::string msg = e.what();
      refused = msg.find("cannot open") != std::string::npos || msg.find("cannot write") != std::string::npos;
    }
    check(refused, "refoldDesign refuses when _job.json cannot be opened for writing");
    check(!fs::exists(marker), "refoldDesign does not invoke oracle binary after _job.json write failure");
  }

  // 2. Unwritable _refolded.cif (pre-created as a directory) must refuse instead of silently succeeding!
  {
    const fs::path dir = tmpDir / "bad_refolded_write";
    fs::create_directories(dir / "d4_af3_refolded.cif");
    const fs::path fakeAf3 = tmpDir / "fake_af3.sh";
    const std::string base = (dir / "d4_af3").string();
    writeRaw(fakeAf3,
             "#!/bin/sh\n"
             "cat > \"" + base + "_model_summary_confidences.json\" <<'EOF'\n"
             "{\"chain_ptm\":[0.9],\"chain_iptm\":[0.9],\"chain_pair_iptm\":[[0.9]],\"chain_pair_pae_min\":[[1.0]],\"ptm\":0.9,\"iptm\":0.9,\"ranking_score\":0.9}\n"
             "EOF\n"
             "cat > \"" + base + "_model_confidences.json\" <<'EOF'\n"
             "{\"token_chain_ids\":[\"A\"],\"atom_chain_ids\":[\"A\",\"A\",\"A\",\"A\"],\"atom_plddts\":[90.0,90.0,90.0,90.0],\"pae\":[[1.0]]}\n"
             "EOF\n"
             "cat > \"" + base + "_model.cif\" <<'EOF'\n"
             "data_model\nloop_\n"
             "_atom_site.label_asym_id\n_atom_site.label_comp_id\n_atom_site.label_atom_id\n"
             "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n"
             "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
             "A ALA N 1 1 0.0 0.0 0.0 90.0\n"
             "A ALA CA 1 1 1.45 0.0 0.0 90.0\n"
             "A ALA C 1 1 2.0 1.4 0.0 90.0\n"
             "A ALA O 1 1 2.0 2.5 0.0 90.0\n"
             "EOF\n"
             "exit 0\n");
    chmod(fakeAf3.c_str(), 0755);

    rfd4p::oracle::Run run;
    run.oracle = "af3";
    run.binary = fakeAf3.string();
    run.dir = dir.string();
    run.name = "d4";
    bool refused = false;
    try {
      (void)rfd4p::oracle::refoldDesign(design, {}, run, tags, prior);
    } catch (const std::runtime_error& e) {
      const std::string msg = e.what();
      refused = msg.find("cannot open") != std::string::npos || msg.find("cannot write") != std::string::npos;
    }
    check(refused, "refoldDesign refuses when _refolded.cif cannot be written");
  }
}

}  // namespace

int main() {
  const fs::path tmpDir = fs::temp_directory_path() / ("oracle_io_crlf_test_" + std::to_string(getpid()));
  std::error_code ec;
  fs::remove_all(tmpDir, ec);
  fs::create_directories(tmpDir);

  testReadComponentsCrlfAndEof(tmpDir);
  testRefoldDesignMkdirChecks(tmpDir);
  testRefoldDesignCheckedWrites(tmpDir);

  fs::remove_all(tmpDir, ec);
  if (gFails) {
    std::cerr << "oracle_io_crlf_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "oracle_io_crlf_test PASSED\n";
  return 0;
}
