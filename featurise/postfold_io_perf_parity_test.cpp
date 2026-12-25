// Standalone 0-ULP / byte-exact parity & edge-case test for post-fold 5-sample finalization,
// JSON parsing/dumping, input_files I/O, and structure.h CIF/PDB fast paths.
// Covers SIMD, scalar fallback, C++17/20, and __CUDACC__ builds.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "folding_output.h"
#include "../structure.h"

namespace {

uint64_t gDigest = 14695981039346656037ULL;

inline void hashBytes(const void* data, size_t n) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < n; ++i) {
    gDigest ^= (uint64_t)p[i];
    gDigest *= 1099511628211ULL;
  }
}

inline void hashStr(const std::string& s) {
  const uint64_t n = (uint64_t)s.size();
  hashBytes(&n, sizeof n);
  if (!s.empty()) hashBytes(s.data(), s.size());
}

inline void hashU64(uint64_t v) { hashBytes(&v, sizeof v); }

inline void hashDouble(double d) {
  uint64_t bits = 0;
  std::memcpy(&bits, &d, sizeof bits);
  hashU64(bits);
}

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Fn>
void requireThrowsContains(Fn&& fn, const char* needle, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) == std::string::npos) {
      std::fprintf(stderr, "FAIL [%s]: expected error containing '%s', got '%s'\n", label, needle, e.what());
      std::exit(1);
    }
    hashStr(e.what());
    return;
  }
  std::fprintf(stderr, "FAIL [%s]: did not throw\n", label);
  std::exit(1);
}

void testJson() {
  const char* nums[] = {
      "0", "-0", "0.0", "-0.0", "1", "-1", "42", "-999999999999999", "999999999999999",
      "9007199254740991", "9007199254740992", "9007199254740993",
      "0.1", "-0.1", "0.25", "3.14159265358979", "3.141592653589793", "3.141592653589793238",
      "1e0", "1e10", "1e22", "1e23", "1e-10", "1e-22", "1e-23", "1.23456789012345e-10",
      "1.23456789012345e22", "1.234567890123456e-5", "0.000000000000001", "1000000000000000.0",
      "5e-324", "2.2250738585072014e-308", "1.7976931348623157e308", "0.0000000000000000000001",
      "-12.345e+6", "0e0", "-0.000e-0"
  };
  for (const char* s : nums) {
    lf::Json j = lf::parseJson(s);
    require(j.isNumber(), "json num kind");
    char* end = nullptr;
    double ref = std::strtod(s, &end);
    uint64_t gotBits = 0, refBits = 0;
    std::memcpy(&gotBits, &j.n, sizeof gotBits);
    std::memcpy(&refBits, &ref, sizeof refBits);
    if (gotBits != refBits) {
      std::fprintf(stderr, "FAIL json num %s: got 0x%016llx ref 0x%016llx\n",
                   s, (unsigned long long)gotBits, (unsigned long long)refBits);
      std::exit(1);
    }
    hashU64(gotBits);
  }
  {
    std::string arr = "[";
    for (int i = 0; i < 160; ++i) {
      if (i) arr.push_back(',');
      arr.push_back('[');
      for (int j = 0; j < 160; ++j) {
        if (j) arr.push_back(',');
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.2f", (double)((i * 7 + j * 13) % 317) * 0.1);
        arr += buf;
      }
      arr.push_back(']');
    }
    arr.push_back(']');
    lf::Json parsed = lf::parseJson(arr);
    require(parsed.isArray() && parsed.a.size() == 160 && parsed.a[0].a.size() == 160, "2d array size");
    for (int i = 0; i < 160; ++i)
      for (int j = 0; j < 160; ++j) hashDouble(parsed.a[i].a[j].n);

    lf::Json mixed = lf::parseJson("[1, -2.5, \"hi\\n\\t\\\"\\\\\\u0041\", true, false, null, {\"k\": 3}, [4, 5]]");
    require(mixed.isArray() && mixed.a.size() == 8, "mixed array");
    require(mixed.a[2].s == "hi\n\t\"\\A", "escaped string");
    hashStr(mixed.a[2].s);
  }
  for (int pad = 0; pad < 35; ++pad) {
    std::string raw(pad, 'A');
    raw += ">q\nACDEFGHIKLMNPQRSTVWY";
    for (int k = 0; k < 200; ++k) raw += "\n>h" + std::to_string(k) + "\nACDEFGHIKLMNPQRSTVWY";
    std::string enc = "\"";
    for (char c : raw) {
      if (c == '\n') enc += "\\n";
      else enc.push_back(c);
    }
    enc.push_back('"');
    lf::Json js = lf::parseJson(enc);
    require(js.isString() && js.s == raw, "long escaped string exact");
    if (pad == 0 || pad == 15 || pad == 31) hashStr(js.s);
  }
  requireThrowsContains([] { lf::parseJson("[1,2,]"); }, " at position ", "trailing comma");
  requireThrowsContains([] { lf::parseJson("01"); }, " at position ", "leading zero");
  requireThrowsContains([] { lf::parseJson("1."); }, " at position ", "trailing dot");
  requireThrowsContains([] { lf::parseJson("1e+"); }, " at position ", "incomplete exp");
  requireThrowsContains([] { lf::parseJson("\"unterminated"); }, " at position ", "unterminated str");
  requireThrowsContains([] { lf::parseJson("\"\\q\""); }, " at position ", "bad escape");
  requireThrowsContains([] { lf::parseJson("1 2"); }, " at position ", "trailing token");
}

void testStructureAndInputFilesAndFoldingOutput() {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "cf_postfold_io_parity_test";
  std::error_code ec;
  fs::remove_all(tmpDir, ec);
  fs::create_directories(tmpDir);

  {
    std::string pdb =
        "ATOM      1  N   ALA A   1       0.000  -0.000   0.001  1.00 50.00           N  \n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 90.25           C  \n"
        "HETATM    3  C1  LIG B   1      12.345  -0.001 100.000  1.00 88.50           C  \n"
        "LINK         CA  ALA A   1                 C1  LIG B   1     1555   1555  1.54\n"
        "END\n";
    const fs::path pdbPath = tmpDir / "s.pdb";
    lf::input::write(pdbPath, pdb);
    std::istringstream iss(pdb);
    std::vector<float> pdbCoords;
    auto atoms = pdbAtoms(iss, &pdbCoords);
    require(atoms.size() == 3 && pdbCoords.size() == 9, "pdbAtoms count");
    auto links = pdbLinks(pdbPath.string());
    require(links.size() == 1 && links[0].first == 1 && links[0].second == 2, "pdbLinks found");

    const fs::path pdbNoLinkPath = tmpDir / "s0.pdb";
    lf::input::write(pdbNoLinkPath, "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 50.00           N  \nEND\n");
    require(pdbLinks(pdbNoLinkPath.string()).empty(), "pdbLinks empty fast path");

    // Verify parsePdbInt rejects "+-5" just like std::stoi.
    {
      bool threw = false;
      try { (void)structure_detail::parsePdbInt(" +-5 ", 5); }
      catch (const std::invalid_argument&) { threw = true; }
      require(threw, "parsePdbInt rejects +-5");
      require(structure_detail::parsePdbInt(" +12 ", 5) == 12, "parsePdbInt accepts +12");
    }

    requireThrowsContains([] {
      std::istringstream m("MODEL        1\nATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 50.00           N  \nMODEL        2\n");
      std::vector<float> c;
      pdbAtoms(m, &c, true);
    }, "MODEL", "pdbAtoms multi-MODEL");

    std::vector<float> coords = {
        -0.0f, 0.0005f, -0.0005f,
        123456.789f, -1234567.89f, 0.0015f,
        999999.9375f, -0.0004999f, 42.125f
    };
    std::vector<float> bfac = {-0.0f, 99.995f, 1000001.25f};
    const fs::path cifPath = tmpDir / "test_out.cif";
    writeCif(cifPath.string(), coords, bfac.data(), atoms, links);
    const std::string got = lf::input::read(cifPath);
    for (size_t i = 0; i < 3; ++i) {
      char expected[128];
      std::snprintf(expected, sizeof expected, "%.3f %.3f %.3f 1.00 %.2f",
                    coords[i * 3], coords[i * 3 + 1], coords[i * 3 + 2], bfac[i]);
      require(got.find(expected) != std::string::npos, "writeCif snprintf byte-exact");
    }
    hashStr(got);
  }

  {
    requireThrowsContains([&] { lf::input::read(tmpDir / "does_not_exist.json"); }, "Cannot read", "input read missing");
    const fs::path emptyFile = tmpDir / "empty.txt";
    lf::input::write(emptyFile, "");
    require(lf::input::read(emptyFile).empty(), "input read empty");

    lf::Json root = lf::input::object();
    lf::Json pae = lf::input::array();
    const int N = 160;
    pae.a.resize(N);
    for (int i = 0; i < N; ++i) {
      pae.a[i] = lf::input::array();
      pae.a[i].a.reserve(N);
      for (int j = 0; j < N; ++j) {
        double v = (i == 0 && j == 0) ? -0.0
                 : (i == 0 && j == 1) ? 999999999999999.0
                 : (i == 0 && j == 2) ? -999999999999999.0
                 : (i == 0 && j == 3) ? 1e16
                 : (double)((i * 11 + j * 17) % 300) * 0.1;
        pae.a[i].a.push_back(lf::input::number(v));
      }
    }
    lf::input::field(root, "pae") = std::move(pae);
    lf::input::field(root, "note") = lf::input::value("hello\n\"world\"\t\x01");
    lf::input::field(root, "flag") = lf::input::boolean(true);
    lf::input::field(root, "empty") = lf::Json{};
    const std::string parDump = lf::input::dump(root, true);
    const std::string serDump = lf::input::dump(root, false);
    require(parDump == serDump, "parallel dump byte-exact vs serial dump");
    hashStr(parDump);

    root.o[0].second.a[100].a[50].n = std::numeric_limits<double>::quiet_NaN();
    requireThrowsContains([&] { lf::input::dump(root, true); }, "nonfinite", "parallel dump nonfinite");
  }

  {
    const int N = 300;
    lf::Json full = lf::input::object();
    lf::Json tokChains = lf::input::array(), atomChains = lf::input::array(), plddts = lf::input::array(), pae = lf::input::array();
    for (int i = 0; i < N; ++i) {
      std::string cid = i < 100 ? "A" : (i < 200 ? "B" : "C");
      tokChains.a.push_back(lf::input::value(cid));
      atomChains.a.push_back(lf::input::value(cid));
      plddts.a.push_back(lf::input::number(50.0 + (double)(i % 45)));
      lf::Json row = lf::input::array();
      for (int j = 0; j < N; ++j) row.a.push_back(lf::input::number((double)((i * 3 + j * 5) % 250) * 0.1));
      pae.a.push_back(std::move(row));
    }
    lf::input::field(full, "token_chain_ids") = std::move(tokChains);
    lf::input::field(full, "atom_chain_ids") = std::move(atomChains);
    lf::input::field(full, "atom_plddts") = std::move(plddts);
    lf::input::field(full, "pae") = std::move(pae);

    lf::Json sPar = lf::input::object(), sSer = lf::input::object();
    lf::input::aggregate(sPar, full, true, true);
    lf::input::aggregate(sSer, full, true, false);
    const std::string dPar = lf::input::dump(sPar, false);
    const std::string dSer = lf::input::dump(sSer, false);
    require(dPar == dSer, "aggregate parallel exact vs serial");
    hashStr(dPar);
  }

  {
    const fs::path fDir = tmpDir / "fin5";
    fs::create_directories(fDir);
    // 60 + 60 = 120 tokens -> 120x120 PAE > 65536 bytes, exercising FastConfDoc + parallel finalizeAll.
    const std::string seqA = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    const std::string seqB = "MNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
    lf::Json job = lf::input::object();
    lf::input::field(job, "name") = lf::input::value("fin_test");
    lf::Json seqs = lf::input::array();
    auto addP = [&](const std::string& id, const std::string& seq) {
      lf::Json w = lf::input::object(), p = lf::input::object();
      lf::input::field(p, "id") = lf::input::value(id);
      lf::input::field(p, "sequence") = lf::input::value(seq);
      lf::input::field(w, "protein") = std::move(p);
      seqs.a.push_back(std::move(w));
    };
    addP("A", seqA);
    addP("B", seqB);
    lf::input::field(job, "sequences") = std::move(seqs);
    const fs::path jobPath = fDir / "job.json";
    lf::input::write(jobPath, lf::input::dump(job, false));

    std::string cif2 =
        "data_pred\n"
        "loop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
        "_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n";
    static const char* kAa3[20] = {
        "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
        "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
    static const char kAa1[] = "ARNDCQEGHILKMFPSTWYV";
    int aid = 1;
    auto appendChain = [&](const std::string& s, const char* cid, int ent) {
      for (size_t i = 0; i < s.size(); ++i) {
        const char* p = std::strchr(kAa1, s[i]);
        const char* r3 = p ? kAa3[p - kAa1] : "ALA";
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "ATOM %d C CA . %s %s %d %d ? %.3f %.3f %.3f 1.00 %.2f %d %s %s CA 1\n",
                      aid++, r3, cid, ent, (int)(i + 1),
                      (double)i * 3.8, (double)ent * 5.0, 0.0, 75.5 + (double)i, (int)(i + 1), r3, cid);
        cif2 += buf;
      }
    };
    appendChain(seqA, "A", 1);
    appendChain(seqB, "B", 2);

    auto makeConf = [&](int samp) {
      lf::Json full = lf::input::object();
      lf::Json tc = lf::input::array(), tr = lf::input::array(), pae = lf::input::array();
      const int nTok = (int)(seqA.size() + seqB.size());
      for (int i = 0; i < nTok; ++i) {
        tc.a.push_back(lf::input::value(i < (int)seqA.size() ? "A" : "B"));
        tr.a.push_back(lf::input::number((double)(i < (int)seqA.size() ? i + 1 : i - (int)seqA.size() + 1)));
        lf::Json row = lf::input::array();
        for (int j = 0; j < nTok; ++j) row.a.push_back(lf::input::number((double)((i + j + samp) % 20) * 0.5));
        pae.a.push_back(std::move(row));
      }
      lf::input::field(full, "token_chain_ids") = std::move(tc);
      lf::input::field(full, "token_res_ids") = std::move(tr);
      lf::input::field(full, "pae") = std::move(pae);
      return full;
    };

    const fs::path primary = fDir / "pred.cif";
    std::vector<fs::path> outputs = {primary};
    for (int s = 1; s <= 4; ++s) outputs.push_back(fDir / ("pred_sample" + std::to_string(s) + ".cif"));
    for (size_t s = 0; s < outputs.size(); ++s) {
      lf::input::write(outputs[s], cif2);
      const fs::path stem = outputs[s].parent_path() / outputs[s].stem();
      lf::input::write(stem.string() + "_confidences.json", lf::input::dump(makeConf((int)s), false));
      lf::input::write(stem.string() + "_summary_confidences.json", "{}");
    }
    lf::input::finalizeAll(jobPath, primary, "alphafold3");
    std::vector<std::string> expectedCif(outputs.size()), expectedConf(outputs.size()), expectedSum(outputs.size());
    for (size_t s = 0; s < outputs.size(); ++s) {
      const fs::path stem = outputs[s].parent_path() / outputs[s].stem();
      expectedCif[s] = lf::input::read(outputs[s]);
      expectedConf[s] = lf::input::read(stem.string() + "_confidences.json");
      expectedSum[s] = lf::input::read(stem.string() + "_summary_confidences.json");
      hashStr(expectedCif[s]);
      hashStr(expectedConf[s]);
      hashStr(expectedSum[s]);
    }

    // Fallback test: ragged PAE inside >65KB confidences JSON must cleanly fall back and throw exact upstream error.
    {
      lf::Json badConf = makeConf(0);
      badConf.o[2].second.a[119].a.pop_back();
      const fs::path badCif = fDir / "bad_ragged.cif";
      const fs::path badStem = fDir / "bad_ragged";
      lf::input::write(badCif, cif2);
      lf::input::write(badStem.string() + "_confidences.json", lf::input::dump(badConf, false));
      lf::input::write(badStem.string() + "_summary_confidences.json", "{}");
      requireThrowsContains([&] {
        lf::input::finalizeOne(job, nullptr, nullptr, badCif, "alphafold3");
      }, "PAE must be a square token array", "fastConf fallback ragged PAE");
    }

    // KITE regression 1: 5-file finalizeAll with badConf on primary (index 0) must throw without modifying any sidecar,
    // and retrying after fixing primary must succeed identically without double-processing sidecars.
    {
      const fs::path d1 = tmpDir / "fin5_bad_primary";
      fs::create_directories(d1);
      const fs::path jp1 = d1 / "job.json";
      lf::input::write(jp1, lf::input::dump(job, false));
      std::vector<fs::path> outs1 = {d1 / "pred.cif"};
      for (int s = 1; s <= 4; ++s) outs1.push_back(d1 / ("pred_sample" + std::to_string(s) + ".cif"));
      std::vector<std::string> origCif(5), origConf(5), origSum(5);
      for (size_t s = 0; s < 5; ++s) {
        lf::Json conf = makeConf((int)s);
        if (s == 0) conf.o[2].second.a[119].a.pop_back();
        origCif[s] = cif2;
        origConf[s] = lf::input::dump(conf, false);
        origSum[s] = "{}";
        const fs::path stem = outs1[s].parent_path() / outs1[s].stem();
        lf::input::write(outs1[s], origCif[s]);
        lf::input::write(stem.string() + "_confidences.json", origConf[s]);
        lf::input::write(stem.string() + "_summary_confidences.json", origSum[s]);
      }
      requireThrowsContains([&] {
        lf::input::finalizeAll(jp1, outs1[0], "alphafold3");
      }, "PAE must be a square token array", "finalizeAll bad primary throws");
      for (size_t s = 0; s < 5; ++s) {
        const fs::path stem = outs1[s].parent_path() / outs1[s].stem();
        require(lf::input::read(outs1[s]) == origCif[s], "bad primary leaves CIF unchanged");
        require(lf::input::read(stem.string() + "_confidences.json") == origConf[s], "bad primary leaves conf unchanged");
        require(lf::input::read(stem.string() + "_summary_confidences.json") == origSum[s], "bad primary leaves summary unchanged");
      }
      // Fix primary and retry: must match clean 5-sample finalized outputs byte-for-byte.
      lf::input::write((d1 / "pred_confidences.json"), lf::input::dump(makeConf(0), false));
      lf::input::finalizeAll(jp1, outs1[0], "alphafold3");
      for (size_t s = 0; s < 5; ++s) {
        const fs::path stem = outs1[s].parent_path() / outs1[s].stem();
        require(lf::input::read(outs1[s]) == expectedCif[s], "retry primary CIF exact");
        require(lf::input::read(stem.string() + "_confidences.json") == expectedConf[s], "retry primary conf exact");
        require(lf::input::read(stem.string() + "_summary_confidences.json") == expectedSum[s], "retry primary summary exact");
      }
    }

    // KITE regression 2: 5-file finalizeAll with badConf on middle sample (index 2) must commit samples 0..1 cleanly,
    // throw on index 2, and leave samples 2..4 byte-for-byte unchanged.
    {
      const fs::path d2 = tmpDir / "fin5_bad_middle";
      fs::create_directories(d2);
      const fs::path jp2 = d2 / "job.json";
      lf::input::write(jp2, lf::input::dump(job, false));
      std::vector<fs::path> outs2 = {d2 / "pred.cif"};
      for (int s = 1; s <= 4; ++s) outs2.push_back(d2 / ("pred_sample" + std::to_string(s) + ".cif"));
      std::vector<std::string> origCif(5), origConf(5), origSum(5);
      for (size_t s = 0; s < 5; ++s) {
        lf::Json conf = makeConf((int)s);
        if (s == 2) conf.o[2].second.a[119].a.pop_back();
        origCif[s] = cif2;
        origConf[s] = lf::input::dump(conf, false);
        origSum[s] = "{}";
        const fs::path stem = outs2[s].parent_path() / outs2[s].stem();
        lf::input::write(outs2[s], origCif[s]);
        lf::input::write(stem.string() + "_confidences.json", origConf[s]);
        lf::input::write(stem.string() + "_summary_confidences.json", origSum[s]);
      }
      requireThrowsContains([&] {
        lf::input::finalizeAll(jp2, outs2[0], "alphafold3");
      }, "PAE must be a square token array", "finalizeAll bad middle throws");
      for (size_t s = 0; s < 2; ++s) {
        const fs::path stem = outs2[s].parent_path() / outs2[s].stem();
        require(lf::input::read(outs2[s]) == expectedCif[s], "bad middle commits earlier CIF");
        require(lf::input::read(stem.string() + "_confidences.json") == expectedConf[s], "bad middle commits earlier conf");
        require(lf::input::read(stem.string() + "_summary_confidences.json") == expectedSum[s], "bad middle commits earlier summary");
      }
      for (size_t s = 2; s < 5; ++s) {
        const fs::path stem = outs2[s].parent_path() / outs2[s].stem();
        require(lf::input::read(outs2[s]) == origCif[s], "bad middle leaves sample>=2 CIF unchanged");
        require(lf::input::read(stem.string() + "_confidences.json") == origConf[s], "bad middle leaves sample>=2 conf unchanged");
        require(lf::input::read(stem.string() + "_summary_confidences.json") == origSum[s], "bad middle leaves sample>=2 summary unchanged");
      }
    }

    // KITE regression 3: valid CIF + malformed short full JSON ("{") + missing summary must throw
    // the full JSON parse error (not "Cannot read ..._summary_confidences.json") and leave files untouched.
    {
      const fs::path d3 = tmpDir / "fin_bad_full_missing_summary";
      fs::create_directories(d3);
      const fs::path jp3 = d3 / "job.json";
      const fs::path p3 = d3 / "pred.cif";
      const fs::path full3 = d3 / "pred_confidences.json";
      lf::input::write(jp3, lf::input::dump(job, false));
      lf::input::write(p3, cif2);
      lf::input::write(full3, "{");
      requireThrowsContains([&] {
        lf::input::finalizeOne(job, nullptr, nullptr, p3, "alphafold3");
      }, " at position ", "finalizeOne malformed full before missing summary");
      requireThrowsContains([&] {
        lf::input::finalizeAll(jp3, p3, "alphafold3");
      }, " at position ", "finalizeAll malformed full before missing summary");
      require(lf::input::read(p3) == cif2, "malformed full leaves CIF untouched");
      require(lf::input::read(full3) == "{", "malformed full leaves conf untouched");
    }
  }

  fs::remove_all(tmpDir, ec);
}

}  // namespace

int main() try {
  testJson();
  testStructureAndInputFilesAndFoldingOutput();
  std::printf("PASS postfold_io_perf_parity_test DIGEST=0x%016llx\n", (unsigned long long)gDigest);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
  return 1;
}
