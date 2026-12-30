// Standalone parity + paired warm-ABBA benchmark for streaming template CIF validation
// and flat index-dedup in featurise/folding_input.h (resolveJson).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "folding_input.h"

namespace {

std::string makeTemplateCif(int nAtoms, const std::string& revDate, bool includeAtomSite = true,
                            bool extraBadLoop = false, bool dupField = false) {
  std::string s = "data_tmpl\n#\n";
  if (!revDate.empty()) {
    s += "loop_\n_pdbx_audit_revision_history.ordinal\n_pdbx_audit_revision_history.revision_date\n";
    s += "1 " + revDate + "\n2 2024-05-01\n#\n";
  }
  if (dupField) {
    s += "_entry.id TMPL\n_ENTRY.ID TMPL2\n#\n";
  }
  if (extraBadLoop) {
    s += "loop_\n_bad.a\n_bad.b\n1 2\n3\n#\n";
  }
  if (includeAtomSite) {
    s += "loop_\n"
         "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
         "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
         "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
         "_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n";
    s.reserve(s.size() + (size_t)nAtoms * 72);
    char buf[128];
    for (int i = 1; i <= nAtoms; ++i) {
      const int res = (i - 1) / 8 + 1;
      const int len = std::snprintf(buf, sizeof(buf),
          "ATOM %d C CA ALA A %d %.3f %.3f %.3f 1.00 20.00 1\n",
          i, res, 0.1 * i, 0.2 * res, 0.3 * (i % 17));
      s.append(buf, (size_t)len);
    }
    s += "#\n";
  }
  return s;
}

lf::Json makeJob(const std::string& cifText, int seqLen, int nMap, bool dupQ = false, bool dupT = false) {
  using namespace lf;
  using namespace lf::input;
  Json job = object();
  Json seqs = array();
  Json entry = object();
  Json prot = object();
  field(prot, "id") = value("A");
  field(prot, "sequence") = value(std::string((size_t)seqLen, 'A'));
  field(prot, "unpairedMsa") = value("");
  field(prot, "pairedMsa") = value("");
  Json tmpls = array();
  Json tm = object();
  field(tm, "mmcif") = value(cifText);
  Json qi = array(), ti = array();
  for (int i = 0; i < nMap; ++i) {
    qi.a.push_back(json(std::to_string(dupQ && i == nMap - 1 ? 0 : i)));
    ti.a.push_back(json(std::to_string(dupT && i == nMap - 1 ? 0 : i)));
  }
  field(tm, "queryIndices") = std::move(qi);
  field(tm, "templateIndices") = std::move(ti);
  tmpls.a.push_back(std::move(tm));
  field(prot, "templates") = std::move(tmpls);
  field(entry, "protein") = std::move(prot);
  seqs.a.push_back(std::move(entry));
  field(job, "sequences") = std::move(seqs);
  return job;
}

std::string catchResolve(const lf::Json& orig, const std::string& cutoff) {
  try {
    lf::Json j = orig;
    lf::input::resolveJson(j, ".", "alphafold3", false, cutoff, false);
    return "OK";
  } catch (const std::exception& e) {
    return std::string("ERR:") + e.what();
  }
}

std::string stockValidateTemplate(const std::string& text, const std::string& cutoff) {
  try {
    auto block = lf::input::cif(text);
    if (!block.count("atom_site")) throw std::runtime_error("Template has no atom sites");
    lf::input::templateDate(block, cutoff);
    return "OK";
  } catch (const std::exception& e) {
    return std::string("ERR:") + e.what();
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool doBench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
  size_t diffs = 0;

  // 1. Exact parity on valid, missing atom_site, date cutoff pass/fail/unknown, malformed CIF, duplicate field, multi-block,
  //    quoted values, multiline values, database_PDB_rev, duplicate query/template indices.
  struct Case { const char* name; std::string cif; std::string cutoff; };
  const std::vector<Case> cases = {
      {"valid_with_date", makeTemplateCif(40, "2020-01-15"), "2021-09-30"},
      {"date_exceeds_cutoff", makeTemplateCif(40, "2022-03-10"), "2021-09-30"},
      {"date_unknown", makeTemplateCif(40, ""), "2021-09-30"},
      {"date_no_cutoff", makeTemplateCif(40, ""), ""},
      {"bad_cutoff_fmt", makeTemplateCif(40, "2020-01-15"), "2021/09/30"},
      {"no_atom_site", makeTemplateCif(0, "2020-01-15", false), "2021-09-30"},
      {"ragged_loop", makeTemplateCif(40, "2020-01-15", true, true), "2021-09-30"},
      {"dup_field_ci", makeTemplateCif(40, "2020-01-15", true, false, true), "2021-09-30"},
      {"two_blocks", makeTemplateCif(8, "2020-01-15") + "\ndata_second\n_x.y 1\n", ""},
      {"pdb_rev_date", "data_x\n_database_PDB_rev.date 2019-07-04\n_atom_site.id 1\n", "2020-01-01"},
      {"quoted_multiline", "data_x\n_note.txt\n;hello\nworld\n;\n_atom_site.id '1'\n", ""},
      {"unterminated_quote", "data_x\n_atom_site.id 'oops\n", ""},
  };

  for (const auto& c : cases) {
    const std::string want = stockValidateTemplate(c.cif, c.cutoff);
    const std::string got = catchResolve(makeJob(c.cif, 20, 10), c.cutoff);
    if (want != got) {
      ++diffs;
      std::fprintf(stderr, "DIFF %s: want='%s' got='%s'\n", c.name, want.c_str(), got.c_str());
    }
  }

  // Duplicate query / template index error parity
  if (catchResolve(makeJob(makeTemplateCif(16, "2020-01-01"), 20, 10, true, false), "2021-01-01") !=
      "ERR:Template mapping contains duplicate or out-of-range indices") ++diffs;
  if (catchResolve(makeJob(makeTemplateCif(16, "2020-01-01"), 20, 10, false, true), "2021-01-01") !=
      "ERR:Template mapping contains duplicate or out-of-range indices") ++diffs;

  if (diffs != 0) {
    std::fprintf(stderr, "FAIL folding_input_template_perf_parity_test: DIFFS=%zu\n", diffs);
    return 1;
  }
  std::printf("PASS folding_input_template_perf_parity_test DIFFS=0\n");

  if (doBench) {
    // Realistic 10,000-atom template mmCIF (~700 KB) with 4 templates on a 500-residue chain.
    const std::string bigCif = makeTemplateCif(10000, "2020-06-01");
    const auto job = makeJob(bigCif, 500, 500);
    auto runRef = [&]() {
      auto b = lf::input::cif(bigCif);
      if (!b.count("atom_site")) throw std::runtime_error("no atom_site");
      lf::input::templateDate(b, "2021-09-30");
      return b.size();
    };
    auto runOpt = [&]() {
      bool hasAtom = false;
      std::string minDate;
      const bool ok = lf::input::tryValidateTemplateCifFast(bigCif, true, hasAtom, minDate);
      if (!ok || !hasAtom || minDate > "2021-09-30") throw std::runtime_error("fail");
      return minDate.size();
    };

    volatile size_t sink = runRef() + runOpt();
    (void)sink;
    double sumRef = 0, sumOpt = 0;
    const int iters = 15;
    for (int blk = 0; blk < 3; ++blk) {
      auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; ++it) sink += runRef();
      auto t1 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; ++it) sink += runOpt();
      auto t2 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; ++it) sink += runOpt();
      auto t3 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; ++it) sink += runRef();
      auto t4 = std::chrono::steady_clock::now();
      sumRef += std::chrono::duration<double, std::milli>((t1 - t0) + (t4 - t3)).count() * 0.5;
      sumOpt += std::chrono::duration<double, std::milli>((t2 - t1) + (t3 - t2)).count() * 0.5;
    }
    std::printf("BENCH template_cif_10k_atoms ref_ms=%.2f opt_ms=%.2f speedup=%.2fx\n",
                sumRef / 3.0, sumOpt / 3.0, sumRef / sumOpt);
  }
  return 0;
}
