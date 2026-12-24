#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise/json.h"
#include "featurise/input_files.h"
#include "featurise/pdb.h"
#include "rfd4p/featurise/cif.h"

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Hasher {
  uint64_t h = 14695981039346656037ULL;
  void bytes(const void* p, size_t n) {
    const auto* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  }
  void str(const std::string& s) {
    uint64_t n = s.size();
    bytes(&n, sizeof n);
    bytes(s.data(), s.size());
  }
  template <class T>
  void vec(const std::vector<T>& v) {
    uint64_t n = v.size();
    bytes(&n, sizeof n);
    if (!v.empty()) bytes(v.data(), v.size() * sizeof(T));
  }
  void svec(const std::vector<std::string>& v) {
    uint64_t n = v.size();
    bytes(&n, sizeof n);
    for (const auto& s : v) str(s);
  }
  void dbl(double d) {
    // Normalize NaN payload so NaN hashes deterministically
    if (std::isnan(d)) { uint64_t tag = 0x7ff8000000000000ULL; bytes(&tag, 8); }
    else bytes(&d, 8);
  }
  void json(const lf::Json& j) {
    uint8_t k = (uint8_t)j.kind;
    bytes(&k, 1);
    if (j.kind == lf::Json::Bool) { uint8_t b = j.b ? 1 : 0; bytes(&b, 1); }
    else if (j.kind == lf::Json::Number) dbl(j.n);
    else if (j.kind == lf::Json::String) str(j.s);
    else if (j.kind == lf::Json::Array) {
      uint64_t n = j.a.size(); bytes(&n, 8);
      for (const auto& e : j.a) json(e);
    } else if (j.kind == lf::Json::Object) {
      uint64_t n = j.o.size(); bytes(&n, 8);
      for (const auto& [key, val] : j.o) { str(key); json(val); }
    }
  }
  void atomSite(const rfd4p::cif::AtomSite& a) {
    uint64_t n = a.n; bytes(&n, 8);
    svec(a.element); svec(a.atomName); svec(a.resName); svec(a.chainId); svec(a.insCode); svec(a.labelAltId);
    vec(a.labelEntityId); vec(a.resId); vec(a.authSeqId); vec(a.atomId); vec(a.charge);
    for (double v : a.x) dbl(v);
    for (double v : a.y) dbl(v);
    for (double v : a.z) dbl(v);
    for (double v : a.bFactor) dbl(v);
    for (double v : a.occupancy) dbl(v);
    vec(a.hetero); vec(a.atomicNumber); vec(a.chainType); vec(a.isPolymer); vec(a.isAromatic); vec(a.isLeavingAtom);
    svec(a.chemCompType);
  }
  void ids(const rfd4p::cif::Ids& id) {
    svec(id.pnUnitId); svec(id.chainIid); svec(id.pnUnitIid);
    vec(id.moleculeId); vec(id.chainEntity); vec(id.pnUnitEntity); vec(id.moleculeEntity); vec(id.moleculeIid);
  }
};

std::string makeCif(int chains, int resPerChain, bool withLinks = true) {
  static const char* AA3[] = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
  static const char* ATOMS[] = {"N","CA","C","O","CB","CG","CD","CE"};
  std::string out;
  out.reserve((size_t)chains * resPerChain * 8 * 95);
  out += "data_bench\n#\nloop_\n_entity.id\n_entity.type\n";
  for (int c = 0; c < chains; ++c) out += std::to_string(c + 1) + " polymer\n";
  out += "#\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n_entity_poly.pdbx_strand_id\n";
  for (int c = 0; c < chains; ++c) out += std::to_string(c + 1) + " polypeptide(L) " + std::string(1, (char)('A' + c)) + "\n";
  out += "#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
         "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
         "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
         "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
         "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  int id = 1;
  for (int c = 0; c < chains; ++c) {
    char ch = (char)('A' + c);
    for (int r = 1; r <= resPerChain; ++r) {
      const char* res = AA3[(r + c * 7) % 20];
      int natoms = (r % 5 == 0) ? 4 : 8;
      for (int a = 0; a < natoms; ++a) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "ATOM %d %c %s . %s %c %d %d ? %.3f %.3f %.3f 1.00 85.42 %d %c 1\n",
                      id++, ATOMS[a][0], ATOMS[a], res, ch, c + 1, r,
                      1.5 * r + 0.1 * a, 2.3 * c + 0.2 * a, -0.7 * r + 0.3 * a, r, ch);
        out += buf;
      }
    }
  }
  if (withLinks && chains >= 2 && resPerChain >= 10) {
    out += "#\nloop_\n_struct_conn.id\n_struct_conn.conn_type_id\n_struct_conn.ptnr1_label_asym_id\n"
           "_struct_conn.ptnr1_label_comp_id\n_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_label_atom_id\n"
           "_struct_conn.ptnr1_symmetry\n_struct_conn.ptnr2_label_asym_id\n_struct_conn.ptnr2_label_comp_id\n"
           "_struct_conn.ptnr2_label_seq_id\n_struct_conn.ptnr2_label_atom_id\n_struct_conn.ptnr2_symmetry\n"
           "_struct_conn.pdbx_value_order\n";
    out += "cov1 covale A " + std::string(AA3[5]) + " 5 CB 1_555 B " + std::string(AA3[(5 + 7) % 20]) + " 5 CB 1_555 sing\n";
  }
  out += "#\n";
  return out;
}

std::string makeConfidencesJson(int T, int nChains) {
  std::string s;
  s.reserve((size_t)T * T * 6 + T * 40);
  s += "{\"token_chain_ids\":[";
  for (int i = 0; i < T; ++i) {
    if (i) s += ',';
    int c = (i * nChains) / T;
    s += '"'; s += (char)('A' + c); s += '"';
  }
  s += "],\"token_res_ids\":[";
  for (int i = 0; i < T; ++i) { if (i) s += ','; s += std::to_string(i + 1); }
  s += "],\"atom_chain_ids\":[";
  int A = T * 8;
  for (int i = 0; i < A; ++i) {
    if (i) s += ',';
    int c = (i * nChains) / A;
    s += '"'; s += (char)('A' + c); s += '"';
  }
  s += "],\"atom_plddts\":[";
  for (int i = 0; i < A; ++i) { if (i) s += ','; s += (i % 3 == 0 ? "91.25" : "84.73"); }
  s += "],\"pae\":[";
  for (int i = 0; i < T; ++i) {
    if (i) s += ',';
    s += '[';
    for (int j = 0; j < T; ++j) {
      if (j) s += ',';
      if (i == j) s += "0.75";
      else if ((i + j) % 5 == 0) s += "1.23456789012345";
      else s += "12.34";
    }
    s += ']';
  }
  s += "]}";
  return s;
}

void runParitySuite(std::ostream& fp) {
  // 1. JSON edge cases: numbers, escapes, unicode surrogate pairs, duplicate keys, round-trip
  {
    const std::string edgeJson =
      "{\"z\":0,\"nz\":-0.0,\"s\":\"hello \\\"world\\\" \\n\\t\\u0041\\uD83D\\uDE00\","
      "\"nums\":[1e-5,1e-4,0.0001234567890123456,1.2345678901234567e16,1.2345678901234567e17,-9999999.5,1e300,1e-300,1e-320],"
      "\"b\":[true,false,null],\"dup\":1,\"dup\":2}";
    lf::Json j = lf::parseJson(edgeJson);
    std::string d = lf::input::dump(j);
    lf::Json j2 = lf::parseJson(d);
    Hasher h; h.json(j); h.str(d); h.json(j2);
    fp << "json_edge " << std::hex << h.h << std::dec << "\n";
  }

  // 2. toFixed exactness across ties, negative zero, negative small values, large values
  {
    std::vector<double> vals = {
      0.0, -0.0, -0.0001, -0.0005, 0.0005, 1.0005, -1.0005, 2.5, -2.5, 3.5, 12.345, -12.345,
      99.9995, -99.9995, 12345.0, 99999.999, 1e10 + 0.125, 0.123456789, -0.9999
    };
    Hasher h;
    for (int dig : {0, 2, 3, 5}) {
      for (double v : vals) h.str(lf::toFixed(v, dig));
    }
    fp << "toFixed_edge " << std::hex << h.h << std::dec << "\n";
  }

  // 3. CIF quoting & tokenize & parseBlock & serialize edge cases (quoted O5', comments, multiline, reserved words)
  {
    const std::string trickyCif =
      "DATA_Tricky\n"
      "# comment\n"
      "_entry.id 'Tricky'\n"
      "_test.reserved 'loop_'\n"
      "_test.quoted \"C1'\"\n"
      "_test.multi\n;line one\nline two\n;\n"
      "LOOP_\n"
      "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_model_num\n"
      "ATOM 1 N N . ALA A 1 1 1.000 2.000 3.000 1.0 90.0 1 1\n"
      "ATOM 2 C CA A ALA A 1 1 2.000 2.000 3.000 0.5 90.0 1 1\n"
      "ATOM 3 C CA B ALA A 1 1 2.500 2.000 3.000 0.5 90.0 1 1\n"
      "ATOM 4 C C . ALA A 1 1 3.000 2.000 3.000 1.0 90.0 1 1\n"
      "ATOM 5 O O . ALA A 1 1 3.000 3.000 3.000 1.0 90.0 1 1\n"
      "ATOM 6 N N . GLY A 1 2 4.000 2.000 3.000 1.0 90.0 2 1\n"
      "ATOM 7 C CA . GLY A 1 2 5.000 2.000 3.000 1.0 90.0 2 1\n"
      "ATOM 8 C C . GLY A 1 2 6.000 2.000 3.000 1.0 90.0 2 1\n"
      "ATOM 9 O O . GLY A 1 2 6.000 3.000 3.000 1.0 90.0 2 1\n"
      "#\n";
    auto block = lf::input::cif(trickyCif);
    std::string ser = lf::input::serialize(block, "Tricky");
    auto atoms = rfd4p::cif::readAtomSite(block);
    rfd4p::cif::deriveChemistry(atoms, block);
    auto bonds = rfd4p::cif::buildBonds(atoms, block);
    auto ids = rfd4p::cif::computeIds(atoms, bonds);
    Hasher h;
    h.str(ser);
    h.atomSite(atoms);
    for (const auto& b : bonds) { h.bytes(&b.u, 4); h.bytes(&b.v, 4); h.bytes(&b.type, 4); }
    h.ids(ids);
    fp << "cif_tricky " << std::hex << h.h << std::dec << "\n";
  }

  // 4. PDB template output on a 2-chain complex with non-integer coordinates
  {
    std::string seqA = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    std::string seqB = "MNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    lf::FeaturiseOptions opt;
    lf::Batch b = lf::featuriseProtein(seqA + ":" + seqB, opt);
    std::string tmpl = lf::pdbTemplateText(b);
    std::vector<float> pos((size_t)b.tokens * b.dense * 3, 0.f);
    for (size_t i = 0; i < pos.size(); ++i) pos[i] = (float)(((int)i % 1000) * 0.1235 - 50.0005);
    std::string coords = lf::pdbText(b, pos);
    Hasher h; h.str(tmpl); h.str(coords);
    fp << "pdb_out " << std::hex << h.h << std::dec << "\n";
  }
}

void runBench(const char* label, int chains, int resPerChain) {
  int T = chains * resPerChain;
  std::string cifText = makeCif(chains, resPerChain, true);
  std::string confText = makeConfidencesJson(T, chains);

  printf("\n=== BENCH %s (%dx%d = %d res, cif=%.2f MB, conf=%.2f MB) ===\n",
         label, chains, resPerChain, T, cifText.size() / 1e6, confText.size() / 1e6);

  auto t0 = Clock::now();
  auto block = lf::input::cif(cifText);
  double tCif = msSince(t0);

  t0 = Clock::now();
  auto atoms = rfd4p::cif::readAtomSite(block);
  double tRead = msSince(t0);

  t0 = Clock::now();
  rfd4p::cif::deriveChemistry(atoms, block);
  auto bonds = rfd4p::cif::buildBonds(atoms, block);
  double tBonds = msSince(t0);

  t0 = Clock::now();
  auto ids = rfd4p::cif::computeIds(atoms, bonds);
  double tIds = msSince(t0);

  t0 = Clock::now();
  std::string ser = lf::input::serialize(block);
  double tSer = msSince(t0);

  t0 = Clock::now();
  lf::Json conf = lf::parseJson(confText);
  double tJsonParse = msSince(t0);

  t0 = Clock::now();
  std::string dumped = lf::input::dump(conf);
  double tJsonDump = msSince(t0);

  std::string seq;
  for (int c = 0; c < chains; ++c) {
    if (c) seq += ':';
    for (int r = 0; r < resPerChain; ++r) seq += "ACDEFGHIKLMNPQRSTVWY"[r % 20];
  }
  lf::FeaturiseOptions opt;
  lf::Batch batch = lf::featuriseProtein(seq, opt);
  t0 = Clock::now();
  std::string pdbOut = lf::pdbTemplateText(batch);
  double tPdb = msSince(t0);

  Hasher hCif; hCif.atomSite(atoms);
  for (const auto& b : bonds) { hCif.bytes(&b.u, 4); hCif.bytes(&b.v, 4); hCif.bytes(&b.type, 4); }
  Hasher hIds; hIds.ids(ids);
  Hasher hSer; hSer.str(ser);
  Hasher hJp; hJp.json(conf);
  Hasher hJd; hJd.str(dumped);
  Hasher hPdb; hPdb.str(pdbOut);

  printf("%-24s %8.1f ms\n", "lf::input::cif", tCif);
  printf("%-24s %8.1f ms  hash=%016llx\n", "cif::readAtomSite", tRead, (unsigned long long)hCif.h);
  printf("%-24s %8.1f ms\n", "deriveChem+buildBonds", tBonds);
  printf("%-24s %8.1f ms  hash=%016llx\n", "cif::computeIds", tIds, (unsigned long long)hIds.h);
  printf("%-24s %8.1f ms  hash=%016llx\n", "lf::input::serialize", tSer, (unsigned long long)hSer.h);
  printf("%-24s %8.1f ms  hash=%016llx\n", "lf::parseJson(PAE)", tJsonParse, (unsigned long long)hJp.h);
  printf("%-24s %8.1f ms  hash=%016llx\n", "lf::input::dump(PAE)", tJsonDump, (unsigned long long)hJd.h);
  printf("%-24s %8.1f ms  hash=%016llx\n", "lf::pdbTemplateText", tPdb, (unsigned long long)hPdb.h);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  std::string dumpPath;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bench") bench = true;
    else if (a.rfind("--dump=", 0) == 0) dumpPath = a.substr(7);
  }
  if (!dumpPath.empty()) {
    std::ofstream out(dumpPath, std::ios::binary);
    runParitySuite(out);
    if (!out) { fprintf(stderr, "Failed writing %s\n", dumpPath.c_str()); return 1; }
  } else {
    std::ostringstream oss;
    runParitySuite(oss);
    printf("%s", oss.str().c_str());
  }
  if (bench) {
    runBench("SMALL", 2, 150);
    runBench("MEDIUM", 2, 500);
    runBench("LARGE", 4, 500);
  }
  printf("json_cif_io_perf_parity_test: OK\n");
  return 0;
}
