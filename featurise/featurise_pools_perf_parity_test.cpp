// Standalone 0-ULP / byte-exact parity & edge-case test for direct flat-MSA handoff,
// Boltz/Protenix/AF2 pools, AVX2/in-place Entries packing, and batched SMILES conformers.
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

#include "af3_export.h"
#include "af2_export.h"
#include "input_files.h"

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

inline void hashEntries(const lf::Entries& E) {
  hashU64((uint64_t)E.list.size());
  for (const auto& e : E.list) {
    hashStr(e.name);
    hashU64((uint64_t)(unsigned char)e.kind);
    hashStr(e.value);
    const size_t sz = e.size();
    hashU64((uint64_t)sz);
    if (sz > 0) hashBytes(e.data(), sz * 4);
  }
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

std::string makeSyntheticCif(const std::string& seq, const std::string& chainId = "A") {
  static const char* kAa3[20] = {
      "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
      "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
  static const char kAa1[] = "ARNDCQEGHILKMFPSTWYV";
  std::string out =
      "data_synth\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n"
      "_entity_poly_seq.num\n"
      "_entity_poly_seq.mon_id\n";
  for (size_t i = 0; i < seq.size(); ++i) {
    const char* p = std::strchr(kAa1, seq[i]);
    const char* r3 = p ? kAa3[p - kAa1] : "ALA";
    out += "1 " + std::to_string(i + 1) + " " + r3 + "\n";
  }
  out +=
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.id\n"
      "_atom_site.type_symbol\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.pdbx_PDB_ins_code\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "_atom_site.B_iso_or_equiv\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.auth_comp_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.auth_atom_id\n"
      "_atom_site.pdbx_PDB_model_num\n";
  int aid = 1;
  for (size_t i = 0; i < seq.size(); ++i) {
    const char* p = std::strchr(kAa1, seq[i]);
    const char* r3 = p ? kAa3[p - kAa1] : "ALA";
    const double x0 = (double)i * 3.8;
    const double y0 = std::sin((double)i * 0.5) * 2.0;
    const double z0 = std::cos((double)i * 0.3) * 1.5;
    auto addAtom = [&](const char* el, const char* an, double dx, double dy, double dz) {
      char buf[256];
      std::snprintf(buf, sizeof buf,
                    "ATOM %d %s %s . %s %s 1 %d ? %.3f %.3f %.3f 1.00 50.00 %d %s %s %s 1\n",
                    aid++, el, an, r3, chainId.c_str(), (int)(i + 1),
                    x0 + dx, y0 + dy, z0 + dz, (int)(i + 1), r3, chainId.c_str(), an);
      out += buf;
    };
    addAtom("N", "N", -1.2, 0.4, 0.0);
    addAtom("C", "CA", 0.0, 0.0, 0.0);
    addAtom("C", "C", 1.3, 0.5, 0.1);
    addAtom("O", "O", 1.8, 1.6, 0.2);
    if (std::strcmp(r3, "GLY") != 0) addAtom("C", "CB", 0.1, -1.2, 0.8);
  }
  return out;
}

std::string makeA3m(const std::string& query, int depth, uint32_t seed, bool withSpecies,
                    bool withBigInsertions = false, bool wrapped = false) {
  static const char kAa[] = "ACDEFGHIKLMNPQRSTVWY-";
  std::string out;
  out.reserve((size_t)depth * (query.size() + 24));
  out += ">query\n";
  out += query;
  out.push_back('\n');
  uint32_t st = seed;
  auto next = [&]() -> uint32_t { st = st * 1664525u + 1013904223u; return st; };
  for (int r = 1; r < depth; ++r) {
    if (withSpecies) {
      out += ">tr|A0A" + std::to_string(r) + "|P" + std::to_string(r) + "_SP" + std::to_string(1000 + (r % 97))
           + " n=1 TaxID=" + std::to_string(1000 + (r % 97)) + " OX=" + std::to_string(1000 + (r % 97)) + "\n";
    } else {
      out += ">hit_" + std::to_string(r) + "\n";
    }
    std::string row;
    row.reserve(query.size() + 32);
    for (size_t c = 0; c < query.size(); ++c) {
      if (withBigInsertions && r == 3 && c == 4) {
        row.append(270, 'a');
      } else if ((next() & 31u) == 0u) {
        row.push_back((char)('a' + (next() % 20u)));
      }
      if ((next() & 7u) == 0u) row.push_back(kAa[next() % 21u]);
      else row.push_back(query[c]);
    }
    if (wrapped && row.size() > 20) {
      out.append(row.data(), 20);
      out.push_back('\n');
      out.append(row.data() + 20, row.size() - 20);
      out.push_back('\n');
    } else {
      out += row;
      out.push_back('\n');
    }
  }
  return out;
}

void testMsa() {
  const std::string qA = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";  // 60
  const std::string qB = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGY";  // 60
  const std::string bigA = makeA3m(qA, 32000, 11, false, true, true);
  require(bigA.size() > (size_t)2 * 1024 * 1024, "bigA > 2MB");
  lf::detail::FlatA3m flat;
  const bool ok = lf::detail::tryParseA3mFlat(bigA, false, flat, 8);
  require(ok && flat.depth == 32000 && flat.length == (int)qA.size(), "parallel tryParseA3mFlat");
  require(flat.hasOverflow(), "delOverflow populated");
  hashU64((uint64_t)flat.depth);
  hashBytes(flat.seq.data(), flat.seq.size());
  hashBytes(flat.del8.data(), flat.del8.size());

  const std::string uA = makeA3m(qA, 600, 21, true, true, false);
  const std::string uB = makeA3m(qB, 450, 31, true, false, false);
  const std::string pA = makeA3m(qA, 300, 41, true, false, false);
  const std::string pB = makeA3m(qB, 280, 51, true, true, false);

  std::vector<std::string> rawU = {uA, uB};
  std::vector<std::string> rawP = {pA, pB};
  std::vector<std::string> seqs = {qA, qB};
  std::vector<bool> pairable = {true, true};

  const std::string mergedU = lf::mergeRowAlignedChainA3ms(rawU, false);
  const lf::A3m parsedU = lf::parseA3m(mergedU, false);
  lf::detail::FlatA3m flatMergedU;
  std::vector<const std::string*> uPtrs = {&uA, &uB};
  require(lf::detail::buildMergedFlatA3m(uPtrs, seqs, false, flatMergedU), "buildMergedFlatA3m ok");
  require(flatMergedU.depth == parsedU.depth && flatMergedU.length == parsedU.length, "merged dims");
  for (int r = 0; r < flatMergedU.depth; ++r) {
    require(std::memcmp(flatMergedU.rowSeq(r), parsedU.sequences[r].data(), (size_t)flatMergedU.length) == 0, "merged seq parity");
    const uint8_t* dr = flatMergedU.rowDel(r);
    const size_t base = (size_t)r * (size_t)flatMergedU.length;
    for (int c = 0; c < flatMergedU.length; ++c) {
      const int d = (dr[c] == 255 && flatMergedU.hasOverflow())
                  ? lf::detail::lookupOverflow(flatMergedU.delOverflow, base + (size_t)c)
                  : (int)dr[c];
      require(d == parsedU.deletions[r][c], "merged del parity");
    }
  }

  // Fallback chain sequence with ambiguous protein letters (U/B/Z/O/J) must normalize identically to parseA3m.
  {
    const std::string qAmb = "ACDUOBJZEF";
    std::vector<const std::string*> ptrs = {&uA, nullptr};
    std::vector<std::string> ambSeqs = {qA, qAmb};
    lf::detail::FlatA3m fAmb;
    require(lf::detail::buildMergedFlatA3m(ptrs, ambSeqs, false, fAmb), "buildMergedFlatA3m ambig fallback");
    const std::string refM = lf::mergeRowAlignedChainA3ms({uA, ">query\n" + qAmb + "\n"}, false);
    const lf::A3m refP = lf::parseA3m(refM, false);
    require(fAmb.depth == refP.depth && fAmb.length == refP.length, "ambig fallback dims");
    require(std::memcmp(fAmb.rowSeq(0), refP.sequences[0].data(), (size_t)fAmb.length) == 0, "ambig fallback normalized");
  }

  std::string pairedStr;
  require(lf::pairA3msBySpecies(rawP, false, pairable, pairedStr), "pairA3msBySpecies ok");
  const lf::A3m parsedP = lf::parseA3m(pairedStr, false);
  lf::detail::FlatA3m flatPaired;
  require(lf::pairA3msBySpeciesFlat(rawP, false, pairable, flatPaired), "pairA3msBySpeciesFlat ok");
  require(flatPaired.depth == parsedP.depth && flatPaired.length == parsedP.length, "paired dims");
  for (int r = 0; r < flatPaired.depth; ++r) {
    require(std::memcmp(flatPaired.rowSeq(r), parsedP.sequences[r].data(), (size_t)flatPaired.length) == 0, "paired seq parity");
    const uint8_t* dr = flatPaired.rowDel(r);
    const size_t base = (size_t)r * (size_t)flatPaired.length;
    for (int c = 0; c < flatPaired.length; ++c) {
      const int d = (dr[c] == 255 && flatPaired.hasOverflow())
                  ? lf::detail::lookupOverflow(flatPaired.delOverflow, base + (size_t)c)
                  : (int)dr[c];
      require(d == parsedP.deletions[r][c], "paired del parity");
    }
  }

  lf::Alignment al;
  al.present = true; al.blocks = true; al.hasPaired = true; al.hasUnpaired = true;
  al.paired = pairedStr; al.unpaired = mergedU;
  std::vector<std::string> colKinds(qA.size() + qB.size(), "protein");
  std::vector<int> chainOfCol(qA.size() + qB.size());
  for (size_t i = 0; i < qA.size(); ++i) chainOfCol[i] = 1;
  for (size_t i = 0; i < qB.size(); ++i) chainOfCol[qA.size() + i] = 2;

  for (int cap : {0, 64}) {
    const lf::FlatMsaRows ref = lf::af3MsaFromA3mFlat(al, &colKinds, cap, &chainOfCol);
    lf::detail::FlatA3m fp, fu, fprof;
    require(lf::pairA3msBySpeciesFlat(rawP, false, pairable, fp), "rebuild fp");
    require(lf::detail::buildMergedFlatA3m(uPtrs, seqs, false, fu), "rebuild fu");
    const lf::FlatMsaRows got = lf::af3MsaFromPreparsedFlat(
        true, std::move(fp), true, std::move(fu), false, std::move(fprof),
        &colKinds, cap, &chainOfCol);
    require(ref.rows == got.rows && ref.width == got.width && ref.unpairedFrom == got.unpairedFrom
            && ref.hasProfile == got.hasProfile && ref.profileRows == got.profileRows
            && ref.profileWidth == got.profileWidth, "af3Msa meta parity");
    require(ref.msa == got.msa && ref.deletionMatrix == got.deletionMatrix
            && ref.profileMsa == got.profileMsa && ref.profileDel8 == got.profileDel8
            && ref.profileDelOverflow == got.profileDelOverflow, "af3Msa data parity");
    hashBytes(got.msa.data(), got.msa.size());
    hashBytes(got.deletionMatrix.data(), got.deletionMatrix.size());
    hashBytes(got.profileMsa.data(), got.profileMsa.size());
  }
}

void testBoltzAndProtenixAndEntries() {
  const std::string qA = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";  // 40
  const std::string qB = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIV";  // 40
  const std::string uA = makeA3m(qA, 2500, 101, true, true, false);
  const std::string pA = makeA3m(qA, 600, 102, true, false, false);
  const std::string uB = makeA3m(qB, 2400, 103, true, false, false);
  const std::string pB = makeA3m(qB, 600, 104, true, true, false);

  lf::FeaturiseOptions fopt;
  fopt.chainKinds = {"protein", "protein"};
  lf::Batch base = lf::featuriseProtein(qA + ":" + qB, fopt);

  for (bool if2 : {false, true}) {
    const size_t cap = if2 ? 16384 : 8192;
    lf::Batch bRef = base, bGot = base;
    std::vector<std::vector<lf::BoltzSeq>> refMsas = {lf::boltzChainMsa(pA, uA, cap), lf::boltzChainMsa(pB, uB, cap)};
    std::vector<lf::FlatBoltzMsa> gotMsas = {lf::boltzChainMsaFlat(pA, uA, cap, if2, true),
                                             lf::boltzChainMsaFlat(pB, uB, cap, if2, true)};
    require(lf::applyBoltzMsa(bRef, refMsas, if2) == lf::applyBoltzMsaFlat(bGot, gotMsas, if2), "boltz applied parity");
    require(bRef.sequences == bGot.sequences && bRef.msa == bGot.msa && bRef.deletionMatrix == bGot.deletionMatrix
            && bRef.msaMask == bGot.msaMask && bRef.msaPaired == bGot.msaPaired
            && bRef.msaPairedBits == bGot.msaPairedBits && bRef.profile == bGot.profile
            && bRef.deletionMean == bGot.deletionMean, "boltz batch exact parity");
    hashBytes(bGot.msa.data(), bGot.msa.size());
    hashBytes(bGot.deletionMatrix.data(), bGot.deletionMatrix.size());
    hashBytes(bGot.profile.data(), bGot.profile.size() * sizeof(float));
    hashBytes(bGot.deletionMean.data(), bGot.deletionMean.size() * sizeof(float));

    lf::Entries eRef, eGot;
    lf::addBatch(eRef, bRef, true);
    std::vector<int> prealloc;
    if (!bGot.msaPairedBits) prealloc.resize(bGot.msa.size());
    lf::Batch bMove = bGot;
    lf::addBatchConsume(eGot, bMove, true, false, prealloc.empty() ? nullptr : &prealloc);
    require(eRef.list.size() == eGot.list.size(), "entries count parity");
    for (size_t i = 0; i < eRef.list.size(); ++i) {
      require(eRef.list[i].name == eGot.list[i].name && eRef.list[i].kind == eGot.list[i].kind
              && eRef.list[i].value == eGot.list[i].value && eRef.list[i].size() == eGot.list[i].size(), "entries meta");
      if (eRef.list[i].size() > 0)
        require(std::memcmp(eRef.list[i].data(), eGot.list[i].data(), eRef.list[i].size() * 4) == 0, "entries bytes");
    }
    hashEntries(eGot);
  }

  for (size_t n : {(size_t)1, (size_t)7, (size_t)8, (size_t)15, (size_t)31, (size_t)32, (size_t)33, (size_t)65, (size_t)257}) {
    lf::Batch b;
    b.msa.resize(n);
    b.deletionMatrix.resize(n);
    b.msaMask.resize(n);
    b.msaPaired.resize(n);
    for (size_t i = 0; i < n; ++i) {
      b.msa[i] = (int8_t)((int)(i % 33) - 1);
      b.deletionMatrix[i] = (uint8_t)((i * 37) % 256);
      b.msaMask[i] = (uint8_t)(i & 1u);
      b.msaPaired[i] = (int)((i >> 1) & 1u);
    }
    for (bool pairedBits : {false, true}) {
      b.msaPairedBits = pairedBits;
      std::vector<int> origPaired = b.msaPaired;
      std::vector<int> out;
      if (pairedBits) {
        lf::packMsaCellsInto(b, b.msaPaired);
        out = b.msaPaired;
        b.msaPaired = origPaired;
      } else {
        lf::packMsaCellsInto(b, out);
      }
      for (size_t i = 0; i < n; ++i) {
        const int ref = (((int)(uint8_t)b.msa[i]) & 0xff)
            | (((int)b.deletionMatrix[i]) << 8)
            | ((b.msaMask[i] ? 1 : 0) << 16)
            | ((pairedBits && origPaired[i] ? 1 : 0) << 17);
        require(out[i] == ref, "packMsaCellsInto exact");
      }
      hashBytes(out.data(), out.size() * sizeof(int));
    }
  }

  {
    lf::FeaturiseOptions pOpt;
    pOpt.chainKinds = {"protein", "protein", "rna"};
    lf::Batch b = lf::featuriseProtein(qA + ":" + qA + ":ACGUACGU", pOpt);
    std::vector<lf::PxChain> pcs = {
        {qA, "protein", pA, uA},
        {qA, "protein", pA, uA},
        {"ACGUACGU", "rna", "", ""},
    };
    const bool applied = lf::applyProtenixMsa(b, pcs);
    require(applied && b.sequences > 1000, "protenix applied");
    hashU64((uint64_t)b.sequences);
    hashBytes(b.msa.data(), b.msa.size());
    hashBytes(b.deletionMatrix.data(), b.deletionMatrix.size());
    hashBytes(b.profile.data(), b.profile.size() * sizeof(float));
    hashBytes(b.deletionMean.data(), b.deletionMean.size() * sizeof(float));
  }
}

void testChemBatch() {
  std::vector<std::pair<std::string, std::string>> items = {
      {"CCO", "LIG1"},
      {"Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", "LIG2"},
      {"CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O", "LIG3"}
  };
  auto batch = lf::chem::smilesComponentsBatch(items);
  require(batch.size() == items.size(), "chem batch count");
  for (size_t i = 0; i < items.size(); ++i) {
    auto single = lf::chem::smilesComponent(items[i].first, items[i].second);
    require(batch[i].atoms.size() == single.atoms.size() && batch[i].bonds.size() == single.bonds.size(), "chem graph parity");
    for (size_t a = 0; a < single.atoms.size(); ++a) {
      require(batch[i].atoms[a].name == single.atoms[a].name
              && batch[i].atoms[a].element == single.atoms[a].element
              && batch[i].atoms[a].charge == single.atoms[a].charge, "chem atom parity");
      double c1[3] = {batch[i].atoms[a].x, batch[i].atoms[a].y, batch[i].atoms[a].z};
      double c2[3] = {single.atoms[a].x, single.atoms[a].y, single.atoms[a].z};
      for (int d = 0; d < 3; ++d) {
        uint64_t b1 = 0, b2 = 0;
        std::memcpy(&b1, &c1[d], 8);
        std::memcpy(&b2, &c2[d], 8);
        require(b1 == b2, "chem 0-ULP coords parity");
        hashU64(b1);
      }
    }
  }
  requireThrowsContains([&] {
    lf::chem::smilesComponentsBatch({{"CCO", "L1"}, {"INVALID(((", "L2"}, {"ALSO_BAD[[[", "L3"}});
  }, "INVALID(((", "chem batch error precedence");
}

void testAf2AndAf3AllTenFamilies() {
  const std::string qA = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";  // 40
  const std::string qB = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIV";  // 40
  {
    const std::string big = makeA3m(qA, 45000, 77, false, true, false);
    require(big.size() > (size_t)2 * 1024 * 1024, "af2 big > 2MB");
    lf::Af2Options opt;
    opt.recycles = 1;
    opt.maxMsa = 128;
    opt.maxExtra = 256;
    opt.seed = 42;
    auto f = lf::makeA3mFeatures(big, opt);
    require(f.length == (int)qA.size() && !f.passes.empty(), "af2 features valid");
    hashU64((uint64_t)f.length);
    for (const auto& pass : f.passes) {
      hashU64((uint64_t)pass.centres);
      hashU64((uint64_t)pass.extras);
      if (!pass.msaFeat.empty()) hashBytes(pass.msaFeat.data(), pass.msaFeat.size() * sizeof(float));
      if (!pass.extraMsa.empty()) hashBytes(pass.extraMsa.data(), pass.extraMsa.size() * sizeof(float));
    }
  }

  const std::string uA = makeA3m(qA, 320, 201, true, true, false);
  const std::string pA = makeA3m(qA, 160, 202, true, false, false);
  const std::string uB = makeA3m(qB, 280, 203, true, false, false);
  const std::string pB = makeA3m(qB, 160, 204, true, false, false);
  const std::string cifA = makeSyntheticCif(qA, "A");
  const std::string cifB = makeSyntheticCif(qB, "B");

  lf::Json job = lf::input::object();
  lf::input::field(job, "name") = lf::input::value("featurise_pools_smoke");
  lf::Json seqs = lf::input::array();
  auto makeProt = [&](const std::string& id, const std::string& seq, const std::string& u, const std::string& p, const std::string& cif) {
    lf::Json wrap = lf::input::object(), pr = lf::input::object();
    lf::input::field(pr, "id") = lf::input::value(id);
    lf::input::field(pr, "sequence") = lf::input::value(seq);
    lf::input::field(pr, "unpairedMsa") = lf::input::value(u);
    lf::input::field(pr, "pairedMsa") = lf::input::value(p);
    lf::Json tmpls = lf::input::array(), tmpl = lf::input::object();
    lf::input::field(tmpl, "mmcif") = lf::input::value(cif);
    lf::Json qIdx = lf::input::array(), tIdx = lf::input::array();
    for (size_t i = 0; i < seq.size(); ++i) { qIdx.a.push_back(lf::input::number((double)i)); tIdx.a.push_back(lf::input::number((double)i)); }
    lf::input::field(tmpl, "queryIndices") = std::move(qIdx);
    lf::input::field(tmpl, "templateIndices") = std::move(tIdx);
    tmpls.a.push_back(std::move(tmpl));
    lf::input::field(pr, "templates") = std::move(tmpls);
    lf::input::field(wrap, "protein") = std::move(pr);
    return wrap;
  };
  seqs.a.push_back(makeProt("A", qA, uA, pA, cifA));
  seqs.a.push_back(makeProt("B", qB, uB, pB, cifB));
  {
    lf::Json wrap = lf::input::object(), rna = lf::input::object();
    lf::input::field(rna, "id") = lf::input::value("C");
    lf::input::field(rna, "sequence") = lf::input::value("ACGUACGU");
    lf::input::field(rna, "unpairedMsa") = lf::input::value(">query\nACGUACGU\n");
    lf::input::field(wrap, "rna") = std::move(rna);
    seqs.a.push_back(std::move(wrap));
  }
  {
    lf::Json wrap = lf::input::object(), lig = lf::input::object();
    lf::input::field(lig, "id") = lf::input::value("D");
    lf::input::field(lig, "smiles") = lf::input::value("CCO");
    lf::input::field(wrap, "ligand") = std::move(lig);
    seqs.a.push_back(std::move(wrap));
  }
  {
    lf::Json wrap = lf::input::object(), lig = lf::input::object();
    lf::input::field(lig, "id") = lf::input::value("E");
    lf::input::field(lig, "smiles") = lf::input::value("c1ccccc1C(=O)O");
    lf::input::field(wrap, "ligand") = std::move(lig);
    seqs.a.push_back(std::move(wrap));
  }
  lf::input::field(job, "sequences") = std::move(seqs);

  namespace fs = std::filesystem;
  const fs::path jobPath = fs::temp_directory_path() / "cf_featurise_pools_job.json";
  lf::input::write(jobPath, lf::input::dump(job));
  lf::Json jobNoSmiles = job;
  jobNoSmiles.o[1].second.a.resize(3);  // protein A, protein B, RNA C (no SMILES for helixfold3)
  const fs::path jobNoSmilesPath = fs::temp_directory_path() / "cf_featurise_pools_job_nosmi.json";
  lf::input::write(jobNoSmilesPath, lf::input::dump(jobNoSmiles));

  const char* families[] = {
      "alphafold3", "openbind0", "helixfold3", "opendde_v2", "mol1",
      "protenix2", "boltz2", "intellifold2", "chai1", "rosettafold3"
  };
  for (const char* fam : families) {
    const fs::path& jp = (std::strcmp(fam, "helixfold3") == 0) ? jobNoSmilesPath : jobPath;
    lf::Args args({std::string("--family=") + fam, "--job=" + jp.string(), "--seed=42", "--no-weights"});
    auto exp = lf::exportAf3(args);
    require(exp.tokens > 80 && !exp.entries.list.empty(), fam);
    hashStr(fam);
    hashU64((uint64_t)exp.tokens);
    hashEntries(exp.entries);
    hashStr(exp.pdb);
    hashStr(exp.components);
  }
  // Verify batched SMILES ligands preserve canonicalSmilesNames bond atom remapping (#204) on Boltz-2.
  {
    lf::Json bondJob = lf::input::object();
    lf::input::field(bondJob, "name") = lf::input::value("boltz_smiles_bond_batch");
    lf::Json bSeqs = lf::input::array();
    {
      lf::Json w = lf::input::object(), p = lf::input::object();
      lf::input::field(p, "id") = lf::input::value("A");
      lf::input::field(p, "sequence") = lf::input::value("ACDEF");
      lf::input::field(w, "protein") = std::move(p);
      bSeqs.a.push_back(std::move(w));
    }
    for (const auto& [cid, sm] : std::vector<std::pair<const char*, const char*>>{{"B", "c1ccccc1"}, {"C", "CCO"}}) {
      lf::Json w = lf::input::object(), l = lf::input::object();
      lf::input::field(l, "id") = lf::input::value(cid);
      lf::input::field(l, "smiles") = lf::input::value(sm);
      lf::input::field(w, "ligand") = std::move(l);
      bSeqs.a.push_back(std::move(w));
    }
    lf::input::field(bondJob, "sequences") = std::move(bSeqs);
    lf::Json bonded = lf::input::array(), pair = lf::input::array(), e1 = lf::input::array(), e2 = lf::input::array();
    e1.a.push_back(lf::input::value("A")); e1.a.push_back(lf::input::number(2)); e1.a.push_back(lf::input::value("SG"));
    e2.a.push_back(lf::input::value("C")); e2.a.push_back(lf::input::number(1)); e2.a.push_back(lf::input::value("C1"));
    pair.a.push_back(std::move(e1)); pair.a.push_back(std::move(e2));
    bonded.a.push_back(std::move(pair));
    lf::input::field(bondJob, "bondedAtomPairs") = std::move(bonded);
    const fs::path bondJobPath = fs::temp_directory_path() / "cf_featurise_pools_bond_job.json";
    lf::input::write(bondJobPath, lf::input::dump(bondJob));
    lf::Args args({"--family=boltz2", "--job=" + bondJobPath.string(), "--seed=42", "--no-weights"});
    auto exp = lf::exportAf3(args);
    require(exp.tokens > 5 && !exp.entries.list.empty(), "boltz2 batched SMILES bond remap");
    hashEntries(exp.entries);
    std::error_code ec2;
    fs::remove(bondJobPath, ec2);
  }
  requireThrowsContains([&] {
    lf::Args args({"--family=helixfold3", "--job=" + jobPath.string(), "--seed=42", "--no-weights"});
    lf::exportAf3(args);
  }, "SMILES", "helixfold3 smiles refusal");
  std::error_code ec;
  fs::remove(jobPath, ec);
  fs::remove(jobNoSmilesPath, ec);
}

}  // namespace

int main() try {
  testMsa();
  testBoltzAndProtenixAndEntries();
  testChemBatch();
  testAf2AndAf3AllTenFamilies();
  std::printf("PASS featurise_pools_perf_parity_test DIGEST=0x%016llx\n", (unsigned long long)gDigest);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
  return 1;
}
