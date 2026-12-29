// Standalone 0-ULP / byte-exact parity, edge-case, negative-refusal, and 7-round paired ABBA
// benchmark suite for featurise/esmfold2_export.h (lf::exportEsmfold2).
//
// Compile & run (default < 2 s; pass --bench for 7-round paired ABBA timings):
//   g++ -std=c++17 -O2 -ffp-contract=off -pthread -Wall -Wextra -I. -Ifeaturise featurise/esmfold2_export_perf_parity_test.cpp -ldl -o esmfold2_export_perf_parity_test && ./esmfold2_export_perf_parity_test --bench
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "esmfold2_export.h"

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

void check(bool ok, const std::string& msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

uint64_t hashExport(const lf::Esmfold2Export& x) {
  uint64_t h = 14695981039346656037ULL;
  for (const auto& item : x.entries.list) {
    fnvMix(h, &item.kind, 1);
    fnvMix(h, item.name.data(), item.name.size());
    fnvMix(h, item.value.data(), item.value.size());
    const size_t sz = item.size();
    fnvMix(h, &sz, sizeof(sz));
    if (sz) fnvMix(h, item.data(), sz * 4);
  }
  fnvMix(h, x.pdb.data(), x.pdb.size());
  fnvMix(h, x.components.data(), x.components.size());
  for (const auto& s : x.said) fnvMix(h, s.data(), s.size());
  for (const auto& c : x.chainIds) fnvMix(h, c.data(), c.size());
  return h;
}

// ---- Verbatim unmodified pre-optimization reference implementation (67daf83) ----
namespace ref {
using namespace lf;

inline std::vector<DeclaredBond> esmfold2DeclaredBondsRef(const Expanded& request, const Json& raw) {
  const Json& job = raw.isArray() ? raw.a.at(0) : raw;
  const Json* topology = job.get("_bondsAreTopology");
  if (topology && topology->kind != Json::Bool) throw std::runtime_error("_bondsAreTopology must be boolean");
  const bool isTopology = topology && topology->b;
  const Json *pairs = job.get("bondedAtomPairs"), *orders = job.get("bondedAtomOrders"), *types = job.get("bondedAtomTypes");
  if (!Json::absent(pairs) && !pairs->isArray()) throw std::runtime_error("bondedAtomPairs must be a list");
  const size_t pairCount = Json::absent(pairs) ? 0 : pairs->a.size();
  if (!Json::absent(types) && (!types->isArray() || types->a.size() != pairCount))
    throw std::runtime_error("bondedAtomTypes must match bondedAtomPairs");
  if (!Json::absent(orders) && (!orders->isArray() || orders->a.size() != pairCount))
    throw std::runtime_error("bondedAtomOrders must match bondedAtomPairs");
  std::vector<size_t> covalent;
  for (size_t i = 0; i < pairCount; ++i)
    if (Json::absent(types) || jsString(&types->a[i]) != "metalc") covalent.push_back(i);
  const size_t count = covalent.size();
  if (count > request.bonds.size()) throw std::runtime_error("Topology bond metadata exceeds the expanded bond graph");
  auto letter = [&](const BondEnd& e) {
    return e.asym >= 0 && e.asym < (int)request.chains.size() && e.residue >= 1 &&
           e.residue <= (int)request.chains[e.asym].size() ? request.chains[e.asym][e.residue - 1] : '\0';
  };
  auto modified = [&](const BondEnd& e) {
    for (const auto& m : request.modifications) if (m.chain == e.asym && m.position == e.residue) return true;
    return false;
  };
  std::vector<DeclaredBond> retained;
  for (size_t i = 0; i < request.bonds.size(); ++i) {
    const auto& bond = request.bonds[i];
    if (i < count) {
      const std::string kind = Json::absent(types) ? "covale" : jsString(&types->a[covalent[i]]);
      std::string order = Json::absent(orders) ? std::string() : jsString(&orders->a[covalent[i]]);
      for (auto& c : order) c = (char)std::tolower((unsigned char)c);
      const bool single = order == "sing" && kind == "covale";
      const auto &a = bond.from, &b = bond.to;
      if (isTopology && single && a.asym == b.asym && letter(a) && letter(b) && a.hasAtom && b.hasAtom &&
          implicitBackboneLink(request.chainKinds[a.asym], letter(a), letter(b), modified(a), modified(b),
                               a.residue, a.atom, b.residue, b.atom)) continue;
    }
    retained.push_back(bond);
  }
  return retained;
}

inline Esmfold2Export exportEsmfold2(const Args& args) {
  Esmfold2Export out;
  std::string sequence = upper(trimWs(args.option("sequence")));
  if (args.positional.empty() || (sequence.empty() && args.option("job").empty()))
    throw std::runtime_error("usage: ef2-featurise <out dir> --sequence=<SEQ>[:<SEQ>...] [--kinds=protein,dna,...] [--ligands=GOL,ATP]"
                             " [--smiles=OCC(O)CO|...] [--modify=SEP@3[@chain]] | --job=<AF3 job.json>");
  std::string kinds = args.option("kinds");
  ComponentSource components(args);
  Expanded request;
  std::vector<DeclaredBond> declaredBonds;
  bool haveJob = false;
  double jobSeed = -1;
  std::vector<OptText> jobUnpaired, jobPaired;
  std::optional<Json> jobDoc;
  if (!args.option("job").empty()) {
    if (!sequence.empty()) throw std::runtime_error("--job and --sequence both name the input");
    {
      const std::string text = readFile(args.option("job"));
      try { jobDoc = parseJson(text); }
      catch (const std::exception& e) { throw Refusal(std::string("that is not JSON: ") + e.what()); }
    }
    Job job = jobFromJson(*jobDoc);
    if (job.hasSeed) jobSeed = job.seed;
    for (auto& note : job.notes) out.said.push_back("job: " + note);
    if (job.hasAlignments && args.option("a3m").empty()) {
      jobUnpaired = job.unpaired;
      jobPaired = job.paired;
    }
    request = expandEntities(job.entities);
    out.chainIds = chainIdsByAsym(request);
    checkConstraints(request.constraints, "esmfold2", "ESMFold2");
    for (auto& t : request.templates)
      if (t.second.kind == "upload") throw std::runtime_error("ESMFold2 takes no template; this job has one");
    const Json& jobBody = jobDoc->isArray() ? jobDoc->a.at(0) : *jobDoc;
    if (const Json* cyclic = jobBody.get("cyclicChains");
        !Json::absent(cyclic) && (!cyclic->isArray() || !cyclic->a.empty()))
      throw std::runtime_error("ESMFold2 takes no cyclic chain; cyclicChains is supported only by Chai-1 (--model=chai1)");
    declaredBonds = esmfold2DeclaredBondsRef(request, *jobDoc);
    haveJob = true;
    sequence = request.sequence;
    kinds.clear();
    for (size_t i = 0; i < request.chainKinds.size(); ++i) kinds += (i ? "," : "") + request.chainKinds[i];
    if (!job.userCcd.empty()) components.addUserCcd(job.userCcd);
  }
  if (!jobUnpaired.empty() || !args.option("a3m").empty())
    if (const std::string base = esmfold2NoAlignmentCheckpoint(args.option("weights")); !base.empty())
      throw std::runtime_error(base + " folds from the sequence alone (it reads no alignment)");
  FeaturiseOptions o;
  std::map<int, std::map<std::string, std::string>> smilesRenames;
  auto canonicalSmilesLigand = [&](const std::string& smiles, const std::string& code) {
    std::map<std::string, std::string> rename;
    o.ligands.push_back(chem::canonicallyNamed(chem::smilesComponent(smiles, code), &rename));
    smilesRenames[(int)o.ligands.size() - 1] = std::move(rename);
  };
  if (haveJob) {
    for (auto& l : request.ligands) {
      if (l.kind == LigandRef::Code) o.ligands.push_back(components.get(l.code));
      else if (l.kind == LigandRef::Chain) {
        std::vector<Component> parts;
        for (auto& c : l.codes) parts.push_back(components.get(c));
        o.ligands.push_back(ligandChain(parts));
      } else canonicalSmilesLigand(l.smiles, l.code.empty() ? "LIG" : l.code);
    }
    for (auto& m : request.modifications) o.modifications.push_back({m.chain, (int)m.position, components.get(m.code)});
  }
  for (auto& code : splitNonEmpty(args.option("ligands"), ',')) o.ligands.push_back(components.get(code));
  std::vector<std::string> ligandSmiles = splitNonEmpty(args.option("smiles"), '|');
  for (auto& piece : ligandSmiles) piece = trimWs(piece);
  appendChainIds(out.chainIds, splitNonEmpty(args.option("ligands"), ',').size() + ligandSmiles.size());
  {
    std::vector<std::string> seen;
    for (auto& s : ligandSmiles) {
      size_t at = std::find(seen.begin(), seen.end(), s) - seen.begin();
      if (at == seen.size()) seen.push_back(s);
      canonicalSmilesLigand(s, ligandName(at));
    }
  }
  if (!kinds.empty()) o.chainKinds = splitOn(kinds, ',');
  std::vector<std::string> modifyUserCodes;
  for (const auto& entry : components.user) modifyUserCodes.push_back(entry.first);
  const size_t modifyFrom = o.modifications.size();
  for (auto& spec : splitNonEmpty(args.option("modify"), ',')) {
    const ChainModification m = modifySpec(spec, sequence);
    for (size_t k = modifyFrom; k < o.modifications.size(); ++k)
      if (o.modifications[k].chain == m.chain && o.modifications[k].position == (int)m.position)
        throw std::runtime_error("--modify=" + spec + ": two modifications on residue " + jsNumber(m.position)
                                 + " of chain " + std::to_string(m.chain));
    const Component component = components.get(m.code);
    const std::string kind = (size_t)m.chain < o.chainKinds.size() ? o.chainKinds[m.chain] : "protein";
    if (const auto problem = modificationProblem({m.code, m.position}, splitNonEmpty(sequence, ':')[m.chain], modifyUserCodes, kind))
      throw std::runtime_error("--modify=" + spec + ": " + *problem);
    o.modifications.push_back({m.chain, (int)m.position, component});
  }
  if (haveJob) {
    const int polymerCount = (int)splitNonEmpty(sequence, ':').size();
    remapSmilesBondAtoms(request.bonds, polymerCount, smilesRenames);
    remapSmilesBondAtoms(request.coordinationBonds, polymerCount, smilesRenames);
    remapSmilesBondAtoms(declaredBonds, polymerCount, smilesRenames);
    o.bonds = declaredBonds;
    o.coordinationBonds = request.coordinationBonds;
  }
  o.terminalAtoms = 1;
  o.symmetriseBonds = true;
  o.declaredPolymerBonds = 1;
  o.keepLigandLeavingAtoms = true;
  o.declaredBondLeavingAtoms = true;
  o.bondedLigandLeavingAll = true;
  o.modifiedTerminalLast = true;
  o.atomizedBackboneBonds = 3;
  o.esmfold2Conformers = true;
  o.hasUnpairedFrom = false;
  const auto numbering = jobDoc ? readResidueNumbering(*jobDoc, args) : ResidueNumbering{};
  jobDoc.reset();
  o.modelResidueNumbers = numbering.model;
  Batch b = featuriseProtein(sequence, o);
  const int T = b.tokens, dense = b.dense, CLASSES = 33, UNKNOWN = 22;
  const int MOL_PROTEIN = 0, MOL_DNA = 1, MOL_RNA = 2, MOL_NONPOLYMER = 3;
  std::vector<int> molType(T, 0);
  std::vector<char> ligandToken(T, 0), atomised(T, 0);
  for (auto& s : b.ligandSpans) for (int t = s.from; t < s.from + s.count; ++t) ligandToken[t] = 1;
  for (int t = 0; t < T; ++t) {
    if (ligandToken[t]) { molType[t] = MOL_NONPOLYMER; continue; }
    const std::string& kind = b.chainKinds[(int)b.chainOfResidue[b.residueOfToken[t]]];
    molType[t] = kind == "dna" ? MOL_DNA : kind == "rna" ? MOL_RNA : MOL_PROTEIN;
  }
  for (auto& s : b.modifiedSpans) if (!s.oneToken) for (int t = s.from; t < s.from + s.count; ++t) atomised[t] = 1;
  int live = 0;
  for (float m : b.refMask) live += m != 0;
  int atoms = (live + 31) / 32 * 32;
  std::vector<float> refPos((size_t)atoms * 3, 0), refCharge(atoms, 0), mask(atoms, 0);
  std::vector<int> refElement(atoms, 0), refNames((size_t)atoms * 4, 0), refSpaceUid(atoms, 0), atomToToken(atoms, 0), denseSlot(atoms, -1);
  {
    int at = 0;
    for (int t = 0; t < T; ++t)
      for (int slot = 0; slot < dense; ++slot) {
        int from = t * dense + slot;
        if (b.refMask[from] == 0) continue;
        const bool unknownNucleotide = b.aatype[t] == 30 && !atomised[t] && molType[t] != MOL_PROTEIN && molType[t] != MOL_NONPOLYMER;
        for (int x = 0; x < 3; ++x) refPos[at * 3 + x] = unknownNucleotide ? 0.f : b.refPos[from * 3 + x];
        refCharge[at] = b.refCharge[from]; refElement[at] = b.refElement[from];
        for (int i = 0; i < 4; ++i) refNames[at * 4 + i] = b.refAtomNameChars[from * 4 + i];
        refSpaceUid[at] = b.refSpaceUid[from]; atomToToken[at] = t; denseSlot[at] = from; mask[at] = 1;
        ++at;
      }
  }
  auto esmfold2Aatype = [&](int af3) {
    if (af3 >= 0 && af3 <= 19) return af3 + 2;
    if (af3 >= 22 && af3 <= 25) return af3 + 1;
    if (af3 >= 26 && af3 <= 29) return af3 + 2;
    return UNKNOWN;
  };
  static const int ESM_ID[22] = {0, 0, 5, 10, 17, 13, 23, 16, 9, 6, 21, 12, 4, 15, 20, 18, 14, 8, 11, 22, 19, 7};
  std::vector<float> aatype((size_t)T * CLASSES, 0);
  std::vector<int> residueType(T), inputIds(T);
  for (int t = 0; t < T; ++t) {
    int code = molType[t] == MOL_NONPOLYMER || atomised[t] ? UNKNOWN
             : b.aatype[t] == 30 && molType[t] == MOL_RNA ? 27 : b.aatype[t] == 30 && molType[t] == MOL_DNA ? 32
             : esmfold2Aatype(b.aatype[t]);
    residueType[t] = code;
    aatype[(size_t)t * CLASSES + code] = 1;
    int id = code >= 2 && code <= 21 ? ESM_ID[code] : 24;
    inputIds[t] = molType[t] == MOL_PROTEIN && !atomised[t] ? id : 24;
  }
  auto zeroBase = [](const std::vector<int>& v) { std::vector<int> o(v.size()); for (size_t i = 0; i < v.size(); ++i) o[i] = v[i] - 1; return o; };
  std::vector<int> residueIndex = zeroBase(numberedResidues(b, numbering.model)), tokenIndex = zeroBase(b.tokenIndex), asymId = zeroBase(b.asymId),
                   entityId = zeroBase(b.entityId), symId = zeroBase(b.symId);
  Entries& E = out.entries;
  E.i("residue_index", residueIndex); E.i("token_index", tokenIndex); E.i("asym_id", asymId);
  E.i("entity_id", entityId); E.i("sym_id", symId); E.i("mol_type", molType);
  E.i("res_type", residueType); E.i("input_ids", inputIds);
  {
    int bins = 128;
    std::string bundle = args.option("weights");
    if (!bundle.empty() && !isFloat32Export(bundle)) bins = esmfold2BlobBins(bundle);
    if (bins != 128 && bins != 64) throw std::runtime_error("a " + std::to_string(bins) + "-bin distogram: only 128 (2-52) and 64 (AF3's) are known");
    auto klass = [&](int t) {
      if (molType[t] == MOL_NONPOLYMER) return 1;
      if (molType[t] != MOL_PROTEIN) return 0;
      int at = residueType[t] - 2;
      return at >= 0 && at < 20 ? 2 + at : 22;
    };
    static const int LIGAND_PROTEIN[20] = {5, 8, 7, 7, 6, 7, 7, 5, 8, 6, 7, 7, 8, 8, 6, 6, 6, 7, 8, 6};
    auto angstroms = [&](int a, int c) -> double {
      auto kindOf = [](int k) { return k == 0 ? std::string("nucleic") : k == 1 ? std::string("ligand") : std::string("protein"); };
      std::string ka = kindOf(a), kb = kindOf(c);
      if (ka == "ligand" && kb == "protein" && c >= 2 && c < 22) return LIGAND_PROTEIN[c - 2];
      if (kb == "ligand" && ka == "protein" && a >= 2 && a < 22) return LIGAND_PROTEIN[a - 2];
      std::string key = ka < kb ? ka + "-" + kb : kb + "-" + ka;
      static const std::map<std::string, double> BY = {{"protein-protein", 8}, {"nucleic-protein", 10}, {"ligand-protein", 7},
                                                       {"nucleic-nucleic", 9}, {"ligand-nucleic", 7}, {"ligand-ligand", 5}};
      auto it = BY.find(key);
      return it == BY.end() ? 8 : it->second;
    };
    auto under = [&](double threshold) {
      int count = 0;
      if (bins == 128) {
        double width = (52.0 - 2.0) / 128;
        for (int bin = 0; bin < 128; ++bin) if (2 + (bin + 0.5) * width < threshold) ++count;
      } else {
        std::vector<double> breaks;
        for (int k = 0; k < 63; ++k) breaks.push_back(2.3125 + (k * (21.6875 - 2.3125)) / 62);
        double spacing = breaks[62] - breaks[61];
        auto top = [&](int bin) { return bin < 63 ? breaks[bin] : breaks[62] + spacing; };
        while (count <= 63 && top(count) <= threshold + 1e-3) ++count;
      }
      return count;
    };
    std::vector<int> classes(T);
    for (int t = 0; t < T; ++t) classes[t] = klass(t);
    int table[23][23];
    for (int a = 0; a < 23; ++a)
      for (int c = 0; c < 23; ++c) table[a][c] = under(angstroms(a, c));
    std::vector<int> counts((size_t)T * T);
    for (int i = 0; i < T; ++i) {
      const int* rowTable = table[classes[i]];
      int* dst = counts.data() + (size_t)i * T;
      for (int j = 0; j < T; ++j) dst[j] = rowTable[classes[j]];
    }
    E.i("contact_bins", std::move(counts));
    E.m("meta/contactBinsFor", bins);
  }
  {
    auto named = [&](int atom, const std::string& want) {
      for (int i = 0; i < 4; ++i) {
        int wanted = i < (int)want.size() ? (unsigned char)want[i] - 32 : 0;
        if (refNames[atom * 4 + i] != wanted) return false;
      }
      return true;
    };
    std::vector<int> preferred(T, -1), alternate(T, -1), first(T, -1), rep(T);
    for (int atom = 0; atom < atoms; ++atom) {
      if (mask[atom] == 0) continue;
      int t = atomToToken[atom];
      if (first[t] < 0) first[t] = atom;
      if (molType[t] == MOL_PROTEIN) {
        if (named(atom, "CB")) preferred[t] = atom;
        if (named(atom, "CA")) alternate[t] = atom;
      } else if (molType[t] == MOL_DNA || molType[t] == MOL_RNA) {
        if (named(atom, "C1'")) alternate[t] = atom;
        const int rt = residueType[t];
        if (rt == 27 || rt == 32) continue;
        const bool purine = rt == 23 || rt == 24 || rt == 28 || rt == 29;
        if (named(atom, purine ? "C4" : "C2")) preferred[t] = atom;
      }
    }
    for (int t = 0; t < T; ++t) {
      const int pick = preferred[t] >= 0 ? preferred[t] : alternate[t];
      rep[t] = pick >= 0 ? pick : std::max(0, first[t]);
    }
    E.i("distogram_atom_idx", rep);
  }
  {
    const int GAP = 1, UNK = 22;
    static const std::string LETTERS = "ARNDCQEGHILKMFPSTWYV";
    static const std::array<uint8_t, 256> AA_CODE = [] {
      std::array<uint8_t, 256> t;
      t.fill((uint8_t)UNK);
      t[(unsigned char)'-'] = (uint8_t)GAP;
      for (size_t i = 0; i < LETTERS.size(); ++i) t[(unsigned char)LETTERS[i]] = (uint8_t)(i + 2);
      return t;
    }();
    static const std::array<uint8_t, 256> A3M_DISPATCH = [] {
      std::array<uint8_t, 256> t;
      t.fill((uint8_t)(UNK + 2));
      t[0] = 0;
      for (int c = 1; c < 256; ++c) {
        if (std::isspace(c)) t[c] = 0;
        else if (c == '.' || (c >= 'a' && c <= 'z')) t[c] = 1;
        else t[c] = (uint8_t)(AA_CODE[(unsigned char)std::toupper(c)] + 2);
      }
      return t;
    }();
    struct Msa {
      std::vector<uint8_t> codes;
      std::vector<int> dels;
      std::vector<size_t> offsets;
      size_t numRows() const { return offsets.empty() ? 0 : offsets.size() - 1; }
      size_t rowSize(size_t r) const { return offsets[r + 1] - offsets[r]; }
    };
    auto parse = [&](const std::string& text) {
      Msa m;
      const char* const data = text.data();
      const size_t n = text.size();
      m.codes.reserve(n);
      m.dels.reserve(n);
      bool started = false;
      int ins = 0;
      for (size_t pos = 0; pos <= n;) {
        const void* nl = pos < n ? std::memchr(data + pos, '\n', n - pos) : nullptr;
        const size_t end = nl ? (size_t)((const char*)nl - data) : n;
        const size_t nextPos = nl ? end + 1 : n + 1;
        if (pos < end && data[pos] == '>') {
          if (started) m.offsets.push_back(m.codes.size());
          else m.offsets.push_back(0);
          started = true;
          ins = 0;
        } else if (started) {
          for (size_t i = pos; i < end; ++i) {
            const uint8_t cls = A3M_DISPATCH[(unsigned char)data[i]];
            if (cls == 0) continue;
            if (cls == 1) { ++ins; continue; }
            m.codes.push_back((uint8_t)(cls - 2));
            m.dels.push_back(ins);
            ins = 0;
          }
        }
        pos = nextPos;
      }
      if (started) m.offsets.push_back(m.codes.size());
      return m;
    };
    std::vector<std::string> chainSeqs = sequence.empty() ? std::vector<std::string>{} : splitNonEmpty(sequence, ':');
    std::vector<std::string> chainKinds = kinds.empty() ? std::vector<std::string>(chainSeqs.size(), "protein") : splitOn(kinds, ',');
    std::vector<std::string> a3ms = splitOn(args.option("a3m"), ',');
    std::vector<std::pair<int, int>> firstToken;
    for (int t = 0; t < T; ++t)
      if (std::find_if(firstToken.begin(), firstToken.end(), [&](auto& p) { return p.first == asymId[t]; }) == firstToken.end())
        firstToken.push_back({asymId[t], t});
    std::vector<Msa> uniqueMsas;
    std::vector<size_t> validatedLen;
    std::map<int, size_t> chainMsaIdx;
    {
      struct ParseCacheEntry {
        uint64_t hash = 0;
        uint8_t kind = 0;
        std::string_view pView;
        std::string_view uView;
        size_t msaIdx = 0;
      };
      std::deque<std::string> ownedA3mTexts;
      std::vector<ParseCacheEntry> parseCache;
      auto hashViewFast = [](std::string_view sv) noexcept -> uint64_t {
        const size_t n = sv.size();
        if (n <= 192) return detail::hashBytes(sv.data(), n);
        const uint64_t h0 = detail::hashBytes(sv.data(), 64);
        const uint64_t h1 = detail::hashBytes(sv.data() + (n >> 1) - 32, 64);
        const uint64_t h2 = detail::hashBytes(sv.data() + n - 64, 64);
        return detail::mix64(h0 ^ detail::mix64(h1 ^ detail::mix64(h2 ^ (uint64_t)n)));
      };
      auto findCache = [&](uint8_t kind, std::string_view pv, std::string_view uv, uint64_t& outHash) -> size_t {
        outHash = detail::mix64(hashViewFast(pv) ^
                                detail::mix64(hashViewFast(uv) ^
                                              ((uint64_t)kind * 0x9e3779b97f4a7c15ULL)));
        auto viewEqual = [](std::string_view a, std::string_view b) noexcept -> bool {
          return a.size() == b.size() &&
                 (a.data() == b.data() || a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
        };
        for (const auto& e : parseCache) {
          if (e.hash == outHash && e.kind == kind &&
              viewEqual(e.pView, pv) && viewEqual(e.uView, uv)) return e.msaIdx;
        }
        return SIZE_MAX;
      };
      size_t proteinAt = 0;
      for (size_t c = 0; c < chainSeqs.size(); ++c) {
        const bool hasJobPaired = c < jobPaired.size() && jobPaired[c].present && !jobPaired[c].text.empty();
        const bool hasJobUnpaired = c < jobUnpaired.size() && jobUnpaired[c].present && !jobUnpaired[c].text.empty();
        if (c < chainKinds.size() && chainKinds[c] != "protein") {
          if (hasJobPaired || hasJobUnpaired)
            throw std::runtime_error("ESMFold2 has no encoder for supplied " + upper(chainKinds[c]) + " MSA");
          continue;
        }
        std::string path = proteinAt < a3ms.size() ? a3ms[proteinAt] : "";
        ++proteinAt;
        size_t twin = c;
        for (size_t i = 0; i < c; ++i)
          if ((i >= chainKinds.size() || chainKinds[i] == "protein") && chainSeqs[i] == chainSeqs[c]) { twin = i; break; }
        const int twinAsym = twin < c && twin < firstToken.size() ? firstToken[twin].first : -1;
        size_t msaIdx = SIZE_MAX;
        if (!path.empty()) {
          std::string fileText = readFile(path);
          uint64_t h = 0;
          msaIdx = findCache(1, {}, fileText, h);
          if (msaIdx == SIZE_MAX) {
            Msa parsed = parse(fileText);
            ownedA3mTexts.push_back(std::move(fileText));
            msaIdx = uniqueMsas.size();
            uniqueMsas.push_back(std::move(parsed));
            validatedLen.push_back(SIZE_MAX);
            parseCache.push_back({h, 1, {}, ownedA3mTexts.back(), msaIdx});
          }
        } else if (hasJobPaired || hasJobUnpaired) {
          const std::string_view pv = hasJobPaired ? std::string_view(jobPaired[c].text) : std::string_view{};
          const std::string_view uv = hasJobUnpaired ? std::string_view(jobUnpaired[c].text) : std::string_view{};
          uint64_t h = 0;
          msaIdx = findCache(2, pv, uv, h);
          if (msaIdx == SIZE_MAX) {
            Msa m;
            if (hasJobPaired) m = parse(jobPaired[c].text);
            if (hasJobUnpaired) {
              Msa u = parse(jobUnpaired[c].text);
              if (m.numRows() == 0) m = std::move(u);
              else if (u.numRows() > 0) {
                const bool sameFirst = u.rowSize(0) == m.rowSize(0) &&
                    (m.rowSize(0) == 0 || std::memcmp(u.codes.data(), m.codes.data(), m.rowSize(0)) == 0);
                const size_t startRow = sameFirst ? 1 : 0;
                const size_t baseOff = m.codes.size();
                const size_t srcStart = u.offsets[startRow];
                m.codes.insert(m.codes.end(), u.codes.begin() + (std::ptrdiff_t)srcStart, u.codes.end());
                m.dels.insert(m.dels.end(), u.dels.begin() + (std::ptrdiff_t)srcStart, u.dels.end());
                for (size_t r = startRow + 1; r < u.offsets.size(); ++r)
                  m.offsets.push_back(baseOff + (u.offsets[r] - srcStart));
              }
            }
            msaIdx = uniqueMsas.size();
            uniqueMsas.push_back(std::move(m));
            validatedLen.push_back(SIZE_MAX);
            parseCache.push_back({h, 2, pv, uv, msaIdx});
          }
        } else if (!args.option("a3m").empty() && proteinAt > a3ms.size() && twinAsym >= 0 && chainMsaIdx.count(twinAsym)) {
          msaIdx = chainMsaIdx[twinAsym];
        } else {
          Msa m;
          m.offsets = {0, chainSeqs[c].size()};
          m.codes.reserve(chainSeqs[c].size());
          for (char ch : chainSeqs[c]) m.codes.push_back(AA_CODE[(unsigned char)ch]);
          m.dels.assign(chainSeqs[c].size(), 0);
          msaIdx = uniqueMsas.size();
          uniqueMsas.push_back(std::move(m));
          validatedLen.push_back(SIZE_MAX);
        }
        const Msa& m = uniqueMsas[msaIdx];
        std::vector<uint8_t> query;
        query.reserve(chainSeqs[c].size());
        for (char ch : chainSeqs[c]) query.push_back(AA_CODE[(unsigned char)ch]);
        if (m.numRows() == 0 || m.rowSize(0) != query.size() ||
            (!query.empty() && std::memcmp(m.codes.data(), query.data(), query.size()) != 0))
          throw std::runtime_error("ESMFold2 MSA query is not its sequence (expected an ungapped query)");
        if (validatedLen[msaIdx] != query.size()) {
          for (size_t r = 0; r < m.numRows(); ++r)
            if (m.rowSize(r) != query.size()) throw std::runtime_error("ESMFold2 MSA row has wrong aligned length");
          validatedLen[msaIdx] = query.size();
        }
        if (c < firstToken.size()) chainMsaIdx[firstToken[c].first] = msaIdx;
      }
    }
    size_t deepest = 1;
    for (auto& [k, idx] : chainMsaIdx) deepest = std::max(deepest, uniqueMsas[idx].numRows());
    int maxMsa = 16384;
    if (!args.option("max-msa").empty()) {
      double asked = jsNumberOf(args.option("max-msa"));
      if (!std::isfinite(asked) || !(asked >= 1) || asked > INT32_MAX || asked != std::floor(asked))
        throw std::runtime_error("ESMFold2 Max MSA " + args.option("max-msa") + ": want a whole number of rows");
      maxMsa = (int)asked;
    }
    int depth = (int)std::min<size_t>((size_t)maxMsa, deepest);
    std::map<int, int> firstOfAsym;
    for (const auto& p : firstToken) firstOfAsym[p.first] = p.second;
    struct TokenMsa { size_t msaIdx = SIZE_MAX; int col = -1; int width = 0; int nRows = 0; };
    std::vector<TokenMsa> tokMsa(T);
    std::vector<uint8_t> msaUsed(uniqueMsas.size(), 0);
    for (int t = 0; t < T; ++t) {
      auto it = chainMsaIdx.find(asymId[t]);
      if (it == chainMsaIdx.end()) continue;
      const size_t idx = it->second;
      const Msa& m = uniqueMsas[idx];
      const int width = (int)m.rowSize(0);
      const int firstOf = firstOfAsym[asymId[t]];
      const int col = std::min(b.residueOfToken[t] - b.residueOfToken[firstOf], width - 1);
      const int nRows = std::min(depth, (int)m.numRows());
      tokMsa[t] = {idx, col, width, nRows};
      if (col >= 0 && col < width) msaUsed[idx] = 1;
    }
    std::array<double, 256> delTerm;
    for (int k = 0; k < 256; ++k) delTerm[k] = (M_PI / 2) * jsmath::atan((double)k / 3) / depth;

    std::vector<std::vector<uint32_t>> uProf(uniqueMsas.size());
    std::vector<std::vector<float>> uDelMean(uniqueMsas.size());
    for (size_t u = 0; u < uniqueMsas.size(); ++u) {
      if (!msaUsed[u]) continue;
      const Msa& m = uniqueMsas[u];
      const int W = (int)m.rowSize(0);
      const int nRows = std::min(depth, (int)m.numRows());
      uProf[u].assign((size_t)W * 33, 0u);
      uDelMean[u].assign((size_t)W, 0.0f);
      if (nRows < depth) {
        const uint32_t gapPad = (uint32_t)(depth - nRows);
        for (int col = 0; col < W; ++col) uProf[u][(size_t)col * 33 + GAP] = gapPad;
      }
      uint32_t* pc = uProf[u].data();
      float* dm = uDelMean[u].data();
      const uint8_t* codes = m.codes.data();
      const int* mdels = m.dels.data();
      constexpr int TILE = 64;
      const size_t nTiles = ((size_t)W + TILE - 1) / TILE;
      auto runTiles = [&](size_t tLo, size_t tHi, size_t) {
        for (size_t ti = tLo; ti < tHi; ++ti) {
          const int c0 = (int)(ti * TILE);
          const int c1 = std::min(W, c0 + TILE);
          for (int r = 0; r < nRows; ++r) {
            const size_t rowBase = (size_t)r * (size_t)W;
            const uint8_t* rCodes = codes + rowBase;
            const int* rDels = mdels + rowBase;
            for (int col = c0; col < c1; ++col) {
              ++pc[(size_t)col * 33 + rCodes[col]];
              const int d = rDels[col];
              if (d != 0) {
                const double term = (d > 0 && d < 256) ? delTerm[d] : (M_PI / 2) * jsmath::atan((double)(float)d / 3) / depth;
                dm[col] = (float)((double)dm[col] + term);
              }
            }
          }
        }
      };
      if (nTiles >= 2 && (size_t)nRows * (size_t)W >= (size_t)256 * 1024)
        detail::parallelFor(nTiles, 1, runTiles);
      else
        runTiles(0, nTiles, 0);
    }

    std::vector<float> stepVal((size_t)depth + 1, 0.0f);
    for (int k = 1; k <= depth; ++k) stepVal[k] = (float)((double)stepVal[k - 1] + 1.0 / depth);
    std::vector<float> profile((size_t)T * 33, 0.0f);
    std::vector<float> deletionMean(T, 0.0f);
    struct ScatterSpan { int tStart, len; const Msa* msa; int colStart, width, nRows; };
    std::vector<ScatterSpan> spans;
    std::vector<int> nonProtTokens;
    std::vector<int> oobTokens;
    for (int t = 0; t < T; ++t) {
      const TokenMsa& tm = tokMsa[t];
      float* pDst = profile.data() + (size_t)t * 33;
      if (tm.msaIdx == SIZE_MAX) {
        nonProtTokens.push_back(t);
        uint32_t resCnt = 1u;
        if (depth > 1 && residueType[t] == GAP) {
          resCnt += (uint32_t)(depth - 1);
        } else if (depth > 1) {
          pDst[GAP] = stepVal[(size_t)(depth - 1)];
        }
        pDst[residueType[t]] = stepVal[resCnt];
        continue;
      }
      if (tm.col >= 0 && tm.col < tm.width) {
        const uint32_t* pc = uProf[tm.msaIdx].data() + (size_t)tm.col * 33;
        for (int k = 0; k < 33; ++k) pDst[k] = stepVal[pc[k]];
        deletionMean[t] = uDelMean[tm.msaIdx][(size_t)tm.col];
        const Msa* mp = &uniqueMsas[tm.msaIdx];
        if (!spans.empty() && spans.back().tStart + spans.back().len == t &&
            spans.back().msa == mp && spans.back().colStart + spans.back().len == tm.col &&
            spans.back().nRows == tm.nRows) {
          ++spans.back().len;
        } else {
          spans.push_back({t, 1, mp, tm.col, tm.width, tm.nRows});
        }
      } else {
        oobTokens.push_back(t);
        if (tm.nRows > 0) {
          pDst[0] = stepVal[(size_t)tm.nRows];
          deletionMean[t] = NAN;
        }
        if (tm.nRows < depth) pDst[GAP] = stepVal[(size_t)(depth - tm.nRows)];
      }
    }

    const size_t totalCells = (size_t)depth * (size_t)T;
    std::vector<int> rows(totalCells, GAP);
    std::vector<float> dels(totalCells, 0.0f);
    if (depth > 0) {
      for (int t : nonProtTokens) rows[t] = residueType[t];
    }
    auto scatterRows = [&](size_t rLo, size_t rHi, size_t) {
      for (size_t ru = rLo; ru < rHi; ++ru) {
        const int r = (int)ru;
        int* rowDst = rows.data() + ru * (size_t)T;
        float* delDst = dels.data() + ru * (size_t)T;
        for (const auto& sp : spans) {
          if (r >= sp.nRows) continue;
          const size_t srcOff = ru * (size_t)sp.width + (size_t)sp.colStart;
          const uint8_t* srcC = sp.msa->codes.data() + srcOff;
          const int* srcD = sp.msa->dels.data() + srcOff;
          int* dstC = rowDst + sp.tStart;
          float* dstD = delDst + sp.tStart;
          const int len = sp.len;
          for (int k = 0; k < len; ++k) {
            dstC[k] = (int)srcC[k];
            dstD[k] = (float)srcD[k];
          }
        }
        for (int t : oobTokens) {
          if (r < tokMsa[t].nRows) {
            rowDst[t] = 0;
            delDst[t] = NAN;
          }
        }
      }
    };
    if (totalCells >= (size_t)512 * 1024 && depth >= 64)
      detail::parallelFor((size_t)depth, 64, scatterRows);
    else
      scatterRows(0, (size_t)depth, 0);
    E.i("msa/rows", std::move(rows)); E.t("msa/deletion", std::move(dels));
    E.m("meta/msa_depth", depth);
    E.t("profile", std::move(profile)); E.t("deletion_mean", std::move(deletionMean));
  }
  E.t("aatype", std::move(aatype));
  E.t("token_bonds", b.hasBonds ? std::move(b.bondMatrix) : std::vector<float>((size_t)T * T, 0.0f));
  E.t("ref_pos", std::move(refPos)); E.t("ref_charge", std::move(refCharge)); E.t("atom_mask", std::move(mask));
  E.i("ref_element", std::move(refElement)); E.i("ref_atom_name_chars", std::move(refNames));
  E.i("ref_space_uid", std::move(refSpaceUid)); E.i("atom_to_token", std::move(atomToToken));
  {
    struct Row { int id, chain; };
    std::vector<Row> rows;
    std::map<std::pair<int, int>, int> rowOfKey;
    std::vector<int> tokenToRow(T, -1);
    for (int t = 0; t < T; ++t) {
      if (molType[t] != MOL_PROTEIN) continue;
      auto key = std::make_pair(asymId[t], b.residueIndex[t]);
      auto it = rowOfKey.find(key);
      int row;
      if (it == rowOfKey.end()) { row = (int)rows.size(); rowOfKey[key] = row; rows.push_back({inputIds[t], asymId[t]}); }
      else row = it->second;
      tokenToRow[t] = row;
    }
    std::vector<int> ids, sequenceId;
    if (!rows.empty()) {
      std::set<int> chains;
      for (auto& r : rows) chains.insert(r.chain);
      std::vector<int> positionOfRow(rows.size(), 0);
      int index = 0;
      for (int chain : chains) {
        ids.push_back(0); sequenceId.push_back(index);
        const int first = (int)ids.size();
        std::vector<int> retained;
        for (size_t r = 0; r < rows.size(); ++r) if (rows[r].chain == chain) retained.push_back((int)r);
        const auto* context = appendEsmContext(ids, request, chain, retained.size(), false);
        for (size_t i = 0; i < retained.size(); ++i) {
          const int r = retained[i];
          positionOfRow[r] = first + (context ? context->indices[i] : (int)i);
          if (context) ids[positionOfRow[r]] = rows[r].id;
          else ids.push_back(rows[r].id);
        }
        ids.push_back(2);
        sequenceId.resize(ids.size(), index);
        ++index;
      }
      for (int t = 0; t < T; ++t) if (tokenToRow[t] >= 0) tokenToRow[t] = positionOfRow[tokenToRow[t]];
    }
    E.i("lm/ids", ids); E.i("lm/sequence_id", sequenceId); E.i("lm/token_to_row", tokenToRow);
    if (jobSeed >= 0) E.m("job.seed", jobSeed);
    E.m("meta/tokens", T); E.m("meta/atoms", atoms); E.m("meta/lm_rows", (double)ids.size()); E.m("meta/classes", CLASSES);
    out.said.push_back(std::to_string(T) + " tokens, " + std::to_string(atoms) + " atoms (" + std::to_string(live) + " live), "
                       + std::to_string(ids.size()) + " tower rows -> " + args.positional);
  }
  {
    std::vector<float> positions((size_t)T * dense * 3, 0.0f);
    for (int atom = 0; atom < atoms; ++atom) {
      int slot = denseSlot[atom];
      if (slot < 0) continue;
      positions[(size_t)slot * 3] = (float)(atom / 1000);
      positions[(size_t)slot * 3 + 1] = (float)(atom % 1000);
    }
    applyOutputResidueNumbering(b, request, numbering.output);
    out.pdb = pdbText(b, positions, haveJob ? &request.bonds : nullptr, &out.chainIds);
  }
  for (auto& sp : b.ligandSpans) out.components += std::to_string(sp.from) + " " + std::to_string(sp.count) + " " + sp.code + "\n";
  for (auto& sp : b.modifiedSpans) out.components += std::to_string(sp.from) + " " + std::to_string(sp.count) + " " + sp.code + "\n";
  return out;
}

}  // namespace ref

// ---- Strict 0-ULP / byte-for-byte assertion helpers ----
void assertEntriesBitExact(const lf::Entries& a, const lf::Entries& b, const std::string& label) {
  check(a.list.size() == b.list.size(), label + ": entries count mismatch (" +
        std::to_string(a.list.size()) + " vs " + std::to_string(b.list.size()) + ")");
  for (size_t i = 0; i < a.list.size(); ++i) {
    const auto& ea = a.list[i];
    const auto& eb = b.list[i];
    check(ea.kind == eb.kind, label + ": entry[" + std::to_string(i) + "] kind mismatch");
    check(ea.name == eb.name, label + ": entry[" + std::to_string(i) + "] name mismatch (" + ea.name + " vs " + eb.name + ")");
    check(ea.value == eb.value, label + ": meta " + ea.name + " mismatch (" + ea.value + " vs " + eb.value + ")");
    check(ea.size() == eb.size(), label + ": tensor " + ea.name + " size mismatch");
    if (ea.size() > 0) {
      check(std::memcmp(ea.data(), eb.data(), ea.size() * 4) == 0,
            label + ": tensor " + ea.name + " 0-ULP byte mismatch");
    }
  }
}

void assertExportBitExact(const lf::Esmfold2Export& got, const lf::Esmfold2Export& want, const std::string& label) {
  assertEntriesBitExact(got.entries, want.entries, label);
  check(got.pdb == want.pdb, label + ": pdb.template byte mismatch");
  check(got.components == want.components, label + ": components.txt byte mismatch");
  check(got.said == want.said, label + ": said mismatch");
  check(got.chainIds == want.chainIds, label + ": chainIds mismatch");
  check(hashExport(got) == hashExport(want), label + ": FNV-1a digest mismatch");
}

void writeFileBytes(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  out.write(s.data(), (std::streamsize)s.size());
}

std::string readFileBytes(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string makeProtSeq(size_t L, uint32_t seed) {
  static constexpr char AA[] = "ARNDCQEGHILKMFPSTWYV";
  std::mt19937 rng(seed);
  std::string s(L, 'A');
  for (size_t i = 0; i < L; ++i) s[i] = AA[rng() % 20];
  return s;
}

std::string makeA3m(const std::string& query, int rows, uint32_t seed, bool torture = false) {
  static constexpr char AA[] = "ARNDCQEGHILKMFPSTWYV-";
  static constexpr char INS[] = "acdefghiklmnpqrstvwy.";
  std::mt19937 rng(seed);
  std::string out;
  out.reserve((size_t)rows * (query.size() + 18));
  out += ">query\n" + query + "\n";
  for (int r = 1; r < rows; ++r) {
    out += ">hit_" + std::to_string(r) + (torture && (r % 5 == 0) ? "\r\n" : "\n");
    std::string line;
    line.reserve(query.size() + 16);
    for (size_t i = 0; i < query.size(); ++i) {
      if (torture && r == 1 && i == 2) {
        line.append(310, 'a');   // >255 non-LUT insertion count
      } else if ((rng() % 31) == 0) {
        const int nIns = 1 + (int)(rng() % 4);
        for (int k = 0; k < nIns; ++k) line.push_back(INS[rng() % 21]);
      }
      if (torture && (i == 7) && (r == 2)) line.push_back('\0');
      if (torture && (i == 11) && (r == 3)) line.push_back(' ');
      line.push_back((rng() % 6) == 0 ? AA[rng() % 21] : query[i]);
    }
    if (torture && (r == 4)) line.append("zzz");  // trailing insertions before next '>' must be dropped
    if (torture && (r % 9 == 0) && line.size() > 12) {
      const size_t mid = line.size() / 2;
      out.append(line.data(), mid);
      out += "\r\n";
      out.append(line.data() + mid, line.size() - mid);
      out += "\r\n";
    } else {
      out += line;
      out.push_back('\n');
    }
  }
  return out;
}

std::string jsonEscape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 32);
  for (unsigned char c : s) {
    if (c == '\0') o += "\\u0000";
    else if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else if (c == '\t') o += "\\t";
    else if (c == '"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else o.push_back((char)c);
  }
  return o;
}

void runParitySuite(const fs::path& dir) {
  auto verifyArgs = [&](const char* label, const std::vector<std::string>& flagVec, bool alsoDiskWrite = false) {
    const lf::Args args(flagVec);
    const auto got = lf::exportEsmfold2(args);
    const auto want = ref::exportEsmfold2(args);
    assertExportBitExact(got, want, label);
    if (alsoDiskWrite) {
      const fs::path dGot = dir / "disk_got", dWant = dir / "disk_want";
      std::error_code ec;
      fs::remove_all(dGot, ec);
      fs::remove_all(dWant, ec);
      got.entries.write(dGot.string());
      want.entries.write(dWant.string());
      check(readFileBytes(dGot / "model.idx") == readFileBytes(dWant / "model.idx"),
            std::string(label) + ": written model.idx byte mismatch");
      check(readFileBytes(dGot / "model.bin") == readFileBytes(dWant / "model.bin"),
            std::string(label) + ": written model.bin byte mismatch");
    }
  };

  // 1. Monomer with torture A3M (>255 insertions, NUL bytes, CRLF, wrapped lines, trailing insertions) + disk write
  const std::string seq1 = makeProtSeq(96, 11);
  std::string seqWithUnk = seq1;
  seqWithUnk[10] = 'X';
  seqWithUnk[2] = 'S';   // parent serine for SEP@3
  const fs::path a3m1 = dir / "torture1.a3m";
  writeFileBytes(a3m1, makeA3m(seqWithUnk, 140, 101, /*torture=*/true));
  verifyArgs("monomer_torture_a3m", {"out", "--sequence=" + seqWithUnk, "--a3m=" + a3m1.string(), "--max-msa=96"}, true);

  // 1b. >= 600 KB A3M + totalCells >= 524,288 (unaligned width 164) + leading #A3M# header comment:
  //     exercises 8-chunk parallel A3M parse, 32-byte AVX2 clean-run translator, parallel TILE=16 uProf,
  //     and unaligned AVX2 non-temporal streaming row scatter under ASan/UBSan.
  {
    const std::string seqChunk = makeProtSeq(164, 115);
    const fs::path a3mChunk = dir / "parallel_stream_torture.a3m";
    const std::string body = "#A3M# leading header comment > not a header mid-line\r\n\n" +
                             makeA3m(seqChunk, 3600, 116, /*torture=*/true);
    check(body.size() >= 262144, "parallel A3M torture fixture must exceed 256 KB");
    writeFileBytes(a3mChunk, body);
    verifyArgs("parallel_parse_and_stream_torture",
               {"out", "--sequence=" + seqChunk, "--a3m=" + a3mChunk.string()});
  }

  // 2. Empty sequence pieces + modified residue (--modify=SEP@3@0) + DNA + RNA (with unknown N) + SMILES (untrimmed + duplicate)
  const std::string seq2 = makeProtSeq(44, 22);
  const fs::path a3m2 = dir / "a2.a3m";
  writeFileBytes(a3m2, makeA3m(seq2, 60, 102, true));
  verifyArgs("multikind_mod_smiles_cli",
             {"out",
              "--sequence=:" + seqWithUnk + "::" + seq2 + ":ACGTN:ACGUN:",
              "--kinds=protein,protein,dna,rna",
              "--a3m=" + a3m1.string() + "," + a3m2.string(),
              "--modify=SEP@3@0",
              "--smiles= OCC(O)CO | CC(=O)O | OCC(O)CO "},
             true);

  // 3. Homomer twin fallback + sampled-hash collision resistance
  verifyArgs("homomer_twin_fallback",
             {"out", "--sequence=" + seq2 + ":" + seq2 + ":" + seq2, "--a3m=" + a3m2.string()});
  {
    std::string a3mBase = makeA3m(seq1, 80, 303, false);
    check(a3mBase.size() > 1000, "collision A3M > 1000 bytes");
    std::string a3mMut = a3mBase;
    const size_t h1 = a3mMut.find('\n', a3mMut.find('\n') + 1) + 1;
    size_t p = a3mMut.find('\n', h1) + 1 + 12;
    a3mMut[p] = (a3mMut[p] == 'A') ? 'W' : 'A';
    const fs::path pA = dir / "col_a.a3m", pB = dir / "col_b.a3m";
    writeFileBytes(pA, a3mBase);
    writeFileBytes(pB, a3mMut);
    verifyArgs("homomer_collision_distinct",
               {"out", "--sequence=" + seq1 + ":" + seq1, "--a3m=" + pA.string() + "," + pB.string()});
    verifyArgs("homomer_same_path_reuse",
               {"out", "--sequence=" + seq1 + ":" + seq1 + ":" + seq1,
                "--a3m=" + pA.string() + "," + pA.string() + "," + pA.string()});
  }

  // 4. Complex AF3 --job JSON: paired+unpaired MSAs (both same-query and distinct-first-row), DNA, RNA, SMILES ligand,
  //    _bondsAreTopology=true (implicit backbone C-N filtered, custom cross-chain bond retained, metalc skipped),
  //    residueNumbering, and non-monotonic modelResidueNumbering (exercising rowOfKey fallback in languageModelInput!).
  {
    const std::string sA = "ACDEFGHIKLMNPQRSTVWY";
    const std::string sB = "MNPQRSTVWYACDEFGHIKL";
    const std::string pMsaA = makeA3m(sA, 20, 401, false);
    const std::string uMsaA = makeA3m(sA, 45, 402, true);
    // For chain B, pairedMsa starts with query sB, unpairedMsa has only query
    const std::string pMsaB = makeA3m(sB, 15, 403, false);
    const std::string uMsaB = ">q\n" + sB + "\n";

    const fs::path jobPath = dir / "complex_ef2_job.json";
    std::ostringstream js;
    js << R"({
      "name": "ef2_complex",
      "dialect": "alphafold3",
      "version": 4,
      "modelSeeds": [19],
      "_bondsAreTopology": true,
      "sequences": [
        {"protein": {"id": ["A", "C"], "sequence": ")" << sA << R"(",
                     "pairedMsa": ")" << jsonEscape(pMsaA) << R"(",
                     "unpairedMsa": ")" << jsonEscape(uMsaA) << R"(",
                     "modifications": [{"ptmType": "SEP", "ptmPosition": 16}],
                     "templates": []}},
        {"protein": {"id": "B", "sequence": ")" << sB << R"(",
                     "pairedMsa": ")" << jsonEscape(pMsaB) << R"(",
                     "unpairedMsa": ")" << jsonEscape(uMsaB) << R"(",
                     "templates": []}},
        {"dna": {"id": "D", "sequence": "ACGTN"}},
        {"rna": {"id": "R", "sequence": "ACGUN"}},
        {"ligand": {"id": "L", "smiles": "OCC(O)CO"}}
      ],
      "bondedAtomPairs": [
        [["A", 1, "C"], ["A", 2, "N"]],
        [["A", 2, "SG"], ["C", 2, "SG"]],
        [["A", 7, "ND1"], ["B", 12, "SG"]]
      ],
      "bondedAtomTypes": ["covale", "covale", "metalc"],
      "bondedAtomOrders": ["SING", "SING", "SING"],
      "residueNumbering": {
        "A": [101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120]
      },
      "modelResidueNumbering": {
        "B": [1,2,3,4,5,10,11,12,13,14,15,20,21,22,23,24,25,26,27,28]
      }
    })";
    writeFileBytes(jobPath, js.str());
    verifyArgs("complex_af3_job_topology_nonmonotonic",
               {"out", "--job=" + jobPath.string(), "--annotated-topology"}, true);

    // Also test 64-bin vs 128-bin contact_bins via synthetic checkpoint directories
    const fs::path w64 = dir / "esmfold2_fast", w128 = dir / "esmfold2_lm600m";
    fs::create_directories(w64);
    fs::create_directories(w128);
    writeFileBytes(w64 / "esmfold2_fast.bin.zst", "");
    writeFileBytes(w128 / "esmfold2_lm600m.bin.zst", "");
    verifyArgs("contact_bins_64", {"out", "--job=" + jobPath.string(), "--annotated-topology", "--weights=" + w64.string()});
    verifyArgs("contact_bins_128_no_msa", {"out", "--sequence=" + sA + ":" + sB, "--weights=" + w128.string()});
  }

  // 5. Ligand-only job (0 polymer chains -> T = ligand atoms, empty protein alignment / LM rows)
  {
    const fs::path ligJob = dir / "ligand_only.json";
    writeFileBytes(ligJob, R"({"name":"lig_only","dialect":"alphafold3","version":1,"sequences":[{"ligand":{"id":"L","smiles":"CC(=O)OC1=CC=CC=C1C(=O)O"}}]})");
    verifyArgs("ligand_only_job", {"out", "--job=" + ligJob.string()});
  }

  // 6. Negative / exception type & message parity (Refusal vs std::runtime_error)
  auto verifyThrowsSame = [&](const char* label, const std::vector<std::string>& flagVec) {
    const lf::Args args(flagVec);
    int kindGot = 0, kindWant = 0;
    std::string msgGot, msgWant;
    try { (void)lf::exportEsmfold2(args); }
    catch (const lf::Refusal& e) { kindGot = 2; msgGot = e.what(); }
    catch (const std::runtime_error& e) { kindGot = 1; msgGot = e.what(); }
    try { (void)ref::exportEsmfold2(args); }
    catch (const lf::Refusal& e) { kindWant = 2; msgWant = e.what(); }
    catch (const std::runtime_error& e) { kindWant = 1; msgWant = e.what(); }
    check(kindGot != 0 && kindGot == kindWant && msgGot == msgWant,
          std::string(label) + ": exception mismatch got=(" + std::to_string(kindGot) + ",'" + msgGot +
          "') want=(" + std::to_string(kindWant) + ",'" + msgWant + "')");
  };

  verifyThrowsSame("err_no_args", {});
  verifyThrowsSame("err_both_job_seq", {"out", "--job=foo.json", "--sequence=ACDE"});
  verifyThrowsSame("err_missing_job_file", {"out", "--job=" + (dir / "no_such_job.json").string()});
  {
    const fs::path badJson = dir / "bad.json";
    writeFileBytes(badJson, "{not valid json");
    verifyThrowsSame("err_malformed_json_refusal", {"out", "--job=" + badJson.string()});
  }
  {
    const fs::path cycJob = dir / "cyclic.json";
    writeFileBytes(cycJob, R"({"name":"cyc","dialect":"alphafold3","version":1,"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"cyclicChains":["A"]})");
    verifyThrowsSame("err_cyclic_chains", {"out", "--job=" + cycJob.string()});
  }
  {
    const fs::path dnaMsaJob = dir / "dna_msa.json";
    writeFileBytes(dnaMsaJob, R"({"name":"d","dialect":"alphafold3","version":1,"sequences":[{"dna":{"id":"D","sequence":"ACGT","unpairedMsa":">q\nACGT\n"}}]})");
    verifyThrowsSame("err_dna_msa", {"out", "--job=" + dnaMsaJob.string()});
  }
  verifyThrowsSame("err_bad_max_msa_0", {"out", "--sequence=ACDE", "--max-msa=0"});
  verifyThrowsSame("err_bad_max_msa_frac", {"out", "--sequence=ACDE", "--max-msa=3.5"});
  verifyThrowsSame("err_dup_modify", {"out", "--sequence=ASDE", "--modify=SEP@2@0,SEP@2@0"});
  verifyThrowsSame("err_bad_query_a3m", {"out", "--sequence=MMMM", "--a3m=" + a3m1.string()});
}

template <typename FnRef, typename FnCand>
void runPairedAbba(const char* name, int rounds, int innerIters, FnRef&& fnRef, FnCand&& fnCand) {
  fnRef();
  fnCand();
  std::vector<double> refTimes, candTimes;
  refTimes.reserve((size_t)rounds * 2);
  candTimes.reserve((size_t)rounds * 2);
  for (int r = 0; r < rounds; ++r) {
    // A1
    auto t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnRef();
    auto t1 = Clock::now();
    refTimes.push_back(elapsedMs(t0, t1) / innerIters);

    // B1
    t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnCand();
    t1 = Clock::now();
    candTimes.push_back(elapsedMs(t0, t1) / innerIters);

    // B2
    t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnCand();
    t1 = Clock::now();
    candTimes.push_back(elapsedMs(t0, t1) / innerIters);

    // A2
    t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnRef();
    t1 = Clock::now();
    refTimes.push_back(elapsedMs(t0, t1) / innerIters);
  }
  std::sort(refTimes.begin(), refTimes.end());
  std::sort(candTimes.begin(), candTimes.end());
  const double medRef = refTimes[refTimes.size() / 2];
  const double medCand = candTimes[candTimes.size() / 2];
  std::printf("  %-52s  base=%8.2f ms   cand=%8.2f ms   speedup=%6.2fx\n",
              name, medRef, medCand, medRef / std::max(medCand, 1e-6));
}

void runBenchmarks(const fs::path& dir) {
  std::printf("\n7-Round Paired ABBA benchmarks (A1->B1->B2->A2, 14 warm samples each, median ms):\n");

  // Workload 1: Monomer (320 aa) + 8,192-row A3M (--a3m)
  const std::string mono320 = makeProtSeq(320, 7001);
  const fs::path mono320A3m = dir / "bench_mono320.a3m";
  writeFileBytes(mono320A3m, makeA3m(mono320, 8192, 7002, false));
  const lf::Args argsMono320({"out", "--sequence=" + mono320, "--a3m=" + mono320A3m.string()});
  assertExportBitExact(lf::exportEsmfold2(argsMono320), ref::exportEsmfold2(argsMono320), "bench_mono320 parity");

  // Workload 2: Monomer (512 aa) + 16,384-row max-depth A3M (--a3m)
  const std::string mono512 = makeProtSeq(512, 7003);
  const fs::path mono512A3m = dir / "bench_mono512_16k.a3m";
  writeFileBytes(mono512A3m, makeA3m(mono512, 16384, 7004, false));
  const lf::Args argsMono512({"out", "--sequence=" + mono512, "--a3m=" + mono512A3m.string()});
  assertExportBitExact(lf::exportEsmfold2(argsMono512), ref::exportEsmfold2(argsMono512), "bench_mono512 parity");

  // Workload 3 & 4: Homotetramer (4 x 261 aa) and Homo-octamer (8 x 261 aa) + 4,096-row inline MSA (--job)
  const std::string homSeq = makeProtSeq(261, 7005);
  const std::string homA3m = makeA3m(homSeq, 4096, 7006, false);
  const fs::path job4Path = dir / "bench_hom4.json", job8Path = dir / "bench_hom8.json";
  auto writeHomJob = [&](const fs::path& p, int copies) {
    std::ostringstream f;
    f << "{\"name\":\"hom\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[42],\"sequences\":[{\"protein\":{\"id\":[";
    for (int i = 0; i < copies; ++i) { if (i) f << ","; f << "\"" << (char)('A' + i) << "\""; }
    f << "],\"sequence\":\"" << homSeq << "\",\"unpairedMsa\":\"" << jsonEscape(homA3m) << "\",\"pairedMsa\":\"\",\"templates\":[]}}]}";
    writeFileBytes(p, f.str());
  };
  writeHomJob(job4Path, 4);
  writeHomJob(job8Path, 8);
  const lf::Args argsHom4({"out", "--job=" + job4Path.string()});
  const lf::Args argsHom8({"out", "--job=" + job8Path.string()});
  assertExportBitExact(lf::exportEsmfold2(argsHom4), ref::exportEsmfold2(argsHom4), "bench_hom4 parity");
  assertExportBitExact(lf::exportEsmfold2(argsHom8), ref::exportEsmfold2(argsHom8), "bench_hom8 parity");

  // Workload 5: Hetero-complex (2x220 + 2x180 aa + DNA + RNA + SMILES ligand) + 4,096-row MSAs
  const std::string hetA = makeProtSeq(220, 7007), hetB = makeProtSeq(180, 7008);
  const fs::path hetA3mA = dir / "bench_hetA.a3m", hetA3mB = dir / "bench_hetB.a3m";
  writeFileBytes(hetA3mA, makeA3m(hetA, 4096, 7009, false));
  writeFileBytes(hetA3mB, makeA3m(hetB, 4096, 7010, false));
  const lf::Args argsHet({"out",
                          "--sequence=" + hetA + ":" + hetA + ":" + hetB + ":" + hetB + ":ACGTACGTACGT:ACGUACGUACGU",
                          "--kinds=protein,protein,protein,protein,dna,rna",
                          "--a3m=" + hetA3mA.string() + "," + hetA3mA.string() + "," + hetA3mB.string() + "," + hetA3mB.string(),
                          "--smiles=OCC(O)CO"});
  assertExportBitExact(lf::exportEsmfold2(argsHet), ref::exportEsmfold2(argsHet), "bench_het parity");

  // Workload 6: Large sequence-only complex (1,600 tokens, 4 x 400 aa + SMILES ligand, no MSA)
  const std::string bigS1 = makeProtSeq(400, 7011), bigS2 = makeProtSeq(400, 7012);
  const lf::Args argsNoMsa({"out", "--sequence=" + bigS1 + ":" + bigS2 + ":" + bigS1 + ":" + bigS2, "--smiles=OCC(O)CO"});
  assertExportBitExact(lf::exportEsmfold2(argsNoMsa), ref::exportEsmfold2(argsNoMsa), "bench_nomsa parity");

  volatile size_t sink = 0;
  runPairedAbba("Monomer (320 aa) + 8,192-row A3M (--a3m)", 7, 1,
    [&]() { auto r = ref::exportEsmfold2(argsMono320); sink = sink + r.entries.words() + r.pdb.size(); },
    [&]() { auto r = lf::exportEsmfold2(argsMono320); sink = sink + r.entries.words() + r.pdb.size(); });

  runPairedAbba("Monomer (512 aa) + 16,384-row max A3M (--a3m)", 7, 1,
    [&]() { auto r = ref::exportEsmfold2(argsMono512); sink = sink + r.entries.words() + r.pdb.size(); },
    [&]() { auto r = lf::exportEsmfold2(argsMono512); sink = sink + r.entries.words() + r.pdb.size(); });

  runPairedAbba("Homotetramer (4 x 261 aa) + 4,096-row inline (--job)", 7, 1,
    [&]() { auto r = ref::exportEsmfold2(argsHom4); sink = sink + r.entries.words() + r.pdb.size(); },
    [&]() { auto r = lf::exportEsmfold2(argsHom4); sink = sink + r.entries.words() + r.pdb.size(); });

  runPairedAbba("Homo-octamer (8 x 261 aa) + 4,096-row inline (--job)", 7, 1,
    [&]() { auto r = ref::exportEsmfold2(argsHom8); sink = sink + r.entries.words() + r.pdb.size(); },
    [&]() { auto r = lf::exportEsmfold2(argsHom8); sink = sink + r.entries.words() + r.pdb.size(); });

  runPairedAbba("Hetero-complex (824 tok, prot+DNA+RNA+lig) + 4k MSA", 7, 1,
    [&]() { auto r = ref::exportEsmfold2(argsHet); sink = sink + r.entries.words() + r.pdb.size(); },
    [&]() { auto r = lf::exportEsmfold2(argsHet); sink = sink + r.entries.words() + r.pdb.size(); });

  runPairedAbba("Sequence-only complex (1,607 tok, 4 chains + lig)", 7, 2,
    [&]() { auto r = ref::exportEsmfold2(argsNoMsa); sink = sink + r.entries.words() + r.pdb.size(); },
    [&]() { auto r = lf::exportEsmfold2(argsNoMsa); sink = sink + r.entries.words() + r.pdb.size(); });
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;

  std::string pattern = (fs::temp_directory_path() / "esmfold2_export_perf_parity_XXXXXX").string();
  if (!mkdtemp(pattern.data())) {
    std::fprintf(stderr, "cannot create temp dir\n");
    return 1;
  }
  const fs::path dir = pattern;
  struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{dir};

  runParitySuite(dir);
  std::printf("esmfold2_export_perf_parity_test: ALL 0-ULP / byte-exact parity & negative refusal checks passed\n");
  if (bench) runBenchmarks(dir);
  return 0;
}
