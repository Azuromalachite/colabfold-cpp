// Bit-exact violation parity and ABBA performance test for rfd4p/featurise/invariants.h.
// Compile & run:
//   c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -ffp-contract=off -I. -Irfd4p/featurise \
//     rfd4p/featurise/invariants_perf_parity_test.cpp -o /tmp/inv_test && /tmp/inv_test
#include "invariants.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using rfd4p::invariants::Violation;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

struct MockBatch {
  int n = 0;
  std::vector<int> tokenType;
  std::vector<int> conditionSequence;
  std::vector<int> residueType;
  std::vector<int> tokenBondPathLength;
  std::vector<int> coordGroup;
  std::vector<uint8_t> atom37Mask;
  std::vector<uint8_t> conditionIndex;
  std::vector<uint8_t> supportsLocalLatent;
  std::vector<int> element;
  std::vector<float> coords;
  std::vector<float> condCoord;
};

// Independent verbatim copy of the pre-optimization checks for exact parity comparison.
namespace ref_inv {
using namespace rfd4p::invariants;

inline void runAllRef(rfd4p::atoms::AtomArray& a, const MockBatch& b, std::vector<Violation>& out) {
  const int nTok = b.n;
  // 1. moleculesOnSeparateChains
  {
    std::map<std::string, std::set<int>> byChain;
    for (size_t i = 0; i < a.n(); ++i) byChain[chainOf(a, i)].insert(a.ids.moleculeIid[i]);
    for (const auto& [chain, mols] : byChain)
      if (mols.size() > 1)
        out.push_back({"multiple_molecules_on_chain", "Chain " + chain + " contains " + std::to_string(mols.size()) + " different molecules", 1});
  }
  // 2. standardAnnotationLevels
  {
    std::vector<int> residue = residueStarts(a);
    residue.push_back((int)a.n());
    const std::vector<int> token = rfd4p::atoms::tokenStarts(a);
    std::vector<std::pair<std::string, std::string>> levelled = {
        {"annotation_expsegmax_1_residue", "residue"}, {"annotation_expsegmin_1_residue", "residue"},
        {"condition_c-terminus_1_residue", "residue"}, {"condition_cath-label_1_residue", "residue"},
        {"condition_index-group_1_token", "token"},     {"condition_index_1_residue", "residue"},
        {"condition_n-terminus_1_residue", "residue"}, {"condition_na-ss-state_1_residue", "residue"},
        {"condition_secondary-structure_1_residue", "residue"}};
    for (const char* t : SEQ_PROB_TOKENS) levelled.push_back({std::string("condition_sequence-probability-") + t + "_1_residue", "residue"});
    levelled.push_back({"condition_sequence_1_residue", "residue"});
    for (const auto& [name, level] : levelled) {
      const std::vector<int>& starts = level == "residue" ? residue : token;
      std::function<bool(int, int)> same;
      auto iit = a.ann.ints.find(name);
      auto sit = a.ann.strings.find(name);
      auto fit = a.ann.floats.find(name);
      if (iit != a.ann.ints.end()) same = [&, v = &iit->second](int i, int j) { return (*v)[i] == (*v)[j]; };
      else if (sit != a.ann.strings.end()) same = [&, v = &sit->second](int i, int j) { return (*v)[i] == (*v)[j]; };
      else if (fit != a.ann.floats.end() && a.n() > 0) {
        const size_t k = fit->second.size() / a.n();
        same = [&, v = &fit->second, k](int i, int j) {
          for (size_t d = 0; d < k; ++d) {
            const double x = (*v)[i * k + d], y = (*v)[j * k + d];
            if (!(x == y || (std::isnan(x) && std::isnan(y)))) return false;
          }
          return true;
        };
      } else continue;
      long bad = 0;
      for (size_t s = 0; s + 1 < starts.size(); ++s)
        for (int i = starts[s] + 1; i < starts[s + 1]; ++i)
          if (!same(i, starts[s])) { ++bad; break; }
      if (bad)
        out.push_back({"standard_annotation_level_violated", "'" + name + "' (level=" + level + ") has inconsistent values in " + std::to_string(bad) + " segment(s)", bad});
    }
  }
  // 3. globalTokenIdConsistent
  {
    rfd4p::atoms::AtomArray copy = a;
    rfd4p::atoms::addGlobalTokenIdAnnotation(copy);
    long bad = 0;
    for (size_t i = 0; i < a.n(); ++i) bad += copy.tokenId[i] != a.tokenId[i];
    if (bad)
      out.push_back({"global_token_id_inconsistent", "'token_id' annotation is inconsistent with recomputed values in " + std::to_string(bad) + " atom(s)", bad});
  }
  // 4. centroidAllOrNothing
  {
    const std::vector<double>* centroid = floats3(a, "condition_ChainCentroid_1_atom");
    if (centroid) {
      std::map<std::string, std::pair<bool, bool>> chains;
      for (size_t i = 0; i < a.n(); ++i) {
        auto& [some, all] = chains.try_emplace(chainOf(a, i), false, true).first->second;
        const bool m = anyFinite3(&(*centroid)[i * 3]);
        some = some || m; all = all && m;
      }
      long conditioned = 0;
      std::vector<std::string> partial;
      for (const auto& [chain, sa] : chains) { if (!sa.first) continue; ++conditioned; if (!sa.second) partial.push_back(chain); }
      if (!partial.empty()) {
        std::string list;
        for (size_t k = 0; k < partial.size(); ++k) list += (k ? ", '" : "'") + partial[k] + "'";
        out.push_back({"centroid_conditioning_partial_chain",
                       "chain(s) [" + list + "] have a centroid on only some of their atoms; the centroid is a per-chain value and must cover every atom of the chain",
                       (long)partial.size()});
      }
      if (!chains.empty() && conditioned > 0 && conditioned < (long)chains.size())
        out.push_back({"centroid_conditioning_not_all_or_nothing",
                       std::to_string(conditioned) + "/" + std::to_string(chains.size()) + " chain(s) have centroid conditioning; must be applied to all chains or none",
                       (long)chains.size()});
    }
  }
  // 5-6. conditioningCoordsNotNan + expandableSegmentConditioning (unchanged, run directly)
  {
    Context<MockBatch> ctx{a, b, nTok};
    conditioningCoordsNotNan(ctx, out);
    expandableSegmentConditioning(ctx, out);
  }
  // 7. bondLengths
  {
    if (!a.bonds.empty()) {
      const size_t n = a.n();
      const std::vector<int>* segMin = ints(a, "annotation_expsegmin_1_residue");
      auto resolved = [&](int i) { return std::isfinite(a.site.x[i]) && std::isfinite(a.site.y[i]) && std::isfinite(a.site.z[i]) && !(segMin && (*segMin)[i] != -1) && a.site.occupancy[i] > 0; };
      auto tokenType = [&](int i) { return b.tokenType[a.tokenId[i]]; };
      auto inter = [&](const rfd4p::cif::Bond& bd) { return chainOf(a, bd.u) != chainOf(a, bd.v) || a.site.resId[bd.u] != a.site.resId[bd.v] || a.site.insCode[bd.u] != a.site.insCode[bd.v]; };
      std::vector<uint8_t> outgoing(n, 0), incoming(n, 0);
      std::map<std::pair<std::string, int>, std::pair<std::string, std::string>> kindAtoms;
      for (const auto& bd : a.bonds) {
        if (!resolved(bd.u) || !resolved(bd.v) || !inter(bd)) continue;
        for (int end : {bd.u, bd.v}) {
          auto key = std::make_pair(a.site.resName[end], tokenType(end));
          if (!kindAtoms.count(key)) kindAtoms.emplace(std::move(key), polymerizationNames(a.site.resName[end], tokenType(end)));
        }
      }
      for (size_t i = 0; i < n; ++i) {
        auto it = kindAtoms.find({a.site.resName[i], tokenType((int)i)});
        if (it == kindAtoms.end()) continue;
        if (!it->second.first.empty() && a.site.atomName[i] == it->second.first) outgoing[i] = 1;
        if (!it->second.second.empty() && a.site.atomName[i] == it->second.second) incoming[i] = 1;
      }
      long count = 0; double worst = 0; std::string details; int shown = 0;
      for (const auto& bd : a.bonds) {
        if (!resolved(bd.u) || !resolved(bd.v)) continue;
        const int i = bd.u, j = bd.v;
        const double d = std::hypot(a.site.x[i] - a.site.x[j], a.site.y[i] - a.site.y[j], a.site.z[i] - a.site.z[j]);
        const bool polymer = inter(bd) && ((outgoing[i] && incoming[j]) || (incoming[i] && outgoing[j]));
        const double limit = polymer ? 2.0 : 4.0;
        if (!(d > limit)) continue;
        ++count; worst = std::max(worst, d);
        if (shown++ < 5) {
          auto label = [&](int k) { return chainOf(a, k) + ":" + a.site.resName[k] + std::to_string(a.site.resId[k]) + a.site.insCode[k] + ":" + a.site.atomName[k]; };
          details += (shown > 1 ? "; " : "") + label(i) + " -- " + label(j) + " = " + fmt("%.2f", d) + " Å (limit " + fmt("%.1f", limit) + " Å)";
        }
      }
      if (count)
        out.push_back({"bond_length",
                       std::to_string(count) + " bond(s) exceed the polymerization limit of 2.0 Å or general limit of 4.0 Å; maximum length is " +
                       fmt("%.2f", worst) + " Å. First " + std::to_string(std::min<long>(count, 5)) + ": " + details +
                       ". Check source coordinates and residue numbering; preserve missing-residue gaps instead of bonding across them.", count});
    }
  }
  // 8. unindexedCoordConditioning
  {
    const std::vector<int>* idx = ints(a, "condition_index_1_residue");
    if (idx) {
      const std::vector<double>* crd = floats3(a, "condition_coordinate_1_atom");
      const std::vector<double>* intcrd = floats3(a, "condition_InternalCoordinate_1_atom");
      std::vector<int> starts = residueStarts(a); starts.push_back((int)a.n());
      std::vector<int> bad;
      for (size_t r = 0; r + 1 < starts.size(); ++r) {
        bool unindexed = false, coord = false;
        for (int i = starts[r]; i < starts[r + 1]; ++i) {
          unindexed = unindexed || !(*idx)[i];
          coord = coord || (crd && anyFinite3(&(*crd)[i * 3])) || (intcrd && anyFinite3(&(*intcrd)[i * 3]));
        }
        if (unindexed && !coord) bad.push_back(starts[r]);
      }
      if (!bad.empty()) {
        std::string labels;
        for (size_t k = 0; k < bad.size() && k < 10; ++k) labels += (k ? ", " : "") + a.site.chainId[bad[k]] + "/" + a.site.resName[bad[k]] + "/" + std::to_string(a.site.resId[bad[k]]);
        out.push_back({"unindexed_must_be_coord_conditioned",
                       std::to_string(bad.size()) + " unindexed residue(s) have no coordinate conditioning on any atom: " +
                       labels + (bad.size() > 10 ? " ..." : "") + ". To pad an index group without conditioning it, leave a res_id gap instead of including an unconditioned spacer residue.", (long)bad.size()});
      }
    }
  }
  // 9. conditioning
  {
    const int M = rfd4p::tables::TOKEN_TO_IDX.at("<M>");
    long atomizedNotSeq = 0, nonBb = 0;
    for (int t = 0; t < nTok; ++t) if (b.tokenType[t] == rfd4p::tables::TT_ATOMIZED && b.conditionSequence[t] == M) ++atomizedNotSeq;
    if (atomizedNotSeq) out.push_back({"atomized_must_be_seq_conditioned", std::to_string(atomizedNotSeq) + " atomized token(s) lack sequence conditioning", atomizedNotSeq});
    std::vector<uint8_t> backbone((size_t)nTok * 37, 0);
    const std::vector<int> slots = rfd4p::atoms::buildAtom37Slots(a);
    for (size_t i = 0; i < a.n(); ++i) if (slots[i] >= 0) backbone[(size_t)a.tokenId[i] * 37 + slots[i]] = (a.isProteinBackbone[i] || a.isRnaBackbone[i] || a.isDnaBackbone[i]) ? 1 : 0;
    for (int t = 0; t < nTok; ++t) {
      bool has = false;
      for (int s = 0; s < 37 && !has; ++s) {
        const size_t at = (size_t)t * 37 + s;
        const bool cc = std::isfinite(b.condCoord[at * 3]) || std::isfinite(b.condCoord[at * 3 + 1]) || std::isfinite(b.condCoord[at * 3 + 2]) || (b.coordGroup[at] != -1 && b.coordGroup[at] != 0);
        has = cc && b.atom37Mask[at] && !backbone[at];
      }
      if (has && b.conditionSequence[t] == M) ++nonBb;
    }
    if (nonBb) out.push_back({"coord_conditioned_must_be_seq_conditioned", std::to_string(nonBb) + " token(s) with non-backbone coordinate conditioning lack sequence conditioning", nonBb});
  }
  // 10. atomizedIndexed
  { Context<MockBatch> ctx{a, b, nTok}; atomizedIndexed(ctx, out); }
  // 11. indexGroupConnectivity
  {
    if (!b.tokenBondPathLength.empty()) {
      const std::vector<int>* groups = ints(a, "condition_index-group_1_token");
      const std::vector<int>* idx = ints(a, "condition_index_1_residue");
      const std::vector<int>* segMin = ints(a, "annotation_expsegmin_1_residue");
      auto group = [&](int i) { return groups ? (*groups)[i] : 0; };
      auto indexed = [&](int i) { return (idx ? (*idx)[i] != 0 : true) && !(a.atomize.size() == a.n() && a.atomize[i]); };
      auto link = [&](int i) { return polymerizationNames(a.site.resName[i], b.tokenType[a.tokenId[i]]); };
      auto standsIn = [&](int i) { return segMin && (*segMin)[i] != -1; };
      auto leaving = [&](int i) { return a.site.atomName[i] == link(i).first || standsIn(i); };
      auto entering = [&](int i) { return a.site.atomName[i] == link(i).second || standsIn(i); };
      auto offending = [&](const rfd4p::cif::Bond& bd) { return ((leaving(bd.u) && entering(bd.v)) || (entering(bd.u) && leaving(bd.v))) && indexed(bd.u) && indexed(bd.v) && group(bd.u) != group(bd.v); };
      bool stopped = false;
      for (const auto& bd : a.bonds) {
        if (!offending(bd)) continue;
        long count = 0; for (const auto& o : a.bonds) count += offending(o);
        out.push_back({"backbone_bond_index_group",
                       "Backbone-bonded " + a.site.chainId[bd.u] + std::to_string(a.site.resId[bd.u]) + "-" +
                       a.site.chainId[bd.v] + std::to_string(a.site.resId[bd.v]) + " have different index groups (" +
                       std::to_string(group(bd.u)) + ", " + std::to_string(group(bd.v)) + "), hiding connectivity from the model. Use one index group for the continuous indexed scaffold.", count});
        stopped = true; break;
      }
      if (!stopped) {
        const std::vector<int> starts = rfd4p::atoms::tokenStarts(a);
        std::vector<std::pair<int, int>> pairs;
        std::map<std::pair<int, int>, std::vector<int>> byGrpMol;
        for (int t = 0; t < nTok; ++t) byGrpMol[{group(starts[t]), a.ids.moleculeIid[starts[t]]}].push_back(t);
        for (const auto& [gm, toks] : byGrpMol) {
          (void)gm;
          for (size_t i = 0; i < toks.size(); ++i) {
            const int x = toks[i];
            const int* row = b.tokenBondPathLength.data() + (size_t)x * (size_t)nTok;
            for (size_t j = i + 1; j < toks.size(); ++j) if (row[toks[j]] == 0) pairs.push_back({x, toks[j]});
          }
        }
        if (pairs.size() > 1) std::sort(pairs.begin(), pairs.end());
        if (!pairs.empty()) {
          std::string labels;
          for (size_t k = 0; k < pairs.size() && k < 10; ++k) {
            const int p = starts[pairs[k].first], q = starts[pairs[k].second];
            labels += (k ? ", " : "") + a.site.chainId[p] + "/" + std::to_string(a.site.resId[p]) + "-" + a.site.chainId[q] + "/" + std::to_string(a.site.resId[q]);
          }
          out.push_back({"index_group_molecule_must_be_connected",
                         std::to_string(pairs.size()) + " token pair(s) of one index group have no path between them in the bond graph though they are one molecule: " + labels + (pairs.size() > 10 ? " ..." : ""),
                         (long)pairs.size()});
        }
      }
    }
  }
  // 12-14. unchanged checks
  { Context<MockBatch> ctx{a, b, nTok}; coordinatesNotNan(ctx, out); elementEncoding(ctx, out); sequenceConditioning(ctx, out); }
  // 15. sequenceProbabilities
  {
    std::vector<int> starts = residueStarts(a);
    const size_t R = starts.size(); starts.push_back((int)a.n());
    std::vector<std::array<double, 28>> probs(R); std::vector<std::array<bool, 28>> spec(R);
    for (auto& p : probs) p.fill(0); for (auto& s : spec) s.fill(false);
    for (int ch = 0; ch < 28; ++ch) {
      const std::string tok = SEQ_PROB_TOKENS[ch];
      const std::vector<double>* values = floats1(a, "condition_sequence-probability-" + tok + "_1_residue");
      if (!values) continue;
      long badMask = 0, badValue = 0;
      for (size_t r = 0; r < R; ++r) {
        const bool m0 = !std::isnan((*values)[starts[r]]);
        bool mb = false, vb = false;
        for (int i = starts[r]; i < starts[r + 1]; ++i) {
          const bool m = !std::isnan((*values)[i]);
          mb = mb || m != m0;
          vb = vb || (m && !isClose((*values)[i], (*values)[starts[r]], true));
        }
        badMask += mb; badValue += vb;
        probs[r][ch] = (*values)[starts[r]]; spec[r][ch] = m0;
      }
      if (badMask) out.push_back({"sequence_probability_nonuniform_residue_mask", "sequence-probability-" + tok + " has a nonuniform mask in " + std::to_string(badMask) + " residue(s)", badMask});
      if (badValue) out.push_back({"sequence_probability_nonuniform_residue_value", "sequence-probability-" + tok + " has nonuniform values in " + std::to_string(badValue) + " residue(s)", badValue});
    }
    auto sit = a.ann.strings.find("condition_sequence_1_residue");
    const std::vector<std::string>* cSeq = sit == a.ann.strings.end() ? nullptr : &sit->second;
    std::vector<uint8_t> seqConditioned(R, 0);
    bool anySpec = false, anySeq = false;
    for (size_t r = 0; r < R; ++r) {
      seqConditioned[r] = cSeq && (*cSeq)[starts[r]] != "<M>";
      anySeq = anySeq || seqConditioned[r];
      for (int ch = 0; ch < 28; ++ch) anySpec = anySpec || spec[r][ch];
    }
    if (anySpec || anySeq) {
      static const std::set<std::string> AA = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
      static const std::set<std::string> RNA = {"A", "C", "G", "U"}, DNA = {"DA", "DC", "DG", "DT"};
      long nonfinite = 0, outOfRange = 0, wrongType = 0, exceeds = 0, below = 0, incomplete = 0, conflicting = 0;
      for (size_t r = 0; r < R; ++r) {
        const std::string& res = a.site.resName[starts[r]];
        const bool aa = AA.count(res) || res == "UNK" || res == "<M>";
        const bool rna = RNA.count(res) || res == "N" || res == "<M>";
        const bool dna = DNA.count(res) || res == "DN" || res == "<M>";
        bool anyCompatible = false, fully = true, all = true; double mass = 0;
        for (int ch = 0; ch < 28; ++ch) {
          const bool comp = ch < 20 ? aa : ch < 24 ? rna : dna;
          anyCompatible = anyCompatible || comp;
          fully = fully && (spec[r][ch] || !comp);
          all = all && spec[r][ch];
          const double p = probs[r][ch]; const bool fin = std::isfinite(p);
          if (spec[r][ch] && !fin) ++nonfinite;
          if (spec[r][ch] && fin && (p < 0 || p > 1)) ++outOfRange;
          if (spec[r][ch] && fin && p > 0 && !comp) ++wrongType;
          if (spec[r][ch] && fin) mass += p;
        }
        if (mass > 1 + 1e-6) ++exceeds;
        const std::string target = cSeq ? (*cSeq)[starts[r]] : "<M>";
        bool canonical = false; for (const char* t : SEQ_PROB_TOKENS) canonical = canonical || target == t;
        if (anyCompatible && fully && !(seqConditioned[r] && !canonical) && mass < 1 - 1e-6) ++below;
        if (seqConditioned[r] && !all) ++incomplete;
        if (seqConditioned[r]) {
          bool conflict = false;
          for (int ch = 0; ch < 28; ++ch) conflict = conflict || (spec[r][ch] && !isClose(probs[r][ch], target == SEQ_PROB_TOKENS[ch] ? 1.0 : 0.0));
          conflicting += conflict;
        }
      }
      auto push = [&](const char* check, long n, const std::string& msg) { if (n) out.push_back({check, msg, n}); };
      push("sequence_probability_nonfinite", nonfinite, std::to_string(nonfinite) + " specified sequence probability value(s) are not finite");
      push("sequence_probability_out_of_range", outOfRange, std::to_string(outOfRange) + " specified sequence probability value(s) fall outside [0, 1]");
      push("sequence_probability_wrong_token_type", wrongType, std::to_string(wrongType) + " positive sequence probability value(s) target identities from a different polymer type");
      push("sequence_probability_sum_exceeds_one", exceeds, "specified sequence probabilities sum above 1 on " + std::to_string(exceeds) + " residue(s)");
      push("sequence_probability_sum_below_one", below, "fully specified sequence probabilities sum below 1 on " + std::to_string(below) + " residue(s)");
      push("sequence_probability_incomplete_for_c_seq", incomplete, std::to_string(incomplete) + " C_SEQ-conditioned residue(s) do not have all canonical-polymer probabilities explicitly specified");
      push("sequence_probability_conflicts_with_c_seq", conflicting, std::to_string(conflicting) + " residue(s) have sequence probabilities that conflict with C_SEQ");
    }
  }
  // 16-18
  { Context<MockBatch> ctx{a, b, nTok}; centering(ctx, out); supportsLocalLatent(ctx, out); }
  {
    std::map<std::string, int> residues;
    for (int s : residueStarts(a)) ++residues[chainOf(a, s)];
    long bad = 0;
    for (size_t i = 0; i < a.n(); ++i) {
      if (a.site.atomName[i] != "OXT" || (a.atomize.size() == a.n() && a.atomize[i])) continue;
      if (!b.supportsLocalLatent[a.tokenId[i]]) continue;
      const int ct = a.site.chainType[i];
      if ((ct == rfd4p::tables::CT_POLYPEPTIDE_D || ct == rfd4p::tables::CT_POLYPEPTIDE_L || ct == rfd4p::tables::CT_CYCLIC_PSEUDO_PEPTIDE) && residues[chainOf(a, i)] > 1) ++bad;
    }
    if (bad) out.push_back({"oxt_on_local_latent_token", std::to_string(bad) + " OXT atom(s) found on supports_local_latent non-atomized token(s)", bad});
  }
}
}  // namespace ref_inv

void runAllOpt(rfd4p::atoms::AtomArray& a, const MockBatch& b, std::vector<Violation>& v) {
  rfd4p::invariants::Context<MockBatch> c{a, b, b.n};
  rfd4p::invariants::moleculesOnSeparateChains(c, v);
  rfd4p::invariants::standardAnnotationLevels(c, v);
  rfd4p::invariants::globalTokenIdConsistent(c, v);
  rfd4p::invariants::centroidAllOrNothing(c, v);
  rfd4p::invariants::conditioningCoordsNotNan(c, v);
  rfd4p::invariants::expandableSegmentConditioning(c, v);
  rfd4p::invariants::bondLengths(c, v);
  rfd4p::invariants::unindexedCoordConditioning(c, v);
  rfd4p::invariants::conditioning(c, v);
  rfd4p::invariants::atomizedIndexed(c, v);
  rfd4p::invariants::indexGroupConnectivity(c, v);
  rfd4p::invariants::coordinatesNotNan(c, v);
  rfd4p::invariants::elementEncoding(c, v);
  rfd4p::invariants::sequenceConditioning(c, v);
  rfd4p::invariants::sequenceProbabilities(c, v);
  rfd4p::invariants::centering(c, v);
  rfd4p::invariants::supportsLocalLatent(c, v);
  rfd4p::invariants::noOxtOnLocalLatent(c, v);
}

void assertSameViolations(const std::vector<Violation>& got, const std::vector<Violation>& want, const char* label) {
  if (got.size() != want.size()) {
    std::cerr << "FAIL [" << label << "]: size got=" << got.size() << " want=" << want.size() << "\n";
    for (const auto& x : got) std::cerr << "  GOT:  [" << x.check << "] (" << x.count << ") " << x.message << "\n";
    for (const auto& x : want) std::cerr << "  WANT: [" << x.check << "] (" << x.count << ") " << x.message << "\n";
    std::exit(1);
  }
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i].check != want[i].check || got[i].message != want[i].message || got[i].count != want[i].count) {
      std::cerr << "FAIL [" << label << "] idx " << i << ":\n  GOT:  [" << got[i].check << "] (" << got[i].count << ") " << got[i].message
                << "\n  WANT: [" << want[i].check << "] (" << want[i].count << ") " << want[i].message << "\n";
      std::exit(1);
    }
  }
}

void buildComplex(int nRes, int nChains, bool withSeqProb, bool withCoordCond, rfd4p::atoms::AtomArray& a, MockBatch& b) {
  a = rfd4p::atoms::AtomArray{};
  const int atomsPerRes = 8;
  const char* anames[8] = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"};
  const double dx[8] = {0.0, 1.45, 2.50, 2.50, 1.45, 1.45, 2.40, 0.50};
  const double dy[8] = {0.0, 0.0,  1.00, 2.20, -1.50, -2.50, -3.50, -3.50};
  const int resPerChain = std::max(1, nRes / nChains);
  const int M = rfd4p::tables::TOKEN_TO_IDX.at("<M>");

  for (int r = 0; r < nRes; ++r) {
    const int ch = std::min(nChains - 1, r / resPerChain);
    const std::string cid(1, (char)('A' + ch));
    const int localR = r - ch * resPerChain + 1;
    const int baseAtom = (int)a.site.x.size();
    for (int k = 0; k < atomsPerRes; ++k) {
      a.site.chainId.push_back(cid);
      a.site.resId.push_back(localR);
      a.site.insCode.push_back("");
      a.site.resName.push_back("LEU");
      a.site.atomName.push_back(anames[k]);
      a.site.element.push_back(k == 0 ? "N" : k == 3 ? "O" : "C");
      a.site.x.push_back(r * 3.8 + dx[k]);
      a.site.y.push_back(dy[k]);
      a.site.z.push_back(ch * 20.0);
      a.site.occupancy.push_back(1.0);
      a.site.chainType.push_back(rfd4p::tables::CT_POLYPEPTIDE_L);
      a.ids.chainIid.push_back(cid + "_1");
      a.ids.moleculeIid.push_back(ch);
      a.atomize.push_back(0);
      a.isProteinBackbone.push_back(k < 4 ? 1 : 0);
      a.isRnaBackbone.push_back(0);
      a.isDnaBackbone.push_back(0);
    }
    a.site.n = a.site.x.size();
    // Intra-residue bonds (< 1.6 A)
    a.bonds.push_back({baseAtom + 0, baseAtom + 1, 1});
    a.bonds.push_back({baseAtom + 1, baseAtom + 2, 1});
    a.bonds.push_back({baseAtom + 2, baseAtom + 3, 2});
    a.bonds.push_back({baseAtom + 1, baseAtom + 4, 1});
    // Inter-residue peptide bond (< 1.4 A) within same chain
    if (localR > 1) a.bonds.push_back({baseAtom - atomsPerRes + 2, baseAtom + 0, 1});
  }
  rfd4p::atoms::addGlobalTokenIdAnnotation(a);
  const size_t na = a.n();
  a.ann.ints["condition_index_1_residue"].assign(na, 1);
  a.ann.ints["condition_index-group_1_token"].assign(na, 0);
  a.ann.ints["annotation_expsegmin_1_residue"].assign(na, -1);
  a.ann.strings["condition_sequence_1_residue"].assign(na, withSeqProb ? "LEU" : "<M>");
  if (withSeqProb) {
    for (int ch = 0; ch < 28; ++ch) {
      const std::string k = std::string("condition_sequence-probability-") + rfd4p::invariants::SEQ_PROB_TOKENS[ch] + "_1_residue";
      a.ann.floats[k].assign(na, ch == 10 ? 1.0 : 0.0);  // LEU == index 10
    }
  }

  b = MockBatch{};
  b.n = nRes;
  b.tokenType.assign((size_t)nRes, rfd4p::tables::TT_PROTEIN);
  const int leuIdx = rfd4p::tables::TOKEN_TO_IDX.at("LEU");
  b.residueType.assign((size_t)nRes, leuIdx);
  b.conditionSequence.assign((size_t)nRes, withSeqProb ? leuIdx : M);
  b.tokenBondPathLength.assign((size_t)nRes * (size_t)nRes, 1);
  b.coordGroup.assign((size_t)nRes * 37, -1);
  b.atom37Mask.assign((size_t)nRes * 37, 0);
  b.conditionIndex.assign((size_t)nRes * 37, 1);
  b.supportsLocalLatent.assign((size_t)nRes, 1);
  b.element.assign((size_t)nRes * 37, withSeqProb ? 6 : -1);
  b.coords.assign((size_t)nRes * 37 * 3, 0.f);
  b.condCoord.assign((size_t)nRes * 37 * 3, std::numeric_limits<float>::quiet_NaN());
  for (int t = 0; t < nRes; ++t) {
    for (int s = 0; s < 5; ++s) {
      b.atom37Mask[(size_t)t * 37 + s] = 1;
      if (withCoordCond && (s < 3 || s == 4)) b.condCoord[((size_t)t * 37 + s) * 3] = 0.f;
    }
  }
}

}  // namespace

int main() {
  // 1. Valid complexes parity (0 violations on both ref & opt).
  for (bool sp : {false, true}) {
    for (bool cc : {false, true}) {
      rfd4p::atoms::AtomArray a; MockBatch b;
      buildComplex(80, 4, sp, cc, a, b);
      std::vector<Violation> got, want;
      runAllOpt(a, b, got);
      ref_inv::runAllRef(a, b, want);
      assertSameViolations(got, want, "valid");
      require(got.empty(), "expected 0 violations on valid complex");
    }
  }

  // 1b. A whole residue at +-Inf is uniform by == and not by isClose: the probabilities are summed per atom, as before.
  for (const double inf : {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
    rfd4p::atoms::AtomArray a; MockBatch b;
    buildComplex(24, 3, true, true, a, b);
    for (int i = 16; i < 24; ++i) a.ann.floats["condition_sequence-probability-ALA_1_residue"][i] = inf;
    std::vector<Violation> got, want;
    runAllOpt(a, b, got);
    ref_inv::runAllRef(a, b, want);
    assertSameViolations(got, want, "a residue at infinity");
  }
  // 1c. Annotations of another length are left alone (they were read past their end: CubeJerry).
  {
    rfd4p::atoms::AtomArray a; MockBatch b;
    buildComplex(24, 3, true, true, a, b);
    a.ann.ints["condition_index_1_residue"].clear();
    a.ann.ints["condition_index_1_residue"].shrink_to_fit();
    a.ann.strings["annotation_expsegmax_1_residue"] = {"x"};
    a.ann.ints.erase("annotation_expsegmax_1_residue");
    std::vector<Violation> got;
    runAllOpt(a, b, got);
    for (const auto& v : got) require(std::string(v.check) != "standard_annotation_level_violated", "a short annotation was read");
  }

  // 2. Deliberate violations across EVERY optimized check (verify exact check, count, message, order).
  {
    rfd4p::atoms::AtomArray a; MockBatch b;
    buildComplex(24, 3, true, true, a, b);
    // multiple_molecules_on_chain
    a.ids.moleculeIid[0] = 99;
    // standard_annotation_level_violated (int + string + float + +-Inf in seqProb)
    a.ann.ints["condition_index_1_residue"][1] = 0;
    a.ann.strings["condition_sequence_1_residue"][9] = "ALA";
    a.ann.floats["condition_sequence-probability-ALA_1_residue"][16] = std::numeric_limits<double>::infinity();
    a.ann.floats["condition_sequence-probability-ALA_1_residue"][17] = std::numeric_limits<double>::infinity();
    // global_token_id_inconsistent (shift residue 0's last atom into token 1 so token count stays == b.n)
    a.tokenId[7] = 1;
    // centroid_conditioning_partial_chain & not_all_or_nothing
    a.ann.floats["condition_ChainCentroid_1_atom"].assign(a.n() * 3, std::numeric_limits<double>::quiet_NaN());
    a.ann.floats["condition_ChainCentroid_1_atom"][0] = 1.0;
    a.ann.floats["condition_ChainCentroid_1_atom"][1] = 2.0;
    a.ann.floats["condition_ChainCentroid_1_atom"][2] = 3.0;
    // bond_length (inter-residue polymer > 2.0 A & general > 4.0 A)
    a.site.x[8] += 10.0;
    // index_group_molecule_must_be_connected
    b.tokenBondPathLength[0 * b.n + 2] = 0;
    // noOxtOnLocalLatent
    a.site.atomName[7] = "OXT";
    // sequence_probability out_of_range + wrong_token_type + conflicts
    a.ann.floats["condition_sequence-probability-DA_1_residue"][24] = 1.5;

    std::vector<Violation> got, want;
    runAllOpt(a, b, got);
    ref_inv::runAllRef(a, b, want);
    assertSameViolations(got, want, "multi_violation");
    require(got.size() >= 8, "expected >= 8 distinct violations");
  }

  // 3. Cross-group backbone bond violation parity.
  {
    rfd4p::atoms::AtomArray a; MockBatch b;
    buildComplex(16, 2, false, false, a, b);
    for (size_t i = 8; i < 16; ++i) a.ann.ints["condition_index-group_1_token"][i] = 1;
    std::vector<Violation> got, want;
    runAllOpt(a, b, got);
    ref_inv::runAllRef(a, b, want);
    assertSameViolations(got, want, "cross_group_bond");
    require(!got.empty() && got[0].check == "backbone_bond_index_group", "expected backbone_bond_index_group");
  }

  // 4. Non-backbone coord conditioning without sequence conditioning parity.
  {
    rfd4p::atoms::AtomArray a; MockBatch b;
    buildComplex(12, 2, false, false, a, b);
    // Slot 3 is CB (non-backbone in atom37: 0=N, 1=CA, 2=C, 3=CB, 4=O)
    b.condCoord[(0 * 37 + 3) * 3] = 1.0f;
    std::vector<Violation> got, want;
    runAllOpt(a, b, got);
    ref_inv::runAllRef(a, b, want);
    assertSameViolations(got, want, "non_bb_coord");
    require(!got.empty() && got[0].check == "coord_conditioned_must_be_seq_conditioned", "expected non-bb violation");
  }

  // 5. ABBA timing benchmark across 500, 1000, 2000 residues (with & without seqProb).
  struct Case { const char* name; int nRes; bool sp, cc; };
  for (Case cs : std::vector<Case>{
      {"500res_uncond",         500,  false, false},
      {"1000res_uncond",       1000,  false, false},
      {"1000res_seqprob_coord",1000,  true,  true},
      {"2000res_seqprob_coord",2000,  true,  true}}) {
    rfd4p::atoms::AtomArray a; MockBatch b;
    buildComplex(cs.nRes, 4, cs.sp, cs.cc, a, b);
    std::vector<Violation> got, want;
    runAllOpt(a, b, got);
    ref_inv::runAllRef(a, b, want);
    assertSameViolations(got, want, cs.name);
    constexpr int REPS = 20;
    auto benchRef = [&]() {
      size_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < REPS; ++i) { std::vector<Violation> v; ref_inv::runAllRef(a, b, v); sink += v.size(); }
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999u) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
    };
    auto benchOpt = [&]() {
      size_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < REPS; ++i) { std::vector<Violation> v; runAllOpt(a, b, v); sink += v.size(); }
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999u) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
    };
    (void)benchRef(); (void)benchOpt();
    const double a1 = benchRef(), b1 = benchOpt(), b2 = benchOpt(), a2 = benchRef();
    const double refMs = 0.5 * (a1 + a2), optMs = 0.5 * (b1 + b2);
    std::printf("%-24s orig=%.3f ms  opt=%.3f ms  speedup=%.2fx  (DIFFS=0)\n", cs.name, refMs, optMs, refMs / optMs);
  }

  // Regression: negative tokenId emits violation, INT_MAX tokenId does not OOM, and indexGroupConnectivity short-circuits.
  {
    auto makeMinimal = [](int tok0, int tok1) {
      rfd4p::atoms::AtomArray a;
      a.site.n = 2;
      a.site.atomName = {"CB", "N"};
      a.site.resName = {"ALA", "ALA"};
      a.site.chainId = {"A", "A"};
      a.site.resId = {1, 2};
      a.tokenId = {tok0, tok1};
      a.ids.moleculeIid = {0, 0};
      a.ann.ints["annotation_expsegmin_1_residue"] = {1, 1};
      a.ann.ints["condition_hotspot_1_atom"] = {1, 1};
      MockBatch b;
      b.tokenType = {rfd4p::tables::TT_PROTEIN};
      b.n = 1;
      return std::pair<rfd4p::atoms::AtomArray, MockBatch>{std::move(a), std::move(b)};
    };
    {
      auto [a, b] = makeMinimal(-1, -1);
      std::vector<Violation> v;
      rfd4p::invariants::Context<MockBatch> ctx{a, b, 1};
      rfd4p::invariants::expandableSegmentConditioning(ctx, v);
      require(v.size() == 1 && v[0].count == 1, "negative tokenId must emit violation");
    }
    {
      auto [a, b] = makeMinimal(-1, std::numeric_limits<int>::max());
      std::vector<Violation> v;
      rfd4p::invariants::Context<MockBatch> ctx{a, b, 1};
      rfd4p::invariants::expandableSegmentConditioning(ctx, v);
      require(v.size() == 1 && v[0].count == 2, "INT_MAX tokenId must count without OOM");
    }
    {
      rfd4p::atoms::AtomArray a;
      a.site.n = 2;
      a.site.atomName = {"CB", "N"};
      a.site.resName = {"ALA", "ALA"};
      a.site.chainId = {"A", "A"};
      a.site.resId = {1, 2};
      a.tokenId = {0, 999999};  // OOB j must not be dereferenced when i is neither link atom
      a.ids.moleculeIid = {0, 0};
      a.ann.ints["condition_index-group_1_token"] = {0, 1};
      a.bonds.push_back({0, 1, 1});
      MockBatch b;
      b.tokenType = {rfd4p::tables::TT_PROTEIN};
      b.n = 1;
      b.tokenBondPathLength = {0};
      std::vector<Violation> v;
      rfd4p::invariants::Context<MockBatch> ctx{a, b, 1};
      rfd4p::invariants::indexGroupConnectivity(ctx, v);
      require(v.empty(), "indexGroupConnectivity must short-circuit before reading tokenId[j]");
    }
  }

  std::printf("PASS invariants_perf_parity_test\n");
  return 0;
}
