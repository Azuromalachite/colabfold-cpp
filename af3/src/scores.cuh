// The two structure terms of AlphaFold 3's ranking score (alphafold3/model/confidences.py), on the
// atoms this port writes - checked against AF3's own functions by scores_oracle.py:
//
//   has_clash: some polymer chain has more than 100 atoms, or more than half its atoms, within
//     1.1 A of another polymer atom that is not its own residue or a sequence neighbour's;
//   fraction_disordered: the fraction of protein residues whose relative solvent accessibility,
//     DSSP's (each protein chain alone) averaged over a 25-residue window, exceeds 0.581.
//
//   ranking_score = 0.8 ipTM + 0.2 pTM (pTM alone for one chain) + 0.5 disordered - 100 clash
//
// The accessibility is DSSP's own method (Kabsch & Sander's dot surface as mkdssp computes it): 401
// golden-spiral dots on each atom's sphere grown by a 1.4 A probe, DSSP's radii (N 1.65, CA 1.87,
// C 1.76, O 1.4, every other heavy atom 1.8), float arithmetic, and the residue's total rounded to
// an integer before it is divided by the residue's maximum (Sander & Rost 1994).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../../structure.h"

inline std::vector<ScoreAtom> scoreAtoms(const std::string& dataDir) {
  std::vector<ScoreAtom> out;
  std::ifstream tf(heldPath(dataDir + "/template.pdb"));
  if (tf) {
    // 🔴 THE CHAIN FROM THE BATCH, NOT THE PDB's ONE CHARACTER: past 62 chains (26 before) the PDB
    // wraps, and two chains sharing a letter were scored - and written to the mmCIF - as one
    out = pdbAtoms(tf, nullptr);
    const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId"); int dense = (int)M.meta("batch.dense");
    const int *residue = M.i("batch.residueOfToken"), *isDna = M.i("batch.isDna"), *isRna = M.i("batch.isRna");
    const int tokens = (int)M.meta("batch.tokens");
    if (tokens <= 0 || dense <= 0) throw std::runtime_error("template.pdb needs a positive number of atom slots");
    const size_t slots = (size_t)tokens * dense;
    for (auto& a : out) {
      if (a.slot >= slots) throw std::runtime_error("template.pdb slot " + std::to_string(a.slot) + " is outside the batch");
      int token = a.slot / dense;
      a.chain = chainLabel(asym[token]);
      a.molecule = residue[token] < 0 ? 4 : isDna[token] ? 2 : isRna[token] ? 3 : 1;   // (a one-token free amino acid is not isLigand)
    }
    // ...and each ligand's and modified residue's whole code from the featuriser's components.txt (A1J91, which the
    // PDB's three columns keep as A1J); absent from an older featuriser's directory, the three columns stand
    std::ifstream cf(heldPath(dataDir + "/components.txt"));
    std::map<int, std::string> codeOf;
    for (int from, count; cf >> from >> count;) { std::string code; cf >> code; for (int k = 0; k < count; ++k) codeOf[from + k] = code; }
    for (auto& a : out) {
      auto c = codeOf.find((int)(a.slot / dense));
      if (c != codeOf.end() && c->second.compare(0, a.res.size(), a.res) == 0) a.comp = c->second;
    }
    return out;
  }
  static const char* RES[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  int n = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
  const int* aatype = M.i("batch.aatype"); const int* names = M.i("batch.refAtomNameChars");
  const int* elem = M.i("batch.refElement"); const float* mask = M.f("batch.predDenseAtomMask");
  // (the chains as written: rf3's batch.asymId numbers its units by their ids as text, so asym N is not the Nth
  // chain of the job when its ids are out of order - batch.outputAsymId is)
  const int* chain = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId"); const int* resIdx = M.i("batch.residueIndex");
  for (int t = 0; t < n; ++t) for (int k = 0; k < dense; ++k) {
    size_t i = (size_t)t * dense + k;
    if (!mask[i]) continue;
    ScoreAtom a;
    a.slot = i; a.het = false; a.icode = ' ';
    for (int c = 0; c < 4; ++c) { int ch = names[i * 4 + c]; if (ch > 0) a.name += (char)(ch + 32); }
    a.res = aatype[t] >= 0 && aatype[t] < 20 ? RES[aatype[t]] : "UNK"; a.comp = a.res;
    a.chain = chainLabel(chain[t]); a.seq = resIdx[t];
    a.element = elem[i] == 1 ? "H" : "C";
    out.push_back(a);
  }
  return out;
}

// Sander & Rost's maximum accessible areas (AF3's table; anything else counts as alanine)
inline float maxAccessible(char aa) {
  static const std::map<char, float> m = {
    {'A', 106}, {'R', 248}, {'N', 157}, {'D', 163}, {'C', 135}, {'Q', 198}, {'E', 194}, {'G', 84}, {'H', 184},
    {'I', 169}, {'L', 164}, {'K', 205}, {'M', 188}, {'F', 197}, {'P', 136}, {'S', 130}, {'T', 142}, {'W', 227},
    {'Y', 222}, {'V', 142}};
  auto it = m.find(aa);
  return it == m.end() ? 106.f : it->second;
}

// coordinates as the PDB carries them (three decimals), which is what AF3 scores
inline float pdbRound(float v) { char b[32]; snprintf(b, sizeof b, "%.3f", v); return std::strtof(b, nullptr); }

inline bool hasClash(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    for (auto& r : chains[c].residues) for (size_t i : r.atoms) {
      const ScoreAtom& a = atoms[i];
      pts.push_back({ pdbRound(x[a.slot * 3]), pdbRound(x[a.slot * 3 + 1]), pdbRound(x[a.slot * 3 + 2]), (int)c, a.seq });
    }
  }
  if (pts.empty()) return false;
  const float R = 1.1f;
  auto cell = [&](float v) { return (long)std::floor(v / R); };
  std::unordered_map<long long, std::vector<int>> grid;
  auto key = [](long a, long b, long c) { return ((a & 0x1FFFFF) << 42) | ((b & 0x1FFFFF) << 21) | (c & 0x1FFFFF); };
  for (int i = 0; i < (int)pts.size(); ++i) grid[key(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z))].push_back(i);
  std::vector<char> clash(pts.size(), 0);
  for (int i = 0; i < (int)pts.size(); ++i) {
    long cx = cell(pts[i].x), cy = cell(pts[i].y), cz = cell(pts[i].z);
    for (long dx = -1; dx <= 1 && !clash[i]; ++dx) for (long dy = -1; dy <= 1 && !clash[i]; ++dy)
      for (long dz = -1; dz <= 1 && !clash[i]; ++dz) {
        auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
        if (it == grid.end()) continue;
        for (int j : it->second) {
          double ex = (double)pts[i].x - pts[j].x, ey = (double)pts[i].y - pts[j].y, ez = (double)pts[i].z - pts[j].z;
          if (ex * ex + ey * ey + ez * ez > (double)R * R) continue;    // query_ball_point: distance <= r
          if (std::abs(pts[i].seq - pts[j].seq) > 1 || pts[i].chain != pts[j].chain) { clash[i] = 1; break; }
        }
      }
  }
  std::map<int, std::pair<size_t, size_t>> perChain;      // chain -> (atoms, clashing)
  for (size_t i = 0; i < pts.size(); ++i) { auto& v = perChain[pts[i].chain]; v.first++; v.second += clash[i]; }
  for (auto& [c, v] : perChain)
    if (v.second > 100 || (double)v.second / v.first > 0.5) return true;
  return false;
}

// DSSP's accessibility of every residue of one chain (the chain alone), rounded as DSSP prints it
inline std::vector<int> dsspAccessibility(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain, const float* x) {
  const float kWater = 1.4f;
  // DSSP's MSurfaceDots(200): 401 points on the unit sphere (built once, thread-safely: samples score in parallel)
  static const std::vector<float> dots = [] {
    std::vector<float> d;
    const int N = 200, P = 2 * N + 1;
    const float golden = (1 + std::sqrt(5.0f)) / 2, kPI = 3.141592653589793238462643383279502884f;
    for (int i = -N; i <= N; ++i) {
      float lat = std::asin((2.0f * i) / P);
      float lon = static_cast<float>(std::fmod(i, golden) * 2 * kPI / golden);
      d.insert(d.end(), { std::sin(lon) * std::cos(lat), std::cos(lon) * std::cos(lat), std::sin(lat) });
    }
    return d;
  }();
  const float weight = (4 * 3.141592653589793238462643383279502884f) / 401;
  struct A { float x, y, z, r; int res; };
  std::vector<A> pts;
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      float r = a.name == "N" ? 1.65f : a.name == "CA" ? 1.87f : a.name == "C" ? 1.76f : a.name == "O" ? 1.4f : 1.8f;
      pts.push_back({ pdbRound(x[a.slot * 3]), pdbRound(x[a.slot * 3 + 1]), pdbRound(x[a.slot * 3 + 2]), r, (int)ri });
    }
  std::vector<float> acc(chain.residues.size(), 0.f);
  // neighbours through a grid of cells as wide as the largest interaction distance
  const float cellW = 2 * (1.87f + kWater);
  auto cell = [&](float v) { return (long)std::floor(v / cellW); };
  std::unordered_map<long long, std::vector<int>> grid;
  auto key = [](long a, long b, long c) { return ((a & 0x1FFFFF) << 42) | ((b & 0x1FFFFF) << 21) | (c & 0x1FFFFF); };
  for (int i = 0; i < (int)pts.size(); ++i) grid[key(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z))].push_back(i);
  std::vector<float> surface(pts.size(), 0.f);
  auto work = [&](int lo, int hi) {
    struct Cand { float x, y, z, r2, d; };
    std::vector<Cand> cands;
    for (int i = lo; i < hi; ++i) {
      const A& a = pts[i];
      cands.clear();
      long cx = cell(a.x), cy = cell(a.y), cz = cell(a.z);
      for (long dx = -1; dx <= 1; ++dx) for (long dy = -1; dy <= 1; ++dy) for (long dz = -1; dz <= 1; ++dz) {
        auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
        if (it == grid.end()) continue;
        for (int j : it->second) {
          const A& b = pts[j];
          float ex = b.x - a.x, ey = b.y - a.y, ez = b.z - a.z, d2 = ex * ex + ey * ey + ez * ez;
          float test = (a.r + kWater) + (b.r + kWater); test *= test;
          if (d2 < test && d2 > 0.0001f) cands.push_back({ ex, ey, ez, (b.r + kWater) * (b.r + kWater), d2 });
        }
      }
      std::sort(cands.begin(), cands.end(), [](const Cand& p, const Cand& q) { return p.d < q.d; });   // nearest first, as DSSP
      float radius = a.r + kWater, s = 0;
      for (size_t k = 0; k < dots.size(); k += 3) {
        float px = dots[k] * radius, py = dots[k + 1] * radius, pz = dots[k + 2] * radius;
        bool free = true;
        for (size_t c = 0; free && c < cands.size(); ++c) {
          float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
          free = cands[c].r2 < ex * ex + ey * ey + ez * ez;
        }
        if (free) s += weight;
      }
      surface[i] = s * radius * radius;
    }
  };
  // (128 atoms a thread: 5CAJ's 2,106 took 5 threads at 512, and each atom is independent - summed in order
  // below, so the count cannot change the answer)
  int nt = std::max(1, std::min((int)std::thread::hardware_concurrency(), (int)(pts.size() / 128) + 1));
  std::vector<std::thread> th;
  for (int t = 0; t < nt; ++t) th.emplace_back(work, (int)(pts.size() * t / nt), (int)(pts.size() * (t + 1) / nt));
  for (auto& t : th) t.join();
  for (size_t i = 0; i < pts.size(); ++i) acc[pts[i].res] += surface[i];
  std::vector<int> out(acc.size());
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}

// AF3's windowed rASA of one chain: DSSP accessibility over the residue's maximum (capped at 1),
// then the mean over a 25-residue window, the ends padded by reflection (numpy's 'reflect')
inline std::vector<double> windowedRasa(const std::vector<int>& acc, const ScoreChain& chain) {
  size_t L = acc.size();
  std::vector<double> rasa(L), out(L);
  for (size_t r = 0; r < L; ++r) rasa[r] = std::min(1.0, (double)acc[r] / maxAccessible(chain.residues[r].aa));
  const int window = 25, hw = (window - 1) / 2;
  auto at = [&](long i) -> double {
    if (L == 1) return rasa[0];
    long period = 2 * ((long)L - 1);
    long j = ((i % period) + period) % period;
    return rasa[j < (long)L ? j : period - j];
  };
  for (size_t r = 0; r < L; ++r) {
    double s = 0;
    for (long k = -hw; k <= hw; ++k) s += at((long)r + k);
    out[r] = s / window;
  }
  return out;
}

inline double fractionDisordered(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  std::vector<double> all;
  std::map<std::string, std::vector<double>> bySequence;    // identical chains share it, as in AF3
  for (auto& c : chains) {
    if (!c.protein) continue;
    std::string seq; for (auto& r : c.residues) seq += r.aa;
    auto it = bySequence.find(seq);
    if (it == bySequence.end()) {
      it = bySequence.emplace(seq, windowedRasa(dsspAccessibility(atoms, c, x), c)).first;
    }
    all.insert(all.end(), it->second.begin(), it->second.end());
  }
  if (all.empty()) return 0.0;
  size_t over = 0; for (double v : all) over += v > 0.581;
  return (double)over / all.size();
}

// the input's atoms and chains, built once a fold rather than once a sample: they are the input's, not the
// coordinates', and reading them re-parsed template.pdb (af3.cu bumps the generation at each fold - a serve
// job's input directory is reused with new contents)
inline LF_TLS int SCORE_ATOMS_GEN = 0;
struct FoldAtoms { std::vector<ScoreAtom> atoms; std::vector<ScoreChain> chains; };
inline const FoldAtoms& foldAtoms() {
  static LF_TLS FoldAtoms cached; static LF_TLS int gen = -1; static LF_TLS std::string dir;
  if (gen != SCORE_ATOMS_GEN || dir != DATA_DIR) {
    cached.atoms = scoreAtoms(DATA_DIR); cached.chains = scoreChains(cached.atoms); gen = SCORE_ATOMS_GEN; dir = DATA_DIR;
  }
  return cached;
}

// The Protenix family's own summary scores (dialect protenixScores: protenix2, mol1 - protenix/model/sample_confidence.py,
// af3-any-model 5d02965): a single chain's ipTM is 0 where AF3's is undefined, the ranking 0.8 ipTM + 0.2 pTM - 100
// has_clash with no disorder term, and the clash test over polymer chain PAIRS below
// (OpenDDE too - structuralTokens: native OpenDDE v1 is built on Protenix and scores as it does, sample_confidence.py:
// ranking_score = 0.8 iptm + 0.2 ptm + 0.5 * disorder(= 0) - 100 has_clash, calculate_iptm 0 for one chain, the same
// af3_clash; with AF3's +0.5 x disorder its near-tied samples were ranked by disorder alone)
inline bool protenixScores() { return M.flag("trunk.dialect.protenixScores") || M.flag("trunk.dialect.structuralTokens"); }
// helixfold3's (helixfold/model/utils.py, colabfold-jax model.py): ipTM 0 without an interface, the chain-pair clash
// test below, and its ranking_confidence 0.8 ipTM + 0.2 pTM - has_clash (no disorder term, a clash costs 1)
inline bool hf3Scores() { return M.flag("confidence.hf3"); }
inline double familyIptm(double iptm) { return (protenixScores() || hf3Scores()) && std::isnan(iptm) ? 0.0 : iptm; }
// Protenix's clash test (af3-any-model has_clash_helixfold3, HelixFold3's get_has_clash): over polymer atoms only, a
// pair of chains clashes when more than 100 atom PAIRS sit closer than 1.1 A, or more than half the smaller chain's
// atom count; one polymer chain never clashes
inline bool hasClashChainPairs(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  // (the close pairs counted through a grid of 1.1 A cells - each pair of chains' count the same as every-atom-against-every-
  // atom's, the same rounded coordinates and the same double test - where the all-pairs loop was 222 ms a sample at 2,278
  // tokens; merge review R55)
  struct P { float x, y, z; int chain; };
  std::vector<P> pts;
  std::vector<size_t> sizes;
  for (auto& c : chains) {
    if (!c.polymer) continue;
    const int ci = (int)sizes.size(); size_t k = 0;
    for (auto& r : c.residues) for (size_t i : r.atoms) {
      const size_t sl = atoms[i].slot;
      pts.push_back({ pdbRound(x[sl * 3]), pdbRound(x[sl * 3 + 1]), pdbRound(x[sl * 3 + 2]), ci }); ++k;
    }
    sizes.push_back(k);
  }
  const int nc = (int)sizes.size();
  if (nc < 2) return false;
  const float R = 1.1f;
  auto cell = [&](float v) { return (long)std::floor(v / R); };
  auto key = [](long a, long b, long c) { return ((a & 0x1FFFFF) << 42) | ((b & 0x1FFFFF) << 21) | (c & 0x1FFFFF); };
  std::unordered_map<long long, std::vector<int>> grid;
  for (int i = 0; i < (int)pts.size(); ++i) grid[key(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z))].push_back(i);
  std::vector<double> close((size_t)nc * nc, 0.0);
  for (int i = 0; i < (int)pts.size(); ++i) {
    const P& p = pts[i];
    const long cx = cell(p.x), cy = cell(p.y), cz = cell(p.z);
    for (long dx = -1; dx <= 1; ++dx) for (long dy = -1; dy <= 1; ++dy) for (long dz = -1; dz <= 1; ++dz) {
      auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
      if (it == grid.end()) continue;
      for (int j : it->second) {
        const P& q = pts[j];
        if (q.chain <= p.chain) continue;                // (each pair once, chain a before chain b)
        const double ex = (double)p.x - q.x, ey = (double)p.y - q.y, ez = (double)p.z - q.z;
        if (ex * ex + ey * ey + ez * ez < 1.1 * 1.1) close[(size_t)p.chain * nc + q.chain] += 1;
      }
    }
  }
  for (int a = 0; a + 1 < nc; ++a)
    for (int b = a + 1; b < nc; ++b) {
      const double c = close[(size_t)a * nc + b];
      if (c > 100 || c / (double)std::min(sizes[a], sizes[b]) > 0.5) return true;
    }
  return false;
}
struct StructureScores { bool clash; double disordered; };
inline StructureScores structureScores(const std::vector<float>& x) {
  const FoldAtoms& fa = foldAtoms();
  return { protenixScores() || hf3Scores() ? hasClashChainPairs(fa.atoms, fa.chains, x.data()) : hasClash(fa.atoms, fa.chains, x.data()),
           fractionDisordered(fa.atoms, fa.chains, x.data()) };
}
inline double rankingScore(double ptm, double iptm, const StructureScores& s) {
  if (protenixScores()) return 0.8 * familyIptm(iptm) + 0.2 * ptm - 100.0 * (s.clash ? 1 : 0);
  if (hf3Scores()) return 0.8 * familyIptm(iptm) + 0.2 * ptm - 1.0 * (s.clash ? 1 : 0);
  double base = std::isnan(iptm) ? ptm : 0.8 * iptm + 0.2 * ptm;
  return base + 0.5 * s.disordered - 100.0 * (s.clash ? 1 : 0);
}

// Mol-1's written C-termini (dialect rebuildCterminalOxygens; mol/runner/inference.py fix_cterminal_carboxyl_oxygens,
// af3-any-model mol1_rebuild_cterminal_oxygens): each chain's LAST residue with C, CA, O and OXT keeps the oxygen nearer
// C as O, and OXT becomes its reflection across the C->CA axis - after the confidences, on the coordinates written.
// OpenDDE's (structuralTokens; OpenDDE 1.1.1 and 2.0.0 opendde/data/utils.py:242-362 _repair_terminal_oxt_coordinates,
// thresholds :26-32): only a PROTEIN chain's terminal OXT (mol_type "protein", :258-259 - a ligand entity, a free amino
// acid included, is "ligand": data/core/parser.py:1196-1199), never O, and only when it is invalid (C-OXT outside
// 1.0-1.7 A or O-OXT under 1.8, :312-322); skipped when C, O or OXT has a bond outside the residue (:272-286), when a
// reference atom is masked or not finite (:296-302), or when the predicted C-CA (1.3-1.7) or C-O (1.0-1.5) is unsound (:324-338).
// The OXT is the REFERENCE conformer's C->OXT vector rotated from the reference's C/CA/O frame into the prediction's
// (:340-360, the frame _local_coordinate_frame :218-239), the reference's own C-OXT and O-OXT held to the same bounds (:345-354)
inline std::vector<float> writtenCoordinates(const std::vector<float>& x) {
  const bool opendde = M.flag("trunk.dialect.structuralTokens");
  if (!opendde && !M.flag("trunk.dialect.rebuildCterminalOxygens")) return x;
  std::vector<float> y = x;
  const FoldAtoms& fa = foldAtoms();
  using V = std::array<double, 3>;
  auto sub = [](const V& p, const V& q) { return V{ p[0] - q[0], p[1] - q[1], p[2] - q[2] }; };
  auto dot = [](const V& p, const V& q) { return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]; };
  auto dist = [&](const V& p, const V& q) { const V d = sub(p, q); return std::sqrt(dot(d, d)); };
  // the columns (CA axis, O axis orthogonalised against it, their cross product), or none when either is degenerate
  auto frame = [&](const V& c, const V& ca, const V& o, V (&f)[3]) {
    V u = sub(ca, c); const double un = std::sqrt(dot(u, u));
    if (!std::isfinite(un) || un < 1e-6) return false;
    for (auto& e : u) e /= un;
    V w = sub(o, c); const double wu = dot(w, u);
    for (int k = 0; k < 3; ++k) w[k] -= wu * u[k];
    const double wn = std::sqrt(dot(w, w));
    if (!std::isfinite(wn) || wn < 1e-6) return false;
    for (auto& e : w) e /= wn;
    f[0] = u; f[1] = w; f[2] = V{ u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0] };
    return true;
  };
  std::vector<std::pair<size_t, size_t>> links;
  const float *refPos = nullptr, *refMask = nullptr;
  if (opendde) {
    links = pdbLinks(heldPath(DATA_DIR + "/template.pdb"));     // (declared bonds; a C terminus has no peptide bond onward)
    if (M.has("batch.refPos")) refPos = M.f("batch.refPos");
    if (M.has("batch.refMask")) refMask = M.f("batch.refMask");
    if (!refPos) return y;
  }
  for (auto& c : fa.chains) {
    if (c.residues.empty() || (opendde && !c.protein)) continue;
    const auto& last = c.residues.back().atoms;
    std::map<std::string, size_t> at, idx;
    for (size_t i : last) if (at.emplace(fa.atoms[i].name, fa.atoms[i].slot).second) idx[fa.atoms[i].name] = i; else idx.erase(fa.atoms[i].name);
    if (!at.count("C") || !at.count("CA") || !at.count("O") || !at.count("OXT")) continue;
    auto P = [&](const char* n) { const size_t sl = at[n]; return V{ x[sl * 3], x[sl * 3 + 1], x[sl * 3 + 2] }; };
    const V a = P("C"), ca = P("CA"), o = P("O"), oxt = P("OXT");
    if (opendde) {
      if (!idx.count("C") || !idx.count("CA") || !idx.count("O") || !idx.count("OXT")) continue;   // (exactly one of each)
      bool external = false;
      for (const char* n : { "C", "O", "OXT" })
        for (auto& l : links) {
          const size_t i = idx[n];
          if (l.first != i && l.second != i) continue;
          const size_t j = l.first == i ? l.second : l.first;
          if (std::find(last.begin(), last.end(), j) == last.end()) external = true;
        }
      if (external) continue;
      const char* names[4] = { "C", "CA", "O", "OXT" };
      V r[4]; bool usable = true;
      for (int k = 0; k < 4; ++k) {
        const size_t sl = at[names[k]];
        if (refMask && !refMask[sl]) usable = false;
        r[k] = V{ refPos[sl * 3], refPos[sl * 3 + 1], refPos[sl * 3 + 2] };
        for (double e : r[k]) if (!std::isfinite(e)) usable = false;
      }
      for (const V* p : { &a, &ca, &o }) for (double e : *p) if (!std::isfinite(e)) usable = false;
      if (!usable) continue;
      const double cOxt = dist(oxt, a), oOxt = dist(oxt, o);
      if (std::isfinite(cOxt) && cOxt >= 1.0 && cOxt <= 1.7 && std::isfinite(oOxt) && oOxt >= 1.8) continue;   // sound
      const double cCa = dist(ca, a), cO = dist(o, a);
      if (!(cCa >= 1.3 && cCa <= 1.7 && cO >= 1.0 && cO <= 1.5)) continue;
      V pf[3], rf[3];
      if (!frame(a, ca, o, pf) || !frame(r[0], r[1], r[2], rf)) continue;
      const V v = sub(r[3], r[0]);
      const double rcOxt = std::sqrt(dot(v, v)), roOxt = dist(r[3], r[2]);
      if (!(rcOxt >= 1.0 && rcOxt <= 1.7 && roOxt >= 1.8)) continue;
      // rotation = pred_frame @ ref_frame.T, both with the axes as columns: OXT = C + sum_m pf[m] (rf[m] . v)
      V out = a;
      for (int m = 0; m < 3; ++m) { const double t = dot(rf[m], v); for (int k = 0; k < 3; ++k) out[k] += pf[m][k] * t; }
      for (int k = 0; k < 3; ++k) y[at["OXT"] * 3 + k] = (float)out[k];
      continue;
    }
    const auto b = dist(o, a) <= dist(oxt, a) ? o : oxt;
    const double len = std::max(dist(ca, a), 1e-8);
    V u, v; double vu = 0;
    for (int k = 0; k < 3; ++k) { u[k] = (ca[k] - a[k]) / len; v[k] = b[k] - a[k]; vu += v[k] * u[k]; }
    for (int k = 0; k < 3; ++k) {
      y[at["O"] * 3 + k] = (float)b[k];
      y[at["OXT"] * 3 + k] = (float)(a[k] + 2.0 * vu * u[k] - v[k]);
    }
  }
  return y;
}

// af3 --score-pdb=FILE: the two terms for any PDB (the oracle's input, without a fold)
inline int scorePdbMain(const std::string& path) {
  std::ifstream in(path);
  if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
  std::vector<float> x;
  std::vector<ScoreAtom> atoms;
  try {
    atoms = pdbAtoms(in, &x, true);
  } catch (const std::runtime_error& e) {
    fprintf(stderr, "%s: %s\n", path.c_str(), e.what());
    return 1;
  }
  std::vector<ScoreChain> chains = scoreChains(atoms);
  printf("%s: fraction_disordered %.6f  has_clash %d\n", path.c_str(), fractionDisordered(atoms, chains, x.data()),
         (int)hasClash(atoms, chains, x.data()));
  return 0;
}

inline std::vector<size_t> writeStructure(const std::string& path, const std::vector<float>& x, const float* bfactors) {
  const size_t slots = (size_t)M.meta("batch.tokens") * (size_t)M.meta("batch.dense");
  if (x.size() < slots * 3) {
    fprintf(stderr, "the structure to write has %zu coordinates where %zu atom slots want %zu\n", x.size(), slots, slots * 3);
    exit(1);
  }
  const std::vector<float> written = writtenCoordinates(x);
  return cifPath(path) ? writeCif(path, written, bfactors, foldAtoms().atoms, pdbLinks(heldPath(DATA_DIR + "/template.pdb"))) : writePdb(path, written, bfactors);
}
