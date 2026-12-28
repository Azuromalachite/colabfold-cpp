// From the repository root, use the same compiler and CPU backend for both snapshots.
// b=$(mktemp -d)
// git archive 8ac497b relax | tar -x -C "$b"
// clang++ -std=c++17 -O2 -ffp-contract=off -Irelax/disulfide_test -I"$b/relax" relax/relax_disulfide_test.cpp "$b/relax/lbfgs/lbfgs.cpp" -o "$b/base"
// clang++ -std=c++17 -O2 -ffp-contract=off -Irelax/disulfide_test -Irelax relax/relax_disulfide_test.cpp relax/lbfgs/lbfgs.cpp -o "$b/test"
// "$b/base" --ordinary > "$b/base.pdb"
// "$b/test" "$b/base.pdb"      # omit the argument to just run the regressions
#include <pipeline.h>  // select the snapshot via -I, even when compiling this file in place
#include <fstream>
#include <iostream>
#include <iterator>

using namespace omm_relax;
using Chain = std::vector<Residue>;
using Pairs = std::vector<std::pair<int, int>>;

static void require(bool ok, const std::string& message) {
    if (!ok) fail(message);
}

// Synthetic heavy atoms in Angstroms. Distinct CA values expose any shift in B-factors.
struct Site { std::string name; double x, y, z; };
static Residue residue(char chain, int number, const char* name, std::initializer_list<Site> sites) {
    const int id = 10 * (chain - 'A') + number;
    Residue r{name, std::string(1, chain), std::to_string(id) + " ", {}};
    for (const auto& s : sites)
        r.atoms.push_back({s.name, s.name.substr(0, 1), {s.x / 10, s.y / 10, s.z / 10}, s.name == "CA" ? 50. + id : 7.25});
    return r;
}

static Chain cysGly(char id, double x, double y = 0, double z = 0) {
    Chain ch{
        residue(id, 1, "CYS", {{"N", -.924, 3.426, -2.073}, {"CA", -.579, 2.021, -1.867}, {"C", -1.624, 1.103, -2.490},
                               {"O", -2.824, 1.369, -2.414}, {"CB", -.429, 1.718, -.374}, {"SG", 0, 0, 0}}),
        residue(id, 2, "GLY", {{"N", -1.170, .018, -3.109}, {"CA", -2.074, -.949, -3.725},
                               {"C", -2.092, -2.261, -2.948}, {"O", -1.054, -2.732, -2.483}})
    };
    // Rotate the backbones apart and place SG at the requested PDB coordinate.
    for (auto& r : ch) for (auto& a : r.atoms) {
        if (id == 'B' || id == 'D') { a.x[0] *= -1; std::swap(a.x[1], a.x[2]); }
        if (id == 'C' || id == 'D') { a.x[1] *= -1; a.x[2] *= -1; }
        a.x[0] += x / 10; a.x[1] += y / 10; a.x[2] += z / 10;
    }
    return ch;
}

static Chain peptide() {
    return {
        residue('A', 1, "GLY", {{"N", -.525, 1.363, 0}, {"CA", 0, 0, 0}, {"C", 1.525, 0, 0}, {"O", 2.155, .810, -.680}}),
        residue('A', 2, "PRO", {{"N", 2.125, -.919, .771}, {"CA", 3.579, -1.032, .838}, {"C", 4.162, -1.456, -.507},
                                {"O", 3.598, -2.303, -1.199}, {"CB", 3.820, -2.107, 1.900}, {"CG", 2.403, -2.329, 2.280},
                                {"CD", 1.299, -1.340, 1.915}}),
        residue('A', 3, "ALA", {{"N", 5.293, -.865, -.878}, {"CA", 5.959, -1.202, -2.133}, {"C", 7.261, -1.956, -1.881},
                                {"O", 8.008, -1.632, -.958}, {"CB", 6.228, .061, -2.953}}),
        residue('A', 4, "SER", {{"N", 7.534, -2.963, -2.704}, {"CA", 8.760, -3.746, -2.578}, {"C", 9.711, -3.470, -3.737},
                                {"O", 9.285, -3.338, -4.885}, {"CB", 8.436, -5.240, -2.502}, {"OG", 9.622, -6.012, -2.379}}),
        residue('A', 5, "HIS", {{"N", 11.003, -3.383, -3.439}, {"CA", 12.013, -3.143, -4.465}, {"C", 12.873, -4.382, -4.692},
                                {"O", 13.239, -5.078, -3.745}, {"CB", 12.893, -1.951, -4.084}, {"CG", 13.953, -1.654, -5.102},
                                {"ND1", 13.826, -.817, -6.171}, {"CE1", 15.007, -.820, -6.852}, {"NE2", 15.865, -1.659, -6.204},
                                {"CD2", 15.213, -2.175, -5.123}}),
        residue('A', 6, "GLY", {{"N", 13.197, -4.659, -5.951}, {"CA", 14.034, -5.806, -6.294},
                                {"C", 15.409, -5.360, -6.781}, {"O", 15.529, -4.380, -7.517}})
    };
}

static Pairs bridges(const System& s) {
    std::vector<int> sg(s.n, -1);
    int count = 0;
    for (int i = 0; i < s.n; i++) if (s.names[i] == "SG") sg[i] = count++;
    Pairs pairs;
    for (const auto& b : s.bonds) if (sg[b.i] >= 0 && sg[b.j] >= 0) pairs.emplace_back(sg[b.i], sg[b.j]);
    return pairs;
}

static constexpr unsigned seed = 7;
static Structure checkClean(const Structure& input, const Pairs& pairs, int removed = 0) {
    CleanInfo info;
    const Structure clean = cleanProtein(input, seed, info);
    const System s = buildSystem(clean), back = buildSystem(readPdb(writePdb(clean)));
    require(info.removedChains == removed && clean.chains.size() + removed == input.chains.size(), "removed chains");
    require(info.oxt == (int)clean.chains.size(), "OXT count");
    require(info.disulfides == (int)pairs.size() && bridges(s) == pairs && bridges(back) == pairs, "SG-SG bonds");
    require(s.variant == back.variant && s.names == back.names && s.resOf == back.resOf, "PDB round trip");
    int index = 0, hydrogens = 0;
    for (const auto& ch : clean.chains) for (const auto& r : ch) {
        if (r.name == "CYS") {
            const bool bonded = !pairs.empty();  // these fixtures pair all sulfurs or none
            require((r.find("HG") < 0) == bonded && s.variant.at(index) == (bonded ? "CYX" : "CYS"), "CYS protonation");
        }
        for (const auto& a : r.atoms) hydrogens += a.element == "H";
        index++;
    }
    require(info.hydrogens == hydrogens, "hydrogens on removed chains");
    return clean;
}

static Structure checkRelax(const Structure& input) {
    RelaxOptions opt;
    opt.seed = seed; opt.maxOuter = 1; opt.maxIterations = 20;
    const auto result = relaxProtein(input, opt);
    require(result.passes == 1 && result.evaluations > 0 && std::isfinite(result.einit) &&
            std::isfinite(result.efinal) && std::isfinite(result.rmsd), "relaxation");
    size_t kept = 0;
    for (const auto& ch : input.chains) if (ch.size() > 1) {
        const auto& out = result.relaxed.chains.at(kept++);
        require(out.size() == ch.size(), "residue count");
        for (size_t i = 0; i < ch.size(); i++) {
            require(out[i].chain == ch[i].chain && out[i].id == ch[i].id, "residue order");
            const double b = ch[i].atoms.at(ch[i].find("CA")).bfactor;
            for (const auto& a : out[i].atoms) {
                require(a.bfactor == b, "surviving CA B-factor");
                for (double v : a.x) require(std::isfinite(v), "relaxed coordinates");
            }
        }
    }
    require(kept == result.relaxed.chains.size(), "relaxed chain count");
    return result.relaxed;
}

// Always exercise readPdb's Angstrom -> nm conversion, including the translated 3.000 A case.
static Structure input(std::initializer_list<Chain> chains) { return readPdb(writePdb(Structure{chains})); }

static void grid() {
    struct Case { double x1, x2, y2, z2; bool bonded; };
    for (const auto& c : std::initializer_list<Case>{
             {1.020, 4.019, 0, 0, true}, {0, 3.000, 0, 0, false}, {1.020, 4.020, 0, 0, false},
             {1.020, 4.021, 0, 0, false}, {0, 1.800, 2.400, 0, false}, {1.020, 2.820, 2.400, 0, false},
             {1.020, 2.819, 2.400, 0, true}, {1.020, 2.821, 2.400, 0, false}, {0, 1, -2, 2, false}}) {
        checkClean(input({cysGly('A', c.x1), cysGly('B', c.x2, c.y2, c.z2)}), c.bonded ? Pairs{{0, 1}} : Pairs{});
    }
    // Off-grid nm coordinates distinguish rounding each endpoint from rounding their difference.
    auto paired = [](double x, double y) {
        const double sg[2][3] = {{x, 0, 0}, {y, 0, 0}};
        return !disulfidePairs(2, [&](int i) { return sg[i]; }).empty();
    };
    require(!paired(.10204, .40196) && paired(.10196, .40194), "round SG endpoints separately");
    require(!paired(0, INFINITY) && !paired(0, NAN), "non-finite SG separation");
}

static void singletons() {
    const auto a = cysGly('A', 0), b = cysGly('B', 2.038);
    const auto alone = input({a});
    const auto clean = checkClean(alone, {}), relaxed = checkRelax(alone);
    require(relaxed.chains.at(0).at(0).find("HG") >= 0, "free CYS lost HG during relaxation");
    for (double distance : {2.038, 2.999, 4.500}) {
        const Chain singleton{cysGly('B', distance).front()};
        const auto s = input({a, singleton});
        require(writePdb(checkClean(s, {}, 1)) == writePdb(clean), "singleton changed cleaning");
        require(writePdb(checkRelax(s)) == writePdb(relaxed), "singleton changed relaxation");
    }
    // A leading singleton competes for A and tests B-factor mapping after a chain index shift.
    const auto trio = input({{cysGly('C', -2.038).front()}, a, b});
    checkClean(trio, {{0, 1}}, 1);
    checkRelax(trio);
    const auto none = input({{a.front()}, {b.front()}});
    require(checkClean(none, {}, 2).chains.empty(), "all singletons");
    const auto empty = relaxProtein(none, RelaxOptions{});
    require(empty.relaxed.chains.empty() && empty.passes == 0 && empty.rmsd == 0, "empty relaxation");
    std::string summary;
    bool refusedEmpty = false;
    try { (void)relaxToPdbText(writePdb(none), 1, 1, 0, summary); } catch (const std::runtime_error&) { refusedEmpty = true; }
    require(refusedEmpty, "relaxToPdbText must refuse all-singleton structures");
}

static std::string ordinary() {
    std::string pdb;
    auto run = [&](const Structure& s, const Pairs& pairs) {
        pdb += writePdb(checkClean(s, pairs));
        pdb += writePdb(checkRelax(s));
    };
    run(input({cysGly('A', 0), cysGly('B', 2.038)}), {{0, 1}});
    run(input({cysGly('A', 0), cysGly('B', 4.500)}), {});
    // C is closer to B than A. D is closer to C, which is already taken.
    run(input({cysGly('A', 0), cysGly('B', 4.500), cysGly('C', 2.462), cysGly('D', 1.400, -1.480)}), {{1, 2}, {0, 3}});
    run(input({peptide()}), {});
    return pdb;
}

int main(int argc, char** argv) {
    require(argc <= 2, "usage: relax_disulfide_test [--ordinary | reference.pdb]");
    const std::string pdb = ordinary();
    if (argc == 2 && std::string(argv[1]) == "--ordinary") { std::cout << pdb; return 0; }
    if (argc == 2) {
        std::ifstream file(argv[1], std::ios::binary);
        require(file.good(), "cannot open reference PDBs");
        require(pdb == std::string(std::istreambuf_iterator<char>(file), {}), "ordinary PDB bytes differ from reference");
        std::cout << "4 clean + 4 relaxed PDBs identical (" << pdb.size() << " bytes)\n";
    }
    grid();
    singletons();
    std::cout << "Disulfide grid, greedy pairing and single-residue chain regressions passed\n";
}
