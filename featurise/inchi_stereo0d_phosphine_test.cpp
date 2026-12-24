// Build and run from the repository root:
//   c++ -std=c++17 -O2 -fsanitize=address,undefined featurise/inchi_stereo0d_phosphine_test.cpp -o /tmp/inchi_stereo0d_phosphine_test
//   /tmp/inchi_stereo0d_phosphine_test
#include "inchi_order.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what); std::exit(1); }
}

int main() {
    using namespace lf::chem::inchi;

    // 1. Chiral secondary phosphine & arsine: 2 heavy neighbors + 1 bracket H (total=3, nb.size()=2).
    //    Previously stereo0DOf emitted a 2-element neighbor list and ingestStereo0D read nb[2..3] OOB.
    for (const char* smiles : {"C[P@H]CC", "C[P@@H]CC", "C[As@H]CC"}) {
        const InchiLayers layers = inchiLayers(smiles);
        check(layers.components.size() == 1, "one component for secondary phosphine/arsine");
        const RoundTrip rt = inchiRoundTrip(smiles);
        check(rt.atoms.size() == 4, "four heavy atoms restored");
        check(rt.bioemu2.names.size() == 4, "four BioEmu2 heavy-atom names");
    }

    // 2. Direct ingestStereo0D guard against malformed short neighbor list or invalid central index.
    {
        Comp comp;
        CompAtom c0; c0.z = 6; c0.neighbors = {1, 2}; c0.bondTypes = {1, 1}; c0.numH = 2; c0.hTotal = 2; c0.chemBondsValence = 2;
        CompAtom c1; c1.z = 6; c1.neighbors = {0}; c1.bondTypes = {1}; c1.numH = 3; c1.hTotal = 3; c1.chemBondsValence = 1;
        CompAtom c2; c2.z = 8; c2.neighbors = {0}; c2.bondTypes = {1}; c2.numH = 1; c2.hTotal = 1; c2.chemBondsValence = 1;
        comp.atoms = {c0, c1, c2};
        Stereo0D badT; badT.type = 't'; badT.central = 0; badT.neighbor = {1, 2}; badT.parity = "even";
        Stereo0D badCentral; badCentral.type = 't'; badCentral.central = 99; badCentral.neighbor = {0, 1, 2, 0}; badCentral.parity = "even";
        Stereo0D badB; badB.type = 'b'; badB.central = 0; badB.neighbor = {0, 1}; badB.parity = "odd";
        comp.stereo0D = {badT, badCentral, badB};
        const Numbering num = canonicalNumbering(comp);
        check(num.rank.size() == 3, "malformed stereo0D entries safely ignored without OOB");
    }

    // 3. Control: ordinary chiral carbon tetrahedral center still preserves stereo layer.
    {
        const InchiLayers ala = inchiLayers("C[C@H](N)C(=O)O");
        check(ala.components.size() == 1, "alanine single component");
        check(ala.components[0].stereoCentres.size() == 1, "alanine chiral center preserved");
    }

    std::printf("PASS: inchi stereo0D secondary phosphine/arsine and short-neighbor guards work cleanly\n");
    return 0;
}
