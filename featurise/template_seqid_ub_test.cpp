// Build and run from the repository root:
//   c++ -std=c++17 -O2 -fsanitize=address,undefined featurise/template_seqid_ub_test.cpp -o /tmp/template_seqid_ub_test
//   /tmp/template_seqid_ub_test
#include "templates.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what); std::exit(1); }
}

int main() {
    using namespace lf;

    // 1. _entity_poly_seq.num with non-numeric '?' or out-of-int-range '3000000000':
    //    previously `(int)jsParseInt(row[cn])` triggered float-to-int UB and injected bogus INT_MIN residues.
    {
        const std::string cif =
            "data_t1\n"
            "loop_\n"
            "_entity_poly_seq.entity_id\n"
            "_entity_poly_seq.num\n"
            "_entity_poly_seq.mon_id\n"
            "1 ? TRP\n"
            "1 3000000000 TYR\n"
            "1 0 PHE\n"
            "1 1 ALA\n"
            "1 2 GLY\n"
            "#\n"
            "loop_\n"
            "_atom_site.group_PDB\n"
            "_atom_site.label_atom_id\n"
            "_atom_site.label_comp_id\n"
            "_atom_site.label_asym_id\n"
            "_atom_site.label_entity_id\n"
            "_atom_site.label_seq_id\n"
            "_atom_site.Cartn_x\n"
            "_atom_site.Cartn_y\n"
            "_atom_site.Cartn_z\n"
            "ATOM N  ALA A 1 1 0.0 0.0 0.0\n"
            "ATOM CA ALA A 1 1 1.4 0.0 0.0\n"
            "ATOM C  ALA A 1 1 2.0 1.4 0.0\n"
            "ATOM N  GLY A 1 2 3.3 1.5 0.0\n"
            "ATOM CA GLY A 1 2 4.0 2.8 0.0\n"
            "ATOM C  GLY A 1 2 5.4 2.7 0.0\n"
            "#\n";
        TemplatePolicy pol;
        pol.seqres = true;
        pol.boltzOffsets = true;
        const TemplateStructure s = residuesFromCif(cif, nullptr, pol);
        check(s.sequence == "AG", "invalid _entity_poly_seq.num rows skipped without UB or bogus residues");
        check(s.fullSequence.size() == 2 && s.fullSequence[0] == "ALA" && s.fullSequence[1] == "GLY",
              "fullSequence contains only valid positive int32 positions");
    }

    // 2. _atom_site.label_seq_id out of [1, INT_MAX] ('3000000000' and '-2147483648'):
    //    previously triggered float-to-int UB in residuesFromCif and signed underflow in buildTemplate.
    {
        const std::string cif =
            "data_t2\n"
            "loop_\n"
            "_entity_poly_seq.entity_id\n"
            "_entity_poly_seq.num\n"
            "_entity_poly_seq.mon_id\n"
            "1 1 ALA\n"
            "#\n"
            "loop_\n"
            "_atom_site.group_PDB\n"
            "_atom_site.label_atom_id\n"
            "_atom_site.label_comp_id\n"
            "_atom_site.label_asym_id\n"
            "_atom_site.label_entity_id\n"
            "_atom_site.label_seq_id\n"
            "_atom_site.Cartn_x\n"
            "_atom_site.Cartn_y\n"
            "_atom_site.Cartn_z\n"
            "ATOM N  ALA A 1 3000000000  0.0 0.0 0.0\n"
            "ATOM CA ALA A 1 3000000000  1.4 0.0 0.0\n"
            "ATOM C  ALA A 1 3000000000  2.0 1.4 0.0\n"
            "ATOM N  GLY A 1 -2147483648 3.3 1.5 0.0\n"
            "ATOM CA GLY A 1 -2147483648 4.0 2.8 0.0\n"
            "ATOM C  GLY A 1 -2147483648 5.4 2.7 0.0\n"
            "#\n";
        const TemplateStructure s = residuesFromCif(cif, nullptr, {});
        check(s.residues.size() == 2, "atoms with out-of-range label_seq_id parsed as unlabelled without UB");
        check(!s.residues[0].hasLabel && !s.residues[1].hasLabel, "out-of-range label_seq_id not treated as labelled");
        BuildOptions bo;
        bo.text = cif;
        bo.query = "AG";
        bo.tokens = 2;
        const std::vector<std::pair<int, int>> mapping = {{0, 0}, {1, 1}};
        bo.mapping = &mapping;
        const Built b = buildTemplate(bo);
        check(b.residues == 2, "unlabelled fallback mapping works cleanly without signed underflow");
    }

    // 3. a file that lists no sequence may number its chain from 0 or below: AlphaFold 3 counts the residues present, so
    //    templateIndices 0, 1, 2 are the residues numbered -1, 0, 1.
    {
        const std::string cif =
            "data_t3\n"
            "loop_\n"
            "_atom_site.group_PDB\n"
            "_atom_site.label_atom_id\n"
            "_atom_site.label_comp_id\n"
            "_atom_site.label_asym_id\n"
            "_atom_site.label_entity_id\n"
            "_atom_site.label_seq_id\n"
            "_atom_site.Cartn_x\n"
            "_atom_site.Cartn_y\n"
            "_atom_site.Cartn_z\n"
            "ATOM CA ALA A 1 -1 1.0 0.0 0.0\n"
            "ATOM CA GLY A 1 0  2.0 0.0 0.0\n"
            "ATOM CA SER A 1 1  3.0 0.0 0.0\n"
            "#\n";
        const TemplateStructure s = residuesFromCif(cif, nullptr, {});
        check(s.sequence == "AGS" && s.counted == 3, "residues numbered from -1 are counted from the first");
        BuildOptions bo;
        bo.text = cif;
        bo.query = "AGS";
        bo.tokens = 3;
        const std::vector<std::pair<int, int>> mapping = {{0, 0}, {1, 1}, {2, 2}};
        bo.mapping = &mapping;
        const Built b = buildTemplate(bo);
        check(b.residues == 3 && b.slot.aatype[0] == 0 && b.slot.aatype[1] == 7 && b.slot.aatype[2] == 15,
              "indices 0..2 read the residues numbered -1..1");
    }

    std::printf("PASS: templates.h non-finite and out-of-range sequence IDs handled without UB\n");
    return 0;
}
