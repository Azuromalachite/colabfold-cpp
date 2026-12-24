// Build and run from the repository root:
//   c++ -std=c++17 -O2 -fsanitize=address,undefined featurise/folding_output_publish_ligand_overlap_test.cpp -o /tmp/folding_output_publish_ligand_overlap_test
//   /tmp/folding_output_publish_ligand_overlap_test
#include "folding_output.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what); std::exit(1); }
}

int main() {
    using namespace lf::input;

    // 1. Multi-residue ligand chain L with preserved authored auth_seq_id 2 and 3 overlapping
    //    native 1..2 positions in bondedAtomPairs (no residueNumbering entry for L).
    //    Previously raw declared.find(edge(a, b)) matched authored (L, 2) against native 2 (doub)
    //    instead of native 1 (sing).
    {
        const lf::Json job = json(R"({
            "name": "bond_overlap",
            "dialect": "alphafold3",
            "version": 4,
            "modelSeeds": [0],
            "sequences": [
                {"protein": {"id": "A", "sequence": "A"}},
                {"ligand": {"id": "L", "ccdCodes": ["ZN", "ZN"]}}
            ],
            "bondedAtomPairs": [
                [["A", 1, "CA"], ["L", 1, "ZN"]],
                [["A", 1, "CA"], ["L", 2, "ZN"]]
            ],
            "bondedAtomTypes": ["covale", "covale"],
            "bondedAtomOrders": ["sing", "doub"]
        })");
        Block predicted = cif(
            "data_pred\n"
            "loop_\n"
            "_atom_site.group_PDB\n"
            "_atom_site.id\n"
            "_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n"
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
            "_atom_site.auth_asym_id\n"
            "_atom_site.pdbx_PDB_model_num\n"
            "ATOM 1 N N ALA A 1 1 ? 0.0 0.0 0.0 1.0 90.0 1 A 1\n"
            "ATOM 2 C CA ALA A 1 1 ? 1.4 0.0 0.0 1.0 90.0 1 A 1\n"
            "HETATM 3 ZN ZN ZN L 2 . ? 5.0 0.0 0.0 1.0 80.0 2 L 1\n"
            "HETATM 4 ZN ZN ZN L 2 . ? 8.0 0.0 0.0 1.0 80.0 3 L 1\n"
            "#\n"
            "loop_\n"
            "_struct_conn.id\n"
            "_struct_conn.conn_type_id\n"
            "_struct_conn.ptnr1_label_asym_id\n"
            "_struct_conn.ptnr1_label_seq_id\n"
            "_struct_conn.ptnr1_auth_seq_id\n"
            "_struct_conn.ptnr1_label_atom_id\n"
            "_struct_conn.ptnr2_label_asym_id\n"
            "_struct_conn.ptnr2_label_seq_id\n"
            "_struct_conn.ptnr2_auth_seq_id\n"
            "_struct_conn.ptnr2_label_atom_id\n"
            "_struct_conn.pdbx_value_order\n"
            "1 covale A 1 1 CA L . 2 ZN ?\n"
            "2 covale A 1 1 CA L . 3 ZN ?\n"
            "#\n");
        publishCif(predicted, job, {{"A", "A"}, {"L", "L"}});
        const auto& orders = predicted.at("struct_conn").at("pdbx_value_order");
        check(orders.size() == 2, "two struct_conn rows retained");
        check(orders[0] == "sing", "authored (L,2) resolves to native 1 (sing), not native 2 (doub)");
        check(orders[1] == "doub", "authored (L,3) resolves to native 2 (doub)");
    }

    // 2. Control: when residueNumbering explicitly maps ligand chain L, authored IDs still match.
    {
        const lf::Json job = json(R"({
            "name": "explicit_numbering",
            "dialect": "alphafold3",
            "version": 4,
            "modelSeeds": [0],
            "sequences": [
                {"protein": {"id": "A", "sequence": "A"}},
                {"ligand": {"id": "L", "ccdCodes": ["ZN", "ZN"]}}
            ],
            "residueNumbering": {"A": [1], "L": [2, 3]},
            "bondedAtomPairs": [
                [["A", 1, "CA"], ["L", 1, "ZN"]],
                [["A", 1, "CA"], ["L", 2, "ZN"]]
            ],
            "bondedAtomTypes": ["covale", "covale"],
            "bondedAtomOrders": ["sing", "doub"]
        })");
        Block predicted = cif(
            "data_pred\n"
            "loop_\n"
            "_atom_site.group_PDB\n"
            "_atom_site.id\n"
            "_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n"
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
            "_atom_site.auth_asym_id\n"
            "_atom_site.pdbx_PDB_model_num\n"
            "ATOM 1 N N ALA A 1 1 ? 0.0 0.0 0.0 1.0 90.0 1 A 1\n"
            "ATOM 2 C CA ALA A 1 1 ? 1.4 0.0 0.0 1.0 90.0 1 A 1\n"
            "HETATM 3 ZN ZN ZN L 2 . ? 5.0 0.0 0.0 1.0 80.0 2 L 1\n"
            "HETATM 4 ZN ZN ZN L 2 . ? 8.0 0.0 0.0 1.0 80.0 3 L 1\n"
            "#\n"
            "loop_\n"
            "_struct_conn.id\n"
            "_struct_conn.conn_type_id\n"
            "_struct_conn.ptnr1_label_asym_id\n"
            "_struct_conn.ptnr1_label_seq_id\n"
            "_struct_conn.ptnr1_auth_seq_id\n"
            "_struct_conn.ptnr1_label_atom_id\n"
            "_struct_conn.ptnr2_label_asym_id\n"
            "_struct_conn.ptnr2_label_seq_id\n"
            "_struct_conn.ptnr2_auth_seq_id\n"
            "_struct_conn.ptnr2_label_atom_id\n"
            "_struct_conn.pdbx_value_order\n"
            "1 covale A 1 1 CA L . 2 ZN ?\n"
            "2 covale A 1 1 CA L . 3 ZN ?\n"
            "#\n");
        publishCif(predicted, job, {{"A", "A"}, {"L", "L"}});
        const auto& orders = predicted.at("struct_conn").at("pdbx_value_order");
        check(orders.size() == 2 && orders[0] == "sing" && orders[1] == "doub",
              "explicit residueNumbering preserves authored matching");
    }

    std::printf("PASS: publishCif resolves overlapping multi-residue ligand auth_seq_id cleanly\n");
    return 0;
}
