// The InChI library's structure normalisation without the InChI library: LocalFold's shared/chem/inchi-norm.js, line
// for line - ExtractOneStructure's input conversion, PreprocessOneStructure (fix_odd_things, remove_ion_pairs, salt and
// metal disconnection, the component split) and, per component, Create_INChI's tautomeric pass (remove_terminal_HDT,
// the balanced network search of mark_alt_bonds_and_taut_groups with its (de)protonation behind the /p layer, the
// moveable charges, the mobile-H and salt groups, the radical search, CountTautomerGroups). InChI 1.07.3 as RDKit
// 2026.03.6 bundles it (IUPAC/InChI Trust, MIT). The InChI library and RDKit are oracles of the JavaScript, never
// dependencies; this file is held to the JavaScript byte for byte over the same inputs, refusals included.
//
// Conventions, so that it reads against the JavaScript: every JS function is a static member of norm_detail::N under
// its own name (so they may call each other in any order, as JS functions do), a JS object a struct, a nullable JS
// object argument a pointer, a JS `{ v }` box an int&, a JS array a std::vector (grown where the JS stores past its
// end), a JS number an int, and `throw new Error(m)` is `throw std::runtime_error(m)` with the same words.
// The public interface is at the end (inchiNormalize, inchiNormalizeInp, inchiReInchify, inchiReInchifyComponent).
// inchi_fixmobh.h builds the restoration's two seams (inchi_restore.h's RestoreHooks) on top of it.
#pragma once
// ===== common: includes, constants, the element table, every struct the JS builds as an object
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "inchi_elements.h"

namespace lf::chem::inchi {
namespace norm_detail {

constexpr int ATBIT(int k) { return 1 << k; }

constexpr int MAXVAL = 20;
constexpr int NUM_H_ISOTOPES = 3;
constexpr int ATW_H = 1;
constexpr int MIN_ATOM_CHARGE = -2;
constexpr int MAX_ATOM_CHARGE = 2;
constexpr int NEUTRAL_STATE = 2;
constexpr int MAX_NUM_VALENCES = 5;
constexpr int ISOTOPIC_SHIFT_FLAG = 10000;
constexpr int ISOTOPIC_SHIFT_MAX = 100;
constexpr int ERR_ELEM = 255;
constexpr int RADICAL_SINGLET = 1;
constexpr int RADICAL_DOUBLET = 2;
constexpr int RADICAL_TRIPLET = 3;
constexpr int EL_NUMBER_H = 1;
constexpr int EL_NUMBER_B = 5;
constexpr int EL_NUMBER_C = 6;
constexpr int EL_NUMBER_N = 7;
constexpr int EL_NUMBER_O = 8;
constexpr int EL_NUMBER_F = 9;
constexpr int EL_NUMBER_SI = 14;
constexpr int EL_NUMBER_P = 15;
constexpr int EL_NUMBER_S = 16;
constexpr int EL_NUMBER_CL = 17;
constexpr int EL_NUMBER_GE = 32;
constexpr int EL_NUMBER_AS = 33;
constexpr int EL_NUMBER_SE = 34;
constexpr int EL_NUMBER_BR = 35;
constexpr int EL_NUMBER_SB = 51;
constexpr int EL_NUMBER_TE = 52;
constexpr int EL_NUMBER_I = 53;
constexpr int EL_NUMBER_PO = 84;
constexpr int EL_NUMBER_AT = 85;
constexpr int BOND_TYPE_SINGLE = 1;
constexpr int BOND_TYPE_DOUBLE = 2;
constexpr int BOND_TYPE_TRIPLE = 3;
constexpr int BOND_TYPE_ALTERN = 4;
constexpr int BOND_SINGLE = 1;
constexpr int BOND_DOUBLE = 2;
constexpr int BOND_TRIPLE = 3;
constexpr int BOND_ALTERN = 4;
constexpr int BOND_ALT_123 = 5;
constexpr int BOND_ALT_13 = 6;
constexpr int BOND_ALT_23 = 7;
constexpr int BOND_TAUTOM = 8;
constexpr int BOND_ALT12NS = 9;
constexpr int BOND_TYPE_MASK = 0x0f;
constexpr int BOND_MARK_ALL = 0xf0;
constexpr int BOND_MARK_ALT12 = 0x10;
constexpr int BOND_MARK_ALT123 = 0x20;
constexpr int BOND_MARK_ALT13 = 0x30;
constexpr int BOND_MARK_ALT23 = 0x40;
constexpr int BOND_MARK_ALT12NS = 0x50;
constexpr int BOND_MARK_MASK = 0x70;
constexpr int IS_METAL = 3;
constexpr int TG_FLAG_TEST_TAUT__ATOMS = 0x00000001;
constexpr int TG_FLAG_DISCONNECT_SALTS = 0x00000002;
constexpr int TG_FLAG_TEST_TAUT__SALTS = 0x00000004;
constexpr int TG_FLAG_MOVE_POS_CHARGES = 0x00000008;
constexpr int TG_FLAG_TEST_TAUT2_SALTS = 0x00000010;
constexpr int TG_FLAG_ALLOW_NO_NEGTV_O = 0x00000020;
constexpr int TG_FLAG_MERGE_TAUT_SALTS = 0x00000040;
constexpr int TG_FLAG_DISCONNECT_COORD = 0x00000080;
constexpr int TG_FLAG_RECONNECT_COORD = 0x00000100;
constexpr int TG_FLAG_CHECK_VALENCE_COORD = 0x00000200;
constexpr int TG_FLAG_VARIABLE_PROTONS = 0x00000800;
constexpr int TG_FLAG_HARD_ADD_REM_PROTONS = 0x00001000;
constexpr int TG_FLAG_KETO_ENOL_TAUT = 0x00080000;
constexpr int TG_FLAG_1_5_TAUT = 0x00100000;
constexpr int TG_FLAG_FIX_TERM_H_CHRG_BUG = 0x00400000;
constexpr int TG_FLAG_PT_22_00 = 0x00800000;
constexpr int TG_FLAG_PT_16_00 = 0x01000000;
constexpr int TG_FLAG_PT_06_00 = 0x02000000;
constexpr int TG_FLAG_PT_39_00 = 0x04000000;
constexpr int TG_FLAG_PT_13_00 = 0x08000000;
constexpr int TG_FLAG_PT_18_00 = 0x10000000;
constexpr int TG_FLAG_MOVE_HPLUS2NEUTR_DONE = 0x00000001;
constexpr int TG_FLAG_TEST_TAUT__ATOMS_DONE = 0x00000002;
constexpr int TG_FLAG_DISCONNECT_SALTS_DONE = 0x00000004;
constexpr int TG_FLAG_TEST_TAUT__SALTS_DONE = 0x00000008;
constexpr int TG_FLAG_MOVE_POS_CHARGES_DONE = 0x00000010;
constexpr int TG_FLAG_TEST_TAUT2_SALTS_DONE = 0x00000020;
constexpr int TG_FLAG_MERGE_TAUT_SALTS_DONE = 0x00000080;
constexpr int TG_FLAG_DISCONNECT_COORD_DONE = 0x00000100;
constexpr int TG_FLAG_FIX_ODD_THINGS_DONE = 0x00000800;
constexpr int TG_FLAG_TEST_TAUT3_SALTS_DONE = 0x00001000;
constexpr int TG_FLAG_FOUND_ISOTOPIC_H_DONE = 0x00004000;
constexpr int TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE = 0x00008000;
constexpr int STD_TAUT_FLAGS = 0x65b8df;
constexpr int nElDataLen = 126;
constexpr int EN_ODD[] = {EL_NUMBER_N, EL_NUMBER_P, EL_NUMBER_AS, EL_NUMBER_SB, EL_NUMBER_O, EL_NUMBER_S, EL_NUMBER_SE, EL_NUMBER_TE};
constexpr int FIRST_NEIGHB2 = 4;
constexpr int FIRST_CENTER2 = 5;
constexpr int EL_HETERO_LIGAND[] = {EL_NUMBER_F, EL_NUMBER_CL, EL_NUMBER_BR, EL_NUMBER_I, EL_NUMBER_AT,
  EL_NUMBER_N, EL_NUMBER_P, EL_NUMBER_AS, EL_NUMBER_O, EL_NUMBER_S, EL_NUMBER_SE, EL_NUMBER_TE, EL_NUMBER_B};
constexpr int NUM_HALOGENS_LIGAND = 5;
constexpr int BN_MAX_ALTP = 16;
constexpr int BNS_EDGE_FORBIDDEN_MASK = 1;
constexpr int BNS_EDGE_FORBIDDEN_TEMP = 2;
constexpr int BNS_EDGE_FORBIDDEN_TEST = 4;
constexpr int BNS_VERT_TYPE_ATOM = 0x0001;
constexpr int BNS_VERT_TYPE_ENDPOINT = 0x0002;
constexpr int BNS_VERT_TYPE_TGROUP = 0x0004;
constexpr int BNS_VERT_TYPE_C_POINT = 0x0008;
constexpr int BNS_VERT_TYPE_C_GROUP = 0x0010;
constexpr int BNS_VERT_TYPE_SUPER_TGROUP = 0x0020;
constexpr int BNS_VERT_TYPE_TEMP = 0x0040;
constexpr int BNS_VERT_TYPE__AUX = 0x0080;
constexpr int BNS_VERT_TYPE_C_NEGATIVE = 0x0100;
constexpr int BNS_VERT_TYPE_ACID = 0x0200;
constexpr int BNS_VERT_TYPE_CARBON_GR = 0x0400;
constexpr int BNS_VERT_TYPE_METAL_GR = 0x0800;
constexpr int BNS_VERT_TYPE_ANY_GROUP = BNS_VERT_TYPE_TGROUP | BNS_VERT_TYPE_C_GROUP | BNS_VERT_TYPE_SUPER_TGROUP;
constexpr int BNS_VT_C_POS = BNS_VERT_TYPE_C_GROUP;
constexpr int BNS_VT_C_NEG = BNS_VERT_TYPE_C_GROUP | BNS_VERT_TYPE_C_NEGATIVE;
constexpr int BNS_VT_C_POS_ALL = BNS_VERT_TYPE_SUPER_TGROUP | BNS_VERT_TYPE_C_GROUP;
constexpr int BNS_VT_C_NEG_ALL = BNS_VT_C_POS_ALL | BNS_VERT_TYPE_C_NEGATIVE;
constexpr int BNS_ADD_SUPER_TGROUP = 1;
constexpr int NUM_KINDS_OF_GROUPS = 2;
constexpr int BNS_ADD_ATOMS = 2;
constexpr int BNS_ADD_EDGES = 1;
constexpr int NO_VERTEX = -2;
constexpr int BLOSSOM_BASE = -1;
constexpr int Vertex_s = 0;
constexpr int Vertex_t = 1;
constexpr int MAX_BOND_EDGE_CAP = 2;
constexpr int AROM_BOND_EDGE_CAP = 1;
constexpr int MAX_TGROUP_EDGE_CAP = 2;
constexpr int EDGE_FLOW_ST_MASK = 0x3fff;
constexpr int EDGE_FLOW_ST_PATH = 0x4000;
constexpr int EDGE_FLOW_MASK = 0x3fff;
constexpr int EDGE_FLOW_PATH = 0x4000;
constexpr int BNS_EF_CHNG_FLOW = 1;
constexpr int BNS_EF_RSTR_FLOW = 2;
constexpr int BNS_EF_CHNG_RSTR = BNS_EF_CHNG_FLOW | BNS_EF_RSTR_FLOW;
constexpr int BNS_EF_CHNG_BONDS = 4;
constexpr int BNS_EF_ALTR_BONDS = 8;
constexpr int BNS_EF_UPD_RAD_ORI = 16;
constexpr int BNS_EF_SET_NOSTEREO = 32;
constexpr int BNS_EF_UPD_H_CHARGE = 64;
constexpr int BNS_EF_SAVE_ALL = BNS_EF_CHNG_FLOW | BNS_EF_CHNG_BONDS | BNS_EF_UPD_RAD_ORI;
constexpr int BNS_EF_ALTR_NS = BNS_EF_ALTR_BONDS | BNS_EF_SET_NOSTEREO;
constexpr int BNS_EF_RAD_SRCH = 128;
constexpr int BNS_ERR = -9999;
constexpr int BNS_WRONG_PARMS = BNS_ERR + 0;
constexpr int BNS_OUT_OF_RAM = BNS_ERR + 1;
constexpr int BNS_PROGRAM_ERR = BNS_ERR + 2;
constexpr int BNS_ALTPATH_OVFL = BNS_ERR + 3;
constexpr int BNS_BOND_ERR = BNS_ERR + 4;
constexpr int BNS_VERT_EDGE_OVFL = BNS_ERR + 6;
constexpr int BNS_SET_ALTP_ERR = BNS_ERR + 7;
constexpr int BNS_CPOINT_ERR = BNS_ERR + 8;
constexpr int BNS_CANT_SET_BOND = BNS_ERR + 9;
constexpr int BNS_CAP_FLOW_ERR = BNS_ERR + 10;
constexpr int BNS_RADICAL_ERR = BNS_ERR + 11;
constexpr int BNS_REINIT_ERR = BNS_ERR + 12;
constexpr int BNS_ALTBOND_ERR = BNS_ERR + 13;
constexpr int BNS_TIMEOUT = BNS_ERR + 14;
constexpr int BNS_MAX_ERR_VALUE = BNS_ERR + 19;
constexpr int TREE_NOT_IN_M = 0;
constexpr int TREE_IN_2 = 1;
constexpr int TREE_IN_2BLOSS = 2;
constexpr int TREE_IN_1 = 3;
constexpr int RAD_SRCH_NORM = 0;
constexpr int RAD_SRCH_FROM_FICT = 1;
constexpr int BNS_MAX_NUM_FLOW_CHANGES = 1 + 2 * MAXVAL;
constexpr int BT_ALTERN_BOND = 1;
constexpr int BT_OTHER_ALTERN_BOND = 2;
constexpr int BT_ALTERN_NS_BOND = 4;
constexpr int BT_TAUTOM_BOND = 8;
constexpr int BT_IGNORE_BOND = 0;
constexpr int BT_ALT_BOND_MASK = BT_ALTERN_BOND | BT_OTHER_ALTERN_BOND;
constexpr int T_NUM_NO_ISOTOPIC = 2;
constexpr int T_NUM_ISOTOPIC = NUM_H_ISOTOPES;
constexpr int TG_Num_dH = 0;
constexpr int TG_Num_dM = 1;
constexpr int TG_Num_aH = 2;
constexpr int TG_Num_aM = 3;
constexpr int TG_Num_dO = 4;
constexpr int TG_Num_aO = 5;
constexpr int TG_NUM_DA = 6;
constexpr int ATT_NONE = 0x0000;
constexpr int ATT_ACIDIC_CO = 0x0001;
constexpr int ATT_ACIDIC_S = 0x0002;
constexpr int ATT_OO = 0x0004;
constexpr int ATT_ZOO = 0x0008;
constexpr int ATT_NO = 0x0010;
constexpr int ATT_N_O = 0x0020;
constexpr int ATT_ATOM_N = 0x0040;
constexpr int ATT_ATOM_P = 0x0080;
constexpr int ATT_OTHER_NEG_O = 0x0100;
constexpr int ATT_OTHER_ZO = 0x0200;
constexpr int ATT_OH_MINUS = 0x0400;
constexpr int ATT_O_PLUS = 0x0800;
constexpr int ATT_PROTON = 0x1000;
constexpr int ATT_HalAnion = 0x2000;
constexpr int ATT_HalAcid = 0x4000;
constexpr int ATT_NP_MINUS_V23 = 0x8000;
constexpr int FLAG_PROTON_NPO_SIMPLE_REMOVED = 0x0001;
constexpr int FLAG_PROTON_NP_HARD_REMOVED = 0x0002;
constexpr int FLAG_PROTON_AC_SIMPLE_ADDED = 0x0004;
constexpr int FLAG_PROTON_AC_SIMPLE_REMOVED = 0x0008;
constexpr int FLAG_PROTON_AC_HARD_REMOVED = 0x0010;
constexpr int FLAG_PROTON_AC_HARD_ADDED = 0x0020;
constexpr int FLAG_PROTON_CHARGE_CANCEL = 0x0040;
constexpr int FLAG_PROTON_SINGLE_REMOVED = 0x0080;
constexpr int FLAG_NORM_CONSIDER_TAUT = 0xff;
constexpr int ALT_PATH_MODE_TAUTOM = 1;
constexpr int ALT_PATH_MODE_CHARGE = 2;
constexpr int ALT_PATH_MODE_4_SALT = 3;
constexpr int ALT_PATH_MODE_4_SALT2 = 4;
constexpr int ALT_PATH_MODE_REM2H_CHG = 5;
constexpr int ALT_PATH_MODE_ADD2H_CHG = 6;
constexpr int ALT_PATH_MODE_REM2H_TST = 7;
constexpr int ALT_PATH_MODE_ADD2H_TST = 8;
constexpr int ALT_PATH_MODE_REM_PROTON = 9;
constexpr int BNS_CHK_ALTP_NO_ALTPATH = 0;
constexpr int BNS_CHK_ALTP_SAME_TGROUP = 1;
constexpr int BNS_CHK_ALTP_SAME_VERTEX = 2;
constexpr int BNS_CHK_ALTP_SET_SUCCESS = 4;
constexpr int MAX_STACK_ARRAY_LEN = 127;
constexpr int MAX_NUM_RAD = 256;
constexpr int MAX_ALT_PATH_LEN = 8;
constexpr int ATTOT_NUM_NP_Plus = 0;
constexpr int ATTOT_NUM_NP_Proton = 1;
constexpr int ATTOT_NUM_NP_H = 2;
constexpr int ATTOT_NUM_N_Minus = 3;
constexpr int ATTOT_NUM_NP = 4;
constexpr int ATTOT_NUM_ON = 5;
constexpr int ATTOT_NUM_COH = 6;
constexpr int ATTOT_NUM_CSH = 7;
constexpr int ATTOT_NUM_ZOH = 8;
constexpr int ATTOT_NUM_OOH = 9;
constexpr int ATTOT_NUM_ZOOH = 10;
constexpr int ATTOT_NUM_NOH = 11;
constexpr int ATTOT_NUM_N_OH = 12;
constexpr int ATTOT_NUM_CO = 13;
constexpr int ATTOT_NUM_ZO = 14;
constexpr int ATTOT_NUM_NO = 15;
constexpr int ATTOT_NUM_N_O = 16;
constexpr int ATTOT_NUM_CO_Minus = 17;
constexpr int ATTOT_NUM_CS_Minus = 18;
constexpr int ATTOT_NUM_ZO_Minus = 19;
constexpr int ATTOT_NUM_OO_Minus = 20;
constexpr int ATTOT_NUM_ZOO_Minus = 21;
constexpr int ATTOT_NUM_NO_Minus = 22;
constexpr int ATTOT_NUM_N_O_Minus = 23;
constexpr int ATTOT_NUM_O_Minus = 24;
constexpr int ATTOT_NUM_OH_Plus = 25;
constexpr int ATTOT_NUM_O_Plus = 26;
constexpr int ATTOT_NUM_Proton = 27;
constexpr int ATTOT_NUM_HalAnion = 28;
constexpr int ATTOT_NUM_HalAcid = 29;
constexpr int ATTOT_NUM_Errors = 30;
constexpr int ATTOT_TOT_CHARGE = 31;
constexpr int ATTOT_NUM_CHARGES = 32;
constexpr int ATTOT_ARRAY_LEN = 33;
constexpr int ATBIT_NP_Plus = ATBIT(ATTOT_NUM_NP_Plus);
constexpr int ATBIT_NP_Proton = ATBIT(ATTOT_NUM_NP_Proton);
constexpr int ATBIT_NP_H = ATBIT(ATTOT_NUM_NP_H);
constexpr int ATBIT_N_Minus = ATBIT(ATTOT_NUM_N_Minus);
constexpr int ATBIT_NP = ATBIT(ATTOT_NUM_NP);
constexpr int ATBIT_ON = ATBIT(ATTOT_NUM_ON);
constexpr int ATBIT_COH = ATBIT(ATTOT_NUM_COH);
constexpr int ATBIT_CSH = ATBIT(ATTOT_NUM_CSH);
constexpr int ATBIT_ZOH = ATBIT(ATTOT_NUM_ZOH);
constexpr int ATBIT_OOH = ATBIT(ATTOT_NUM_OOH);
constexpr int ATBIT_ZOOH = ATBIT(ATTOT_NUM_ZOOH);
constexpr int ATBIT_NOH = ATBIT(ATTOT_NUM_NOH);
constexpr int ATBIT_N_OH = ATBIT(ATTOT_NUM_N_OH);
constexpr int ATBIT_CO = ATBIT(ATTOT_NUM_CO);
constexpr int ATBIT_ZO = ATBIT(ATTOT_NUM_ZO);
constexpr int ATBIT_NO = ATBIT(ATTOT_NUM_NO);
constexpr int ATBIT_N_O = ATBIT(ATTOT_NUM_N_O);
constexpr int ATBIT_CO_Minus = ATBIT(ATTOT_NUM_CO_Minus);
constexpr int ATBIT_CS_Minus = ATBIT(ATTOT_NUM_CS_Minus);
constexpr int ATBIT_ZO_Minus = ATBIT(ATTOT_NUM_ZO_Minus);
constexpr int ATBIT_OO_Minus = ATBIT(ATTOT_NUM_OO_Minus);
constexpr int ATBIT_ZOO_Minus = ATBIT(ATTOT_NUM_ZOO_Minus);
constexpr int ATBIT_NO_Minus = ATBIT(ATTOT_NUM_NO_Minus);
constexpr int ATBIT_N_O_Minus = ATBIT(ATTOT_NUM_N_O_Minus);
constexpr int ATBIT_O_Minus = ATBIT(ATTOT_NUM_O_Minus);
constexpr int ATBIT_OH_Plus = ATBIT(ATTOT_NUM_OH_Plus);
constexpr int ATBIT_O_Plus = ATBIT(ATTOT_NUM_O_Plus);
constexpr int ATBIT_Proton = ATBIT(ATTOT_NUM_Proton);
constexpr int ATBIT_HalAnion = ATBIT(ATTOT_NUM_HalAnion);
constexpr int ATBIT_HalAcid = ATBIT(ATTOT_NUM_HalAcid);
constexpr int ATBIT_Errors = ATBIT(ATTOT_NUM_Errors);
constexpr int PR_SIMPLE_MSK = ATBIT_NP_Proton | ATBIT_OH_Plus;
constexpr int PR_SIMPLE_TYP = ATT_ATOM_N | ATT_ATOM_P | ATT_O_PLUS;
constexpr int ATBIT_MSK_NP = ATBIT_NP_Plus | ATBIT_NP_Proton | ATBIT_NP_H | ATBIT_N_Minus | ATBIT_NP;
constexpr int KNOWN_ACIDIC_TYPE = ATT_ACIDIC_CO | ATT_ACIDIC_S | ATT_OO | ATT_ZOO | ATT_NO;
constexpr int ATBIT_MSK_OS = ATBIT_COH | ATBIT_CSH | ATBIT_ZOH | ATBIT_OOH | ATBIT_ZOOH | ATBIT_NOH | ATBIT_N_OH | ATBIT_CO | ATBIT_ZO | ATBIT_NO | ATBIT_N_O | ATBIT_CO_Minus | ATBIT_CS_Minus | ATBIT_ZO_Minus | ATBIT_OO_Minus | ATBIT_ZOO_Minus | ATBIT_NO_Minus | ATBIT_N_O_Minus;
constexpr int ATTYP_OS = ATT_ACIDIC_CO | ATT_ACIDIC_S | ATT_OO | ATT_ZOO | ATT_NO | ATT_OTHER_ZO;
constexpr int ATTYP_N = ATT_ATOM_N;
constexpr int AR_SIMPLE_MSK1 = ATBIT_COH | ATBIT_CSH | ATBIT_OOH | ATBIT_ZOOH | ATBIT_NOH | ATBIT_HalAcid;
constexpr int AR_SIMPLE_TYP1 = ATT_ACIDIC_CO | ATT_ACIDIC_S | ATT_OO | ATT_ZOO | ATT_NO | ATT_HalAcid;
constexpr int AA_SIMPLE_MSK1 = ATBIT_CO_Minus | ATBIT_CS_Minus | ATBIT_OO_Minus | ATBIT_ZOO_Minus | ATBIT_NO_Minus | ATBIT_O_Minus | ATBIT_HalAnion;
constexpr int AA_SIMPLE_TYP1 = ATT_ACIDIC_CO | ATT_ACIDIC_S | ATT_OO | ATT_ZOO | ATT_NO | ATT_OH_MINUS | ATT_HalAnion;
constexpr int AA_SIMPLE_MSK4 = ATBIT_N_Minus;
constexpr int AA_SIMPLE_TYP4 = ATT_NP_MINUS_V23;
constexpr int ArTypMask[] = {AR_SIMPLE_TYP1, AR_SIMPLE_MSK1, 0, 0, 0, 0, 0, 0};
constexpr int AaTypMask[] = {AA_SIMPLE_TYP1, AA_SIMPLE_MSK1, AA_SIMPLE_TYP4, AA_SIMPLE_MSK4, 0, 0, 0, 0, 0, 0};
constexpr int PR_HARD_MSK_POS = ATBIT_MSK_NP;
constexpr int PR_HARD_TYP_POS = ATTYP_N;
constexpr int PR_HARD_MSK_NEG = ATBIT_MSK_NP | ATBIT_MSK_OS;
constexpr int PR_HARD_TYP_NEG = ATTYP_N | ATTYP_OS;
constexpr int PR_HARD_MSK_H = ATBIT_MSK_NP | ATBIT_MSK_OS;
constexpr int PR_HARD_TYP_H = ATTYP_N | ATTYP_OS;
constexpr int AR_HARD_MSK_POS = ATBIT_MSK_NP;
constexpr int AR_HARD_TYP_POS = ATTYP_N;
constexpr int AR_HARD_MSK_NEG = ATBIT_MSK_NP | ATBIT_MSK_OS;
constexpr int AR_HARD_TYP_NEG = ATTYP_N | ATTYP_OS;
constexpr int AR_HARD_MSK_HA = ATBIT_CO | ATBIT_NO;
constexpr int AR_HARD_TYP_HA = ATT_ACIDIC_CO | ATT_NO;
constexpr int AR_HARD_MSK_HN = (ATBIT_MSK_NP | ATBIT_MSK_OS) & ~AR_HARD_MSK_HA;
constexpr int AR_HARD_TYP_HN = ATTYP_N | ATTYP_OS;
constexpr int AA_HARD_MSK_POS = ATBIT_MSK_NP;
constexpr int AA_HARD_TYP_POS = ATTYP_N;
constexpr int AA_HARD_MSK_NEG = (ATBIT_MSK_NP | ATBIT_MSK_OS) & ~(ATBIT_CO | ATBIT_NO);
constexpr int AA_HARD_TYP_NEG = ATTYP_N | ATTYP_OS;
constexpr int AA_HARD_MSK_CO = ATBIT_CO | ATBIT_NO;
constexpr int AA_HARD_TYP_CO = ATT_ACIDIC_CO | ATT_NO;
constexpr int AA_HARD_MSK_H = ATBIT_MSK_NP | ATBIT_MSK_OS;
constexpr int AA_HARD_TYP_H = ATTYP_N | ATTYP_OS;
constexpr int C_SUBTYPE_CHARGED = 0;
constexpr int C_SUBTYPE_p_DONOR = 1;
constexpr int C_SUBTYPE_p_ACCEPT = 2;
constexpr int C_SUBTYPE_H_ACCEPT = 4;
constexpr int C_SUBTYPE_H_DONOR = 8;
constexpr int C_SUBTYPE_NEUTRAL = 16;
constexpr int C_SUBTYPE_CHARGED_NON_TAUT = C_SUBTYPE_CHARGED;
constexpr int C_SUBTYPE_CHARGED_p_DONOR = C_SUBTYPE_CHARGED | C_SUBTYPE_p_DONOR;
constexpr int C_SUBTYPE_CHARGED_H_ACCEPT = C_SUBTYPE_CHARGED | C_SUBTYPE_H_ACCEPT;
constexpr int C_SUBTYPE_CHARGED_H_ACCEPT_p_DONOR = C_SUBTYPE_CHARGED | C_SUBTYPE_H_ACCEPT | C_SUBTYPE_p_DONOR;
constexpr int C_SUBTYPE_CHARGED_H_DONOR = C_SUBTYPE_CHARGED | C_SUBTYPE_H_DONOR | C_SUBTYPE_p_DONOR;
constexpr int C_SUBTYPE_NEUTRAL_NON_TAUT = C_SUBTYPE_NEUTRAL;
constexpr int C_SUBTYPE_NEUTRAL_H_ACCEPT = C_SUBTYPE_NEUTRAL | C_SUBTYPE_H_ACCEPT;
constexpr int C_SUBTYPE_NEUTRAL_H_ACCEPT_p_ACCEPT = C_SUBTYPE_NEUTRAL | C_SUBTYPE_H_ACCEPT | C_SUBTYPE_p_ACCEPT;
constexpr int C_SUBTYPE_NEUTRAL_H_DONOR = C_SUBTYPE_NEUTRAL | C_SUBTYPE_H_DONOR;
constexpr int SALT_DONOR_H = 1;
constexpr int SALT_DONOR_Neg = 2;
constexpr int SALT_ACCEPTOR = 4;
constexpr int SALT_p_DONOR = 8;
constexpr int SALT_p_ACCEPTOR = 16;
constexpr int SALT_DONOR_ALL = SALT_DONOR_Neg | SALT_DONOR_H | SALT_p_ACCEPTOR | SALT_p_DONOR;
constexpr int SALT_DONOR_Neg2 = SALT_DONOR_Neg | SALT_p_ACCEPTOR;
constexpr int SALT_DONOR_H2 = SALT_DONOR_H | SALT_p_DONOR;
constexpr int SALT_DONOR = SALT_DONOR_Neg | SALT_DONOR_H;
constexpr int SALT_SELECTED = 32;
constexpr int TG_FLAG_ALLOW_NO_NEGTV_O_DONE = 0x00000040;
constexpr int TG_FLAG_FOUND_SALT_CHARGES_DONE = 0x00002000;
constexpr int FLAG_FORCE_SALT_TAUT = FLAG_PROTON_NP_HARD_REMOVED | FLAG_PROTON_AC_HARD_REMOVED | FLAG_PROTON_AC_HARD_ADDED;
constexpr int DISABLE_CANDIDATE = 10;
constexpr int ACCEPTOR_PAIR = 1;
constexpr int DONOR_PAIR = 2;
constexpr int AT_FLAG_ISO_H_POINT = 0x01;
constexpr int MAX_ATOMS = 32766;

constexpr int EN_ODD_LEN = 8;

// ------------------------------------------------------------------ inp_ATOM (inpdef.h)
struct InpAtom {
  std::string elname;
  int el_number = 0;
  std::array<int, MAXVAL> neighbor{};
  int orig_at_number = 0, orig_compt_at_numb = 0;
  std::array<int, MAXVAL> bond_stereo{};
  std::array<int, MAXVAL> bond_type{};
  int valence = 0, chem_bonds_valence = 0, num_H = 0;
  std::array<int, 3> num_iso_H{};
  int iso_atw_diff = 0, charge = 0, radical = 0;
  int bAmbiguousStereo = 0, cFlags = 0, at_type = 0, component = 0, endpoint = 0, c_point = 0;
  std::array<int, 3> sb_parity{};
  int bCutVertex = 0, nRingSystem = 0, nNumAtInRingSystem = 0, nBlockSystem = 0;
  int p_parity = 0;   // set only by the proton balance (inchi-protons.js); copyAtom does not copy it
};
using Atoms = std::vector<InpAtom>;

// ------------------------------------------------------------------ BN_STRUCT / BN_DATA (ichi_bns.h)
struct StEdge { int cap = 0, cap0 = 0, flow = 0, flow0 = 0, pass = 0; };
struct BnsVertex { StEdge st_edge; int type = 0, num_adj_edges = 0, max_adj_edges = 0, iedge = 0; };
struct BnsEdge {
  int neighbor1 = 0, neighbor12 = 0;
  std::array<int, 2> neigh_ord{};
  int cap = 0, cap0 = 0, flow = 0, flow0 = 0, pass = 0, forbidden = 0;
};
struct AltPath {
  int maxLen = 0, delta = 0, overflow = 0, pathLen = 0, start = NO_VERTEX, end = NO_VERTEX;
  std::vector<std::array<int, 2>> ineigh;   // JS assigns ineigh[pathLen] = [..]: index past the end grows it
};
struct BnStruct {
  int num_atoms = 0, num_added_atoms = 0, nMaxAddAtoms = 0, num_c_groups = 0, num_t_groups = 0;
  int num_vertices = 0, num_bonds = 0, num_edges = 0, num_iedges = 0, num_added_edges = 0;
  int nMaxAddEdges = 0, max_vertices = 0, max_edges = 0, max_iedges = 0;
  int tot_st_cap = 0, tot_st_flow = 0, len_alt_path = 0, bNotASimplePath = 0, bChangeFlow = 0;
  std::vector<BnsVertex> vert;
  std::vector<BnsEdge> edge;
  std::vector<int> iedgeArr;
  AltPath* alt_path = nullptr;          // JS null or one of altp[]
  std::vector<AltPath> altp;
  int max_altp = 0, num_altp = 0;
  int* pbTautFlags = nullptr;           // JS { get v() { return tgi.bTautFlags } }: *pbTautFlags
  int* pbTautFlagsDone = nullptr;
  int type_TACN = 0, type_T = 0, type_CN = 0, edge_forbidden_mask = 0;
};
struct BnData {
  std::vector<int> BasePtr;
  std::vector<std::array<int, 2>> SwitchEdge;
  std::vector<int> Tree, ScanQ;
  int QSize = -1;
  std::vector<int> Pu, Pv;
  int max_num_vertices = 0, max_len_Pu_Pv = 0;
  std::vector<int> RadEndpoints;        // JS arrays: a store past the end grows them
  int nNumRadEndpoints = 0;
  std::vector<int> RadEdges;
  int nNumRadEdges = 0, nNumRadicals = 0, bRadSrchMode = 0;
};
struct Fcd { int iedge = NO_VERTEX, flow = 0, cap = 0, v1 = NO_VERTEX, cap_st1 = 0, flow_st1 = 0, v2 = NO_VERTEX, cap_st2 = 0, flow_st2 = 0; };

// ------------------------------------------------------------------ ichitaut.h
struct EndPoint { std::array<int, 5> num{}; std::array<int, 6> num_DA{}; int nGroupNumber = 0, nEquNumber = 0, nAtomNumber = 0; };
struct TGroup { std::array<int, 5> num{}; std::array<int, 6> num_DA{}; int iWeight = 0, nGroupNumber = 0, nNumEndpoints = 0, nFirstEndpointAtNoPos = 0; };
struct BondPos { int nAtomNumber = 0, neighbor_index = 0; };
struct Tni { int nNumRemovedExplicitH = 0, nNumRemovedProtons = 0; std::array<int, 3> nNumRemovedProtonsIsotopic{}; int bNormalizationFlags = 0; };
struct TGroupInfo {
  std::optional<std::vector<TGroup>> t_group;               // JS null or an array
  std::optional<std::vector<int>> nEndpointAtomNumber, tGroupNumber;
  int nNumEndpoints = 0, num_t_groups = 0, max_num_t_groups = 0, bIgnoreIsotopic = 0;
  std::optional<std::vector<int>> nIsotopicEndpointAtomNumber;
  int nNumIsotopicEndpoints = 0;
  std::array<int, 3> num_iso_H{};
  Tni tni;
  int bTautFlags = 0, bTautFlagsDone = 0;
};
struct Apc {
  std::array<std::vector<int>, 2> nOldCapsVert{std::vector<int>(MAXVAL + 1, 0), std::vector<int>(MAXVAL + 1, 0)};   // JS arrays: a store past the end grows them
  std::array<int, 2> vOldVert{}, bSetOldCapsVert{}, vNewVertex{}, bSetNew{};
};
struct Eif { int cMoveableCharge = 0, cNeutralBondsValence = 0, cMobile = 0, cDonor = 0, cAcceptor = 0, cKetoEnolCode = 0; };
struct CGroup { std::array<int, 2> num{}; int num_CPoints = 0, nGroupNumber = 0, cGroupType = 0; };
struct CCandidate { int atnumber = 0, type = 0, subtype = 0; };
struct SCandidate { int atnumber = 0, type = 0, subtype = 0, endpoint = 0; };
struct CGroupInfo {
  std::optional<std::vector<CGroup>> c_group;
  int num_c_groups = 0, max_num_c_groups = 0;
  std::optional<std::vector<CCandidate>> c_candidate;
  int max_num_candidates = 0, num_candidates = 0;
};
struct SGroupInfo {
  std::optional<std::vector<SCandidate>> s_candidate;
  int max_num_candidates = 0, num_candidates = 0, num_other_candidates = 0, num_p_only_candidates = 0;
};
struct AATG {
  int nAllocLen = 0, nNumFound = 0, nNumMainAdj2Tgroup = 0, nNumOthersAdj2Tgroup = 0;
  std::vector<int>* nEndPoint = nullptr;      // JS null or an array (owned elsewhere, see markedStore)
  std::vector<int>* nMarkedAtom = nullptr;
  std::vector<int>* nAtTypeTotals = nullptr;
  TGroupInfo* t_group_info = nullptr;
  std::vector<int> markedStore, endPointStore;  // storage for arrays the JS creates on the object
};

// the input (inchiNormalize's mol): RDKit's hand-over. implicitH -1 (or JS undefined) lets the library add H;
// isoMass, when given, replaces the isotope-derived mass; symbol, when non-empty, replaces z.
struct NormInputAtom { int z = 0; std::string symbol; int charge = 0, isotope = 0; std::optional<int> isoMass; int implicitH = -1, radical = 0; };
struct NormInputBond { int a = 0, b = 0, order = 0; };
struct NormInputMol { std::vector<NormInputAtom> atoms; std::vector<NormInputBond> bonds; };

// inchiNormalizeInp's atoms (also inchiReInchify*): neighbour lists in the library's order
struct NormInpAtom {
  int z = 0; std::string elname; std::vector<int> neighbors, bondTypes; std::optional<int> chemBondsValence;
  int numH = 0; std::array<int, 3> isoH{}; int isoAtwDiff = 0, charge = 0, radical = 0;
};
// the outputs
struct NormRemovedH { int neighbor = 0, origIndex = 0; };
struct NormAtomView {
  int z = 0; std::vector<int> neighbors, bondTypes; int numH = 0, totalH = 0, hTotal = 0, inpEndpoint = 0;
  std::array<int, 3> isoH{}; int endpoint = 0, charge = 0, chemBondsValence = 0, radical = 0, cPoint = 0, input = 0;
};
struct NormTGroupView { int numH = 0, numMinus = 0; std::vector<int> endpoints; };
struct NormCompView {
  std::vector<NormAtomView> atoms; std::vector<NormTGroupView> tgroups; int charge = 0; std::vector<NormRemovedH> removedH;
  int removedProtons = 0, flags = 0;   // inchiReInchifyComponent only
};
struct NormComponent { std::vector<int> atoms; NormCompView comp; int charge = 0; };
struct NormResult { std::vector<NormComponent> components; int protons = 0; };
struct NormComponentResult { NormCompView comp; int protons = 0; bool deleted = false; };
struct ReInchified { int removedProtons = 0, flags = 0, numTGroups = 0; };

[[noreturn]] inline void fail(const std::string& m) { throw std::runtime_error(m); }

}  // namespace norm_detail
}  // namespace lf::chem::inchi


namespace lf::chem::inchi {
namespace norm_detail {
struct N {
// ===== p1-input.js: util.c element accessors, inp_ATOM helpers, ExtractOneStructure

static int elNumberInInternalRefTable(const std::string& elname) {
  static const auto lut = []() {
    std::array<std::array<int8_t, 27>, 26> t{};
    for (auto& row : t) row.fill((int8_t)-1);
    for (int i = 0; i < nElDataLen; ++i) {
      const char* s = kElTable[i].sym;
      const unsigned c0 = (unsigned char)s[0];
      if (c0 < 'A' || c0 > 'Z') continue;
      if (s[1] == '\0') {
        t[c0 - 'A'][0] = (int8_t)i;
      } else if (s[2] == '\0' && (unsigned char)s[1] >= 'a' && (unsigned char)s[1] <= 'z') {
        t[c0 - 'A'][(unsigned char)s[1] - 'a' + 1] = (int8_t)i;
      }
    }
    return t;
  }();
  const size_t sz = elname.size();
  if (sz == 1) {
    const unsigned c0 = (unsigned char)elname[0];
    if (c0 >= 'A' && c0 <= 'Z') {
      const int idx = lut[c0 - 'A'][0];
      return idx >= 0 ? idx : ERR_ELEM;
    }
  } else if (sz == 2) {
    const unsigned c0 = (unsigned char)elname[0];
    const unsigned c1 = (unsigned char)elname[1];
    if (c0 >= 'A' && c0 <= 'Z' && c1 >= 'a' && c1 <= 'z') {
      const int idx = lut[c0 - 'A'][c1 - 'a' + 1];
      return idx >= 0 ? idx : ERR_ELEM;
    }
  }
  for (int i = 0; i < nElDataLen; i += 1) if (kElTable[i].sym == elname) return i;
  return ERR_ELEM;
}
static int getPeriodicTableNumber(const std::string& elname) {
  if (elname.size() == 1) {
    switch (elname[0]) {
      case 'H': return EL_NUMBER_H;
      case 'B': return EL_NUMBER_B;
      case 'C': return EL_NUMBER_C;
      case 'N': return EL_NUMBER_N;
      case 'O': return EL_NUMBER_O;
      case 'P': return EL_NUMBER_P;
      case 'S': return EL_NUMBER_S;
      case 'F': return EL_NUMBER_F;
      case 'I': return EL_NUMBER_I;
      default: break;
    }
  }
  int num = elNumberInInternalRefTable(elname);
  if (num < ERR_ELEM) num = std::max(1, num - 1);
  return num;
}
static int getElValence(int nPeriodicNum, int charge, int valNum) {
  if (charge < MIN_ATOM_CHARGE || charge > MAX_ATOM_CHARGE || valNum < 0 || valNum >= MAX_NUM_VALENCES) return 0;
  const auto& e = kElTable[elTableIndexForZ(nPeriodicNum)];
  return valNum < e.valLen[NEUTRAL_STATE + charge] ? e.val[NEUTRAL_STATE + charge][valNum] : 0;
}
static int getElType(int nPeriodicNum) { return kElTable[nPeriodicNum + 1].type; }
static int isElAMetal(int nPeriodicNum) { return (kElTable[nPeriodicNum + 1].type & IS_METAL) != 0 ? 1 : 0; }
static int ifSkipAddH(int nPeriodicNum) { return kElTable[nPeriodicNum > 1 ? nPeriodicNum + 1 : 0].doNotAddH; }
static int getAtomicMassFromElnum(int nAtNum) {
  nAtNum -= 1;
  if (nAtNum > 0) nAtNum += 2;
  if (nAtNum >= 0 && nAtNum < nElDataLen) return kElTable[nAtNum].mass;
  return 0;
}
static int getEndpointValence(int el) {
  switch (el) {
    case EL_NUMBER_O: case EL_NUMBER_S: case EL_NUMBER_SE: case EL_NUMBER_TE: return 2;
    case EL_NUMBER_N: return 3;
    default: return 0;
  }
}
static int isCenterpointElem(int el) {
  switch (el) {
    case EL_NUMBER_C: case EL_NUMBER_N: case EL_NUMBER_P: case EL_NUMBER_S: case EL_NUMBER_I:
    case EL_NUMBER_AS: case EL_NUMBER_SB: case EL_NUMBER_SE: case EL_NUMBER_TE:
    case EL_NUMBER_CL: case EL_NUMBER_BR:
      return 1;
    default: return 0;
  }
}
static int isCenterpointElemStrict(int el) {
  switch (el) {
    case EL_NUMBER_C: case EL_NUMBER_N: case EL_NUMBER_P: case EL_NUMBER_AS: case EL_NUMBER_SB:
      return 1;
    default: return 0;
  }
}
static int ionElGroup(int el) {
  switch (el) {
    case EL_NUMBER_C: return EL_NUMBER_C;
    case EL_NUMBER_N: case EL_NUMBER_P: case EL_NUMBER_AS: case EL_NUMBER_SB: return EL_NUMBER_N;
    case EL_NUMBER_O: case EL_NUMBER_S: case EL_NUMBER_SE: case EL_NUMBER_TE: return EL_NUMBER_O;
    default: return 0;
  }
}

// inp_ATOM: newInpAtom is InpAtom{}; copyAtom is the JS field list (it does not copy p_parity)
static InpAtom newInpAtom() { return InpAtom{}; }
static InpAtom& copyAtom(InpAtom& dst, const InpAtom& src) {
  dst.elname = src.elname; dst.el_number = src.el_number;
  for (int j = 0; j < MAXVAL; j += 1) {
    dst.neighbor[j] = src.neighbor[j];
    dst.bond_stereo[j] = src.bond_stereo[j];
    dst.bond_type[j] = src.bond_type[j];
  }
  dst.orig_at_number = src.orig_at_number; dst.orig_compt_at_numb = src.orig_compt_at_numb;
  dst.valence = src.valence; dst.chem_bonds_valence = src.chem_bonds_valence; dst.num_H = src.num_H;
  for (int j = 0; j < NUM_H_ISOTOPES; j += 1) dst.num_iso_H[j] = src.num_iso_H[j];
  dst.iso_atw_diff = src.iso_atw_diff; dst.charge = src.charge; dst.radical = src.radical;
  dst.bAmbiguousStereo = src.bAmbiguousStereo; dst.cFlags = src.cFlags; dst.at_type = src.at_type;
  dst.component = src.component; dst.endpoint = src.endpoint; dst.c_point = src.c_point;
  for (int j = 0; j < 3; j += 1) dst.sb_parity[j] = src.sb_parity[j];
  dst.bCutVertex = src.bCutVertex; dst.nRingSystem = src.nRingSystem;
  dst.nNumAtInRingSystem = src.nNumAtInRingSystem; dst.nBlockSystem = src.nBlockSystem;
  return dst;
}
static InpAtom cloneAtom(const InpAtom& src) { InpAtom a; copyAtom(a, src); return a; }
static Atoms cloneAtoms(const Atoms& at, int n = -1) {
  if (n < 0) n = (int)at.size();
  Atoms out(n);
  for (int i = 0; i < n; i += 1) copyAtom(out[i], at[i]);
  return out;
}
static int NUM_ISO_H(const Atoms& at, int n) { return at[n].num_iso_H[0] + at[n].num_iso_H[1] + at[n].num_iso_H[2]; }
static int NUMH(const Atoms& at, int n) { return at[n].num_H + NUM_ISO_H(at, n); }

template <class L>
static int isInTheList(const L& list, int value, int len) {
  for (int i = 0; i < len; i += 1) if (list[i] == value) return i;
  return -1;
}
static int numOfH(const Atoms& at, int iat) {
  const auto& a = at[iat];
  int numExplicitH = 0;
  for (int i = 0; i < a.valence; i += 1) {
    int n = a.neighbor[i];
    numExplicitH += (at[n].valence == 1 && at[n].el_number == EL_NUMBER_H) ? 1 : 0;
  }
  return numExplicitH + NUMH(at, iat);
}
static int nNoMetalNumBonds(const Atoms& at, int atNo) {
  const auto& a = at[atNo];
  int numH = NUMH(at, atNo);
  int std_ = getElValence(a.el_number, a.charge, 0);
  if (a.chem_bonds_valence + numH > std_) {
    int valenceToMetal = 0, numBondsToMetal = 0;
    for (int i = 0; i < a.valence; i += 1) {
      if (isElAMetal(at[a.neighbor[i]].el_number)) {
        if ((a.bond_type[i] & BOND_TYPE_MASK) >= BOND_TYPE_ALTERN) return a.valence;
        numBondsToMetal += 1;
        valenceToMetal += a.bond_type[i] & BOND_TYPE_MASK;
      }
    }
    if (a.chem_bonds_valence + numH - valenceToMetal == std_) return a.valence - numBondsToMetal;
  } else if (a.charge == 1 && getEndpointValence(a.el_number) == 2 && a.chem_bonds_valence + numH == std_) {
    int valenceToMetal = 0, numBondsToMetal = 0;
    for (int i = 0; i < a.valence; i += 1) {
      if (isElAMetal(at[a.neighbor[i]].el_number)) {
        if ((a.bond_type[i] & BOND_TYPE_MASK) >= BOND_TYPE_ALTERN) return a.valence;
        numBondsToMetal += 1;
        valenceToMetal += a.bond_type[i] & BOND_TYPE_MASK;
      }
    }
    if (valenceToMetal == 1) return a.valence - numBondsToMetal;
  }
  return a.valence;
}
static int nNoMetalBondsValence(const Atoms& at, int atNo) {
  const auto& a = at[atNo];
  int numH = NUMH(at, atNo);
  int std_ = getElValence(a.el_number, a.charge, 0);
  if (a.chem_bonds_valence + numH > std_) {
    int valenceToMetal = 0;
    for (int i = 0; i < a.valence; i += 1) {
      if (isElAMetal(at[a.neighbor[i]].el_number)) {
        if ((a.bond_type[i] & BOND_TYPE_MASK) >= BOND_TYPE_ALTERN) return a.valence;
        valenceToMetal += a.bond_type[i] & BOND_TYPE_MASK;
      }
    }
    if (a.chem_bonds_valence + numH - valenceToMetal == std_) return a.chem_bonds_valence - valenceToMetal;
  } else if (a.charge == 1 && getEndpointValence(a.el_number) == 2 && a.chem_bonds_valence + numH == std_) {
    int valenceToMetal = 0;
    for (int i = 0; i < a.valence; i += 1) {
      if (isElAMetal(at[a.neighbor[i]].el_number)) {
        if ((a.bond_type[i] & BOND_TYPE_MASK) >= BOND_TYPE_ALTERN) return a.valence;
        valenceToMetal += a.bond_type[i] & BOND_TYPE_MASK;
      }
    }
    if (valenceToMetal == 1) return a.chem_bonds_valence - valenceToMetal;
  }
  return a.chem_bonds_valence;
}
static int nNoMetalNeighIndex(const Atoms& at, int atNo) {
  const auto& a = at[atNo];
  for (int i = 0; i < a.valence; i += 1) if (!isElAMetal(at[a.neighbor[i]].el_number)) return i;
  return -1;
}
static int nNoMetalOtherNeighIndex(const Atoms& at, int atNo, int curNeigh) {
  const auto& a = at[atNo];
  for (int i = 0; i < a.valence; i += 1) {
    int neigh = a.neighbor[i];
    if (neigh != curNeigh && !isElAMetal(at[neigh].el_number)) return i;
  }
  return -1;
}
static int nNoMetalOtherNeighIndex2(const Atoms& at, int atNo, int curNeigh, int curNeigh2) {
  const auto& a = at[atNo];
  for (int i = 0; i < a.valence; i += 1) {
    int neigh = a.neighbor[i];
    if (neigh != curNeigh && neigh != curNeigh2 && !isElAMetal(at[neigh].el_number)) return i;
  }
  return -1;
}
static int hasOtherIonNeigh(const Atoms& at, int iat, int iatIonNeigh) {
  int charge = at[iatIonNeigh].charge;
  for (int i = 0; i < at[iat].valence; i += 1) {
    int neigh = at[iat].neighbor[i];
    if (neigh != iatIonNeigh && at[neigh].charge == charge && ionElGroup(at[neigh].el_number)) return 1;
  }
  return 0;
}
static int getNumH(const std::string& elname, int inpNumH, const std::array<int, 3>* inpNumIsoH, int charge, int radical,
                   int chemBondsValence, int bDoNotAddH) {
  if (bDoNotAddH) return inpNumH;
  int numH = 0;
  int elNumber;
  if (MIN_ATOM_CHARGE <= charge && MAX_ATOM_CHARGE >= charge
      && ERR_ELEM != (elNumber = elNumberInInternalRefTable(elname))
      && !kElTable[elNumber].doNotAddH) {
    static const int kIdxN = elNumberInInternalRefTable("N");
    static const int kIdxS = elNumberInInternalRefTable("S");
    const auto& e = kElTable[elNumber];
    const int c = NEUTRAL_STATE + charge;
    auto valAt = [&](int i) -> int { return i < e.valLen[c] ? e.val[c][i] : 0; };
    int val;
    if (radical && radical != RADICAL_SINGLET) {
      if ((val = valAt(0))) {
        val -= (radical == RADICAL_DOUBLET) ? 1
          : (radical == RADICAL_SINGLET || radical == RADICAL_TRIPLET) ? 2 : val;
        numH = std::max(0, val - chemBondsValence);
      }
    } else {
      int i = 0;
      for (; (val = valAt(i)) && val < chemBondsValence; i += 1) {}
      if (elNumber == kIdxN && !charge && !radical && val == 5) val = 3;
      else if (elNumber == kIdxS && !charge && !radical && val == 4 && chemBondsValence == 3) val = 3;
      numH = std::max(0, val - chemBondsValence);
    }
    int numIsoH = 0;
    if (inpNumIsoH) for (int i = 0; i < NUM_H_ISOTOPES; i += 1) numIsoH += (*inpNumIsoH)[i];
    if (numIsoH) {
      if (numH >= numIsoH) numH -= numIsoH;
      else numH = inpNumH;
    }
    if (inpNumH > numH) numH = inpNumH;
  } else {
    numH = inpNumH;
  }
  return numH;
}

static const std::string& elementSymbolOf(int z) {
  static const std::vector<std::string> syms = [] {
    std::vector<std::string> t(nElDataLen);
    for (int zz = 1; zz + 1 < nElDataLen; ++zz) {
      std::string s = kElTable[zz > 1 ? zz + 1 : 0].sym;
      if (s != "Zy" && s != "Zz" && s != "Zu" && s != "Zv" && s != "Zw" && s != "Zx") t[zz] = std::move(s);
    }
    return t;
  }();
  if (!(z >= 1 && z + 1 < nElDataLen) || syms[z].empty())
    fail("inchi-norm: unknown element " + std::to_string(z) + " (the library returns no InChI)");
  return syms[z];
}
static int rdkitRoundedWeight(int z) {
  switch (z) {
    case 103: return 262; case 104: return 267; case 105: return 268; case 108: return 269;
    case 113: return 284; case 115: return 288; case 117: return 292;
    default: return -1;
  }
}
static int isotopicMassOf(const NormInputAtom& atom) {
  if (!atom.isotope) return 0;
  int z = atom.symbol.empty() ? atom.z : getPeriodicTableNumber(atom.symbol);
  int w = rdkitRoundedWeight(z);
  if (w < 0) w = kElTable[z > 1 ? z + 1 : 0].mass;
  return ISOTOPIC_SHIFT_FLAG + atom.isotope - w;
}

static Atoms extractStructure(const NormInputMol& mol) {
  int n = (int)mol.atoms.size();
  Atoms at(n);
  int offBuf[129], curBuf[128], flatNBuf[256], flatBBuf[256];
  std::vector<int> offVec, curVec, flatNVec, flatBVec;
  int* off = offBuf;
  int* cur = curBuf;
  if (n + 1 > 129) { offVec.resize((size_t)n + 1); curVec.resize((size_t)n); off = offVec.data(); cur = curVec.data(); }
  std::fill_n(off, n + 1, 0);
  for (const auto& b : mol.bonds) {
    int lo = std::min(b.a, b.b);
    if (lo >= 0 && lo < n) ++off[lo + 1];
  }
  for (int i = 1; i <= n; ++i) off[i] += off[i - 1];
  const int m = off[n];
  int* flatN = flatNBuf;
  int* flatB = flatBBuf;
  if (m > 256) { flatNVec.resize((size_t)m); flatBVec.resize((size_t)m); flatN = flatNVec.data(); flatB = flatBVec.data(); }
  std::copy_n(off, n, cur);
  for (const auto& b : mol.bonds) {
    int lo = std::min(b.a, b.b), hi = std::max(b.a, b.b);
    if (lo < 0 || lo >= n) fail("inchi-norm: bad bond");
    int idx = cur[lo]++;
    flatN[idx] = hi;
    flatB[idx] = b.order;
  }
  for (int a1 = 0; a1 < n; a1 += 1) {
    const auto& src = mol.atoms[a1];
    at[a1].elname = !src.symbol.empty() ? src.symbol : elementSymbolOf(src.z);
    at[a1].charge = src.charge;
    at[a1].radical = src.radical;
    at[a1].orig_at_number = a1 + 1;
    for (int j = off[a1]; j < off[a1 + 1]; j += 1) {
      int cBondType;
      switch (flatB[j]) {
        case 1: cBondType = BOND_TYPE_SINGLE; break;
        case 2: cBondType = BOND_TYPE_DOUBLE; break;
        case 3: cBondType = BOND_TYPE_TRIPLE; break;
        case 4: cBondType = BOND_TYPE_ALTERN; break;
        default: fail("inchi-norm: unrecognized bond type (the library returns no InChI)");
      }
      int a2 = flatN[j];
      if (a2 == a1 || a2 < 0 || a2 >= n) fail("inchi-norm: bad bond");
      int p1 = isInTheList(at[a1].neighbor, a2, at[a1].valence);
      int p2 = isInTheList(at[a2].neighbor, a1, at[a2].valence);
      if (p1 >= 0 || p2 >= 0) fail("inchi-norm: multiple bonds between two atoms");
      if (at[a1].valence >= MAXVAL || at[a2].valence >= MAXVAL) fail("inchi-norm: too many bonds");
      int n1 = at[a1].valence++;
      int n2 = at[a2].valence++;
      at[a1].bond_type[n1] = at[a2].bond_type[n2] = cBondType;
      at[a1].neighbor[n1] = a2;
      at[a2].neighbor[n2] = a1;
      at[a1].bond_stereo[n1] = 0;
      at[a2].bond_stereo[n2] = 0;
    }
  }
  for (int a1 = 0; a1 < n; a1 += 1) {
    auto& a = at[a1];
    int chemValence = 0, numAltBonds = 0;
    for (int j = 0; j < a.valence; j += 1) {
      if (a.bond_type[j] <= BOND_TYPE_TRIPLE) chemValence += a.bond_type[j];
      else numAltBonds += 1;
    }
    if (numAltBonds) fail("inchi-norm: alternating input bonds are not handed over by RDKit");
    a.chem_bonds_valence = chemValence;
    int n1 = getPeriodicTableNumber(a.elname);
    if (n1 == ERR_ELEM || !n1) fail("inchi-norm: unknown element " + a.elname);
    a.el_number = n1;
    int isoMass = mol.atoms[a1].isoMass ? *mol.atoms[a1].isoMass : isotopicMassOf(mol.atoms[a1]);
    if (n1 == EL_NUMBER_H && !a.iso_atw_diff) {
      if (isoMass >= 1) {
        int d;
        if (ISOTOPIC_SHIFT_FLAG - ISOTOPIC_SHIFT_MAX <= isoMass && ISOTOPIC_SHIFT_FLAG + ISOTOPIC_SHIFT_MAX >= isoMass) d = isoMass - ISOTOPIC_SHIFT_FLAG;
        else d = isoMass - getAtomicMassFromElnum(a.el_number);
        if (d >= 0) d += 1;
        if (d >= 1 && (a.valence != 1 || d <= NUM_H_ISOTOPES)) a.iso_atw_diff = d;
      }
    } else if (isoMass) {
      int d;
      if (ISOTOPIC_SHIFT_FLAG - ISOTOPIC_SHIFT_MAX <= isoMass && ISOTOPIC_SHIFT_FLAG + ISOTOPIC_SHIFT_MAX >= isoMass) d = isoMass - ISOTOPIC_SHIFT_FLAG;
      else d = isoMass - getAtomicMassFromElnum(a.el_number);
      if (d >= 0) d += 1;
      a.iso_atw_diff = d;
    }
    int nh = mol.atoms[a1].implicitH;
    if (nh == -1) a.at_type |= 2;
    else a.num_H = nh;
    a.num_iso_H[0] = a.num_iso_H[1] = a.num_iso_H[2] = 0;
  }
  for (int bNonMetal = 0; bNonMetal < 2; bNonMetal += 1) {
    for (int a1 = 0; a1 < n; a1 += 1) {
      if (bNonMetal != isElAMetal(at[a1].el_number)) continue;
      at[a1].num_H = getNumH(at[a1].elname, at[a1].num_H, &at[a1].num_iso_H, at[a1].charge,
        at[a1].radical, at[a1].chem_bonds_valence, !(at[a1].at_type & 2) ? 1 : 0);
      at[a1].at_type = 0;
    }
  }
  return at;
}

// ===== p2-prep.js: strutil.c whole-structure preprocessing (PreprocessOneStructure)
// ===== p2b-disconnect.js: strutil.c salt and metal disconnection
// ===== p3-comp.js: Create_INChI's preprocessing of one component

// small JS object return values
struct OnlyDoubletNeigh { int neigh = -1, k1 = 0, k2 = 0; };
struct MarkedComponents { int numComponents = 0; std::vector<int> nCurAtLen; };
struct AmmoniumSaltInfo { int ok = 0, iO = -1, k = -1; std::array<int, 4> numExplicitH{}; };

// JS arr.indexOf(x, from) over a constexpr array
template <size_t L>
static int constIndexOf(const int (&arr)[L], int x, int from = 0) {
  for (int i = from; i < (int)L; i += 1) if (arr[i] == x) return i;
  return -1;
}

/** fix_non_uniform_drawn_oxoanions */
static int fixNonUniformDrawnOxoanions(int numAtoms, Atoms& at, int& nc) {
  const int dCl = 17, dBr = 35, dI = 53, dAt = 85, dO = 8, dS = 16, dSe = 34, dTe = 52;
  for (int i = 0; i < numAtoms; i += 1) {
    if (at[i].charge != -1) continue;
    int enCenter = at[i].el_number;
    if (!(enCenter == dCl || enCenter == dBr || enCenter == dI || enCenter == dAt)) {
      if (enCenter == dS || enCenter == dSe || enCenter == dTe) {
        if (at[i].chem_bonds_valence < 7) continue;
      } else {
        continue;
      }
    }
    if (at[i].radical && at[i].radical != RADICAL_SINGLET) continue;
    int kk = 0, jj = -1, minEn = 999, minIso = 999;
    for (int k = 0; k < at[i].valence; k += 1) {
      int j = at[i].neighbor[k];
      if (at[j].valence != 1) continue;
      if (at[i].bond_type[k] != BOND_TYPE_DOUBLE) continue;
      if (at[j].charge != 0) continue;
      if (at[j].radical && at[j].radical != RADICAL_SINGLET) continue;
      int enTerm = at[j].el_number;
      bool ok;
      switch (enTerm) {
        case dO: ok = true; break;
        case dS: ok = (enCenter == dSe || enCenter == dAt || enCenter == dTe); break;
        case dSe: ok = (enCenter == dAt || enCenter == dTe); break;
        case dTe: ok = (enCenter == dAt); break;
        default: ok = false;
      }
      if (!ok) continue;
      if (enTerm < minEn) {
        minEn = enTerm; kk = k; jj = j;
        minIso = at[j].iso_atw_diff > 0 ? at[i].iso_atw_diff - 1 : at[i].iso_atw_diff;
        continue;
      } else if (enTerm == minEn) {
        int iso = at[j].iso_atw_diff > 0 ? at[i].iso_atw_diff - 1 : at[i].iso_atw_diff;
        if (iso < minIso) { minIso = iso; kk = k; jj = j; continue; }
      }
    }
    if (jj >= 0) {
      at[i].charge = 0;
      at[jj].charge = -1;
      at[i].bond_type[kk] = BOND_TYPE_SINGLE;
      at[jj].bond_type[0] = BOND_TYPE_SINGLE;
      at[i].bond_stereo[kk] = at[jj].bond_stereo[0] = 0;
      at[i].chem_bonds_valence -= 1;
      at[jj].chem_bonds_valence -= 1;
      nc += 1;
    }
  }
  return 0;
}

/** fix_non_uniform_drawn_amidiniums */
static int fixNonUniformDrawnAmidiniums(int numAtoms, Atoms& at, int& nc) {
  const int dN = 7;
  for (int i = 0; i < numAtoms; i += 1) {
    if (at[i].charge != 1) continue;
    int enCenter = at[i].el_number;
    if (!(enCenter == EL_NUMBER_C || enCenter == EL_NUMBER_S || enCenter == EL_NUMBER_P)) continue;
    if (at[i].valence != 3) continue;
    if (at[i].chem_bonds_valence != 3) continue;
    if (at[i].radical && at[i].radical != RADICAL_SINGLET) continue;
    int mismatch = 0, nuH = 0, nuN = 0, kk = 0, jj = -1;
    for (int k = 0; k < at[i].valence; k += 1) {
      int j = at[i].neighbor[k];
      if (at[j].charge != 0) { mismatch = 1; break; }
      if (at[j].el_number == dN) {
        if (at[j].valence > 3 || at[j].chem_bonds_valence > 3) { mismatch = 1; break; }
        nuH += NUMH(at, j);
        nuN += 1;
        if (jj < 0) { jj = j; kk = k; }
      }
    }
    if (mismatch) continue;
    if (nuN != 2) continue;
    if (nuH < 1) continue;
    if (jj >= 0) {
      at[i].charge = 0;
      at[jj].charge = 1;
      at[i].bond_type[kk] = BOND_TYPE_DOUBLE;
      int k1 = 0;
      for (; k1 < at[jj].valence && i != at[jj].neighbor[k1]; k1 += 1) {}
      at[jj].bond_type[k1] = BOND_TYPE_DOUBLE;
      at[i].chem_bonds_valence += 1;
      at[jj].chem_bonds_valence += 1;
      nc += 1;
    }
  }
  return 0;
}

/** fix_odd_things */
static int fixOddThings(int numAtoms, Atoms& at, int bFixBug, int bFixNonUniformDraw) {
  int nc = 0;
  int i2 = 0, k1 = 0, k2 = 0, c = -1;
  if (bFixNonUniformDraw) {
    fixNonUniformDrawnOxoanions(numAtoms, at, nc);
    fixNonUniformDrawnAmidiniums(numAtoms, at, nc);
  }
  for (int i1 = 0; i1 < numAtoms; i1 += 1) {
    if (at[i1].valence == 1 && std::abs(at[i1].charge) == 1
        && (at[i1].radical == 0 || at[i1].radical == RADICAL_SINGLET)
        && at[i1].bond_type[0] == BOND_TYPE_SINGLE
        && at[i1].el_number == EL_NUMBER_H && at[i2 = at[i1].neighbor[0]].el_number != EL_NUMBER_H
        && !NUMH(at, i1) && !NUMH(at, i2)) {
      at[i2].charge += at[i1].charge;
      at[i1].charge = 0;
    }
  }
  for (int i1 = 0; i1 < numAtoms; i1 += 1) {
    if (at[i1].charge != 1
        || (at[i1].radical && at[i1].radical != RADICAL_SINGLET)
        || at[i1].chem_bonds_valence == at[i1].valence
        || constIndexOf(EN_ODD, at[i1].el_number) < 0
        || getElValence(at[i1].el_number, at[i1].charge, 0) != at[i1].chem_bonds_valence + NUMH(at, i1)) {
      continue;
    }
    if (at[i1].valence == 1 && at[i1].bond_type[0] == BOND_TYPE_DOUBLE) {
      c = at[i1].neighbor[0];
      for (k2 = 0; k2 < at[c].valence; k2 += 1) {
        i2 = at[c].neighbor[k2];
        if (at[i2].valence == 1 && at[i2].charge == -1
            && at[i2].el_number == at[i1].el_number
            && (at[i2].radical == 0 || at[i2].radical == RADICAL_SINGLET)
            && at[i2].bond_type[0] == BOND_TYPE_SINGLE
            && getElValence(at[i2].el_number, at[i2].charge, 0) == at[i2].chem_bonds_valence + NUMH(at, i2)) {
          for (k1 = 0; k1 < at[c].valence && i1 != at[c].neighbor[k1]; k1 += 1) {}
          at[i1].charge = at[i2].charge = 0;
          at[i1].bond_type[0] = at[c].bond_type[k1] = BOND_TYPE_SINGLE;
          at[i1].chem_bonds_valence -= 1;
          at[i2].bond_type[0] = at[c].bond_type[k2] = BOND_TYPE_DOUBLE;
          at[i2].chem_bonds_valence += 1;
          nc += 1;
          break;
        }
      }
    } else {
      int ineigh, neigh, i1c, i2c, numHi1, numHi2;
      for (ineigh = 0, numHi1 = 0, i1c = -1; ineigh < at[i1].valence; ineigh += 1) {
        neigh = at[i1].neighbor[ineigh];
        if (at[neigh].el_number == EL_NUMBER_H) {
          if (at[neigh].chem_bonds_valence == 1 && (at[neigh].radical == 0 || at[neigh].radical == RADICAL_SINGLET)) {
            numHi1 += 1;
          } else {
            break;
          }
        } else if (at[i1].bond_type[ineigh] == BOND_TYPE_DOUBLE) {
          i1c = ineigh;
          c = neigh;
        }
      }
      if (i1c < 0 || numHi1 + 1 != at[i1].valence) continue;
      for (k2 = 0; k2 < at[c].valence; k2 += 1) {
        i2 = at[c].neighbor[k2];
        if (at[i2].charge == -1 && at[i2].el_number == at[i1].el_number
            && (at[i2].radical == 0 || at[i2].radical == RADICAL_SINGLET)
            && getElValence(at[i2].el_number, at[i2].charge, 0) == at[i2].chem_bonds_valence + NUMH(at, i2)) {
          for (ineigh = 0, numHi2 = 0, i2c = -1; ineigh < at[i2].valence; ineigh += 1) {
            neigh = at[i2].neighbor[ineigh];
            if (at[neigh].el_number == EL_NUMBER_H) {
              if (at[neigh].chem_bonds_valence == 1 && (at[neigh].radical == 0 || at[neigh].radical == RADICAL_SINGLET)) {
                numHi2 += 1;
              } else {
                break;
              }
            } else if (c == neigh && at[i2].bond_type[ineigh] == BOND_TYPE_SINGLE) {
              i2c = ineigh;
            } else {
              break;
            }
          }
          if (numHi2 + (i2c >= 0 ? 1 : 0) != at[i2].valence) continue;
          for (k1 = 0; k1 < at[c].valence && i1 != at[c].neighbor[k1]; k1 += 1) {}
          at[i1].charge = at[i2].charge = 0;
          at[i1].bond_type[i1c] = at[c].bond_type[k1] = BOND_TYPE_SINGLE;
          at[i1].chem_bonds_valence -= 1;
          at[i2].bond_type[i2c] = at[c].bond_type[k2] = BOND_TYPE_DOUBLE;
          at[i2].chem_bonds_valence += 1;
          nc += 1;
          break;
        }
      }
    }
  }
  // X- >Y++ X-  ->  X= >Y X=  (Y = S, Se, Te)
  for (int i1 = 0; i1 < numAtoms; i1 += 1) {
    if (at[i1].valence == 1 && at[i1].charge == -1
        && (at[i1].radical == 0 || at[i1].radical == RADICAL_SINGLET)
        && !NUMH(at, i1) && at[i1].bond_type[0] == BOND_TYPE_SINGLE
        && constIndexOf(EN_ODD, at[i1].el_number, FIRST_NEIGHB2) >= 0) {
      int charge;
      c = at[i1].neighbor[0];
      if ((charge = 2) == at[c].charge && constIndexOf(EN_ODD, at[c].el_number, FIRST_CENTER2) >= 0
          && at[c].valence == 4
          && (at[c].radical == 0 || at[c].radical == RADICAL_SINGLET)
          && at[c].valence == at[c].chem_bonds_valence
          && !NUMH(at, c)) {
        // accept
      } else {
        continue;
      }
      for (k2 = 0; k2 < at[c].valence; k2 += 1) {
        i2 = at[c].neighbor[k2];
        if (i2 == i1) continue;
        if (at[i2].valence == 1 && at[i2].charge == -1
            && constIndexOf(EN_ODD, at[i2].el_number, FIRST_NEIGHB2) >= 0
            && (at[i2].radical == 0 || at[i2].radical == RADICAL_SINGLET)
            && !NUMH(at, i2) && at[i2].bond_type[0] == BOND_TYPE_SINGLE) {
          for (k1 = 0; k1 < at[c].valence && i1 != at[c].neighbor[k1]; k1 += 1) {}
          for (int i = 0; i < charge; i += 1) {
            if (i == 0) {
              at[i1].charge += 1;
              at[i1].bond_type[0] = at[c].bond_type[k1] = BOND_TYPE_DOUBLE;
              at[i1].bond_stereo[0] = at[c].bond_stereo[k1] = 0;
              at[i1].chem_bonds_valence += 1;
              at[c].chem_bonds_valence += 1;
              if (bFixBug) at[c].charge -= 1;
              nc += 1;
            } else if (i == 1) {
              at[i2].charge += 1;
              at[i2].bond_type[0] = at[c].bond_type[k2] = BOND_TYPE_DOUBLE;
              at[i2].bond_stereo[0] = at[c].bond_stereo[k2] = 0;
              at[i2].chem_bonds_valence += 1;
              at[c].chem_bonds_valence += 1;
              if (bFixBug) at[c].charge -= 1;
              nc += 1;
            }
          }
          break;
        }
      }
    }
  }
  for (int i1 = 0; i1 < numAtoms; i1 += 1) {
    if (at[i1].radical == RADICAL_DOUBLET) {
      OnlyDoubletNeigh r = theOnlyDoubletNeigh(at, i1);
      if (r.neigh >= 0 && at[i1].bond_type[r.k1] <= BOND_TYPE_DOUBLE) {
        int i2b = r.neigh;
        at[i1].bond_type[r.k1] += 1;
        at[i1].chem_bonds_valence += 1;
        at[i2b].bond_type[r.k2] += 1;
        at[i2b].chem_bonds_valence += 1;
        at[i1].radical = 0;
        at[i2b].radical = 0;
      }
    }
  }
  nc += removeIonPairs(numAtoms, at);
  return nc;
}

/** the_only_doublet_neigh */
static OnlyDoubletNeigh theOnlyDoubletNeigh(const Atoms& at, int i1) {
  int numRad1 = 0, numRad2 = 0, k1 = -1, k2 = -1;
  const auto& a = at[i1];
  if (a.radical != RADICAL_DOUBLET) return OnlyDoubletNeigh{};
  for (int i = 0; i < a.valence; i += 1) {
    if (at[a.neighbor[i]].radical == RADICAL_DOUBLET) { numRad1 += 1; k1 = i; }
  }
  if (numRad1 == 1) {
    int neigh1 = a.neighbor[k1];
    const auto& b = at[neigh1];
    for (int i = 0; i < b.valence; i += 1) {
      if (at[b.neighbor[i]].radical == RADICAL_DOUBLET) { numRad2 += 1; k2 = i; }
    }
    if (numRad2 == 1) return OnlyDoubletNeigh{neigh1, k1, k2};
  }
  return OnlyDoubletNeigh{};
}

/** has_other_ion_in_sphere_2 */
static int hasOtherIonInSphere2(Atoms& at, int iat, int iatIonNeigh) {
  std::vector<int> q{iat};
  int nRet = 0;
  at[iat].cFlags = 1;
  int iq = 0;
  for (int dist = 1; dist <= 2; dist += 1) {
    for (int lenq2 = (int)q.size(); iq < lenq2; iq += 1) {
      int i = q[iq];
      for (int j = 0; j < at[i].valence; j += 1) {
        int neigh = at[i].neighbor[j];
        if (!at[neigh].cFlags && at[neigh].valence <= 3 && ionElGroup(at[neigh].el_number)) {
          q.push_back(neigh);
          at[neigh].cFlags = 1;
          if (neigh != iatIonNeigh && at[iatIonNeigh].charge == at[neigh].charge) nRet += 1;
        }
      }
    }
  }
  for (iq = 0; iq < (int)q.size(); iq += 1) at[q[iq]].cFlags = 0;
  return nRet;
}

/** nFindOneOM */
static int nFindOneOM(const Atoms& at, int atNo, std::vector<int>& ordOM, int numOM) {
  if (numOM == 1) return ordOM[0];
  if (numOM < 1) return -1;
  int numBest = 1;
  int nOM = at[atNo].neighbor[ordOM[0]];
  int bestValue = at[nOM].valence;
  for (int i = 1; i < numOM; i += 1) {
    nOM = at[atNo].neighbor[ordOM[i]];
    int cur = at[nOM].valence;
    int diff = cur - bestValue;
    if (diff < 0) { bestValue = cur; ordOM[0] = ordOM[i]; numBest = 1; }
    else if (diff == 0) ordOM[numBest++] = ordOM[i];
  }
  numOM = numBest;
  if (numOM == 1) return ordOM[0];
  numBest = 1;
  nOM = at[atNo].neighbor[ordOM[0]];
  bestValue = at[nOM].el_number;
  for (int i = 1; i < numOM; i += 1) {
    nOM = at[atNo].neighbor[ordOM[i]];
    int cur = at[nOM].el_number;
    int diff = cur - bestValue;
    if (diff < 0) { bestValue = cur; ordOM[0] = ordOM[i]; numBest = 1; }
    else if (diff == 0) ordOM[numBest++] = ordOM[i];
  }
  numOM = numBest;
  if (numOM == 1) return ordOM[0];
  if (at[nOM].valence > 1) return -1;
  numBest = 1;
  nOM = at[atNo].neighbor[ordOM[0]];
  bestValue = at[nOM].iso_atw_diff;
  for (int i = 1; i < numOM; i += 1) {
    nOM = at[atNo].neighbor[ordOM[i]];
    int cur = at[nOM].el_number;  // sic: the library compares el_number with iso_atw_diff
    int diff = cur - bestValue;
    if ((!cur && bestValue) || diff < 0) { bestValue = cur; ordOM[0] = ordOM[i]; numBest = 1; }
    else if (diff == 0) ordOM[numBest++] = ordOM[i];
  }
  numOM = numBest;
  if (numOM == 1) return ordOM[0];
  return ordOM[0];
}

/** bump the bond i1 of atom i and its twin on n; the twin's index */
static int twinIndex(const Atoms& at, int n, int i) { return isInTheList(at[n].neighbor, i, at[n].valence); }

/** remove_ion_pairs */
static int removeIonPairs(int numAtoms, Atoms& at) {
  int numChanges = 0;
  int n = 0, n2 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0;
  int numCII = 0, numCplus = 0, numCminus = 0, numNplus = 0, numNminus = 0, numOplus = 0, numOminus = 0, numAll;
  int numPIVplus = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    const auto& a = at[i];
    int chrg = a.charge;
    if (chrg == 1 || chrg == -1) {
      switch (ionElGroup(a.el_number)) {
        case EL_NUMBER_C: if (chrg > 0) numCplus += 1; else numCminus += 1; break;
        case EL_NUMBER_O: if (chrg > 0) numOplus += 1; else numOminus += 1; break;
        case EL_NUMBER_N:
          if (chrg > 0) numNplus += 1; else numNminus += 1;
          numPIVplus += (a.el_number != EL_NUMBER_N && chrg == 1 && a.valence == 4 && a.chem_bonds_valence == 4) ? 1 : 0;
          break;
        default: break;
      }
    } else if (!chrg && a.chem_bonds_valence + NUMH(at, i) == 2
               && getElValence(a.el_number, 0, 0) == 4 && ionElGroup(a.el_number) == EL_NUMBER_C) {
      numCII += 1;
    }
  }
  numAll = numCII + numCplus + numCminus + numNplus + numNminus + numOplus + numOminus;
  if (!numAll) return 0;
  for (int type = 1; type <= 18; type += 1) {
    if (type == 1) {
      for (int i = 0; i < numAtoms && numNplus > 0 && numOminus > 0; i += 1) {
        if (at[i].charge == 1 && nNoMetalNumBonds(at, i) == 3 && nNoMetalBondsValence(at, i) == 4
            && ionElGroup(at[i].el_number) == EL_NUMBER_N) {
          int numOM = 0, numO = 0, numOother = 0;
          std::vector<int> ordOM(3, 0);
          for (i1 = 0; i1 < at[i].valence; i1 += 1) {
            n = at[i].neighbor[i1];
            if (nNoMetalNumBonds(at, n) == 1 && numOfH(at, n) == 0 && ionElGroup(at[n].el_number) == EL_NUMBER_O) {
              if (at[i].bond_type[i1] == BOND_TYPE_SINGLE && at[n].charge == -1) ordOM[numOM++] = i1;
              else if (at[n].bond_type[0] == BOND_TYPE_DOUBLE && at[n].charge == 0) numO += 1;
              else numOother += 1;
            }
          }
          if (numOM > 0 && numO > 0 && !numOother && (i1 = nFindOneOM(at, i, ordOM, numOM)) >= 0) {
            n = at[i].neighbor[i1];
            i2 = twinIndex(at, n, i);
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].charge -= 1; at[n].charge += 1;
            at[i].radical = 0; at[n].radical = 0;
            numChanges += 1; numNplus -= 1; numOminus -= 1; numAll -= 2;
          }
        }
      }
      for (int i = 0; i < numAtoms && numPIVplus > 0 && numOminus > 0; i += 1) {
        if (at[i].charge == 1 && nNoMetalNumBonds(at, i) == 4 && nNoMetalBondsValence(at, i) == 4
            && at[i].el_number != EL_NUMBER_N && ionElGroup(at[i].el_number) == EL_NUMBER_N) {
          int numOM = 0;
          std::vector<int> ordOM(4, 0);
          for (i1 = 0; i1 < at[i].valence; i1 += 1) {
            n = at[i].neighbor[i1];
            if (nNoMetalNumBonds(at, n) == 1 && numOfH(at, n) == 0 && ionElGroup(at[n].el_number) == EL_NUMBER_O) {
              if (at[i].bond_type[i1] == BOND_TYPE_SINGLE && at[n].charge == -1) ordOM[numOM++] = i1;
            }
          }
          if (numOM > 0 && (i1 = nFindOneOM(at, i, ordOM, numOM)) >= 0) {
            n = at[i].neighbor[i1];
            i2 = twinIndex(at, n, i);
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].charge -= 1; at[n].charge += 1;
            at[i].radical = 0; at[n].radical = 0;
            numChanges += 1; numNplus -= 1; numOminus -= 1; numPIVplus -= 1; numAll -= 2;
          }
        }
      }
    }
    if (type >= 2 && type <= 9) {
      for (int i = 0; i < numAtoms && numAll > 0; i += 1) {
        if (at[i].charge == 0 && nNoMetalNumBonds(at, i) == 1 && nNoMetalBondsValence(at, i) == 2
            && numOfH(at, i) == 0 && ionElGroup(at[i].el_number) == EL_NUMBER_O
            && (i1 = nNoMetalNeighIndex(at, i)) >= 0 && at[i].bond_type[i1] <= BOND_TYPE_TRIPLE) {
          n = at[i].neighbor[i1];
          if (type == 2 && numCII > 0) {
            if (at[n].charge == 0 && nNoMetalNumBonds(at, n) == 2 && nNoMetalBondsValence(at, n) == 3
                && numOfH(at, n) == 0 && ionElGroup(at[n].el_number) == EL_NUMBER_N
                && (i2 = nNoMetalOtherNeighIndex(at, n, i)) >= 0 && at[n].bond_type[i2] <= BOND_TYPE_TRIPLE) {
              n2 = at[n].neighbor[i2];
              if (at[n2].charge == 0 && at[n2].valence == 2 && at[n2].chem_bonds_valence == 2
                  && numOfH(at, n2) == 0 && ionElGroup(at[n2].el_number) == EL_NUMBER_C) {
                i3 = at[n2].neighbor[0] != n ? 1 : 0;
                at[n].chem_bonds_valence = 5;
                at[n2].chem_bonds_valence = 4;
                at[n].bond_type[i2] = BOND_TYPE_TRIPLE;
                at[n2].bond_type[i3] = BOND_TYPE_TRIPLE;
                at[n2].radical = 0;
                numChanges += 1; numCII -= 1; numAll -= 1;
                continue;
              }
            }
          }
          if (type == 3 && numOplus > 0 && numCminus > 0) {
            if (at[n].charge == 1 && nNoMetalNumBonds(at, n) == 2 && nNoMetalBondsValence(at, n) == 3
                && numOfH(at, n) == 0 && ionElGroup(at[n].el_number) == EL_NUMBER_O
                && (i2 = nNoMetalOtherNeighIndex(at, n, i)) >= 0 && at[n].bond_type[i2] <= BOND_TYPE_TRIPLE) {
              n2 = at[n].neighbor[i2];
              if (at[n2].charge == -1 && nNoMetalNumBonds(at, n2) <= 3
                  && nNoMetalBondsValence(at, n2) + NUMH(at, n2) == 3 && ionElGroup(at[n2].el_number) == EL_NUMBER_C) {
                i3 = at[n2].neighbor[0] != n ? 1 : 0;
                at[n].charge -= 1; at[n2].charge += 1;
                at[n].chem_bonds_valence += 1; at[n2].chem_bonds_valence += 1;
                at[n].bond_type[i2] = BOND_TYPE_DOUBLE;
                at[n2].bond_type[i3] = BOND_TYPE_DOUBLE;
                numChanges += 1; numOplus -= 1; numCminus -= 1; numAll -= 2;
                continue;
              }
            }
          }
        } else if (at[i].charge == -1 && numOminus + numNminus > 0 && numNplus + numOplus + numCplus > 0
                   && nNoMetalNumBonds(at, i) == 1 && nNoMetalBondsValence(at, i) == 1 && numOfH(at, i) == 0
                   && ionElGroup(at[i].el_number) == EL_NUMBER_O
                   && (i1 = nNoMetalNeighIndex(at, i)) >= 0 && at[i].bond_type[i1] <= BOND_TYPE_TRIPLE) {
          n = at[i].neighbor[i1];
          if (type == 4 && numOminus > 0 && numNplus > 0
              && at[n].charge == 1 && nNoMetalNumBonds(at, n) <= 3 && nNoMetalBondsValence(at, n) == 4
              && numOfH(at, n) == 0 && ionElGroup(at[n].el_number) == EL_NUMBER_N) {
            i2 = twinIndex(at, n, i);
            at[i].charge += 1; at[n].charge -= 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            numChanges += 1; numOminus -= 1; numNplus -= 1; numAll -= 2;
            continue;
          }
          if (type == 5 && numOminus > 0 && numOplus > 0
              && at[n].charge == 1 && nNoMetalNumBonds(at, n) <= 3 && nNoMetalBondsValence(at, n) == 3
              && numOfH(at, n) == 0 && ionElGroup(at[n].el_number) == EL_NUMBER_O) {
            i2 = twinIndex(at, n, i);
            at[i].charge += 1; at[n].charge -= 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            numChanges += 1; numOminus -= 1; numOplus -= 1; numAll -= 2;
            continue;
          }
          if (type == 6 && numOminus > 0 && numCplus > 0
              && at[n].charge == 0 && nNoMetalNumBonds(at, n) == 2 && nNoMetalBondsValence(at, n) == 2
              && numOfH(at, n) == 0 && ionElGroup(at[n].el_number) == EL_NUMBER_O
              && (i2 = nNoMetalOtherNeighIndex(at, n, i)) >= 0 && at[n].bond_type[i2] <= BOND_TYPE_TRIPLE) {
            n2 = at[n].neighbor[i2];
            if (at[n2].charge == 1 && nNoMetalNumBonds(at, n2) <= 3
                && nNoMetalBondsValence(at, n2) + NUMH(at, n2) == 3 && ionElGroup(at[n2].el_number) == EL_NUMBER_C) {
              i3 = twinIndex(at, n2, n);
              i4 = twinIndex(at, n, i);
              at[i].charge += 1; at[n2].charge -= 1;
              at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 2; at[n2].chem_bonds_valence += 1;
              at[i].bond_type[i1] = BOND_TYPE_DOUBLE;
              at[n].bond_type[i4] = BOND_TYPE_DOUBLE;
              at[n].bond_type[i2] = BOND_TYPE_DOUBLE;
              at[n2].bond_type[i3] = BOND_TYPE_DOUBLE;
              numChanges += 1; numOminus -= 1; numCplus -= 1; numAll -= 2;
              continue;
            }
          }
        } else if (at[i].charge == -1 && numNminus > 0 && numNplus + numOplus + numCplus > 0
                   && nNoMetalNumBonds(at, i) == 1 && nNoMetalBondsValence(at, i) + NUMH(at, i) == 2
                   && ionElGroup(at[i].el_number) == EL_NUMBER_N
                   && (i1 = nNoMetalNeighIndex(at, i)) >= 0 && at[i].bond_type[i1] <= BOND_TYPE_TRIPLE) {
          n = at[i].neighbor[i1 = 0];
          if (type == 7 && numNplus > 0
              && at[n].charge == 1 && nNoMetalNumBonds(at, n) <= 3 && nNoMetalBondsValence(at, n) == 4
              && numOfH(at, n) == 0 && ionElGroup(at[n].el_number) == EL_NUMBER_N) {
            i2 = twinIndex(at, n, i);
            at[i].charge += 1; at[n].charge -= 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            numChanges += 1; numNminus -= 1; numNplus -= 1; numAll -= 2;
            continue;
          }
          if (type == 8 && numOplus > 0
              && at[n].charge == 1 && nNoMetalNumBonds(at, n) == 2 && nNoMetalBondsValence(at, n) == 3
              && numOfH(at, n) == 0 && ionElGroup(at[n].el_number) == EL_NUMBER_O) {
            i2 = twinIndex(at, n, i);
            at[i].charge += 1; at[n].charge -= 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            numChanges += 1; numNminus -= 1; numOplus -= 1; numAll -= 2;
            continue;
          }
          if (type == 9 && numCplus > 0
              && at[n].charge == 1 && at[n].valence == 2 && at[n].chem_bonds_valence == 3
              && numOfH(at, n) == 0 && ionElGroup(at[n].el_number) == EL_NUMBER_C) {
            i2 = twinIndex(at, n, i);
            at[i].charge += 1; at[n].charge -= 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            numChanges += 1; numNminus -= 1; numCplus -= 1; numAll -= 2;
            continue;
          }
        }
      }
    }
    if (type >= 10 && type <= 15) {
      for (int i = 0; i < numAtoms && numAll > 0; i += 1) {
        if (at[i].charge == 1 && numNplus + numOplus > 0 && numCminus + numNminus > 0
            && nNoMetalNumBonds(at, i) <= 4 && nNoMetalBondsValence(at, i) == 4 && numOfH(at, i) == 0
            && ionElGroup(at[i].el_number) == EL_NUMBER_N) {
          if (type == 10 && numNplus > 0 && numCminus > 0) {
            int numNeigh = 0, posNeigh = -1;
            for (i1 = 0; i1 < at[i].valence; i1 += 1) {
              n = at[i].neighbor[i1];
              if (at[n].charge == -1 && at[n].valence <= 3 && at[n].chem_bonds_valence + NUMH(at, n) == 3
                  && at[i].bond_type[i1] == BOND_TYPE_SINGLE && ionElGroup(at[n].el_number) == EL_NUMBER_C) {
                numNeigh += 1; posNeigh = i1;
              }
            }
            i1 = posNeigh;
            if (numNeigh == 1 && at[i].bond_type[i1] <= BOND_TYPE_TRIPLE
                && !hasOtherIonNeigh(at, i, n = at[i].neighbor[i1]) && !hasOtherIonNeigh(at, n, i)) {
              i2 = twinIndex(at, n, i);
              at[i].charge -= 1; at[n].charge += 1;
              at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
              at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
              numChanges += 1; numCminus -= 1; numNplus -= 1; numAll -= 2;
              continue;
            }
          }
          if (type == 11 && numNplus > 0 && numCminus > 0) {
            int numNeigh = 0, posNeigh = -1;
            for (i1 = 0; i1 < at[i].valence; i1 += 1) {
              n = at[i].neighbor[i1];
              if (at[n].charge == -1 && at[n].valence <= 3 && at[n].chem_bonds_valence + NUMH(at, n) == 3
                  && at[i].bond_type[i1] == BOND_TYPE_DOUBLE && ionElGroup(at[n].el_number) == EL_NUMBER_C) {
                numNeigh += 1; posNeigh = i1;
              }
            }
            if (numNeigh == 1 && !hasOtherIonNeigh(at, i, n = at[i].neighbor[i1 = posNeigh]) && !hasOtherIonNeigh(at, n, i)) {
              i2 = twinIndex(at, n, i);
              at[i].charge -= 1; at[n].charge += 1;
              at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
              at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
              numChanges += 1; numCminus -= 1; numNplus -= 1; numAll -= 2;
              continue;
            }
          }
          if (type == 12 && numNplus > 0 && numNminus > 0) {
            int numNeigh = 0, posNeigh = -1;
            for (i1 = 0; i1 < at[i].valence; i1 += 1) {
              n = at[i].neighbor[i1];
              if (at[n].charge == -1 && nNoMetalNumBonds(at, n) <= 2 && nNoMetalBondsValence(at, n) + NUMH(at, n) == 2
                  && at[i].bond_type[i1] == BOND_TYPE_SINGLE && ionElGroup(at[n].el_number) == EL_NUMBER_N) {
                numNeigh += 1; posNeigh = i1;
              }
            }
            if (numNeigh == 1 && !hasOtherIonNeigh(at, i, n = at[i].neighbor[i1 = posNeigh]) && !hasOtherIonNeigh(at, n, i)) {
              i2 = twinIndex(at, n, i);
              at[i].charge -= 1; at[n].charge += 1;
              at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
              at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
              numChanges += 1; numNminus -= 1; numNplus -= 1; numAll -= 2;
              continue;
            }
          }
        } else if (at[i].charge == 1 && numOplus > 0 && numCminus + numNminus > 0
                   && nNoMetalNumBonds(at, i) <= 3 && nNoMetalBondsValence(at, i) == 3 && numOfH(at, i) == 0
                   && ionElGroup(at[i].el_number) == EL_NUMBER_O) {
          struct Arm { int tp, bt, grp; char cnt; };
          const Arm arms[3] = {{13, BOND_TYPE_SINGLE, EL_NUMBER_C, 'C'}, {14, BOND_TYPE_DOUBLE, EL_NUMBER_C, 'C'},
                               {15, BOND_TYPE_SINGLE, EL_NUMBER_N, 'N'}};
          for (const Arm& arm : arms) {
            int tp = arm.tp, bt = arm.bt, grp = arm.grp;
            char cnt = arm.cnt;
            if (type != tp) continue;
            if (cnt == 'C' ? !(numCminus > 0) : !(numNminus > 0)) continue;
            int numNeigh = 0, posNeigh = -1;
            for (i1 = 0; i1 < at[i].valence; i1 += 1) {
              n = at[i].neighbor[i1];
              bool ok = cnt == 'C'
                ? (at[n].charge == -1 && at[n].valence <= 3 && at[n].chem_bonds_valence + NUMH(at, n) == 3
                   && at[i].bond_type[i1] == bt && ionElGroup(at[n].el_number) == grp)
                : (at[n].charge == -1 && nNoMetalNumBonds(at, n) <= 2 && nNoMetalBondsValence(at, n) + NUMH(at, n) == 2
                   && at[i].bond_type[i1] == bt && ionElGroup(at[n].el_number) == grp);
              if (ok) { numNeigh += 1; posNeigh = i1; }
            }
            if (numNeigh == 1 && !hasOtherIonNeigh(at, i, n = at[i].neighbor[i1 = posNeigh]) && !hasOtherIonNeigh(at, n, i)) {
              i2 = twinIndex(at, n, i);
              at[i].charge -= 1; at[n].charge += 1;
              at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
              at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
              numChanges += 1;
              if (cnt == 'C') numCminus -= 1; else numNminus -= 1;
              numOplus -= 1; numAll -= 2;
              break;  // continue (to the next atom)
            }
          }
        }
      }
    }
    if (type == 16 && numCplus > 0 && numNminus > 0) {
      int m[2] = {0, 0}, j[2] = {0, 0};
      for (int i = 0; i < numAtoms; i += 1) {
        if (at[i].charge == 0 && nNoMetalNumBonds(at, i) == 2 && nNoMetalBondsValence(at, i) == 2
            && numOfH(at, i) == 0
            && (j[0] = nNoMetalNeighIndex(at, i)) >= 0
            && at[m[0] = at[i].neighbor[j[0]]].charge
            && (j[1] = nNoMetalOtherNeighIndex(at, i, m[0])) >= 0
            && at[m[0]].charge + at[m[1] = at[i].neighbor[j[1]]].charge == 0
            && nNoMetalBondsValence(at, m[0]) + nNoMetalBondsValence(at, m[1]) <= 5
            && ionElGroup(at[i].el_number) == EL_NUMBER_O) {
          int nN = -1, nC = -1, iC = -1;
          for (int k = 0; k < 2; k += 1) {
            n = m[k];
            if (at[n].charge == -1 && nNoMetalNumBonds(at, n) + NUMH(at, n) == 2 && ionElGroup(at[n].el_number) == EL_NUMBER_N) nN = n;
            else if (at[n].charge == 1 && at[n].chem_bonds_valence + NUMH(at, n) == 3 && ionElGroup(at[n].el_number) == EL_NUMBER_C) { nC = n; iC = k; }
          }
          if (nC < 0 || nN < 0 || hasOtherIonInSphere2(at, nC, nN) || hasOtherIonInSphere2(at, nN, nC)) continue;
          for (int k = 0; k < 2; k += 1) {
            n = k ? nC : nN;
            i1 = k ? j[iC] : j[1 - iC];
            i2 = twinIndex(at, n, i);
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[n].charge += k ? -1 : 1;
          }
          numChanges += 1; numNminus -= 1; numCplus -= 1; numAll -= 2;
        }
      }
    }
    if (type == 17 && numCplus > 0 && numCminus > 0) {
      int m[3] = {0, 0, 0}, c[3] = {0, 0, 0}, j[3] = {0, 0, 0};
      for (int i = 0; i < numAtoms; i += 1) {
        if (at[i].charge == 0 && nNoMetalNumBonds(at, i) == 3 && nNoMetalBondsValence(at, i) == 3
            && numOfH(at, i) == 0
            && (j[0] = nNoMetalNeighIndex(at, i)) >= 0
            && (j[1] = nNoMetalOtherNeighIndex(at, i, m[0] = at[i].neighbor[j[0]])) >= 0
            && (j[2] = nNoMetalOtherNeighIndex2(at, i, m[0], m[1] = at[i].neighbor[j[1]])) >= 0
            && 1 == (!(c[0] = at[m[0]].charge) ? 1 : 0) + (!(c[1] = at[m[1]].charge) ? 1 : 0)
                    + (!(c[2] = at[m[2] = at[i].neighbor[j[2]]].charge) ? 1 : 0)
            && c[0] + c[1] + c[2] == 0
            && 2 == ((3 == (c[0] ? at[m[0]].chem_bonds_valence + NUMH(at, m[0]) : 0)) ? 1 : 0)
                    + ((3 == (c[1] ? at[m[1]].chem_bonds_valence + NUMH(at, m[1]) : 0)) ? 1 : 0)
                    + ((3 == (c[2] ? at[m[2]].chem_bonds_valence + NUMH(at, m[2]) : 0)) ? 1 : 0)
            && ionElGroup(at[i].el_number) == EL_NUMBER_N) {
          int nCp = -1, nCm = -1, iCp = -1, iCm = -1;
          for (int k = 0; k < 3; k += 1) {
            if (c[k]) {
              n = m[k];
              if (at[n].charge == -1 && ionElGroup(at[n].el_number) == EL_NUMBER_C) { nCm = n; iCm = k; }
              else if (at[n].charge == 1 && ionElGroup(at[n].el_number) == EL_NUMBER_C) { nCp = n; iCp = k; }
            }
          }
          if (nCp < 0 || nCm < 0 || hasOtherIonInSphere2(at, nCp, nCm) || hasOtherIonInSphere2(at, nCm, nCp)) continue;
          for (int k = 0; k < 2; k += 1) {
            n = k ? nCp : nCm;
            i1 = k ? j[iCp] : j[iCm];
            i2 = twinIndex(at, n, i);
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[n].charge += k ? -1 : 1;
          }
          numChanges += 1; numCminus -= 1; numCplus -= 1; numAll -= 2;
        }
      }
    }
    if (type == 18 && ((numCplus > 0 && numCminus > 0) || numCII > 0)) {
      int m[2] = {0, 0}, v[2] = {0, 0}, j[2] = {0, 0};
      for (int i = 0; i < numAtoms; i += 1) {
        if (at[i].charge == 0 && nNoMetalNumBonds(at, i) == 2 && nNoMetalBondsValence(at, i) == 3
            && numOfH(at, i) == 0
            && (j[0] = nNoMetalNeighIndex(at, i)) >= 0
            && (j[1] = nNoMetalOtherNeighIndex(at, i, m[0] = at[i].neighbor[j[0]])) >= 0
            && at[m[0]].charge + at[m[1] = at[i].neighbor[j[1]]].charge == 0
            && 6 == (v[0] = at[m[0]].chem_bonds_valence + NUMH(at, m[0])) + (v[1] = at[m[1]].chem_bonds_valence + NUMH(at, m[1]))
            && std::abs(v[0] - v[1]) <= 2
            && ionElGroup(at[i].el_number) == EL_NUMBER_N
            && ionElGroup(at[m[0]].el_number) == EL_NUMBER_C
            && ionElGroup(at[m[1]].el_number) == EL_NUMBER_C) {
          int nCp = -1, nCm = -1, iCp = -1, iCm = -1;
          for (int k = 0; k < 2; k += 1) {
            n = m[k];
            if (v[k] == 4 || (v[k] == 3 && at[i].bond_type[j[k]] == BOND_TYPE_SINGLE)) { nCm = n; iCm = k; }
            else if (v[k] == 2 || (v[k] == 3 && at[i].bond_type[j[k]] == BOND_TYPE_DOUBLE)) { nCp = n; iCp = k; }
          }
          if (nCp < 0 || nCm < 0 || at[nCp].valence + NUMH(at, nCp) != 2) continue;
          if (v[iCp] == 2 || !at[nCp].charge) {
            if (at[nCp].valence == 2) {
              int k = at[nCp].neighbor[at[nCp].neighbor[0] == i ? 1 : 0];
              if (ionElGroup(at[k].el_number) == EL_NUMBER_N) continue;
            }
          } else if (at[nCp].charge) {
            if (hasOtherIonInSphere2(at, nCp, nCm) || hasOtherIonInSphere2(at, nCm, nCp)) continue;
          } else {
            continue;
          }
          if (at[nCp].charge) { numCminus -= 1; numCplus -= 1; numAll -= 2; }
          else { numCII -= 1; numAll -= 1; }
          for (int k = 0; k < 2; k += 1) {
            n = k ? nCp : nCm;
            i3 = k ? iCp : iCm;
            i1 = j[i3];
            if (v[i3] < 4) {
              int delta = 4 - v[i3];
              i2 = twinIndex(at, n, i);
              at[i].bond_type[i1] += delta; at[n].bond_type[i2] += delta;
              at[i].chem_bonds_valence += delta; at[n].chem_bonds_valence += delta;
              at[n].charge = 0;
              at[n].radical = 0;
            }
          }
          at[i].charge = 0;
          at[i].radical = 0;
          numChanges += 1;
        }
      }
    }
  }
  (void)n2; (void)i4;
  return numChanges;
}

/** bIsAmmoniumSalt */
static int bIsAmmoniumSalt(const Atoms& at, int i) { return ammoniumSaltInfo(at, i).ok; }

/** bIsMetalSalt */
static int bIsMetalSalt(const Atoms& at, int i) {
  int type, val;
  int bDisconnect = 1;
  if (!(val = at[i].valence) || !(type = getElType(at[i].el_number)) || !(type & IS_METAL)) {
    bDisconnect = 0;
  } else if (at[i].num_H) {
    bDisconnect = 0;
  } else if ((at[i].charge == 0
              && (((type & 1) && val == getElValence(at[i].el_number, 0, 0))
                  || ((type & 2) && val == getElValence(at[i].el_number, 0, 1))))
             || (at[i].charge > 0 && (type & 1) && val == getElValence(at[i].el_number, at[i].charge, 0))) {
    // accept
  } else {
    bDisconnect = 0;
  }
  if (bDisconnect) {
    for (int k = 0; k < at[i].valence; k += 1) {
      int iO = at[i].neighbor[k];
      if ((at[iO].el_number == EL_NUMBER_F || at[iO].el_number == EL_NUMBER_CL
           || at[iO].el_number == EL_NUMBER_BR || at[iO].el_number == EL_NUMBER_I)
          && at[iO].valence == 1 && at[iO].chem_bonds_valence == 1
          && !at[iO].charge && !(at[iO].radical && at[iO].radical != RADICAL_SINGLET) && !NUMH(at, iO)) {
        // halide
      } else {
        if (at[iO].el_number != EL_NUMBER_O || NUMH(at, iO) || at[iO].valence != 2 || at[iO].charge
            || (at[iO].radical && at[iO].radical != RADICAL_SINGLET)
            || at[iO].valence != at[iO].chem_bonds_valence) {
          bDisconnect = 0; break;
        }
        int iC = at[iO].neighbor[at[iO].neighbor[0] == i ? 1 : 0];
        if (at[iC].el_number != EL_NUMBER_C || at[iC].num_H || at[iC].chem_bonds_valence != 4
            || at[iC].charge || (at[iC].radical && at[iC].radical != RADICAL_SINGLET)
            || at[iC].valence == at[iC].chem_bonds_valence) {
          bDisconnect = 0; break;
        }
        int j = 0;
        for (; j < at[iC].valence; j += 1) if (at[at[iC].neighbor[j]].el_number == EL_NUMBER_H) break;
        if (j != at[iC].valence) { bDisconnect = 0; break; }
      }
    }
  }
  return bDisconnect;
}

/** DisconnectSalts( , 0): whether a salt bond would be disconnected */
static int disconnectSaltsCount(const Atoms& at, int numAt) {
  int numChanges = 0;
  for (int i = 0; i < numAt; i += 1) {
    int val = at[i].valence;
    if (!val || val != at[i].chem_bonds_valence || (at[i].radical && at[i].radical != RADICAL_SINGLET)) continue;
    if (bIsAmmoniumSalt(at, i)) numChanges += 1;
    else if (bIsMetalSalt(at, i)) numChanges += 1;
  }
  return numChanges;
}

/** bIsMetalToDisconnect, bCheckMetalValence = 0 (the standard flags) */
static int bIsMetalToDisconnect(const Atoms& at, int i) {
  int type = getElType(at[i].el_number);
  if (!type || !(type & IS_METAL)) return 0;
  int atValence = NUMH(at, i) + at[i].chem_bonds_valence;
  if (!atValence) return 0;
  return 1;
}

/** bMayDisconnectMetals: the number of metals DisconnectMetals would cut out */
static int bMayDisconnectMetals(const Atoms& at, int numAt) {
  int numChanges = 0;
  for (int i = 0; i < numAt; i += 1) {
    int val = at[i].valence;
    if (!val && !NUMH(at, i)) continue;
    bool bRadOrMultBonds = val == 0 || val != at[i].chem_bonds_valence
      || (at[i].radical && at[i].radical != RADICAL_SINGLET);
    if (!bRadOrMultBonds && bIsAmmoniumSalt(at, i)) {
      // nothing
    } else if (!bRadOrMultBonds && bIsMetalSalt(at, i)) {
      // nothing
    } else if (bIsMetalToDisconnect(at, i) == 1) {
      numChanges += 1;
    }
  }
  return numChanges;
}

/** MarkDisconnectedComponents( , 0): at[].component and the atom count per component */
static MarkedComponents markDisconnectedComponents(Atoms& at, int numAt) {
  int stkBuf[3 * 128];
  std::vector<int> stkVec;
  int* base = stkBuf;
  if (numAt > 128) { stkVec.resize((size_t)numAt * 3u); base = stkVec.data(); }
  std::fill_n(base, (size_t)numAt * 3u, 0);
  int* nNewCompNumber = base;
  int* nPrevAtom = base + numAt;
  int* iNeigh = base + 2 * numAt;
  int numComponents = 0;
  for (int j = 0; j < numAt; j += 1) {
    if (!nNewCompNumber[j]) {
      int curAt = j;
      int curNeqFst = 1;
      numComponents += 1;
      const int fstAt = curAt;
      nNewCompNumber[fstAt] = numComponents;
      do {
        if (iNeigh[curAt] < at[curAt].valence) {
          int nxtAt = at[curAt].neighbor[iNeigh[curAt]];
          iNeigh[curAt] += 1;
          if (!nNewCompNumber[nxtAt]) {
            nNewCompNumber[nxtAt] = numComponents;
            nPrevAtom[nxtAt] = curAt;
            curAt = nxtAt;
          }
        } else if (curAt == fstAt) {
          curNeqFst = 0;
        } else {
          curAt = nPrevAtom[curAt];
        }
      } while (curNeqFst);
    }
  }
  if (numComponents == 1) {
    for (int j = 0; j < numAt; j += 1) at[j].component = 1;
    MarkedComponents r;
    r.numComponents = 1;
    r.nCurAtLen.assign(1, numAt);
    return r;
  }
  std::vector<std::array<int, 3>> componentNbr(numComponents);
  for (int i = 0; i < numComponents; i += 1) componentNbr[i] = {0, i, 0};
  for (int j = 0; j < numAt; j += 1) componentNbr[nNewCompNumber[j] - 1][0] += 1;
  // qsort with cmp_components: size descending, then the first index; a total order
  std::vector<std::array<int, 3>> sorted = componentNbr;
  std::stable_sort(sorted.begin(), sorted.end(), [](const std::array<int, 3>& a, const std::array<int, 3>& b) {
    int c = (b[0] - a[0]) ? (b[0] - a[0]) : (a[1] - b[1]);
    return c < 0;
  });
  std::vector<int> nCurAtLen(numComponents, 0);
  for (int i = 0; i < numComponents; i += 1) {
    nCurAtLen[i] = sorted[i][0];
    componentNbr[sorted[i][1]][2] = i + 1;
  }
  for (int j = 0; j < numAt; j += 1) {
    at[j].component = componentNbr[nNewCompNumber[j] - 1][2];
  }
  MarkedComponents r;
  r.numComponents = numComponents;
  r.nCurAtLen = std::move(nCurAtLen);
  return r;
}

/** ExtractConnectedComponent */
static Atoms extractConnectedComponent(const Atoms& at, int numAt, int componentNumber) {
  int cnt = 0;
  for (int i = 0; i < numAt; i += 1) if (at[i].component == componentNumber) ++cnt;
  int numBuf[128];
  std::vector<int> numVec;
  int* number = numBuf;
  if (numAt > 128) { numVec.resize((size_t)numAt); number = numVec.data(); }
  std::fill_n(number, numAt, 0);
  Atoms out;
  out.reserve(cnt);
  for (int i = 0; i < numAt; i += 1) {
    if (at[i].component == componentNumber) {
      number[i] = (int)out.size();
      out.push_back(cloneAtom(at[i]));
    }
  }
  for (int i = 0; i < (int)out.size(); i += 1) {
    out[i].orig_compt_at_numb = i + 1;
    for (int j = 0; j < out[i].valence; j += 1) out[i].neighbor[j] = number[out[i].neighbor[j]];
  }
  return out;
}

/** bNumHeterAtomHasIsotopicH (its is_H latch is the library's) */
static int bNumHeterAtomHasIsotopicH(const Atoms& atom, int numAtoms) {
  int isH = 0, numIsoH = 0, numIsoAtoms = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    const auto& at = atom[i];
    numIsoAtoms += (at.iso_atw_diff != 0 || NUM_ISO_H(atom, i)) ? 1 : 0;
    switch (at.el_number) {
      case EL_NUMBER_H: case EL_NUMBER_C: case EL_NUMBER_N: case EL_NUMBER_P: case EL_NUMBER_O: case EL_NUMBER_S:
      case EL_NUMBER_SE: case EL_NUMBER_TE: case EL_NUMBER_F: case EL_NUMBER_CL: case EL_NUMBER_BR: case EL_NUMBER_I:
        break;
      default: continue;
    }
    if (std::abs(at.charge) > 1 || (at.radical && at.radical != RADICAL_SINGLET)) continue;
    int val = -1;
    switch (at.el_number) {
      case EL_NUMBER_N: case EL_NUMBER_P: val = 3 + at.charge; break;
      case EL_NUMBER_O: case EL_NUMBER_S: case EL_NUMBER_SE: case EL_NUMBER_TE: val = 2 + at.charge; break;
      case EL_NUMBER_F: case EL_NUMBER_CL: case EL_NUMBER_BR: case EL_NUMBER_I: if (at.charge == 0) val = 1; break;
      case EL_NUMBER_H: if (at.valence == 0 && at.charge == 1) { isH = 1; val = 0; } break;
      default: break;
    }
    if (val < 0) continue;
    if (val != at.chem_bonds_valence + NUMH(atom, i)) continue;
    int bAccept, curNumIsoH;
    if (isH) {
      bAccept = 1;
      curNumIsoH = at.iso_atw_diff != 0 ? 1 : 0;
    } else {
      curNumIsoH = 0;
      bAccept = 1;
      for (int j = 0; j < at.valence && bAccept; j += 1) {
        const auto& at2 = atom[at.neighbor[j]];
        if ((at2.charge && at.charge) || (at2.radical && at2.radical != RADICAL_SINGLET)) { bAccept = 0; break; }
        else if (at2.el_number == EL_NUMBER_H && at2.valence == 1 && at2.iso_atw_diff) curNumIsoH += 1;
      }
      if (bAccept) {
        numIsoAtoms -= curNumIsoH;
        curNumIsoH += NUM_ISO_H(atom, i);
      }
    }
    numIsoH += (bAccept && curNumIsoH) ? 1 : 0;
  }
  return (numIsoH ? 1 : 0) | (numIsoAtoms ? 2 : 0);
}

// ---------------------------------------------------------------------------
// p2b-disconnect.js: strutil.c salt and metal disconnection
// ---------------------------------------------------------------------------

/** RemoveInpAtBond (no 0D stereo is handed over, so its parity bookkeeping is idle) */
static int removeInpAtBond(Atoms& atom, int iat, int k) {
  InpAtom& at = atom[iat];
  int val = at.valence - 1;
  if (val < 0) return 0;
  int bond = at.bond_type[k];
  if (bond > BOND_TYPE_TRIPLE) bond = BOND_TYPE_SINGLE;
  if (at.sb_parity[0]) fail("inchi-norm: stereo bond parity on a disconnected bond is not ported");
  for (int m = k; m < val; m += 1) {
    at.neighbor[m] = at.neighbor[m + 1];
    at.bond_stereo[m] = at.bond_stereo[m + 1];
    at.bond_type[m] = at.bond_type[m + 1];
  }
  at.neighbor[val] = 0;
  at.bond_stereo[val] = 0;
  at.bond_type[val] = 0;
  at.valence = val;
  at.chem_bonds_valence -= bond;
  return 1;
}

/** DisconnectInpAtBond (nOldCompNumber belongs to the reconnected layer, which standard InChI omits) */
static int disconnectInpAtBond(Atoms& at, int iat, int neighOrd) {
  int ret = 0;
  int neigh = at[iat].neighbor[neighOrd];
  int i = 0;
  for (; i < at[neigh].valence; i += 1) if (at[neigh].neighbor[i] == iat) break;
  if (i < at[neigh].valence) {
    ret += removeInpAtBond(at, iat, neighOrd);
    ret += removeInpAtBond(at, neigh, i);
  }
  return ret == 2 ? 1 : 0;
}

/** DisconnectMetalSalt */
static int disconnectMetalSalt(Atoms& at, int i) {
  int k = 0;
  for (; k < at[i].valence; k += 1) {
    int iO = at[i].neighbor[k];
    if (at[iO].valence == 2) {
      if (at[iO].neighbor[0] == i) {
        at[iO].neighbor[0] = at[iO].neighbor[1];
        at[iO].bond_stereo[0] = at[iO].bond_stereo[1];
        at[iO].bond_type[0] = at[iO].bond_type[1];
      }
      at[iO].neighbor[1] = 0;
      at[iO].bond_stereo[1] = 0;
      at[iO].bond_type[1] = 0;
    } else {
      at[iO].neighbor[0] = 0;
      at[iO].bond_stereo[0] = 0;
      at[iO].bond_type[0] = 0;
    }
    at[iO].charge = -1;
    at[iO].valence -= 1;
    at[iO].chem_bonds_valence -= 1;
    at[i].neighbor[k] = 0;
    at[i].bond_stereo[k] = 0;
    at[i].bond_type[k] = 0;
    at[i].charge += 1;
  }
  at[i].valence = 0;
  at[i].chem_bonds_valence = 0;
  return k;
}

/** bIsAmmoniumSalt with its outputs: { ok, iO, k, numExplicitH } */
static AmmoniumSaltInfo ammoniumSaltInfo(const Atoms& at, int i) {
  AmmoniumSaltInfo r;
  if (at[i].el_number != EL_NUMBER_N) return r;
  int val = at[i].valence;
  int numH = at[i].num_H + NUM_ISO_H(at, i);
  int bDisconnect = 1;
  if (val + numH != 5) return r;
  int numO = 0;
  for (int j = 0; j < val; j += 1) {
    int neigh = at[i].neighbor[j];
    const InpAtom& n = at[neigh];
    if (n.num_H || (n.charge && (n.el_number != EL_NUMBER_O || n.charge + at[i].charge))
        || (n.radical && n.radical != RADICAL_SINGLET)) { bDisconnect = 0; break; }
    if (n.el_number == EL_NUMBER_H && n.valence == 1 && !n.charge && !n.radical) {
      numH += 1;
      // JS: r.numExplicitH[n.iso_atw_diff] += 1 (an H's iso_atw_diff is 0..3 here)
      if (n.iso_atw_diff >= 0 && n.iso_atw_diff < 4) r.numExplicitH[n.iso_atw_diff] += 1;
    } else if (n.el_number == EL_NUMBER_O && n.valence == 2 && !numO) {
      numO += 1;
      r.iO = neigh;
      r.k = j;
      int iC = at[neigh].neighbor[at[neigh].neighbor[0] == i ? 1 : 0];
      if (at[iC].el_number != EL_NUMBER_C || at[iC].charge || (at[iC].radical && at[iC].radical != RADICAL_SINGLET)) { bDisconnect = 0; break; }
    } else if ((n.el_number == EL_NUMBER_F || n.el_number == EL_NUMBER_CL || n.el_number == EL_NUMBER_BR || n.el_number == EL_NUMBER_I)
               && n.valence == 1 && n.chem_bonds_valence == 1 && !n.charge && !NUMH(at, neigh) && !numO) {
      numO += 1;
      r.iO = neigh;
      r.k = j;
    } else {
      bDisconnect = 0;
      break;
    }
  }
  if (bDisconnect && (numO != 1 || numH != 4)) bDisconnect = 0;
  r.ok = bDisconnect;
  return r;
}

/**
 * DisconnectAmmoniumSalt. The library picks the explicit H nearest the O by
 * the input coordinates; RDKit hands over none for a SMILES (all 0), so the
 * first candidate wins, as there.
 */
static int disconnectAmmoniumSalt(Atoms& at, int iN, int iO, int k, const std::array<int, 4>& numExplicitH) {
  int nMoveHIsoDiff = -1;
  int val = at[iN].valence;
  if (at[iN].charge && !(at[iN].charge + at[iO].charge)) at[iN].charge = at[iO].charge = 0;
  int neighPos = at[iO].valence == 2 ? (at[iO].neighbor[1] == iN ? 1 : 0) : 0;
  removeInpAtBond(at, iO, neighPos);
  removeInpAtBond(at, iN, k);
  val -= 1;
  for (int isoDiff = 0; isoDiff <= NUM_H_ISOTOPES; isoDiff += 1) {
    if (!isoDiff) {
      if (at[iN].num_H) { at[iN].num_H -= 1; at[iO].num_H += 1; break; }
      else if (numExplicitH[0]) { nMoveHIsoDiff = 0; break; }
    } else if (isoDiff < NUM_H_ISOTOPES ? at[iN].num_iso_H[isoDiff] : at[iN].iso_atw_diff) {
      // sic: the library indexes num_iso_H[] by the shift itself, and [3] is the next byte, iso_atw_diff
      if (isoDiff < NUM_H_ISOTOPES) { at[iN].num_iso_H[isoDiff] -= 1; at[iO].num_iso_H[isoDiff] += 1; }
      else { at[iN].iso_atw_diff -= 1; at[iO].iso_atw_diff += 1; }
      break;
    } else if (numExplicitH[isoDiff]) {
      nMoveHIsoDiff = isoDiff;
      break;
    }
  }
  if (nMoveHIsoDiff >= 0) {
    int jH = -1, iH = -1;
    for (int j = 0; j < val; j += 1) {
      int neigh = at[iN].neighbor[j];
      if (at[neigh].el_number == EL_NUMBER_H && at[neigh].iso_atw_diff == nMoveHIsoDiff && iH < 0) { iH = neigh; jH = j; }
    }
    // JS: at[-1] is undefined and reading its bond_type throws
    if (iH < 0) fail("Cannot read properties of undefined (reading 'bond_type')");
    int np = at[iO].valence;
    at[iO].neighbor[np] = iH;
    at[iO].bond_stereo[np] = 0;
    at[iO].bond_type[np] = at[iH].bond_type[0];
    at[iO].chem_bonds_valence += at[iH].bond_type[0];
    at[iO].valence += 1;
    at[iH].neighbor[0] = iO;
    at[iH].bond_stereo[0] = 0;
    removeInpAtBond(at, iN, jH);
  }
  return 1;
}

/** DisconnectSalts( , 1) */
static int disconnectSalts(Atoms& at, int numAt) {
  int numChanges = 0;
  for (int i = 0; i < numAt; i += 1) {
    int val = at[i].valence;
    if (!val || val != at[i].chem_bonds_valence || (at[i].radical && at[i].radical != RADICAL_SINGLET)) continue;
    AmmoniumSaltInfo am = ammoniumSaltInfo(at, i);
    if (am.ok) {
      disconnectAmmoniumSalt(at, i, am.iO, am.k, am.numExplicitH);
      numChanges += 1;
    } else if (bIsMetalSalt(at, i)) {
      disconnectMetalSalt(at, i);
      numChanges += 1;
    }
  }
  return numChanges;
}

/** DisconnectOneLigand */
static int disconnectOneLigand(Atoms& at, const std::vector<int>& bMetal, int numAtoms, int iMetal, int jLigand) {
  int iLigand = at[iMetal].neighbor[jLigand];
  std::vector<int> metalNeighOrd;
  int numDisconnections = 0, numDelAromBonds = 0, numTotAromBonds = 0;
  for (int i = 0; i < at[iLigand].valence; i += 1) {
    int neigh = at[iLigand].neighbor[i];
    if (neigh < numAtoms && bMetal[neigh]) {
      metalNeighOrd.push_back(i);
      if (at[iLigand].bond_type[i] > BOND_TYPE_TRIPLE) fail("inchi-norm: aromatic bonds to a metal are not ported");
    }
    numTotAromBonds += at[iLigand].bond_type[i] > BOND_TYPE_TRIPLE ? 1 : 0;
  }
  for (int i = (int)metalNeighOrd.size() - 1; i >= 0; i -= 1) numDisconnections += disconnectInpAtBond(at, iLigand, metalNeighOrd[i]);
  int i = numTotAromBonds - numDelAromBonds;
  int p = constIndexOf(EL_HETERO_LIGAND, at[iLigand].el_number);
  if ((i && i != 2 && i != 3) || (at[iLigand].radical && at[iLigand].radical != RADICAL_SINGLET) || p < 0) return numDisconnections;
  int val = at[iLigand].chem_bonds_valence + NUMH(at, iLigand);
  int newCharge = MAX_ATOMS;
  if (!val) {
    if (p < NUM_HALOGENS_LIGAND) newCharge = -1;
  } else {
    for (int c = -1; c <= 1; c += 1) {
      if (val == getElValence(at[iLigand].el_number, c, 0)) { newCharge = c; break; }
    }
  }
  if (newCharge != MAX_ATOMS) {
    if ((newCharge != at[iLigand].charge || (at[iLigand].radical && at[iLigand].radical != RADICAL_SINGLET)) && metalNeighOrd.size() == 1) {
      if (newCharge == 1 && val == 4 && at[iLigand].valence == 2 && at[iLigand].chem_bonds_valence == 4
          && at[iLigand].bond_type[0] == at[iLigand].bond_type[1]) {
        // =N(+)= : keep it
      } else {
        at[iMetal].charge -= newCharge - at[iLigand].charge;
        at[iLigand].charge = newCharge;
      }
    }
  }
  return numDisconnections;
}

/** DisconnectMetals (bCheckMetalValence 0, the standard flags) */
static int disconnectMetals(Atoms& at, int numAtoms) {
  std::vector<int> bMetal(numAtoms, 0);
  int numImplH = 0, numDisconnected = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    int val = at[i].valence;
    if (!val && !NUMH(at, i)) continue;
    bool bRadOrMultBonds = val == 0 || val != at[i].chem_bonds_valence || (at[i].radical && at[i].radical != RADICAL_SINGLET);
    if (!bRadOrMultBonds && ammoniumSaltInfo(at, i).ok) {
      // nothing
    } else if (!bRadOrMultBonds && bIsMetalSalt(at, i)) {
      // nothing
    } else if (bIsMetalToDisconnect(at, i) == 1) {
      int k = NUMH(at, i);
      numImplH += k;
      bMetal[i] = 1 + k;
    }
  }
  if (numImplH) fail("inchi-norm: hydrogens on a disconnected metal (explicit H cations) are not ported");
  for (int want : {0, 1}) {
    for (int i = 0; i < numAtoms; i += 1) {
      if (!bMetal[i]) continue;
      for (int j = at[i].valence - 1; j >= 0; j -= 1) {
        if (j < at[i].valence && (bMetal[at[i].neighbor[j]] ? 1 : 0) == want) {
          numDisconnected += disconnectOneLigand(at, bMetal, numAtoms, i, j);
        }
      }
    }
  }
  if (!numDisconnected) fail("inchi-norm: DisconnectMetals found nothing to disconnect");
  return numDisconnected;
}

// ---------------------------------------------------------------------------
// p3-comp.js: Create_INChI's preprocessing of one component (ichimake.c, strutil.c, ichinorm.c)
// ---------------------------------------------------------------------------

/**
 * remove_terminal_HDT: terminal explicit H/D/T become implicit hydrogens of
 * their neighbour and move to the end of the array (sorted by isotope, then
 * by their original position). Returns the number of the remaining atoms;
 * `at` is rewritten in place. 0D stereo is not carried (none is handed over).
 */
static int removeTerminalHDT(int numAtoms, Atoms& at, int bFixTermHChrg) {
  const int kMax = 4;  // sizeof("HDT")
  int numHydrogens = 0;
  int numH = 0;
  auto hdt = [&](const std::string& e) -> int {
    if (e.size() != 1) return kMax;
    char c = e[0];
    if (c == 'H') return 0;
    if (c == 'D') return 1;
    if (c == 'T') return 2;
    return kMax;
  };
  for (int i = 0; i < numAtoms; i += 1) {
    at[i].component = i;
    int k = hdt(at[i].elname);
    if (k == ATW_H || k == ATW_H + 1) {
      at[i].elname = "H";
      at[i].iso_atw_diff = ++k;
    }
    numH += (k != kMax && at[i].valence == 1 && at[i].chem_bonds_valence == 1 && !NUMH(at, i)) ? 1 : 0;
  }
  if (!numH) return numAtoms;
  std::vector<int> newOrd(numAtoms, 0);
  Atoms newAt(numAtoms);
  if (numH == 2 && numAtoms == 2 && !NUMH(at, 0) && !NUMH(at, 1)) {
    if (at[0].iso_atw_diff >= at[1].iso_atw_diff) { newOrd[0] = 0; newOrd[1] = 1; }
    else { newOrd[0] = 1; newOrd[1] = 0; }
    if (at[newOrd[1]].charge) {
      at[newOrd[0]].charge += at[newOrd[1]].charge;
      at[newOrd[1]].charge = 0;
    }
    newAt[newOrd[0]] = cloneAtom(at[0]);
    newAt[newOrd[1]] = cloneAtom(at[1]);
    numHydrogens = 1;
  } else {
    for (int i = 0; i < numAtoms; i += 1) {
      int n = 0;
      int k = (at[i].elname.size() != 1 || NUMH(at, i)) ? kMax : (at[i].elname == "H") ? at[i].iso_atw_diff : kMax;
      if (k < kMax && at[i].valence == 1 && at[i].chem_bonds_valence == 1
          && ((n = at[i].neighbor[0]) > i || newOrd[n] < numAtoms - numHydrogens)) {
        numHydrogens += 1;
        if (at[i].charge) {
          at[n].charge += at[i].charge;
          at[i].charge = 0;
          if (bFixTermHChrg && i > n) newAt[newOrd[n]].charge = at[n].charge;
        }
        newOrd[i] = numAtoms - numHydrogens;
      } else {
        newOrd[i] = i - numHydrogens;
      }
      newAt[newOrd[i]] = cloneAtom(at[i]);
    }
  }
  if (!numHydrogens) return numAtoms;
  int numOthers = numAtoms - numHydrogens;
  if (numHydrogens > 1) {
    Atoms tail(newAt.begin() + numOthers, newAt.end());
    std::stable_sort(tail.begin(), tail.end(), [](const InpAtom& a, const InpAtom& b) {
      int c = (a.iso_atw_diff - b.iso_atw_diff) ? (a.iso_atw_diff - b.iso_atw_diff) : (a.component - b.component);
      return c < 0;
    });
    for (int i = 0; i < (int)tail.size(); i += 1) newAt[numOthers + i] = tail[i];
  }
  for (int i = numOthers; i < numAtoms; i += 1) newOrd[newAt[i].component] = i;
  for (int i = 0; i < numOthers; i += 1) {
    int val = 0;
    for (int k = 0; k < newAt[i].valence; k += 1) {
      int n = newOrd[newAt[i].neighbor[k]];
      if (numOthers <= n) {
        if (newAt[n].iso_atw_diff > 0 && newAt[n].iso_atw_diff < ATW_H + NUM_H_ISOTOPES) {
          newAt[i].num_iso_H[newAt[n].iso_atw_diff - 1] += 1;
        } else {
          newAt[i].num_H += 1;
        }
        newAt[i].chem_bonds_valence = std::max(0, newAt[i].chem_bonds_valence - 1);
        newAt[n].neighbor[0] = i;
      } else {
        newAt[i].neighbor[val] = newOrd[newAt[i].neighbor[k]];
        newAt[i].bond_type[val] = newAt[i].bond_type[k];
        newAt[i].bond_stereo[val] = newAt[i].bond_stereo[k];
        val += 1;
      }
    }
    newAt[i].valence = val;
  }
  for (int i = 0; i < numAtoms; i += 1) copyAtom(at[i], newAt[i]);
  return numOthers;
}

/** add_DT_to_num_H */
static void addDTtoNumH(int numAtoms, Atoms& at) {
  for (int i = 0; i < numAtoms; i += 1) {
    for (int j = 0; j < NUM_H_ISOTOPES; j += 1) at[i].num_H += at[i].num_iso_H[j];
  }
}

/** MarkRingSystemsInp: blocks, cut vertices and ring systems (two DFS passes) */
static int markRingSystemsInp(Atoms& at, int numAtoms, int start) {
  int stkBuf[5 * 128];
  std::vector<int> stkVec;
  int* base = stkBuf;
  if (numAtoms > 128) { stkVec.resize((size_t)numAtoms * 5u); base = stkVec.data(); }
  std::fill_n(base, (size_t)numAtoms * 5u, 0);
  int* nStackAtom = base;
  int* nRingStack = base + numAtoms;
  int* nDfsNumber = base + 2 * numAtoms;
  int* nLowNumber = base + 3 * numAtoms;
  int* cNeighNumb = base + 4 * numAtoms;
  int nNumRingSystems = 0;
  int u = start;
  int nDfs = 0;
  int nTopStackAtom = -1;
  int nTopRingStack = -1;
  int i = 0, j = 0;
  if (u > numAtoms - 1) fail("inchi-norm: MarkRingSystemsInp overflow");
  nLowNumber[u] = nDfsNumber[u] = ++nDfs;
  nStackAtom[++nTopStackAtom] = u;
  nRingStack[++nTopRingStack] = u;
  int nNumStartChildren = 0;
  do {
    for (;;) {
      i = nStackAtom[nTopStackAtom];
      j = cNeighNumb[i];
      if (at[i].valence > j) {
        cNeighNumb[i] += 1;
        u = at[i].neighbor[j];
        if (!nDfsNumber[u]) {
          nStackAtom[++nTopStackAtom] = u;
          nRingStack[++nTopRingStack] = u;
          nLowNumber[u] = nDfsNumber[u] = ++nDfs;
          nNumStartChildren += i == start ? 1 : 0;
        } else if (!nTopStackAtom || u != nStackAtom[nTopStackAtom - 1]) {
          if (nDfsNumber[u] < nDfsNumber[i] && nLowNumber[i] > nDfsNumber[u]) nLowNumber[i] = nDfsNumber[u];
        }
        continue;
      }
      cNeighNumb[i] = 0;
      break;
    }
    if (i != start) {
      u = nStackAtom[nTopStackAtom - 1];
      if (nLowNumber[i] >= nDfsNumber[u]) {
        nNumRingSystems += 1;
        at[u].nBlockSystem = nNumRingSystems;
        if (u != start || nNumStartChildren > 1) at[u].bCutVertex += 1;
        while (nTopRingStack >= 0) {
          j = nRingStack[nTopRingStack--];
          at[j].nBlockSystem = nNumRingSystems;
          if (i == j) break;
        }
      } else if (nLowNumber[u] > nLowNumber[i]) {
        nLowNumber[u] = nLowNumber[i];
      }
    }
  } while (--nTopStackAtom >= 0);
  nNumRingSystems = 0;
  u = start;
  nDfs = 0;
  nTopStackAtom = -1;
  nTopRingStack = -1;
  std::fill_n(nDfsNumber, numAtoms, 0);
  std::fill_n(cNeighNumb, numAtoms, 0);
  nLowNumber[u] = nDfsNumber[u] = ++nDfs;
  nStackAtom[++nTopStackAtom] = u;
  nRingStack[++nTopRingStack] = u;
  do {
    for (;;) {
      i = nStackAtom[nTopStackAtom];
      j = cNeighNumb[i];
      if (at[i].valence > j) {
        cNeighNumb[i] += 1;
        u = at[i].neighbor[j];
        if (!nDfsNumber[u]) {
          nStackAtom[++nTopStackAtom] = u;
          nRingStack[++nTopRingStack] = u;
          nLowNumber[u] = nDfsNumber[u] = ++nDfs;
        } else if (!nTopStackAtom || u != nStackAtom[nTopStackAtom - 1]) {
          if (nDfsNumber[u] < nDfsNumber[i] && nLowNumber[i] > nDfsNumber[u]) nLowNumber[i] = nDfsNumber[u];
        }
        continue;
      }
      cNeighNumb[i] = 0;
      break;
    }
    if (nDfsNumber[i] == nLowNumber[i]) {
      nNumRingSystems += 1;
      int nNumAtInRingSystem = 0;
      for (j = nTopRingStack; j >= 0; j -= 1) {
        nNumAtInRingSystem += 1;
        if (i == nRingStack[j]) break;
      }
      while (nTopRingStack >= 0) {
        j = nRingStack[nTopRingStack--];
        at[j].nRingSystem = nNumRingSystems;
        at[j].nNumAtInRingSystem = nNumAtInRingSystem;
        if (i == j) break;
      }
    } else if (nTopStackAtom > 0) {
      j = nStackAtom[nTopStackAtom - 1];
      if (nLowNumber[j] > nLowNumber[i]) nLowNumber[j] = nLowNumber[i];
    }
  } while (--nTopStackAtom >= 0);
  return nNumRingSystems;
}

// ===== p4-bns.js: ichi_bns.c, the balanced network (BN_STRUCT) and its search, as the normalisation uses it.
// Vertex numbering is the library's: s = 0, t = 1, x_i = 2i + 2, y_i = 2i + 3.

static bool IS_BNS_ERROR(int x) { return BNS_ERR <= x && x <= BNS_MAX_ERR_VALUE; }
static int prim(int v) { return v ^ 1; }

// MAX_AT_FLOW (ADD_CAPACITY_RADICAL == 1)
static int MAX_AT_FLOW(const InpAtom& a) {
  return (a.chem_bonds_valence - a.valence)
    + ((isCenterpointElem(a.el_number) || getEndpointValence(a.el_number)) ? (a.radical == RADICAL_DOUBLET ? 1 : 0) : 0);
}

static void clearVertex(BnsVertex& v) {
  v.st_edge.cap = v.st_edge.cap0 = v.st_edge.flow = v.st_edge.flow0 = v.st_edge.pass = 0;
  v.type = 0; v.num_adj_edges = 0; v.max_adj_edges = 0; v.iedge = 0;
}
static AltPath newAltPath(int len) { AltPath a; a.maxLen = len; return a; }
static bool ALTP_MAY_ADD(const AltPath& ap) { return 5 + ap.pathLen < ap.maxLen; }   // iALTP_NEIGHBOR = 5

// vert[v].iedge[k]
static int IE(const BnStruct* pBNS, int v, int k) { return pBNS->iedgeArr[pBNS->vert[v].iedge + k]; }
static void setIE(BnStruct* pBNS, int v, int k, int e) { pBNS->iedgeArr[pBNS->vert[v].iedge + k] = e; }

// a JS array store: past the end grows the array (filling with 0, a value nothing reads)
template <class T>
static void storeGrow(std::vector<T>& a, int i, const T& x) {
  if (i >= (int)a.size()) a.resize(i + 1);
  a[i] = x;
}

/** initBnStructInto: reuses existing vector storage when called from markAltBondsAndTautGroups. */
static void initBnStructInto(BnStruct& bns, int& dirtyVerts, int& dirtyEdges, int& dirtyIedges,
                             Atoms& at, int numAtoms, int nMaxAddAtoms, int nMaxAddEdges, int maxAltp) {
  int numBonds = 0;
  int numRad = 0;
  nMaxAddEdges += 1;  // BNS_RAD_SEARCH
  const int maxTg = numAtoms;
  for (int i = 0; i < numAtoms; i += 1) {
    numBonds += at[i].valence;
    numRad += at[i].radical == RADICAL_DOUBLET ? 1 : 0;
  }
  numBonds = numBonds / 2;
  const int numEdges = numBonds;
  int maxVertices = numAtoms + nMaxAddAtoms + maxTg + 1;
  int maxEdges = numEdges + (nMaxAddEdges + NUM_KINDS_OF_GROUPS) * maxVertices + maxTg;
  if (numRad) { maxVertices *= 2; maxEdges *= 2; }
  const int maxIedges = 2 * maxEdges;
  const int lenAltPath = maxVertices + 5 + 1;
  BnStruct* pBNS = &bns;
  pBNS->num_atoms = numAtoms; pBNS->num_added_atoms = 0; pBNS->nMaxAddAtoms = nMaxAddAtoms;
  pBNS->num_c_groups = 0; pBNS->num_t_groups = 0;
  pBNS->num_vertices = numAtoms; pBNS->num_bonds = numBonds; pBNS->num_edges = 0; pBNS->num_iedges = 0;
  pBNS->num_added_edges = 0;
  pBNS->nMaxAddEdges = nMaxAddEdges; pBNS->max_vertices = maxVertices; pBNS->max_edges = maxEdges;
  pBNS->max_iedges = maxIedges;
  pBNS->tot_st_cap = 0; pBNS->tot_st_flow = 0; pBNS->len_alt_path = lenAltPath; pBNS->bNotASimplePath = 0;
  pBNS->bChangeFlow = 0;
  pBNS->alt_path = nullptr; pBNS->max_altp = 0; pBNS->num_altp = 0;
  pBNS->pbTautFlags = nullptr; pBNS->pbTautFlagsDone = nullptr;
  pBNS->type_TACN = 0; pBNS->type_T = 0; pBNS->type_CN = 0; pBNS->edge_forbidden_mask = 0;
  if ((int)pBNS->iedgeArr.size() < maxIedges) {
    if (dirtyIedges > 0) std::fill_n(pBNS->iedgeArr.data(), std::min(dirtyIedges, (int)pBNS->iedgeArr.size()), 0);
    pBNS->iedgeArr.resize(maxIedges, 0);
  } else if (dirtyIedges > 0) {
    std::fill_n(pBNS->iedgeArr.data(), std::min(dirtyIedges, (int)pBNS->iedgeArr.size()), 0);
  }
  if ((int)pBNS->vert.size() < maxVertices) {
    if (dirtyVerts > 0) std::fill_n(pBNS->vert.data(), std::min(dirtyVerts, (int)pBNS->vert.size()), BnsVertex{});
    pBNS->vert.resize(maxVertices);
  } else if (dirtyVerts > 0) {
    std::fill_n(pBNS->vert.data(), std::min(dirtyVerts, (int)pBNS->vert.size()), BnsVertex{});
  }
  if ((int)pBNS->edge.size() < maxEdges) {
    if (dirtyEdges > 0) std::fill_n(pBNS->edge.data(), std::min(dirtyEdges, (int)pBNS->edge.size()), BnsEdge{});
    pBNS->edge.resize(maxEdges);
  } else if (dirtyEdges > 0) {
    std::fill_n(pBNS->edge.data(), std::min(dirtyEdges, (int)pBNS->edge.size()), BnsEdge{});
  }
  const int targetAltp = std::min(maxAltp, BN_MAX_ALTP);
  if ((int)pBNS->altp.size() < targetAltp) pBNS->altp.resize(targetAltp > 0 ? targetAltp : 0);
  for (int i = 0; i < targetAltp; i += 1) {
    AltPath& ap = pBNS->altp[i];
    ap.maxLen = lenAltPath;
    ap.delta = 0; ap.overflow = 0; ap.pathLen = 0;
    ap.start = ap.end = NO_VERTEX;
  }
  pBNS->max_altp = targetAltp;
  // vertices: their iedge windows
  pBNS->vert[0].iedge = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    const int k = pBNS->vert[i].max_adj_edges = at[i].valence + (nMaxAddEdges + NUM_KINDS_OF_GROUPS);
    pBNS->vert[i + 1].iedge = pBNS->vert[i].iedge + k;
  }
  int totStCap = 0, totStFlow = 0, nEdges = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    BnsVertex& vert = pBNS->vert[i];
    int stFlow = 0;
    int j = 0;
    for (; j < at[i].valence; j += 1) {
      const int neigh = at[i].neighbor[j];
      int k = 0;
      for (; k < at[neigh].valence; k += 1) if (at[neigh].neighbor[k] == i) break;
      int bondType = at[i].bond_type[j] & BOND_TYPE_MASK;
      const int bondMark = at[i].bond_type[j] & ~BOND_TYPE_MASK;
      if (bondType != BOND_SINGLE && bondType != BOND_DOUBLE && bondType != BOND_TRIPLE) {
        bondType = 1;
        at[i].bond_type[j] = bondMark | bondType;
      }
      int edgeFlow, edgeCap;
      if (neigh > i) {
        const int f1 = MAX_AT_FLOW(at[i]);
        const int f2 = MAX_AT_FLOW(at[neigh]);
        edgeFlow = bondType - 1;
        if (edgeFlow > MAX_BOND_EDGE_CAP) {
          edgeFlow = 0;
          edgeCap = AROM_BOND_EDGE_CAP;
        } else {
          edgeCap = std::min(f1, f2);
          edgeCap = std::min(edgeCap, MAX_BOND_EDGE_CAP);
        }
        BnsEdge& e = pBNS->edge[nEdges];
        e.neighbor1 = i;
        e.neighbor12 = i ^ neigh;
        e.flow = e.flow0 = edgeFlow;
        e.cap = e.cap0 = edgeCap;
        e.neigh_ord[0] = j;
        e.neigh_ord[1] = k;
        e.pass = 0;
        e.forbidden = 0;
        setIE(pBNS, i, j, nEdges);
        setIE(pBNS, neigh, k, nEdges);
        nEdges += 1;
      } else {
        const int iedge = IE(pBNS, neigh, k);
        edgeFlow = pBNS->edge[iedge].flow;
      }
      stFlow += edgeFlow;
    }
    vert.num_adj_edges = j;
    vert.st_edge.cap = vert.st_edge.cap0 = MAX_AT_FLOW(at[i]);
    vert.st_edge.flow = vert.st_edge.flow0 = stFlow;
    vert.st_edge.pass = 0;
    vert.type = BNS_VERT_TYPE_ATOM;
    totStCap += vert.st_edge.cap;
    totStFlow += vert.st_edge.flow;
  }
  pBNS->num_edges = nEdges;
  pBNS->num_added_edges = 0;
  pBNS->tot_st_cap = totStCap;
  pBNS->tot_st_flow = totStFlow;
  dirtyVerts = numAtoms + 1;
  dirtyEdges = nEdges;
  dirtyIedges = pBNS->vert[numAtoms].iedge;
}

/** AllocateAndInitBnStruct */
static BnStruct allocateAndInitBnStruct(Atoms& at, int numAtoms, int nMaxAddAtoms, int nMaxAddEdges, int maxAltp) {
  BnStruct bns;
  int dv = 0, de = 0, di = 0;
  initBnStructInto(bns, dv, de, di, at, numAtoms, nMaxAddAtoms, nMaxAddEdges, maxAltp);
  return bns;
}

/** initBnDataInto: reuses existing BnData storage. */
static void initBnDataInto(BnData& bd, int& dirtyV, int maxNumVertices) {
  maxNumVertices = 2 * maxNumVertices + 2;
  int maxLenPuPv = maxNumVertices / 2 + 1;
  maxLenPuPv += maxLenPuPv % 2;
  if ((int)bd.BasePtr.size() < maxNumVertices) {
    bd.BasePtr.assign(maxNumVertices, NO_VERTEX);
    bd.SwitchEdge.assign(maxNumVertices, std::array<int, 2>{NO_VERTEX, 0});
    bd.Tree.assign(maxNumVertices, TREE_NOT_IN_M);
    bd.ScanQ.assign(maxNumVertices, 0);
  } else if (dirtyV > 0) {
    const int clr = std::min(dirtyV, (int)bd.BasePtr.size());
    std::fill_n(bd.BasePtr.data(), clr, NO_VERTEX);
    for (int i = 0; i < clr; ++i) bd.SwitchEdge[i][0] = NO_VERTEX;
    std::fill_n(bd.Tree.data(), clr, TREE_NOT_IN_M);
  }
  if ((int)bd.Pu.size() < maxLenPuPv) {
    bd.Pu.assign(maxLenPuPv, 0);
    bd.Pv.assign(maxLenPuPv, 0);
    bd.RadEndpoints.assign(maxLenPuPv, 0);
    bd.RadEdges.assign(maxLenPuPv, 0);
  }
  bd.QSize = -1;
  bd.max_num_vertices = maxNumVertices;
  bd.max_len_Pu_Pv = maxLenPuPv;
  bd.nNumRadEndpoints = 0;
  bd.nNumRadEdges = 0;
  bd.nNumRadicals = 0;
  bd.bRadSrchMode = 0;
  dirtyV = 0;
}

/** AllocateAndInitBnData */
static BnData allocateAndInitBnData(int maxNumVertices) {
  BnData pBD;
  int dv = 0;
  initBnDataInto(pBD, dv, maxNumVertices);
  return pBD;
}

/** ReInitBnData */
static int reInitBnData(BnData* pBD) {
  for (int i = 0; i <= pBD->QSize; i += 1) {
    const int u = pBD->ScanQ[i];
    const int v = prim(u);
    pBD->BasePtr[u] = pBD->BasePtr[v] = pBD->SwitchEdge[u][0] = pBD->SwitchEdge[v][0] = NO_VERTEX;
    pBD->Tree[u] = pBD->Tree[v] = TREE_NOT_IN_M;
  }
  pBD->QSize = -1;
  return 0;
}

/** GetVertexDegree */
static int getVertexDegree(const BnStruct* pBNS, int v) {
  const int i = v / 2 - 1;
  if (i >= 0) return pBNS->vert[i].st_edge.cap > 0 ? pBNS->vert[i].num_adj_edges + 1 : 0;
  return pBNS->num_vertices;
}

/** Get2ndEdgeVertex( pBNS, uv ) */
static int get2ndEdgeVertex(const BnStruct* pBNS, const std::array<int, 2>& uv) {
  if (uv[1] >= 0) return ((uv[0] - 2) ^ (2 * pBNS->edge[uv[1]].neighbor12 + 1)) + 2;
  if (uv[0] <= 1) return -(1 + uv[1]);
  return uv[0] % 2;
}

/** GetVertexNeighbor: [neighbour, iedge] */
static std::array<int, 2> getVertexNeighbor(const BnStruct* pBNS, int v, int neigh) {
  const int i = v - 2;
  if (i >= 0) {
    if (neigh) {
      const int iedge = IE(pBNS, i >> 1, neigh - 1);
      const BnsEdge& e = pBNS->edge[iedge];
      if (!(e.cap & EDGE_FLOW_MASK) || e.forbidden) return {NO_VERTEX, iedge};
      return {(i ^ (2 * e.neighbor12 + 1)) + 2, iedge};
    }
    const int n = v & 1;
    return {n, -(n + 1)};
  }
  if (!(pBNS->vert[neigh].st_edge.cap & EDGE_FLOW_ST_MASK)) return {NO_VERTEX, 0};
  const int n = 2 * neigh + 2 + (v & 1);
  return {n, -(n + 1)};
}

/** GetEdgePointer: the edge (or st_edge) fields, bBackward, s_or_t; back = BNS_WRONG_PARMS when there is none */
struct EdgePtr { int* cap = nullptr; int* flow = nullptr; int* pass = nullptr; BnsEdge* e = nullptr; int back = 0; int sOrT = 0; };
static EdgePtr getEdgePointer(BnStruct* pBNS, int u, int v, int iuv) {
  const int i = u / 2 - 1;
  const int j = v / 2 - 1;
  auto edgeOf = [&](BnsEdge& e, int back) { EdgePtr p; p.cap = &e.cap; p.flow = &e.flow; p.pass = &e.pass; p.e = &e; p.back = back; p.sOrT = 0; return p; };
  auto stOf = [&](StEdge& s, int back, int sOrT) { EdgePtr p; p.cap = &s.cap; p.flow = &s.flow; p.pass = &s.pass; p.back = back; p.sOrT = sOrT; return p; };
  if (i >= 0) {
    if (j >= 0) {
      if ((u + v) % 2) return edgeOf(pBNS->edge[iuv], u & 1);
    } else if (v >= 0 && !((u + v) % 2)) {
      return stOf(pBNS->vert[i].st_edge, !(v & 1) ? 1 : 0, v + 3);
    }
  } else if (j >= 0 && u >= 0 && !((u + v) % 2)) {
    return stOf(pBNS->vert[j].st_edge, u & 1, u + 1);
  }
  EdgePtr p;
  p.back = BNS_WRONG_PARMS;
  return p;
}

/** rescap */
static int rescap(BnStruct* pBNS, int u, int v, int iuv) {
  EdgePtr e = getEdgePointer(pBNS, u, v, iuv);
  if (IS_BNS_ERROR(e.back)) return e.back;
  const int f = *e.flow & EDGE_FLOW_MASK;
  return e.back ? f : *e.cap - f;
}

/** rescap_mark */
static int rescapMark(BnStruct* pBNS, int u, int v, int iuv) {
  EdgePtr e = getEdgePointer(pBNS, u, v, iuv);
  if (IS_BNS_ERROR(e.back)) return e.back;
  int f = *e.flow & EDGE_FLOW_MASK;
  if (!e.back) f = *e.cap - f;
  if (*e.flow & EDGE_FLOW_PATH) {
    pBNS->bNotASimplePath += 1;
    f = f / 2;
  } else {
    *e.flow |= EDGE_FLOW_PATH;
  }
  return f;
}

/** AugmentEdge */
static int augmentEdge(BnStruct* pBNS, int u, int v, int iuv, int delta, int bReverse, int bChangeFlow) {
  EdgePtr ep = getEdgePointer(pBNS, u, v, iuv);
  const int bBackward = ep.back;
  const int sOrT = ep.sOrT;
  if (IS_BNS_ERROR(bBackward)) return bBackward;
  int ret = 0;
  if (bBackward) delta = -delta;
  int f;
  if (sOrT) {
    int flow = *ep.flow;
    f = (flow & EDGE_FLOW_ST_MASK) + delta;
    if (!delta) {
      *ep.flow = *ep.flow & ~EDGE_FLOW_ST_PATH;
    } else {
      const int cap = *ep.cap;
      if (f < 0 || f > cap) {
        ret = BNS_WRONG_PARMS;
      } else {
        if (!(bChangeFlow & BNS_EF_CHNG_FLOW)) f -= delta;
        else if (delta) *ep.pass += 1;
        flow = (flow & ~(EDGE_FLOW_ST_PATH | EDGE_FLOW_ST_MASK)) + f;
        *ep.flow = flow;
        AltPath* ap = pBNS->alt_path;
        if (bReverse) {
          switch (sOrT) {
            case 1: ap->end = v / 2 - 1; break;
            case 4: ap->start = u / 2 - 1; ap->delta = delta; break;
            default: ret = BNS_WRONG_PARMS; break;
          }
        } else {
          switch (sOrT) {
            case 1: ap->start = v / 2 - 1; ap->delta = delta; break;
            case 4: ap->end = u / 2 - 1; break;
            default: ret = BNS_WRONG_PARMS; break;
          }
        }
      }
    }
  } else {
    BnsEdge& e = *ep.e;
    f = (e.flow & EDGE_FLOW_MASK) + delta;
    if (!delta) {
      e.flow &= ~EDGE_FLOW_PATH;
    } else if (f < 0 || f > e.cap) {
      ret = BNS_WRONG_PARMS;
    } else {
      const int iu = u / 2 - 1;
      const int iv = v / 2 - 1;
      if (!(bChangeFlow & BNS_EF_CHNG_FLOW)) f -= delta;
      else if (delta) e.pass += 1;
      e.flow = (e.flow & ~(EDGE_FLOW_PATH | EDGE_FLOW_MASK)) | f;
      AltPath* ap = pBNS->alt_path;
      if (ALTP_MAY_ADD(*ap)) {
        const int indx = bReverse ? (e.neighbor1 == iv ? 1 : 0) : (e.neighbor1 == iu ? 1 : 0);
        storeGrow(ap->ineigh, ap->pathLen, std::array<int, 2>{e.neigh_ord[1 - indx], e.neigh_ord[indx]});
        ap->pathLen += 1;
      } else {
        ap->overflow = 1;
        ret = BNS_ALTPATH_OVFL;
      }
    }
  }
  return ret ? ret : f;
}

/** FindBase */
static int findBase(int u, std::vector<int>& BasePtr) {
  int* bp = BasePtr.data();
  int p = bp[u];
  if (p == NO_VERTEX) return NO_VERTEX;
  if (p == BLOSSOM_BASE) return u;
  int r = p;
  while (bp[r] != BLOSSOM_BASE && bp[r] != NO_VERTEX) r = bp[r];
  const int res = (bp[r] == NO_VERTEX) ? NO_VERTEX : r;
  while (u != r) { int nxt = bp[u]; bp[u] = res; u = nxt; }
  return res;
}

/** FindPathToVertex_s: the last index of the path of blossom bases to s */
static int findPathToVertexS(int x, std::vector<std::array<int, 2>>& SwitchEdge, std::vector<int>& BasePtr,
                             std::vector<int>& Path, int MaxPathLen) {
  int i = 0;
  Path[i] = x;
  while (x != Vertex_s) {
    x = findBase(SwitchEdge[x][0], BasePtr);
    if (++i < MaxPathLen) Path[i] = x;
    else return BNS_WRONG_PARMS;
  }
  return i;
}

/** MakeBlossom */
static int makeBlossom(BnStruct* pBNS, BnData* pBD, int u, int v, int iuv, int bU, int bV) {
  auto& ScanQ = pBD->ScanQ;
  auto& Pu = pBD->Pu;
  auto& Pv = pBD->Pv;
  auto& SwitchEdge = pBD->SwitchEdge;
  auto& BasePtr = pBD->BasePtr;
  auto& Tree = pBD->Tree;
  const int lenPu = findPathToVertexS(bU, SwitchEdge, BasePtr, Pu, pBD->max_len_Pu_Pv);
  if (IS_BNS_ERROR(lenPu)) return lenPu;
  const int lenPv = findPathToVertexS(bV, SwitchEdge, BasePtr, Pv, pBD->max_len_Pu_Pv);
  if (IS_BNS_ERROR(lenPv)) return lenPv;
  int i = lenPu;
  int j = lenPv;
  while (i >= 0 && j >= 0 && Pu[i] == Pv[j]) { i -= 1; j -= 1; }
  i += 1;
  int w = Pu[i];
  int z = SwitchEdge[w][0];
  int izw = SwitchEdge[w][1];
  while (w != Vertex_s && rescap(pBNS, z, w, izw) >= 2) {
    i += 1;
    w = Pu[i];
    z = SwitchEdge[w][0];
    izw = SwitchEdge[w][1];
  }
  auto mark = [&](int x, int m) { if (Tree[x] < m) Tree[x] = m; };
  for (int k = i - 1; k >= 0; k -= 1) {
    z = Pu[k];
    BasePtr[z] = w;
    BasePtr[prim(z)] = w;
    if (!(Tree[prim(z)] >= TREE_IN_2BLOSS)) {
      SwitchEdge[prim(z)][0] = prim(v);
      SwitchEdge[prim(z)][1] = iuv;
      pBD->QSize += 1;
      ScanQ[pBD->QSize] = prim(z);
      mark(prim(z), TREE_IN_2BLOSS);
    }
  }
  for (int k = j; k >= 0; k -= 1) {
    z = Pv[k];
    BasePtr[z] = w;
    BasePtr[prim(z)] = w;
    if (!(Tree[prim(z)] >= TREE_IN_2BLOSS)) {
      SwitchEdge[prim(z)][0] = u;
      SwitchEdge[prim(z)][1] = iuv;
      pBD->QSize += 1;
      ScanQ[pBD->QSize] = prim(z);
      mark(prim(z), TREE_IN_2BLOSS);
    }
  }
  if (!(Tree[prim(w)] >= TREE_IN_2BLOSS)) {
    SwitchEdge[prim(w)][0] = u;
    SwitchEdge[prim(w)][1] = iuv;
    pBD->QSize += 1;
    ScanQ[pBD->QSize] = prim(w);
    mark(prim(w), TREE_IN_2BLOSS);
  }
  return w;
}

/** FindPathCap */
static int findPathCap(BnStruct* pBNS, std::vector<std::array<int, 2>>& SwitchEdge, int x, int y, int delta) {
  const int w = SwitchEdge[y][0];
  const int z = get2ndEdgeVertex(pBNS, SwitchEdge[y]);
  const int iwz = SwitchEdge[y][1];
  const int cap = rescapMark(pBNS, w, z, iwz);
  if (IS_BNS_ERROR(cap)) return cap;
  if (cap < delta) delta = cap;
  if (w != x) delta = std::min(findPathCap(pBNS, SwitchEdge, x, w, delta), delta);
  if (z != y) delta = std::min(findPathCap(pBNS, SwitchEdge, prim(y), prim(z), delta), delta);
  return delta;
}

/** PullFlow */
static int pullFlow(BnStruct* pBNS, std::vector<std::array<int, 2>>& SwitchEdge, int x, int y, int delta, int bReverse,
                    int bChangeFlow) {
  const int w = SwitchEdge[y][0];
  const int z = get2ndEdgeVertex(pBNS, SwitchEdge[y]);
  const int iwz = SwitchEdge[y][1];
  int ret = 0;
  if (bReverse) {
    if (z != y) ret = pullFlow(pBNS, SwitchEdge, prim(y), prim(z), delta, 1 - bReverse, bChangeFlow);
    if (!IS_BNS_ERROR(ret)) ret = augmentEdge(pBNS, w, z, iwz, delta, bReverse, bChangeFlow);
    if (w != x && !IS_BNS_ERROR(ret)) ret = pullFlow(pBNS, SwitchEdge, x, w, delta, bReverse, bChangeFlow);
  } else {
    if (w != x && !IS_BNS_ERROR(ret)) ret = pullFlow(pBNS, SwitchEdge, x, w, delta, bReverse, bChangeFlow);
    if (!IS_BNS_ERROR(ret)) ret = augmentEdge(pBNS, w, z, iwz, delta, bReverse, bChangeFlow);
    if (z != y && !IS_BNS_ERROR(ret)) ret = pullFlow(pBNS, SwitchEdge, prim(y), prim(z), delta, 1 - bReverse, bChangeFlow);
  }
  return ret;
}

/** GetPrevVertex: [vertex, iuv] */
static std::array<int, 2> getPrevVertex(const BnStruct* pBNS, int y, std::vector<std::array<int, 2>>& SwitchEdge) {
  int w = SwitchEdge[y][0];
  int z = get2ndEdgeVertex(pBNS, SwitchEdge[y]);
  int iwy = SwitchEdge[y][1];
  if (z == y) return {w, iwy};
  const int x2 = prim(y);
  int y2 = prim(z);
  while (y2 != NO_VERTEX) {
    w = SwitchEdge[y2][0];
    z = get2ndEdgeVertex(pBNS, SwitchEdge[y2]);
    iwy = SwitchEdge[y2][1];
    if (w == x2) return {(y + z) % 2 ? z : prim(z), iwy};
    if (w == y2) return {NO_VERTEX, iwy};
    y2 = w;
  }
  return {y2, iwy};
}

/** bIgnoreVertexNonTACN_atom */
static int bIgnoreVertexNonTACNAtom(BnStruct* pBNS, int u, int v) {
  int numAllowed = 0, numFoundGroups = 0;
  if (!pBNS->type_TACN || u <= 1 || v <= 1 || (pBNS->vert[v / 2 - 1].type & pBNS->type_TACN)) return 0;
  if (!pBNS->type_T || !pBNS->type_CN) return 0;
  bool uIsTaut;
  const int tu = pBNS->vert[u / 2 - 1].type;
  if ((uIsTaut = (tu & pBNS->type_T) == pBNS->type_T) || ((tu & pBNS->type_CN) == pBNS->type_CN)) {
    const int degree = getVertexDegree(pBNS, v);
    for (int i = 0; i < degree; i += 1) {
      auto wv = getVertexNeighbor(pBNS, v, i);
      const int w = wv[0], ivw = wv[1];
      if (w == NO_VERTEX || w <= 1) continue;
      if (w != u && rescap(pBNS, v, w, ivw) > 0) {
        numAllowed += 1;
        const int tw = pBNS->vert[w / 2 - 1].type;
        if (uIsTaut ? ((tw & pBNS->type_CN) == pBNS->type_CN) : ((tw & pBNS->type_T) == pBNS->type_T)) numFoundGroups += 1;
      }
    }
    if (numFoundGroups && numAllowed == 1) return 1;
  }
  return 0;
}

/** bIgnoreVertexNonTACN_group */
static int bIgnoreVertexNonTACNGroup(BnStruct* pBNS, int v, int w, std::vector<std::array<int, 2>>& SwitchEdge) {
  if (v <= 1 || w <= 1) return 0;
  if (!pBNS->type_TACN || (pBNS->vert[v / 2 - 1].type & pBNS->type_TACN)) return 0;
  if (!pBNS->type_T || !pBNS->type_CN) return 0;
  auto uu = getPrevVertex(pBNS, v, SwitchEdge);
  const int u = uu[0], iuv = uu[1];
  if (u == NO_VERTEX || iuv < 0) return 0;
  const BnsEdge& e = pBNS->edge[iuv];
  const int ui = u / 2 - 1;
  const int vi = v / 2 - 1;
  if ((e.neighbor1 != ui && e.neighbor1 != vi) || ((e.neighbor12 ^ ui) != vi)) return 0;
  const int tu = pBNS->vert[ui].type;
  const int tw = pBNS->vert[w / 2 - 1].type;
  int uIsTaut = 0, wIsTaut = 0;
  if (((uIsTaut = ((tu & pBNS->type_T) == pBNS->type_T) ? 1 : 0) || ((tu & pBNS->type_CN) == pBNS->type_CN))
      && ((wIsTaut = ((tw & pBNS->type_T) == pBNS->type_T) ? 1 : 0) || ((tw & pBNS->type_CN) == pBNS->type_CN))
      && uIsTaut + wIsTaut == 1) {
    return 1;
  }
  return 0;
}

/** BalancedNetworkSearch, as the normalisation runs it */
static int bnsSearch(BnStruct* pBNS, BnData* pBD, int bChangeFlow) {
  auto& BasePtr = pBD->BasePtr;
  auto& SwitchEdge = pBD->SwitchEdge;
  auto& Tree = pBD->Tree;
  auto& ScanQ = pBD->ScanQ;
  int* basePtr = BasePtr.data();
  auto* swPtr = SwitchEdge.data();
  int* treePtr = Tree.data();
  int* scanQPtr = ScanQ.data();
  const BnsVertex* verts = pBNS->vert.data();
  const BnsEdge* edges = pBNS->edge.data();
  const int* iedges = pBNS->iedgeArr.data();
  const int numAtoms = pBNS->num_atoms;
  const int numVerts = pBNS->num_vertices;
  const int typeTACN = pBNS->type_TACN;
  const bool bRadSearch = (BNS_EF_RAD_SRCH & bChangeFlow) != 0;   // && pBD.RadEndpoints: always an array
  int bRadSrchMode = RAD_SRCH_NORM;
  int bRadSearchPrelim = 0;
  if (bRadSearch) {
    pBD->nNumRadEndpoints = 0;
    bRadSrchMode = pBD->bRadSrchMode;
    bRadSearchPrelim = (typeTACN && bRadSrchMode == RAD_SRCH_NORM) ? 1 : 0;
  }
  int k = 0;
  pBD->QSize = 0;
  scanQPtr[0] = Vertex_s;
  basePtr[Vertex_t] = Vertex_s;
  basePtr[Vertex_s] = BLOSSOM_BASE;
  treePtr[Vertex_s] = TREE_IN_1;
  auto mark = [&](int x, int m) { if (treePtr[x] < m) treePtr[x] = m; };

  // (the search ends when `done` is set, not when the answer is nonzero: a path that uses an edge of capacity 1 twice has
  // capacity 0, and the search still ends there)
  auto fastFindBase = [&](int x) noexcept -> int {
    const int p = basePtr[x];
    if (p == NO_VERTEX) return NO_VERTEX;
    if (p == BLOSSOM_BASE) return x;
    return findBase(x, BasePtr);
  };
  int qSize = pBD->QSize = 0;
  bool done = false;
  auto processEdge = [&](int u, int& bU, int swU0, int swU2, int v, int iuv, int& n) -> int {
    if (swU0 == v && swU2 == u) return 0;
    if (typeTACN) {
      if (bIgnoreVertexNonTACNAtom(pBNS, u, v)) return 0;
      if (bIgnoreVertexNonTACNGroup(pBNS, u, v, SwitchEdge)) return 0;
    }
    const int bV = fastFindBase(v);
    if (bV == NO_VERTEX) {
      qSize += 1;
      scanQPtr[qSize] = v;
      mark(v, TREE_IN_1);
      mark(prim(v), TREE_IN_2);
      swPtr[v][0] = u;
      swPtr[v][1] = iuv;
      basePtr[prim(v)] = v;
      basePtr[v] = BLOSSOM_BASE;
      n += 1;
    } else if (treePtr[prim(v)] >= TREE_IN_2BLOSS
               && (swPtr[prim(u)][0] != prim(v) || get2ndEdgeVertex(pBNS, swPtr[prim(u)]) != prim(u))
               && bU != bV
               && !(typeTACN && bIgnoreVertexNonTACNGroup(pBNS, prim(v), u, SwitchEdge))) {
      n += 1;
      pBD->QSize = qSize;
      const int w = makeBlossom(pBNS, pBD, u, v, iuv, bU, bV);
      qSize = pBD->QSize;
      if (IS_BNS_ERROR(w)) { done = true; return w; }
      bU = w;
      if (prim(w) == Vertex_t) {
        done = true;
        int delta = findPathCap(pBNS, SwitchEdge, Vertex_s, Vertex_t, 10000);
        if (IS_BNS_ERROR(delta)) return delta;
        if (delta) pBNS->bChangeFlow |= bChangeFlow & BNS_EF_CHNG_FLOW;
        const int r = pullFlow(pBNS, SwitchEdge, Vertex_s, Vertex_t, delta, 0, bChangeFlow);
        return IS_BNS_ERROR(r) ? r : delta;
      }
    }
    return 0;
  };

  do {
    const int u = scanQPtr[k];
    int bU = fastFindBase(u);
    int swU0 = swPtr[u][0];
    int swU2 = (swU0 >= 0) ? get2ndEdgeVertex(pBNS, swPtr[u]) : NO_VERTEX;
    int n = 0;
    const int iu = u - 2;
    if (iu >= 0) {
      const BnsVertex& vu = verts[iu >> 1];
      if (vu.st_edge.cap > 0) {
        // neigh == 0: s/t edge
        {
          const int v = u & 1;
          const int iuv = -(v + 1);
          const int f = vu.st_edge.flow & EDGE_FLOW_MASK;
          const int rc = !(v & 1) ? f : (vu.st_edge.cap - f);
          if (rc > 0) {
            const int r = processEdge(u, bU, swU0, swU2, v, iuv, n);
            if (done) { pBD->QSize = qSize; return r; }
          }
        }
        // neigh >= 1: graph edges
        const int uBack = u & 1;
        const int* ieBase = iedges + vu.iedge;
        const int nAdj = vu.num_adj_edges;
        for (int j = 0; j < nAdj; j += 1) {
          const int iedge = ieBase[j];
          const BnsEdge& e = edges[iedge];
          if (!(e.cap & EDGE_FLOW_MASK) || e.forbidden) continue;
          const int f = e.flow & EDGE_FLOW_MASK;
          const int rc = uBack ? f : (e.cap - f);
          if (rc <= 0) continue;
          const int v = (iu ^ (2 * e.neighbor12 + 1)) + 2;
          if (bRadSearchPrelim && (v >> 1) > numAtoms) continue;
          const int r = processEdge(u, bU, swU0, swU2, v, iedge, n);
          if (done) { pBD->QSize = qSize; return r; }
        }
      }
    } else {
      const int uBit = u & 1;
      const bool skipLow = (!k && bRadSrchMode == RAD_SRCH_FROM_FICT);
      for (int i = 0; i < numVerts; i += 1) {
        const StEdge& se = verts[i].st_edge;
        if (!(se.cap & EDGE_FLOW_ST_MASK)) continue;
        const int v = 2 * i + 2 + uBit;
        if (skipLow && (v >> 1) <= numAtoms) continue;
        if (bRadSearchPrelim && (v >> 1) > numAtoms) continue;
        const int f = se.flow & EDGE_FLOW_MASK;
        const int rc = uBit ? f : (se.cap - f);
        if (rc <= 0) continue;
        const int iuv = -(v + 1);
        const int r = processEdge(u, bU, swU0, swU2, v, iuv, n);
        if (done) { pBD->QSize = qSize; return r; }
      }
    }
    if (bRadSearch && !n) {
      // the search stopped at u
      pBD->QSize = qSize;
      n = registerRadEndpoint(pBNS, pBD, u);
      qSize = pBD->QSize;
      if (IS_BNS_ERROR(n)) return n;
    }
    k += 1;
  } while (k <= qSize);
  pBD->QSize = qSize;
  return 0;
}

/** RegisterRadEndpoint: the radical a dead end of the search was reached from */
static int registerRadEndpoint(BnStruct* pBNS, BnData* pBD, int u) {
  auto& SwitchEdge = pBD->SwitchEdge;
  auto atomOf = [](int x) { return x / 2 - 1; };
  auto stFull = [&](int w) { return pBNS->vert[w].st_edge.cap == (pBNS->vert[w].st_edge.flow & EDGE_FLOW_ST_MASK); };
  switch (pBD->bRadSrchMode) {
    case RAD_SRCH_NORM: {
      int numFound = 0;
      while (u > Vertex_t && (u % 2 || u / 2 > pBNS->num_atoms)) u = getPrevVertex(pBNS, u, SwitchEdge)[0];
      const int w = atomOf(u);
      if (Vertex_t < u && w < pBNS->num_atoms && stFull(w)) {
        int v = u;
        const int uLast = u;
        while (v > Vertex_t) {
          u = v;
          v = getPrevVertex(pBNS, u, SwitchEdge)[0];
        }
        if (!(u % 2) && Vertex_t < u && (u = atomOf(u)) < pBNS->num_atoms
            && pBNS->vert[u].st_edge.cap > (pBNS->vert[u].st_edge.flow & EDGE_FLOW_ST_MASK)) {
          for (v = uLast; v > Vertex_t; v = getPrevVertex(pBNS, v, SwitchEdge)[0]) {
            int v2;
            if (!(v % 2) && (v2 = atomOf(v)) < pBNS->num_atoms && stFull(v2)) {
              if (pBNS->type_TACN) fail("inchi-norm: bRadChangesAtomType (a radical search with acid types) is not ported");
              int i = 0;
              for (; i < pBD->nNumRadEndpoints; i += 2) {
                if (u == pBD->RadEndpoints[i] && v2 == pBD->RadEndpoints[i + 1]) break;
              }
              if (i >= pBD->nNumRadEndpoints) {
                if (pBD->nNumRadEndpoints + 2 <= pBD->max_num_vertices) {
                  storeGrow(pBD->RadEndpoints, pBD->nNumRadEndpoints++, u);
                  storeGrow(pBD->RadEndpoints, pBD->nNumRadEndpoints++, v2);
                  numFound += 1;
                } else {
                  return BNS_VERT_EDGE_OVFL;
                }
              }
            }
          }
          if (numFound) return 1;
        }
      }
      break;
    }
    case RAD_SRCH_FROM_FICT: {
      int v = u;
      int w = NO_VERTEX;
      u = NO_VERTEX;
      while (v > Vertex_t) {
        u = v;
        if (!(v % 2) && v / 2 <= pBNS->num_atoms
            && pBNS->vert[v / 2 - 1].st_edge.cap - pBNS->vert[v / 2 - 1].st_edge.flow < 2) w = v;
        v = getPrevVertex(pBNS, u, SwitchEdge)[0];
      }
      v = u / 2 - 1;
      if (w == NO_VERTEX || u == NO_VERTEX || w % 2 || u == w || v < pBNS->num_atoms
          || pBNS->vert[v].st_edge.cap == pBNS->vert[v].st_edge.flow || (w = w / 2 - 1) >= pBNS->num_atoms) break;
      u = v;
      int i = 0;
      for (; i < pBD->nNumRadEndpoints; i += 2) {
        if (u == pBD->RadEndpoints[i] && w == pBD->RadEndpoints[i + 1]) break;
      }
      if (i >= pBD->nNumRadEndpoints) {
        if (pBD->nNumRadEndpoints + 2 <= pBD->max_num_vertices) {
          storeGrow(pBD->RadEndpoints, pBD->nNumRadEndpoints++, u);
          storeGrow(pBD->RadEndpoints, pBD->nNumRadEndpoints++, w);
          return 1;
        }
        return BNS_VERT_EDGE_OVFL;
      }
      break;
    }
    default:
      break;
  }
  return 0;
}

/** RunBalancedNetworkSearch */
static int runBnsSearch(BnStruct* pBNS, BnData* pBD, int bChangeFlow) {
  int delta = 0;
  int nSumDelta = 0;
  for (int pass = 0; pass < pBNS->max_altp; pass += 1) {
    pBNS->alt_path = &pBNS->altp[pass];
    pBNS->bChangeFlow = 0;
    delta = bnsSearch(pBNS, pBD, bChangeFlow);
    reInitBnData(pBD);
    if (delta > 0) {
      pBNS->num_altp += 1;
      nSumDelta += std::abs(delta);
    } else {
      break;
    }
  }
  if (IS_BNS_ERROR(delta)) return delta;
  return nSumDelta;
}

/** ReInitBnStructAltPaths */
static int reInitBnStructAltPaths(BnStruct* pBNS) {
  int i = 0;
  for (; i < pBNS->max_altp && i < BN_MAX_ALTP; i += 1) {
    AltPath& ap = pBNS->altp[i];
    ap.delta = 0;
    ap.pathLen = 0;
    ap.start = NO_VERTEX;
    ap.end = NO_VERTEX;
  }
  pBNS->alt_path = nullptr;
  pBNS->num_altp = 0;
  return i;
}

/** ReInitBnStruct */
static int reInitBnStruct(BnStruct* pBNS, Atoms& at, int numAt, int bRemoveGroupsFromAtoms) {
  int ret = 0;
  int i = 0;
  for (int k = 0; k < pBNS->num_edges; k += 1) if (pBNS->edge[k].pass) i += 1;
  ret += i * 100;
  for (int vfict = pBNS->num_atoms; vfict < pBNS->num_vertices; vfict += 1) {
    for (int kfict = 0; kfict < pBNS->vert[vfict].num_adj_edges; kfict += 1) {
      const int iedgefict = IE(pBNS, vfict, kfict);
      const int endpoint = pBNS->edge[iedgefict].neighbor12 ^ vfict;
      if (bRemoveGroupsFromAtoms && endpoint < numAt) {
        at[endpoint].c_point = 0;
        at[endpoint].endpoint = 0;
      }
      for (int k = 0; k < pBNS->vert[endpoint].num_adj_edges; k += 1) {
        const int iedge = IE(pBNS, endpoint, k);
        const int centerpoint = pBNS->edge[iedge].neighbor12 ^ endpoint;
        BnsEdge& e = pBNS->edge[iedge];
        e.cap = e.cap0;
        e.flow = e.flow0;
        e.pass = 0;
        e.forbidden &= pBNS->edge_forbidden_mask;
        pBNS->vert[centerpoint].st_edge.cap = pBNS->vert[centerpoint].st_edge.cap0;
        pBNS->vert[centerpoint].st_edge.flow = pBNS->vert[centerpoint].st_edge.flow0;
      }
      pBNS->vert[endpoint].st_edge.cap = pBNS->vert[endpoint].st_edge.cap0;
      pBNS->vert[endpoint].st_edge.flow = pBNS->vert[endpoint].st_edge.flow0;
      pBNS->vert[endpoint].type &= BNS_VERT_TYPE_ATOM;
    }
  }
  if (pBNS->num_edges > pBNS->num_bonds) {
    for (i = 0; i < pBNS->num_atoms; i += 1) {
      pBNS->vert[i].num_adj_edges = pBNS->vert[i].max_adj_edges - pBNS->nMaxAddEdges - NUM_KINDS_OF_GROUPS;
    }
  }
  reInitBnStructAltPaths(pBNS);
  pBNS->num_vertices = pBNS->num_atoms;
  pBNS->num_edges = pBNS->num_bonds;
  pBNS->num_added_atoms = 0;
  pBNS->num_t_groups = 0;
  pBNS->num_c_groups = 0;
  pBNS->num_added_edges = 0;
  return ret;
}

/** RestoreEdgeFlow */
static int restoreEdgeFlow(BnsEdge& edge, int delta, int bChangeFlow) {
  switch (bChangeFlow & BNS_EF_CHNG_RSTR) {
    case BNS_EF_CHNG_FLOW: edge.flow0 = edge.flow; break;
    case BNS_EF_CHNG_RSTR: edge.flow = edge.flow - delta; break;
    default: break;
  }
  return 0;
}

/** RestoreBnStructFlow */
static int restoreBnStructFlow(BnStruct* pBNS, int bChangeFlow) {
  int err = 0;
  for (int pass = pBNS->num_altp - 1; pass >= 0; pass -= 1) {
    AltPath& ap = *(pBNS->alt_path = &pBNS->altp[pass]);
    int v1 = ap.start;
    const int n = ap.pathLen;
    int delta = ap.delta;
    const int vLast = ap.end;
    int v2 = NO_VERTEX;
    if ((bChangeFlow & BNS_EF_CHNG_RSTR) == BNS_EF_CHNG_RSTR) pBNS->vert[v1].st_edge.flow -= delta;
    else if ((bChangeFlow & BNS_EF_SAVE_ALL) == BNS_EF_SAVE_ALL) pBNS->vert[v1].st_edge.flow0 = pBNS->vert[v1].st_edge.flow;
    for (int i = 0; i < n; i += 1, delta = -delta, v1 = v2) {
      const int ineigh1 = ap.ineigh[i][0];
      BnsEdge& edge = pBNS->edge[IE(pBNS, v1, ineigh1)];
      v2 = edge.neighbor12 ^ v1;
      restoreEdgeFlow(edge, delta, bChangeFlow);
      edge.pass = 0;
    }
    if (v2 != vLast) {
      err = BNS_PROGRAM_ERR;
    } else if ((bChangeFlow & BNS_EF_CHNG_RSTR) == BNS_EF_CHNG_RSTR) {
      pBNS->vert[v2].st_edge.flow += delta;
    } else if ((bChangeFlow & BNS_EF_SAVE_ALL) == BNS_EF_SAVE_ALL) {
      pBNS->vert[v2].st_edge.flow0 = pBNS->vert[v2].st_edge.flow;
    }
  }
  return err ? err : 0;
}

/** SetAtomBondType on at[v1].bond_type[i1] and its twin at[v2].bond_type[i2] */
static int setAtomBondType(BnsEdge& edge, Atoms& at, int v1, int i1, int v2, int i2, int delta, int bChangeFlow) {
  int flow1, flow2, ret = 0, bondMark = 0, bondType, newBondType;
  if (!edge.pass) return 0;
  switch (bChangeFlow & BNS_EF_CHNG_RSTR) {
    case 0: case BNS_EF_RSTR_FLOW: flow1 = edge.flow0; flow2 = flow1 + delta; break;
    case BNS_EF_CHNG_FLOW: case BNS_EF_CHNG_RSTR: flow2 = edge.flow; flow1 = edge.flow0; break;
    default: return 0;
  }
  const int bt12 = at[v1].bond_type[i1];
  if ((bChangeFlow & BNS_EF_CHNG_BONDS) && (bChangeFlow & BNS_EF_ALTR_NS) != BNS_EF_ALTR_NS) {
    newBondType = flow2 + BOND_SINGLE;
    if (bt12 != newBondType) {
      at[v1].bond_type[i1] = at[v2].bond_type[i2] = newBondType;
      ret += 1;
    }
    return ret;
  }
  if (!(bChangeFlow & BNS_EF_ALTR_BONDS)) return ret;
  if (flow1 == flow2) return ret;
  if (flow1 > flow2) { const int tmp = flow1; flow1 = flow2; flow2 = tmp; }
  switch (bondType = (bt12 & BOND_TYPE_MASK)) {
    case BOND_SINGLE: case BOND_DOUBLE: case BOND_TRIPLE:
      if (flow1 == 0 && flow2 == 1) {
        if (bChangeFlow & BNS_EF_SET_NOSTEREO) { bondMark = BOND_MARK_ALT12NS; bondType = BOND_ALT12NS; }
        else { bondMark = BOND_MARK_ALT12; bondType = BOND_ALTERN; }
      } else if (flow1 == 0 && flow2 == 2) { bondMark = BOND_MARK_ALT13; bondType = BOND_ALT_13; }
      else if (flow1 == 1 && flow2 == 2) { bondMark = BOND_MARK_ALT23; bondType = BOND_ALT_23; }
      else return BNS_BOND_ERR;
      break;
    case BOND_TAUTOM:
      if (flow1 == 0 && flow2 == 1) bondMark = BOND_MARK_ALT12NS;
      else if (flow1 == 1 && flow2 == 2) bondMark = BOND_MARK_ALT23;
      else return BNS_BOND_ERR;
      break;
    default: {
      newBondType = bondType;
      bondMark = bt12 & BOND_MARK_MASK;
      switch (bondMark) {
        case BOND_MARK_ALT12:
          if ((bChangeFlow & BNS_EF_SET_NOSTEREO) && flow1 == 0 && flow2 == 1) {
            bondMark = BOND_MARK_ALT12NS;
            newBondType = BOND_ALT12NS;
            break;
          }
          [[fallthrough]];
        case BOND_MARK_ALT12NS:
          if (flow1 == 2 || flow2 == 2) { bondMark = BOND_MARK_ALT123; newBondType = BOND_ALT_123; }
          break;
        case BOND_MARK_ALT13:
          if (flow1 == 1 || flow2 == 1) { bondMark = BOND_MARK_ALT123; newBondType = BOND_ALT_123; }
          break;
        case BOND_MARK_ALT23:
          if (flow1 == 0 || flow2 == 0) { bondMark = BOND_MARK_ALT123; newBondType = BOND_ALT_123; }
          break;
        case BOND_MARK_ALT123:
          break;
        case 0:
          if (flow1 == 0 && flow2 == 1) bondMark = BOND_MARK_ALT12;
          else if (flow1 == 0 && flow2 == 2) bondMark = BOND_MARK_ALT13;
          else if (flow1 == 1 && flow2 == 2) bondMark = BOND_MARK_ALT23;
          else return BNS_BOND_ERR;
          break;
        default:
          return BNS_BOND_ERR;
      }
      switch (bondType) {
        case BOND_TAUTOM: break;
        case BOND_ALTERN: case BOND_ALT12NS: case BOND_ALT_123: case BOND_ALT_13: case BOND_ALT_23:
          bondType = newBondType; break;
        default: return BNS_BOND_ERR;
      }
    }
  }
  newBondType = bondType | bondMark;
  if (newBondType != bt12) {
    at[v1].bond_type[i1] = at[v2].bond_type[i2] = newBondType;
    ret += 1;
  }
  return ret;
}

/** SetBondsFromBnStructFlow */
static int setBondsFromBnStructFlow(BnStruct* pBNS, Atoms& at, int numAtoms, int bChangeFlow0) {
  int ret = 0, err = 0;
  const int bChangeFlow = bChangeFlow0 & ~BNS_EF_SET_NOSTEREO;
  for (int pass = pBNS->num_altp - 1; pass >= 0; pass -= 1) {
    AltPath& ap = *(pBNS->alt_path = &pBNS->altp[pass]);
    int v1 = ap.start;
    const int n = ap.pathLen;
    int delta = ap.delta;
    const int vLast = ap.end;
    int bChangeFlowAdd;
    if ((bChangeFlow0 & BNS_EF_SET_NOSTEREO)
        && (pBNS->vert[v1].st_edge.cap0 > pBNS->vert[v1].st_edge.flow0
            || pBNS->vert[vLast].st_edge.cap0 > pBNS->vert[vLast].st_edge.flow0)) {
      bChangeFlowAdd = BNS_EF_SET_NOSTEREO;
      ret |= 2;
    } else {
      bChangeFlowAdd = 0;
    }
    if ((bChangeFlow & BNS_EF_CHNG_RSTR) != BNS_EF_CHNG_RSTR
        && (bChangeFlow & BNS_EF_SAVE_ALL) == BNS_EF_SAVE_ALL && v1 < numAtoms) {
      fail("inchi-norm: SetAtomRadAndChemValFromVertexCapFlow is not ported");
    }
    pBNS->vert[v1].st_edge.pass = 0;
    int v0 = NO_VERTEX;
    int v2 = NO_VERTEX;
    for (int i = 0; i < n; i += 1, delta = -delta, v0 = v1, v1 = v2) {
      const int ineigh1 = ap.ineigh[i][0];
      const int ineigh2 = ap.ineigh[i][1];
      BnsEdge& edge = pBNS->edge[IE(pBNS, v1, ineigh1)];
      v2 = edge.neighbor12 ^ v1;
      if ((bChangeFlow & BNS_EF_CHNG_BONDS) && v1 < numAtoms) {
        if (v0 >= numAtoms && v2 < numAtoms) at[v1].chem_bonds_valence += delta;
        else if (v0 < numAtoms && v2 >= numAtoms && v0 != NO_VERTEX) at[v1].chem_bonds_valence -= delta;
      }
      if (!edge.pass) continue;
      if (v1 < numAtoms && ineigh1 < at[v1].valence && v2 < numAtoms && ineigh2 < at[v2].valence) {
        if ((bChangeFlow0 & BNS_EF_ALTR_NS) == BNS_EF_ALTR_NS && (bChangeFlow0 & BNS_EF_SAVE_ALL) == BNS_EF_SAVE_ALL) {
          bChangeFlowAdd = at[v1].nRingSystem != at[v2].nRingSystem ? BNS_EF_ALTR_NS : 0;
        }
        const int r = setAtomBondType(edge, at, v1, ineigh1, v2, ineigh2, delta, bChangeFlow | bChangeFlowAdd);
        if (r < 0) err = BNS_PROGRAM_ERR;
        else ret |= r > 0 ? 1 : 0;
      }
      edge.pass = 0;
    }
    if (v2 != vLast) {
      err = BNS_PROGRAM_ERR;
    } else if ((bChangeFlow & BNS_EF_CHNG_RSTR) != BNS_EF_CHNG_RSTR
               && (bChangeFlow & BNS_EF_SAVE_ALL) == BNS_EF_SAVE_ALL && v2 < numAtoms) {
      fail("inchi-norm: SetAtomRadAndChemValFromVertexCapFlow is not ported");
    }
    pBNS->vert[v2].st_edge.pass = 0;
  }
  return err ? err : ret;
}

/** nBondsValenceInpAt: [valence, nAltBonds, nNumWrong] */
static std::array<int, 3> nBondsValenceInpAt(const InpAtom& a) {
  int nBondsValence = 0, nAltBonds = 0, nNumWrong = 0;
  for (int j = 0; j < a.valence; j += 1) {
    const int bt = a.bond_type[j] & BOND_TYPE_MASK;
    switch (bt) {
      case 0: case BOND_SINGLE: case BOND_DOUBLE: case BOND_TRIPLE: nBondsValence += bt; break;
      case BOND_ALTERN: nAltBonds += 1; break;
      default: nNumWrong += 1;
    }
  }
  switch (nAltBonds) {
    case 0: break;
    case 1: nBondsValence += 1; nNumWrong += 1; break;
    default: nBondsValence += nAltBonds + 1; break;
  }
  return {nBondsValence, nAltBonds, nNumWrong};
}

/** BnsAdjustFlowBondsRad */
static int bnsAdjustFlowBondsRad(BnStruct* pBNS, BnData* pBD, Atoms& at, int numAtoms) {
  int bError = 0, nOrigDelta = 0, ret, numRemoved;
  for (int i = 0; i < numAtoms; i += 1) {
    auto r = nBondsValenceInpAt(at[i]);
    const int valen = r[0], nAltBonds = r[1], bIgnore0 = r[2];
    const int nValMinusBondsVal = at[i].chem_bonds_valence - valen;
    const int bIgnore = bIgnore0 + (nAltBonds > 3 ? 1 : 0);
    if (!bIgnore && nValMinusBondsVal > 0) fail("inchi-norm: input bonds below the chemical valence (BnsAdjustFlowBondsRad) are not ported");
  }
  do {
    numRemoved = 0;
    ret = runBnsSearch(pBNS, pBD, BNS_EF_CHNG_FLOW);
    if (IS_BNS_ERROR(ret)) {
      bError = ret;
    } else {
      nOrigDelta += ret;
      numRemoved = pBNS->num_altp;
      if (ret > 0) fail("inchi-norm: BnsAdjustFlowBondsRad found a path (SAVE_ALL) - not ported");
      reInitBnStructAltPaths(pBNS);
    }
  } while (numRemoved && numRemoved == pBNS->max_altp && !bError);
  return bError ? bError : nOrigDelta;
}

/** nMinFlow2Check */
static int nMinFlow2Check(BnStruct* pBNS, int iedge) {
  const BnsEdge* edges = pBNS->edge.data();
  const BnsEdge& e = edges[iedge];
  const int f12 = e.flow & EDGE_FLOW_MASK;
  if (f12 > 0) {
    const int* iedges = pBNS->iedgeArr.data();
    const BnsVertex& vv1 = pBNS->vert[e.neighbor1];
    const BnsVertex& vv2 = pBNS->vert[e.neighbor1 ^ e.neighbor12];
    const int* ie1 = iedges + vv1.iedge;
    const int n1 = vv1.num_adj_edges;
    const int* ie2 = iedges + vv2.iedge;
    const int n2 = vv2.num_adj_edges;
    int rescap1 = 0, rescap2 = 0;
    for (int i = 0; i < n1; i += 1) {
      const int ie = ie1[i];
      if (ie == iedge) continue;
      rescap1 += (edges[ie].cap & EDGE_FLOW_MASK) - (edges[ie].flow & EDGE_FLOW_MASK);
    }
    for (int i = 0; i < n2; i += 1) {
      const int ie = ie2[i];
      if (ie == iedge) continue;
      rescap2 += (edges[ie].cap & EDGE_FLOW_MASK) - (edges[ie].flow & EDGE_FLOW_MASK);
    }
    int rescap12 = std::min(rescap1, rescap2);
    rescap12 = std::min(rescap12, f12);
    return f12 - rescap12;
  }
  return 0;
}
static int nCurFlow2Check(BnStruct* pBNS, int iedge) { return pBNS->edge[iedge].flow & EDGE_FLOW_MASK; }
static int nMaxFlow2Check(BnStruct* pBNS, int iedge) {
  int m = pBNS->edge[iedge].cap & EDGE_FLOW_MASK;
  if (m > MAX_BOND_EDGE_CAP) m = MAX_BOND_EDGE_CAP;
  return m;
}

static std::vector<Fcd> newFcdArray() { return std::vector<Fcd>(BNS_MAX_NUM_FLOW_CHANGES + 1); }
static int stMask(int x, int d) { return ((x & EDGE_FLOW_ST_MASK) - d) | (x & ~EDGE_FLOW_ST_MASK); }

/** bSetFlowToCheckOneBond */
static int bSetFlowToCheckOneBond(BnStruct* pBNS, int iedge, int flow, std::vector<Fcd>& fcd) {
  BnsEdge& pEdge = pBNS->edge[iedge];
  const int f12 = pEdge.flow & EDGE_FLOW_MASK;
  int ifcd = 0;
  int nDots = 0;
  fcd[ifcd].iedge = NO_VERTEX;
  auto saveFcd = [&](int ie, const BnsEdge& e, int v1, int v2) {
    Fcd& r = fcd[ifcd];
    r.iedge = ie; r.flow = e.flow; r.cap = e.cap;
    r.v1 = v1; r.flow_st1 = pBNS->vert[v1].st_edge.flow; r.cap_st1 = pBNS->vert[v1].st_edge.cap;
    r.v2 = v2;
    if (v2 != NO_VERTEX) { r.flow_st2 = pBNS->vert[v2].st_edge.flow; r.cap_st2 = pBNS->vert[v2].st_edge.cap; }
    else { r.flow_st2 = 0; r.cap_st2 = 0; }
    fcd[++ifcd].iedge = NO_VERTEX;
  };
  if (f12 < flow) {
    const int v1 = pEdge.neighbor1;
    const int v2 = v1 ^ pEdge.neighbor12;
    StEdge& V1 = pBNS->vert[v1].st_edge;
    StEdge& V2 = pBNS->vert[v2].st_edge;
    if ((V1.cap & EDGE_FLOW_ST_MASK) < flow || (V2.cap & EDGE_FLOW_ST_MASK) < flow) return BNS_CANT_SET_BOND;
    if ((V1.flow & EDGE_FLOW_ST_MASK) < f12 || (V2.flow & EDGE_FLOW_ST_MASK) < f12) return BNS_CAP_FLOW_ERR;
    saveFcd(iedge, pEdge, v1, v2);
    pEdge.pass |= 64;
    int delta1 = flow - f12;
    int delta2 = delta1;
    if (f12 > 0) {
      V1.cap = stMask(V1.cap, f12);
      V2.cap = stMask(V2.cap, f12);
      V1.flow = stMask(V1.flow, f12);
      V2.flow = stMask(V2.flow, f12);
      pEdge.flow = pEdge.flow & ~EDGE_FLOW_MASK;
    }
    pEdge.cap = pEdge.cap & ~EDGE_FLOW_MASK;
    int stEdgeRescap = (V1.cap & EDGE_FLOW_ST_MASK) - (V1.flow & EDGE_FLOW_ST_MASK);
    while (stEdgeRescap && delta1) { stEdgeRescap -= 1; delta1 -= 1; V1.cap = stMask(V1.cap, 1); nDots -= 1; }
    stEdgeRescap = (V2.cap & EDGE_FLOW_ST_MASK) - (V2.flow & EDGE_FLOW_ST_MASK);
    while (stEdgeRescap && delta2) { stEdgeRescap -= 1; delta2 -= 1; V2.cap = stMask(V2.cap, 1); nDots -= 1; }
    const int pairs[2][2] = {{v1, 1}, {v2, 2}};
    for (const auto& pr : pairs) {
      const int vv = pr[0], which = pr[1];
      for (int i = 0; (which == 1 ? delta1 : delta2) && i < pBNS->vert[vv].num_adj_edges; i += 1) {
        const int iedgeI = IE(pBNS, vv, i);
        if (iedgeI == iedge) continue;
        BnsEdge& pEdgeI = pBNS->edge[iedgeI];
        if (pEdgeI.forbidden) continue;
        int f = pEdgeI.flow & EDGE_FLOW_MASK;
        if (f) {
          const int vI = pEdgeI.neighbor12 ^ vv;
          saveFcd(iedgeI, pEdgeI, vI, NO_VERTEX);
          pEdgeI.pass |= 64;
          while (f && (which == 1 ? delta1 : delta2)) {
            f -= 1;
            if (which == 1) delta1 -= 1; else delta2 -= 1;
            pEdgeI.flow = ((pEdgeI.flow & EDGE_FLOW_MASK) - 1) | (pEdgeI.flow & ~EDGE_FLOW_MASK);
            pBNS->vert[vI].st_edge.flow = stMask(pBNS->vert[vI].st_edge.flow, 1);
            pBNS->vert[vv].st_edge.cap = stMask(pBNS->vert[vv].st_edge.cap, 1);
            pBNS->vert[vv].st_edge.flow = stMask(pBNS->vert[vv].st_edge.flow, 1);
            nDots += 1;
          }
        }
      }
    }
    if (delta1 || delta2) return BNS_CANT_SET_BOND;
  }
  if (f12 >= flow) {
    const int v1 = pEdge.neighbor1;
    const int v2 = v1 ^ pEdge.neighbor12;
    StEdge& V1 = pBNS->vert[v1].st_edge;
    StEdge& V2 = pBNS->vert[v2].st_edge;
    if ((V1.flow & EDGE_FLOW_ST_MASK) < f12 || (V2.flow & EDGE_FLOW_ST_MASK) < f12
        || (V1.cap & EDGE_FLOW_ST_MASK) < flow || (V2.cap & EDGE_FLOW_ST_MASK) < flow) return BNS_CAP_FLOW_ERR;
    saveFcd(iedge, pEdge, v1, v2);
    pEdge.pass |= 64;
    const int delta = f12 - flow;
    V1.flow = stMask(V1.flow, f12);
    V2.flow = stMask(V2.flow, f12);
    V1.cap = stMask(V1.cap, flow);
    V2.cap = stMask(V2.cap, flow);
    pEdge.flow = pEdge.flow & ~EDGE_FLOW_MASK;
    pEdge.cap = pEdge.cap & ~EDGE_FLOW_MASK;
    nDots = 2 * delta;
  }
  return nDots;
}

/** bRestoreFlowAfterCheckOneBond */
static int bRestoreFlowAfterCheckOneBond(BnStruct* pBNS, std::vector<Fcd>& fcd) {
  int ifcd = 0;
  for (; fcd[ifcd].iedge != NO_VERTEX; ifcd += 1) {}
  for (ifcd -= 1; ifcd >= 0; ifcd -= 1) {
    BnsEdge& pEdge = pBNS->edge[fcd[ifcd].iedge];
    pEdge.flow = fcd[ifcd].flow;
    pEdge.cap = fcd[ifcd].cap;
    pEdge.pass = 0;
    const int v1 = fcd[ifcd].v1;
    if (v1 != NO_VERTEX) {
      pBNS->vert[v1].st_edge.flow = fcd[ifcd].flow_st1;
      pBNS->vert[v1].st_edge.cap = fcd[ifcd].cap_st1;
      pBNS->vert[v1].st_edge.pass = 0;
    }
    const int v2 = fcd[ifcd].v2;
    if (v2 != NO_VERTEX) {
      pBNS->vert[v2].st_edge.flow = fcd[ifcd].flow_st2;
      pBNS->vert[v2].st_edge.cap = fcd[ifcd].cap_st2;
      pBNS->vert[v2].st_edge.pass = 0;
    }
  }
  return 0;
}

/** bSetBondsAfterCheckOneBond */
static int bSetBondsAfterCheckOneBond(BnStruct* pBNS, std::vector<Fcd>& fcd, int nTestFlow, Atoms& at, int numAtoms,
                                      int bChangeFlow0) {
  int nChanges = 0, bError = 0;
  bChangeFlow0 &= ~BNS_EF_CHNG_RSTR;
  if (!bChangeFlow0) return 0;
  int bChangeFlow = bChangeFlow0 & ~BNS_EF_SET_NOSTEREO;
  int ifcd = 0;
  if (bChangeFlow0 & BNS_EF_SET_NOSTEREO) {
    for (ifcd = 0; fcd[ifcd].iedge != NO_VERTEX; ifcd += 1) {
      BnsEdge& pEdge = pBNS->edge[fcd[ifcd].iedge];
      if (!pEdge.pass) continue;
      const int newFlow = (!ifcd && nTestFlow >= 0) ? nTestFlow : pEdge.flow;
      const int v1 = pEdge.neighbor1;
      const int v2 = pEdge.neighbor12 ^ v1;
      if (v1 < numAtoms && v2 < numAtoms && newFlow != pEdge.flow0) {
        const StEdge& A = pBNS->vert[v1].st_edge;
        const StEdge& B = pBNS->vert[v2].st_edge;
        if ((A.cap0 == A.flow0) != (A.cap == A.flow) || (B.cap0 == B.flow0) != (B.cap == B.flow)) {
          bChangeFlow |= BNS_EF_SET_NOSTEREO;
          nChanges |= BNS_EF_SET_NOSTEREO;
        }
      }
    }
  } else {
    for (ifcd = 0; fcd[ifcd].iedge != NO_VERTEX; ifcd += 1) {}
  }
  for (ifcd -= 1; ifcd >= 0; ifcd -= 1) {
    BnsEdge& pEdge = pBNS->edge[fcd[ifcd].iedge];
    if (!pEdge.pass) continue;
    const int newFlow = (!ifcd && nTestFlow >= 0) ? nTestFlow : pEdge.flow;
    const int v1 = pEdge.neighbor1;
    const int v2 = pEdge.neighbor12 ^ v1;
    if (v1 < numAtoms && v2 < numAtoms && bChangeFlow && newFlow != pEdge.flow0) {
      const int r = setAtomBondType(pEdge, at, v1, pEdge.neigh_ord[0], v2, pEdge.neigh_ord[1], newFlow - pEdge.flow0, bChangeFlow);
      if (!IS_BNS_ERROR(r)) nChanges |= r > 0 ? 1 : 0;
      else bError = r;
    }
    pEdge.pass = 0;
  }
  return bError ? bError : nChanges;
}

/** bNeedToTestTheFlow */
static int bNeedToTestTheFlow(int bondType, int nTestFlow, int bTestForNonStereoBond) {
  const int nBondType = BOND_TYPE_MASK & bondType;
  const int nBondAttrib = BOND_MARK_MASK & bondType;
  if (bTestForNonStereoBond) {
    if (nBondAttrib || nBondType == BOND_ALTERN || nBondType == BOND_ALT12NS) {
      switch (nTestFlow) {
        case 0: if (nBondAttrib == BOND_MARK_ALT12NS || nBondAttrib == BOND_MARK_ALT123 || nBondAttrib == BOND_MARK_ALT13) return 0; break;
        case 1: if (nBondAttrib == BOND_MARK_ALT12NS || nBondAttrib == BOND_MARK_ALT123 || nBondAttrib == BOND_MARK_ALT23) return 0; break;
        case 2: if (nBondAttrib == BOND_MARK_ALT13 || nBondAttrib == BOND_MARK_ALT123 || nBondAttrib == BOND_MARK_ALT23) return 0; break;
        default: break;
      }
    }
  } else if (nBondAttrib || nBondType == BOND_ALTERN || nBondType == BOND_ALT12NS) {
    switch (nTestFlow) {
      case 0: if (nBondAttrib == BOND_MARK_ALT12 || nBondAttrib == BOND_MARK_ALT12NS || nBondAttrib == BOND_MARK_ALT123 || nBondAttrib == BOND_MARK_ALT13) return 0; break;
      case 1: if (nBondAttrib == BOND_MARK_ALT12 || nBondAttrib == BOND_MARK_ALT12NS || nBondAttrib == BOND_MARK_ALT123 || nBondAttrib == BOND_MARK_ALT23) return 0; break;
      case 2: if (nBondAttrib == BOND_MARK_ALT13 || nBondAttrib == BOND_MARK_ALT123 || nBondAttrib == BOND_MARK_ALT23) return 0; break;
      default: break;
    }
  }
  return 1;
}

/** BnsTestAndMarkAltBonds */
static int bnsTestAndMarkAltBonds(BnStruct* pBNS, BnData* pBD, Atoms& at, int numAtoms, std::vector<Fcd>& fcd,
                                  int bChangeFlow, int nBondTypeToTest) {
  int bError = 0, nChanges = 0, ret;
  const int bTestForNonStereoBond = pBNS->tot_st_cap > pBNS->tot_st_flow ? 1 : 0;
  for (int iat = 0; iat < numAtoms && !bError; iat += 1) {
    for (int ineigh = 0; ineigh < at[iat].valence && !bError; ineigh += 1) {
      const int neigh = at[iat].neighbor[ineigh];
      if (neigh < iat) continue;
      const int iedge = IE(pBNS, iat, ineigh);
      if (pBNS->edge[iedge].forbidden) continue;
      if (nBondTypeToTest && (at[iat].bond_type[ineigh] & BOND_TYPE_MASK) != nBondTypeToTest) continue;
      int nMinFlow = nMinFlow2Check(pBNS, iedge);
      const int nMaxFlow = nMaxFlow2Check(pBNS, iedge);
      const int nCurFlow = nCurFlow2Check(pBNS, iedge);
      if (nMinFlow == nMaxFlow) {
        if (nMaxFlow && bTestForNonStereoBond) {
          const int t = nMaxFlow - (pBNS->tot_st_cap - pBNS->tot_st_flow);
          nMinFlow = std::max(0, t);
        } else {
          continue;
        }
      }
      for (int nTestFlow = nMinFlow; nTestFlow <= nMaxFlow && !bError; nTestFlow += 1) {
        if (nTestFlow == nCurFlow) continue;
        if (!bNeedToTestTheFlow(at[iat].bond_type[ineigh], nTestFlow, bTestForNonStereoBond)) continue;
        const int nDots = bSetFlowToCheckOneBond(pBNS, iedge, nTestFlow, fcd);
        if (IS_BNS_ERROR(nDots)) {
          if (nDots == BNS_CANT_SET_BOND) {
            ret = bRestoreFlowAfterCheckOneBond(pBNS, fcd);
            if (!IS_BNS_ERROR(ret)) continue;
          }
          bError = nDots;
        } else if (nDots > 0) {
          ret = runBnsSearch(pBNS, pBD, bChangeFlow);
          if (IS_BNS_ERROR(ret)) {
            bError = ret;
          } else if (ret > 0) {
            if (2 * ret == nDots) {
              ret = bSetBondsAfterCheckOneBond(pBNS, fcd, nTestFlow, at, numAtoms, bChangeFlow);
              if (IS_BNS_ERROR(ret)) {
                bError = ret;
              } else {
                nChanges += ret & 1;
                ret = setBondsFromBnStructFlow(pBNS, at, numAtoms, bChangeFlow);
                if (IS_BNS_ERROR(ret)) bError = ret;
                else if (ret >= 0) nChanges += ret & 1;
                else bError = ret;
              }
            }
            ret = restoreBnStructFlow(pBNS, bChangeFlow & BNS_EF_CHNG_RSTR);
            if (IS_BNS_ERROR(ret)) bError = ret;
          }
          reInitBnStructAltPaths(pBNS);
        } else if (nDots == 0) {
          ret = bSetBondsAfterCheckOneBond(pBNS, fcd, nTestFlow, at, numAtoms, bChangeFlow);
          if (IS_BNS_ERROR(ret)) bError = ret;
          else nChanges += ret & 1;
        }
        ret = bRestoreFlowAfterCheckOneBond(pBNS, fcd);
        if (IS_BNS_ERROR(ret)) bError = ret;
      }
    }
  }
  return bError ? bError : nChanges;
}

/** remove_alt_bond_marks */
static void removeAltBondMarks(Atoms& at, int numAtoms) {
  for (int i = 0; i < numAtoms; i += 1) {
    for (int j = 0; j < at[i].valence; j += 1) at[i].bond_type[j] &= BOND_TYPE_MASK;
  }
}

/** ReInitBnStructForAltBns (bUnknAltAsNoStereo = 0) */
static int reInitBnStructForAltBns(BnStruct* pBNS, Atoms& at, int numAtoms) {
  int numToTest = 0;
  const int ret = reInitBnStruct(pBNS, at, numAtoms, 0);
  if (ret || pBNS->num_atoms != numAtoms || pBNS->num_vertices != numAtoms || pBNS->num_bonds != pBNS->num_edges) {
    return BNS_REINIT_ERR;
  }
  for (int v = 0; v < numAtoms; v += 1) {
    BnsVertex& pAtom = pBNS->vert[v];
    for (int j = 0; j < pAtom.num_adj_edges; j += 1) {
      BnsEdge& pBond = pBNS->edge[IE(pBNS, v, j)];
      if (pBond.neighbor1 == v) {
        int bondType = at[v].bond_type[j] & BOND_TYPE_MASK;
        const int v2 = pBond.neighbor12 ^ v;
        if (at[v].endpoint || at[v2].endpoint) bondType = 0;
        switch (bondType) {
          case BOND_ALTERN: pBond.pass = BT_ALTERN_BOND; numToTest += 1; break;
          case BOND_ALT_123: case BOND_ALT_13: case BOND_ALT_23: pBond.pass = BT_OTHER_ALTERN_BOND; break;
          case BOND_TAUTOM: pBond.pass = BT_TAUTOM_BOND; break;
          case BOND_ALT12NS: pBond.pass = BT_ALTERN_NS_BOND; break;
          default: pBond.pass = BT_IGNORE_BOND; break;
        }
        pBond.cap = 0; pBond.flow = 0;  // JS: cap = flow = cap = 0 (nBondNonStereoAltBns = nBlockNumberAltBns = nNumAtInBlockAltBns = 0)
        pBond.forbidden &= pBNS->edge_forbidden_mask;
      }
    }
    pAtom.st_edge.cap0 = pAtom.st_edge.cap = pAtom.st_edge.flow0 = pAtom.st_edge.flow = 0;
  }
  return numToTest;
}

/** MarkRingSystemsAltBns: biconnected blocks of the alternating bonds */
static int markRingSystemsAltBns(BnStruct* pBNS) {
  auto& at = pBNS->vert;
  auto& bond = pBNS->edge;
  const int numAtoms = pBNS->num_atoms;
  const int numEdges = pBNS->num_bonds;
  std::vector<int> nStackAtom(numAtoms, 0), nRingStack(numAtoms, 0), nDfsNumber(numAtoms, 0), nLowNumber(numAtoms, 0);
  const bool hasBondStack = numEdges != 0;
  std::vector<int> nBondStack(numEdges, 0);
  std::vector<int> cNeighNumb(numAtoms, 0);
  int nNumRingSystems = 0;
  for (int start = 0; start < numAtoms; start += 1) {
    if (nDfsNumber[start]) continue;
    bool found = false;
    for (int i = 0; i < at[start].num_adj_edges; i += 1) {
      if (bond[IE(pBNS, start, i)].pass & BT_ALTERN_BOND) { found = true; break; }
    }
    if (!found) continue;
    int u = start;
    int nDfs = 0;
    int nTopStackAtom = -1;
    int nTopRingStack = -1;
    int nTopBondStack = -1;
    std::fill(cNeighNumb.begin(), cNeighNumb.end(), 0);
    nLowNumber[u] = nDfsNumber[u] = ++nDfs;
    storeGrow(nStackAtom, ++nTopStackAtom, u);
    storeGrow(nRingStack, ++nTopRingStack, u);
    int i, j, w;
    do {
      while ((i = nStackAtom[nTopStackAtom], j = cNeighNumb[i], at[i].num_adj_edges > j)) {
        cNeighNumb[i] += 1;
        w = IE(pBNS, i, j);
        if (!(bond[w].pass & BT_ALT_BOND_MASK)) continue;
        u = bond[w].neighbor12 ^ i;
        if (!nDfsNumber[u] && hasBondStack) {
          storeGrow(nStackAtom, ++nTopStackAtom, u);
          storeGrow(nRingStack, ++nTopRingStack, u);
          storeGrow(nBondStack, ++nTopBondStack, w);
          nLowNumber[u] = nDfsNumber[u] = ++nDfs;
        } else if (!nTopStackAtom || u != nStackAtom[nTopStackAtom - 1]) {
          if (nDfsNumber[u] < nDfsNumber[i] && hasBondStack) {
            storeGrow(nBondStack, ++nTopBondStack, w);
            if (nLowNumber[i] > nDfsNumber[u]) nLowNumber[i] = nDfsNumber[u];
          }
        }
      }
      cNeighNumb[i] = 0;
      if (i != start) {
        u = nStackAtom[nTopStackAtom - 1];
        if (nLowNumber[i] >= nDfsNumber[u]) {
          nNumRingSystems += 1;
          int nNumAtInRingSystem = 1;
          while (nTopRingStack >= 0) {
            j = nRingStack[nTopRingStack--];
            nNumAtInRingSystem += 1;
            if (i == j) break;
          }
          while (nTopBondStack >= 0) {
            w = nBondStack[nTopBondStack--];
            bond[w].flow = nNumRingSystems;      // nBlockNumberAltBns
            bond[w].cap = nNumAtInRingSystem;    // nNumAtInBlockAltBns
            if ((i == bond[w].neighbor1 && u == (i ^ bond[w].neighbor12))
                || (u == bond[w].neighbor1 && i == (u ^ bond[w].neighbor12))) break;
          }
        } else if (nLowNumber[u] > nLowNumber[i]) {
          nLowNumber[u] = nLowNumber[i];
        }
      }
    } while (--nTopStackAtom >= 0);
  }
  return nNumRingSystems;
}

/** MarkNonStereoAltBns (bUnknAltAsNoStereo = 0) */
static int markNonStereoAltBns(BnStruct* pBNS, Atoms& at, int numAtoms) {
  int ret = 0;
  if (pBNS->num_atoms != numAtoms || pBNS->num_vertices != numAtoms || pBNS->num_bonds != pBNS->num_edges) return BNS_REINIT_ERR;
  for (int ibond = 0; ibond < pBNS->num_bonds; ibond += 1) {
    BnsEdge& pBond = pBNS->edge[ibond];
    if (pBond.pass != BT_ALTERN_BOND && pBond.pass != BT_IGNORE_BOND) continue;
    const int iat1 = pBond.neighbor1;
    const int iat2 = pBond.neighbor12 ^ iat1;
    const int ib1 = pBond.neigh_ord[0];
    const int ib2 = pBond.neigh_ord[1];
    if ((pBond.pass == BT_ALTERN_BOND && pBond.cap <= 3)
        || (pBond.pass == BT_IGNORE_BOND && (at[iat1].bond_type[ib1] & BOND_TYPE_MASK) == BOND_ALTERN)) {
      at[iat1].bond_type[ib1] = at[iat2].bond_type[ib2] = BOND_ALT12NS;
      ret += 1;
    }
  }
  return ret;
}

// ===== p5-taut.js: ichitaut.c / ichiqueu.c mobile-H (tautomeric) groups, the alternating-path checks
// (bExistsAltPath and its BNS set-up/restore), the radical endpoints (SetRadEndpoints2 ...) and
// MarkTautomerGroups with its ring searches.

// FindAccessibleEndPoints' n = { ep: nNumEndPoints, bp: nNumBondPos }
struct NEpBp { int ep = 0, bp = 0; };
// DFS_FindTautInARing's path element
struct DfsPathItem { int at_no = 0, bond_type = 0, bond_pos = -1; };
// the ring search's shared state (JS ctx object)
struct TautRingCtx {
  Atoms* atom = nullptr;
  std::vector<EndPoint>* EndPoint_ = nullptr;
  std::vector<BondPos>* BondPos_ = nullptr;
  int nMaxEP = 0, nMaxBP = 0;
  NEpBp* n = nullptr;
  BnStruct* pBNS = nullptr;
  BnData* pBD = nullptr;
  int numAtoms = 0;
};
using CheckDfsRing = int (*)(TautRingCtx&, std::vector<DfsPathItem>&, int, int, int, int);

// apc.nOldCapsVert[i]: a JS array that a store past its end grows
template <class A>
static void setOldCap(A& a, int i, int v) {
  if constexpr (std::is_same_v<A, std::vector<int>>) {
    if (i >= (int)a.size()) a.resize(i + 1, 0);
    a[i] = v;
  } else {
    if (i >= (int)a.size()) fail("inchi-norm: nOldCapsVert overflow (a JS array would grow here)");
    a[i] = v;
  }
}

static EndPoint newEndPoint() { return EndPoint{}; }
static void copyEndPoint(EndPoint& d, const EndPoint& s) {
  for (int k = 0; k < 5; k += 1) d.num[k] = s.num[k];
  for (int k = 0; k < TG_NUM_DA; k += 1) d.num_DA[k] = s.num_DA[k];
  d.nGroupNumber = s.nGroupNumber; d.nEquNumber = s.nEquNumber; d.nAtomNumber = s.nAtomNumber;
}
static void clearEndPoint(EndPoint& d) {
  d.num.fill(0); d.num_DA.fill(0); d.nGroupNumber = 0; d.nEquNumber = 0; d.nAtomNumber = 0;
}
static TGroup newTGroup() { return TGroup{}; }
static void copyTGroup(TGroup& d, const TGroup& s) {
  for (int k = 0; k < 5; k += 1) d.num[k] = s.num[k];
  for (int k = 0; k < TG_NUM_DA; k += 1) d.num_DA[k] = s.num_DA[k];
  d.iWeight = s.iWeight; d.nGroupNumber = s.nGroupNumber; d.nNumEndpoints = s.nNumEndpoints;
  d.nFirstEndpointAtNoPos = s.nFirstEndpointAtNoPos;
}
static void clearTGroup(TGroup& d) { TGroup z; copyTGroup(d, z); }
static BondPos newBondPos() { return BondPos{}; }
static Tni newTni() { return Tni{}; }
static TGroupInfo newTGroupInfo() { return TGroupInfo{}; }

static int ALLOWED_EDGE(BnStruct* pBNS, int iat, int ibond) {
  return !pBNS || !pBNS->edge[IE(pBNS, iat, ibond)].forbidden;
}

/** nGetEndpointInfo */
static int nGetEndpointInfo(Atoms& atom, int iat, Eif& eif) {
  const InpAtom& a = atom[iat];
  if (a.radical && a.radical != RADICAL_SINGLET) return 0;
  int nEndpointValence = getEndpointValence(a.el_number);
  if (!nEndpointValence) return 0;
  if (nEndpointValence <= a.valence) return 0;
  if (a.charge == -1 || a.charge == 0) {
    if (nEndpointValence < a.chem_bonds_valence) return 0;
    int nMobile = a.num_H + (a.charge == -1 ? 1 : 0);
    if (nMobile + a.chem_bonds_valence != nEndpointValence) return 0;
    switch (a.chem_bonds_valence - a.valence) {
      case 0: eif.cDonor = 1; eif.cAcceptor = 0; break;
      case 1: eif.cDonor = 0; eif.cAcceptor = 1; break;
      default: return 0;
    }
    eif.cMobile = nMobile;
    eif.cNeutralBondsValence = nEndpointValence - nMobile;
    eif.cMoveableCharge = 0;
    eif.cKetoEnolCode = 0;
    return nEndpointValence;
  }
  if (a.c_point) {
    int sub = 0;
    if (getChargeType(atom, iat, sub) >= 0 && (sub & (C_SUBTYPE_H_ACCEPT | C_SUBTYPE_H_DONOR))) {
      if (sub & C_SUBTYPE_H_ACCEPT) { eif.cDonor = 0; eif.cAcceptor = 1; }
      else if (sub & C_SUBTYPE_H_DONOR) { eif.cDonor = 1; eif.cAcceptor = 0; }
      else return 0;
      eif.cMobile = a.num_H;
      eif.cNeutralBondsValence = nEndpointValence - a.num_H;
      eif.cMoveableCharge = a.charge;
      eif.cKetoEnolCode = 0;
      return nEndpointValence;
    }
  }
  return 0;
}
static Eif newEif() { return Eif{}; }

/** AddAtom2num */
static int addAtom2num(std::array<int, 5>& num, Atoms& atom, int atNo, int bSubtract) {
  const InpAtom& at = atom[atNo];
  int nMobile = at.charge == -1 ? 1 : 0;
  if (bSubtract == 1) {
    num[1] -= nMobile;
    nMobile += at.num_H;
    num[0] -= nMobile;
    for (int k = 0; k < T_NUM_ISOTOPIC; k += 1) num[T_NUM_NO_ISOTOPIC + k] -= at.num_iso_H[NUM_H_ISOTOPES - k - 1];
  } else {
    if (bSubtract == 2) std::fill(num.begin(), num.begin() + (T_NUM_NO_ISOTOPIC + T_NUM_ISOTOPIC), 0);
    num[1] += nMobile;
    nMobile += at.num_H;
    num[0] += nMobile;
    for (int k = 0; k < T_NUM_ISOTOPIC; k += 1) num[T_NUM_NO_ISOTOPIC + k] += at.num_iso_H[NUM_H_ISOTOPES - k - 1];
  }
  return nMobile;
}

/** AddAtom2DA */
static void addAtom2DA(std::array<int, 6>& numDA, Atoms& atom, int atNo, int bSubtract) {
  const InpAtom& at = atom[atNo];
  if (at.charge < -1 || (at.charge == 1 && !at.c_point) || at.charge > 1) return;
  int nDelta = bSubtract == 1 ? -1 : 1;
  int nAcidicO = (at.at_type & ATT_ACIDIC_CO) ? nDelta : 0;
  if (bSubtract == 2) std::fill(numDA.begin(), numDA.begin() + TG_NUM_DA, 0);
  if ((at.charge <= 0 && at.valence == at.chem_bonds_valence) || (at.charge > 0 && at.valence + 1 == at.chem_bonds_valence)) {
    if (at.charge < 0) {
      numDA[TG_Num_dM] += nDelta;
      numDA[TG_Num_dO] += nAcidicO;
    } else if (at.num_H) {
      numDA[TG_Num_dH] += nDelta;
      numDA[TG_Num_dO] += nAcidicO;
    }
  } else if ((at.charge <= 0 && at.valence + 1 == at.chem_bonds_valence) || (at.charge > 0 && at.valence + 2 == at.chem_bonds_valence)) {
    if (at.charge < 0) {
      numDA[TG_Num_aM] += nDelta;
    } else if (at.num_H) {
      numDA[TG_Num_aH] += nDelta;
    } else {
      numDA[TG_Num_aO] += nAcidicO;
    }
  }
}

/** SetTautomericBonds */
static int setTautomericBonds(Atoms& at, int nNumBondPos, std::vector<BondPos>& BondPos_) {
  int n = 0;
  for (int k = 0; k < nNumBondPos; k += 1) {
    int ni = BondPos_[k].neighbor_index;
    int center = BondPos_[k].nAtomNumber;
    int bondMark = at[center].bond_type[ni];
    int bondType = bondMark & ~BOND_MARK_ALL;
    if (bondType != BOND_TAUTOM) {
      bondType = (bondMark & BOND_MARK_ALL) | BOND_TAUTOM;
      at[center].bond_type[ni] = bondType;
      int neighbor = at[center].neighbor[ni];
      for (int ii = 0; ii < at[neighbor].valence; ii += 1) {
        if (at[neighbor].neighbor[ii] == center) { at[neighbor].bond_type[ii] = bondType; break; }
      }
      n += 1;
    }
  }
  return n;
}

/** GetNeutralRepsIfNeeded: [ri, rj] */
static std::pair<int, int> getNeutralRepsIfNeeded(int pri, int prj, Atoms& at, int numAtoms, std::vector<EndPoint>& EndPoint_,
                                                  int nNumEndPoints, CGroupInfo* cgi) {
  int ri = pri;
  int rj = prj;
  int cPoint = at[ri].c_point;
  if (cPoint && at[rj].c_point == cPoint && (at[ri].charge == 1 || at[rj].charge == 1) && cgi && cgi->num_c_groups > 0) {
    auto& cg = *cgi->c_group;
    for (int k = 0; k < cgi->num_c_groups; k += 1) {
      if (cg[k].nGroupNumber == cPoint) {
        if (cg[k].num_CPoints - cg[k].num[0] < 2) {
          int endpoint;
          if ((endpoint = at[rj].endpoint)) {
            for (int i = 0; i < nNumEndPoints; i += 1) {
              int r = EndPoint_[i].nAtomNumber;
              if (r == prj) continue;
              if (at[r].endpoint != endpoint) continue;
              if (!at[r].c_point) { rj = r; break; }
              if (at[r].c_point != cPoint && cPoint == at[rj].c_point) rj = r;
            }
            if (rj == prj) {
              for (int i = 0; i < numAtoms; i += 1) {
                if (at[i].endpoint != endpoint) continue;
                if (i == prj) continue;
                if (!at[i].c_point) { rj = i; break; }
                if (at[i].c_point != cPoint && cPoint == at[rj].c_point) rj = i;
              }
            }
          }
          if ((endpoint = at[ri].endpoint)) {
            for (int i = 0; i < nNumEndPoints; i += 1) {
              int r = EndPoint_[i].nAtomNumber;
              if (r == pri) continue;
              if (at[r].endpoint != endpoint) continue;
              if (!at[r].c_point) { ri = r; break; }
              if (at[r].c_point != cPoint && cPoint == at[ri].c_point && at[r].c_point != at[rj].c_point) ri = r;
            }
            if (ri == pri && at[rj].endpoint) {
              for (int i = 0; i < numAtoms; i += 1) {
                if (at[i].endpoint != endpoint) continue;
                if (i == pri) continue;
                if (!at[i].c_point) { ri = i; break; }
                if (at[i].c_point != cPoint && cPoint == at[ri].c_point && at[i].c_point != at[rj].c_point) ri = i;
              }
            }
          }
        }
        break;
      }
    }
    return {ri, rj};
  }
  return {pri, prj};
}

/** FindAccessibleEndPoints; n = {ep: nNumEndPoints, bp: nNumBondPos} */
static int findAccessibleEndPoints(std::vector<EndPoint>& EndPoint_, NEpBp& n, std::vector<BondPos>& BondPos_, BnStruct* pBNS,
                                   BnData* pBD, Atoms& at, int numAtoms, CGroupInfo* cgi, int tautMode) {
  // JS arrays of MAXVAL that grow when written past; sized to hold every endpoint
  const int len = std::max(MAXVAL, n.ep + 1);
  std::vector<int> nTGroupRepresenative(len, 0), nTGroupEqu(len, 0), nTGEndPointNo(len, 0);
  int nNumDiffTGroupNumbers = 0, nNumFoundEqu, nErr;
  int nCurTGroupNumber, nMaxTGroupNumber;
  int i, j, k;
  if (n.ep != n.bp) return 0;
  for (i = 0; i < n.ep; i += 1) {
    nCurTGroupNumber = EndPoint_[i].nEquNumber = EndPoint_[i].nGroupNumber;
    if (nCurTGroupNumber) {
      for (j = 0; j < nNumDiffTGroupNumbers; j += 1) if (nTGroupEqu[j] == nCurTGroupNumber) break;
      if (j == nNumDiffTGroupNumbers) {
        nTGroupRepresenative[nNumDiffTGroupNumbers] = EndPoint_[i].nAtomNumber;
        nTGroupEqu[nNumDiffTGroupNumbers] = EndPoint_[i].nGroupNumber;
        nTGEndPointNo[nNumDiffTGroupNumbers] = i;
        nNumDiffTGroupNumbers += 1;
      }
    }
  }
  for (i = 0, nNumFoundEqu = 0; i < nNumDiffTGroupNumbers; i += 1) {
    for (j = i + 1; j < nNumDiffTGroupNumbers; j += 1) {
      auto [ri, rj] = getNeutralRepsIfNeeded(nTGroupRepresenative[i], nTGroupRepresenative[j], at, numAtoms, EndPoint_, n.ep, cgi);
      nErr = bExistsAnyAltPath(pBNS, pBD, at, numAtoms, ri, rj, tautMode);
      if (IS_BNS_ERROR(nErr)) return nErr;
      if (nErr == 0) continue;
      nCurTGroupNumber = std::min(nTGroupEqu[i], nTGroupEqu[j]);
      nMaxTGroupNumber = std::max(nTGroupEqu[i], nTGroupEqu[j]);
      for (k = 0; k < nNumDiffTGroupNumbers; k += 1) {
        if (nTGroupEqu[k] == nMaxTGroupNumber) { nTGroupEqu[k] = nCurTGroupNumber; nNumFoundEqu += 1; }
      }
      for (k = 0; k < n.ep; k += 1) if (EndPoint_[k].nEquNumber == nMaxTGroupNumber) EndPoint_[k].nEquNumber = nCurTGroupNumber;
    }
  }
  if (nNumFoundEqu) {
    for (i = 1; i < nNumDiffTGroupNumbers; i += 1) {
      for (j = 0; j < i; j += 1) if (nTGroupEqu[j] == nTGroupEqu[i]) { nTGroupEqu[i] = 0; break; }
    }
    for (i = j = 0; i < nNumDiffTGroupNumbers; i += 1) {
      if (nTGroupEqu[i]) {
        if (i != j) {
          nTGroupEqu[j] = nTGroupEqu[i];
          nTGroupRepresenative[j] = nTGroupRepresenative[i];
          nTGEndPointNo[j] = nTGEndPointNo[i];
        }
        j += 1;
      }
    }
    nNumDiffTGroupNumbers = j;
  }
  for (i = 0, j = nNumDiffTGroupNumbers; i < n.ep; i += 1) {
    if (EndPoint_[i].nEquNumber) continue;
    nTGroupEqu[j] = 0;
    nTGroupRepresenative[j] = EndPoint_[i].nAtomNumber;
    nTGEndPointNo[j] = i;
    j += 1;
  }
  const int nNumTgroupNumbers = j;
  int nMaxEquNumber = numAtoms + 1;
  for (i = 0, nNumFoundEqu = 0; i < nNumTgroupNumbers; i += 1) {
    for (j = i + 1; j < nNumTgroupNumbers; j += 1) {
      if ((nTGroupEqu[i] != nTGroupEqu[j] && (i >= nNumDiffTGroupNumbers || j >= nNumDiffTGroupNumbers))
          || (!nTGroupEqu[i] && !nTGroupEqu[j])) {
        auto [ri, rj] = getNeutralRepsIfNeeded(nTGroupRepresenative[i], nTGroupRepresenative[j], at, numAtoms, EndPoint_, n.ep, cgi);
        nErr = bExistsAnyAltPath(pBNS, pBD, at, numAtoms, ri, rj, tautMode);
        if (IS_BNS_ERROR(nErr)) return nErr;
        if (nErr <= 0) continue;
        if (nTGroupEqu[i] && nTGroupEqu[j]) {
          nCurTGroupNumber = std::min(nTGroupEqu[i], nTGroupEqu[j]);
          nMaxTGroupNumber = std::max(nTGroupEqu[i], nTGroupEqu[j]);
          for (k = 0; k < nNumTgroupNumbers; k += 1) {
            if (nTGroupEqu[k] == nMaxTGroupNumber) { nTGroupEqu[k] = nCurTGroupNumber; nNumFoundEqu += 1; }
          }
          for (k = 0; k < n.ep; k += 1) if (EndPoint_[k].nEquNumber == nMaxTGroupNumber) EndPoint_[k].nEquNumber = nCurTGroupNumber;
        } else if (nTGroupEqu[i]) {
          nTGroupEqu[j] = nTGroupEqu[i];
          EndPoint_[nTGEndPointNo[j]].nEquNumber = nTGroupEqu[i];
        } else if (nTGroupEqu[j]) {
          nTGroupEqu[i] = nTGroupEqu[j];
          EndPoint_[nTGEndPointNo[i]].nEquNumber = nTGroupEqu[j];
        } else {
          nTGroupEqu[i] = nTGroupEqu[j] = nMaxEquNumber;
          EndPoint_[nTGEndPointNo[i]].nEquNumber = EndPoint_[nTGEndPointNo[j]].nEquNumber = nMaxEquNumber;
          nMaxEquNumber += 1;
        }
      }
    }
  }
  for (i = 0, j = 0; i < n.ep; i += 1) {
    if (EndPoint_[i].nEquNumber) {
      for (k = 0, nNumFoundEqu = 0; k < n.ep; k += 1) nNumFoundEqu += EndPoint_[i].nEquNumber == EndPoint_[k].nEquNumber ? 1 : 0;
      if (nNumFoundEqu <= 1) continue;
      if (i != j) {
        copyEndPoint(EndPoint_[j], EndPoint_[i]);
        BondPos_[j].nAtomNumber = BondPos_[i].nAtomNumber;
        BondPos_[j].neighbor_index = BondPos_[i].neighbor_index;
      }
      j += 1;
    }
  }
  n.ep = n.bp = j;
  return j;
}

// a JS array read: past its end it is undefined, which every use here reads as 0 / false
static int jsGet(const std::vector<int>& v, int i) { return i >= 0 && i < (int)v.size() ? v[i] : 0; }
static void jsSet(std::vector<int>& v, int i, int x) {
  if (i >= (int)v.size()) v.resize(i + 1, 0);
  v[i] = x;
}

/** RegisterEndPoints */
static int registerEndPoints(TGroupInfo* tgi, std::vector<EndPoint>& EndPoint_, int nNumEndPoints, Atoms& at, int numAtoms,
                             CGroupInfo* cgi, BnStruct* pBNS) {
  auto& tGroup = *tgi->t_group;
  const int maxNumT = tgi->max_num_t_groups;
  int numT = tgi->num_t_groups;
  int difference = 0;
  int nNextGroupNumber = 0;
  int nNumZeroEqu = 0;
  std::vector<int> nGroupNumber;
  std::vector<int> nGroupNewNumber;
  int i, j, k, group;
  if (nNumEndPoints <= 0) return 0;
  for (i = 0; i < numT; i += 1) if (nNextGroupNumber < tGroup[i].nGroupNumber) nNextGroupNumber = tGroup[i].nGroupNumber;
  nNextGroupNumber += 1;
  int nLeastGroupNumber = nNextGroupNumber;
  const int prevGroup = EndPoint_[0].nGroupNumber;
  const int prevEqnum = EndPoint_[0].nEquNumber;
  for (i = j = k = 0; i < nNumEndPoints; i += 1) {
    if ((group = EndPoint_[i].nGroupNumber)) if (group < nLeastGroupNumber) nLeastGroupNumber = group;
    j += prevGroup == EndPoint_[i].nGroupNumber ? 1 : 0;
    k += prevEqnum == EndPoint_[i].nEquNumber ? 1 : 0;
    nNumZeroEqu += !EndPoint_[i].nEquNumber ? 1 : 0;
  }
  if (j == nNumEndPoints && prevGroup && k == nNumEndPoints) return 0;
  int nNumNewTGroups = 0;
  if (!nNumZeroEqu) {
    for (i = 0; i < nNumEndPoints; i += 1) {
      if ((group = EndPoint_[i].nEquNumber) >= nNextGroupNumber) {
        for (j = 0; j < nNumNewTGroups; j += 1) if (group == jsGet(nGroupNewNumber, j)) break;
        if (j == nNumNewTGroups) {
          jsSet(nGroupNewNumber, j, group);
          nNumNewTGroups += 1;
        }
        EndPoint_[i].nEquNumber = nNextGroupNumber + j;
      }
    }
  } else if (nNumZeroEqu == nNumEndPoints) {
    if (nLeastGroupNumber == nNextGroupNumber) nNumNewTGroups = 1;
    for (i = 0; i < nNumEndPoints; i += 1) EndPoint_[i].nEquNumber = nLeastGroupNumber;
  } else {
    return -1;
  }
  if (nNumNewTGroups) {
    if (numT + nNumNewTGroups > maxNumT) return -1;
    for (i = 0; i < nNumNewTGroups; i += 1) {
      clearTGroup(tGroup.at(numT + i));
      tGroup.at(numT + i).nGroupNumber = nNextGroupNumber + i;
    }
  }
  int nNumGroups = 0;
  for (i = j = 0; i < nNumEndPoints; i += 1) {
    if ((group = EndPoint_[i].nGroupNumber)) {
      if (group == EndPoint_[i].nEquNumber) continue;
      for (j = 0; j < nNumGroups; j += 1) {
        if (group == jsGet(nGroupNumber, j)) {
          if (EndPoint_[i].nEquNumber != jsGet(nGroupNewNumber, j)) return -1;
          break;
        }
      }
      if (j == nNumGroups) {
        jsSet(nGroupNumber, j, group);
        jsSet(nGroupNewNumber, j, EndPoint_[i].nEquNumber);
        nNumGroups += 1;
      }
    } else {
      group = EndPoint_[i].nEquNumber;
      if (group >= nNextGroupNumber) {
        j = numT + group - nNextGroupNumber;
      } else if (j >= numT || group != tGroup.at(j).nGroupNumber) {
        for (j = 0; j < numT; j += 1) if (group == tGroup[j].nGroupNumber) break;
        if (j == numT) return -1;
      }
      tGroup.at(j).nNumEndpoints += 1;
      for (k = 0; k < 5; k += 1) tGroup[j].num[k] += EndPoint_[i].num[k];
      for (k = 0; k < TG_NUM_DA; k += 1) tGroup[j].num_DA[k] += EndPoint_[i].num_DA[k];
      at[EndPoint_[i].nAtomNumber].endpoint = group;
      difference += 1;
    }
  }
  difference += nNumGroups;
  numT += nNumNewTGroups;
  if (!difference) return 0;
  if (nNumGroups) {
    for (i = 0, nNextGroupNumber = 0; i < numT; i += 1) if (nNextGroupNumber < tGroup[i].nGroupNumber) nNextGroupNumber = tGroup[i].nGroupNumber;
  }
  for (i = 0; i < nNumGroups; i += 1) {
    const int group1 = nGroupNumber[i];
    const int group2 = nGroupNewNumber[i];
    int i1 = -1, i2 = -1;
    for (j = 0; j < numT && (i1 < 0 || i2 < 0); j += 1) {
      if (i1 < 0 && group1 == tGroup[j].nGroupNumber) i1 = j;
      if (i2 < 0 && group2 == tGroup[j].nGroupNumber) i2 = j;
    }
    if (i1 < 0 || i2 < 0) return -1;
    for (k = 0; k < 5; k += 1) tGroup[i2].num[k] += tGroup[i1].num[k];
    for (k = 0; k < TG_NUM_DA; k += 1) tGroup[i2].num_DA[k] += tGroup[i1].num_DA[k];
    tGroup[i2].nNumEndpoints += tGroup[i1].nNumEndpoints;
    numT -= 1;
    for (int m = i1; m < numT; m += 1) copyTGroup(tGroup[m], tGroup[m + 1]);  // memmove
  }
  if (nNumGroups) {
    std::vector<int> nNewTgNumber(nNextGroupNumber + 1, 0);
    for (i = 0; i < numT; i += 1) jsSet(nNewTgNumber, tGroup[i].nGroupNumber, i + 1);
    for (j = 0; j < nNumGroups; j += 1) {
      if (!jsGet(nNewTgNumber, nGroupNumber[j]) && jsGet(nNewTgNumber, nGroupNewNumber[j]))
        jsSet(nNewTgNumber, nGroupNumber[j], jsGet(nNewTgNumber, nGroupNewNumber[j]));
      else return -1;
    }
    for (i = 0; i < numT; i += 1) tGroup[i].nGroupNumber = jsGet(nNewTgNumber, tGroup[i].nGroupNumber);
    for (i = 0; i < numAtoms; i += 1) {
      if ((group = at[i].endpoint)) {
        // JS: an out-of-range read gives undefined, which fails the test exactly as 0 does
        if (!(at[i].endpoint = jsGet(nNewTgNumber, group)) || nNextGroupNumber <= jsGet(nNewTgNumber, group)) return -1;
      }
    }
  }
  {
    auto& tgn = *tgi->tGroupNumber;
    std::fill(tgn.begin(), tgn.begin() + std::min((int)tgn.size(), std::max(0, 2 * maxNumT)), 0);
    for (i = 0; i < numT; i += 1) {
      if (tGroup[i].nNumEndpoints && tGroup[i].nGroupNumber) jsSet(tgn, tGroup[i].nGroupNumber, i + 1);
    }
  }
  if (pBNS) {  // ALWAYS_ADD_TG_ON_THE_FLY
    TGroupInfo tgiTmp = newTGroupInfo();
    tgiTmp.num_t_groups = numT;
    tgiTmp.t_group = tGroup;   // the JS shares the array; addTGroups2BnStruct only reads it
    tgiTmp.bTautFlags |= tgi->bTautFlags & (TG_FLAG_KETO_ENOL_TAUT | TG_FLAG_PT_22_00 | TG_FLAG_PT_16_00
      | TG_FLAG_PT_06_00 | TG_FLAG_PT_39_00 | TG_FLAG_PT_13_00 | TG_FLAG_PT_18_00);
    int r = reInitBnStruct(pBNS, at, numAtoms, 0);
    if (IS_BNS_ERROR(r)) return r;
    if (*pBNS->pbTautFlags & TG_FLAG_MOVE_POS_CHARGES) {
      r = addCGroups2BnStruct(pBNS, at, numAtoms, cgi);
      if (IS_BNS_ERROR(r)) return r;
    }
    r = addTGroups2BnStruct(pBNS, at, numAtoms, &tgiTmp);
    if (IS_BNS_ERROR(r)) return r;
  }
  tgi->num_t_groups = numT;
  return difference;
}

/** AddTGroups2BnStruct */
static int addTGroups2BnStruct(BnStruct* pBNS, Atoms& at, int numAtoms, TGroupInfo* tgi) {
  int ret = 0;
  if (tgi && tgi->num_t_groups && tgi->t_group) {
    auto& tg = *tgi->t_group;
    const int numTg = tgi->num_t_groups;
    int numEdges = pBNS->num_edges;
    const int numVertices = pBNS->num_vertices;
    int nMaxTGroupNumber = 0;
    Eif eif = newEif();
    if (numVertices + numTg >= pBNS->max_vertices) return BNS_VERT_EDGE_OVFL;
    for (int i = 0; i < numTg; i += 1) if (tg[i].nGroupNumber > nMaxTGroupNumber) nMaxTGroupNumber = tg[i].nGroupNumber;
    for (int i = 0; i < nMaxTGroupNumber; i += 1) clearVertex(pBNS->vert[numVertices + i]);
    if (nMaxTGroupNumber != tg[numTg - 1].nGroupNumber) fail("inchi-norm: unsorted t-groups (insertions_sort) not ported");
    BnsVertex* prev = &pBNS->vert[numVertices - 1];
    for (int i = 0; i < numTg; i += 1) {
      BnsVertex& vf = pBNS->vert[numVertices + tg[i].nGroupNumber - 1];
      vf.iedge = prev->iedge + prev->max_adj_edges;
      vf.max_adj_edges = tg[i].nNumEndpoints + BNS_ADD_EDGES + BNS_ADD_SUPER_TGROUP;
      vf.num_adj_edges = 0;
      vf.st_edge.flow = vf.st_edge.flow0 = 0;
      vf.st_edge.cap = vf.st_edge.cap0 = 0;
      vf.type = BNS_VERT_TYPE_TGROUP;
      prev = &vf;
    }
    for (int endpoint = 0; endpoint < numAtoms; endpoint += 1) {
      if (!at[endpoint].endpoint) continue;
      const int fictpoint = at[endpoint].endpoint + numVertices - 1;
      BnsVertex& vf = pBNS->vert[fictpoint];
      BnsVertex& ve = pBNS->vert[endpoint];
      if (fictpoint >= pBNS->max_vertices || numEdges >= pBNS->max_edges
          || vf.num_adj_edges >= vf.max_adj_edges || ve.num_adj_edges >= ve.max_adj_edges) {
        ret = BNS_VERT_EDGE_OVFL;
        break;
      }
      if (!nGetEndpointInfo(at, endpoint, eif)) { ret = BNS_BOND_ERR; break; }
      ve.type |= BNS_VERT_TYPE_ENDPOINT;
      for (int k = 0; k < ve.num_adj_edges; k += 1) {
        const int iedge = IE(pBNS, endpoint, k);
        if (!pBNS->edge[iedge].cap) {
          const int centerpoint = pBNS->edge[iedge].neighbor12 ^ endpoint;
          if (centerpoint < pBNS->num_atoms && pBNS->vert[centerpoint].st_edge.cap >= 1) {
            const int bt = at[endpoint].bond_type[k] & BOND_TYPE_MASK;
            if (bt == BOND_TAUTOM || bt == BOND_ALTERN || bt == BOND_ALT12NS || bt == BOND_SINGLE) pBNS->edge[iedge].cap = 1;
          }
        }
      }
      BnsEdge& edge = pBNS->edge[numEdges];
      edge.cap = 1;
      edge.flow = 0;
      edge.pass = 0;
      edge.forbidden &= pBNS->edge_forbidden_mask;
      if (eif.cDonor) {
        edge.flow += 1;
        vf.st_edge.flow += 1;
        vf.st_edge.cap += 1;
        ve.st_edge.flow += 1;
        ve.st_edge.cap += 1;
      }
      edge.neighbor1 = endpoint;
      edge.neighbor12 = endpoint ^ fictpoint;
      setIE(pBNS, endpoint, ve.num_adj_edges, numEdges);
      setIE(pBNS, fictpoint, vf.num_adj_edges, numEdges);
      numEdges += 1;
      edge.neigh_ord[0] = ve.num_adj_edges++;
      edge.neigh_ord[1] = vf.num_adj_edges++;
      edge.cap0 = edge.cap;
      edge.flow0 = edge.flow;
    }
    pBNS->num_edges = numEdges;
    pBNS->num_vertices += nMaxTGroupNumber;
    pBNS->num_t_groups = numTg;
  }
  return ret;
}

/** AddCGroups2BnStruct */
static int addCGroups2BnStruct(BnStruct* pBNS, Atoms& at, int numAtoms, CGroupInfo* cgi) {
  int ret = 0;
  if (cgi && cgi->num_c_groups && cgi->c_group) {
    auto& cg = *cgi->c_group;
    const int numCg = cgi->num_c_groups;
    int numEdges = pBNS->num_edges;
    const int numVertices = pBNS->num_vertices;
    int nMaxCGroupNumber = 0;
    if (numVertices + numCg >= pBNS->max_vertices) return BNS_VERT_EDGE_OVFL;
    for (int i = 0; i < numCg; i += 1) if (cg[i].nGroupNumber > nMaxCGroupNumber) nMaxCGroupNumber = cg[i].nGroupNumber;
    for (int i = 0; i < nMaxCGroupNumber; i += 1) clearVertex(pBNS->vert[numVertices + i]);
    if (nMaxCGroupNumber != cg[numCg - 1].nGroupNumber) fail("inchi-norm: unsorted c-groups (insertions_sort) not ported");
    BnsVertex* prev = &pBNS->vert[numVertices - 1];
    for (int i = 0; i < numCg; i += 1) {
      BnsVertex& vf = pBNS->vert[numVertices + cg[i].nGroupNumber - 1];
      vf.iedge = prev->iedge + prev->max_adj_edges;
      vf.max_adj_edges = cg[i].num_CPoints + BNS_ADD_EDGES;
      vf.num_adj_edges = 0;
      vf.st_edge.flow = vf.st_edge.flow0 = 0;
      vf.st_edge.cap = vf.st_edge.cap0 = 0;
      vf.type = BNS_VERT_TYPE_C_GROUP;
      prev = &vf;
    }
    for (int cPoint = 0; cPoint < numAtoms; cPoint += 1) {
      if (!at[cPoint].c_point) continue;
      const int fictpoint = at[cPoint].c_point + numVertices - 1;
      BnsVertex& vf = pBNS->vert[fictpoint];
      BnsVertex& vc = pBNS->vert[cPoint];
      if (fictpoint >= pBNS->max_vertices || numEdges >= pBNS->max_edges
          || vf.num_adj_edges >= vf.max_adj_edges || vc.num_adj_edges >= vc.max_adj_edges) {
        ret = BNS_VERT_EDGE_OVFL;
        break;
      }
      vc.type |= BNS_VERT_TYPE_C_POINT;
      BnsEdge& edge = pBNS->edge[numEdges];
      edge.cap = 1;
      edge.flow = 0;
      edge.pass = 0;
      edge.forbidden &= pBNS->edge_forbidden_mask;
      if (at[cPoint].charge != 1) {  // !CHARGED_CPOINT
        edge.flow += 1;
        vf.st_edge.flow += 1;
        vf.st_edge.cap += 1;
        vc.st_edge.flow += 1;
        vc.st_edge.cap += 1;
      }
      for (int k = 0; k < vc.num_adj_edges; k += 1) {
        const int iedge = IE(pBNS, cPoint, k);
        int nNewCap = vc.st_edge.cap;
        const int centerpoint = pBNS->edge[iedge].neighbor12 ^ cPoint;
        if (!pBNS->edge[iedge].cap) {
          if (centerpoint < pBNS->num_atoms && pBNS->vert[centerpoint].st_edge.cap >= 1) {
            nNewCap = std::min(pBNS->vert[centerpoint].st_edge.cap, nNewCap);
            nNewCap = std::min(nNewCap, MAX_BOND_EDGE_CAP);
            pBNS->edge[iedge].cap = nNewCap;
          }
        }
      }
      edge.neighbor1 = cPoint;
      edge.neighbor12 = cPoint ^ fictpoint;
      setIE(pBNS, cPoint, vc.num_adj_edges, numEdges);
      setIE(pBNS, fictpoint, vf.num_adj_edges, numEdges);
      numEdges += 1;
      edge.neigh_ord[0] = vc.num_adj_edges++;
      edge.neigh_ord[1] = vf.num_adj_edges++;
      edge.cap0 = edge.cap;
      edge.flow0 = edge.flow;
    }
    pBNS->num_edges = numEdges;
    pBNS->num_vertices += nMaxCGroupNumber;
    pBNS->num_c_groups = numCg;
  }
  return ret;
}

/** ReInitBnStructAddGroups */
static int reInitBnStructAddGroups(BnStruct* pBNS, Atoms& at, int numAtoms, TGroupInfo* tgi, CGroupInfo* cgi) {
  int ret = reInitBnStruct(pBNS, at, numAtoms, 0);
  if (ret) return BNS_REINIT_ERR;
  if (*pBNS->pbTautFlags & TG_FLAG_MOVE_POS_CHARGES) {
    ret = addCGroups2BnStruct(pBNS, at, numAtoms, cgi);
    if (IS_BNS_ERROR(ret)) return ret;
  }
  ret = addTGroups2BnStruct(pBNS, at, numAtoms, tgi);
  return ret;
}

// ------------------------------------------------------- alternating paths

static Apc newApc() { return Apc{}; }
static void clearApc(Apc& apc) {
  std::fill(apc.nOldCapsVert[0].begin(), apc.nOldCapsVert[0].end(), 0);
  std::fill(apc.nOldCapsVert[1].begin(), apc.nOldCapsVert[1].end(), 0);
  apc.vOldVert[0] = apc.vOldVert[1] = 0;
  apc.bSetOldCapsVert[0] = apc.bSetOldCapsVert[1] = 0;
  apc.vNewVertex[0] = apc.vNewVertex[1] = 0;
  apc.bSetNew[0] = apc.bSetNew[1] = 0;
}

/** bIsBnsEndpoint */
static int bIsBnsEndpoint(BnStruct* pBNS, int v) {
  if (v >= 0 && v < pBNS->num_atoms && (pBNS->vert[v].type & BNS_VERT_TYPE_ENDPOINT)) {
    const BnsVertex& pVert = pBNS->vert[v];
    for (int i = pVert.num_adj_edges - 1; i >= 0; i -= 1) {
      const BnsEdge& pEdge = pBNS->edge[IE(pBNS, v, i)];
      const int vt = pEdge.neighbor12 ^ v;
      if (pBNS->vert[vt].type & BNS_VERT_TYPE_TGROUP) return !pEdge.forbidden ? 1 : 0;
    }
  }
  return 0;
}

/** bAddStCapToAVertex */
template <class Old>
static int bAddStCapToAVertex(BnStruct* pBNS, int v1, int v2, Old& nOld, int& nd, int bAdjacentDonors) {
  BnsVertex& pVert1 = pBNS->vert[v1];
  int n = 0;
  setOldCap(nOld, n++, pVert1.st_edge.cap);
  pVert1.st_edge.cap += 1;
  nd += 1;
  if (!(pVert1.type & BNS_VERT_TYPE_ANY_GROUP)) {
    for (int i = 0; i < pVert1.num_adj_edges; i += 1) {
      BnsEdge& pEdge = pBNS->edge[IE(pBNS, v1, i)];
      setOldCap(nOld, n++, pEdge.cap);
      const int v = pEdge.neighbor12 ^ v1;
      if (v == v2 && !bAdjacentDonors) continue;
      const BnsVertex& pVert = pBNS->vert[v];
      if (pVert.type & BNS_VERT_TYPE_ANY_GROUP) continue;
      int nNewCap = std::min(pVert.st_edge.cap, pVert1.st_edge.cap);
      nNewCap = std::min(nNewCap, MAX_BOND_EDGE_CAP);
      pEdge.cap = nNewCap;
    }
  }
  return n;
}

/** GetGroupVertex */
static int getGroupVertex(BnStruct* pBNS, int v1, int type) {
  if (v1 < pBNS->num_atoms) {
    const BnsVertex& pVert1 = pBNS->vert[v1];
    int i = pVert1.num_adj_edges - 1;
    int type2;
    if (type == BNS_VERT_TYPE_ENDPOINT) type2 = BNS_VERT_TYPE_TGROUP;
    else if (type == BNS_VERT_TYPE_C_POINT) type2 = BNS_VERT_TYPE_C_GROUP;
    else type2 = 0;
    if ((pVert1.type & type) == type) {
      while (i >= 0) {
        const BnsEdge& pEdge1 = pBNS->edge[IE(pBNS, v1, i)];
        const int v2 = pEdge1.neighbor12 ^ v1;
        if (pBNS->vert[v2].type == type2) {
          if (pEdge1.forbidden) return NO_VERTEX;
          return v2;
        }
        i -= 1;
      }
    }
    return BNS_BOND_ERR;
  }
  if (v1 < pBNS->num_vertices) return NO_VERTEX;
  return BNS_VERT_EDGE_OVFL;
}

/** GetEdgeToGroupVertex */
static int getEdgeToGroupVertex(BnStruct* pBNS, int v1, int type) {
  if (v1 < pBNS->num_atoms) {
    const BnsVertex& pVert1 = pBNS->vert[v1];
    for (int i = pVert1.num_adj_edges - 1; i >= 0; i -= 1) {
      const int ie = IE(pBNS, v1, i);
      const BnsEdge& pEdge1 = pBNS->edge[ie];
      const int v2 = pEdge1.neighbor12 ^ v1;
      if (pBNS->vert[v2].type == type) return pEdge1.forbidden ? NO_VERTEX : ie;
    }
    return NO_VERTEX;
  }
  if (v1 < pBNS->num_vertices) return NO_VERTEX;
  return BNS_VERT_EDGE_OVFL;
}

/** bAddNewVertex */
static int bAddNewVertex(BnStruct* pBNS, int nVertDoubleBond, int nCap, int nFlow, int nMaxAdjEdges, int& nd) {
  const int vlast = pBNS->num_vertices - 1;
  const int vnew = pBNS->num_vertices;
  const int v2 = nVertDoubleBond;
  const int iedge = pBNS->num_edges;
  if (iedge >= pBNS->max_edges || vnew >= pBNS->max_vertices) return BNS_VERT_EDGE_OVFL;
  BnsVertex& pVert2 = pBNS->vert[v2];
  BnsVertex& pNewVert = pBNS->vert[vnew];
  BnsEdge& pEdge = pBNS->edge[iedge];
  if (pBNS->vert[vlast].iedge + pBNS->vert[vlast].max_adj_edges + nMaxAdjEdges >= pBNS->max_iedges) return BNS_VERT_EDGE_OVFL;
  if (pVert2.num_adj_edges >= pVert2.max_adj_edges || nMaxAdjEdges <= 0) return BNS_VERT_EDGE_OVFL;
  pEdge.cap = pEdge.cap0 = nCap;
  pEdge.flow = pEdge.flow0 = nFlow;
  pEdge.pass = 0;
  pEdge.neighbor1 = v2;
  pEdge.neighbor12 = v2 ^ vnew;
  pEdge.forbidden = 0;
  pNewVert.max_adj_edges = nMaxAdjEdges;
  pNewVert.num_adj_edges = 0;
  pNewVert.st_edge.cap0 = pNewVert.st_edge.cap = nCap;
  pNewVert.st_edge.flow0 = pNewVert.st_edge.flow = nFlow;
  pNewVert.st_edge.pass = 0;
  pNewVert.iedge = pBNS->vert[vlast].iedge + pBNS->vert[vlast].max_adj_edges;
  pNewVert.type = BNS_VERT_TYPE_TEMP;
  nd += nCap - nFlow;
  pEdge.neigh_ord[v2 > vnew ? 1 : 0] = pVert2.num_adj_edges;
  pEdge.neigh_ord[v2 < vnew ? 1 : 0] = pNewVert.num_adj_edges;
  setIE(pBNS, v2, pVert2.num_adj_edges++, iedge);
  setIE(pBNS, vnew, pNewVert.num_adj_edges++, iedge);
  nd -= pVert2.st_edge.cap - pVert2.st_edge.flow;
  pVert2.st_edge.flow += nFlow;
  if (pVert2.st_edge.cap < pVert2.st_edge.flow) pVert2.st_edge.cap = pVert2.st_edge.flow;
  nd += pVert2.st_edge.cap - pVert2.st_edge.flow;
  pBNS->num_edges += 1;
  pBNS->num_vertices += 1;
  return vnew;
}

/** bSetBnsToCheckAltPath */
static int bSetBnsToCheckAltPath(BnStruct* pBNS, int nVertDoubleBond, int nVertSingleBond, int type, int pathType, Apc& apc,
                                 std::vector<Fcd>& fcd, int& nd) {
  if (!pBNS->vert[nVertDoubleBond].st_edge.flow
      && !(pathType == ALT_PATH_MODE_REM2H_CHG || pathType == ALT_PATH_MODE_ADD2H_CHG
        || pathType == ALT_PATH_MODE_REM2H_TST || pathType == ALT_PATH_MODE_ADD2H_TST)) {
    return BNS_CHK_ALTP_NO_ALTPATH;
  }
  const int v1 = nVertSingleBond;
  const int v2 = nVertDoubleBond;
  BnsVertex* pVert1 = &pBNS->vert[v1];
  BnsVertex* pVert2 = &pBNS->vert[v2];
  int n, vNew, iapc;
  const int t1 = NO_VERTEX;
  const int t2 = NO_VERTEX;
  if ((*pBNS->pbTautFlags & TG_FLAG_TEST_TAUT2_SALTS) && pathType == ALT_PATH_MODE_4_SALT2 && (BNS_VERT_TYPE_ENDPOINT & type)) {
    int v1t = NO_VERTEX, v2t = NO_VERTEX;
    clearApc(apc);
    fcd[0].iedge = NO_VERTEX;
    nd = 0;
    if (v1 == v2) return BNS_CHK_ALTP_SAME_VERTEX;
    n = 0;
    for (int i = 0; i < pVert1->num_adj_edges; i += 1) {
      const int v = pBNS->edge[IE(pBNS, v1, i)].neighbor12 ^ v1;
      if (v == v2) continue;
      n += pBNS->vert[v].st_edge.cap > 0 ? 1 : 0;
    }
    if (!n) return BNS_CHK_ALTP_NO_ALTPATH;
    int v1Act = v1;
    int v2Act = v2;
    if ((pVert1->type & type) == type) {
      v1t = getGroupVertex(pBNS, v1, type);
      if (IS_BNS_ERROR(v1t)) return v1t;
      if (v1t != NO_VERTEX) v1Act = v1t;
    }
    if ((pVert2->type & type) == type) {
      v2t = getGroupVertex(pBNS, v2, type);
      if (IS_BNS_ERROR(v2t)) return v2t;
      if (v2t != NO_VERTEX) v2Act = v2t;
    }
    if (v1t != NO_VERTEX && v1t == v2t) return BNS_CHK_ALTP_SAME_TGROUP;
    int bSetV1 = 0, bSetV2 = 0;
    iapc = 0;
    if (v1t != NO_VERTEX) {
      vNew = bAddNewVertex(pBNS, v1t, 1, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew; apc.bSetNew[iapc] = 1; bSetV1 = 1; iapc += 1;
    }
    if (v2t == NO_VERTEX) {
      vNew = bAddNewVertex(pBNS, v2, 1, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew; apc.bSetNew[iapc] = 1; bSetV2 = 1; iapc += 1;
    }
    iapc = 0;
    if (!bSetV1) {
      if (v1t != NO_VERTEX) return BNS_BOND_ERR;
      n = bAddStCapToAVertex(pBNS, v1, v2Act, apc.nOldCapsVert[iapc], nd, 0);
      apc.bSetOldCapsVert[iapc] = n; apc.vOldVert[iapc] = v1; iapc += 1;
    }
    if (!bSetV2) {
      if (v2t == NO_VERTEX) return BNS_BOND_ERR;
      n = bAddStCapToAVertex(pBNS, v2t, v1Act, apc.nOldCapsVert[iapc], nd, 0);
      apc.bSetOldCapsVert[iapc] = n; apc.vOldVert[iapc] = v2t; iapc += 1;
    }
    if (nd < 0 || nd % 2) return BNS_SET_ALTP_ERR;
    return BNS_CHK_ALTP_SET_SUCCESS;
  }
  if (pathType == ALT_PATH_MODE_REM2H_CHG || pathType == ALT_PATH_MODE_ADD2H_CHG
      || pathType == ALT_PATH_MODE_REM2H_TST || pathType == ALT_PATH_MODE_ADD2H_TST) {
    const bool bDonors = (pathType == ALT_PATH_MODE_REM2H_CHG) || (pathType == ALT_PATH_MODE_REM2H_TST);
    int cap = 1;
    int v1t = NO_VERTEX, v2t = NO_VERTEX;
    int bAdjacentDonors = 0;
    clearApc(apc);
    fcd[0].iedge = NO_VERTEX;
    nd = 0;
    n = 0;
    for (int i = 0; i < pVert1->num_adj_edges; i += 1) {
      const BnsEdge& e = pBNS->edge[IE(pBNS, v1, i)];
      const int v = e.neighbor12 ^ v1;
      n += bDonors ? (pBNS->vert[v].st_edge.cap > 0 ? 1 : 0) : (e.flow > 0 ? 1 : 0);
      bAdjacentDonors += bDonors ? ((v == v2 && e.flow < MAX_BOND_EDGE_CAP) ? 1 : 0) : 0;
    }
    if (!n && !bAdjacentDonors) return BNS_CHK_ALTP_NO_ALTPATH;
    n = 0;
    bAdjacentDonors = 0;
    for (int i = 0; i < pVert2->num_adj_edges; i += 1) {
      const BnsEdge& e = pBNS->edge[IE(pBNS, v2, i)];
      const int v = e.neighbor12 ^ v2;
      n += bDonors ? (pBNS->vert[v].st_edge.cap > 0 ? 1 : 0) : (e.flow > 0 ? 1 : 0);
      bAdjacentDonors += bDonors ? ((v == v1 && e.flow < MAX_BOND_EDGE_CAP) ? 1 : 0) : 0;
    }
    if (!n && !bAdjacentDonors) return BNS_CHK_ALTP_NO_ALTPATH;
    int v1Act = v1;
    int v2Act = v2;
    if ((pVert1->type & type) == type) {
      v1t = getGroupVertex(pBNS, v1, type);
      if (v1t == BNS_BOND_ERR) v1t = NO_VERTEX;
      else if (IS_BNS_ERROR(v1t)) return v1t;
      else if (v1t != NO_VERTEX) v1Act = v1t;
    }
    if ((pVert2->type & type) == type) {
      v2t = getGroupVertex(pBNS, v2, type);
      if (v2t == BNS_BOND_ERR) v2t = NO_VERTEX;
      else if (IS_BNS_ERROR(v2t)) return v2t;
      else if (v2t != NO_VERTEX) v2Act = v2t;
    }
    if (v1t != NO_VERTEX && v1t == v2t) cap = 2;
    int bSetV1 = 0, bSetV2 = 0;
    iapc = 0;
    if (bDonors == (v1t != NO_VERTEX)) {
      vNew = bAddNewVertex(pBNS, v1Act, cap, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew; apc.bSetNew[iapc] = 1; bSetV1 = 1; iapc += 1;
    }
    if (bDonors == (v2t != NO_VERTEX) && cap == 1) {
      vNew = bAddNewVertex(pBNS, v2Act, cap, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew; apc.bSetNew[iapc] = 1; bSetV2 = 1; iapc += 1;
    } else if (bDonors == (v2t != NO_VERTEX)) {
      bSetV2 = 1;
    }
    iapc = 0;
    if (!bSetV1) {
      if (bDonors == (v1t != NO_VERTEX)) return BNS_BOND_ERR;
      n = bAddStCapToAVertex(pBNS, v1Act, v2Act, apc.nOldCapsVert[iapc], nd, bAdjacentDonors);
      apc.bSetOldCapsVert[iapc] = n; apc.vOldVert[iapc] = v1Act; iapc += 1;
    }
    if (!bSetV2) {
      if (bDonors == (v2t != NO_VERTEX)) return BNS_BOND_ERR;
      n = bAddStCapToAVertex(pBNS, v2Act, v1Act, apc.nOldCapsVert[iapc], nd, bAdjacentDonors);
      apc.bSetOldCapsVert[iapc] = n; apc.vOldVert[iapc] = v2Act; iapc += 1;
    }
    if (nd < 0 || nd % 2) return BNS_SET_ALTP_ERR;
    return BNS_CHK_ALTP_SET_SUCCESS;
  }
  if (pathType == ALT_PATH_MODE_REM_PROTON) {
    if (v1 >= 0 && v2 >= 0 && (pVert1->type & BNS_VERT_TYPE_ANY_GROUP) && (pVert2->type & BNS_VERT_TYPE_ANY_GROUP)) {
      if ((pBNS->vert[v1].type & BNS_VERT_TYPE_C_GROUP) && pBNS->vert[v1].st_edge.flow == 2 * pBNS->vert[v1].num_adj_edges) {
        return BNS_CHK_ALTP_NO_ALTPATH;
      }
      clearApc(apc);
      fcd[0].iedge = NO_VERTEX;
      nd = 0;
      iapc = 0;
      vNew = bAddNewVertex(pBNS, v2, 1, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew;
      apc.bSetNew[iapc] = 1;
      n = bAddStCapToAVertex(pBNS, v1, v2, apc.nOldCapsVert[iapc], nd, 0);
      apc.bSetOldCapsVert[iapc] = n;
      apc.vOldVert[iapc] = v1;
      return BNS_CHK_ALTP_SET_SUCCESS;
    }
  }
  nd = 0;
  clearApc(apc);
  fcd[0].iedge = NO_VERTEX;
  if (type & BNS_VERT_TYPE_ENDPOINT) {
    int ifcd = 0;
    // JS passes fcd.slice(ifcd): a new array holding the SAME Fcd objects, so its writes reach fcd
    auto setOne = [&](int iedge, int flow) {
      std::vector<Fcd> view(fcd.begin() + ifcd, fcd.end());
      int ret2 = bSetFlowToCheckOneBond(pBNS, iedge, flow, view);
      std::copy(view.begin(), view.end(), fcd.begin() + ifcd);
      return ret2;
    };
    const int steps[4][3] = {{v1, BNS_VERT_TYPE_C_GROUP, 1}, {v2, BNS_VERT_TYPE_C_GROUP, 1},
                             {v1, BNS_VERT_TYPE_TGROUP, 1}, {v2, BNS_VERT_TYPE_TGROUP, 0}};
    for (const auto& st : steps) {
      const int vv = st[0], tp = st[1], flow = st[2];
      const int iedge = getEdgeToGroupVertex(pBNS, vv, tp);
      if (iedge != NO_VERTEX) {
        const int ret2 = setOne(iedge, flow);
        if (IS_BNS_ERROR(ret2)) return ret2;
        nd += ret2;
        while (fcd[ifcd].iedge != NO_VERTEX) ifcd += 1;
      }
    }
    iapc = 0;
    if (t2 == NO_VERTEX) {
      vNew = bAddNewVertex(pBNS, v2, 1, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew;
      apc.bSetNew[iapc] = 1;
      iapc += 1;
    }
    iapc = 0;
    if (t1 == NO_VERTEX) {
      n = bAddStCapToAVertex(pBNS, v1, t2 == NO_VERTEX ? v2 : t2, apc.nOldCapsVert[iapc], nd, 0);
      apc.bSetOldCapsVert[iapc] = n;
      apc.vOldVert[iapc] = v1;
      iapc += 1;
    }
  } else {
    vNew = bAddNewVertex(pBNS, v2, 1, 0, 1, nd);
    if (IS_BNS_ERROR(vNew)) return vNew;
    apc.vNewVertex[0] = vNew;
    apc.bSetNew[0] = 1;
    n = bAddStCapToAVertex(pBNS, v1, v2, apc.nOldCapsVert[0], nd, 0);
    apc.bSetOldCapsVert[0] = n;
    apc.vOldVert[0] = v1;
  }
  if (nd < 0 || nd % 2) return BNS_SET_ALTP_ERR;
  return BNS_CHK_ALTP_SET_SUCCESS;
}

/** bRestoreBnsAfterCheckAltPath */
static int bRestoreBnsAfterCheckAltPath(BnStruct* pBNS, Apc& apc, int bChangeFlow) {
  auto removeNew = [&](bool updHCharge) {
    for (int i = 1; i >= 0; i -= 1) {
      if (apc.bSetNew[i]) {
        const int vNew = apc.vNewVertex[i];
        BnsVertex& pNewVert = pBNS->vert[vNew];
        for (int j = 0; j < pNewVert.num_adj_edges; j += 1) {
          const int ie = IE(pBNS, vNew, j);
          BnsEdge& pEdge = pBNS->edge[ie];
          const int vOld = pEdge.neighbor12 ^ vNew;
          BnsVertex& pOldVert = pBNS->vert[vOld];
          if (updHCharge) {
            pOldVert.st_edge.flow -= pEdge.flow;
            pOldVert.st_edge.cap -= pEdge.flow;
          }
          pOldVert.num_adj_edges -= 1;
          setIE(pBNS, vOld, pOldVert.num_adj_edges, 0);
          clearEdgeObj(pEdge);
          pBNS->num_edges -= 1;
        }
        clearVertex(pNewVert);
        pBNS->num_vertices -= 1;
      }
    }
  };
  auto restoreCaps = [&](bool checkFlow) {
    for (int i = 1; i >= 0; i -= 1) {
      int n = apc.bSetOldCapsVert[i];
      if (n) {
        const int v = apc.vOldVert[i];
        BnsVertex& pOldVert = pBNS->vert[v];
        if (checkFlow && !(pOldVert.st_edge.flow <= apc.nOldCapsVert[i][0])) continue;
        pOldVert.st_edge.cap = apc.nOldCapsVert[i][0];
        n -= 1;
        for (int j = 0; j < n && j < pOldVert.num_adj_edges; j += 1) {
          pBNS->edge[IE(pBNS, v, j)].cap = apc.nOldCapsVert[i][j + 1];
        }
      }
    }
  };
  if (bChangeFlow & BNS_EF_UPD_H_CHARGE) {
    removeNew(true);
    restoreCaps(true);
  } else {
    restoreCaps(false);
    removeNew(false);
  }
  return 0;
}
static void clearEdgeObj(BnsEdge& e) {
  e.neighbor1 = 0; e.neighbor12 = 0; e.neigh_ord[0] = 0; e.neigh_ord[1] = 0;
  e.cap = 0; e.cap0 = 0; e.flow = 0; e.flow0 = 0; e.pass = 0; e.forbidden = 0;
}

// a JS array store past the end grows it (pBD->RadEndpoints / RadEdges)
static void radSet(std::vector<int>& v, int i, int x) {
  if (i >= (int)v.size()) v.resize(i + 1, 0);
  v[i] = x;
}

/**
 * SetRadEndpoints2: each radical's reachable atoms (a search with the radical
 * alone enabled), then a new vertex per radical joined to them, so that the
 * search may move the radical. One radical at a time only: two or more
 * radicals need the library's NodeSet merging, which is not ported.
 */
static int setRadEndpoints2(BnStruct* pBNS, BnData* pBD, int bRadSrchMode) {
  const int delta = 1;
  if (pBNS->tot_st_cap <= pBNS->tot_st_flow) return 0;
  std::vector<int> vRadList;
  for (int i = 0; i < pBNS->num_atoms; i += 1) {
    if (pBNS->vert[i].st_edge.cap - delta == (pBNS->vert[i].st_edge.flow & EDGE_FLOW_ST_MASK)) {
      if ((int)vRadList.size() < MAX_NUM_RAD) {
        pBNS->vert[i].st_edge.cap -= delta;
        pBNS->tot_st_cap -= delta;
        vRadList.push_back(i);
      }
    }
  }
  const int nNumRad = (int)vRadList.size();
  if (pBNS->tot_st_cap - pBNS->tot_st_flow > nNumRad) return BNS_CAP_FLOW_ERR;
  if (nNumRad > 1) fail("inchi-norm: a structure with more than one radical (SetRadEndpoints2's NodeSet merge) is not ported");
  int ret = 0;
  for (int j = 0; j < nNumRad; j += 1) {
    const int i = vRadList[j];
    pBD->nNumRadEndpoints = 0;
    pBD->nNumRadEdges = 0;
    pBD->bRadSrchMode = bRadSrchMode;
    pBNS->alt_path = &pBNS->altp[0];
    pBNS->bChangeFlow = 0;
    pBNS->vert[i].st_edge.cap += delta;
    pBNS->tot_st_cap += delta;
    ret = bnsSearch(pBNS, pBD, BNS_EF_RAD_SRCH);
    reInitBnData(pBD);
    reInitBnStructAltPaths(pBNS);
    pBD->bRadSrchMode = RAD_SRCH_NORM;
    pBNS->vert[i].st_edge.cap -= delta;
    pBNS->tot_st_cap -= delta;
    if (IS_BNS_ERROR(ret)) { removeRadEndpoints(pBNS, pBD, nullptr); return ret; }
    if (ret) { removeRadEndpoints(pBNS, pBD, nullptr); return BNS_RADICAL_ERR; }
    if (pBD->nNumRadEndpoints >= 2) {
      // qsort by (radical, endpoint): the pairs are distinct, so the order is the sort's
      std::vector<std::array<int, 2>> pairs;
      for (int k = 0; k < pBD->nNumRadEndpoints; k += 2) pairs.push_back({pBD->RadEndpoints[k], pBD->RadEndpoints[k + 1]});
      std::stable_sort(pairs.begin(), pairs.end(), [](const std::array<int, 2>& a, const std::array<int, 2>& b) {
        int c = (a[0] - b[0]) ? (a[0] - b[0]) : (a[1] - b[1]);
        return c < 0;
      });
      for (int k = 0; k < (int)pairs.size(); k += 1) { pBD->RadEndpoints[2 * k] = pairs[k][0]; pBD->RadEndpoints[2 * k + 1] = pairs[k][1]; }
      if (pBD->RadEndpoints[0] != i || pBD->RadEndpoints[pBD->nNumRadEndpoints - 2] != i) {
        removeRadEndpoints(pBNS, pBD, nullptr);
        return BNS_RADICAL_ERR;
      }
    }
  }
  for (int j = 0; j < nNumRad; j += 1) {
    pBNS->vert[vRadList[j]].st_edge.cap += delta;
    pBNS->tot_st_cap += delta;
  }
  if (nNumRad == 1 && !pBD->nNumRadEndpoints) {
    radSet(pBD->RadEndpoints, 0, vRadList[0]);
    radSet(pBD->RadEndpoints, 1, -1);  // an immobile radical, only one edge to add
    pBD->nNumRadEndpoints = 2;
  }
  if (pBD->nNumRadEndpoints >= 2) {
    int nNumRadicals = 0;
    int nd = 0;
    int j;
    for (int i = 0; i < pBD->nNumRadEndpoints; i = j) {
      const int wRad = pBD->RadEndpoints[i];
      const BnsVertex& pRad = pBNS->vert[wRad];
      int d = pRad.st_edge.cap - (pRad.st_edge.flow & EDGE_FLOW_ST_MASK);
      if (d <= 0) d = 1;
      int nNumEdges = 0;
      for (j = i; j < pBD->nNumRadEndpoints && wRad == pBD->RadEndpoints[j]; j += 2) {
        nNumEdges += pBD->RadEndpoints[j + 1] != -1 ? 1 : 0;
      }
      const int vRad = bAddNewVertex(pBNS, wRad, d, d, nNumEdges + 1, nd);
      if (IS_BNS_ERROR(vRad)) { removeRadEndpoints(pBNS, pBD, nullptr); return vRad; }
      const BnsVertex& pNew = pBNS->vert[vRad];
      radSet(pBD->RadEdges, pBD->nNumRadEdges++, IE(pBNS, vRad, pNew.num_adj_edges - 1));
      for (int k = i; k < j; k += 2) pBD->RadEndpoints[k] = vRad;
      nNumRadicals += 1;
    }
    for (int i = 0; i < pBD->nNumRadEndpoints; i = j) {
      const int vRad = pBD->RadEndpoints[i];
      for (j = i; j < pBD->nNumRadEndpoints && vRad == pBD->RadEndpoints[j]; j += 2) {
        int vEndp = pBD->RadEndpoints[j + 1];
        if (vEndp == -1) continue;
        int edgeFlow = 0;
        if (vEndp < 0) { edgeFlow = 1; vEndp = -vEndp - 2; }
        const int e = addNewEdge(pBNS, vRad, vEndp, 1, edgeFlow);
        if (IS_BNS_ERROR(e)) { removeRadEndpoints(pBNS, pBD, nullptr); return e; }
        radSet(pBD->RadEdges, pBD->nNumRadEdges++, e);
      }
    }
    pBD->nNumRadicals = nNumRadicals;
    return nNumRadicals;
  }
  return 0;
}

/** AddNewEdge */
static int addNewEdge(BnStruct* pBNS, int ip1, int ip2, int nEdgeCap, int nEdgeFlow) {
  const int ie = pBNS->num_edges;
  if (ip1 >= pBNS->max_vertices || ip1 < 0 || ip2 >= pBNS->max_vertices || ip2 < 0
      || ie >= pBNS->max_edges || ie < 0) return BNS_VERT_EDGE_OVFL;
  BnsVertex& p1 = pBNS->vert[ip1];
  BnsVertex& p2 = pBNS->vert[ip2];
  if (p1.iedge < 0 || p1.iedge + p1.max_adj_edges > pBNS->max_iedges
      || p2.iedge < 0 || p2.iedge + p2.max_adj_edges > pBNS->max_iedges
      || p1.num_adj_edges >= p1.max_adj_edges || p2.num_adj_edges >= p2.max_adj_edges) return BNS_VERT_EDGE_OVFL;
  BnsEdge& e = pBNS->edge[ie];
  clearEdgeObj(e);
  e.neighbor1 = std::min(ip1, ip2);
  e.neighbor12 = ip1 ^ ip2;
  setIE(pBNS, ip1, p1.num_adj_edges, ie);
  setIE(pBNS, ip2, p2.num_adj_edges, ie);
  e.neigh_ord[ip1 > ip2 ? 1 : 0] = p1.num_adj_edges++;
  e.neigh_ord[ip1 < ip2 ? 1 : 0] = p2.num_adj_edges++;
  e.cap = e.cap0 = nEdgeCap;
  e.flow = e.flow0 = nEdgeFlow;
  p1.st_edge.flow += nEdgeFlow;
  p2.st_edge.flow += nEdgeFlow;
  if (p1.st_edge.cap < p1.st_edge.flow) p1.st_edge.cap = p1.st_edge.flow;
  if (p2.st_edge.cap < p2.st_edge.flow) p2.st_edge.cap = p2.st_edge.flow;
  pBNS->num_edges += 1;
  return ie;
}

/** RemoveRadEndpoints: the radical vertices and edges taken out again, newest first */
static int removeRadEndpoints(BnStruct* pBNS, BnData* pBD, Atoms* at) {
  for (int i = pBD->nNumRadEdges - 1; i >= 0; i -= 1) {
    const int ie = pBD->RadEdges[i];
    if (ie < 0 || ie >= pBNS->num_edges) return BNS_PROGRAM_ERR;
    BnsEdge& e = pBNS->edge[ie];
    const int v1 = e.neighbor1;
    const int v2 = e.neighbor12 ^ v1;
    if (ie + 1 != pBNS->num_edges || v1 < 0 || v1 >= pBNS->num_vertices || v2 < 0 || v2 >= pBNS->num_vertices) return BNS_PROGRAM_ERR;
    BnsVertex& p1 = pBNS->vert[v1];
    BnsVertex& p2 = pBNS->vert[v2];
    if (IE(pBNS, v2, p2.num_adj_edges - 1) != ie || IE(pBNS, v1, p1.num_adj_edges - 1) != ie) return BNS_PROGRAM_ERR;
    p2.num_adj_edges -= 1;
    p1.num_adj_edges -= 1;
    setIE(pBNS, v2, p2.num_adj_edges, 0);
    setIE(pBNS, v1, p1.num_adj_edges, 0);
    p2.st_edge.flow -= e.flow;
    p1.st_edge.flow -= e.flow;
    if (!p2.num_adj_edges && v2 >= pBNS->num_atoms) {
      if (v2 + 1 != pBNS->num_vertices) return BNS_PROGRAM_ERR;
      clearVertex(p2);
      pBNS->num_vertices -= 1;
    }
    if (!p1.num_adj_edges && v1 >= pBNS->num_atoms) {
      if (v1 + 1 != pBNS->num_vertices) return BNS_PROGRAM_ERR;
      clearVertex(p1);
      pBNS->num_vertices -= 1;
    }
    if (at && v1 < pBNS->num_atoms) {
      const int d = p1.st_edge.cap - p1.st_edge.flow;
      int rad = (*at)[v1].radical;
      if (d == 0) { if (rad == RADICAL_DOUBLET) rad = 0; } else if (d == 1) { if (rad != RADICAL_DOUBLET) rad = RADICAL_DOUBLET; }
      (*at)[v1].radical = rad;
    }
    clearEdgeObj(e);
    pBNS->num_edges -= 1;
  }
  pBD->nNumRadEdges = 0;
  pBD->nNumRadicals = 0;
  pBD->bRadSrchMode = RAD_SRCH_NORM;
  return 0;
}

/** RestoreRadicalsOnly: the atoms' radicals as the radical edges now carry them */
static int restoreRadicalsOnly(BnStruct* pBNS, BnData* pBD, Atoms* at) {
  for (int i = pBD->nNumRadEdges - 1; i >= 0; i -= 1) {
    const int ie = pBD->RadEdges[i];
    if (ie < 0 || ie >= pBNS->num_edges) return BNS_PROGRAM_ERR;
    const BnsEdge& e = pBNS->edge[ie];
    const int v1 = e.neighbor1;
    const int v2 = e.neighbor12 ^ v1;
    if (v1 < 0 || v1 >= pBNS->num_atoms || v2 < pBNS->num_atoms || v2 >= pBNS->num_vertices) return BNS_PROGRAM_ERR;
    const BnsVertex& p1 = pBNS->vert[v1];
    if (IE(pBNS, v2, e.neigh_ord[1]) != ie || IE(pBNS, v1, e.neigh_ord[0]) != ie) return BNS_PROGRAM_ERR;
    if (at && v1 < pBNS->num_atoms) {
      const int d = p1.st_edge.cap - p1.st_edge.flow + e.flow;
      int rad = (*at)[v1].radical;
      if (d == 0) { if (rad == RADICAL_DOUBLET) rad = 0; } else if (d == 1) { if (rad != RADICAL_DOUBLET) rad = RADICAL_DOUBLET; }
      (*at)[v1].radical = rad;
    }
  }
  return 0;
}

/** bExistsAltPath */
static int bExistsAltPath(BnStruct* pBNS, BnData* pBD, AATG* pAATG, Atoms& at, int numAtoms, int nVertDoubleBond,
                          int nVertSingleBond, int pathType) {
  int ret = 0, retVal = 0, bError = 0, bSuccess = 0, bChangeFlow = 0, nDelta = 0, bDoMarkChangedBonds = 1;
  int type;
  Eif eif = newEif();
  switch (pathType) {
    case ALT_PATH_MODE_TAUTOM:
      type = BNS_VERT_TYPE_ENDPOINT;
      bChangeFlow = BNS_EF_CHNG_RSTR;
      if (!at[nVertSingleBond].endpoint && (!nGetEndpointInfo(at, nVertSingleBond, eif) || !eif.cDonor)) return 0;
      if (!at[nVertDoubleBond].endpoint && (!nGetEndpointInfo(at, nVertDoubleBond, eif) || !eif.cAcceptor)) return 0;
      break;
    case ALT_PATH_MODE_CHARGE:
      type = BNS_VERT_TYPE_C_POINT;
      bChangeFlow = BNS_EF_CHNG_RSTR | BNS_EF_ALTR_BONDS;
      break;
    case ALT_PATH_MODE_4_SALT:
    case ALT_PATH_MODE_4_SALT2:
      type = BNS_VERT_TYPE_ENDPOINT;
      bChangeFlow = BNS_EF_CHNG_RSTR | BNS_EF_ALTR_BONDS;
      if (!bIsBnsEndpoint(pBNS, nVertSingleBond) && (!nGetEndpointInfo(at, nVertSingleBond, eif) || !eif.cDonor)) return 0;
      if (!bIsBnsEndpoint(pBNS, nVertDoubleBond) && (!nGetEndpointInfo(at, nVertDoubleBond, eif) || !eif.cAcceptor)) return 0;
      break;
    case ALT_PATH_MODE_REM2H_CHG:
      bChangeFlow |= BNS_EF_ALTR_BONDS;
      [[fallthrough]];
    case ALT_PATH_MODE_REM2H_TST:
      bChangeFlow |= BNS_EF_CHNG_RSTR;
      type = BNS_VERT_TYPE_ENDPOINT;
      if (!bIsBnsEndpoint(pBNS, nVertSingleBond) && (!nGetEndpointInfo(at, nVertSingleBond, eif) || !eif.cDonor)) return 0;
      if (!bIsBnsEndpoint(pBNS, nVertDoubleBond) && (!nGetEndpointInfo(at, nVertDoubleBond, eif) || !eif.cDonor)) return 0;
      break;
    case ALT_PATH_MODE_ADD2H_CHG:
      bChangeFlow |= BNS_EF_ALTR_BONDS;
      [[fallthrough]];
    case ALT_PATH_MODE_ADD2H_TST:
      bChangeFlow |= BNS_EF_CHNG_RSTR;
      type = BNS_VERT_TYPE_ENDPOINT;
      if (!bIsBnsEndpoint(pBNS, nVertSingleBond) && (!nGetEndpointInfo(at, nVertSingleBond, eif) || !eif.cAcceptor)) return 0;
      if (!bIsBnsEndpoint(pBNS, nVertDoubleBond) && (!nGetEndpointInfo(at, nVertDoubleBond, eif) || !eif.cAcceptor)) return 0;
      break;
    case ALT_PATH_MODE_REM_PROTON:
      type = 0;
      bChangeFlow = (BNS_EF_SAVE_ALL | BNS_EF_UPD_H_CHARGE) | BNS_EF_ALTR_NS;
      break;
    default:
      type = 0;
      bChangeFlow = BNS_EF_CHNG_RSTR;
      break;
  }
  thread_local Apc apc;
  clearApc(apc);
  if ((int)apc.nOldCapsVert[0].size() < MAXVAL + 1) apc.nOldCapsVert[0].assign(MAXVAL + 1, 0);
  if ((int)apc.nOldCapsVert[1].size() < MAXVAL + 1) apc.nOldCapsVert[1].assign(MAXVAL + 1, 0);
  thread_local std::vector<Fcd> fcd(4 * BNS_MAX_NUM_FLOW_CHANGES + 1);
  if (fcd.size() < 4 * BNS_MAX_NUM_FLOW_CHANGES + 1) fcd.resize(4 * BNS_MAX_NUM_FLOW_CHANGES + 1);
  ret = setRadEndpoints2(pBNS, pBD, RAD_SRCH_NORM);
  if (IS_BNS_ERROR(ret)) return ret;
  int nd = 0;
  ret = bSetBnsToCheckAltPath(pBNS, nVertDoubleBond, nVertSingleBond, type, pathType, apc, fcd, nd);
  bool gotoReinit = false;
  switch (ret) {
    case BNS_CHK_ALTP_NO_ALTPATH:
      return removeRadEndpoints(pBNS, pBD, nullptr);
    case BNS_CHK_ALTP_SAME_TGROUP:
      bSuccess = 1;
      gotoReinit = true;
      break;
    case BNS_CHK_ALTP_SAME_VERTEX:
      ret = removeRadEndpoints(pBNS, pBD, nullptr);
      return ret ? ret : 1;
    case BNS_CHK_ALTP_SET_SUCCESS:
      break;
    case BNS_CANT_SET_BOND:
      gotoReinit = true;
      break;
    default:
      removeRadEndpoints(pBNS, pBD, nullptr);
      if (IS_BNS_ERROR(ret)) return ret;
      return BNS_PROGRAM_ERR;
  }
  const int bAdjustRadicals = (bChangeFlow & BNS_EF_UPD_RAD_ORI) && !(bChangeFlow & BNS_EF_RSTR_FLOW);
  if (!gotoReinit) {
    ret = runBnsSearch(pBNS, pBD, bChangeFlow);
    if (IS_BNS_ERROR(ret)) {
      bError = ret;
    } else if (ret > 0) {
      if (2 * ret >= nd) {
        nDelta = 2 * ret - nd;
        if (pAATG && pAATG->nMarkedAtom) {
          if (pAATG->nAtTypeTotals && (bChangeFlow & BNS_EF_UPD_H_CHARGE)) {
            auto& mk = *pAATG->nMarkedAtom;
            std::fill(mk.begin(), mk.begin() + std::min((int)mk.size(), std::max(0, numAtoms)), 0);
            subtractOrChangeAtHChargeBNS(pBNS, at, numAtoms, pAATG->nAtTypeTotals, pAATG->nMarkedAtom, nullptr, 1);
            subtractOrChangeAtHChargeBNS(pBNS, at, numAtoms, nullptr, nullptr, pAATG->t_group_info, 0);
          } else if (!pAATG->nAtTypeTotals) {
            fail("inchi-norm: MarkAtomsAtTautGroups is not ported");
          }
        }
        if (bDoMarkChangedBonds) {
          retVal = bSetBondsAfterCheckOneBond(pBNS, fcd, -1, at, numAtoms, bChangeFlow);
          if (IS_BNS_ERROR(retVal)) bError = retVal;
          ret = setBondsFromBnStructFlow(pBNS, at, numAtoms, bChangeFlow);
          if (IS_BNS_ERROR(ret)) {
            bError = ret;
          } else if (!(ret & 1) && !(retVal & 1)) {
            bSuccess = 1;
          } else if ((((ret & 1) || (retVal & 1)) && (bChangeFlow & BNS_EF_ALTR_BONDS)) || (bChangeFlow & BNS_EF_UPD_H_CHARGE)) {
            bSuccess = 3;
          } else {
            bError = BNS_BOND_ERR;
          }
          if (!bError && pAATG && pAATG->nMarkedAtom && (bChangeFlow & BNS_EF_UPD_H_CHARGE)) {
            if (bAdjustRadicals) {
              const int r = restoreRadicalsOnly(pBNS, pBD, &at);
              if (IS_BNS_ERROR(r)) bError = r;
            }
            addChangedAtHChargeBNS(at, numAtoms, pAATG->nAtTypeTotals, pAATG->nMarkedAtom);
            if (bChangeFlow & BNS_EF_CHNG_FLOW) eliminatePlusMinusChargeAmbiguity(pBNS, numAtoms);
          }
        }
      }
      ret = restoreBnStructFlow(pBNS, bChangeFlow & BNS_EF_CHNG_RSTR);
      if (IS_BNS_ERROR(ret)) bError = ret;
    }
  }
  bRestoreBnsAfterCheckAltPath(pBNS, apc, bChangeFlow & BNS_EF_UPD_H_CHARGE);
  bRestoreFlowAfterCheckOneBond(pBNS, fcd);
  retVal = removeRadEndpoints(pBNS, pBD, bAdjustRadicals ? &at : nullptr);
  reInitBnStructAltPaths(pBNS);
  return bError ? bError : retVal ? retVal : (bSuccess + 4 * nDelta);
}

/** bExistsAnyAltPath */
static int bExistsAnyAltPath(BnStruct* pBNS, BnData* pBD, Atoms& at, int numAtoms, int nVert2, int nVert1, int pathType) {
  const int nRet1 = bExistsAltPath(pBNS, pBD, nullptr, at, numAtoms, nVert2, nVert1, pathType);
  if (nRet1 > 0) return nRet1;
  const int nRet2 = bExistsAltPath(pBNS, pBD, nullptr, at, numAtoms, nVert1, nVert2, pathType);
  if (nRet2 > 0) return nRet2;
  if (IS_BNS_ERROR(nRet1)) return nRet1;
  if (IS_BNS_ERROR(nRet2)) return nRet2;
  return 0;
}

// --------------------------------------------------------- MarkTautomerGroups

/** bIsCenterPointStrict */
static int bIsCenterPointStrict(Atoms& atom, int iat) {
  const InpAtom& a = atom[iat];
  if (a.valence == a.chem_bonds_valence) {
    const int ev = getEndpointValence(a.el_number);
    if (ev && ((ev > a.valence && (a.num_H || a.charge == -1)) || (!a.charge && a.c_point))) return 1;
    return 0;
  }
  if (a.valence + 1 == a.chem_bonds_valence && isCenterpointElemStrict(a.el_number)) return 1;
  return 0;
}

static bool REPLACE_THE_BOND(int x) { return x == BOND_SINGLE || x == BOND_DOUBLE || x == BOND_ALTERN || x == BOND_ALT12NS; }

/** are_alt_bonds */
static int areAltBonds(const std::vector<int>& bonds, int len) {
  int bTautBondPresent = BOND_ALTERN;
  int nextBond;
  if (len < 2 || bonds[0] == BOND_TRIPLE || bonds[0] == BOND_ALT_13) return 0;
  if (bonds[0] == BOND_TAUTOM) {
    bTautBondPresent = BOND_TAUTOM;
    nextBond = 0;
  } else {
    nextBond = bonds[0] == BOND_SINGLE ? BOND_DOUBLE : bonds[0] == BOND_DOUBLE ? BOND_SINGLE : 0;
  }
  for (int i = 1; i < len; i += 1) {
    int bAnyBond;
    if (bonds[i] == BOND_TAUTOM) {
      bTautBondPresent = BOND_TAUTOM;
      bAnyBond = 1;
    } else {
      bAnyBond = (bonds[i] == BOND_ALTERN || bonds[i] == BOND_ALT12NS) ? 1 : 0;
    }
    if (nextBond) {
      if (bonds[i] == nextBond || bAnyBond) {
        nextBond = nextBond == BOND_SINGLE ? BOND_DOUBLE : BOND_SINGLE;
        continue;
      }
      return 0;
    }
    if (bonds[i] == BOND_SINGLE) { nextBond = BOND_DOUBLE; continue; }
    if (bonds[i] == BOND_DOUBLE) { nextBond = BOND_SINGLE; continue; }
    if (!bAnyBond) return 0;
  }
  return !nextBond ? bTautBondPresent : (nextBond == BOND_SINGLE ? BOND_DOUBLE : BOND_SINGLE);
}

/** AddEndPoints (a store past EndPoint's end throws in the JS: .at() throws here) */
static int addEndPoints(std::vector<EndPoint>& EndPointTmp, int nNumNew, std::vector<EndPoint>& EndPoint_, int nMax, int nNum) {
  for (int j = 0; j < nNumNew; j += 1) {
    int i = 0;
    for (; i < nNum; i += 1) if (EndPoint_[i].nAtomNumber == EndPointTmp[j].nAtomNumber) break;
    if (i == nNum) {
      if (i > nMax) return -1;
      copyEndPoint(EndPoint_.at(nNum++), EndPointTmp[j]);
    }
  }
  return nNum;
}

/** AddBondsPos */
static int addBondsPos(Atoms& atom, std::vector<BondPos>& BondPosTmp, int nNumTmp, std::vector<BondPos>& BondPos_, int nMax, int nNum) {
  for (int j = 0; j < nNumTmp; j += 2) {
    const int curAt = BondPosTmp[j].nAtomNumber;
    const int nxtAt = atom[curAt].neighbor[BondPosTmp[j].neighbor_index];
    for (int k = 0; k < atom[nxtAt].valence; k += 1) {
      if (curAt == atom[nxtAt].neighbor[k]) {
        BondPosTmp[j + 1].nAtomNumber = nxtAt;
        BondPosTmp[j + 1].neighbor_index = k;
        break;
      }
    }
  }
  for (int j = 0; j < nNumTmp; j += 2) {
    int i = 0;
    for (; i < nNum; i += 1) {
      if ((BondPos_[i].nAtomNumber == BondPosTmp[j].nAtomNumber && BondPos_[i].neighbor_index == BondPosTmp[j].neighbor_index)
          || (BondPos_[i].nAtomNumber == BondPosTmp[j + 1].nAtomNumber && BondPos_[i].neighbor_index == BondPosTmp[j + 1].neighbor_index)) break;
    }
    if (i == nNum) {
      if (i > nMax) return -1;
      BondPos_.at(nNum).nAtomNumber = BondPosTmp[j].nAtomNumber;
      BondPos_.at(nNum).neighbor_index = BondPosTmp[j].neighbor_index;
      nNum += 1;
    }
  }
  return nNum;
}

static void fillEndPointTmp(EndPoint& ep, Atoms& atom, int endpoint) {
  if (!atom[endpoint].endpoint) {
    addAtom2num(ep.num, atom, endpoint, 2);
    addAtom2DA(ep.num_DA, atom, endpoint, 2);
  } else {
    clearEndPoint(ep);
  }
  ep.nAtomNumber = endpoint;
  ep.nGroupNumber = atom[endpoint].endpoint;
  ep.nEquNumber = 0;
}

static int commitRing(TautRingCtx& ctx, std::vector<BondPos>& BondPosTmp, int nNumBondPosTmp, std::vector<EndPoint>& EndPointTmp,
                      int nNumEndPointTmp) {
  const int nNumBondPos = addBondsPos(*ctx.atom, BondPosTmp, nNumBondPosTmp, *ctx.BondPos_, ctx.nMaxBP, ctx.n->bp);
  const int nNumEndPoint = addEndPoints(EndPointTmp, nNumEndPointTmp, *ctx.EndPoint_, ctx.nMaxEP, ctx.n->ep);
  int ret = 0;
  if (nNumBondPos >= 0 && nNumEndPoint >= 0) {
    if ((ret = (nNumBondPos > ctx.n->bp || nNumEndPoint > ctx.n->ep) ? 1 : 0)) {
      ctx.n->bp = nNumBondPos;
      ctx.n->ep = nNumEndPoint;
    }
  }
  return ret;
}

// pathBonds: a JS array written by index; sized for every index the checks write
static void pbSet(std::vector<int>& v, int i, int x) {
  if (i >= (int)v.size()) v.resize(i + 1, 0);
  v[i] = x;
}

/** Check5MembTautRing */
static int check5MembTautRing(TautRingCtx& ctx, std::vector<DfsPathItem>& DfsPath, int nLenDfsPath, int nStartAtomNeighbor,
                              int nStartAtomNeighbor2, int nStartAtomNeighborNeighbor) {
  (void)nStartAtomNeighbor;
  Atoms& atom = *ctx.atom;
  const int n1 = DfsPath[0].at_no;
  const int n2 = DfsPath[1].at_no;
  std::vector<EndPoint> EndPointTmp(2);
  std::vector<BondPos> BondPosTmp(8);
  std::vector<int> pathBonds;
  Eif eif1 = newEif(), eif2 = newEif();
  if (nLenDfsPath != 4) return 0;
  if (nStartAtomNeighbor2 >= 0 || nStartAtomNeighborNeighbor >= 0) return 0;
  if (!nGetEndpointInfo(atom, n1, eif1) || !nGetEndpointInfo(atom, n2, eif2)) return 0;
  const int nMobile = atom[n1].num_H + (atom[n1].charge == -1 ? 1 : 0) + atom[n2].num_H + (atom[n2].charge == -1 ? 1 : 0);
  const int numTautEndpoints = (atom[n1].endpoint ? 1 : 0) + (atom[n2].endpoint ? 1 : 0);
  if (numTautEndpoints == 0 && nMobile != 1) return 0;
  if (atom[n1].endpoint != atom[n2].endpoint || !atom[n1].endpoint) {
    const int nErr = bExistsAnyAltPath(ctx.pBNS, ctx.pBD, atom, ctx.numAtoms, n1, n2, ALT_PATH_MODE_TAUTOM);
    if (nErr <= 0) return nErr;
  }
  int nNumEndPointTmp = 0;
  for (int j = 0; j < 2; j += 1) fillEndPointTmp(EndPointTmp[nNumEndPointTmp++], atom, j ? n1 : n2);
  int nNumBondPosTmp = 0;
  int i;
  for (i = 1; i <= nLenDfsPath; i += 1) {
    const int bt = DfsPath[i].bond_type;
    pbSet(pathBonds, i - 1, bt);
    if (REPLACE_THE_BOND(bt)) {
      BondPosTmp[nNumBondPosTmp].nAtomNumber = DfsPath[i].at_no;
      BondPosTmp[nNumBondPosTmp].neighbor_index = DfsPath[i].bond_pos;
      nNumBondPosTmp += 2;
    }
  }
  if (!(i = areAltBonds(pathBonds, nLenDfsPath))) return 0;
  if ((i == BOND_SINGLE && ((!atom[n1].endpoint && !eif1.cDonor) || (!atom[n2].endpoint && !eif2.cAcceptor)))
      || (i == BOND_DOUBLE && ((!atom[n1].endpoint && !eif1.cAcceptor) || (!atom[n2].endpoint && !eif2.cDonor)))) return 0;
  return commitRing(ctx, BondPosTmp, nNumBondPosTmp, EndPointTmp, nNumEndPointTmp);
}

/** Check6MembTautRing */
static int check6MembTautRing(TautRingCtx& ctx, std::vector<DfsPathItem>& DfsPath, int nLenDfsPath, int nStartAtomNeighbor,
                              int nStartAtomNeighbor2, int nStartAtomNeighborNeighbor) {
  Atoms& atom = *ctx.atom;
  std::vector<EndPoint> EndPointTmp(2);
  std::vector<BondPos> BondPosTmp(16);
  std::vector<int> pathBonds[2];
  Eif eif1 = newEif(), eif2 = newEif();
  if (nStartAtomNeighbor >= 0 || nStartAtomNeighbor2 >= 0 || nStartAtomNeighborNeighbor >= 0) return -1;
  if (nLenDfsPath != 5) return -1;
  const int nAt = DfsPath[0].at_no;
  const int middlePos = (nLenDfsPath + 1) / 2;
  const int nxtAt = DfsPath[middlePos].at_no;
  if (atom[nxtAt].valence != 3 || !atom[nxtAt].bCutVertex) return 0;
  int i, oAt = 0;
  for (i = 0; i < atom[nxtAt].valence; i += 1) {
    oAt = atom[nxtAt].neighbor[i];
    if (oAt != DfsPath[middlePos - 1].at_no && oAt != DfsPath[middlePos + 1].at_no) break;
  }
  if (i == atom[nxtAt].valence) return 0;
  int bt = atom[nxtAt].bond_type[i] & ~BOND_MARK_ALL;
  if (bt != BOND_SINGLE && bt != BOND_DOUBLE && bt != BOND_TAUTOM && bt != BOND_ALT12NS && bt != BOND_ALTERN) return 0;
  const int ev1 = nGetEndpointInfo(atom, oAt, eif1);
  if (!ev1) return 0;
  const int nMobile1 = atom[oAt].num_H + (atom[oAt].charge == -1 ? 1 : 0);
  if (bt == BOND_SINGLE && !eif1.cDonor && !atom[oAt].endpoint) return 0;
  const int ev2 = nGetEndpointInfo(atom, nAt, eif2);
  if (!ev2) return 0;
  const int nMobile2 = atom[nAt].num_H + (atom[nAt].charge == -1 ? 1 : 0);
  int nMobile = 0;
  nMobile += ((atom[oAt].endpoint || eif1.cDonor) && bt != BOND_DOUBLE
    && (atom[nAt].endpoint || eif2.cNeutralBondsValence > atom[nAt].valence)) ? 1 : 0;
  nMobile += ((atom[nAt].endpoint || eif2.cDonor) && (atom[oAt].endpoint || eif1.cNeutralBondsValence > atom[oAt].valence)
    && bt != BOND_SINGLE) ? 1 : 0;
  if (!nMobile) return 0;
  int nNumBondPosTmp = 0;
  pbSet(pathBonds[0], 0, bt);
  pbSet(pathBonds[1], 0, bt);
  if (REPLACE_THE_BOND(bt)) {
    BondPosTmp[nNumBondPosTmp].nAtomNumber = nxtAt;
    BondPosTmp[nNumBondPosTmp].neighbor_index = i;
    nNumBondPosTmp += 2;
  }
  for (int j = 0; j < middlePos; j += 1) {
    for (i = 0; i < 2; i += 1) {
      const int k = i ? middlePos + j : middlePos - 1 - j;
      bt = DfsPath[k].bond_type;
      pbSet(pathBonds[i], j + 1, bt);
      if (REPLACE_THE_BOND(bt)) {
        BondPosTmp[nNumBondPosTmp].nAtomNumber = DfsPath[k].at_no;
        BondPosTmp[nNumBondPosTmp].neighbor_index = DfsPath[k].bond_pos;
        nNumBondPosTmp += 2;
      }
    }
  }
  if (!areAltBonds(pathBonds[0], middlePos + 1) || !areAltBonds(pathBonds[1], middlePos + 1)) return 0;
  if (atom[oAt].endpoint != atom[nAt].endpoint || !atom[oAt].endpoint) {
    const int nErr = bExistsAnyAltPath(ctx.pBNS, ctx.pBD, atom, ctx.numAtoms, nAt, oAt, ALT_PATH_MODE_TAUTOM);
    if (nErr <= 0) return nErr;
  }
  int nNumEndPointTmp = 0;
  for (int j = 0; j < 2; j += 1) {
    const int endpoint = j ? nAt : oAt;
    if (!atom[endpoint].endpoint) {
      const int ev = j ? ev2 : ev1;
      const int cbv = j ? eif2.cNeutralBondsValence : eif1.cNeutralBondsValence;
      const int nm = j ? nMobile2 : nMobile1;
      if (nm + cbv != ev) return 0;
    }
    fillEndPointTmp(EndPointTmp[nNumEndPointTmp++], atom, endpoint);
  }
  return commitRing(ctx, BondPosTmp, nNumBondPosTmp, EndPointTmp, nNumEndPointTmp);
}

/** Check7MembTautRing */
static int check7MembTautRing(TautRingCtx& ctx, std::vector<DfsPathItem>& DfsPath, int nLenDfsPath, int nStartAtomNeighbor,
                              int nStartAtomNeighbor2, int nStartAtomNeighborNeighbor) {
  (void)nStartAtomNeighbor;
  Atoms& atom = *ctx.atom;
  std::vector<EndPoint> EndPointTmp(2);
  std::vector<BondPos> BondPosTmp(16);
  std::vector<int> pathBonds;
  Eif eif1 = newEif(), eif2 = newEif();
  if (nLenDfsPath + 2 > 8) return -1;
  if (nLenDfsPath != 6 && nLenDfsPath != 4) return -1;
  int nNumBondPosTmp = 0;
  int nNumEndPointTmp = 0;
  const int o1 = atom[DfsPath[1].at_no].neighbor[nStartAtomNeighborNeighbor];
  const int o2 = atom[DfsPath[0].at_no].neighbor[nStartAtomNeighbor2];
  if (!nGetEndpointInfo(atom, o1, eif1) || !nGetEndpointInfo(atom, o2, eif2)) return 0;
  for (int j = 0; j < 2; j += 1) fillEndPointTmp(EndPointTmp[nNumEndPointTmp++], atom, j ? o2 : o1);
  int k = DfsPath[1].at_no;
  int bt = atom[k].bond_type[nStartAtomNeighborNeighbor] & ~BOND_MARK_ALL;
  pbSet(pathBonds, 0, bt);
  if (REPLACE_THE_BOND(bt)) {
    BondPosTmp[nNumBondPosTmp].nAtomNumber = k;
    BondPosTmp[nNumBondPosTmp].neighbor_index = nStartAtomNeighborNeighbor;
    nNumBondPosTmp += 2;
  }
  int i;
  for (i = 1; i <= nLenDfsPath; i += 1) {
    bt = DfsPath[i].bond_type;
    pbSet(pathBonds, i, bt);
    if (REPLACE_THE_BOND(bt)) {
      BondPosTmp[nNumBondPosTmp].nAtomNumber = DfsPath[i].at_no;
      BondPosTmp[nNumBondPosTmp].neighbor_index = DfsPath[i].bond_pos;
      nNumBondPosTmp += 2;
    }
  }
  bt = atom[DfsPath[0].at_no].bond_type[nStartAtomNeighbor2] & ~BOND_MARK_ALL;
  pbSet(pathBonds, i++, bt);
  if (REPLACE_THE_BOND(bt)) {
    BondPosTmp[nNumBondPosTmp].nAtomNumber = DfsPath[0].at_no;
    BondPosTmp[nNumBondPosTmp].neighbor_index = nStartAtomNeighbor2;
    nNumBondPosTmp += 2;
  }
  if (!areAltBonds(pathBonds, i)) return 0;
  const int j = areAltBonds(pathBonds, i);
  if (!j) return 0;
  if ((j == BOND_SINGLE && ((!atom[o2].endpoint && !eif2.cDonor) || (!atom[o1].endpoint && !eif1.cAcceptor)))
      || (j == BOND_DOUBLE && ((!atom[o2].endpoint && !eif2.cAcceptor) || (!atom[o1].endpoint && !eif1.cDonor)))) return 0;
  const int ret = commitRing(ctx, BondPosTmp, nNumBondPosTmp, EndPointTmp, nNumEndPointTmp);
  if (ret) {
    if (atom[o1].endpoint != atom[o2].endpoint || !atom[o1].endpoint) {
      const int nErr = bExistsAnyAltPath(ctx.pBNS, ctx.pBD, atom, ctx.numAtoms, o1, o2, ALT_PATH_MODE_TAUTOM);
      if (nErr <= 0) return nErr;
    }
  }
  return ret;
}

/** DFS_FindTautInARing */
static int dfsFindTautInARing(TautRingCtx& ctx, int nStartAtom, int nStartAtomNeighbor, int nStartAtomNeighbor2,
                              int nStartAtomNeighborNeighbor, int nCycleLen, std::vector<int>& nDfsPathPos,
                              std::vector<DfsPathItem>& DfsPath, CheckDfsRing checkDfsRing) {
  Atoms& atom = *ctx.atom;
  int nLenDfsPath = 0;
  int nNumFound = 0;
  int nDoNotTouchAtom1 = -1, nDoNotTouchAtom2 = -1;
  int curAt, prvAt, j;
  nCycleLen -= 1;
  DfsPath[nLenDfsPath].at_no = curAt = nStartAtom;
  DfsPath[nLenDfsPath].bond_type = 0;
  DfsPath[nLenDfsPath].bond_pos = -1;
  nDfsPathPos[curAt] = nLenDfsPath + 1;
  int nMinLenDfsPath = 0;
  if (nStartAtomNeighbor2 >= 0) nDoNotTouchAtom1 = atom[curAt].neighbor[nStartAtomNeighbor2];
  if (nStartAtomNeighbor >= 0) {
    j = nStartAtomNeighbor;
    prvAt = curAt;
    curAt = atom[prvAt].neighbor[j];
    DfsPath[nLenDfsPath].bond_type = atom[prvAt].bond_type[j] & ~BOND_MARK_ALL;
    DfsPath[nLenDfsPath].bond_pos = j;
    nLenDfsPath += 1;
    DfsPath[nLenDfsPath].at_no = curAt;
    DfsPath[nLenDfsPath].bond_type = 0;
    DfsPath[nLenDfsPath].bond_pos = -1;
    nDfsPathPos[curAt] = nLenDfsPath + 1;
    nMinLenDfsPath += 1;
    if (nStartAtomNeighborNeighbor >= 0) nDoNotTouchAtom2 = atom[curAt].neighbor[nStartAtomNeighborNeighbor];
  }
  while (nLenDfsPath >= nMinLenDfsPath) {
    j = ++DfsPath[nLenDfsPath].bond_pos;
    if (j < atom[curAt = DfsPath[nLenDfsPath].at_no].valence) {
      DfsPath[nLenDfsPath].bond_type = atom[curAt].bond_type[j] & ~BOND_MARK_ALL;
      const int nxtAt = atom[curAt].neighbor[j];
      if (nxtAt == nDoNotTouchAtom1 || nxtAt == nDoNotTouchAtom2) {
        // skip
      } else if (nDfsPathPos[nxtAt]) {
        if (nDfsPathPos[nxtAt] == 1 && nLenDfsPath == nCycleLen) {
          const int ret = checkDfsRing(ctx, DfsPath, nLenDfsPath, nStartAtomNeighbor, nStartAtomNeighbor2, nStartAtomNeighborNeighbor);
          if (ret < 0) { nNumFound = ret; break; }
          nNumFound += ret;
        }
      } else if (bIsCenterPointStrict(atom, nxtAt) && nLenDfsPath < nCycleLen) {
        nLenDfsPath += 1;
        curAt = nxtAt;
        DfsPath[nLenDfsPath].at_no = curAt;
        DfsPath[nLenDfsPath].bond_type = 0;
        DfsPath[nLenDfsPath].bond_pos = -1;
        nDfsPathPos[curAt] = nLenDfsPath + 1;
      }
    } else {
      nDfsPathPos[DfsPath[nLenDfsPath].at_no] = 0;
      nLenDfsPath -= 1;
    }
  }
  while (nLenDfsPath >= 0) {
    nDfsPathPos[DfsPath[nLenDfsPath].at_no] = 0;
    nLenDfsPath -= 1;
  }
  return nNumFound;
}

/** MarkTautomerGroups (no PT_xx, keto-enol or 1,5 rules: the standard flags leave them off) */
static int markTautomerGroups(Atoms& at, int numAtoms, TGroupInfo* tgi, CGroupInfo* cgi, BnStruct* pBNS, BnData* pBD) {
  int numChanges = 0, totChanges = 0, nErr = 0;
  thread_local std::vector<EndPoint> EndPoint_(MAXVAL);
  thread_local std::vector<BondPos> BondPos_(MAXVAL);
  if ((int)EndPoint_.size() < MAXVAL) EndPoint_.resize(MAXVAL);
  if ((int)BondPos_.size() < MAXVAL) BondPos_.resize(MAXVAL);
  Eif eif1 = newEif(), eif2 = newEif();
  if (!tgi || !(tgi->bTautFlags & TG_FLAG_TEST_TAUT__ATOMS)) return 0;
  if (tgi->bTautFlags & (TG_FLAG_PT_22_00 | TG_FLAG_PT_16_00 | TG_FLAG_PT_06_00 | TG_FLAG_PT_39_00
      | TG_FLAG_PT_13_00 | TG_FLAG_PT_18_00 | TG_FLAG_KETO_ENOL_TAUT | TG_FLAG_1_5_TAUT)) {
    fail("inchi-norm: non-standard tautomerism rules are not ported");
  }
  if (!tgi->t_group && !tgi->max_num_t_groups) {
    const int bTautFlags = tgi->bTautFlags, bTautFlagsDone = tgi->bTautFlagsDone, bIgnoreIsotopic = tgi->bIgnoreIsotopic;
    Tni tni = tgi->tni;
    auto tGroupNumber = tgi->tGroupNumber;
    *tgi = newTGroupInfo();
    tgi->bIgnoreIsotopic = bIgnoreIsotopic;
    tgi->bTautFlags = bTautFlags;
    tgi->bTautFlagsDone = bTautFlagsDone;
    tgi->tni = tni;
    tgi->tGroupNumber = tGroupNumber;
    tgi->max_num_t_groups = numAtoms / 2 + 1;
    tgi->t_group.emplace();
    for (int i = 0; i < tgi->max_num_t_groups + 1; i += 1) tgi->t_group->push_back(newTGroup());
  }
  if (!tgi->t_group || !tgi->max_num_t_groups) return 0;
  NEpBp n;
  for (int i = 0; i < numAtoms; i += 1) {
    if (!nGetEndpointInfo(at, i, eif1)) continue;
    for (int j = 0; j < at[i].valence; j += 1) {
      int bondType = at[i].bond_type[j] & ~BOND_MARK_ALL;
      const int centerpoint = at[i].neighbor[j];
      if (!((bondType == BOND_DOUBLE || bondType == BOND_ALTERN || bondType == BOND_ALT12NS || bondType == BOND_TAUTOM)
          && isCenterpointElem(at[centerpoint].el_number) && ALLOWED_EDGE(pBNS, i, j))) continue;
      int nNumPossibleMobile = 0;
      int nGroupNumber = numAtoms;
      int bDiffGroups = -1;
      int nNumDonor = 0, nNumAcceptor = 0;
      n.ep = 0;
      n.bp = 0;
      for (int k = 0; k < at[centerpoint].valence; k += 1) {
        const int endpoint = at[centerpoint].neighbor[k];
        bondType = at[centerpoint].bond_type[k] & ~BOND_MARK_ALL;
        int bNonTautBond = 0, bPossiblyEndpoint = 0;
        if (!ALLOWED_EDGE(pBNS, centerpoint, k)) continue;
        if (bondType == BOND_ALTERN || bondType == BOND_ALT12NS || bondType == BOND_TAUTOM) {
          // alternating
        } else if (bondType == BOND_SINGLE || bondType == BOND_DOUBLE) {
          bNonTautBond = 1;
        } else {
          continue;
        }
        if (!nGetEndpointInfo(at, endpoint, eif1)) continue;
        const int nMobile = addAtom2num(EndPoint_.at(n.ep).num, at, endpoint, 2);
        addAtom2DA(EndPoint_[n.ep].num_DA, at, endpoint, 2);
        int m;
        if (bNonTautBond) {
          m = (bondType == BOND_SINGLE && (nMobile || at[endpoint].endpoint)) ? 1 : 0;
          nNumDonor += m; bPossiblyEndpoint += m;
          m = bondType == BOND_DOUBLE ? 1 : 0;
          nNumAcceptor += m; bPossiblyEndpoint += m;
        } else {
          m = (at[endpoint].endpoint != 0 || eif1.cDonor) ? 1 : 0;
          nNumDonor += m; bPossiblyEndpoint += m;
          m = (at[endpoint].endpoint || eif1.cNeutralBondsValence > at[endpoint].valence) ? 1 : 0;
          nNumAcceptor += m; bPossiblyEndpoint += m;
        }
        if (!bPossiblyEndpoint) continue;
        EndPoint_[n.ep].nGroupNumber = at[endpoint].endpoint;
        EndPoint_[n.ep].nEquNumber = 0;
        EndPoint_[n.ep].nAtomNumber = endpoint;
        if (nGroupNumber != at[endpoint].endpoint) {
          bDiffGroups += 1;
          nGroupNumber = at[endpoint].endpoint;
        }
        BondPos_.at(n.bp).nAtomNumber = centerpoint;
        BondPos_[n.bp].neighbor_index = k;
        n.bp += 1;
        nNumPossibleMobile += (nMobile > 0 || at[endpoint].endpoint) ? 1 : 0;
        n.ep += 1;
      }
      if (n.ep > 1 && nNumPossibleMobile && nNumDonor && nNumAcceptor) {
        nErr = findAccessibleEndPoints(EndPoint_, n, BondPos_, pBNS, pBD, at, numAtoms, cgi, ALT_PATH_MODE_TAUTOM);
        if (IS_BNS_ERROR(nErr)) return nErr;
        nErr = 0;
        if (n.ep > 0) {
          if (!nGroupNumber || bDiffGroups > 0) {
            numChanges = registerEndPoints(tgi, EndPoint_, n.ep, at, numAtoms, cgi, pBNS);
            if (numChanges == -1) nErr = -1;  // CT_TAUCOUNT_ERR
            if (numChanges < 0) nErr = numChanges;
            if (nErr) return nErr;
            totChanges += numChanges > 0 ? 1 : 0;
          }
          if (n.bp > 0) {
            numChanges = setTautomericBonds(at, n.bp, BondPos_);
            totChanges += numChanges > 0 ? 1 : 0;
          }
        }
      }
    }
  }
  if (!totChanges) {
    std::vector<int> nDfsPathPos(numAtoms, 0);
    std::vector<DfsPathItem> DfsPath(MAX_ALT_PATH_LEN);
    TautRingCtx ctx;
    ctx.atom = &at; ctx.EndPoint_ = &EndPoint_; ctx.BondPos_ = &BondPos_; ctx.nMaxEP = MAXVAL; ctx.nMaxBP = MAXVAL;
    ctx.n = &n; ctx.pBNS = pBNS; ctx.pBD = pBD; ctx.numAtoms = numAtoms;
    auto registerRet = [&](int ret) -> bool {
      if (ret > 0) {
        if (n.ep) {
          numChanges = registerEndPoints(tgi, EndPoint_, n.ep, at, numAtoms, cgi, pBNS);
          if (numChanges == -1) nErr = -1;
          if (numChanges < 0) nErr = numChanges;
          if (nErr) return false;
          totChanges += numChanges > 0 ? 1 : 0;
        }
        if (n.bp) totChanges += setTautomericBonds(at, n.bp, BondPos_) > 0 ? 1 : 0;
      } else if (IS_BNS_ERROR(ret)) {
        nErr = ret;
        return false;
      }
      return true;
    };
    bool ok = true;
    // 1,5 tautomerism in 6-membered alternating rings
    for (int i1 = 0; i1 < numAtoms && ok; i1 += 1) {
      if (nGetEndpointInfo(at, i1, eif1) != 3 || at[i1].valence != 2) continue;
      if (at[i1].nNumAtInRingSystem >= 6) {
        n.ep = 0; n.bp = 0;
        const int ret = dfsFindTautInARing(ctx, i1, -1, -1, -1, 6, nDfsPathPos, DfsPath, &N::check6MembTautRing);
        ok = registerRet(ret);
      }
    }
    // 1,2 tautomerism in 5-membered rings
    for (int i1 = 0; i1 < numAtoms && ok; i1 += 1) {
      if (!(at[i1].valence == 2 && at[i1].nNumAtInRingSystem >= 5 && nGetEndpointInfo(at, i1, eif1) == 3)) continue;
      const int nMobile = at[i1].num_H + (at[i1].charge == -1 ? 1 : 0);
      for (int j = 0; j < at[i1].valence && ok; j += 1) {
        const int i2 = at[i1].neighbor[j];
        if (i2 >= i1) continue;
        if (at[i2].nRingSystem != at[i1].nRingSystem) continue;
        const int bt = at[i1].bond_type[j] & ~BOND_MARK_ALL;
        if ((bt != BOND_SINGLE && bt != BOND_TAUTOM && bt != BOND_ALT12NS && bt != BOND_ALTERN)
            || at[i2].valence != 2 || nGetEndpointInfo(at, i2, eif2) != 3) continue;
        const int nMobile2 = at[i2].num_H + (at[i2].charge == -1 ? 1 : 0);
        if (!at[i1].endpoint && !at[i2].endpoint && nMobile + nMobile2 != 1) continue;
        n.ep = 0; n.bp = 0;
        const int ret = dfsFindTautInARing(ctx, i1, j, -1, -1, 5, nDfsPathPos, DfsPath, &N::check5MembTautRing);
        ok = registerRet(ret);
      }
    }
    // 1,4 tautomerism in 7- and 5-membered rings
    for (int i1 = 0; i1 < numAtoms && ok; i1 += 1) {
      if (!(at[i1].nNumAtInRingSystem >= 5 && bIsCenterPointStrict(at, i1) && at[i1].bCutVertex
          && at[i1].valence == 3 && !at[i1].endpoint)) continue;
      for (int j = 0; j < at[i1].valence && ok; j += 1) {
        const int i2 = at[i1].neighbor[j];
        if (at[i2].nRingSystem != at[i1].nRingSystem || !bIsCenterPointStrict(at, i2) || !at[i2].bCutVertex
            || at[i2].valence != 3 || at[i2].endpoint) continue;
        const int bt = at[i1].bond_type[j] & ~BOND_MARK_ALL;
        if (bt != BOND_SINGLE && bt != BOND_TAUTOM && bt != BOND_ALT12NS && bt != BOND_ALTERN) continue;
        for (int k = 0; k < at[i1].valence && ok; k += 1) {
          const int endpoint1 = at[i1].neighbor[k];
          if (endpoint1 == i2) continue;
          const int ev1 = nGetEndpointInfo(at, endpoint1, eif1);
          if (!ev1) continue;
          if (at[endpoint1].nRingSystem == at[i1].nRingSystem) continue;
          const int nMobile1 = at[endpoint1].num_H + (at[endpoint1].charge == -1 ? 1 : 0);
          if (nMobile1 + at[endpoint1].chem_bonds_valence != ev1) continue;
          const int bt1 = at[i1].bond_type[k] & ~BOND_MARK_ALL;
          if (bt1 != BOND_SINGLE && bt1 != BOND_DOUBLE && bt1 != BOND_TAUTOM && bt1 != BOND_ALT12NS && bt1 != BOND_ALTERN) continue;
          for (int m = 0; m < at[i2].valence && ok; m += 1) {
            const int endpoint2 = at[i2].neighbor[m];
            if (endpoint2 == i1) continue;
            if (!nGetEndpointInfo(at, endpoint2, eif2)) continue;
            if (at[endpoint2].nRingSystem == at[i2].nRingSystem) continue;
            const int nMobile2 = at[endpoint2].num_H + (at[endpoint2].charge == -1 ? 1 : 0);
            const int bt2 = at[i2].bond_type[m] & ~BOND_MARK_ALL;
            if (bt2 != BOND_SINGLE && bt2 != BOND_DOUBLE && bt2 != BOND_TAUTOM && bt2 != BOND_ALT12NS && bt2 != BOND_ALTERN) continue;
            int nMobile = 0;
            if (ALLOWED_EDGE(pBNS, i1, k) && ALLOWED_EDGE(pBNS, i2, m)) {
              nMobile += ((at[endpoint1].endpoint || nMobile1) && bt1 != BOND_DOUBLE
                && (at[endpoint2].endpoint || eif2.cNeutralBondsValence > at[endpoint2].valence) && bt2 != BOND_SINGLE) ? 1 : 0;
              nMobile += ((at[endpoint2].endpoint || nMobile2) && bt2 != BOND_DOUBLE
                && (at[endpoint1].endpoint || eif1.cNeutralBondsValence > at[endpoint1].valence) && bt1 != BOND_SINGLE) ? 1 : 0;
            }
            if (!nMobile) continue;
            if (bt1 == bt2 && (bt1 == BOND_SINGLE || bt1 == BOND_DOUBLE)) continue;
            if (at[i1].nNumAtInRingSystem >= 7) {
              n.ep = 0; n.bp = 0;
              const int ret = dfsFindTautInARing(ctx, i1, j, k, m, 7, nDfsPathPos, DfsPath, &N::check7MembTautRing);
              ok = registerRet(ret);
              if (!ok) break;
            }
            if (at[i1].nNumAtInRingSystem >= 5) {
              n.ep = 0; n.bp = 0;
              const int ret = dfsFindTautInARing(ctx, i1, j, k, m, 5, nDfsPathPos, DfsPath, &N::check7MembTautRing);
              ok = registerRet(ret);
            }
          }
        }
      }
    }
  }
  return nErr < 0 ? nErr : totChanges;
}

// ===== p6-charge.js: atom charge types and (de)protonation (the /p layer); moveable positive charges (c-groups)

// CType: elname, charge, neutral_valence, neutral_bonds_valence, cChangeValence, cChargeType, num_bonds
struct CTypeRow { const char* elname; int charge, neutralValence, neutralBondsValence, cChangeValence, cChargeType, numBonds; };
static const std::array<CTypeRow, 6>& CTYPE() {
  static const std::array<CTypeRow, 6> t = {{{"N", 1, 3, 3, 1, 0, 0}, {"P", 1, 3, 3, 1, 1, 0}, {"O", 1, 2, 2, 1, 2, 2},
                                             {"S", 1, 2, 2, 1, 3, 2}, {"Se", 1, 2, 2, 1, 4, 2}, {"Te", 1, 2, 2, 1, 5, 2}}};
  return t;
}

/** detect_unusual_el_valence */
static int detectUnusualElValence(int nPeriodicNum, int charge, int radical, int bondsValence, int numH, int numBonds) {
  if (!numBonds && !numH) return 0;
  if (charge < MIN_ATOM_CHARGE || charge > MAX_ATOM_CHARGE) {
    if (bondsValence == numBonds) return 0;
    return bondsValence;
  }
  if (!getElValence(nPeriodicNum, charge, 0) && bondsValence == numBonds) return 0;
  int chemValence = bondsValence + numH;
  int radAdj = 0;
  if (radical == RADICAL_DOUBLET) radAdj = 1;
  else if (radical == RADICAL_TRIPLET || radical == RADICAL_SINGLET) radAdj = 2;
  for (int i = 0; i < MAX_NUM_VALENCES; i += 1) {
    int known = getElValence(nPeriodicNum, charge, i) - radAdj;
    if (known > 0 && known == chemValence) return 0;
  }
  return chemValence;
}

/** is_Z_atom */
static int isZAtom(int el) {
  switch (el) {
    case EL_NUMBER_C: case EL_NUMBER_N: case EL_NUMBER_P: case EL_NUMBER_AS: case EL_NUMBER_SB:
    case EL_NUMBER_S: case EL_NUMBER_SE: case EL_NUMBER_TE: case EL_NUMBER_CL: case EL_NUMBER_BR: case EL_NUMBER_I:
      return 1;
    default: return 0;
  }
}

/** IsZOX */
static int isZOX(Atoms& atom, int atX, int ord) {
  const InpAtom& atZ = atom[atom[atX].neighbor[ord]];
  int numO = 0;
  for (int i = 0; i < atZ.valence; i += 1) {
    int neigh = atZ.neighbor[i];
    if (neigh == atX) continue;
    const InpAtom& n = atom[neigh];
    if (n.valence == 1 && n.chem_bonds_valence == 2 && n.charge == 0 && n.radical == 0
        && (n.el_number == EL_NUMBER_O || n.el_number == EL_NUMBER_S || n.el_number == EL_NUMBER_SE || n.el_number == EL_NUMBER_TE)) {
      numO += 1;
    }
  }
  return numO;
}

/**
 * GetAtomChargeType; pMask keeps its old value on the paths that
 * leave the library's *pMask unwritten.
 */
static int getAtomChargeType(Atoms& atom, int atNo, std::vector<int>* nAtTypeTotals, int* pMask, int bSubtract) {
  const InpAtom& at = atom[atNo];
  const int delta = bSubtract > 0 ? -1 : 1;
  const bool bNoAdjIon = bSubtract == 0 || bSubtract == 1;
  int bUnsatNHasTerminalO = 0;
  int type = ATT_NONE;
  int mask = 0;
  int numZ = 0, numM = 0, numO = 0;
  auto isHal = [](int e) { return e == EL_NUMBER_F || e == EL_NUMBER_CL || e == EL_NUMBER_BR || e == EL_NUMBER_I; };
  auto isChalc = [](int e) { return e == EL_NUMBER_O || e == EL_NUMBER_S || e == EL_NUMBER_SE || e == EL_NUMBER_TE; };
  auto exitFunction = [&]() {
    if (mask & ATBIT_Errors) {
      type = 0;
      if (nAtTypeTotals) (*nAtTypeTotals)[ATTOT_NUM_Errors] += 1;
    }
    return type;
  };
  auto countMaskBits = [&]() {
    if (nAtTypeTotals) {
      if (mask && !(mask & ATBIT_Errors)) {
        long long bit = 1;
        for (int i = 0; i < ATTOT_ARRAY_LEN; i += 1, bit *= 2) if (bit & mask) (*nAtTypeTotals)[i] += delta;
      }
      if (at.charge) {
        (*nAtTypeTotals)[ATTOT_TOT_CHARGE] += delta * at.charge;
        (*nAtTypeTotals)[ATTOT_NUM_CHARGES] += delta;
      }
    }
    if (pMask) *pMask = mask;
    return exitFunction();
  };
  if (at.radical && at.radical != RADICAL_SINGLET) return exitFunction();
  if (isElAMetal(at.el_number)) return exitFunction();
  if (at.charge < -1 || at.charge > 1) return exitFunction();
  if (!at.valence && at.charge == 1 && !at.num_H && !at.radical && at.el_number == EL_NUMBER_H) {
    type = ATT_PROTON; mask = ATBIT_Proton; return countMaskBits();
  }
  if (!at.valence && at.charge == -1 && !at.num_H && !at.radical && isHal(at.el_number)) {
    type = ATT_HalAnion; mask = ATBIT_HalAnion; return countMaskBits();
  }
  if ((!at.valence && at.charge == 0 && at.num_H == 1 && !at.radical && isHal(at.el_number))
      || (!at.valence && at.charge == 0 && at.num_H == 2 && !at.radical && isChalc(at.el_number))) {
    type = ATT_HalAcid; mask = ATBIT_HalAcid; return countMaskBits();
  }
  if (detectUnusualElValence(at.el_number, at.charge, at.radical, at.chem_bonds_valence, at.num_H, at.valence)) return exitFunction();
  for (int i = 0; i < at.valence; i += 1) {
    const InpAtom& n = atom[at.neighbor[i]];
    if (n.charge < -1 || n.charge > 1) return exitFunction();
    if (n.charge && at.charge) {
      if (bNoAdjIon) return countMaskBits();
      type = ATT_NONE; mask = 0; return countMaskBits();
    }
    if (detectUnusualElValence(n.el_number, n.charge, n.radical, n.chem_bonds_valence, n.num_H, n.valence)) return exitFunction();
    if (isZAtom(n.el_number)) numZ += 1;
    if (isElAMetal(n.el_number)) numM += 1;
    numO += n.el_number == EL_NUMBER_O ? 1 : 0;
    if (at.el_number == EL_NUMBER_N && at.valence == 2 && !at.charge && n.valence == 1 && n.chem_bonds_valence == 2 && isChalc(n.el_number)) {
      bUnsatNHasTerminalO += 1;
    }
  }
  if (isChalc(at.el_number)) {
    if (at.charge == 1) {
      type = ATT_O_PLUS;
      mask |= at.num_H ? ATBIT_OH_Plus : ATBIT_O_Plus;
    } else if (at.valence > 1) {
      return exitFunction();
    } else if (at.valence && !(numZ || numO)) {
      if (numM == at.valence) return exitFunction();
      return countMaskBits();
    } else if (at.valence) {
      int neigh = at.neighbor[0];
      const InpAtom& N = atom[neigh];
      if (!N.charge && N.el_number == EL_NUMBER_C && N.chem_bonds_valence > N.valence) {
        type = ATT_ACIDIC_CO;
        if (at.num_H == 1) mask |= ATBIT_COH;
        else if (at.charge == -1) mask |= ATBIT_CO_Minus;
        else if (!at.num_H && !at.charge) mask |= ATBIT_CO;
        else mask |= ATBIT_Errors;
      } else if (!N.charge && isChalc(N.el_number) && N.chem_bonds_valence == N.valence) {
        type = ATT_OO;
        if (at.num_H == 1) mask |= ATBIT_OOH;
        else if (at.charge == -1) mask |= ATBIT_OO_Minus;
        else mask |= ATBIT_Errors;
      } else if (!N.charge && N.chem_bonds_valence == N.valence && N.el_number == EL_NUMBER_C && at.el_number != EL_NUMBER_O) {
        type = ATT_ACIDIC_S;
        if (at.num_H == 1) mask |= ATBIT_CSH;
        else if (at.charge == -1) mask |= ATBIT_CS_Minus;
        else mask |= ATBIT_Errors;
      } else if (N.el_number == EL_NUMBER_N && N.valence == 2 && (!N.num_H || (N.num_H == 1 && N.charge == 1))) {
        type = ATT_NO;
        if (at.num_H == 1) mask |= ATBIT_NOH;
        else if (at.charge == -1) mask |= ATBIT_NO_Minus;
        else if (N.charge == 1 || N.charge == 0) mask |= ATBIT_NO;
        else mask |= ATBIT_Errors;
      } else if (N.el_number == EL_NUMBER_N) {
        type = ATT_N_O;
        if (at.num_H == 1) mask |= ATBIT_N_OH;
        else if (at.charge == -1) mask |= ATBIT_N_O_Minus;
        else if (N.charge == 1) mask |= ATBIT_N_O;
        else mask |= ATBIT_Errors;
      } else if (N.el_number != EL_NUMBER_C && N.el_number != EL_NUMBER_O && !isElAMetal(N.el_number)
                 && N.chem_bonds_valence > N.valence) {
        if (at.chem_bonds_valence == 1 && isZOX(atom, atNo, 0)) {
          type = ATT_ZOO;
          if (at.num_H == 1) mask |= ATBIT_ZOOH;
          else if (at.charge == -1) mask |= ATBIT_ZOO_Minus;
          else mask |= ATBIT_Errors;
        } else {
          type = ATT_OTHER_ZO;
          if (at.num_H == 1) mask |= ATBIT_ZOH;
          else if (at.charge == -1) mask |= ATBIT_ZO_Minus;
          else if (at.num_H == 0) mask |= ATBIT_ZO;
          else mask |= ATBIT_Errors;
        }
      } else if (at.charge == -1 && !isElAMetal(N.el_number)) {
        type = ATT_OTHER_NEG_O;
        mask |= ATBIT_O_Minus;
      }
    } else if (at.charge == -1 && at.num_H == 1) {
      type = ATT_OH_MINUS;
      mask |= ATBIT_O_Minus;
    }
  } else if ((at.el_number == EL_NUMBER_N || at.el_number == EL_NUMBER_P)
             && at.valence >= 0 && at.valence <= 3 && at.chem_bonds_valence + at.num_H == 3 + at.charge) {
    if (at.valence && !numZ) {
      if (numM == at.valence) return exitFunction();
      return countMaskBits();
    }
    type = at.el_number == EL_NUMBER_N ? ATT_ATOM_N : ATT_ATOM_P;
    switch (at.charge) {
      case -1:
        if (at.el_number == EL_NUMBER_N) {
          mask |= ATBIT_N_Minus;
          if (at.num_H) mask |= ATBIT_NP_H;
          else if (at.valence == 1 && at.chem_bonds_valence >= 2 && (at.bond_type[0] & BOND_MARK_ALL)) type |= ATT_NP_MINUS_V23;
        }
        break;
      case 0:
        if (at.num_H) mask |= ATBIT_NP_H;
        else if (bUnsatNHasTerminalO == 1) mask |= ATBIT_ON;
        else mask |= ATBIT_NP;
        break;
      case 1:
        if (at.num_H) mask |= ATBIT_NP_Proton;
        else if (at.chem_bonds_valence > at.valence) mask |= ATBIT_NP_Plus;
        else type = 0;
        break;
      default:
        mask |= ATBIT_Errors;
        break;
    }
  }
  return countMaskBits();
}

/** mark_at_type */
static int markAtType(Atoms& atom, int numAtoms, std::vector<int>* nAtTypeTotals) {
  if (nAtTypeTotals) std::fill(nAtTypeTotals->begin(), nAtTypeTotals->begin() + ATTOT_ARRAY_LEN, 0);
  int mask = 0;
  for (int i = 0; i < numAtoms; i += 1) atom[i].at_type = getAtomChargeType(atom, i, nAtTypeTotals, &mask, 0);
  return nAtTypeTotals ? (*nAtTypeTotals)[ATTOT_NUM_CHARGES] : 0;
}

/** AddOrRemoveExplOrImplH; `at` holds the removed explicit H from at[numAtoms] on */
static int addOrRemoveExplOrImplH(int nDelta, Atoms& at, int numAtoms, int atNo, TGroupInfo* tgi) {
  if (!nDelta) return 0;
  if (nDelta > 0) {
    at[atNo].num_H += nDelta;
    tgi->tni.nNumRemovedProtons -= 1;
    return nDelta;
  }
  int nNum2Remove = -nDelta;
  int nNumRemovedExplicitH = tgi->tni.nNumRemovedExplicitH;
  const int totNumIsoH = NUM_ISO_H(at, atNo);
  int numH = at[atNo].num_H;
  std::array<int, 3> numIsoH = at[atNo].num_iso_H;
  for (int i = 0; i < nNumRemovedExplicitH;) {
    const InpAtom& atH = at[numAtoms + i];
    if (atH.neighbor[0] == atNo) {
      nNumRemovedExplicitH -= 1;
      if (nNumRemovedExplicitH > i) {
        InpAtom atI = cloneAtom(at[numAtoms + i]);
        for (int k = i; k < nNumRemovedExplicitH; k += 1) copyAtom(at[numAtoms + k], at[numAtoms + k + 1]);
        copyAtom(at[numAtoms + nNumRemovedExplicitH], atI);
      }
      if (at[atNo].sb_parity[0]) fail("inchi-norm: stereo bond parity on a deprotonated atom is not ported");
    } else {
      i += 1;
    }
  }
  for (int iso = -1; iso < NUM_H_ISOTOPES && nNum2Remove > 0; iso += 1) {
    if (iso < 0) {
      while (totNumIsoH < numH && nNum2Remove > 0) {
        numH -= 1;
        tgi->tni.nNumRemovedProtons += 1;
        nNum2Remove -= 1;
      }
    } else {
      while (numIsoH[iso] && numH && nNum2Remove > 0) {
        numH -= 1;
        numIsoH[iso] -= 1;
        tgi->tni.nNumRemovedProtonsIsotopic[iso] += 1;
        tgi->tni.nNumRemovedProtons += 1;
        nNum2Remove -= 1;
      }
    }
  }
  if (nDelta + nNum2Remove < 0) {
    at[atNo].num_H = numH;
    for (int k = 0; k < NUM_H_ISOTOPES; k += 1) at[atNo].num_iso_H[k] = numIsoH[k];
    tgi->tni.nNumRemovedExplicitH = nNumRemovedExplicitH;
  }
  return nDelta + nNum2Remove;
}

/** SimpleRemoveHplusNPO */
static int simpleRemoveHplusNPO(Atoms& at, int numAtoms, std::vector<int>* nAtTypeTotals, TGroupInfo* tgi) {
  int mask = 0;
  int numRemoved = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    if ((PR_SIMPLE_TYP & getAtomChargeType(at, i, nullptr, &mask, 0)) && (PR_SIMPLE_MSK & mask)) {
      getAtomChargeType(at, i, nAtTypeTotals, &mask, 1);
      at[i].charge = 0;
      addOrRemoveExplOrImplH(-1, at, numAtoms, i, tgi);
      numRemoved += 1;
      getAtomChargeType(at, i, nAtTypeTotals, &mask, 0);
    }
  }
  return numRemoved;
}

/** SimpleRemoveAcidicProtons (its `mask && ...` is the library's) */
static int simpleRemoveAcidicProtons(Atoms& at, int numAtoms, AATG* pAATG, int num2remove) {
  int maxJ = -1;
  std::array<int, 4> num{};
  int mask = 0;
  int type;
  for (int j = 0; ArTypMask[2 * j]; j += 1) num[maxJ = j] = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    if (!at[i].charge && at[i].num_H && (type = getAtomChargeType(at, i, nullptr, &mask, 0))) {
      for (int j = 0; j <= maxJ; j += 1) {
        if ((type & ArTypMask[2 * j]) && (mask && ArTypMask[2 * j + 1])) { num[j] += 1; break; }
      }
    }
  }
  int numTot = 0;
  for (int j = 0; j <= maxJ; j += 1) {
    if ((numTot += num[j]) >= num2remove) { maxJ = j; break; }
  }
  if (!numTot) return 0;
  int numRemoved = 0;
  for (int i = 0; i < numAtoms && numRemoved < num2remove; i += 1) {
    if (!at[i].charge && at[i].num_H && (type = getAtomChargeType(at, i, nullptr, &mask, 0))) {
      for (int j = 0; j <= maxJ; j += 1) {
        if (num[j] && (type & ArTypMask[2 * j]) && (mask && ArTypMask[2 * j + 1])) {
          getAtomChargeType(at, i, pAATG->nAtTypeTotals, &mask, 1);
          num[j] -= 1;
          at[i].charge -= 1;
          addOrRemoveExplOrImplH(-1, at, numAtoms, i, pAATG->t_group_info);
          numRemoved += 1;
          getAtomChargeType(at, i, pAATG->nAtTypeTotals, &mask, 0);
          break;
        }
      }
    }
  }
  return numRemoved;
}

/** SimpleAddAcidicProtons (its `mask && ...` is the library's) */
static int simpleAddAcidicProtons(Atoms& at, int numAtoms, AATG* pAATG, int num2add) {
  int maxJ = -1;
  std::array<int, 4> num{};
  int mask = 0;
  int type;
  for (int j = 0; AaTypMask[2 * j]; j += 1) num[maxJ = j] = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    if (at[i].charge == -1 && (type = getAtomChargeType(at, i, nullptr, &mask, 0))) {
      for (int j = 0; j <= maxJ; j += 1) {
        if ((type & AaTypMask[2 * j]) && (mask && AaTypMask[2 * j + 1])) { num[j] += 1; break; }
      }
    }
  }
  int numTot = 0;
  for (int j = 0; j <= maxJ; j += 1) {
    if ((numTot += num[j]) >= num2add) { maxJ = j; break; }
  }
  if (!numTot) return 0;
  int numAdded = 0;
  for (int i = 0; i < numAtoms && numAdded < num2add; i += 1) {
    if (at[i].charge == -1 && (type = getAtomChargeType(at, i, nullptr, &mask, 0))) {
      for (int j = 0; j <= maxJ; j += 1) {
        if (num[j] && (type & AaTypMask[2 * j]) && (mask && AaTypMask[2 * j + 1])) {
          getAtomChargeType(at, i, pAATG->nAtTypeTotals, &mask, 1);
          num[j] -= 1;
          at[i].charge += 1;
          addOrRemoveExplOrImplH(1, at, numAtoms, i, pAATG->t_group_info);
          numAdded += 1;
          getAtomChargeType(at, i, pAATG->nAtTypeTotals, &mask, 0);
          break;
        }
      }
    }
  }
  return numAdded;
}

/** CreateCGroupInBnStruct: the new vertex, or 0 */
static int createCGroupInBnStruct(Atoms& at, int numAtoms, BnStruct* pBNS, int nType, int nMask, int nCharge) {
  const int numCg = 1;
  int numEdges = pBNS->num_edges;
  const int numVertices = pBNS->num_vertices;
  int mask = 0;
  int numCPoints = 0;
  if (numVertices + numCg >= pBNS->max_vertices) return BNS_VERT_EDGE_OVFL;
  for (int c = 0; c < numAtoms; c += 1) {
    if ((nType & getAtomChargeType(at, c, nullptr, &mask, 0)) && (mask & nMask)) numCPoints += 1;
  }
  if (!numCPoints) return 0;
  clearVertex(pBNS->vert[numVertices]);
  const BnsVertex& prev = pBNS->vert[numVertices - 1];
  BnsVertex& vf = pBNS->vert[numVertices];
  vf.iedge = prev.iedge + prev.max_adj_edges;
  vf.max_adj_edges = numCPoints + BNS_ADD_EDGES;
  vf.num_adj_edges = 0;
  vf.st_edge.flow = vf.st_edge.flow0 = 0;
  vf.st_edge.cap = vf.st_edge.cap0 = 0;
  vf.type = BNS_VERT_TYPE_C_GROUP | (nCharge < 0 ? BNS_VERT_TYPE_C_NEGATIVE : 0);
  const int fictpoint = numVertices;
  for (int c = 0; c < numAtoms; c += 1) {
    const int type = getAtomChargeType(at, c, nullptr, &mask, 0);
    if (!((nType & type) && (mask & nMask))) continue;
    BnsVertex& vc = pBNS->vert[c];
    if (fictpoint >= pBNS->max_vertices || numEdges >= pBNS->max_edges
        || vf.num_adj_edges >= vf.max_adj_edges || vc.num_adj_edges >= vc.max_adj_edges) break;
    vc.type |= BNS_VERT_TYPE_C_POINT;
    if ((KNOWN_ACIDIC_TYPE & type) && nCharge < 0) vc.type |= pBNS->type_TACN;
    BnsEdge& edge = pBNS->edge[numEdges];
    edge.cap = 1;
    edge.flow = 0;
    edge.pass = 0;
    edge.forbidden &= pBNS->edge_forbidden_mask;
    if ((nCharge == 1 && at[c].charge != 1) || (nCharge == -1 && at[c].charge == -1)) {
      edge.flow += 1;
      vf.st_edge.flow += 1;
      vf.st_edge.cap += 1;
      vc.st_edge.flow += 1;
      vc.st_edge.cap += 1;
    }
    for (int k = 0; k < vc.num_adj_edges; k += 1) {
      const int iedge = IE(pBNS, c, k);
      int nNewCap = vc.st_edge.cap;
      const int centerpoint = pBNS->edge[iedge].neighbor12 ^ c;
      if (!pBNS->edge[iedge].cap && centerpoint < pBNS->num_atoms && pBNS->vert[centerpoint].st_edge.cap >= 1) {
        nNewCap = std::min(pBNS->vert[centerpoint].st_edge.cap, nNewCap);
        nNewCap = std::min(nNewCap, MAX_BOND_EDGE_CAP);
        pBNS->edge[iedge].cap = nNewCap;
      }
    }
    edge.neighbor1 = c;
    edge.neighbor12 = c ^ fictpoint;
    setIE(pBNS, c, vc.num_adj_edges, numEdges);
    setIE(pBNS, fictpoint, vf.num_adj_edges, numEdges);
    numEdges += 1;
    edge.neigh_ord[0] = vc.num_adj_edges++;
    edge.neigh_ord[1] = vf.num_adj_edges++;
    edge.cap0 = edge.cap;
    edge.flow0 = edge.flow;
  }
  const int ret = pBNS->num_vertices;
  pBNS->num_edges = numEdges;
  pBNS->num_vertices += numCg;
  pBNS->num_c_groups += numCg;
  return ret;
}

/** CreateTGroupInBnStruct: the new vertex, or 0 */
static int createTGroupInBnStruct(Atoms& at, int numAtoms, BnStruct* pBNS, int nType, int nMask) {
  const int numTg = 1;
  int numEdges = pBNS->num_edges;
  const int numVertices = pBNS->num_vertices;
  int mask = 0;
  int numEndpoints = 0;
  if (numVertices + numTg >= pBNS->max_vertices) return BNS_VERT_EDGE_OVFL;
  for (int e = 0; e < numAtoms; e += 1) {
    if ((nType & getAtomChargeType(at, e, nullptr, &mask, 0)) && (mask & nMask)) numEndpoints += 1;
  }
  if (!numEndpoints) return 0;
  clearVertex(pBNS->vert[numVertices]);
  const BnsVertex& prev = pBNS->vert[numVertices - 1];
  BnsVertex& vf = pBNS->vert[numVertices];
  vf.iedge = prev.iedge + prev.max_adj_edges;
  vf.max_adj_edges = numEndpoints + BNS_ADD_EDGES + BNS_ADD_SUPER_TGROUP;
  vf.num_adj_edges = 0;
  vf.st_edge.flow = vf.st_edge.flow0 = 0;
  vf.st_edge.cap = vf.st_edge.cap0 = 0;
  vf.type |= BNS_VERT_TYPE_TGROUP;
  const int fictpoint = numVertices;
  for (int endpoint = 0; endpoint < numAtoms; endpoint += 1) {
    if (!((nType & getAtomChargeType(at, endpoint, nullptr, &mask, 0)) && (mask & nMask))) continue;
    BnsVertex& ve = pBNS->vert[endpoint];
    if (fictpoint >= pBNS->max_vertices || numEdges >= pBNS->max_edges
        || vf.num_adj_edges >= vf.max_adj_edges || ve.num_adj_edges >= ve.max_adj_edges) break;
    const int neutralValence = at[endpoint].chem_bonds_valence + at[endpoint].num_H - at[endpoint].charge;
    if (neutralValence != 2 && neutralValence != 3) break;
    int edgeFlow = at[endpoint].num_H;
    const int numBonds = at[endpoint].valence;
    int edgeCap = neutralValence - numBonds;
    if (neutralValence == 3 && numBonds > 1) edgeCap += 1;
    edgeFlow = std::min(edgeFlow, edgeCap);
    ve.type |= BNS_VERT_TYPE_ENDPOINT;
    BnsEdge& edge = pBNS->edge[numEdges];
    edge.cap = edgeCap;
    edge.flow = edgeFlow;
    edge.pass = 0;
    edge.forbidden &= pBNS->edge_forbidden_mask;
    vf.st_edge.flow += edge.flow;
    vf.st_edge.cap += edge.flow;
    ve.st_edge.flow += edge.flow;
    ve.st_edge.cap += edge.flow;
    for (int k = 0; k < ve.num_adj_edges; k += 1) {
      const int iedge = IE(pBNS, endpoint, k);
      int nNewCap = ve.st_edge.cap;
      if (!pBNS->edge[iedge].cap) {
        const int centerpoint = pBNS->edge[iedge].neighbor12 ^ endpoint;
        if (centerpoint < pBNS->num_atoms && pBNS->vert[centerpoint].st_edge.cap >= 1) {
          nNewCap = std::min(pBNS->vert[centerpoint].st_edge.cap, nNewCap);
          nNewCap = std::min(nNewCap, MAX_BOND_EDGE_CAP);
          pBNS->edge[iedge].cap = nNewCap;
        }
      }
    }
    edge.neighbor1 = endpoint;
    edge.neighbor12 = endpoint ^ fictpoint;
    setIE(pBNS, endpoint, ve.num_adj_edges, numEdges);
    setIE(pBNS, fictpoint, vf.num_adj_edges, numEdges);
    numEdges += 1;
    edge.neigh_ord[0] = ve.num_adj_edges++;
    edge.neigh_ord[1] = vf.num_adj_edges++;
    edge.cap0 = edge.cap;
    edge.flow0 = edge.flow;
  }
  const int ret = pBNS->num_vertices;
  pBNS->num_edges = numEdges;
  pBNS->num_vertices += numTg;
  pBNS->num_t_groups += numTg;
  return ret;
}

/** RemoveLastGroupFromBnStruct (its at->endpoint is at[0], as in the library) */
static int removeLastGroupFromBnStruct(Atoms& at, int numAtoms, int tg, BnStruct* pBNS) {
  int numEdges = pBNS->num_edges;
  int numVertices = pBNS->num_vertices;
  if (pBNS->num_added_atoms + pBNS->num_c_groups + pBNS->num_t_groups + numAtoms >= pBNS->max_vertices) return BNS_VERT_EDGE_OVFL;
  if (tg + 1 != numVertices) return BNS_VERT_EDGE_OVFL;
  BnsVertex& vf = pBNS->vert[tg];
  int isT = 0, isC = 0;
  if (vf.type & BNS_VERT_TYPE_TGROUP) isT = 1;
  if (vf.type & BNS_VERT_TYPE_C_GROUP) { isC = 1; if (vf.type & BNS_VERT_TYPE_C_NEGATIVE) isC = 2; }
  for (int k = vf.num_adj_edges - 1; k >= 0; k -= 1) {
    const int iedge = IE(pBNS, tg, k);
    if (iedge + 1 != numEdges) return BNS_VERT_EDGE_OVFL;
    BnsEdge& edge = pBNS->edge[iedge];
    const int endpoint = edge.neighbor12 ^ tg;
    BnsVertex& ve = pBNS->vert[endpoint];
    ve.st_edge.cap0 = ve.st_edge.cap -= edge.flow;
    ve.st_edge.flow0 = ve.st_edge.flow -= edge.flow;
    if (pBNS->type_TACN && (ve.type & pBNS->type_TACN) == pBNS->type_TACN) ve.type ^= pBNS->type_TACN;
    if (isT) ve.type ^= vf.type & BNS_VERT_TYPE_ENDPOINT;
    if (isC) ve.type ^= vf.type & BNS_VERT_TYPE_C_POINT;
    if (edge.neigh_ord[0] + 1 != ve.num_adj_edges) return BNS_VERT_EDGE_OVFL;
    ve.num_adj_edges -= 1;
    clearEdgeObj(edge);
    numEdges -= 1;
    if (isT == 1 && endpoint < numAtoms) at[0].endpoint = 0;
    if (isC == 1 && endpoint < numAtoms) at[0].c_point = 0;
  }
  clearVertex(vf);
  numVertices -= 1;
  pBNS->num_edges = numEdges;
  pBNS->num_vertices = numVertices;
  if (isT) pBNS->num_t_groups -= 1;
  if (isC) pBNS->num_c_groups -= 1;
  return 0;
}

/** SetInitCapFlowToCurrent */
static int setInitCapFlowToCurrent(BnStruct* pBNS) {
  for (int i = 0; i < pBNS->num_vertices; i += 1) {
    pBNS->vert[i].st_edge.flow0 = pBNS->vert[i].st_edge.flow;
    pBNS->vert[i].st_edge.cap0 = pBNS->vert[i].st_edge.cap;
    for (int j = 0; j < pBNS->vert[i].num_adj_edges; j += 1) {
      BnsEdge& e = pBNS->edge[IE(pBNS, i, j)];
      e.cap0 = e.cap;
      e.flow0 = e.flow;
    }
  }
  return 0;
}

/** SubtractOrChangeAtHChargeBNS */
static int subtractOrChangeAtHChargeBNS(BnStruct* pBNS, Atoms& at, int numAtoms, std::vector<int>* nAtTypeTotals,
                                        std::vector<int>* mark, TGroupInfo* tgi, int bSubtract) {
  int ret = 0, err = 0;
  int mask = 0;
  for (int pass = pBNS->num_altp - 1; pass >= 0; pass -= 1) {
    AltPath& ap = *(pBNS->alt_path = &pBNS->altp[pass]);
    int v1 = ap.start;
    const int n = ap.pathLen;
    int delta = ap.delta;
    const int vLast = ap.end;
    int v0 = NO_VERTEX, v2 = NO_VERTEX;
    for (int i = 0; i < n; i += 1, delta = -delta, v0 = v1, v1 = v2) {
      const BnsEdge& edge = pBNS->edge[IE(pBNS, v1, ap.ineigh[i][0])];
      v2 = edge.neighbor12 ^ v1;
      if (v1 < numAtoms && (v0 >= numAtoms || v2 >= numAtoms)) {
        int nDeltaH = 0, nDeltaCharge = 0;
        if (v0 >= numAtoms) {
          if (pBNS->vert[v0].type & BNS_VERT_TYPE_TGROUP) nDeltaH -= delta;
          else if (pBNS->vert[v0].type & BNS_VERT_TYPE_C_GROUP) nDeltaCharge += delta;
        }
        if (v2 >= numAtoms) {
          if (pBNS->vert[v2].type & BNS_VERT_TYPE_TGROUP) nDeltaH += delta;
          else if (pBNS->vert[v2].type & BNS_VERT_TYPE_C_GROUP) nDeltaCharge -= delta;
        }
        if (nDeltaH || nDeltaCharge) {
          if (bSubtract) {
            if (!(*mark)[v1]) {
              getAtomChargeType(at, v1, nAtTypeTotals, &mask, 2);
              ret += 1;
              (*mark)[v1] += 1;
            }
          } else {
            at[v1].charge += nDeltaCharge;
            if (nDeltaH) addOrRemoveExplOrImplH(nDeltaH, at, numAtoms, v1, tgi);
            ret += 1;
          }
        }
      }
    }
    if (v2 != vLast) err = BNS_PROGRAM_ERR;
  }
  return err ? err : ret;
}

/** EliminatePlusMinusChargeAmbiguity */
static int eliminatePlusMinusChargeAmbiguity(BnStruct* pBNS, int numAtoms) {
  int ret = 0, err = 0;
  for (int pass = pBNS->num_altp - 1; pass >= 0; pass -= 1) {
    AltPath& ap = *(pBNS->alt_path = &pBNS->altp[pass]);
    int v1 = ap.start;
    const int n = ap.pathLen;
    int delta = ap.delta;
    const int vLast = ap.end;
    int v0 = NO_VERTEX, v2 = NO_VERTEX;
    for (int i = 0; i < n; i += 1, delta = -delta, v0 = v1, v1 = v2) {
      const BnsEdge& edge = pBNS->edge[IE(pBNS, v1, ap.ineigh[i][0])];
      v2 = edge.neighbor12 ^ v1;
      if (v1 < numAtoms && ((v0 >= numAtoms && (pBNS->vert[v0].type & BNS_VERT_TYPE_C_GROUP))
                            || (v2 >= numAtoms && (pBNS->vert[v2].type & BNS_VERT_TYPE_C_GROUP)))) {
        int cgPos = 0, cgNeg = 0, neighPos = -1, neighNeg = -1, nFound = 0;
        for (int k = pBNS->vert[v1].num_adj_edges - 1; k >= 0 && (neighPos < 0 || neighNeg < 0); k -= 1) {
          const BnsEdge& ne = pBNS->edge[IE(pBNS, v1, k)];
          const int v = ne.neighbor12 ^ v1;
          if (pBNS->vert[v].type & BNS_VERT_TYPE_C_GROUP) {
            if (pBNS->vert[v].type & BNS_VERT_TYPE_C_NEGATIVE) { cgNeg = v; neighNeg = k; nFound += 1; }
            else { cgPos = v; neighPos = k; nFound += 1; }
          }
        }
        if (nFound == 2 && neighPos >= 0 && neighNeg >= 0) {
          BnsEdge& edgePos = pBNS->edge[IE(pBNS, v1, neighPos)];
          BnsEdge& edgeNeg = pBNS->edge[IE(pBNS, v1, neighNeg)];
          if (edgePos.flow < edgeNeg.flow) {
            const int dflow = edgeNeg.flow - edgePos.flow;
            edgePos.flow += dflow;
            pBNS->vert[cgPos].st_edge.cap += dflow;
            pBNS->vert[cgPos].st_edge.flow += dflow;
            edgeNeg.flow -= dflow;
            pBNS->vert[cgNeg].st_edge.cap -= dflow;
            pBNS->vert[cgNeg].st_edge.flow -= dflow;
            ret += 1;
          }
        }
      }
    }
    if (v2 != vLast) err = BNS_PROGRAM_ERR;
  }
  return err ? err : ret;
}

/** AddChangedAtHChargeBNS */
static int addChangedAtHChargeBNS(Atoms& at, int numAtoms, std::vector<int>* nAtTypeTotals, std::vector<int>* mark) {
  int mask = 0;
  int num = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    if ((*mark)[i]) {
      (*mark)[i] = 0;
      at[i].at_type = getAtomChargeType(at, i, nAtTypeTotals, &mask, -2);
      num += 1;
    }
  }
  return num;
}

/** HardRemoveHplusNP */
static int hardRemoveHplusNP(Atoms& at, int numAtoms, int bCancelChargesAlways, int& canceled, AATG* pAATG,
                             BnStruct* pBNS, BnData* pBD) {
  std::vector<int>& T = *pAATG->nAtTypeTotals;
  int ret = 0;
  int nNumRemovedProtons = 0, nNumNeutralized = 0;
  const int nPosCharges = (T[ATTOT_NUM_CHARGES] + T[ATTOT_TOT_CHARGE]) / 2;
  const int nNegCharges = (T[ATTOT_NUM_CHARGES] - T[ATTOT_TOT_CHARGE]) / 2;
  pBNS->type_CN = BNS_VERT_TYPE_C_GROUP | BNS_VERT_TYPE_C_NEGATIVE;
  pBNS->type_T = BNS_VERT_TYPE_TGROUP;
  pBNS->type_TACN = BNS_VERT_TYPE_ACID;
  const int cgPlus = createCGroupInBnStruct(at, numAtoms, pBNS, PR_HARD_TYP_POS, PR_HARD_MSK_POS, 1);
  const int cgMinus = createCGroupInBnStruct(at, numAtoms, pBNS, PR_HARD_TYP_NEG, PR_HARD_MSK_NEG, -1);
  const int tgH = createTGroupInBnStruct(at, numAtoms, pBNS, PR_HARD_TYP_H, PR_HARD_MSK_H);
  if (tgH >= numAtoms && cgPlus >= numAtoms) {
    do {
      const int nPrevNumCharges = T[ATTOT_NUM_CHARGES];
      const int nPrevRemovedProtons = pAATG->t_group_info->tni.nNumRemovedProtons;
      ret = bExistsAltPath(pBNS, pBD, pAATG, at, numAtoms, tgH, cgPlus, ALT_PATH_MODE_REM_PROTON);
      if (IS_BNS_ERROR(ret)) return ret;
      if (pAATG->t_group_info->tni.nNumRemovedProtons != nPrevRemovedProtons + (ret & 1)) return BNS_RADICAL_ERR;
      if (ret & 1) {
        nNumRemovedProtons += 1;
        if (nPrevNumCharges > T[ATTOT_NUM_CHARGES] + 1) {
          nNumNeutralized += (nPrevNumCharges - (T[ATTOT_NUM_CHARGES] - 1)) / 2;
        }
      }
    } while (ret & 1);
    if ((nNumRemovedProtons || bCancelChargesAlways) && cgMinus >= numAtoms && cgPlus >= numAtoms
        && T[ATTOT_NUM_CHARGES] > std::abs(T[ATTOT_TOT_CHARGE])) {
      do {
        const int nPrevNumCharges = T[ATTOT_NUM_CHARGES];
        const int nPrevRemovedProtons = pAATG->t_group_info->tni.nNumRemovedProtons;
        ret = bExistsAltPath(pBNS, pBD, pAATG, at, numAtoms, cgMinus, cgPlus, ALT_PATH_MODE_REM_PROTON);
        if (IS_BNS_ERROR(ret)) return ret;
        if (pAATG->t_group_info->tni.nNumRemovedProtons != nPrevRemovedProtons) return BNS_RADICAL_ERR;
        if (ret & 1) {
          if (nPrevNumCharges > T[ATTOT_NUM_CHARGES]) nNumNeutralized += (nPrevNumCharges - T[ATTOT_NUM_CHARGES]) / 2;
        }
      } while (ret & 1);
    }
  }
  ret = 0;
  int ret2;
  if (tgH >= numAtoms) { ret2 = removeLastGroupFromBnStruct(at, numAtoms, tgH, pBNS); if (!ret && ret2) ret = ret2; }
  if (cgMinus >= numAtoms) { ret2 = removeLastGroupFromBnStruct(at, numAtoms, cgMinus, pBNS); if (!ret && ret2) ret = ret2; }
  if (cgPlus >= numAtoms) { ret2 = removeLastGroupFromBnStruct(at, numAtoms, cgPlus, pBNS); if (!ret && ret2) ret = ret2; }
  pBNS->type_CN = 0;
  pBNS->type_T = 0;
  pBNS->type_TACN = 0;
  if (ret) return ret;
  const int nPosCharges2 = (T[ATTOT_NUM_CHARGES] + T[ATTOT_TOT_CHARGE]) / 2;
  const int nNegCharges2 = (T[ATTOT_NUM_CHARGES] - T[ATTOT_TOT_CHARGE]) / 2;
  if ((nPosCharges - nNegCharges) - (nPosCharges2 - nNegCharges2) != nNumRemovedProtons) return BNS_PROGRAM_ERR;
  canceled = 2 * nNumNeutralized;
  return nNumRemovedProtons;
}

/** HardAddAcidicProtons / HardRemoveAcidicProtons share one shape */
static int hardMoveAcidic(Atoms& at, int numAtoms, AATG* pAATG, int numLimit, int& canceled, BnStruct* pBNS, BnData* pBD,
                          bool add) {
  std::vector<int>& T = *pAATG->nAtTypeTotals;
  int ret = 0;
  int nNumMoved = 0, nNumNeutralized = 0;
  const int nPosCharges = (T[ATTOT_NUM_CHARGES] + T[ATTOT_TOT_CHARGE]) / 2;
  const int nNegCharges = (T[ATTOT_NUM_CHARGES] - T[ATTOT_TOT_CHARGE]) / 2;
  auto set = [&]() {
    pBNS->type_CN = BNS_VERT_TYPE_C_GROUP | BNS_VERT_TYPE_C_NEGATIVE;
    pBNS->type_T = BNS_VERT_TYPE_TGROUP;
    pBNS->type_TACN = BNS_VERT_TYPE_ACID;
  };
  set();
  int cgPlus, cgMinusA, cgMinusB = 0, tgA = 0, tgB = 0;
  int v1, v2;
  if (add) {
    cgPlus = createCGroupInBnStruct(at, numAtoms, pBNS, AA_HARD_TYP_POS, AA_HARD_MSK_POS, 1);
    cgMinusA = createCGroupInBnStruct(at, numAtoms, pBNS, AA_HARD_TYP_CO, AA_HARD_MSK_CO, -1);
    cgMinusB = createCGroupInBnStruct(at, numAtoms, pBNS, AA_HARD_TYP_NEG, AA_HARD_MSK_NEG, -1);
    set();
    tgA = createTGroupInBnStruct(at, numAtoms, pBNS, AA_HARD_TYP_H, AA_HARD_MSK_H);
    v1 = cgMinusB; v2 = cgMinusA;  // cg_Minus_Other, cg_Minus_CO
  } else {
    cgPlus = createCGroupInBnStruct(at, numAtoms, pBNS, AR_HARD_TYP_POS, AR_HARD_MSK_POS, 1);
    cgMinusA = createCGroupInBnStruct(at, numAtoms, pBNS, AR_HARD_TYP_NEG, AR_HARD_MSK_NEG, -1);
    set();
    tgA = createTGroupInBnStruct(at, numAtoms, pBNS, AR_HARD_TYP_HN, AR_HARD_MSK_HN);
    tgB = createTGroupInBnStruct(at, numAtoms, pBNS, AR_HARD_TYP_HA, AR_HARD_MSK_HA);
    v1 = tgA; v2 = tgB;  // tg_H_Other, tg_H_Acid
  }
  if (v1 >= numAtoms && v2 >= numAtoms) {
    do {
      const int nPrevNumCharges = T[ATTOT_NUM_CHARGES];
      ret = bExistsAltPath(pBNS, pBD, pAATG, at, numAtoms, v1, v2, ALT_PATH_MODE_REM_PROTON);
      if (IS_BNS_ERROR(ret)) return ret;
      if (ret & 1) {
        nNumMoved += 1;
        if (nPrevNumCharges > T[ATTOT_NUM_CHARGES] + 1) nNumNeutralized += (nPrevNumCharges - (T[ATTOT_NUM_CHARGES] - 1)) / 2;
      }
    } while ((ret & 1) && nNumMoved < numLimit);
    const int cgMinusNeg = add ? cgMinusB : cgMinusA;
    if (nNumMoved && cgMinusNeg >= numAtoms && cgPlus >= numAtoms && T[ATTOT_NUM_CHARGES] > std::abs(T[ATTOT_TOT_CHARGE])) {
      do {
        const int nPrevNumCharges = T[ATTOT_NUM_CHARGES];
        ret = bExistsAltPath(pBNS, pBD, pAATG, at, numAtoms, cgMinusNeg, cgPlus, ALT_PATH_MODE_REM_PROTON);
        if (IS_BNS_ERROR(ret)) return ret;
        if (ret & 1) {
          if (nPrevNumCharges > T[ATTOT_NUM_CHARGES]) nNumNeutralized += (nPrevNumCharges - T[ATTOT_NUM_CHARGES]) / 2;
        }
      } while (ret & 1);
    }
  }
  ret = 0;
  int ret2;
  const std::array<int, 4> order = add ? std::array<int, 4>{tgA, cgMinusB, cgMinusA, cgPlus}
                                       : std::array<int, 4>{tgB, tgA, cgMinusA, cgPlus};
  for (int g : order) {
    if (g >= numAtoms) { ret2 = removeLastGroupFromBnStruct(at, numAtoms, g, pBNS); if (!ret && ret2) ret = ret2; }
  }
  pBNS->type_CN = 0;
  pBNS->type_T = 0;
  pBNS->type_TACN = 0;
  if (ret) return ret;
  const int nPosCharges2 = (T[ATTOT_NUM_CHARGES] + T[ATTOT_TOT_CHARGE]) / 2;
  const int nNegCharges2 = (T[ATTOT_NUM_CHARGES] - T[ATTOT_TOT_CHARGE]) / 2;
  if ((nPosCharges - nNegCharges) - (nPosCharges2 - nNegCharges2) != 0) return BNS_PROGRAM_ERR;
  canceled = 2 * nNumNeutralized;
  return nNumMoved;
}

/** RemoveNPProtonsAndAcidCharges */
static int removeNPProtonsAndAcidCharges(Atoms& at, int numAtoms, AATG* pAATG, BnStruct* pBNS, BnData* pBD) {
  TGroupInfo* tgi = pAATG->t_group_info;
  std::vector<int>& T = *pAATG->nAtTypeTotals;
  int canceled = 0;
  int ret = 0;
  int num;
  const bool bAllowHardRemove = (tgi->bTautFlags & TG_FLAG_TEST_TAUT__SALTS) && (tgi->bTautFlags & TG_FLAG_TEST_TAUT2_SALTS)
    && (tgi->bTautFlags & TG_FLAG_MOVE_POS_CHARGES) && (tgi->bTautFlags & TG_FLAG_HARD_ADD_REM_PROTONS);
  if (!pAATG->nMarkedAtom) {
    pAATG->markedStore.assign(numAtoms, 0);
    pAATG->nMarkedAtom = &pAATG->markedStore;
    pAATG->nAllocLen = numAtoms;
    pAATG->nNumFound = 0;
  }
  if ((num = T[ATTOT_NUM_NP_Proton] + T[ATTOT_NUM_OH_Plus])) {
    ret = simpleRemoveHplusNPO(at, numAtoms, &T, tgi);
    if (ret != num) return BNS_PROGRAM_ERR;
    tgi->tni.bNormalizationFlags |= ret > 0 ? FLAG_PROTON_NPO_SIMPLE_REMOVED : 0;
  }
  if ((num = T[ATTOT_NUM_NP_Plus]) && bAllowHardRemove) {
    ret = hardRemoveHplusNP(at, numAtoms, 1, canceled, pAATG, pBNS, pBD);
    if (IS_BNS_ERROR(ret)) return ret;
    tgi->tni.bNormalizationFlags |= ret > 0 ? FLAG_PROTON_NP_HARD_REMOVED : 0;
  }
  if (T[ATTOT_TOT_CHARGE] > 0) {
    ret = simpleRemoveAcidicProtons(at, numAtoms, pAATG, T[ATTOT_TOT_CHARGE]);
    if (IS_BNS_ERROR(ret)) return ret;
    tgi->tni.bNormalizationFlags |= ret > 0 ? FLAG_PROTON_AC_SIMPLE_REMOVED : 0;
    if (T[ATTOT_TOT_CHARGE] > 0 && bAllowHardRemove) {
      ret = hardMoveAcidic(at, numAtoms, pAATG, T[ATTOT_TOT_CHARGE], canceled, pBNS, pBD, false);
      if (IS_BNS_ERROR(ret)) return ret;
      if (ret > 0) {
        const int ret2 = simpleRemoveAcidicProtons(at, numAtoms, pAATG, ret);
        if (ret2 != ret) return BNS_PROGRAM_ERR;
        tgi->tni.bNormalizationFlags |= FLAG_PROTON_AC_HARD_REMOVED;
      }
    }
  } else if (T[ATTOT_TOT_CHARGE] < 0) {
    ret = simpleAddAcidicProtons(at, numAtoms, pAATG, -T[ATTOT_TOT_CHARGE]);
    if (IS_BNS_ERROR(ret)) return ret;
    tgi->tni.bNormalizationFlags |= ret > 0 ? FLAG_PROTON_AC_SIMPLE_ADDED : 0;
    if (T[ATTOT_TOT_CHARGE] < 0 && bAllowHardRemove) {
      ret = hardMoveAcidic(at, numAtoms, pAATG, -T[ATTOT_TOT_CHARGE], canceled, pBNS, pBD, true);
      if (IS_BNS_ERROR(ret)) return ret;
      if (ret > 0) {
        const int ret2 = simpleAddAcidicProtons(at, numAtoms, pAATG, ret);
        if (ret2 != ret) return BNS_PROGRAM_ERR;
        tgi->tni.bNormalizationFlags |= FLAG_PROTON_AC_HARD_ADDED;
      }
    }
  }
  tgi->tni.bNormalizationFlags |= canceled ? FLAG_PROTON_CHARGE_CANCEL : 0;
  return ret;
}

// ------------------------------------------------------------ c-groups

/** bCanBeACPoint */
static int bCanBeACPoint(const InpAtom& at, int cCharge, int cChangeValence, int neutralBondsValence, int neutralValence,
                         int nEndpointValence, int& sub) {
  const int bNegCharge = at.charge == -1 ? 1 : 0;
  if (at.charge == cCharge && at.valence == at.chem_bonds_valence && at.num_H) {
    const int nChangeValence = at.charge * cChangeValence;
    const int nBondsValence = at.chem_bonds_valence + at.num_H;
    if (nBondsValence == neutralBondsValence + nChangeValence && nEndpointValence) sub = C_SUBTYPE_CHARGED_p_DONOR;
    return 0;
  }
  if (at.charge == cCharge && at.valence < at.chem_bonds_valence) {
    const int nChangeValence = at.charge * cChangeValence;
    const int nBondsValence = at.chem_bonds_valence + at.num_H;
    const int nNumBonds = at.valence + at.num_H;
    if (nBondsValence == neutralBondsValence + nChangeValence) {
      if (nNumBonds == neutralValence) {
        sub = (at.valence == neutralValence || !nEndpointValence) ? C_SUBTYPE_CHARGED_NON_TAUT : C_SUBTYPE_CHARGED_H_DONOR;
        return 1;
      }
      if (nNumBonds == neutralValence - 1) {
        sub = nEndpointValence ? (at.num_H ? C_SUBTYPE_CHARGED_H_ACCEPT_p_DONOR : C_SUBTYPE_CHARGED_H_ACCEPT) : C_SUBTYPE_CHARGED_NON_TAUT;
        return 1;
      }
    }
  } else if (at.charge == 0 || bNegCharge) {
    const int nBondsValence = at.chem_bonds_valence + at.num_H + bNegCharge;
    const int nNumBonds = at.valence + at.num_H + bNegCharge;
    if (nBondsValence == neutralBondsValence) {
      if (nNumBonds == neutralValence) {
        if (at.valence == neutralValence || !nEndpointValence) sub = C_SUBTYPE_NEUTRAL_NON_TAUT;
        else if (at.valence < neutralValence) sub = at.num_H ? C_SUBTYPE_NEUTRAL_H_DONOR : C_SUBTYPE_NEUTRAL_H_ACCEPT;
        else return 0;
        return 1;
      }
      if (nNumBonds == neutralValence - 1) {
        sub = nEndpointValence ? C_SUBTYPE_NEUTRAL_H_ACCEPT_p_ACCEPT : C_SUBTYPE_NEUTRAL_NON_TAUT;
        return 1;
      }
    }
  }
  return 0;
}

/** GetChargeType */
static int getChargeType(Atoms& atom, int iat, int& sub) {
  const InpAtom& at = atom[iat];
  sub = 0;
  if (std::abs(at.charge) == 1) {
    for (int i = 0; i < at.valence; i += 1) {
      const InpAtom& n = atom[at.neighbor[i]];
      if (std::abs(n.charge + at.charge) < std::abs(n.charge - at.charge) && !n.endpoint) return -1;
    }
  } else if (at.charge) {
    return -1;
  }
  for (const CTypeRow& ct : CTYPE()) {
    if (at.elname == ct.elname && (!ct.numBonds || (ct.numBonds == at.valence && at.nNumAtInRingSystem >= 5))) {
      const int nEndpointValence = getEndpointValence(at.el_number);
      if (bCanBeACPoint(at, ct.charge, ct.cChangeValence, ct.neutralBondsValence, ct.neutralValence, nEndpointValence, sub)) return ct.cChargeType;
    }
  }
  return -1;
}

/** RegisterCPoints */
static int registerCPoints(CGroupInfo* cgi, TGroupInfo* tgi, int point1, int point2, int ctype, Atoms& at, int numAtoms) {
  (void)tgi;
  std::vector<CGroup>& cGroup = *cgi->c_group;
  int numC = cgi->num_c_groups;
  if (at[point1].c_point == at[point2].c_point) {
    if (at[point1].c_point) return 0;
    if (numC < cgi->max_num_c_groups) {
      CGroup& g = cGroup[numC];
      g.num[0] = g.num[1] = 0; g.num_CPoints = 0; g.nGroupNumber = 0; g.cGroupType = 0;
      g.num[0] = (at[point1].charge == 1 ? 1 : 0) + (at[point2].charge == 1 ? 1 : 0);
      g.num_CPoints += 2;
      g.cGroupType = ctype;
      int nGroupNumber = 0;
      for (int i = 0; i < numC; i += 1) if (nGroupNumber < cGroup[i].nGroupNumber) nGroupNumber = cGroup[i].nGroupNumber;
      nGroupNumber += 1;
      g.nGroupNumber = at[point1].c_point = at[point2].c_point = nGroupNumber;
      cgi->num_c_groups = numC + 1;
      if (at[point1].num_H) g.num[1] += 1;
      else if (at[point2].num_H) g.num[1] += 1;
      return 1;
    }
    return BNS_CPOINT_ERR;
  }
  if (at[point1].c_point > at[point2].c_point) { const int t = point1; point1 = point2; point2 = t; }
  if (!at[point1].c_point) {
    const int nGroupNumber = at[point2].c_point;
    for (int i = 0; i < numC; i += 1) {
      if (nGroupNumber == cGroup[i].nGroupNumber) {
        at[point1].c_point = at[point2].c_point;
        cGroup[i].num_CPoints += 1;
        cGroup[i].num[0] += at[point1].charge == 1 ? 1 : 0;
        return 1;
      }
    }
    return BNS_CPOINT_ERR;
  }
  const int nNewGroupNumber = at[point1].c_point;
  const int nGroupNumber = at[point2].c_point;
  int i1 = -1, i2 = -1;
  for (int i = 0; i < numC && (i1 < 0 || i2 < 0); i += 1) {
    if (nNewGroupNumber == cGroup[i].nGroupNumber) { i1 = i; continue; }
    if (nGroupNumber == cGroup[i].nGroupNumber) { i2 = i; continue; }
  }
  if (i1 < 0 || i2 < 0) return BNS_CPOINT_ERR;
  cGroup[i1].num[0] += cGroup[i2].num[0];
  cGroup[i1].num_CPoints += cGroup[i2].num_CPoints;
  numC -= 1;
  for (int m = i2; m < numC; m += 1) copyCGroup(cGroup[m], cGroup[m + 1]);
  cgi->num_c_groups = numC;
  for (int i = 0; i < numC; i += 1) if (cGroup[i].nGroupNumber > nGroupNumber) cGroup[i].nGroupNumber -= 1;
  for (int i = 0; i < numAtoms; i += 1) {
    if (at[i].c_point > nGroupNumber) at[i].c_point -= 1;
    else if (at[i].c_point == nGroupNumber) at[i].c_point = nNewGroupNumber;
  }
  return 1;
}
static CGroup newCGroup() { return CGroup{}; }
static void copyCGroup(CGroup& d, const CGroup& s) {
  d.num[0] = s.num[0]; d.num[1] = s.num[1]; d.num_CPoints = s.num_CPoints; d.nGroupNumber = s.nGroupNumber; d.cGroupType = s.cGroupType;
}

/** MarkChargeGroups */
static int markChargeGroups(Atoms& at, int numAtoms, CGroupInfo* cgi, TGroupInfo* tgi, BnStruct* pBNS, BnData* pBD) {
  int nNumChanges = 0;
  if (cgi && cgi->c_candidate && cgi->max_num_candidates > 0) {
    std::vector<CCandidate>& cand = *cgi->c_candidate;
    int nNumCandidates = cgi->num_candidates;
    int sub = 0;
    if (nNumCandidates == -1) nNumCandidates = 0;
    if (nNumCandidates == 0) {
      for (int i = 0; i < numAtoms; i += 1) {
        const int cType = getChargeType(at, i, sub);
        if (cType >= 0) {
          if (nNumCandidates >= cgi->max_num_candidates) return BNS_VERT_EDGE_OVFL;
          cand[nNumCandidates].atnumber = i;
          cand[nNumCandidates].type = cType;
          cand[nNumCandidates].subtype = sub;
          nNumCandidates += 1;
        }
      }
      if (nNumCandidates <= 1) {
        cgi->num_candidates = -1;
        return 0;
      }
    }
    // qsort with CmpCCandidates (type, subtype, atnumber): a total order
    std::stable_sort(cand.begin(), cand.begin() + nNumCandidates, [](const CCandidate& a, const CCandidate& b) {
      const int d = (a.type - b.type) ? (a.type - b.type) : (a.subtype - b.subtype) ? (a.subtype - b.subtype) : (a.atnumber - b.atnumber);
      return d < 0;
    });
    int i1 = 0;
    int numTested = 0;
    while (i1 < nNumCandidates) {
      for (; i1 < nNumCandidates && (cand[i1].subtype & C_SUBTYPE_NEUTRAL); i1 += 1) {}
      if (i1 == nNumCandidates) break;
      int i2 = i1 + 1;
      for (; i2 < nNumCandidates && cand[i2].type == cand[i1].type && !(cand[i2].subtype & C_SUBTYPE_NEUTRAL); i2 += 1) {}
      if (i2 == nNumCandidates) break;
      int i3 = i2;
      for (; i3 < nNumCandidates && cand[i3].type == cand[i1].type; i3 += 1) {}
      if (i3 == i2) {
        if (i2 < nNumCandidates) { i1 = i3; continue; }
        break;
      }
      for (int i = i1; i < i2; i += 1) {
        const int iat1 = cand[i].atnumber;
        for (int j = i2; j < i3; j += 1) {
          numTested += 1;
          const int iat2 = cand[j].atnumber;
          if (at[iat1].c_point && at[iat1].c_point == at[iat2].c_point) continue;
          int ret = bExistsAltPath(pBNS, pBD, nullptr, at, numAtoms, iat1, iat2, ALT_PATH_MODE_CHARGE);
          if (IS_BNS_ERROR(ret)) return ret;
          if (ret & 1) {
            const int nDelta = (ret & ~3) >> 2;
            nNumChanges += ret & 2;
            ret = registerCPoints(cgi, tgi, iat1, iat2, cand[i1].type, at, numAtoms);
            if (IS_BNS_ERROR(ret)) return ret;
            if (nDelta) goto outer_done;
          }
        }
      }
      i1 = i3;
    }
  outer_done:
    if (cgi->num_candidates == 0) cgi->num_candidates = numTested ? nNumCandidates : -1;
  }
  return nNumChanges;
}

// ===== p7-salt.js: 'salt' tautomerism (=C-OH / >C=O, -SH, charged endpoints)

static SCandidate newSCandidate() { return SCandidate{}; }

/** GetSaltChargeType */
static int getSaltChargeType(Atoms& at, int atNo, TGroupInfo* tgi, int& sub) {
  sub = 0;
  const InpAtom& a = at[atNo];
  if (a.valence != 1 || (a.radical && a.radical != RADICAL_SINGLET) || a.charge < -1 || (a.charge > 0 && !a.c_point)) return -1;
  const int type = (a.el_number == EL_NUMBER_O || a.el_number == EL_NUMBER_S || a.el_number == EL_NUMBER_SE || a.el_number == EL_NUMBER_TE) ? 0 : -1;
  if (type < 0 || a.chem_bonds_valence + a.num_H != getElValence(a.el_number, a.charge, 0)) return -1;
  const int iC = a.neighbor[0];
  const InpAtom& c = at[iC];
  if (c.el_number != EL_NUMBER_C || c.chem_bonds_valence + c.num_H != 4 || c.charge
      || (c.radical && c.radical != RADICAL_SINGLET) || c.valence == c.chem_bonds_valence) return -1;
  const int tg = a.endpoint;
  if (tg && tgi && tgi->t_group) {
    for (int i = 0; i < tgi->num_t_groups; i += 1) {
      const TGroup& t = (*tgi->t_group)[i];
      if (tg == t.nGroupNumber) {
        if (t.num[0] > t.num[1]) sub |= SALT_DONOR_H;
        if (t.num[1]) sub |= SALT_DONOR_Neg;
        sub |= SALT_ACCEPTOR;
        return type;
      }
    }
    return -1;
  }
  if (a.charge == -1) sub |= SALT_DONOR_Neg;
  if (a.charge <= 0 && a.num_H) sub |= SALT_DONOR_H;
  if (a.charge == 0 && a.chem_bonds_valence == 2) sub |= SALT_ACCEPTOR;
  if (a.charge == 1 && a.c_point && a.chem_bonds_valence == 2 && a.num_H) sub |= SALT_DONOR_H;
  return type;
}

/** GetOtherSaltChargeType */
static int getOtherSaltChargeType(Atoms& at, int atNo, TGroupInfo* tgi, int& sub, int bAcceptO) {
  sub = 0;
  const InpAtom& a = at[atNo];
  if (!bAcceptO && (a.el_number == EL_NUMBER_O || a.el_number == EL_NUMBER_S || a.el_number == EL_NUMBER_SE || a.el_number == EL_NUMBER_TE)) return -1;
  const int type = 1;
  Eif eif{};
  if (!nGetEndpointInfo(at, atNo, eif)) return -1;
  int numCenterpoints = 0;
  for (int j = 0; j < a.valence; j += 1) {
    const int bt = a.bond_type[j] & BOND_TYPE_MASK;
    const InpAtom& cp = at[a.neighbor[j]];
    if (((eif.cAcceptor && (bt == BOND_DOUBLE || bt == BOND_ALTERN || bt == BOND_ALT12NS || bt == BOND_TAUTOM))
         || (eif.cDonor && (bt == BOND_SINGLE || bt == BOND_ALTERN || bt == BOND_ALT12NS || bt == BOND_TAUTOM)))
        && (cp.chem_bonds_valence > cp.valence || (cp.chem_bonds_valence == cp.valence && (cp.endpoint || cp.c_point)))
        && isCenterpointElem(cp.el_number)) {
      numCenterpoints += 1;
      break;
    }
  }
  if (!numCenterpoints) return -1;
  const int tg = a.endpoint;
  if (tg && tgi && tgi->t_group) {
    for (int i = 0; i < tgi->num_t_groups; i += 1) {
      const TGroup& t = (*tgi->t_group)[i];
      if (tg == t.nGroupNumber) {
        if (t.num[0] > t.num[1]) sub |= SALT_DONOR_H;
        if (t.num[1]) sub |= SALT_DONOR_Neg;
        sub |= SALT_ACCEPTOR;
        return type;
      }
    }
    return -1;
  }
  if (eif.cAcceptor) sub |= SALT_ACCEPTOR;
  if (eif.cDonor) {
    if (a.charge == -1) sub |= SALT_DONOR_Neg;
    if (a.num_H) sub |= SALT_DONOR_H;
  }
  return type;
}

/** GetOtherSaltType */
static int getOtherSaltType(Atoms& at, int atNo, int& sub) {
  const InpAtom& a = at[atNo];
  if (a.valence != 1 || a.chem_bonds_valence != 1 || 1 != (a.num_H == 1 ? 1 : 0) + (a.charge == -1 ? 1 : 0)) return -1;
  sub = 0;
  if (!(a.el_number == EL_NUMBER_S || a.el_number == EL_NUMBER_SE || a.el_number == EL_NUMBER_TE)) return -1;
  const int type = 2;
  Eif eif{};
  if (!nGetEndpointInfo(at, atNo, eif) || (eif.cMoveableCharge && !a.c_point) || !eif.cDonor || eif.cAcceptor) return -1;
  const InpAtom& c = at[a.neighbor[0]];
  if (c.el_number != EL_NUMBER_C || c.charge || (c.radical && c.radical != RADICAL_SINGLET) || c.valence != c.chem_bonds_valence) return -1;
  if (a.num_H == 1) sub |= SALT_p_DONOR;
  else if (a.charge == -1) sub |= SALT_p_ACCEPTOR;
  else return -1;
  return type;
}

static int bDoNotMergeNonTautAtom(const Atoms& at, int atNo) { return at[atNo].el_number == EL_NUMBER_N ? 1 : 0; }

/** bHasAcidicHydrogen */
static int bHasAcidicHydrogen(Atoms& at, int i) {
  int mask = 0;
  int type;
  if (!at[i].charge && at[i].num_H && (type = getAtomChargeType(at, i, nullptr, &mask, 0))) {
    for (int j = 0; ArTypMask[2 * j]; j += 1) if ((type & ArTypMask[2 * j]) && (mask & ArTypMask[2 * j + 1])) return 1;
  }
  return 0;
}
/** bHasAcidicMinus */
static int bHasAcidicMinus(Atoms& at, int i) {
  int mask = 0;
  int type;
  if (at[i].charge == -1 && (type = getAtomChargeType(at, i, nullptr, &mask, 0))) {
    for (int j = 0; AaTypMask[2 * j]; j += 1) if ((type & AaTypMask[2 * j]) && (mask & AaTypMask[2 * j + 1])) return 1;
  }
  return 0;
}
/** bHasOtherExchangableH */
static int bHasOtherExchangableH(Atoms& at, int i) {
  int mask = 0;
  int type;
  if (at[i].num_H && (type = getAtomChargeType(at, i, nullptr, &mask, 0))) {
    if ((type & ATT_ATOM_N) && (mask & ATBIT_NP_H)) return 1;
  }
  return 0;
}

/** bIsAtomTypeHard */
static int bIsAtomTypeHard(Atoms& at, int endpoint, int nType, int nMask) {
  int mask = 0;
  return ((nType & getAtomChargeType(at, endpoint, nullptr, &mask, 0)) && (mask & nMask)) ? 1 : 0;
}
/** bIsHDonorAccAtomType */
static int bIsHDonorAccAtomType(Atoms& at, int endpoint, int& sub) {
  if (bIsAtomTypeHard(at, endpoint, PR_HARD_TYP_H, PR_HARD_MSK_H)) {
    const InpAtom& a = at[endpoint];
    const int nv = a.chem_bonds_valence + a.num_H - a.charge;
    if (nv != 2 && nv != 3) return -1;
    int edgeFlow = a.num_H;
    const int edgeCap = nv - a.valence;
    edgeFlow = std::min(edgeFlow, edgeCap);
    if (edgeCap) {
      if (edgeCap > edgeFlow) sub |= SALT_ACCEPTOR;
      if (edgeFlow) sub |= SALT_DONOR_H;
      return 4;
    }
  }
  return -1;
}
/** bIsNegAtomType */
static int bIsNegAtomType(Atoms& at, int endpoint, int& sub) {
  int subType = 0;
  if (bIsAtomTypeHard(at, endpoint, PR_HARD_TYP_NEG, PR_HARD_MSK_NEG)) {
    const InpAtom& a = at[endpoint];
    const int nv = a.chem_bonds_valence + a.num_H - a.charge;
    if (nv != 2 && nv != 3) return -1;
    int edgeFlow = a.charge == -1 ? 1 : 0;
    const int edgeCap = nv - a.valence - a.num_H;
    edgeFlow = std::min(edgeFlow, edgeCap);
    if (edgeCap) {
      if (edgeCap > edgeFlow) subType |= SALT_ACCEPTOR;
      if (edgeFlow) subType |= SALT_DONOR_Neg;
      if (subType) {
        sub |= subType;
        return 4;
      }
    }
  }
  return -1;
}
/** bIsHardRemHCandidate */
static int bIsHardRemHCandidate(Atoms& at, int i, int& cSubType) {
  int sub = 0;
  const int ret1 = bIsHDonorAccAtomType(at, i, sub);
  const int ret2 = bIsNegAtomType(at, i, sub);
  const int ret = std::max(ret1, ret2);
  if (ret > 0 && sub) {
    cSubType |= sub;
    return ret;
  }
  return -1;
}

/** AddEndPoint */
static int addEndPoint(EndPoint& ep, Atoms& at, int iat) {
  ep.nAtomNumber = iat;
  ep.nEquNumber = 0;
  ep.nGroupNumber = at[iat].endpoint;
  if (at[iat].endpoint) {
    ep.num.fill(0);
  } else {
    addAtom2num(ep.num, at, iat, 2);
    addAtom2DA(ep.num_DA, at, iat, 2);
  }
  return 0;
}

/** MarkSaltChargeGroups */
static int markSaltChargeGroups(Atoms& at, int numAtoms, SGroupInfo* sgi, TGroupInfo* tgi, CGroupInfo* cgi, BnStruct* pBNS, BnData* pBD) {
  int nNumChanges = 0, nTotNumChanges = 0;
  if (sgi && sgi->s_candidate && sgi->max_num_candidates > 0) {
    std::vector<SCandidate>& cand = *sgi->s_candidate;
    int nNumCandidates = sgi->num_candidates;
    int nNumOtherCandidates = 0;
    int numTested = 0;
    int sSubtypeAll = 0;
    std::vector<EndPoint> EndPoint_(2);
    int sub = 0;
    int sType;
    if (nNumCandidates <= -1 || !tgi || !tgi->t_group) return 0;
    nNumCandidates = 0;
    for (int i = 0; i < numAtoms; i += 1) {
      if ((sType = getSaltChargeType(at, i, tgi, sub)) == 0
          || (sType = getOtherSaltChargeType(at, i, tgi, sub, 1)) == 1
          || (sType = getOtherSaltType(at, i, sub)) == 2) {
        if (nNumCandidates >= sgi->max_num_candidates) return BNS_VERT_EDGE_OVFL;
        cand[nNumCandidates].atnumber = i;
        cand[nNumCandidates].type = sType;
        cand[nNumCandidates].subtype = sub;
        cand[nNumCandidates].endpoint = at[i].endpoint;
        nNumCandidates += 1;
        nNumOtherCandidates += sType == 1 ? 1 : 0;
        sSubtypeAll |= sub;
      }
    }
    const int cond1 = sSubtypeAll & SALT_ACCEPTOR;
    bool cond2;
    if ((tgi->bTautFlags & TG_FLAG_ALLOW_NO_NEGTV_O) || (tgi->bTautFlagsDone & TG_FLAG_FOUND_SALT_CHARGES_DONE)
        || (tgi->tni.bNormalizationFlags & FLAG_FORCE_SALT_TAUT)) {
      cond2 = !(sSubtypeAll & (SALT_DONOR_Neg | SALT_DONOR_H));
    } else {
      cond2 = !(sSubtypeAll & SALT_DONOR_Neg) || nNumOtherCandidates == nNumCandidates;
    }
    bool quick = false;
    if (nNumCandidates <= 1 || !cond1 || cond2) {
      sgi->num_candidates = -1;
      quick = true;
    } else if (!(sSubtypeAll & SALT_DONOR_Neg)) {
      tgi->bTautFlagsDone |= TG_FLAG_ALLOW_NO_NEGTV_O_DONE;
    }
    if (!quick) {
      do {
        nNumChanges = 0;
        for (int i1 = 0; i1 < nNumCandidates; i1 += 1) {
          const int j1 = cand[i1].atnumber;
          for (int i2 = i1 + 1; i2 < nNumCandidates; i2 += 1) {
            const int j2 = cand[i2].atnumber;
            if (at[j1].endpoint && at[j1].endpoint == at[j2].endpoint) continue;
            for (int j = 0; j < 2; j += 1) {
              const int ii1 = j ? i2 : i1;
              const int ii2 = j ? i1 : i2;
              const int jj1 = j ? j2 : j1;
              const int jj2 = j ? j1 : j2;
              if ((cand[ii1].subtype & (SALT_DONOR_Neg | SALT_DONOR_H)) && (cand[ii2].subtype & SALT_ACCEPTOR)) {
                int ret = bExistsAltPath(pBNS, pBD, nullptr, at, numAtoms, jj2, jj1, ALT_PATH_MODE_4_SALT);
                numTested += 1;
                if (IS_BNS_ERROR(ret)) return ret;
                if (ret & 1) {
                  const int nDelta = (ret & ~3) >> 2;
                  nNumChanges += ret & 2;
                  for (int i = 0; i < 2; i += 1) addEndPoint(EndPoint_[i], at, i ? jj2 : jj1);
                  ret = registerEndPoints(tgi, EndPoint_, 2, at, numAtoms, cgi, pBNS);
                  if (ret == -1) ret = BNS_PROGRAM_ERR;
                  if (ret < 0) return ret;
                  if (nDelta) return BNS_RADICAL_ERR;
                  nNumChanges += ret > 0 ? 1 : 0;
                  break;
                }
              }
            }
          }
        }
        nTotNumChanges += nNumChanges;
      } while (numTested && nNumChanges);
    }
    nTotNumChanges += nNumChanges;
    if (sgi->num_candidates == 0) sgi->num_candidates = numTested ? nNumCandidates : -1;
  }
  return nTotNumChanges;
}

/** MarkSaltChargeGroups2 */
static int markSaltChargeGroups2(Atoms& at, int numAtoms, SGroupInfo* sgi, TGroupInfo* tgi, CGroupInfo* cgi, BnStruct* pBNS, BnData* pBD) {
  int nNumOtherChanges = 0, nTotNumChanges = 0;
  if (sgi && sgi->s_candidate && sgi->max_num_candidates > 0) {
    std::vector<SCandidate>& cand = *sgi->s_candidate;
    const int nMax = sgi->max_num_candidates;
    int nNumCandidates = sgi->num_candidates;
    int nNumOtherCandidates = 0;
    int nNumLeftCandidates = 0;
    int nNumMarkedCandidates = 0;
    const bool bHard = tgi && (tgi->tni.bNormalizationFlags & FLAG_FORCE_SALT_TAUT);
    int sSubtypeAll = 0;
    int bTGroupHasNegativeChargesOnly = 1;
    int sub = 0;
    int sType, ret;
    if (nNumCandidates <= -2 || !tgi || !tgi->t_group) return 0;
    nNumCandidates = 0;
    for (int i = 0; i < numAtoms; i += 1) {
      if ((sType = getSaltChargeType(at, i, tgi, sub)) == 0
          || (sType = getOtherSaltChargeType(at, i, tgi, sub, 1)) == 1
          || (sType = getOtherSaltType(at, i, sub)) == 2
          || (bHard && (sType = bIsHardRemHCandidate(at, i, sub)) == 4)) {
        if (nNumCandidates >= nMax) return BNS_VERT_EDGE_OVFL;
        cand[nNumCandidates].atnumber = i;
        cand[nNumCandidates].type = sType;
        cand[nNumCandidates].subtype = sub;
        cand[nNumCandidates].endpoint = at[i].endpoint;
        nNumCandidates += 1;
        nNumOtherCandidates += sType == 1 ? 1 : 0;
        sSubtypeAll |= sub;
      }
    }
    if (nNumCandidates <= 1 || !(sSubtypeAll & SALT_ACCEPTOR)
        || (((tgi->bTautFlags & TG_FLAG_ALLOW_NO_NEGTV_O) || (tgi->bTautFlagsDone & TG_FLAG_FOUND_SALT_CHARGES_DONE)
             || (tgi->tni.bNormalizationFlags & FLAG_FORCE_SALT_TAUT))
                ? !(sSubtypeAll & SALT_DONOR)
                : (!(sSubtypeAll & SALT_DONOR_Neg) || nNumOtherCandidates == nNumCandidates))) {
      sgi->num_candidates = 0;
      return 0;
    }
    if (!(sSubtypeAll & SALT_DONOR_Neg)) tgi->bTautFlagsDone |= TG_FLAG_ALLOW_NO_NEGTV_O_DONE;
    for (int i = 0; i < nNumCandidates; i += 1) {
      // the library reads one past the last candidate here
      if (nNumCandidates < nMax && cand[nNumCandidates].type == 2) {
        cand[i].type -= DISABLE_CANDIDATE;
        nNumLeftCandidates += 1;
        continue;
      }
      if (cand[i].endpoint) {
        for (int j = i - 1; j >= 0; j -= 1) {
          if (cand[i].endpoint == cand[j].endpoint) {
            cand[i].type -= DISABLE_CANDIDATE;
            nNumLeftCandidates += 1;
            break;
          }
        }
      }
    }
    nNumLeftCandidates = nNumCandidates - nNumLeftCandidates;
    sgi->num_candidates = 0;
    std::stable_sort(cand.begin(), cand.begin() + nNumCandidates, [](const SCandidate& s1, const SCandidate& s2) {
      auto cmp = [&]() {
        if (s1.type >= 0 && s2.type < 0) return -1;
        if (s1.type < 0 && s2.type >= 0) return 1;
        if (s1.endpoint && !s2.endpoint) return -1;
        if (!s1.endpoint && s2.endpoint) return 1;
        if (s1.endpoint && s2.endpoint && s1.endpoint != s2.endpoint) return s1.endpoint - s2.endpoint;
        return s1.atnumber - s2.atnumber;
      };
      return cmp() < 0;
    });
    if (!nNumLeftCandidates) return finishSalt2(nNumOtherChanges, nTotNumChanges);
    std::vector<int> cPair((size_t)nNumLeftCandidates * nNumLeftCandidates, 0);
    auto cP = [&](int a, int b) { return a + b * nNumLeftCandidates; };
    int nDonorPairs = 0, nAcceptorPairs = 0;
    bool found = false;
    int foundI = 0, foundJ = 0;
    for (int i = 0; i < nNumLeftCandidates && !found; i += 1) {
      int nCurDonorPairs = 0, nCurAcceptorPairs = 0;
      for (int j = 0; j <= i && !found; j += 1) {
        if (i == j && !cand[i].endpoint) continue;
        if ((cand[i].subtype & SALT_ACCEPTOR) && (cand[j].subtype & SALT_ACCEPTOR)
            && (ret = bExistsAltPath(pBNS, pBD, nullptr, at, numAtoms, cand[i].atnumber, cand[j].atnumber, ALT_PATH_MODE_ADD2H_TST))) {
          if (IS_BNS_ERROR(ret)) return ret;
          if (ret & 1) {
            if ((ret & ~3) >> 2) return BNS_RADICAL_ERR;
            cPair[cP(i, j)] |= ACCEPTOR_PAIR;
          }
        }
        if ((cand[i].subtype & SALT_DONOR) && (cand[j].subtype & SALT_DONOR)
            && (ret = bExistsAltPath(pBNS, pBD, nullptr, at, numAtoms, cand[i].atnumber, cand[j].atnumber, ALT_PATH_MODE_REM2H_TST))) {
          if (IS_BNS_ERROR(ret)) return ret;
          if (ret & 1) {
            if ((ret & ~3) >> 2) return BNS_RADICAL_ERR;
            cPair[cP(i, j)] |= DONOR_PAIR;
          }
        }
        if (cPair[cP(i, j)] & ACCEPTOR_PAIR) {
          nCurAcceptorPairs += 1;
          if (nDonorPairs) {
            for (int i1 = 0; i1 < i && !found; i1 += 1) {
              for (int j1 = 0; j1 <= i1; j1 += 1) {
                if (j1 != j && i1 != j && (cPair[cP(i1, j1)] & DONOR_PAIR)) { found = true; foundI = i; foundJ = j; break; }
              }
            }
          }
        }
        if (!found && (cPair[cP(i, j)] & DONOR_PAIR)) {
          nCurDonorPairs += 1;
          if (nAcceptorPairs) {
            for (int i1 = 0; i1 < i && !found; i1 += 1) {
              for (int j1 = 0; j1 <= i1; j1 += 1) {
                if (j1 != j && i1 != j && (cPair[cP(i1, j1)] & ACCEPTOR_PAIR)) { found = true; foundI = i; foundJ = j; break; }
              }
            }
          }
        }
      }
      if (!found) {
        nDonorPairs += nCurDonorPairs;
        nAcceptorPairs += nCurAcceptorPairs;
      }
    }
    if (!found) return finishSalt2(nNumOtherChanges, nTotNumChanges);
    // bFound2Pairs
    int i1 = foundI, j1 = foundJ;
    nNumMarkedCandidates = 0;
    for (int i = 0; i < nNumLeftCandidates; i += 1) {
      for (int j = 0; j <= i; j += 1) {
        const bool bAlreadyTested = (i < i1 || (i == i1 && j <= j1));
        if ((bAlreadyTested && (cPair[cP(i, j)] & ACCEPTOR_PAIR)) || !bAlreadyTested) {
          if ((cand[i].subtype & SALT_ACCEPTOR) && (cand[j].subtype & SALT_ACCEPTOR)
              && (ret = bExistsAltPath(pBNS, pBD, nullptr, at, numAtoms, cand[i].atnumber, cand[j].atnumber, ALT_PATH_MODE_ADD2H_CHG))) {
            if (IS_BNS_ERROR(ret)) return ret;
            if (ret & 1) {
              if ((ret & ~3) >> 2) return BNS_RADICAL_ERR;
              cPair[cP(i, j)] |= ACCEPTOR_PAIR;
              for (int k : {i, j}) {
                if (!(cand[k].subtype & SALT_SELECTED)) {
                  cand[k].subtype |= SALT_SELECTED;
                  nNumMarkedCandidates += 1;
                  if (!cand[k].endpoint && cand[k].type) nNumOtherChanges += 1;
                }
              }
            }
          }
        }
        if ((bAlreadyTested && (cPair[cP(i, j)] & DONOR_PAIR)) || !bAlreadyTested) {
          if ((cand[i].subtype & SALT_DONOR) && (cand[j].subtype & SALT_DONOR)
              && (ret = bExistsAltPath(pBNS, pBD, nullptr, at, numAtoms, cand[i].atnumber, cand[j].atnumber, ALT_PATH_MODE_REM2H_CHG))) {
            if (IS_BNS_ERROR(ret)) return ret;
            if (ret & 1) {
              if ((ret & ~3) >> 2) return BNS_RADICAL_ERR;
              cPair[cP(i, j)] |= DONOR_PAIR;
              for (int k : {i, j}) {
                if (!(cand[k].subtype & SALT_SELECTED)) {
                  cand[k].subtype |= SALT_SELECTED;
                  nNumMarkedCandidates += 1;
                  if (!cand[k].endpoint && cand[k].type) nNumOtherChanges += 1;
                }
              }
            }
          }
        }
      }
    }
    if (nNumMarkedCandidates) {
      std::vector<EndPoint> EndPoint_(nNumMarkedCandidates);
      int j = 0;
      for (int i = 0; i < nNumLeftCandidates; i += 1) {
        if (cand[i].subtype & SALT_SELECTED) {
          cand[i].subtype ^= SALT_SELECTED;
          if (j < nNumMarkedCandidates) {
            i1 = cand[i].atnumber;
            addEndPoint(EndPoint_[j], at, i1);
          }
          j += 1;
        }
      }
      if (j != nNumMarkedCandidates) return finishSalt2(nNumOtherChanges, BNS_PROGRAM_ERR);
      ret = registerEndPoints(tgi, EndPoint_, nNumMarkedCandidates, at, numAtoms, cgi, pBNS);
      if (ret == -1) ret = BNS_PROGRAM_ERR;
      if (ret < 0) return finishSalt2(nNumOtherChanges, ret);
      nTotNumChanges += ret > 0 ? 1 : 0;
      for (int i = nNumLeftCandidates; i < nNumCandidates; i += 1) {
        cand[i].type += DISABLE_CANDIDATE;
        const int jj = cand[i].atnumber;
        if (at[jj].endpoint == at[i1].endpoint && !cand[i].endpoint && cand[i].type) nNumOtherChanges += 1;
      }
      bTGroupHasNegativeChargesOnly = 0;
      for (int i = 0; i < tgi->num_t_groups; i += 1) {
        const TGroup& t = (*tgi->t_group)[i];
        if (t.nGroupNumber == at[i1].endpoint && t.num[0] == t.num[1]) {
          bTGroupHasNegativeChargesOnly = 1;
          break;
        }
      }
    }
    nTotNumChanges = nTotNumChanges > 0 ? 1 : 0;
    if (nTotNumChanges && bTGroupHasNegativeChargesOnly) nTotNumChanges = 2;
  }
  return finishSalt2(nNumOtherChanges, nTotNumChanges);
}
static int finishSalt2(int nNumOtherChanges, int nTotNumChanges) {
  if (nNumOtherChanges && nTotNumChanges == 1) return 5;
  return nTotNumChanges;
}

/** MergeSaltTautGroups */
static int mergeSaltTautGroups(Atoms& at, int numAtoms, SGroupInfo* sgi, TGroupInfo* tgi, CGroupInfo* cgi, BnStruct* pBNS) {
  if (!sgi || !sgi->s_candidate || !tgi || !tgi->t_group || !cgi) return 0;
  int nMinNumEndpoints = 0;
  const int nMax = sgi->max_num_candidates;
  int nCurTGroupNumber = MAX_ATOMS;
  int sSubtypeAll = 0;
  std::vector<SCandidate>& cand = *sgi->s_candidate;
  int nNumCandidates = 0;
  int sub = 0;
  int sType;
  for (int i = 0; i < numAtoms; i += 1) {
    sub = 0;
    if ((sType = getSaltChargeType(at, i, tgi, sub)) == 0
        || (sType = getOtherSaltChargeType(at, i, tgi, sub, 1)) == 1
        || (sType = getOtherSaltType(at, i, sub)) == 2
        || (bHasAcidicHydrogen(at, i) && ((sType = 3), (sub = SALT_p_DONOR)))
        || (bHasAcidicMinus(at, i) && ((sType = 3), (sub = SALT_p_ACCEPTOR)))) {
      if (nNumCandidates >= nMax) return BNS_VERT_EDGE_OVFL;
      if (!at[i].endpoint && bDoNotMergeNonTautAtom(at, i)) continue;
      if (!(sub & SALT_DONOR_ALL) || ((sub & SALT_ACCEPTOR) && !at[i].endpoint)) continue;
      cand[nNumCandidates].atnumber = i;
      cand[nNumCandidates].type = sType;
      cand[nNumCandidates].subtype = sub;
      cand[nNumCandidates].endpoint = at[i].endpoint;
      nNumCandidates += 1;
      sSubtypeAll |= sub;
    }
  }
  if ((tgi->bTautFlags & TG_FLAG_ALLOW_NO_NEGTV_O) || (tgi->bTautFlagsDone & TG_FLAG_FOUND_SALT_CHARGES_DONE)
      || (tgi->tni.bNormalizationFlags & FLAG_FORCE_SALT_TAUT)) {
    if (nNumCandidates <= 1 || ((!(sSubtypeAll & SALT_DONOR_Neg2) || !(sSubtypeAll & SALT_DONOR_H2)) && !tgi->num_t_groups)) {
      sgi->num_candidates = -1;
      return 0;
    }
  } else if (nNumCandidates <= 1 || !(sSubtypeAll & SALT_DONOR_Neg2) || !(sSubtypeAll & SALT_DONOR_H2)) {
    sgi->num_candidates = -1;
    return 0;
  }
  if (!(sSubtypeAll & SALT_DONOR_Neg2)) tgi->bTautFlagsDone |= TG_FLAG_ALLOW_NO_NEGTV_O_DONE;
  sgi->num_candidates = nNumCandidates;
  for (int i = 0; i < sgi->num_candidates; i += 1) {
    const int iat = cand[i].atnumber;
    if ((cand[i].subtype & SALT_ACCEPTOR) && !at[iat].endpoint) continue;
    sSubtypeAll |= cand[i].subtype;
    if (at[iat].endpoint != nCurTGroupNumber || !at[iat].endpoint) nMinNumEndpoints += 1;
    nCurTGroupNumber = at[iat].endpoint;
  }
  if (nMinNumEndpoints <= 1) return 0;
  std::vector<EndPoint> EndPoint_(nMinNumEndpoints);
  nCurTGroupNumber = MAX_ATOMS;
  int j = 0;
  for (int i = 0; i < sgi->num_candidates; i += 1) {
    const int iat = cand[i].atnumber;
    if (cand[i].subtype == SALT_ACCEPTOR && !at[iat].endpoint) continue;
    if (at[iat].endpoint != nCurTGroupNumber || !at[iat].endpoint) {
      addEndPoint(EndPoint_[j], at, iat);
      j += 1;
    }
    nCurTGroupNumber = at[iat].endpoint;
  }
  int ret = registerEndPoints(tgi, EndPoint_, j, at, numAtoms, cgi, pBNS);
  if (ret == -1) ret = BNS_PROGRAM_ERR;
  return ret;
}

/** MakeIsotopicHGroup */
static int makeIsotopicHGroup(Atoms& at, int numAtoms, SGroupInfo* sgi, TGroupInfo* tgi) {
  if (!sgi || !sgi->s_candidate || !tgi || !tgi->t_group) return 0;
  const int nMax = sgi->max_num_candidates;
  tgi->num_iso_H = {0, 0, 0};
  std::vector<SCandidate>& cand = *sgi->s_candidate;
  int nNumCandidates = 0, nNumNonTautCandidates = 0;
  int sub = 0;
  int sType;
  for (int i = 0; i < numAtoms; i += 1) {
    sub = 0;
    sType = 0;
    int bHasH;
    if (at[i].endpoint) {
      int tg = (*tgi->tGroupNumber)[at[i].endpoint];
      if (tg && at[i].endpoint == (*tgi->t_group)[tg -= 1].nGroupNumber) bHasH = (*tgi->t_group)[tg].num[0] - (*tgi->t_group)[tg].num[1];
      else return BNS_PROGRAM_ERR;
    } else {
      bHasH = at[i].num_H;
    }
    if ((bHasH && at[i].endpoint)
        || (bHasH && ((sType = getSaltChargeType(at, i, tgi, sub)) == 0
                      || (sType = getOtherSaltChargeType(at, i, tgi, sub, 1)) == 1
                      || (sType = getOtherSaltType(at, i, sub)) == 2
                      || (bHasAcidicHydrogen(at, i) && ((sType = 3), (sub = SALT_p_DONOR)))
                      || (bHasAcidicMinus(at, i) && ((sType = 3), (sub = SALT_p_ACCEPTOR)))
                      || (bHasOtherExchangableH(at, i) && ((sType = 3), (sub = SALT_DONOR_H)))))) {
      if (nNumCandidates >= nMax) return BNS_VERT_EDGE_OVFL;
      cand[nNumCandidates].atnumber = i;
      cand[nNumCandidates].type = sType;
      cand[nNumCandidates].subtype = sub;
      cand[nNumCandidates].endpoint = at[i].endpoint;
      nNumCandidates += 1;
      nNumNonTautCandidates += !at[i].endpoint ? 1 : 0;
    }
  }
  if (nNumCandidates > 0) {
    tgi->nIsotopicEndpointAtomNumber.emplace(nNumNonTautCandidates + 1, 0);
    std::vector<int>& iso = *tgi->nIsotopicEndpointAtomNumber;
    iso[0] = nNumNonTautCandidates;
    for (int i = 0, n = 1; i < nNumCandidates; i += 1) {
      const int k = cand[i].atnumber;
      if (!at[k].endpoint) iso[n++] = k;
      for (int jj = 0; jj < NUM_H_ISOTOPES; jj += 1) tgi->num_iso_H[jj] += at[k].num_iso_H[jj];
      at[k].cFlags |= AT_FLAG_ISO_H_POINT;
    }
    tgi->nNumIsotopicEndpoints = nNumNonTautCandidates + 1;
  }
  return nNumCandidates;
}

// ===== p8-main.js: mark_alt_bonds_and_taut_groups, SetForbiddenEdges, fix_special_bonds, CountTautomerGroups

static int markAltBondsAndTautGroups(Atoms& at, int numAtoms, TGroupInfo* tgi) {
  int bError = 0, nChanges = 0, ret;
  int bChangeFlow = BNS_EF_CHNG_RSTR | BNS_EF_ALTR_BONDS;
  thread_local std::vector<Fcd> fcd(BNS_MAX_NUM_FLOW_CHANGES + 1);
  if (fcd.size() < BNS_MAX_NUM_FLOW_CHANGES + 1) fcd.resize(BNS_MAX_NUM_FLOW_CHANGES + 1);
  CGroupInfo cgiObj;
  SGroupInfo sgiObj;
  CGroupInfo* cgi = &cgiObj;
  SGroupInfo* sgi = &sgiObj;
  int* pbTautFlags = &tgi->bTautFlags;
  int* pbTautFlagsDone = &tgi->bTautFlagsDone;
  thread_local std::vector<int> nAtTypeTotals(ATTOT_ARRAY_LEN, 0);
  if ((int)nAtTypeTotals.size() < ATTOT_ARRAY_LEN) nAtTypeTotals.assign(ATTOT_ARRAY_LEN, 0);
  else std::fill_n(nAtTypeTotals.data(), ATTOT_ARRAY_LEN, 0);
  AATG aatg;
  AATG* pAATG = &aatg;
  for (int i = 0; i < numAtoms; i += 1) {
    if (at[i].radical == RADICAL_DOUBLET && at[i].valence == 2
        && at[i].bond_type[0] == BOND_ALTERN && at[i].bond_type[1] == BOND_ALTERN) {
      fail("inchi-norm: aromatic radicals (FIX_AROM_RADICAL) are not ported");
    }
  }
  if ((*pbTautFlags & TG_FLAG_MOVE_POS_CHARGES) && numAtoms > 1) {
    int n = numAtoms / 2;
    cgi->c_group.emplace((size_t)n);
    cgi->c_candidate.emplace((size_t)numAtoms);
    cgi->max_num_c_groups = n;
    cgi->max_num_candidates = numAtoms;
  }
  if (*pbTautFlags & TG_FLAG_TEST_TAUT__SALTS) {
    sgi->s_candidate.emplace((size_t)numAtoms);
    sgi->max_num_candidates = numAtoms;
  }
  tgi->tGroupNumber = std::vector<int>(2 * numAtoms + 1, 0);
  int numRemovedExplicitH = tgi->tni.nNumRemovedExplicitH;
  tgi->tni = Tni{};
  tgi->tni.nNumRemovedExplicitH = numRemovedExplicitH;

  // Bounded thread-local BNS scratch pool (avoids ~15 heap allocs + full-capacity memset per molecule).
  struct BnsPool {
    BnStruct bns;
    BnData bd;
    int dirtyVerts = 0, dirtyEdges = 0, dirtyIedges = 0, dirtyDataV = 0;
  };
  thread_local BnsPool pool;
  BnStruct localBns;
  BnData localBd;
  const bool usePool = (numAtoms <= 512);
  BnStruct* pBNS = usePool ? &pool.bns : &localBns;
  BnData* pBD = usePool ? &pool.bd : &localBd;
  int dummyDv = 0, dummyDe = 0, dummyDi = 0, dummyBdDv = 0;
  struct PoolGuard {
    BnsPool& p;
    bool active;
    ~PoolGuard() noexcept {
      if (!active) return;
      // Clear up to max_vertices/max_edges/max_iedges because reInitBnStructForAltBns may shrink num_vertices/num_edges.
      const int clrV = std::min(std::max(p.bns.max_vertices, p.dirtyVerts), (int)p.bns.vert.size());
      const int clrE = std::min(std::max(p.bns.max_edges, p.dirtyEdges), (int)p.bns.edge.size());
      const int clrI = std::min(std::max(p.bns.max_iedges, p.dirtyIedges), (int)p.bns.iedgeArr.size());
      if (clrV > 0) std::fill_n(p.bns.vert.data(), clrV, BnsVertex{});
      if (clrE > 0) std::fill_n(p.bns.edge.data(), clrE, BnsEdge{});
      if (clrI > 0) std::fill_n(p.bns.iedgeArr.data(), clrI, 0);
      const int clrD = std::min(std::max(p.bd.max_num_vertices, p.dirtyDataV), (int)p.bd.BasePtr.size());
      if (clrD > 0) {
        std::fill_n(p.bd.BasePtr.data(), clrD, NO_VERTEX);
        for (int i = 0; i < clrD; ++i) p.bd.SwitchEdge[i][0] = NO_VERTEX;
        std::fill_n(p.bd.Tree.data(), clrD, TREE_NOT_IN_M);
      }
      p.dirtyVerts = 0;
      p.dirtyEdges = 0;
      p.dirtyIedges = 0;
      p.dirtyDataV = 0;
      p.bns.alt_path = nullptr;
      p.bns.pbTautFlags = nullptr;
      p.bns.pbTautFlagsDone = nullptr;
    }
  } poolGuard{pool, usePool};
  initBnStructInto(*pBNS,
                   usePool ? pool.dirtyVerts : dummyDv,
                   usePool ? pool.dirtyEdges : dummyDe,
                   usePool ? pool.dirtyIedges : dummyDi,
                   at, numAtoms, BNS_ADD_ATOMS, BNS_ADD_EDGES, BN_MAX_ALTP);
  initBnDataInto(*pBD, usePool ? pool.dirtyDataV : dummyBdDv, pBNS->max_vertices);
  pBNS->pbTautFlags = pbTautFlags;
  pBNS->pbTautFlagsDone = pbTautFlagsDone;
  setForbiddenEdges(pBNS, at, numAtoms, BNS_EDGE_FORBIDDEN_MASK);
  auto bnsErr = [](int r) { fail("inchi-norm: BNS error " + std::to_string(r)); };
  ret = bnsAdjustFlowBondsRad(pBNS, pBD, at, numAtoms);
  if (IS_BNS_ERROR(ret)) bnsErr(ret);
  pBNS->tot_st_flow += 2 * ret;
  if (pBNS->tot_st_cap > pBNS->tot_st_flow) bChangeFlow |= BNS_EF_SET_NOSTEREO;

  if ((*pbTautFlags & TG_FLAG_VARIABLE_PROTONS) && tgi && markAtType(at, numAtoms, &nAtTypeTotals) && nAtTypeTotals[ATTOT_NUM_CHARGES]) {
    pAATG->nAtTypeTotals = &nAtTypeTotals;
    pAATG->t_group_info = tgi;
    ret = removeNPProtonsAndAcidCharges(at, numAtoms, pAATG, pBNS, pBD);
    if (IS_BNS_ERROR(ret)) bnsErr(ret);
    if (tgi->tni.bNormalizationFlags) setInitCapFlowToCurrent(pBNS);
  }
  if (*pbTautFlags & TG_FLAG_MOVE_POS_CHARGES) {
    do {
      ret = markChargeGroups(at, numAtoms, cgi, tgi, pBNS, pBD);
      if (IS_BNS_ERROR(ret)) bnsErr(ret);
      if (ret) {
        nChanges += ret;
        int ret2 = addCGroups2BnStruct(pBNS, at, numAtoms, cgi);
        if (IS_BNS_ERROR(ret2)) bnsErr(ret2);
        *pbTautFlagsDone |= TG_FLAG_MOVE_POS_CHARGES_DONE;
      }
    } while (ret > 0);
    if (pBNS->tot_st_cap > pBNS->tot_st_flow) {
      ret = bnsAdjustFlowBondsRad(pBNS, pBD, at, numAtoms);
      if (IS_BNS_ERROR(ret)) bnsErr(ret);
      if (ret > 0) fail("inchi-norm: BNS_RADICAL_ERR");
    }
  }
  ret = bnsTestAndMarkAltBonds(pBNS, pBD, at, numAtoms, fcd, bChangeFlow, 0);
  if (IS_BNS_ERROR(ret)) bnsErr(ret);

  int saltPass = 0, saltStep = 0, saltFound = 0;
  do {
    nChanges = 0;
    int tautFound;
    do {
      for (tautFound = 0; (ret = markTautomerGroups(at, numAtoms, tgi, cgi, pBNS, pBD)) > 0; tautFound += 1) {}
      if (ret < 0) bError = ret;
      if (tautFound && !saltPass) *pbTautFlagsDone |= TG_FLAG_TEST_TAUT__ATOMS_DONE;
      if (tautFound || saltFound) {
        ret = reInitBnStructAddGroups(pBNS, at, numAtoms, tgi, cgi);
        if (IS_BNS_ERROR(ret)) bnsErr(ret);
        if (pBNS->tot_st_cap > pBNS->tot_st_flow) {
          ret = bnsAdjustFlowBondsRad(pBNS, pBD, at, numAtoms);
          if (IS_BNS_ERROR(ret)) bnsErr(ret);
          if (ret > 0) fail("inchi-norm: BNS_RADICAL_ERR");
        }
        if (*pbTautFlags & TG_FLAG_MOVE_POS_CHARGES) {
          do {
            ret = markChargeGroups(at, numAtoms, cgi, tgi, pBNS, pBD);
            if (IS_BNS_ERROR(ret)) bnsErr(ret);
            nChanges += ret;
            if (ret > 0) {
              int ret2 = reInitBnStructAddGroups(pBNS, at, numAtoms, tgi, cgi);
              if (IS_BNS_ERROR(ret2)) bnsErr(ret2);
              *pbTautFlagsDone |= TG_FLAG_MOVE_POS_CHARGES_DONE;
            }
          } while (ret > 0);
        }
        ret = bnsTestAndMarkAltBonds(pBNS, pBD, at, numAtoms, fcd, bChangeFlow, 0);
        if (IS_BNS_ERROR(ret)) bnsErr(ret);
        nChanges += ret;
      }
      saltFound = 0;
    } while (tautFound && !bError);
    if (bError) break;
    if (*pbTautFlags & TG_FLAG_TEST_TAUT__SALTS) {
      if (*pbTautFlags & TG_FLAG_TEST_TAUT2_SALTS) {
        if (!nChanges && saltPass && saltStep) break;
        if (!saltStep) {
          saltFound = markSaltChargeGroups(at, numAtoms, sgi, tgi, cgi, pBNS, pBD);
          if (saltFound < 0) { bError = saltFound; break; }
          if (saltFound > 0) *pbTautFlagsDone |= TG_FLAG_TEST_TAUT__SALTS_DONE;
          saltStep = !saltFound ? 1 : 0;
        }
        if (saltStep) {
          saltFound = markSaltChargeGroups2(at, numAtoms, sgi, tgi, cgi, pBNS, pBD);
          if (saltFound < 0) { bError = saltFound; break; }
          if (saltFound == 1 || saltFound == 5) {
            *pbTautFlagsDone |= TG_FLAG_TEST_TAUT2_SALTS_DONE;
            if (saltFound == 5) *pbTautFlagsDone |= TG_FLAG_TEST_TAUT3_SALTS_DONE;
          }
        }
        saltPass += 1;
      } else {
        if (!nChanges && saltPass) break;
        saltFound = markSaltChargeGroups(at, numAtoms, sgi, tgi, cgi, pBNS, pBD);
        if (saltFound < 0) { bError = saltFound; break; }
        if (saltFound > 0) *pbTautFlagsDone |= TG_FLAG_TEST_TAUT__SALTS_DONE;
        saltPass += 1;
      }
    }
  } while (saltFound && !bError);
  if (*pbTautFlags & TG_FLAG_MERGE_TAUT_SALTS) {
    if (!bError && sgi) {
      ret = mergeSaltTautGroups(at, numAtoms, sgi, tgi, cgi, pBNS);
      if (ret < 0) bError = ret;
      else if (ret > 0) *pbTautFlagsDone |= TG_FLAG_MERGE_TAUT_SALTS_DONE;
    }
  }
  if (!bError && tgi && (tgi->bTautFlags & TG_FLAG_VARIABLE_PROTONS)
      && (tgi->bTautFlagsDone & (TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE | TG_FLAG_FOUND_ISOTOPIC_H_DONE))) {
    ret = makeIsotopicHGroup(at, numAtoms, sgi, tgi);
    if (ret < 0) bError = ret;
  }
  if (bError) fail("inchi-norm: normalisation error " + std::to_string(bError));
  removeAltBondMarks(at, numAtoms);
  ret = reInitBnStructForAltBns(pBNS, at, numAtoms);
  if (IS_BNS_ERROR(ret)) bnsErr(ret);
  markRingSystemsAltBns(pBNS);
  markNonStereoAltBns(pBNS, at, numAtoms);
  tgi->tGroupNumber.reset();
  if (numAtoms == 1 && at[0].at_type == ATT_PROTON && !tgi->tni.nNumRemovedExplicitH) {
    tgi->tni.nNumRemovedProtons = 1;
    tgi->tni.bNormalizationFlags |= FLAG_PROTON_SINGLE_REMOVED;
    if (at[0].iso_atw_diff && at[0].iso_atw_diff <= NUM_H_ISOTOPES) tgi->tni.nNumRemovedProtonsIsotopic[at[0].iso_atw_diff - 1] += 1;
  }
  (void)nChanges;
  return numAtoms;
}

static int setForbiddenEdges(BnStruct* pBNS, Atoms& at, int numAtoms, int forbiddenMask) {
  pBNS->edge_forbidden_mask |= forbiddenMask;
  int numFound = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    const auto& a = at[i];
    bool isC = a.el_number == EL_NUMBER_C && a.valence == 3 && a.chem_bonds_valence == 4;
    bool isN = !isC && a.el_number == EL_NUMBER_N && a.valence == 3 && (a.chem_bonds_valence == 4 || a.chem_bonds_valence == 5);
    if (!isC && !isN) continue;
    int numO = 0, bondToOVal = 0, pos = -1, val = -1;
    for (int j = 0; j < a.valence; j += 1) {
      const auto& n = at[a.neighbor[j]];
      if (n.el_number == EL_NUMBER_O && n.valence == 1) {
        numO += 1;
        bondToOVal += a.bond_type[j] & BOND_TYPE_MASK;
      } else {
        pos = j;
        val = a.bond_type[j] & BOND_TYPE_MASK;
      }
    }
    if (numO == 2 && (bondToOVal == 3 || (isN && bondToOVal == 4)) && val == 1) {
      pBNS->edge[IE(pBNS, i, pos)].forbidden |= forbiddenMask;
      numFound += 1;
    }
  }
  numFound += fixSpecialBonds(pBNS, at, numAtoms, forbiddenMask);
  return numFound;
}

static int fixSpecialBonds(BnStruct* pBNS, Atoms& at, int numAtoms, int mask) {
  int numChanges = 0;
  pBNS->edge_forbidden_mask |= mask;
  auto forbid = [&](int v, int k) { pBNS->edge[IE(pBNS, v, k)].forbidden |= mask; };
  for (int i = 0; i < numAtoms; i += 1) {
    const auto& a = at[i];
    int numH = NUMH(at, i);
    int ev = getElValence(a.el_number, 0, 0);
    if (!a.charge && !a.radical && a.chem_bonds_valence + numH - ev >= 2 && numOfH(at, i) == 0
        && nNoMetalBondsValence(at, i) + numH - ev == 2 && ionElGroup(a.el_number) == EL_NUMBER_N) {
      if (nNoMetalNumBonds(at, i) == 2) {
        int i1, i2, n1 = 0;
        if ((i1 = nNoMetalNeighIndex(at, i)) < 0 || (i2 = nNoMetalOtherNeighIndex(at, i, n1 = a.neighbor[i1])) < 0) continue;
        int n2 = a.neighbor[i2];
        forbid(i, i1);
        forbid(i, i2);
        numChanges += 1;
        int n3;
        if ((a.bond_type[i1] & BOND_TYPE_MASK) == BOND_TYPE_DOUBLE) n3 = n1; else n3 = n2;
        int k;
        if (NUMH(at, n3) == 0 && nNoMetalNumBonds(at, n3) == 2 && nNoMetalBondsValence(at, n3) == 3
            && ionElGroup(at[n3].el_number) == EL_NUMBER_N && (k = nNoMetalOtherNeighIndex(at, n3, i)) >= 0) {
          forbid(n3, k);
          numChanges += 1;
        }
      } else if (nNoMetalNumBonds(at, i) == 3) {
        int j[3] = {0, 0, 0}, m[3] = {0, 0, 0};
        if ((j[0] = nNoMetalNeighIndex(at, i)) >= 0
            && (j[1] = nNoMetalOtherNeighIndex(at, i, m[0] = a.neighbor[j[0]])) >= 0
            && (j[2] = nNoMetalOtherNeighIndex2(at, i, m[0], m[1] = a.neighbor[j[1]])) >= 0) {
          m[2] = a.neighbor[j[2]];
          int numO = 0, numN = 0, kO = 0, kN = 0;
          for (int k = 0; k < 3; k += 1) {
            int n1 = m[k];
            if (ionElGroup(at[n1].el_number) == EL_NUMBER_N) { kN = k; numN += 1; }
            else if (ionElGroup(at[n1].el_number) == EL_NUMBER_O && nNoMetalNumBonds(at, n1) == 1) { kO = k; numO += 1; }
          }
          int numOther = 0;
          int n1, i1;
          if (numO == 1 && at[n1 = m[kO]].charge == 0 && at[n1].radical == 0
              && (a.bond_type[i1 = j[kO]] & BOND_TYPE_MASK) == BOND_TYPE_DOUBLE) {
            forbid(i, i1);
            numChanges += 1;
            numOther += 1;
          }
          if (!numOther && numO <= 1 && numN == 1 && at[n1 = m[kN]].charge == 0 && at[n1].radical == 0
              && (a.bond_type[i1 = j[kN]] & BOND_TYPE_MASK) == BOND_TYPE_DOUBLE) {
            forbid(i, i1);
            numChanges += 1;
          }
        }
      } else if (nNoMetalNumBonds(at, i) == 4) {
        int numN = 0, n2 = 0, i2 = 0, n1;
        for (int i1 = 0; i1 < a.valence; i1 += 1) {
          if ((a.bond_type[i1] & BOND_TYPE_MASK) == BOND_TYPE_DOUBLE && !isElAMetal(at[n1 = a.neighbor[i1]].el_number)
              && ionElGroup(at[n1].el_number) == EL_NUMBER_N) { numN += 1; n2 = n1; i2 = i1; }
        }
        int i3;
        if (numN == 1 && NUMH(at, n2) == 0 && nNoMetalNumBonds(at, n2) == 2 && nNoMetalBondsValence(at, n2) == 3
            && (i3 = nNoMetalOtherNeighIndex(at, n2, i)) >= 0 && (at[n2].bond_type[i3] & BOND_TYPE_MASK) == BOND_TYPE_SINGLE) {
          forbid(n2, i3);
          numChanges += 1;
          forbid(i, i2);
          numChanges += 1;
        }
      }
    } else if (!a.charge && !a.radical && a.chem_bonds_valence + numH - ev >= 2 && numOfH(at, i) == 0
               && nNoMetalBondsValence(at, i) + numH - ev == 2 && a.el_number != EL_NUMBER_O
               && ionElGroup(a.el_number) == EL_NUMBER_O && nNoMetalNumBonds(at, i) == 3) {
      int numN = 0, numOH = 0, numOM = 0, numO = 0, numOther = 0;
      int n2 = 0, i2 = 0, i4 = 0;
      for (int i1 = 0; i1 < a.valence; i1 += 1) {
        int n1 = a.neighbor[i1];
        if (isElAMetal(at[n1].el_number)) continue;
        int bt = a.bond_type[i1] & BOND_TYPE_MASK;
        if (bt == BOND_TYPE_DOUBLE) {
          numN += 1; n2 = n1; i2 = i1;
          if (ionElGroup(at[n1].el_number) == EL_NUMBER_O) numO += 1;
        } else if (bt == BOND_TYPE_SINGLE && nNoMetalNumBonds(at, n1) == 1 && nNoMetalBondsValence(at, n1) == 1
                   && ionElGroup(at[n1].el_number) == EL_NUMBER_O) {
          if (at[n1].charge == 0) numOH += 1;
          else numOM += 1;
        } else {
          numOther += 1;
          i4 = i1;
        }
      }
      if (numN == 1 && numO == 1 && numOH + numOM == 1) {
        if (numOther == 1) { forbid(i, i4); numChanges += 1; }
      } else if (numN == 1 && !numOH && !numOM) {
        int bFound = 0, bDoNotFixAnyBond = 0, n3 = 0;
        if (ionElGroup(at[n2].el_number) == EL_NUMBER_N) {
          int el = at[n2].el_number;
          for (int i1 = 0; i1 < a.valence; i1 += 1) {
            int n1 = a.neighbor[i1];
            int bt = a.bond_type[i1] & BOND_TYPE_MASK;
            if (bt == BOND_TYPE_SINGLE && (NUMH(at, n1) || at[n1].charge == -1) && el == at[n1].el_number) { n3 = n1; bFound += 1; }
          }
        }
        for (int i1 = 0; i1 < a.valence; i1 += 1) {
          if (i1 != i2) {
            int n1 = a.neighbor[i1];
            if (at[n2].el_number == at[n1].el_number && at[n2].nRingSystem == at[n1].nRingSystem) bDoNotFixAnyBond += 1;
          }
        }
        int i4b;
        if (bDoNotFixAnyBond) {
          // nothing
        } else if (bFound) {
          if (bFound == 1 && (i4b = nNoMetalOtherNeighIndex2(at, i, n2, n3)) >= 0) { forbid(i, i4b); numChanges += 1; }
        } else {
          forbid(i, i2);
          numChanges += 1;
        }
      }
    } else if (!a.charge && !a.radical && a.chem_bonds_valence + numH - ev >= 4 && numOfH(at, i) == 0
               && nNoMetalBondsValence(at, i) + numH - ev == 4 && a.el_number != EL_NUMBER_O
               && ionElGroup(a.el_number) == EL_NUMBER_O && nNoMetalNumBonds(at, i) == 4) {
      numChanges += fixSOxide(at, i, 2, forbid);
    } else if (!a.charge && !a.radical && a.chem_bonds_valence + numH - ev >= 6 && numOfH(at, i) == 0
               && nNoMetalBondsValence(at, i) + numH - ev == 6 && a.el_number != EL_NUMBER_O
               && ionElGroup(a.el_number) == EL_NUMBER_O && nNoMetalNumBonds(at, i) == 5) {
      numChanges += fixSOxide(at, i, 3, forbid);
    }
  }
  return numChanges;
}

template <typename ForbidFn>
static int fixSOxide(Atoms& at, int i, int wantO, ForbidFn&& forbid) {
  const auto& a = at[i];
  int numN = 0, numOH = 0, numOM = 0, numO = 0, numX = 0, numOther = 0, changes = 0;
  int iN[MAXVAL];
  for (int i1 = 0; i1 < a.valence; i1 += 1) {
    int n1 = a.neighbor[i1];
    if (isElAMetal(at[n1].el_number)) continue;
    int bt = a.bond_type[i1] & BOND_TYPE_MASK;
    if (bt == BOND_TYPE_DOUBLE) {
      numN += 1;
      if ((at[n1].charge == 0 || (at[n1].charge == 1 && at[n1].valence == 2)) && at[n1].radical == 0
          && numOfH(at, n1) == 0 && ionElGroup(at[n1].el_number) == EL_NUMBER_O && nNoMetalNumBonds(at, n1) == 1) numO += 1;
    } else if (bt == BOND_TYPE_SINGLE && nNoMetalNumBonds(at, n1) == 1 && ionElGroup(at[n1].el_number) == EL_NUMBER_O
               && numOfH(at, n1) <= 1
               && 1 == ((at[n1].charge == 0 && numOfH(at, n1) == 1) ? 1 : 0) + ((at[n1].charge == -1 && numOfH(at, n1) == 0) ? 1 : 0)) {
      numOH += 1;
    } else if (bt == BOND_TYPE_SINGLE && nNoMetalNumBonds(at, n1) > 1) {
      iN[numOM++] = i1;
    } else if (bt == BOND_TYPE_SINGLE && nNoMetalNumBonds(at, n1) == 1) {
      numX += 1;
    } else {
      numOther += 1;
    }
  }
  if (numN == numO && numO == wantO && numOH + numOM + numX == 2 && numOther == 0) {
    for (int i2 = 0; i2 < numOM; i2 += 1) { forbid(i, iN[i2]); changes += 1; }
  }
  return changes;
}

static int countTautomerGroups(Atoms& at, int numAtoms, TGroupInfo* tgi) {
  int ret = 0;
  if (!tgi || !tgi->t_group || tgi->max_num_t_groups <= 0) return 0;
  int numT = tgi->num_t_groups;
  auto& tGroup = *tgi->t_group;
  int numGroupsNoH = 0;
  int maxTGroup = 0;
  for (int i = 0; i < tgi->num_t_groups; i += 1) if (maxTGroup < tGroup[i].nGroupNumber) maxTGroup = tGroup[i].nGroupNumber;
  std::vector<int> nTautomerGroupNumber;
  bool hasTGN = maxTGroup != 0;
  if (hasTGN) nTautomerGroupNumber.assign(maxTGroup + 1, 0);
  int nNumEndpoints = 0;
  auto failT = []() { fail("inchi-norm: CT_TAUCOUNT_ERR"); };
  for (int i = 0; i < numAtoms; i += 1) {
    int j = at[i].endpoint;
    if (j == 0) continue;
    if (j > maxTGroup) failT();
    if (hasTGN) nTautomerGroupNumber[j] += 1;
    nNumEndpoints += 1;
  }
  auto finishEmpty = [&]() {
    tgi->nNumEndpoints = 0;
    tgi->num_t_groups = 0;
    if (!ret && ((tgi->tni.bNormalizationFlags & FLAG_NORM_CONSIDER_TAUT)
                 || (tgi->nNumIsotopicEndpoints > 1 && (tgi->bTautFlagsDone & (TG_FLAG_FOUND_ISOTOPIC_H_DONE | TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE))))) ret = 1;
    return ret;
  };
  if (!nNumEndpoints) return finishEmpty();
  std::vector<int> nEndpointAtomNumber(nNumEndpoints, 0);
  std::vector<int> nCurrEndpointAtNoPos(numT, 0);
  int nNewGroupNumber = 0;
  for (int i = 0; i < numT;) {
    int bNoH = 0;
    int nGroupNumber = tGroup[i].nGroupNumber;
    int nNumH = tGroup[i].num[0];
    for (int j = 1; j < T_NUM_NO_ISOTOPIC; j += 1) nNumH -= tGroup[i].num[j];
    if (hasTGN) {
      if (tGroup[i].nNumEndpoints != nTautomerGroupNumber[nGroupNumber] || (bNoH = (tGroup[i].num[0] == tGroup[i].num[1]) ? 1 : 0)) {
        if (!nTautomerGroupNumber[nGroupNumber] || bNoH) {
          numT -= 1;
          for (int m = i; m < numT; m += 1) copyTGroup(tGroup[m], tGroup[m + 1]);
          if (bNoH) {
            nTautomerGroupNumber[nGroupNumber] = 0;
            numGroupsNoH += 1;
          }
        } else {
          failT();
        }
      } else {
        nTautomerGroupNumber[nGroupNumber] = tGroup[i].nGroupNumber = ++nNewGroupNumber;
        tGroup[i].nFirstEndpointAtNoPos = nCurrEndpointAtNoPos[i] = i ? (tGroup[i - 1].nFirstEndpointAtNoPos + tGroup[i - 1].nNumEndpoints) : 0;
        tGroup[i].num[0] = nNumH;
        i += 1;
      }
    }
  }
  if (numT != nNewGroupNumber) failT();
  if (!nNewGroupNumber) {
    if (!numGroupsNoH) failT();
    return finishEmpty();
  }
  std::vector<int> tGroupNumber(nNewGroupNumber * 4, 0);
  for (int i = 0; i < nNewGroupNumber; i += 1) tGroupNumber[i] = i;
  for (int i = 0; i < numAtoms; i += 1) {
    int j = at[i].endpoint;
    if (j) {
      j = (at[i].endpoint = nTautomerGroupNumber[j]) - 1;
      if (j >= 0) {
        if (nCurrEndpointAtNoPos[j] >= tGroup[j].nFirstEndpointAtNoPos + tGroup[j].nNumEndpoints) failT();
        nEndpointAtomNumber[nCurrEndpointAtNoPos[j]++] = i;
      } else {
        nNumEndpoints -= 1;
      }
    }
  }
  tgi->num_t_groups = nNewGroupNumber;
  tgi->nNumEndpoints = nNumEndpoints;
  tgi->nEndpointAtomNumber = nEndpointAtomNumber;
  tgi->tGroupNumber = tGroupNumber;
  return nNumEndpoints + (1 + T_NUM_NO_ISOTOPIC) * nNewGroupNumber + 1;
}

struct NormRun {
  Atoms at;
  int numAtoms = 0;
  TGroupInfo tgi;
  bool bDeleted = false;
  int lenTaut = 0;
  std::vector<int> inpEndpoint;
  std::vector<NormRemovedH> removedH;
};

static NormRun normalizeComponentAtomsMove(Atoms&& inpAt, int bTautFlags, int bTautFlagsDone) {
  NormRun r;
  int numInpAt = (int)inpAt.size();
  r.at = std::move(inpAt);
  Atoms& at = r.at;
  int numAtoms = removeTerminalHDT(numInpAt, at, (bTautFlags & TG_FLAG_FIX_TERM_H_CHRG_BUG) ? 1 : 0);
  int numRemovedH = numInpAt - numAtoms;
  addDTtoNumH(numAtoms, at);
  markRingSystemsInp(at, numAtoms, 0);
  TGroupInfo& tgi = r.tgi;
  tgi.bIgnoreIsotopic = 0;
  tgi.bTautFlags = bTautFlags;
  tgi.bTautFlagsDone = bTautFlagsDone;
  tgi.tni.nNumRemovedExplicitH = numRemovedH;
  int numTautAt = markAltBondsAndTautGroups(at, numAtoms, &tgi);
  r.bDeleted = numTautAt == 1 && at[0].at_type == ATT_PROTON && tgi.tni.nNumRemovedProtons == 1;
  r.inpEndpoint.assign(numTautAt, 0);
  for (int i = 0; i < numTautAt; i += 1) r.inpEndpoint[i] = at[i].endpoint;
  for (int i = numAtoms; i < numInpAt; i += 1) r.removedH.push_back(NormRemovedH{at[i].neighbor[0], at[i].orig_at_number - 1});
  r.lenTaut = countTautomerGroups(at, numTautAt, &tgi);
  r.numAtoms = numTautAt;
  return r;
}
static NormRun normalizeComponentAtoms(const Atoms& inpAt, int bTautFlags, int bTautFlagsDone) {
  return normalizeComponentAtomsMove(cloneAtoms(inpAt), bTautFlags, bTautFlagsDone);
}

// ===== p9-api.js: PreprocessOneStructure, the component split, the views

struct Prep { Atoms at; int numComponents = 0; int bTautFlagsDone = 0; };

static Prep preprocessStructureMove(Atoms&& orig) {
  Prep p;
  p.at = std::move(orig);
  Atoms& at = p.at;
  int n = (int)at.size();
  int done = 0;
  if (fixOddThings(n, at, STD_TAUT_FLAGS & 0x00040000, 1) > 0) done |= TG_FLAG_FIX_ODD_THINGS_DONE;
  if (disconnectSaltsCount(at, n) > 0 && disconnectSalts(at, n) > 0) done |= TG_FLAG_DISCONNECT_SALTS_DONE;
  int bDisconnectCoord = bMayDisconnectMetals(at, n);
  int numComponents = markDisconnectedComponents(at, n).numComponents;
  int iso = bNumHeterAtomHasIsotopicH(at, n);
  if (iso & 1) done |= TG_FLAG_FOUND_ISOTOPIC_H_DONE;
  if (iso & 2) done |= TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE;
  if (bDisconnectCoord) {
    markDisconnectedComponents(at, n);
    if (disconnectMetals(at, n) > 0) {
      done |= TG_FLAG_DISCONNECT_COORD_DONE;
      numComponents = markDisconnectedComponents(at, n).numComponents;
      if (removeIonPairs(n, at) > 0) done |= TG_FLAG_FIX_ODD_THINGS_DONE;
    }
  }
  p.numComponents = numComponents;
  p.bTautFlagsDone = done;
  return p;
}
static Prep preprocessStructure(const Atoms& orig) {
  return preprocessStructureMove(cloneAtoms(orig));
}

struct NormStructure { Prep prep; std::vector<NormRun> comps; int protons = 0; };

static NormStructure normalizeStructureMove(Atoms&& orig) {
  NormStructure s;
  s.prep = preprocessStructureMove(std::move(orig));
  s.comps.reserve(s.prep.numComponents);
  if (s.prep.numComponents == 1) {
    Atoms inpAt = std::move(s.prep.at);
    for (int i = 0; i < (int)inpAt.size(); ++i) inpAt[i].orig_compt_at_numb = i + 1;
    NormRun r = normalizeComponentAtomsMove(std::move(inpAt), STD_TAUT_FLAGS, s.prep.bTautFlagsDone);
    s.protons += r.tgi.tni.nNumRemovedProtons;
    s.comps.push_back(std::move(r));
    return s;
  }
  for (int c = 1; c <= s.prep.numComponents; c += 1) {
    Atoms inpAt = extractConnectedComponent(s.prep.at, (int)s.prep.at.size(), c);
    NormRun r = normalizeComponentAtomsMove(std::move(inpAt), STD_TAUT_FLAGS, s.prep.bTautFlagsDone);
    s.protons += r.tgi.tni.nNumRemovedProtons;
    s.comps.push_back(std::move(r));
  }
  return s;
}
static NormStructure normalizeStructure(const Atoms& orig) {
  return normalizeStructureMove(cloneAtoms(orig));
}

static NormCompView componentView(const NormRun& r) {
  NormCompView v;
  v.atoms.reserve(r.numAtoms);
  for (int i = 0; i < r.numAtoms; i += 1) {
    const auto& a = r.at[i];
    NormAtomView x;
    x.z = a.el_number;
    x.neighbors.assign(a.neighbor.begin(), a.neighbor.begin() + a.valence);
    x.bondTypes.assign(a.bond_type.begin(), a.bond_type.begin() + a.valence);
    x.numH = a.endpoint ? 0 : a.num_H;
    x.totalH = a.num_H;
    x.hTotal = a.num_H;
    x.inpEndpoint = r.inpEndpoint[i];
    x.isoH = a.num_iso_H;
    x.endpoint = a.endpoint;
    x.charge = a.charge;
    x.chemBondsValence = a.chem_bonds_valence;
    x.radical = a.radical;
    x.cPoint = a.c_point;
    x.input = a.orig_at_number - 1;
    v.atoms.push_back(std::move(x));
  }
  const auto& tgi = r.tgi;
  for (int g = 0; g < tgi.num_t_groups; g += 1) {
    const auto& t = (*tgi.t_group)[g];
    NormTGroupView tg;
    for (int k = 0; k < t.nNumEndpoints; k += 1) tg.endpoints.push_back((*tgi.nEndpointAtomNumber)[t.nFirstEndpointAtNoPos + k]);
    tg.numH = t.num[0];
    tg.numMinus = t.num[1];
    v.tgroups.push_back(std::move(tg));
  }
  int charge = 0;
  for (const auto& a : v.atoms) charge += a.charge;
  v.charge = charge;
  v.removedH = r.removedH;
  return v;
}

static NormResult collect(const std::vector<NormRun>& comps, int protons) {
  NormResult out;
  out.components.reserve(comps.size());
  for (const auto& r : comps) {
    if (r.bDeleted) continue;
    NormComponent c;
    c.comp = componentView(r);
    for (const auto& a : c.comp.atoms) c.atoms.push_back(a.input);
    c.charge = c.comp.charge;
    out.components.push_back(std::move(c));
  }
  out.protons = protons;
  return out;
}

static NormResult inchiNormalize(const NormInputMol& mol) {
  NormStructure s = normalizeStructureMove(extractStructure(mol));
  return collect(s.comps, s.protons);
}

static Atoms inpAtomsFrom(const std::vector<NormInpAtom>& atoms) {
  Atoms out;
  out.reserve(atoms.size());
  for (size_t i = 0; i < atoms.size(); i += 1) {
    const auto& s = atoms[i];
    InpAtom& a = out.emplace_back();
    a.elname = !s.elname.empty() ? s.elname : elementSymbolOf(s.z);
    a.el_number = s.z ? s.z : getPeriodicTableNumber(a.elname);
    if (s.neighbors.size() > MAXVAL) fail("inchi-norm: too many bonds");
    if (s.bondTypes.size() != s.neighbors.size()) fail("inchi-norm: expected one bond type per neighbor");
    a.valence = (int)s.neighbors.size();
    for (int j = 0; j < a.valence; j += 1) {
      const int nb = s.neighbors[j];
      if (nb < 0 || (size_t)nb >= atoms.size() || (size_t)nb == i) fail("inchi-norm: bad bond");
      a.neighbor[j] = nb;
      a.bond_type[j] = s.bondTypes[j];
    }
    if (s.chemBondsValence) a.chem_bonds_valence = *s.chemBondsValence;
    else { int t = 0; for (int b : s.bondTypes) t += b; a.chem_bonds_valence = t; }
    a.num_H = s.numH;
    a.num_iso_H = s.isoH;
    a.iso_atw_diff = s.isoAtwDiff;
    a.charge = s.charge;
    a.radical = s.radical;
    a.orig_at_number = (int)i + 1;
  }
  return out;
}

static NormResult inchiNormalizeInp(const std::vector<NormInpAtom>& atoms) {
  NormStructure s = normalizeStructureMove(inpAtomsFrom(atoms));
  return collect(s.comps, s.protons);
}

static NormComponentResult inchiNormalizeComponent(const std::vector<NormInpAtom>& atoms, int bTautFlagsDone) {
  Atoms inp = inpAtomsFrom(atoms);
  for (auto& a : inp) a.component = 1;
  NormRun r = normalizeComponentAtomsMove(std::move(inp), STD_TAUT_FLAGS, bTautFlagsDone);
  NormComponentResult out;
  out.comp = componentView(r);
  out.protons = r.tgi.tni.nNumRemovedProtons;
  out.deleted = r.bDeleted;
  return out;
}

static std::string hex(int v) {
  static const char* d = "0123456789abcdef";
  if (v == 0) return "0";
  std::string s;
  unsigned u = (unsigned)v;
  while (u) { s.insert(s.begin(), d[u & 15]); u >>= 4; }
  return s;
}

static std::string joinInts(const int* p, int n, const char* sep) {
  std::string s;
  for (int i = 0; i < n; i += 1) { if (i) s += sep; s += std::to_string(p[i]); }
  return s;
}

static std::string inchiNormalizeDump(const NormInputMol& mol) {
  Atoms orig = extractStructure(mol);
  NormStructure s = normalizeStructure(orig);
  std::vector<std::string> out;
  for (const auto& r : s.comps) {
    out.push_back("TY " + std::to_string(r.numAtoms));
    for (int i = 0; i < r.numAtoms; i += 1) {
      const auto& a = r.at[i];
      std::string nb;
      for (int j = 0; j < a.valence; j += 1) { if (j) nb += ","; nb += std::to_string(a.neighbor[j]) + ":" + std::to_string(a.bond_type[j]); }
      out.push_back(" s " + std::to_string(i) + " o=" + std::to_string(a.orig_at_number) + " el=" + std::to_string(a.el_number)
        + " v=" + std::to_string(a.valence) + " H=" + std::to_string(a.num_H) + " iso=" + joinInts(a.num_iso_H.data(), 3, ",")
        + " ch=" + std::to_string(a.charge) + " rad=" + std::to_string(a.radical) + " ep=" + std::to_string(a.endpoint) + " nb=" + nb);
    }
    const auto& t = r.tgi;
    out.push_back(" tg n=" + std::to_string(t.num_t_groups) + " prot=" + std::to_string(t.tni.nNumRemovedProtons) + " flags=" + hex(t.tni.bNormalizationFlags));
    for (int g = 0; g < t.num_t_groups; g += 1) {
      const auto& tg = (*t.t_group)[g];
      std::vector<int> ep;
      for (int k = 0; k < tg.nNumEndpoints; k += 1) ep.push_back((*t.nEndpointAtomNumber)[tg.nFirstEndpointAtNoPos + k]);
      out.push_back(" g " + std::to_string(g) + " num=" + std::to_string(tg.num[0]) + "," + std::to_string(tg.num[1]) + " id="
        + std::to_string(tg.nGroupNumber) + " ep=" + joinInts(ep.data(), (int)ep.size(), ","));
    }
    out.push_back(std::string(" del=") + (r.bDeleted ? "1" : "0"));
  }
  std::string res;
  for (size_t i = 0; i < out.size(); i += 1) { if (i) res += "\n"; res += out[i]; }
  return res;
}

static std::vector<NormInpAtom> inchiInputAtoms(const NormInputMol& mol) {
  std::vector<NormInpAtom> out;
  for (const auto& a : extractStructure(mol)) {
    NormInpAtom x;
    x.z = a.el_number;
    x.neighbors.assign(a.neighbor.begin(), a.neighbor.begin() + a.valence);
    x.bondTypes.assign(a.bond_type.begin(), a.bond_type.begin() + a.valence);
    x.numH = a.num_H;
    x.isoH = a.num_iso_H;
    x.isoAtwDiff = a.iso_atw_diff;
    x.charge = a.charge;
    x.radical = a.radical;
    out.push_back(std::move(x));
  }
  return out;
}

static ReInchified inchiReInchify(const std::vector<NormInpAtom>& atoms) {
  NormStructure s = normalizeStructureMove(inpAtomsFrom(atoms));
  if (s.comps.size() != 1) fail("inchi-norm: a restored component that re-InChIfies as several is not ported");
  const auto& t = s.comps[0].tgi;
  return ReInchified{t.tni.nNumRemovedProtons, t.tni.bNormalizationFlags, t.num_t_groups};
}

static NormCompView inchiReInchifyComponent(const std::vector<NormInpAtom>& atoms) {
  Atoms inp = inpAtomsFrom(atoms);
  for (auto& a : inp) a.component = 1;
  fixOddThings((int)inp.size(), inp, 1, 1);
  int done = 0;
  int iso = bNumHeterAtomHasIsotopicH(inp, (int)inp.size());
  if (iso & 1) done |= TG_FLAG_FOUND_ISOTOPIC_H_DONE;
  if (iso & 2) done |= TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE;
  NormRun r = normalizeComponentAtomsMove(std::move(inp), STD_TAUT_FLAGS, done);
  NormCompView view = componentView(r);
  view.removedProtons = r.tgi.tni.nNumRemovedProtons;
  view.flags = r.tgi.tni.bNormalizationFlags;
  return view;
}

};
}  // namespace norm_detail

using norm_detail::NormInputAtom;
using norm_detail::NormInputBond;
using norm_detail::NormInputMol;
using norm_detail::NormInpAtom;
using norm_detail::NormRemovedH;
using norm_detail::NormAtomView;
using norm_detail::NormTGroupView;
using norm_detail::NormCompView;
using norm_detail::NormComponent;
using norm_detail::NormResult;
using norm_detail::NormComponentResult;
using norm_detail::ReInchified;

// inchi-norm.js's exports
inline NormResult inchiNormalize(const NormInputMol& mol) { return norm_detail::N::inchiNormalize(mol); }
inline NormResult inchiNormalizeInp(const std::vector<NormInpAtom>& atoms) { return norm_detail::N::inchiNormalizeInp(atoms); }
inline NormComponentResult inchiNormalizeComponent(const std::vector<NormInpAtom>& atoms, int bTautFlagsDone = 0) {
  return norm_detail::N::inchiNormalizeComponent(atoms, bTautFlagsDone);
}
inline std::string inchiNormalizeDump(const NormInputMol& mol) { return norm_detail::N::inchiNormalizeDump(mol); }
inline std::vector<NormInpAtom> inchiInputAtoms(const NormInputMol& mol) { return norm_detail::N::inchiInputAtoms(mol); }
inline ReInchified inchiReInchify(const std::vector<NormInpAtom>& atoms) { return norm_detail::N::inchiReInchify(atoms); }
inline NormCompView inchiReInchifyComponent(const std::vector<NormInpAtom>& atoms) { return norm_detail::N::inchiReInchifyComponent(atoms); }

}  // namespace lf::chem::inchi
