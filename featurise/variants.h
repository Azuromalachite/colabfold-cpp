// A VARIANT: a family's dialects.inc column under its own name, with named overrides - its own weights and widths
// (read off the blob's shapes, as every family's are) and in every other respect its family's network and
// featuriser. dialect.h derives its row; a family-keyed choice (an MSA builder, the run defaults' family) goes by
// familyBase(). An override names a row dialects.inc already has, written as its cells are.
//
//   opendde_v2  OpenDDE-v2 (OpenDDE 2.0.0, 2026-12): OpenDDE's network at c_s = c_z = 512. 2.0.0's featuriser
//               fills every empty template slot with the GAP restype when there is no template at all
//               (data/utils.py's dummy features, "aatype 31"); 1.1.0, which opendde's column is held to, gaps the
//               first and zero-pads the rest. With a real template both pad the rest with 0. And an unknown
//               polymer residue (UNK, N, DN) is a masked design position (data/design/model_view.py): every MSA row
//               GAP there but the query's, its profile from that, no deletions, no template atoms, a template's
//               restype UNK at a protein one (af3_export.h unknownMaskedTokens), which keeps the backbone's atoms alone.
//   helico      Helico (Open-Athena/helico, Apache-2.0): Protenix v1.0.0's network - c_z 128, its template stack's
//               triangle multiplication 128 wide on a 64-channel pair and four heads (read off the blob's shapes) -
//               plus a three-state contact table added into z_init (contact_conditioning/weights: 0 unknown, 1 no
//               contact, 2 contact) and a shift bias at every adaptive LayerNorm (single_cond_bias/bias: its norm_s
//               has a bias Protenix's does not, and the shift half of it folds nowhere else). Trained MSA-free
//               (msaFree): no MSA module, and s_inputs' profile and deletion_mean zero (model/features.py). Its
//               reference conformers are the CCD's ideal coordinates centred per reference space and never turned
//               or moved (data.py's to_features): not Protenix's CCD-cache conformers or its random_transform
//               And no MC dropout on the recycled pair: Protenix applies one at inference (0.4, on 40% of seeds),
//               Helico's trunk loop none (model.eval(); model/helico.py predict) - inherited, it cost those seeds 3.5
//               pLDDT. No alignment and no template either (af3_export.h refuses both): Helico's template embedder
//               only ever builds Protenix's four empty slots (model/template.py)
//               Modified residues and ligand atoms are UNK (20) in data.py to_features, not Protenix's CCD restype.
// (included by dialect.h inside namespace lf)

struct FamilyVariant {
  const char* name;
  const char* base;
  std::vector<std::pair<const char*, const char*>> set;   // dialects.inc row -> cell
};

inline const std::vector<FamilyVariant>& familyVariants() {
  static const std::vector<FamilyVariant> v = {
      {"opendde_v2", "opendde", {{"emptyTemplateGapAll", "true"}, {"unknownMasked", "true"}, {"ccdUnknownResidue", "false"}}},
      {"helico", "protenix2", {{"msaFree", "true"}, {"dedupeSelfMsa", "true"}, {"protenixConformers", "false"}, {"translateConformers", "false"}, {"ccdIdealConformers", "true"},
                              {"ccdRestype", "false"}, {"targetDnClass", "false"}, {"protenixDnClass", "false"},
                              {"atomizedUnknownRestype", "s:nucleic"}, {"entityKey", "s:helico"},
                              {"dropTerminalAtoms", "s:protein"},
                              {"recycleMcDropout", "null"}, {"recycleMcDropoutOdds", "null"},
                              {"mseResidue", "null"}}},   // (Helico's MSE is not read against its featuriser: refused, as before)
  };
  return v;
}
