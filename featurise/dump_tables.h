// `featurise dump-tables`: every data table the featurisers read, as one JSON object on stdout - the reference
// conformers, the per-family conformer sets, the modified-residue parents, the standard components, the element
// symbols, the MSA alphabet, the family aliases, the dialect matrix (dialects.inc, as its cells are written) and the
// crosslinkers, and the af3-any-model files the fetcher downloads (one revision, each file's identity commit). A downstream port that keeps its own copy of these tables (colabfold-js, the web featuriser) holds
// itself to this dump rather than to these files, so the data flows one way and neither side parses the other's source.
// Numbers are written as %.17g, which reads back to the identical double.
#pragma once
#include <cstdio>
#include <string>
#include "crosslinks.h"
#include "fetch.h"
#include "rf3_link_chemistry.h"
#include "tables.h"

namespace lf::dump {

inline void str(const std::string& s) {
  putchar('"');
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') printf("\\%c", c);
    else if (c == '\n') printf("\\n");
    else if (c == '\r') printf("\\r");
    else if (c == '\t') printf("\\t");
    else if (c < 0x20) printf("\\u%04x", c);
    else putchar(c);
  }
  putchar('"');
}
inline void num(double v) { printf("%.17g", v); }
inline void key(const std::string& k, bool& first) { printf(first ? "\n  " : ",\n  "); first = false; str(k); printf(": "); }

inline void atoms(const std::vector<ConformerAtom>& list) {
  printf("[");
  for (size_t i = 0; i < list.size(); ++i) {
    const ConformerAtom& a = list[i];
    printf(i ? ", [%d, " : "[%d, ", a.slot); str(a.name); printf(", %d, ", a.element);
    num(a.charge); printf(", "); num(a.x); printf(", "); num(a.y); printf(", "); num(a.z); printf("]");
  }
  printf("]");
}
inline void entry(const ConformerEntry& e) {
  printf("{\"aatype\": %d, \"internal\": ", e.aatype); atoms(e.internal); printf(", \"terminal\": "); atoms(e.terminal); printf("}");
}
inline void entries(const std::vector<ConformerEntry>& table) {
  printf("{");
  for (size_t i = 0; i < table.size(); ++i) { printf(i ? ", " : ""); str(std::string(1, table[i].code)); printf(": "); entry(table[i]); }
  printf("}");
}
inline void rawAtoms(const std::vector<RawAtom>& list) {
  printf("[");
  for (size_t i = 0; i < list.size(); ++i) {
    printf(i ? ", [" : "["); str(list[i].name); printf(", "); num(list[i].x); printf(", "); num(list[i].y);
    printf(", "); num(list[i].z); printf("]");
  }
  printf("]");
}
inline void raw(const std::vector<RawConformer>& table) {
  printf("{");
  for (size_t i = 0; i < table.size(); ++i) { printf(i ? ", " : ""); str(table[i].residue); printf(": "); rawAtoms(table[i].atoms); }
  printf("}");
}
template <typename Pairs> inline void pairs(const Pairs& table) {
  printf("[");
  bool first = true;
  for (auto& [k, v] : table) { printf(first ? "[" : ", ["); first = false; str(k); printf(", "); str(v); printf("]"); }
  printf("]");
}

inline int dumpTablesMain() {
  bool first = true;
  printf("{");
  key("proteinConformers", first); entries(proteinConformers());
  key("dnaConformers", first); entries(dnaConformers());
  key("rnaConformers", first); entries(rnaConformers());
  key("unkCcdConformer", first); entry(unkCcdConformer());
  key("modifiedParents", first); pairs(modifiedParents());
  key("standardComponents", first); pairs(standardComponentTexts());
  key("elementSymbols", first);
  printf("[");
  for (size_t i = 0; i < elementSymbols().size(); ++i) { printf(i ? ", " : ""); str(elementSymbols()[i]); }
  printf("]");
  key("msaCodes", first);
  printf("{");
  bool firstCode = true;
  for (int c = 32; c < 127; ++c) {
    int code = af3MsaCode((char)c);
    if (code < 0) continue;
    printf(firstCode ? "" : ", "); firstCode = false; str(std::string(1, (char)c)); printf(": %d", code);
  }
  printf("}");
  key("boltz2RawConformers", first); raw(boltz2RawConformers());
  key("chai1Conformers", first); raw(chai1Conformers());
  key("protenixConformers", first); raw(protenixConformers());
  key("intellifold2Conformers", first); raw(intellifold2Conformers());
  key("esmfold2Conformers", first); raw(esmfold2Conformers());
  key("boltz2ConformerSets", first);
  printf("{");
  for (size_t i = 0; i < boltz2ConformerSets().size(); ++i) {
    const RawConformerSet& s = boltz2ConformerSets()[i];
    printf(i ? ", " : ""); str(s.residue); printf(": [");
    for (size_t j = 0; j < s.sets.size(); ++j) { printf(j ? ", " : ""); rawAtoms(s.sets[j]); }
    printf("]");
  }
  printf("}");
  key("chiralKeys", first);
  printf("{");
  bool firstChiral = true;
  for (auto& [residue, quads] : chiralKeyTable()) {
    printf(firstChiral ? "" : ", "); firstChiral = false; str(residue); printf(": [");
    for (size_t j = 0; j < quads.size(); ++j) {
      printf(j ? ", [" : "[");
      for (int k = 0; k < 4; ++k) { printf(k ? ", " : ""); str(quads[j][k]); }
      printf("]");
    }
    printf("]");
  }
  printf("}");
  key("familyAliases", first); pairs(familyAliases());
  key("dialects", first);
  printf("{\"families\": [");
  for (size_t i = 0; i < dialectFamilies().size(); ++i) { printf(i ? ", " : ""); str(dialectFamilies()[i]); }
  printf("], \"rows\": {");
  for (size_t i = 0; i < dialectKeys().size(); ++i) {
    const DialectKey& k = dialectKeys()[i];
    printf(i ? ", " : ""); str(k.key); printf(": [");
    for (size_t j = 0; j < k.cells.size(); ++j) { printf(j ? ", " : ""); str(k.cells[j]); }
    printf("]");
  }
  printf("}}");
  key("crosslinkers", first);
  printf("{\"table\": [");
  for (size_t i = 0; i < crosslinkerTable().size(); ++i) {
    const CrosslinkerEntry& x = crosslinkerTable()[i];
    printf(i ? ", {\"name\": " : "{\"name\": "); str(x.name);
    printf(", \"code\": "); str(x.code);
    printf(", \"ends\": ["); str(x.end1); printf(", "); str(x.end2);
    printf("], \"attach\": ["); str(x.attach1); printf(", "); str(x.attach2);
    printf("], \"component\": "); str(x.component); printf("}");
  }
  printf("], \"aliases\": "); pairs(crosslinkerAliases());
  printf(", \"nhsAtoms\": "); pairs(crosslinkNhsAtoms());
  printf(", \"diazirineAtoms\": "); pairs(crosslinkDiazirineAtoms());
  printf("}");
  // RDKit's valences for rosettafold3's link chemistry (rdkit_valence.inc; colabfold-js rdkit-valence.js)
  key("rdkitValence", first);
  printf("{");
  {
    size_t count = 0;
    const RdkitValenceRow* rows = rdkitValenceRows(count);
    for (size_t i = 0; i < count; ++i) {
      printf(i ? ", " : ""); str(rows[i].element); printf(": {\"defaultValence\": %d, \"masks\": [", rows[i].defaultValence);
      for (int c = 0; c < 9; ++c) printf(c ? ", %u" : "%u", rows[i].masks[c] & 0x1fffu);
      printf("]}");
    }
  }
  printf("}");
  // af3-any-model's files: the one revision they are fetched from, and each file's identity commit (fetch.h)
  key("blobs", first);
  printf("{\"revision\": "); str(lf::fetch::AF3_ANY_MODEL_REVISION); printf(", \"files\": [");
  for (size_t i = 0; i < lf::fetch::blobTable().size(); ++i) {
    const auto& b = lf::fetch::blobTable()[i];
    printf(i ? ", {\"name\": " : "{\"name\": "); str(b.name);
    printf(", \"file\": "); str(b.file); printf(", \"since\": "); str(b.since);
    printf(", \"companion\": "); str(b.companion); printf("}");
  }
  printf("]}\n}\n");
  return 0;
}

}  // namespace lf::dump
