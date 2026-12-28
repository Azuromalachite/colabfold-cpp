// Synthetic spans exercise the same dense slot mapping as the exporter, with and without guidance.
#ifndef LF_PHYS_GUIDE
#define LF_PHYS_GUIDE 1
#endif
#include "af3_export.h"

int main() {
  lf::Args args(std::vector<std::string>{});
  lf::ComponentSource source(args);
  auto& c = source.user["LIG"];
  c.code = "LIG";
  c.atoms.resize(3);
  for (int i = 0; i < 3; ++i) {
    c.atoms[i].name = std::string(1, char('A' + i));
    c.atoms[i].element = 6 + i;
  }
  c.atoms[1].x = 1.4;
  c.atoms[2].y = 1.4;
  c.atoms[2].leaving = true;
  c.bonds = {{0,1,1}, {1,2,1}, {2,0,1}};
  lf::Batch b;
  b.tokens = 5; b.dense = 2;
  b.refElement = {6,0, 7,0, 8,0, 7,0, 6,0};
  b.refMask =    {1,0, 1,0, 1,0, 1,0, 1,0};
  b.ligandSpans = {{0,3,"LIG",{},{"A","B","C"}}, {3,2,"LIG",{},{" B ","A"}}};
  std::vector<float> idx{2}, lo{2}, hi{2}, bond{2}, angle{2};
  auto emit = [&] { lf::pairwiseGuidance(b, source, idx, lo, hi, bond, angle); };
  emit();
#if LF_PHYS_GUIDE
  // The second span lacks the leaving atom. No pairs between spans. All three ring edges are also angles.
  if (idx != std::vector<float>{0,0,2,8, 2,4,4,6} || lo.size() != 4 || hi.size() != 4 ||
      bond != std::vector<float>(4, 1.f) || angle != bond || lo[0] != lo[3] || hi[0] != hi[3]) return 1;
  const std::vector<float> ringLo(lo.begin(), lo.begin() + 3), ringHi(hi.begin(), hi.begin() + 3);
  const std::vector<float> first{0,0,2, 2,4,4};
  b.refElement[6] = 6; emit(); if (idx != first) return 2;
  b.refElement[6] = 7;
  b.ligandSpans[1].atomNames = {"B", "B"}; emit(); if (idx != first) return 3;
  b.ligandSpans[1].atomNames = {"B", "A"};
  b.ligandSpans[1].smiles = true; emit(); if (idx != first) return 4;
  // The SMILES span shares the dictionary code, but uses its own two points and single edge.
  b.refPos.assign((size_t)b.tokens * b.dense * 3, 0.f);
  b.refPos[6 * 3] = 3.f;
  b.refPos[8 * 3] = 4.5f;
  b.ligandSpans[1].bonds = {{0,1,1}};
  emit();
  if (idx != std::vector<float>{0,0,2,6, 2,4,4,8} || lo.size() != 4 || hi.size() != 4 ||
      bond != std::vector<float>(4, 1.f) || angle != std::vector<float>{1,1,1,0} ||
      lo[3] != 1.49f || hi[3] != 1.51f) return 8;
  b.ligandSpans[1].smiles = false;
  c.atoms[2].element = 30; emit(); if (!idx.empty()) return 5;
  c.atoms[2].element = 8;
  c.atoms[2].name = "A"; emit(); if (!idx.empty()) return 6;

  // The same ring in slots 3,4,5 of one token and slots 6,9,12 of three tokens.
  c.atoms[2].name = "C";
  c.atoms[2].leaving = false;
  b.ligandSpans.clear();
  b.dense = 3;
  b.refPos.clear();
  b.refMask.assign(b.tokens * b.dense, 0.f);
  b.refElement.assign(b.tokens * b.dense, 0);
  b.modifiedSpans = {{1,1,"MOD",0,c.atoms,c.bonds,true}, {2,3,"MOD",1,c.atoms,c.bonds,false}};
  for (int i = 0; i < 3; ++i) for (int flat : {3 + i, 6 + 3 * i}) {
    b.refElement[flat] = 6 + i;
    b.refMask[flat] = 1.f;
  }
  emit();
  if (idx != std::vector<float>{3,3,4,6,6,9, 4,5,5,9,12,12} || lo.size() != 6 || hi.size() != 6 ||
      bond != std::vector<float>(6, 1.f) || angle != bond) return 9;
  for (size_t i = 0; i < 6; ++i)
    if (lo[i] != ringLo[i % 3] || hi[i] != ringHi[i % 3]) return 10;
  b.modifiedSpans[1].standard = true;
  emit();
  if (idx != std::vector<float>{3,3,4, 4,5,5} || lo != ringLo || hi != ringHi) return 11;
#else
  if (!idx.empty() || !lo.empty() || !hi.empty() || !bond.empty() || !angle.empty()) return 7;
#endif
  return 0;
}
