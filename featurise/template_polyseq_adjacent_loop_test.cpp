// Offline regression for adjacent _entity_poly_seq loops terminated directly by loop_ in parseCifPolySeq.
// c++ -std=c++17 -O1 -fsanitize=address,undefined featurise/template_polyseq_adjacent_loop_test.cpp -o /tmp/template_polyseq_adjacent_loop_test && /tmp/template_polyseq_adjacent_loop_test
#include "templates.h"
#include <cassert>
#include <iostream>
#include <string>

int main() {
  const std::string cif =
      "data_T\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n"
      "_entity_poly_seq.num\n"
      "_entity_poly_seq.mon_id\n"
      "1 1 ALA\n"
      "1 2 VAL\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n"
      "_entity_poly_seq.num\n"
      "_entity_poly_seq.mon_id\n"
      "2 1 GLY\n"
      "loop_\n"
      "_other.tag\n"
      "x\n";
  auto seqs = lf::parseCifPolySeq(cif);
  assert(seqs.size() == 2);
  assert(seqs["1"].size() == 2 && seqs["1"][0].first == 1 && seqs["1"][0].second == "ALA");
  assert(seqs["2"].size() == 1 && seqs["2"][0].first == 1 && seqs["2"][0].second == "GLY");

  // Also ensure EOF directly after a row still terminates cleanly.
  const std::string eofCif =
      "data_E\n"
      "loop_\n"
      "_entity_poly_seq.entity_id\n"
      "_entity_poly_seq.num\n"
      "_entity_poly_seq.mon_id\n"
      "1 1 MET";
  auto eofSeqs = lf::parseCifPolySeq(eofCif);
  assert(eofSeqs.size() == 1 && eofSeqs["1"][0].second == "MET");

  std::cout << "parseCifPolySeq adjacent loop_ tests passed\n";
  return 0;
}
