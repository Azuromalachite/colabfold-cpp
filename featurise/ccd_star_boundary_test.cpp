#include "ccd.h"
#include <iostream>
#include <string>

int main() {
  using namespace lf;
  int failures = 0;
  auto expect = [&](bool ok, const char* name) {
    if (!ok) {
      std::cerr << "FAIL: " << name << '\n';
      ++failures;
    }
  };

  // 1. Next-line STAR keyword terminators (stop_, global_, save_) in cifValue & scanChemCompMeta.
  expect(cifValue("data_T\n_chem_comp.id\nstop_\n_chem_comp.id REAL\n", "_chem_comp.id") == "REAL",
         "cifValue next-line stop_ terminator");
  expect(cifValue("data_T\n_chem_comp.id\nglobal_\n_chem_comp.id REAL\n", "_chem_comp.id") == "REAL",
         "cifValue next-line global_ terminator");
  expect(cifValue("data_T\n_chem_comp.id\nsave_frame\nsave_\n_chem_comp.id REAL\n", "_chem_comp.id") == "REAL",
         "cifValue next-line save_ terminator");
  expect(cifValue("data_T\n_chem_comp.id\nstop_suffix\n", "_chem_comp.id") == "stop_suffix",
         "cifValue stop_suffix is a value");
  expect(cifValue("data_T\n_chem_comp.id\nglobal_suffix\n", "_chem_comp.id") == "global_suffix",
         "cifValue global_suffix is a value");
  expect(cifValue("data_T\n_chem_comp.id\n'stop_'\n", "_chem_comp.id") == "stop_",
         "cifValue quoted stop_ is a value");
  expect(scanChemCompMeta("data_T\n_chem_comp.id\nstop_\n_chem_comp.id REAL\n").code == "REAL",
         "scanChemCompMeta next-line stop_ terminator");
  expect(scanChemCompMeta("data_T\n_chem_comp.id\nglobal_\n_chem_comp.id REAL\n").code == "REAL",
         "scanChemCompMeta next-line global_ terminator");

  // 2. Same-line tag/keyword terminators in cifValue & scanChemCompMeta.
  expect(cifValue("data_T\n_chem_comp.id _other.tag val\n_chem_comp.id REAL\n", "_chem_comp.id") == "REAL",
         "cifValue same-line tag terminator");
  expect(cifValue("data_T\n_chem_comp.id stop_\n_chem_comp.id REAL\n", "_chem_comp.id") == "REAL",
         "cifValue same-line stop_ terminator");
  expect(cifValue("data_T\n_chem_comp.id loop_\n_chem_comp.id\nREAL\n", "_chem_comp.id") == "REAL",
         "cifValue same-line loop_ terminator");
  expect(cifValue("data_T\n_chem_comp.id '_other.tag'\n", "_chem_comp.id") == "_other.tag",
         "cifValue quoted tag-like value");
  expect(cifValue("data_T\n_chem_comp.id 'loop_'\n", "_chem_comp.id") == "loop_",
         "cifValue quoted loop_ value");
  {
    const auto m = scanChemCompMeta("data_T\n_chem_comp.id _chem_comp.type NON-POLYMER\n_chem_comp.id REAL\n");
    expect(m.code == "REAL" && m.type == "NON-POLYMER", "scanChemCompMeta same-line tag terminator");
  }

  // 3. Same-line multiple scalar tag-value pairs and scalar after loop-body tokens on same line.
  expect(cifValue("data_T\n_chem_comp.type NON-POLYMER _chem_comp.id REAL\n", "_chem_comp.id") == "REAL",
         "cifValue same-line second scalar");
  expect(cifValue("data_T\n_other.note 'foo _chem_comp.id FAKE' _chem_comp.id REAL\n", "_chem_comp.id") == "REAL",
         "cifValue quoted decoy before same-line scalar");
  expect(cifValue("data_T\n_other.note val # _chem_comp.id FAKE\n_chem_comp.id REAL\n", "_chem_comp.id") == "REAL",
         "cifValue comment decoy before next-line scalar");
  expect(cifValue("data_T\nloop_\n_other.a\n_other.b\nv1 v2 _chem_comp.id REAL\n", "_chem_comp.id") == "REAL",
         "cifValue scalar after loop values on same line");
  {
    const auto m = scanChemCompMeta(
        "data_T\n_chem_comp.id TST _chem_comp.type 'D-saccharide' "
        "_chem_comp.mon_nstd_parent_comp_id GLC _chem_comp.one_letter_code G\n");
    expect(m.code == "TST" && m.type == "D-saccharide" && m.glycan && m.parent == "GLC" && m.oneLetter == "G",
           "scanChemCompMeta four scalars on one line");
  }

  // 4. DDL2 save_<name> ... save_ frames are skipped by cifValue, scanChemCompMeta, and loopViewOf.
  {
    const std::string withSave =
        "data_T\n"
        "save_dict_frame\n"
        "_chem_comp.id DECOY\n"
        "_chem_comp.type 'D-saccharide'\n"
        "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nX1 C\n"
        "save_\n"
        "_chem_comp.id REAL\n"
        "_chem_comp.type NON-POLYMER\n"
        "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nC1 C\n";
    expect(cifValue(withSave, "_chem_comp.id") == "REAL", "cifValue skips save_ frame");
    const auto m = scanChemCompMeta(withSave);
    expect(m.code == "REAL" && m.type == "NON-POLYMER" && !m.glycan, "scanChemCompMeta skips save_ frame");
    const auto atoms = loopViewOf(withSave, "_chem_comp_atom");
    expect(atoms.numRows() == 1 && atoms.cell(0, 0) == "C1", "loopViewOf skips save_ frame");
    const Component c = parseCcdComponent(withSave);
    expect(c.code == "REAL" && c.type == "NON-POLYMER" && !c.glycan && c.atoms.size() == 1 && c.atoms[0].name == "C1",
           "parseCcdComponent skips save_ frame");
  }

  // 5. Split _chem_comp loops fallback in cifValue & scanChemCompMeta.
  {
    const std::string splitLoops =
        "data_T\n"
        "loop_\n_chem_comp.name\n'My Ligand'\n"
        "loop_\n_chem_comp.id\n_chem_comp.type\nTST NON-POLYMER\n"
        "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nC1 C\n";
    expect(cifValue(splitLoops, "_chem_comp.id") == "TST", "cifValue split _chem_comp loops");
    const auto m = scanChemCompMeta(splitLoops);
    expect(m.code == "TST" && m.type == "NON-POLYMER", "scanChemCompMeta split _chem_comp loops");
    const Component c = parseCcdComponent(splitLoops);
    expect(c.code == "TST" && c.type == "NON-POLYMER" && c.atoms.size() == 1, "parseCcdComponent split _chem_comp loops");
  }

  // 6. loopViewOf mid-line STAR terminators in loop body and single-row scalar mode.
  {
    const std::string midLoopEnd =
        "data_T\n"
        "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
        "C1 C _chem_comp.id TST\n";
    const auto lv = loopViewOf(midLoopEnd, "_chem_comp_atom");
    expect(lv.numRows() == 1 && lv.cell(0, 0) == "C1" && lv.cell(0, 1) == "C",
           "loopViewOf stops loop body at mid-line tag");

    const std::string quotedTagCell =
        "data_T\n"
        "loop_\n_demo.k\n_demo.v\n"
        "'_chem_comp.id' 'stop_'\n";
    const auto qv = loopViewOf(quotedTagCell, "_demo");
    expect(qv.numRows() == 1 && qv.cell(0, 0) == "_chem_comp.id" && qv.cell(0, 1) == "stop_",
           "loopViewOf keeps quoted tag/keyword cells");

    const std::string singleSameLine =
        "data_T\n"
        "_chem_comp_atom.atom_id C1 _chem_comp_atom.type_symbol C _other.x 1\n";
    const auto sv = loopViewOf(singleSameLine, "_chem_comp_atom");
    expect(sv.columns.size() == 2 && sv.numRows() == 1 && sv.cell(0, 0) == "C1" && sv.cell(0, 1) == "C",
           "loopViewOf single-row scalars on same line");

    const std::string inlineAfterData =
        "data_T loop_ _chem_comp_atom.atom_id _chem_comp_atom.type_symbol C1 C _other.x 1\n";
    const auto dv = loopViewOf(inlineAfterData, "_chem_comp_atom");
    expect(dv.numRows() == 1 && dv.cell(0, 0) == "C1" && dv.cell(0, 1) == "C",
           "loopViewOf inline loop after data_ header");

    const std::string inlineAfterLoopBody =
        "data_T\nloop_\n_other.a\n1 loop_ _chem_comp_atom.atom_id _chem_comp_atom.type_symbol C2 N\n";
    const auto bv = loopViewOf(inlineAfterLoopBody, "_chem_comp_atom");
    expect(bv.numRows() == 1 && bv.cell(0, 0) == "C2" && bv.cell(0, 1) == "N",
           "loopViewOf inline loop after unrelated loop body value");

    const std::string inlineScalarAfterOther =
        "data_T\n_other.a 1 _chem_comp_atom.atom_id C3 _chem_comp_atom.type_symbol O\n";
    const auto ov = loopViewOf(inlineScalarAfterOther, "_chem_comp_atom");
    expect(ov.numRows() == 1 && ov.cell(0, 0) == "C3" && ov.cell(0, 1) == "O",
           "loopViewOf inline target scalars after unrelated scalar");

    const std::string emptyLoopStopThenSameTag =
        "data_T\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nstop_\n_chem_comp_atom.atom_id C9\n";
    const auto ev = loopViewOf(emptyLoopStopThenSameTag, "_chem_comp_atom");
    expect(ev.columns.size() == 2 && ev.numRows() == 0,
           "loopViewOf empty loop ended by stop_ before scalar tag of same category");
  }

  // 7. splitCifDataBlocks: data_ after closing ';', bare data_ ignored, malformed ';data_BBB' ignored.
  {
    const std::string semiData =
        "data_AAA\n_chem_comp.id AAA\n_chem_comp.name\n;hello\n; data_BBB\n_chem_comp.id BBB\n";
    const auto blocks = splitCifDataBlocks(semiData);
    expect(blocks.size() == 2 && cifValue(blocks[0], "_chem_comp.id") == "AAA" &&
           cifValue(blocks[1], "_chem_comp.id") == "BBB",
           "splitCifDataBlocks splits data_ following closing semicolon");

    const std::string badSemiData =
        "data_AAA\n_chem_comp.id AAA\n_chem_comp.name\n;hello\n;data_BBB\n_chem_comp.type NON-POLYMER\n";
    const auto bBad = splitCifDataBlocks(badSemiData);
    expect(bBad.size() == 1 && cifValue(bBad[0], "_chem_comp.id") == "AAA",
           "splitCifDataBlocks does not split malformed ;data_ without whitespace");

    const std::string bareData = "data_\n# ignore\ndata_REAL\n_chem_comp.id REAL\n";
    const auto b2 = splitCifDataBlocks(bareData);
    expect(b2.size() == 1 && cifValue(b2[0], "_chem_comp.id") == "REAL",
           "splitCifDataBlocks ignores bare data_");
  }

  // 8. Malformed closing ;token without whitespace must not parse bogus directives or escape save_ frames.
  {
    const std::string badCloseTag =
        "data_T\n_other.note\n;hello\n;_chem_comp.id FAKE\n_chem_comp.id REAL\n";
    expect(cifValue(badCloseTag, "_chem_comp.id") == "REAL",
           "cifValue ignores malformed ;_chem_comp.id without whitespace");
    expect(scanChemCompMeta(badCloseTag).code == "REAL",
           "scanChemCompMeta ignores malformed ;_chem_comp.id without whitespace");
    const std::string badCloseTagTarget =
        "data_T\n_chem_comp.type\n;NON-POLYMER\n;_chem_comp.id FAKE\n_chem_comp.id REAL\n";
    expect(scanChemCompMeta(badCloseTagTarget).code == "REAL",
           "scanChemCompMeta consistent on malformed ;_tag after target text field");

    const std::string badCloseSaveOpen =
        "data_T\n_other.note\n;hello\n;save_bogus\n_chem_comp.id REAL\n";
    expect(cifValue(badCloseSaveOpen, "_chem_comp.id") == "REAL",
           "cifValue ignores malformed ;save_bogus without whitespace");
    expect(scanChemCompMeta(badCloseSaveOpen).code == "REAL",
           "scanChemCompMeta ignores malformed ;save_bogus without whitespace");

    const std::string badCloseSaveEscape =
        "data_T\nsave_f\n_other.note\n;hello\n;save_\n_chem_comp.id DECOY\nsave_\n_chem_comp.id REAL\n";
    expect(cifValue(badCloseSaveEscape, "_chem_comp.id") == "REAL",
           "cifValue save_ frame not escaped by malformed ;save_");
    expect(scanChemCompMeta(badCloseSaveEscape).code == "REAL",
           "scanChemCompMeta save_ frame not escaped by malformed ;save_");

    const std::string badCloseLoopFallback =
        "data_T\nloop_\n_chem_comp.name\n;hello\n;loop_ _chem_comp.id FAKE\nloop_\n_chem_comp.id\nREAL\n";
    expect(cifValue(badCloseLoopFallback, "_chem_comp.id") == "REAL",
           "cifValue loop fallback ignores malformed ;loop_ without whitespace");
  }

  // 9. global_ terminates an unclosed save_ frame; single-line save_ and save_ between split loops work.
  {
    const std::string unclosedSaveGlobal =
        "data_T\nsave_f\n_chem_comp.id DECOY\nglobal_\n_chem_comp.id REAL\n"
        "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nC1 C\n";
    expect(cifValue(unclosedSaveGlobal, "_chem_comp.id") == "REAL",
           "cifValue global_ terminates unclosed save_ frame");
    expect(scanChemCompMeta(unclosedSaveGlobal).code == "REAL",
           "scanChemCompMeta global_ terminates unclosed save_ frame");
    const auto lv = loopViewOf(unclosedSaveGlobal, "_chem_comp_atom");
    expect(lv.numRows() == 1 && lv.cell(0, 0) == "C1",
           "loopViewOf global_ terminates unclosed save_ frame");

    const std::string singleLineSave =
        "data_T\nsave_f _chem_comp.id DECOY save_ _chem_comp.id REAL\n";
    expect(cifValue(singleLineSave, "_chem_comp.id") == "REAL",
           "cifValue single-line save_ frame");
    expect(scanChemCompMeta(singleLineSave).code == "REAL",
           "scanChemCompMeta single-line save_ frame");

    const std::string saveBetweenSplitLoops =
        "data_T\nloop_\n_chem_comp.name\n'My Ligand'\n"
        "save_mid\nloop_\n_chem_comp.id\nDECOY\nsave_\n"
        "loop_\n_chem_comp.id\n_chem_comp.type\nREAL NON-POLYMER\n";
    expect(cifValue(saveBetweenSplitLoops, "_chem_comp.id") == "REAL",
           "cifValue skips save_ frame between split _chem_comp loops");
    const auto m = scanChemCompMeta(saveBetweenSplitLoops);
    expect(m.code == "REAL" && m.type == "NON-POLYMER",
           "scanChemCompMeta skips save_ frame between split _chem_comp loops");
  }

  // 10. loopViewOf preserves unquoted multi-word single-row scalars and empty quoted scalars.
  {
    const std::string multiWord =
        "data_T\n_chem_comp.id MYL\n_chem_comp.type L-peptide linking\n_chem_comp.name ''\n";
    const auto lv = loopViewOf(multiWord, "_chem_comp");
    expect(lv.numRows() == 1 && lv.col("id") == 0 && lv.cell(0, 0) == "MYL" &&
           lv.col("type") == 1 && lv.cell(0, 1) == "L-peptide linking" &&
           lv.col("name") == 2 && lv.cell(0, 2).empty(),
           "loopViewOf preserves unquoted multi-word scalar and empty quoted scalar");

    const std::string multiWordInline =
        "data_T\n_chem_comp.type L-peptide linking _chem_comp.id MYL\n";
    const auto lv2 = loopViewOf(multiWordInline, "_chem_comp");
    expect(lv2.numRows() == 1 && lv2.cell(0, 0) == "L-peptide linking" && lv2.cell(0, 1) == "MYL",
           "loopViewOf stops multi-word scalar at following tag on same line");

    const std::string midQuoteJoin =
        "data_T\n_chem_comp.id TST\n_chem_comp.name foo 'bar' baz\n";
    const auto lv3 = loopViewOf(midQuoteJoin, "_chem_comp");
    expect(lv3.numRows() == 1 && lv3.col("name") == 1 && lv3.cell(0, 1) == "foo bar baz",
           "loopViewOf keeps trailing tokens after embedded quoted token in single-row scalar");

    const std::string midTermSave =
        "data_T\n_chem_comp.id TST\n'stray' save_frame\n_chem_comp.type DECOY\nsave_\n_chem_comp.type REAL\n";
    const auto lv4 = loopViewOf(midTermSave, "_chem_comp");
    expect(lv4.numRows() == 1 && lv4.columns.size() == 1 && lv4.col("id") == 0 && lv4.cell(0, 0) == "TST",
           "loopViewOf stops single-row mode at mid-line save_ terminator after stray token");

    const std::string midTermTag =
        "data_T\n_chem_comp.id TST\n'stray' _other.x 1\n_chem_comp.type DECOY\n";
    const auto lv5 = loopViewOf(midTermTag, "_chem_comp");
    expect(lv5.numRows() == 1 && lv5.columns.size() == 1 && lv5.col("id") == 0 && lv5.cell(0, 0) == "TST",
           "loopViewOf stops single-row mode at mid-line _other tag after stray token");
  }

  // 12. CRLF line endings, EOF without trailing newline, and 128-byte fast-skip boundary straddling.
  {
    const std::string crlf =
        "data_C1\r\nsave_f\r\n_chem_comp.id DECOY\r\nsave_\r\n"
        "_chem_comp.id REAL\r\n_chem_comp.name\r\n;line1\r\nline2\r\n;\r\n"
        "loop_\r\n_chem_comp_atom.atom_id\r\n_chem_comp_atom.type_symbol\r\nC1 C\r\n"
        "data_C2\r\n_chem_comp.id TWO";
    const auto blks = splitCifDataBlocks(crlf);
    expect(blks.size() == 2 && cifValue(blks[0], "_chem_comp.id") == "REAL" &&
           cifValue(blks[1], "_chem_comp.id") == "TWO",
           "CRLF and EOF-without-newline across splitCifDataBlocks and cifValue");
    const auto m = scanChemCompMeta(blks[0]);
    expect(m.code == "REAL", "CRLF scanChemCompMeta skips save_ frame");
    const auto lv = loopViewOf(blks[0], "_chem_comp_atom");
    expect(lv.numRows() == 1 && lv.cell(0, 0) == "C1" && lv.cell(0, 1) == "C",
           "CRLF loopViewOf parses atoms");
    const std::string eofSemi = "data_E\n_chem_comp.id\n;EOFVAL\n;";
    expect(cifValue(eofSemi, "_chem_comp.id") == "EOFVAL",
           "cifValue semicolon text field closed at EOF without trailing newline");
    const std::string eofLoop = "data_E\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nC1 C";
    const auto elv = loopViewOf(eofLoop, "_chem_comp_atom");
    expect(elv.numRows() == 1 && elv.cell(0, 0) == "C1" && elv.cell(0, 1) == "C",
           "loopViewOf row at EOF without trailing newline");

    for (size_t pad = 115; pad <= 135; ++pad) {
      std::string filler = "data_W\n";
      while (filler.size() < pad) filler += "x";
      filler += "\n";
      const std::string winTag = filler + "_chem_comp.id HIT\n";
      expect(cifValue(winTag, "_chem_comp.id") == "HIT", "128-byte window boundary scalar tag");
      expect(scanChemCompMeta(winTag).code == "HIT", "128-byte window boundary scanChemCompMeta");
      const std::string winLoop = filler + "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nC1 C\n";
      const auto wlv = loopViewOf(winLoop, "_chem_comp_atom");
      expect(wlv.numRows() == 1 && wlv.cell(0, 0) == "C1", "128-byte window boundary loopViewOf");
      const std::string winSave = filler + "save_f\n_chem_comp.id DECOY\nsave_\n_chem_comp.id AFTER\n";
      expect(cifValue(winSave, "_chem_comp.id") == "AFTER", "128-byte window boundary save_ frame");
      const std::string winSemi = filler + ";\n_chem_comp.id DECOY\n;\n_chem_comp.id REAL\n";
      expect(cifValue(winSemi, "_chem_comp.id") == "REAL", "128-byte window boundary semicolon field");
    }
  }

  // 11. Semicolon-dense mmCIF regression (verifies O(N) windowed scanning across all STAR skippers).
  {
    std::string dense = "data_DENSE\nloop_\n_other.kind\n_other.desc\n";
    dense.reserve(500000);
    for (int i = 0; i < 16000; ++i) {
      dense += "SMILES\n;desc_";
      dense += std::to_string(i);
      dense += "\n;\n";
    }
    dense += "_chem_comp.id TARGET\n_chem_comp.type NON-POLYMER\n"
             "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nC1 C\n";
    expect(cifValue(dense, "_chem_comp.id") == "TARGET",
           "cifValue handles semicolon-dense block");
    expect(scanChemCompMeta(dense).code == "TARGET",
           "scanChemCompMeta handles semicolon-dense block");
    const auto lv = loopViewOf(dense, "_chem_comp_atom");
    expect(lv.numRows() == 1 && lv.cell(0, 0) == "C1",
           "loopViewOf handles semicolon-dense block");
    const auto blks = splitCifDataBlocks(dense);
    expect(blks.size() == 1 && cifValue(blks[0], "_chem_comp.id") == "TARGET",
           "splitCifDataBlocks handles semicolon-dense block");

    std::string denseSave = "data_DSAVE\nsave_f\nloop_\n_other.desc\n";
    denseSave.reserve(400000);
    for (int i = 0; i < 16000; ++i) {
      denseSave += ";save_";
      denseSave += std::to_string(i);
      denseSave += "\n;\n";
    }
    denseSave += "save_\n_chem_comp.id AFTER_SAVE\n";
    expect(cifValue(denseSave, "_chem_comp.id") == "AFTER_SAVE",
           "ccdSkipSaveFrame handles semicolon-dense save_ frame");
  }

  if (failures != 0) {
    std::cerr << "ccd_star_boundary_test: " << failures << " failures\n";
    return 1;
  }
  std::cout << "ccd_star_boundary_test: ok\n";
  return 0;
}
