// Standalone regression test for indented semicolon tokens in rfd4p/featurise/cif.h (tokenize & parseBlock).
// Build and run from repository root:
//   g++ -O2 -std=c++20 -fsanitize=address,undefined rfd4p/featurise/cif_indented_semicolon_test.cpp -o cif_indented_semicolon_test && ./cif_indented_semicolon_test
#include <cif.h>
#include <cassert>
#include <cstdio>
#include <string>

int main() {
  // Per mmCIF/STAR 1.1, ';' starts a multiline text field ONLY at column 0.
  // Horizontal whitespace before ';' makes it a normal unquoted token.
  const std::string doc =
      "data_test\n"
      "_entry.id\n"
      "  ;1ABC\n"
      "_atom_site.id 1\n";

  // 1. Streaming parseBlock() must NOT treat indented ';1ABC' as an unterminated multiline block
  //    that silently truncates the rest of the file.
  {
    const auto block = rfd4p::cif::parseBlock(doc);
    assert(block.count("entry") == 1);
    assert(block.at("entry").count("id") == 1);
    assert(block.at("entry").at("id").size() == 1);
    assert(block.at("entry").at("id")[0] == ";1ABC");
    assert(block.count("atom_site") == 1);
    assert(block.at("atom_site").at("id").size() == 1);
    assert(block.at("atom_site").at("id")[0] == "1");
  }

  // 2. tokenize() must also treat indented ';1ABC' as a plain token, while column-0 ';' still parses multiline text.
  {
    const auto toks = rfd4p::cif::tokenize(doc, /*strict=*/true);
    assert(toks.size() == 5);
    assert(toks[2].value == ";1ABC" && !toks[2].quoted);
    assert(toks[4].value == "1");
  }

  // 3. Indented semicolon inside a loop_ row (exercising fast-row bailout to nextToken) must parse cleanly.
  {
    const std::string loopDoc =
        "data_loop\n"
        "loop_\n"
        "_item.k\n"
        "_item.v\n"
        "a 1\n"
        "  ;b 2\n"
        "c 3\n";
    const auto block = rfd4p::cif::parseBlock(loopDoc);
    assert(block.at("item").at("k").size() == 3);
    assert(block.at("item").at("k")[0] == "a");
    assert(block.at("item").at("k")[1] == ";b");
    assert(block.at("item").at("k")[2] == "c");
    assert(block.at("item").at("v")[1] == "2");
  }

  // 4. Column-0 semicolon multiline text field still works as expected.
  {
    const std::string multi =
        "data_multi\n"
        "_entity.pdbx_description\n"
        ";line one\n"
        "line two\n"
        ";\n"
        "_entry.id 2XYZ\n";
    const auto block = rfd4p::cif::parseBlock(multi);
    assert(block.at("entity").at("pdbx_description")[0] == "line one\nline two");
    assert(block.at("entry").at("id")[0] == "2XYZ");
  }

  std::printf("cif_indented_semicolon_test: ok\n");
  return 0;
}
