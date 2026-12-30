/* Regression tests for correctness & validation fixes in featurise/af2_weights.h:
 *   1. Rank >= 3 left_single/right_single/preprocess_1d slice uses row-0 srcStride
 *      instead of shape[1].
 *   2. Absent structureModule section is skipped cleanly instead of throwing in IPA bias synthesis.
 *   3. Fused triangle_multiplication views validate rightTensor shape == leftTensor shape.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -I. -Ifeaturise \
 *     featurise/af2_weights_safety_test.cpp -o /tmp/af2w_s && /tmp/af2w_s
 */
#include "af2_weights.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  // 1. Rank-3 [22, 64, 4] left_single/weights must slice at row-0 offset 256 (not shape[1] == 64).
  {
    lf::weights::Shapes shapes;
    shapes.shape["ls_w"] = {22, 64, 4};
    const std::vector<lf::weights::Af2Leaf> leaves = {
        {"embedding", "left_single/weights", "ls_w"},
    };
    const auto lines = lf::weights::af2LeafLines(leaves, shapes, false);
    require(!lines.empty(), "expected emitted weight line");
    // Format: p <key> <elems> v 3 21 64 4 0 256 4 1 ls_w <off> 256 4 1
    require(lines[0].find("ls_w 256 256 4 1") != std::string::npos,
            ("rank-3 slice offset must be 256 (row-0 stride), got: " + lines[0]).c_str());
  }
  std::printf("PASS af2_weights rank-3 slice offset\n");

  // 2. Wholly absent structureModule section must be skipped cleanly without throwing in IPA bias synthesis.
  {
    lf::weights::Shapes shapes;
    shapes.shape["emb_w"] = {21, 64};
    const std::vector<lf::weights::Af2Leaf> leaves = {
        {"embedding", "left_single/weights", "emb_w"},
        {"structureModule", "fold_iteration/invariant_point_attention/q_scalar_projection/weights", "missing_q_w"},
    };
    const auto lines = lf::weights::af2LeafLines(leaves, shapes, true);
    require(!lines.empty(), "absent structureModule must succeed cleanly");
  }
  std::printf("PASS af2_weights absent structureModule section\n");

  // 3. Fused triangle_multiplication views must reject mismatched rightTensor shape.
  {
    lf::weights::Shapes shapes;
    shapes.shape["lp"] = {128, 64};
    shapes.shape["rp"] = {1, 1};
    const std::vector<lf::weights::Af2Leaf> leaves = {
        {"evoformerStack", "triangle_multiplication_outgoing/left_projection/weights", "lp"},
        {"evoformerStack", "triangle_multiplication_outgoing/right_projection/weights", "rp"},
    };
    bool caught = false;
    try {
      (void)lf::weights::af2LeafLines(leaves, shapes, true);
    } catch (const std::runtime_error&) {
      caught = true;
    }
    require(caught, "mismatched left/right projection shapes must throw");
  }
  std::printf("PASS af2_weights fused right-half shape validation\n");
  return 0;
}
