/*!
 * \file tl/cpu/op/copy.cc
 * \brief CPU implementation for tl.copy lowering.
 */

#include "op/copy.h"

#include "backend/common/target_utils.h"
#include "layout/layout.h"
#include "op/utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace cpu {

struct Copy {
  static LayoutMap InferLayout(const CopyNode &op, const LayoutInferArgs &T,
                               InferLevel level) {
    if (level >= InferLevel::kStrict) {
      return {};
    }
    // Propagate fragment layouts for dtype casts / copies (e.g. acc_s ->
    // acc_s_cast in FlashAttention).  Without this LayoutInference fails because
    // CPU copy otherwise returns {}.
    LayoutMap result;
    if (IsFragmentBuffer(op.dst) && T.layout_map.count(op.src) &&
        !T.layout_map.count(op.dst)) {
      result.Set(op.dst, T.layout_map[op.src]);
    }
    return result;
  }

  static Stmt Lower(const CopyNode &op, const LowerArgs &T,
                    arith::Analyzer *analyzer) {
    return LowerNormalCopy(op, T, analyzer);
  }
};

} // namespace cpu

namespace {

bool MatchCPUCopyTarget(Target target) { return TargetIsCPU(target); }

bool RegisterCPUCopy() {
  RegisterCopyImpl(CopyImpl{
      "cpu.Copy",
      MatchCPUCopyTarget,
      100,
      cpu::Copy::InferLayout,
      cpu::Copy::Lower,
  });
  return true;
}

const bool cpu_copy_registered = RegisterCPUCopy();

} // namespace

} // namespace tl
} // namespace tvm
