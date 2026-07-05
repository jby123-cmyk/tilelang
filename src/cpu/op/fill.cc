/*!
 * \file tl/cpu/op/fill.cc
 * \brief CPU implementation for tl.fill lowering.
 */

#include "op/fill.h"

#include "backend/common/op/fill.h"
#include "backend/common/target_utils.h"

namespace tvm {
namespace tl {

namespace cpu {

struct Fill {
  static Stmt Lower(const FillNode &op, const LowerArgs &T,
                    arith::Analyzer *analyzer) {
    // Reuse the shared fill lowerer: supports local.fragment (FlashAttention
    // accumulators), shared, local, and global scopes with vectorization.
    return backend::Fill::Lower(op, T, analyzer);
  }
};

} // namespace cpu

namespace {

bool MatchCPUFillTarget(Target target) { return TargetIsCPU(target); }

bool RegisterCPUFill() {
  RegisterFillImpl(FillImpl{
      "cpu.Fill",
      MatchCPUFillTarget,
      cpu::Fill::Lower,
  });
  return true;
}

const bool cpu_fill_registered = RegisterCPUFill();

} // namespace

} // namespace tl
} // namespace tvm
