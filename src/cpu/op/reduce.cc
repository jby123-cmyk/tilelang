/*!
 * \file tl/cpu/op/reduce.cc
 * \brief CPU / LLVM implementation for tl.reduce lowering.
 *
 * Reuses the shared ReduceLowerer with serial AllReduce stubs.  With CPU
 * fragment layouts (single logical thread, replicate=1) cross-thread AllReduce
 * is skipped and LLVM RVV vectorizes the per-thread reduction loops.
 */

#include "backend/common/op/reduce.h"

#include "backend/common/target_utils.h"

#include <sstream>

namespace tvm {
namespace tl {

using namespace tirx;

namespace cpu {

struct Reduce : backend::ReduceLowerer<Reduce> {
  static bool SupportsFp16Bf16NanReduce(Target) { return false; }

  static int GetPreferedVectorizedSize(DataType dt, Target target) {
    if (!dt.is_scalar()) {
      return 1;
    }
    int bits = TargetLLVMVectorWidthBits(target);
    if (bits > 0 && dt.bits() > 0) {
      int vl = bits / dt.bits();
      return std::max(1, vl);
    }
    return 1;
  }

  static std::string MakeBatchAllReduce(std::string reducer,
                                        int reducing_threads, int scale,
                                        PrimExpr thread_offset, PrimExpr,
                                        int batch, int workspace_stride,
                                        Target) {
    std::stringstream ss;
    ss << "tl::AllReduce<" << reducer << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset << ", " << batch << ", "
       << workspace_stride << ">::run_batch";
    return ss.str();
  }

  static std::string MakeScalarAllReduce(std::string reducer,
                                         int reducing_threads, int scale,
                                         PrimExpr thread_offset, PrimExpr,
                                         Target) {
    std::stringstream ss;
    ss << "tl::AllReduce<" << reducer << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset << ">::run";
    return ss.str();
  }
};

} // namespace cpu

namespace {

bool MatchCPUReduceTarget(Target target) { return TargetIsCPU(target); }

bool RegisterCPUReduce() {
  RegisterReduceImpl(ReduceImpl{
      "cpu.Reduce",
      MatchCPUReduceTarget,
      cpu::Reduce::Lower,
  });
  return true;
}

const bool cpu_reduce_registered = RegisterCPUReduce();

} // namespace

} // namespace tl
} // namespace tvm
