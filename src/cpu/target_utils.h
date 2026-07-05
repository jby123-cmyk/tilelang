/*!
 * \file tl/cpu/target_utils.h
 * \brief CPU target attribute helpers.
 */

#ifndef TVM_TL_CPU_TARGET_UTILS_H_
#define TVM_TL_CPU_TARGET_UTILS_H_

#include <tvm/target/target.h>

namespace tvm {
namespace tl {

bool TargetIsCPU(Target target);

/*! \brief True when target is llvm with the RISC-V V extension (RVV). */
bool TargetIsLLVMRVV(Target target);

/*! \brief LLVM vector register width in bits (VLEN), e.g. 4096 for +zvl4096b. */
int TargetLLVMVectorWidthBits(Target target);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_CPU_TARGET_UTILS_H_
