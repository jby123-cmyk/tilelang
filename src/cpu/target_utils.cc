/*!
 * \file tl/cpu/target_utils.cc
 * \brief CPU target attribute helpers.
 */

#include "cpu/target_utils.h"

#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

#include "dlpack/dlpack.h"

namespace tvm {
namespace tl {

bool TargetIsCPU(Target target) {
  return target->GetTargetDeviceType() == kDLCPU;
}

bool TargetIsLLVMRVV(Target target) {
  if (!target.defined() || target->GetTargetDeviceType() != kDLCPU) {
    return false;
  }
  if (target->kind->name != "llvm") {
    return false;
  }
  static auto target_has_feature_fn =
      tvm::ffi::Function::GetGlobalRequired("target.target_has_feature");
  return target_has_feature_fn("v", target).cast<bool>();
}

int TargetLLVMVectorWidthBits(Target target) {
  if (!target.defined()) {
    return 128;
  }
  static auto llvm_get_vector_width_fn =
      tvm::ffi::Function::GetGlobalRequired("target.llvm_get_vector_width");
  return llvm_get_vector_width_fn(target).cast<int>();
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.TargetIsCPU",
                        [](Target target) { return TargetIsCPU(target); });
  refl::GlobalDef().def("tl.TargetIsLLVMRVV",
                        [](Target target) { return TargetIsLLVMRVV(target); });
  refl::GlobalDef().def("tl.TargetLLVMVectorWidthBits", [](Target target) {
    return TargetLLVMVectorWidthBits(target);
  });
}

} // namespace tl
} // namespace tvm
