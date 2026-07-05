from __future__ import annotations

from tilelang.tileop.gemm.registry import register_gemm_impl
from .gemm_scalar import GEMM_INST_SCALAR, GemmScalar
from .gemm_vector import GEMM_INST_VECTOR, GemmVector


def _match_c_scalar(target) -> bool:
    return target.kind.name == "c"


def _match_llvm_vector(target) -> bool:
    return target.kind.name == "llvm"


register_gemm_impl("cpu.scalar", GEMM_INST_SCALAR, _match_c_scalar, GemmScalar)
register_gemm_impl("cpu.vector", GEMM_INST_VECTOR, _match_llvm_vector, GemmVector)
