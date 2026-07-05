"""RVV-oriented CPU GEMM: lane-major layouts + i,k,j vector-friendly loop nest.

Selected for ``target=llvm`` (see ``cpu/op/gemm/__init__.py`` and
``src/cpu/op/gemm.cc``).  Lowers ``T.gemm`` with the contraction axis ``k``
outside the vectorized ``N`` (``j``) dimension so LLVM emits ``vfmacc`` on the
output columns.  Because the ``j`` (output-``N``) axis is always the innermost
parallel loop, this handles the transposed forms (``transpose_A`` /
``transpose_B``) too — only the *indexing* into A/B changes, not the loop nest.
For ``transpose_B`` (e.g. FlashAttention's ``Q @ K^T``) the ``B[j, k]`` load is
column-strided; LLVM emits a strided/gather load for it, which keeps the hot
loop vectorized (``vfmacc.vv`` on the ``C[i, :]`` accumulator) rather than
degrading to a scalar dot-product with horizontal reductions.
"""

from __future__ import annotations

from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang import language as T
from tvm.target import Target
from tvm.ir import Range
from tvm import tirx

from tilelang.cpu.layout_utils import make_lane_major_fragment
from tilelang.utils.language import is_fragment


GEMM_INST_VECTOR = "cpu.vector"


class GemmVector(GemmBase):
    """LLVM/RVV GEMM: lane-major fragments + parallel-N / serial-K nest.

    The nest keeps the output-``N`` (``j``) axis innermost and parallel so LLVM
    vectorizes it in every transpose configuration:

        for i in serial(M):
          for k in serial(K):
            a_val = A[k, i] if trans_A else A[i, k]
            for j in parallel(N):
              C[i, j] += a_val * (B[j, k] if trans_B else B[k, j])

    Reordering the contraction to ``i, k, j`` is exact (each ``C[i, j]`` still
    accumulates over ``k`` in the same order), so numerics match the scalar
    ``i, j, k`` reference.
    """

    def infer_layout(self, target: Target, thread_nums: int):
        del target, thread_nums
        layouts = {}
        for buf in (self.A, self.B, self.C):
            if buf is not None and is_fragment(buf):
                layouts[buf] = make_lane_major_fragment(buf, lane_dim=-1)
        return layouts

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_var: tirx.Var,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        M, N, K = self.M, self.N, self.K
        A_buf = self.ARegion.buffer
        B_buf = self.BRegion.buffer
        C_buf = self.CRegion.buffer
        trans_A = self.trans_A
        trans_B = self.trans_B
        clear_accum = self.clear_accum
        accum_dtype = self.accum_dtype

        a0 = self.ARegion.region[0].min
        a1 = self.ARegion.region[1].min
        b0 = self.BRegion.region[0].min
        b1 = self.BRegion.region[1].min
        c0 = self.CRegion.region[0].min
        c1 = self.CRegion.region[1].min

        @T.prim_func
        def _gemm_vector() -> None:
            if clear_accum:
                T.clear(C_buf)
            for i in T.serial(M):
                for k in T.serial(K):
                    a_val = A_buf[a0 + (k if trans_A else i), a1 + (i if trans_A else k)]
                    for j in T.parallel(N):
                        C_buf[c0 + i, c1 + j] += T.cast(
                            a_val * B_buf[b0 + (j if trans_B else k), b1 + (k if trans_B else j)],
                            accum_dtype,
                        )

        return _gemm_vector
