"""CPU llvm reduce correctness (Strategy A)."""
import tilelang
import tilelang.language as T
import tilelang.testing
import torch
from tilelang import tvm
from tilelang.cpu.layout_utils import make_cpu_fragment_layout
from tilelang.cpu.pipeline import CPUPassPipelineBody

tilelang.testing.set_random_seed()

M, N = 8, 128

RVV_TARGET = tvm.target.Target({
    "kind": "llvm",
    "mtriple": "riscv64-unknown-elf",
    "mattr": ["+v", "+m", "+f", "+d", "+zvl4096b"],
    "vector-width": 4096,
})


@T.prim_func
def reduce_sum_kernel(
    A: T.Buffer((M, N), "float32"),
    B: T.Buffer((M,), "float32"),
):
    with T.Kernel(1, threads=1):
        acc = T.alloc_fragment((M, N), "float32")
        out = T.alloc_fragment((M,), "float32")
        T.annotate_layout({
            acc: make_cpu_fragment_layout(acc),
            out: make_cpu_fragment_layout(out),
        })
        T.copy(A, acc)
        T.reduce_sum(acc, out, dim=1)
        T.copy(out, B)


def _cpu_through_layout_inference(mod, target):
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch(lower_thread_binding=False)(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.LayoutReducer()(mod)
    mod = tilelang.transform.IfStmtBinding()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.LayoutInference()(mod)
    return mod


@tilelang.testing.requires_llvm
def test_cpu_reduce_sum_rvv_shape():
    # Numeric check on *host* llvm (same CPU tile-op path as RVV; runnable on x86).
    # RVV riscv64 is cross-compile only — see nano-vllm rvv_lower.py numeric_check_*.
    prog = tilelang.compile(
        reduce_sum_kernel,
        target="llvm",
        out_idx=[1],
        execution_backend="tvm_ffi",
    )
    a = torch.randn(M, N, dtype=torch.float32)
    b = prog(a)
    torch.testing.assert_close(b, a.sum(dim=1), rtol=1e-5, atol=1e-5)

    # Strategy A M1: inner reduce axis is serial (not unrolled) on the RVV target.
    source = tvm.IRModule.from_expr(reduce_sum_kernel)
    with RVV_TARGET:
        after_lower = tilelang.transform.LowerTileOp()(
            _cpu_through_layout_inference(source, RVV_TARGET)
        )
    tir = after_lower["reduce_sum_kernel"].script()
    assert "T.unroll(128" not in tir
    # Strategy B: packed vector reduce along the inner axis.
    assert "float32x" in tir or "Ramp(" in tir

    # Full pipeline smoke (no execution).
    with RVV_TARGET:
        CPUPassPipelineBody(source, RVV_TARGET)
