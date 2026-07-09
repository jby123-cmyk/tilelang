"""Print TIR after LowerTileOp and after the full CPU pipeline."""
from tilelang import language as T
from tilelang import tvm
import tilelang as tl
from tilelang.cpu.pipeline import CPUPassPipelineBody
from tvm import tirx
from tilelang.cpu.layout_utils import make_cpu_fragment_layout

# AraXL-style RVV target (same knobs as nano-vllm rvv_lower.py)
TARGET = tvm.target.Target({
    "kind": "llvm",
    "mtriple": "riscv64-unknown-elf",
    "mattr": ["+v", "+m", "+f", "+d", "+zvl4096b"],
    "vector-width": 4096,
})

FUNC_NAME = "reduce_sum_mini"


@T.prim_func
def reduce_sum_mini(
    A: T.Buffer((4, 128), "float32"),
    B: T.Buffer((4,), "float32"),
):
    with T.Kernel(1, threads=1):
        acc = T.alloc_fragment((4, 128), "float32")
        out = T.alloc_fragment((4,), "float32")
        T.annotate_layout({
            acc: make_cpu_fragment_layout(acc),
            out: make_cpu_fragment_layout(out),
        })
        T.copy(A, acc)
        T.reduce_sum(acc, out, dim=1)


def _source_mod():
    return tvm.IRModule.from_expr(reduce_sum_mini)


def _cpu_through_layout_inference(mod):
    """Run the CPU pipeline prefix required before LowerTileOp (see cpu/pipeline.py)."""
    mod = tirx.transform.BindTarget(TARGET)(mod)
    mod = tl.transform.MaterializeKernelLaunch(lower_thread_binding=False)(mod)
    mod = tl.transform.Simplify()(mod)
    mod = tl.transform.LayoutReducer()(mod)
    mod = tl.transform.IfStmtBinding()(mod)
    mod = tl.transform.Simplify()(mod)
    mod = tl.transform.LayoutInference()(mod)
    return mod


def main():
    import sys
    with TARGET:
        after_lower = tl.transform.LowerTileOp()(
            _cpu_through_layout_inference(_source_mod())
        )
    print("========== After LowerTileOp ==========", flush=True)
    print(after_lower[FUNC_NAME].script(), flush=True)

    with TARGET:
        after_pipeline = CPUPassPipelineBody(_source_mod(), TARGET)
    print("========== After full CPU pipeline ==========", flush=True)
    print(after_pipeline[FUNC_NAME].script(), flush=True)


if __name__ == "__main__":
    main()
