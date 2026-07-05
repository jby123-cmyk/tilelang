"""CPU / LLVM fragment layout helpers for TileLang tile ops.

GPU kernels use warp/MMA fragment layouts (``make_mma_store_layout``, swizzled
shared layouts).  The CPU/LLVM path needs explicit fragment layouts so
``LayoutInference`` can lower ``T.gemm``, ``T.reduce_*``, and fragment
``T.copy`` ops.

For RVV we use a **single logical thread** (``replicate=1``) and let LLVM's
``VectorizeLoop`` pass + the RVV backend emit ``vle``/``vfmacc``/``vfred*`` on
the innermost contiguous loops.  This matches the Stage-1 demo strategy while
unblocking fragment-based kernels (FlashAttention).
"""

from __future__ import annotations

from tilelang._typing import BufferLikeType
from tilelang.layout import Fragment
from tilelang.layout.swizzle import _get_buffer_info, make_fully_replicated_layout_fragment
from tilelang.utils.language import is_fragment


def cpu_logical_threads() -> int:
    """Logical thread count for CPU fragment layouts.

  One owner per fragment tile; physical ``T.Kernel`` thread bindings are
  lowered separately and LLVM vectorizes across the RVV lanes.
  """
    return 1


def make_cpu_fragment_layout(buffer: BufferLikeType, threads: int | None = None) -> Fragment:
    """Fully-replicated fragment layout safe for CPU ``LayoutInference``."""
    if threads is None:
        threads = cpu_logical_threads()
    return make_fully_replicated_layout_fragment(buffer, threads)


def infer_fragment_operand_layouts(
    operands: list[BufferLikeType],
    *,
    threads: int | None = None,
) -> dict:
    """Return ``{buffer: Fragment}`` for every ``local.fragment`` operand."""
    layouts = {}
    for buf in operands:
        if buf is not None and is_fragment(buf):
            layouts[buf] = make_cpu_fragment_layout(buf, threads)
    return layouts


def make_lane_major_fragment(buffer: BufferLikeType, lane_dim: int = -1) -> Fragment:
    """Lane-major fragment: the last (or ``lane_dim``) axis is the RVV lane axis.

    Maps every element to logical thread 0 with a dense row-major local index so
    reductions along the lane dimension compile to unit-stride RVV loops.
    """
    _, shape, _ = _get_buffer_info(buffer)
    ndim = len(shape)
    if ndim == 0:
        raise ValueError("make_lane_major_fragment requires at least 1D shape")
    if lane_dim < 0:
        lane_dim = ndim - 1

    strides = [1] * ndim
    for d in range(ndim - 2, -1, -1):
        strides[d] = strides[d + 1] * int(shape[d + 1])

    def forward_thread_fn(*vars):
        return 0

    def forward_index_fn(*vars):
        idx = vars[0] * strides[0]
        for d in range(1, ndim):
            idx = idx + vars[d] * strides[d]
        return idx

    return Fragment(
        list(shape),
        forward_thread_fn=forward_thread_fn,
        forward_index_fn=forward_index_fn,
        replicate=1,
    )
