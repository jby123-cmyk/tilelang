"""
Restructure elementwise parallel loop nests for CPU vectorization.

Background
----------
A multi-axis ``T.Parallel(M, N, ...)`` nest is an elementwise (SIMT) loop. On
GPU every point maps to a thread, so the full N-D parallelism is desirable. On
CPU there are no threads: TileLang fuses/flattens the nest into a single loop
whose per-row / per-column broadcast operands end up indexed with ``//`` and
``%`` of the fused iterator (e.g. ``row_max[i // N]``). Those non-affine indices
block LLVM's loop vectorizer, so the loop falls back to scalar ``flw`` / ``fsw``
element code even though the innermost axis is a clean, unit-stride span.

Two rewrites (CPU path only) turn these back into wide vector loops:

1. **Serialize outer axes.** Convert every parallel loop that *contains another
   parallel loop* into a serial loop, leaving only the innermost axis parallel
   (the CPU vector lane). ``kParallel -> kSerial`` never changes results.

2. **Hoist loop-invariant loads.** After (1) the innermost loop body may still
   read a fragment indexed only by the (now serial) outer axes — e.g.
   ``row_max[i]`` in ``acc[i, j] = f(acc[i, j], row_max[i])``. A fragment load
   left inside the vector loop keeps LLVM from vectorizing the body, so each
   such loop-invariant load is hoisted into a scalar ``Bind`` in the enclosing
   serial scope and referenced as a broadcast::

       for i in T.serial(M):
           t = row_max[i]                 # hoisted scalar load
           for j in T.Parallel(N):        # inner axis -> vector lane
               acc[i, j] = f(acc[i, j], t)

Both rewrites are correctness-preserving and CPU-only; GPU pipelines keep the
full N-D thread mapping untouched. This pass must run before ``LayoutInference``
so the surviving inner loop is what the fragment-layout inference partitions.

Loops carrying an explicit ``parallel_loop_layout`` annotation (author-chosen
layout, validated as a whole nest with matching ``InputDim``) or a
``reducer_info`` annotation (cross-lane reduction semantics) are left untouched.
"""

from __future__ import annotations

from tvm import tirx
from tvm.tirx import (
    Bind,
    BufferLoad,
    BufferStore,
    For,
    ForKind,
    PrimFunc,
    SeqStmt,
    Stmt,
    Var,
)
from tvm.tirx.stmt_functor import post_order_visit
from tvm.tirx.transform import prim_func_pass

# Annotations that pin a parallel nest's structure/semantics; see
# ``tilelang/language/loop.py`` (``parallel_loop_layout``) and
# ``tilelang/language/allocate.py`` (``reducer_info``).
_LAYOUT_ANNOTATION = "parallel_loop_layout"
_REDUCER_ANNOTATION = "reducer_info"


def _subtree_has_parallel(stmt: Stmt) -> bool:
    """True if ``stmt`` contains a parallel For anywhere below it."""
    found = False

    def visitor(node) -> None:
        nonlocal found
        if isinstance(node, For) and node.kind == ForKind.PARALLEL:
            found = True

    post_order_visit(stmt, visitor)
    return found


def _depends_on(expr, var: Var) -> bool:
    """True if ``expr`` references ``var``."""
    found = False

    def visitor(node) -> None:
        nonlocal found
        if isinstance(node, Var) and node.same_as(var):
            found = True

    post_order_visit(expr, visitor)
    return found


@tirx.functor.mutator
class _InvariantLoadHoister(tirx.PyStmtExprMutator):
    """Replace loads that don't depend on ``loop_var`` with hoisted scalars.

    Only rewrites loads in *value* position (a store's index expressions are
    left verbatim so ramp/stride analysis is unaffected). Collected ``binds``
    are emitted by the caller in the enclosing serial scope.
    """

    def __init__(self, loop_var: Var, counter_start: int):
        super().__init__()
        self.loop_var = loop_var
        self.binds: list[tuple[Var, object]] = []
        self._counter = counter_start

    def visit_buffer_load_(self, op: BufferLoad):
        if not any(_depends_on(idx, self.loop_var) for idx in op.indices):
            for var, val in self.binds:
                if val.same_as(op):
                    return var
            hoisted = Var(f"licm_{self._counter}", op.dtype)
            self._counter += 1
            self.binds.append((hoisted, op))
            return hoisted
        # Loop-varying load: keep as-is (indices drive vectorization).
        return op

    def visit_buffer_store_(self, op: BufferStore) -> Stmt:
        new_value = self.visit_expr(op.value)
        if new_value.same_as(op.value):
            return op
        return BufferStore(op.buffer, new_value, list(op.indices))


@tirx.functor.mutator
class _SerializeOuterParallelMutator(tirx.PyStmtExprMutator):
    """Demote non-innermost parallel loops to serial and hoist invariant loads."""

    def __init__(self):
        super().__init__()
        # >0 while inside an annotation-pinned nest that must stay verbatim.
        self._preserve_depth = 0
        self._licm_counter = 0

    @staticmethod
    def _rebuild(op: For, body: Stmt, kind: ForKind | None = None) -> For:
        return For(
            op.loop_var,
            op.min,
            op.extent,
            op.kind if kind is None else kind,
            body,
            op.thread_binding,
            op.annotations,
            op.step,
        )

    def _hoist_invariant_loads(self, loop: For) -> Stmt:
        """Pull ``loop``-invariant value loads out of the innermost loop body."""
        hoister = _InvariantLoadHoister(loop.loop_var, self._licm_counter)
        new_body = hoister.visit_stmt(loop.body)
        if not hoister.binds:
            return loop
        self._licm_counter = hoister._counter
        new_loop = self._rebuild(loop, new_body)
        stmts = [Bind(var, val) for var, val in hoister.binds]
        stmts.append(new_loop)
        return SeqStmt(stmts)

    def visit_for_(self, op: For) -> Stmt:
        is_pinned_parallel = op.kind == ForKind.PARALLEL and (
            _LAYOUT_ANNOTATION in op.annotations or _REDUCER_ANNOTATION in op.annotations
        )

        # Preserve annotation-pinned nests verbatim.
        if is_pinned_parallel:
            self._preserve_depth += 1
            new_body = self.visit_stmt(op.body)
            self._preserve_depth -= 1
            return self._rebuild(op, new_body)

        new_body = self.visit_stmt(op.body)
        rebuilt = self._rebuild(op, new_body)

        if self._preserve_depth > 0 or rebuilt.kind != ForKind.PARALLEL:
            return rebuilt

        # Outer parallel axis: serialize so only the innermost stays the lane.
        if _subtree_has_parallel(rebuilt.body):
            return self._rebuild(rebuilt, rebuilt.body, kind=ForKind.SERIAL)
        # Innermost parallel axis: hoist invariant loads so the body vectorizes.
        return self._hoist_invariant_loads(rebuilt)


def SerializeOuterParallel():
    """Serialize non-innermost parallel axes + hoist invariant loads (CPU path).

    Correctness-preserving and CPU-only; intended to run before
    ``LayoutInference`` in the CPU pass pipeline.

    Returns
    -------
    fpass : tvm.transform.Pass
        The result pass.
    """

    def pass_fn(func: PrimFunc, mod, ctx) -> PrimFunc:
        mutator = _SerializeOuterParallelMutator()
        return func.with_body(mutator.visit_stmt(func.body))

    return prim_func_pass(pass_fn, opt_level=0)
