"""Promote GPU shared / shared.dyn tiles to stack-backed local buffers on CPU."""

from __future__ import annotations

from tvm import ir as tvm_ir
from tvm import tirx
from tvm.tirx import AllocBuffer, BufferLoad, BufferStore, DeclBuffer, PrimFunc, Var
from tvm.tirx.stmt_functor import post_order_visit, substitute
from tvm.tirx.transform import prim_func_pass

_SHARED_SCOPES = frozenset({"shared", "shared.dyn"})


def _collect_shared_data_vars(stmt: tirx.Stmt) -> list[Var]:
    vars_: list[Var] = []
    seen: set[Var] = set()

    def visit(node: object) -> None:
        buf = None
        if isinstance(node, (BufferLoad, BufferStore)):
            buf = node.buffer
        elif isinstance(node, (DeclBuffer, AllocBuffer)):
            buf = node.buffer
        if buf is None or buf.scope() not in _SHARED_SCOPES:
            return
        if buf.data not in seen:
            seen.add(buf.data)
            vars_.append(buf.data)

    post_order_visit(stmt, visit)
    return vars_


def _promote_prim_func(func: PrimFunc) -> PrimFunc:
    shared_vars = _collect_shared_data_vars(func.body)
    if not shared_vars:
        return func

    var_remap: dict[Var, Var] = {}
    for old_data in shared_vars:
        ptr_type = old_data.type_annotation
        new_type = tvm_ir.PointerType(ptr_type.element_type, "local")
        var_remap[old_data] = Var(str(old_data.name), new_type)

    new_body = substitute(func.body, var_remap)
    return func.with_body(new_body)


def PromoteSharedToLocal():
    """Rewrite shared/shared.dyn buffer scopes to local for CPU/LLVM lowering."""

    def pass_fn(func: PrimFunc, mod, ctx) -> PrimFunc:
        del mod, ctx
        return _promote_prim_func(func)

    return prim_func_pass(pass_fn, opt_level=0, name="tl.cpu.PromoteSharedToLocal")
