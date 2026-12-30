"""Unified Kova source code generator for lowered Quint models.

Generates a self-contained Kova package (kova.toml, src/main.kova, src/model.test.kova) with:
  - Checked i64 arithmetic (overflow, div/mod-by-zero, I64_MIN/-1, ipow traps in debug & release)
  - Arbitrary recursive bounded canonical collections (Set/List/Map with sorted canonical order,
    recursive structural `cmp` & `==`, stack-safe adaptive capacities, and compact inner storage)
  - Hygiene-safe struct fields (`c0, c1, ...` and `s0, s1, ...`; never collides with `f32`/`f64`)
  - Compact specialized pure helpers (`helper_<hid>`), whole-compound lazy `compound_ite`,
    and extracted fold functions (`eval_fold_<fid>`)
  - Exact hierarchical Squares RNG + per-lexical-`nondet` Pick1/PickCursor scheduler
  - Unified cached binary CLI supporting `--sim`, `--observation`, `--tests`, and `--replay`
  - Zero unused-code warnings by construction under `kova check`, `build --release`, `test --sanitize`
"""

from __future__ import annotations

import pathlib
import re
from typing import Any

from . import (
    DEFAULT_INNER_LIST_CAP,
    DEFAULT_INNER_SET_CAP,
    DEFAULT_LIST_CAP,
    DEFAULT_MAP_CAP,
    DEFAULT_MAX_CONTAINER_BYTES,
    DEFAULT_MAX_DEADLOCK_RETRIES,
    DEFAULT_NESTED_MAP_CAP,
    DEFAULT_SET_CAP,
    I64_MIN,
)
from .scheduler import (
    DOMAIN_HELPERS_KOVA,
    PICK1_KOVA,
    PICK_CURSOR_KOVA,
    RNG_STRUCT_KOVA,
    SQUARES_RNG_METHODS_KOVA,
    analyze_tree_usage,
    collect_pick_indices,
    tree_has_pick1,
    tree_has_set_of_maps,
)
from .types import (
    INT_T,
    ActionTree,
    CompoundInfo,
    CompoundRefT,
    ContainerInfo,
    Domain,
    Expr,
    ExprT,
    FoldDef,
    HelperDef,
    LeafT,
    ListT,
    LoweredModel,
    MapT,
    Plan,
    ScalarT,
    SetT,
    SlotSpec,
    TypeRegistry,
    Unsupported,
    ValT,
    is_total_expr,
    val_leaves,
)

MAX_EMIT_EXPR_VISITS = 150_000


def _i64_lit(v: int) -> str:
    if v == I64_MIN:
        return "(-9223372036854775807 - 1)"
    return f"i64({v})"


def _escape_kova_str(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")


class CodeEmitter:
    def __init__(
        self,
        model: LoweredModel,
        set_cap: int = DEFAULT_SET_CAP,
        list_cap: int = DEFAULT_LIST_CAP,
        map_cap: int = DEFAULT_MAP_CAP,
        nested_map_cap: int = DEFAULT_NESTED_MAP_CAP,
        inner_set_cap: int = DEFAULT_INNER_SET_CAP,
        inner_list_cap: int = DEFAULT_INNER_LIST_CAP,
        max_container_bytes: int = DEFAULT_MAX_CONTAINER_BYTES,
        max_deadlock_retries: int = DEFAULT_MAX_DEADLOCK_RETRIES,
    ) -> None:
        self.reg = TypeRegistry(
            set_cap=set_cap,
            list_cap=list_cap,
            map_cap=map_cap,
            nested_map_cap=nested_map_cap,
            inner_set_cap=inner_set_cap,
            inner_list_cap=inner_list_cap,
            max_container_bytes=max_container_bytes,
        )
        self.m = model
        self.max_deadlock_retries = max_deadlock_retries
        self.tmp_n = 0
        self.emit_visits = 0
        self.helpers: set[str] = set()

        # Demand-driven user helpers and folds
        self.pending_helpers: set[int] = set()
        self.done_helpers: set[int] = set()
        self.pending_folds: set[int] = set()
        self.done_folds: set[int] = set()
        self._fold_captures_cache: dict[int, tuple[tuple[str, Any], ...]] = {}
        self._expr_free_cache: dict[int, set[tuple[str, Any]]] = {}

        # Active expression emission context
        self.scopes: list[dict[Expr, str]] = [{}]
        self.rows: dict[tuple[str, int], tuple[str, ValT, bool]] = {}
        # maps ("row"|"list_row"|"map_val", tok) -> (var_name, elem_ty, is_container_row)
        self.accs: dict[int, tuple[str, ValT]] = {}
        self.locals: dict[int, tuple[str, ValT]] = {}
        self.helper_args: dict[tuple[int, int], tuple[str, ValT]] = {}
        self.picks: dict[int, str] = {}

        # Register all state slot types upfront so State layout is deterministic.
        for slot in self.m.slots:
            if not isinstance(slot.ty, ScalarT):
                self.reg.register_container(slot.ty)

    def _tmp(self, prefix: str = "v") -> str:
        self.tmp_n += 1
        return f"{prefix}{self.tmp_n}"

    def _line(self, buf: list[str], indent: int, text: str) -> None:
        buf.append("    " * indent + text)

    def _reset_ctx(self) -> None:
        self.scopes = [{}]
        self.rows = {}
        self.accs = {}
        self.locals = {}
        self.helper_args = {}
        self.picks = {}

    def _zero_leaf(self, ty: LeafT) -> str:
        if isinstance(ty, ScalarT):
            return "i64(0)"
        info = self.reg.register_container(ty)
        self.helpers.add(f"{info.cid}_empty")
        return f"empty_{info.cid}()"

    def _zero_val_type(self, ty: ValT) -> tuple[str, str]:
        """Return (kova_type, zero_expr) for a ValT (single leaf, Comp, or empty unit i64)."""
        leaves = val_leaves(ty)
        if len(leaves) == 0:
            return "i64", "i64(0)"
        if len(leaves) == 1:
            return self.reg.kova_type(leaves[0]), self._zero_leaf(leaves[0])
        cinfo = self.reg.register_compound(ty)
        self.helpers.add(f"{cinfo.cid}_empty")
        return cinfo.kova_type, f"empty_{cinfo.cid}()"

    def _val_kova_type(self, ty: ValT) -> str:
        leaves = val_leaves(ty)
        if len(leaves) == 0:
            return "i64"
        if len(leaves) == 1:
            return self.reg.kova_type(leaves[0])
        return self.reg.register_compound(ty).kova_type

    def _to_embedded(self, val_code: str, lf: LeafT) -> str:
        if isinstance(lf, ScalarT):
            return val_code
        info = self.reg.register_container(lf)
        if info.has_small:
            self.reg.small_needed.add(info.cid)
            self.helpers.add(f"{info.cid}_to_small")
            return f"({val_code}).to_small()"
        return val_code

    def _from_embedded(self, field_code: str, lf: LeafT) -> str:
        if isinstance(lf, ScalarT):
            return field_code
        info = self.reg.register_container(lf)
        if info.has_small:
            self.reg.small_needed.add(info.cid)
            self.helpers.add(f"{info.cid}_from_small")
            return f"({field_code}).from_small()"
        return field_code

    def _pack_container_row(
        self,
        info: ContainerInfo,
        leaf_exprs: tuple[Expr, ...],
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> str:
        if not info.leaves:
            return f"{info.row_type} {{ unit: 0 }}"
        parts: list[str] = []
        for j, (lf, e) in enumerate(zip(info.leaves, leaf_exprs)):
            v = self._emit_expr(e, buf, indent, state_var)
            parts.append(f"c{j}: {self._to_embedded(v, lf)}")
        return f"{info.row_type} {{ {', '.join(parts)} }}"

    def _pack_compound(
        self,
        ty: ValT,
        leaf_exprs: tuple[Expr, ...],
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> str:
        leaves = val_leaves(ty)
        if len(leaves) == 0:
            if len(leaf_exprs) == 1:
                return self._emit_expr(leaf_exprs[0], buf, indent, state_var)
            return "i64(0)"
        if len(leaves) == 1:
            return self._emit_expr(leaf_exprs[0], buf, indent, state_var)
        # Zero-copy pass-through when all leaves come verbatim in order from an existing compound var.
        first = leaf_exprs[0]
        n = len(leaf_exprs)
        if (
            first.op == "helper_param"
            and all(
                e.op == "helper_param"
                and e.args[0] == first.args[0]
                and e.args[1] == first.args[1]
                and e.args[2] == i
                for i, e in enumerate(leaf_exprs)
            )
        ):
            hid, pi = int(first.args[0]), int(first.args[1])
            if (hid, pi) in self.helper_args and self.helper_args[(hid, pi)][1] == ty:
                return self.helper_args[(hid, pi)][0]
        if (
            first.op == "fold_acc"
            and all(
                e.op == "fold_acc" and e.args[0] == first.args[0] and e.args[1] == i
                for i, e in enumerate(leaf_exprs)
            )
        ):
            tok = int(first.args[0])
            if tok in self.accs and self.accs[tok][1] == ty:
                return self.accs[tok][0]
        if (
            first.op == "local_leaf"
            and all(
                e.op == "local_leaf" and e.args[0] == first.args[0] and e.args[1] == i
                for i, e in enumerate(leaf_exprs)
            )
        ):
            tok = int(first.args[0])
            if tok in self.locals and self.locals[tok][1] == ty:
                return self.locals[tok][0]
        if (
            first.op in ("compound_get", "helper_get", "fold_get")
            and isinstance(first.args[0].ty, CompoundRefT)
            and first.args[0].ty.schema == ty
            and all(
                e.op == first.op and e.args[0] == first.args[0] and e.args[1] == i
                for i, e in enumerate(leaf_exprs)
            )
        ):
            return self._emit_expr(first.args[0], buf, indent, state_var)
        cinfo = self.reg.register_compound(ty)
        parts: list[str] = []
        for j, e in enumerate(leaf_exprs):
            v = self._emit_expr(e, buf, indent, state_var)
            parts.append(f"c{j}: {v}")
        return f"{cinfo.kova_type} {{ {', '.join(parts)} }}"

    def _emit_touch(self, val_code: str, ty: ExprT, buf: list[str], indent: int) -> None:
        if isinstance(ty, ScalarT):
            self.helpers.add("touch_i64")
            self._line(buf, indent, f"touch_i64({val_code})")
        elif isinstance(ty, CompoundRefT):
            leaves = val_leaves(ty.schema)
            if len(leaves) == 0:
                self.helpers.add("touch_i64")
                self._line(buf, indent, f"touch_i64({val_code})")
            elif len(leaves) == 1:
                self._emit_touch(val_code, leaves[0], buf, indent)
            else:
                cinfo = self.reg.register_compound(ty.schema)
                self.helpers.add(f"{cinfo.cid}_touch")
                self._line(buf, indent, f"({val_code}).touch()")
        else:
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_touch")
            self._line(buf, indent, f"({val_code}).touch()")

    # ---- Free-variable capture analysis for extracted folds & helpers ----

    def _expr_free(self, x: Any) -> set[tuple[str, Any]]:
        if isinstance(x, tuple):
            out: set[tuple[str, Any]] = set()
            for v in x:
                out.update(self._expr_free(v))
            return out
        if not isinstance(x, Expr):
            return set()
        eid = id(x)
        cached = self._expr_free_cache.get(eid)
        if cached is not None:
            return cached
        op = x.op
        a = x.args
        if op == "row_leaf":
            out = {("row", int(a[0]))}
        elif op == "list_row_leaf":
            out = {("list_row", int(a[0]))}
        elif op == "map_val_leaf":
            out = {("map_val", int(a[0]))}
        elif op == "fold_acc":
            out = {("fold_acc", int(a[0]))}
        elif op == "local_leaf":
            out = {("local", int(a[0]))}
        elif op in ("let_val", "compound_let"):
            out = self._expr_free(a[2]) | (self._expr_free(a[3]) - {("local", int(a[0]))})
        elif op == "helper_param":
            out = {("helper_param", (int(a[0]), int(a[1])))}
        elif op == "pick_index":
            out = {("pick_index", int(a[0]))}
        elif op == "fold_eval":
            out = set(self._fold_captures(int(a[0])))
        elif op in ("set_filter", "set_map", "set_flat_map", "set_forall", "set_exists", "map_by"):
            out = self._expr_free(a[0]) | (self._expr_free(a[2]) - {("row", int(a[1]))})
        elif op in ("list_select", "list_map"):
            out = self._expr_free(a[0]) | (self._expr_free(a[2]) - {("list_row", int(a[1]))})
        elif op == "map_set_by":
            out = (
                self._expr_free(a[0])
                | self._expr_free(a[1])
                | (self._expr_free(a[3]) - {("map_val", int(a[2]))})
            )
        else:
            out = self._expr_free(a)
        self._expr_free_cache[eid] = out
        return out

    def _fold_captures(self, fid: int) -> tuple[tuple[str, Any], ...]:
        cached = self._fold_captures_cache.get(fid)
        if cached is not None:
            return cached
        fd = self.m.folds[fid]
        row_kind = "list_row" if fd.op == "list_foldl" else "row"
        # Prevent cycle if somehow queried recursively (folds are acyclic by construction).
        self._fold_captures_cache[fid] = ()
        free = (
            self._expr_free(fd.coll)
            | self._expr_free(fd.init_leaves)
            | (self._expr_free(fd.body_leaves) - {(row_kind, fd.row_tok), ("fold_acc", fd.acc_tok)})
            | (self._expr_free(fd.sentinel_checks) - {(row_kind, fd.row_tok), ("fold_acc", fd.acc_tok)})
        )
        res = tuple(sorted(free, key=lambda item: (item[0], str(item[1]))))
        self._fold_captures_cache[fid] = res
        return res

    def _capture_kova_type(self, cap: tuple[str, Any]) -> tuple[str, ValT | None, bool]:
        """Return (kova_type, elem_val_ty, is_container_row)."""
        kind, tok = cap
        if kind == "pick_index":
            return "i64", None, False
        if kind == "helper_param":
            hid, pi = tok
            pt = self.m.helpers[hid].param_types[pi]
            return self._val_kova_type(pt), pt, False
        if kind == "fold_acc":
            at = self.m.acc_types[tok]
            return self._val_kova_type(at), at, False
        if kind == "local":
            lt = self.m.local_types[tok]
            return self._val_kova_type(lt), lt, False
        if kind == "row":
            et = self.m.row_types[("row", tok)]
            info = self.reg.register_container(SetT(et))
            return info.row_type, et, True
        if kind == "list_row":
            et = self.m.row_types[("list_row", tok)]
            info = self.reg.register_container(ListT(et))
            return info.row_type, et, True
        if kind == "map_val":
            vt = self.m.row_types[("map_val", tok)]
            return self._val_kova_type(vt), vt, False
        raise ValueError(f"unknown capture kind: {cap}")

    def _capture_arg_expr(self, cap: tuple[str, Any]) -> str:
        kind, tok = cap
        if kind == "pick_index":
            return self.picks[tok]
        if kind == "helper_param":
            return self.helper_args[tok][0]
        if kind == "fold_acc":
            return self.accs[tok][0]
        if kind == "local":
            return self.locals[tok][0]
        return self.rows[(kind, tok)][0]

    def _uses_row_tok(self, x: Any, kind: str, tok: int) -> bool:
        return (kind, tok) in self._expr_free(x)

    # ---- Expression Emission ----

    def _child_expr(self, e: Expr, buf: list[str], indent: int, state_var: str) -> str:
        self.scopes.append({})
        try:
            return self._emit_expr(e, buf, indent, state_var)
        finally:
            self.scopes.pop()

    def _emit_expr(self, e: Expr, buf: list[str], indent: int, state_var: str = "s") -> str:
        op = e.op
        a = e.args
        ty = e.ty

        # Direct zero-cost references (never bind redundant local aliases)
        if op == "const":
            return _i64_lit(int(a[0]))
        if op == "slot":
            slot: SlotSpec = a[0]
            return f"{state_var}.s{slot.index}"
        if op == "pick_index":
            return self.picks[int(a[0])]
        if op in ("row_leaf", "list_row_leaf", "map_val_leaf"):
            kind = "row" if op == "row_leaf" else ("list_row" if op == "list_row_leaf" else "map_val")
            tok, idx = int(a[0]), int(a[1])
            var_name, elem_ty, is_crow = self.rows[(kind, tok)]
            leaves = val_leaves(elem_ty)
            if is_crow:
                return self._from_embedded(f"{var_name}.c{idx}", leaves[idx])
            if len(leaves) == 1:
                return var_name
            return f"{var_name}.c{idx}"
        if op == "fold_acc":
            tok, idx = int(a[0]), int(a[1])
            var_name, acc_ty = self.accs[tok]
            leaves = val_leaves(acc_ty)
            return var_name if len(leaves) == 1 else f"{var_name}.c{idx}"
        if op == "local_leaf":
            tok, idx = int(a[0]), int(a[1])
            var_name, lty = self.locals[tok]
            leaves = val_leaves(lty)
            return var_name if len(leaves) == 1 else f"{var_name}.c{idx}"
        if op == "helper_param":
            hid, pi, idx = int(a[0]), int(a[1]), int(a[2])
            var_name, pt = self.helper_args[(hid, pi)]
            leaves = val_leaves(pt)
            return var_name if len(leaves) == 1 else f"{var_name}.c{idx}"
        if op == "set_empty":
            assert isinstance(ty, SetT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_empty")
            return f"empty_{info.cid}()"
        if op == "list_empty":
            assert isinstance(ty, ListT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_empty")
            return f"empty_{info.cid}()"
        if op == "map_empty":
            assert isinstance(ty, MapT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_empty")
            return f"empty_{info.cid}()"

        # Projection ops: delegate to cached underlying compound/row expression
        if op in ("compound_get", "helper_get", "fold_get"):
            base = self._emit_expr(a[0], buf, indent, state_var)
            return f"{base}.c{int(a[1])}"
        if op in ("set_at_leaf", "list_nth_leaf", "list_head_leaf"):
            base = self._emit_expr(a[0], buf, indent, state_var)
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            return self._from_embedded(f"{base}.c{int(a[1])}", ty)
        if op == "map_get_leaf":
            lookup_e: Expr = a[0]
            base = self._emit_expr(lookup_e, buf, indent, state_var)
            m_expr: Expr = lookup_e.args[0]
            assert isinstance(m_expr.ty, MapT)
            minfo = self.reg.register_container(m_expr.ty)
            leaf_idx = minfo.key_leaf_count + int(a[1])
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            return self._from_embedded(f"{base}.c{leaf_idx}", ty)

        # Scope-local CSE cache
        for scope in reversed(self.scopes):
            hit = scope.get(e)
            if hit is not None:
                return hit

        self.emit_visits += 1
        if self.emit_visits > MAX_EMIT_EXPR_VISITS:
            raise Unsupported(f"emitted expression size exceeds safe bound ({MAX_EMIT_EXPR_VISITS})")

        res = self._emit_expr_inner(e, buf, indent, state_var)
        self.scopes[-1][e] = res
        return res

    def _emit_expr_inner(self, e: Expr, buf: list[str], indent: int, state_var: str) -> str:
        op = e.op
        a = e.args
        ty = e.ty

        if op == "seq":
            eff_e, val_e = a[0], a[1]
            ev = self._emit_expr(eff_e, buf, indent, state_var)
            self._emit_touch(ev, eff_e.ty, buf, indent)
            return self._emit_expr(val_e, buf, indent, state_var)

        if op == "let_val":
            lid, lty, rhs_leaves, body_e = int(a[0]), a[1], a[2], a[3]
            used_in_body = ("local", lid) in self._expr_free(body_e)
            if used_in_body:
                rhs_code = self._pack_compound(lty, rhs_leaves, buf, indent, state_var)
                lvar = self._tmp("lv")
                lkty = self._val_kova_type(lty)
                self._line(buf, indent, f"let {lvar}: {lkty} = {rhs_code}")
                self.locals[lid] = (lvar, lty)
                self.scopes.append({})
                try:
                    res = self._emit_expr(body_e, buf, indent, state_var)
                finally:
                    self.scopes.pop()
                    del self.locals[lid]
                return res
            for re_e in rhs_leaves:
                if not re_e.quint_total:
                    ev = self._emit_expr(re_e, buf, indent, state_var)
                    self._emit_touch(ev, re_e.ty, buf, indent)
            return self._emit_expr(body_e, buf, indent, state_var)

        if op == "compound_let":
            assert isinstance(ty, CompoundRefT)
            lid, lty, rhs_leaves, body_leaves = int(a[0]), a[1], a[2], a[3]
            used_in_body = ("local", lid) in self._expr_free(body_leaves)
            if used_in_body:
                rhs_code = self._pack_compound(lty, rhs_leaves, buf, indent, state_var)
                lvar = self._tmp("lv")
                lkty = self._val_kova_type(lty)
                self._line(buf, indent, f"let {lvar}: {lkty} = {rhs_code}")
                self.locals[lid] = (lvar, lty)
                self.scopes.append({})
                try:
                    body_code = self._pack_compound(ty.schema, body_leaves, buf, indent, state_var)
                finally:
                    self.scopes.pop()
                    del self.locals[lid]
            else:
                for re_e in rhs_leaves:
                    if not re_e.quint_total:
                        ev = self._emit_expr(re_e, buf, indent, state_var)
                        self._emit_touch(ev, re_e.ty, buf, indent)
                body_code = self._pack_compound(ty.schema, body_leaves, buf, indent, state_var)
            v = self._tmp("clt")
            kty = self._val_kova_type(ty.schema)
            self._line(buf, indent, f"let {v}: {kty} = {body_code}")
            return v

        # ---- Pure Helper & Fold Calls ----
        if op == "helper_call":
            hid, arg_leaf_tuples = int(a[0]), a[1]
            self.pending_helpers.add(hid)
            hdef = self.m.helpers[hid]
            packed_args = [
                self._pack_compound(pt, a_leaves, buf, indent, state_var)
                for pt, a_leaves in zip(hdef.param_types, arg_leaf_tuples)
            ]
            v = self._tmp("hc")
            if hdef.uses_state:
                self._line(buf, indent, f"let {v} = {state_var}.helper_{hid}({', '.join(packed_args)})")
            elif packed_args and self._val_kova_type(hdef.param_types[0]) != "i64":
                self._line(buf, indent, f"let {v} = ({packed_args[0]}).helper_{hid}({', '.join(packed_args[1:])})")
            else:
                self._line(buf, indent, f"let {v} = helper_{hid}({', '.join(packed_args)})")
            return v

        if op == "fold_eval":
            fid = int(a[0])
            self.pending_folds.add(fid)
            fd = self.m.folds[fid]
            caps = self._fold_captures(fid)
            cap_args = [self._capture_arg_expr(c) for c in caps]
            v = self._tmp("fd")
            if fd.uses_state:
                self._line(buf, indent, f"let {v} = {state_var}.eval_fold_{fid}({', '.join(cap_args)})")
            elif caps and self._capture_kova_type(caps[0])[0] != "i64":
                self._line(buf, indent, f"let {v} = ({cap_args[0]}).eval_fold_{fid}({', '.join(cap_args[1:])})")
            else:
                self._line(buf, indent, f"let {v} = eval_fold_{fid}({', '.join(cap_args)})")
            return v

        # ---- Conditionals (leaf ite and whole-compound lazy compound_ite) ----
        if op == "ite":
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            cond = self._emit_expr(a[0], buf, indent, state_var)
            v = self._tmp("ifv")
            kty = self.reg.kova_type(ty)
            self._line(buf, indent, f"var {v}: {kty} = {self._zero_leaf(ty)}")
            self._line(buf, indent, f"if {cond} != 0 {{")
            tv = self._child_expr(a[1], buf, indent + 1, state_var)
            self._line(buf, indent + 1, f"{v} = {tv}")
            self._line(buf, indent, "} else {")
            fv = self._child_expr(a[2], buf, indent + 1, state_var)
            self._line(buf, indent + 1, f"{v} = {fv}")
            self._line(buf, indent, "}")
            return v

        if op == "compound_ite":
            assert isinstance(ty, CompoundRefT)
            cond = self._emit_expr(a[0], buf, indent, state_var)
            kty, zexpr = self._zero_val_type(ty.schema)
            v = self._tmp("cit")
            self._line(buf, indent, f"var {v}: {kty} = {zexpr}")
            self._line(buf, indent, f"if {cond} != 0 {{")
            self.scopes.append({})
            tv = self._pack_compound(ty.schema, a[1], buf, indent + 1, state_var)
            self.scopes.pop()
            self._line(buf, indent + 1, f"{v} = {tv}")
            self._line(buf, indent, "} else {")
            self.scopes.append({})
            fv = self._pack_compound(ty.schema, a[2], buf, indent + 1, state_var)
            self.scopes.pop()
            self._line(buf, indent + 1, f"{v} = {fv}")
            self._line(buf, indent, "}")
            return v

        # ---- Boolean & Arithmetic Ops ----
        if op in ("and", "or"):
            if not a:
                return "i64(1)" if op == "and" else "i64(0)"
            if len(a) == 1:
                return self._emit_expr(a[0], buf, indent, state_var)
            first = self._emit_expr(a[0], buf, indent, state_var)
            v = self._tmp("lg")
            self._line(buf, indent, f"var {v}: i64 = {first}")
            cond_str = "!= 0" if op == "and" else "== 0"
            for child in a[1:]:
                self._line(buf, indent, f"if {v} {cond_str} {{")
                cv = self._child_expr(child, buf, indent + 1, state_var)
                self._line(buf, indent + 1, f"{v} = {cv}")
                self._line(buf, indent, "}")
            return v

        if op == "implies":
            c = self._emit_expr(a[0], buf, indent, state_var)
            v = self._tmp("imp")
            self._line(buf, indent, f"var {v}: i64 = 1")
            self._line(buf, indent, f"if {c} != 0 {{")
            rhs = self._child_expr(a[1], buf, indent + 1, state_var)
            self._line(buf, indent + 1, f"{v} = {rhs}")
            self._line(buf, indent, "}")
            return v

        if op == "not":
            self.helpers.add("bit")
            x = self._emit_expr(a[0], buf, indent, state_var)
            return f"bit({x} == 0)"

        if op == "iuminus":
            x = self._emit_expr(a[0], buf, indent, state_var)
            return f"(i64(0) - {x})"

        if op == "idiv":
            self.helpers.add("checked_idiv")
            lhs = self._emit_expr(a[0], buf, indent, state_var)
            rhs = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("dv")
            self._line(buf, indent, f"let {v}: i64 = checked_idiv({lhs}, {rhs})")
            return v

        if op == "imod":
            self.helpers.add("checked_imod")
            lhs = self._emit_expr(a[0], buf, indent, state_var)
            rhs = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("md")
            self._line(buf, indent, f"let {v}: i64 = checked_imod({lhs}, {rhs})")
            return v

        if op == "ipow":
            self.helpers.add("checked_ipow")
            lhs = self._emit_expr(a[0], buf, indent, state_var)
            rhs = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("pw")
            self._line(buf, indent, f"let {v}: i64 = checked_ipow({lhs}, {rhs})")
            return v

        if op in ("max", "min"):
            lhs = self._emit_expr(a[0], buf, indent, state_var)
            rhs = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("mm")
            self._line(buf, indent, f"var {v}: i64 = {lhs}")
            cmp_op = ">" if op == "max" else "<"
            self._line(buf, indent, f"if {rhs} {cmp_op} {v} {{ {v} = {rhs} }}")
            return v

        if op in ("iadd", "isub", "imul", "eq", "igt", "igte", "ilt", "ilte"):
            lhs = self._emit_expr(a[0], buf, indent, state_var)
            rhs = self._emit_expr(a[1], buf, indent, state_var)
            sym = {
                "iadd": "+",
                "isub": "-",
                "imul": "*",
                "eq": "==",
                "igt": ">",
                "igte": ">=",
                "ilt": "<",
                "ilte": "<=",
            }[op]
            if op in ("iadd", "isub", "imul"):
                return f"({lhs} {sym} {rhs})"
            self.helpers.add("bit")
            return f"bit({lhs} {sym} {rhs})"

        # ---- Set Ops ----
        if op == "set_lit":
            assert isinstance(ty, SetT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_empty")
            if not a:
                return f"empty_{info.cid}()"
            self.helpers.add(f"{info.cid}_insert_mut")
            v = self._tmp("st")
            self._line(buf, indent, f"var {v}: {info.kova_type} = empty_{info.cid}()")
            for elem_leaves in a:
                r = self._pack_container_row(info, elem_leaves, buf, indent, state_var)
                self._line(buf, indent, f"{v}->insert_mut({r})")
            return v

        if op == "set_range":
            assert isinstance(ty, SetT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_empty")
            self.helpers.add(f"{info.cid}_insert_mut")
            lo = self._emit_expr(a[0], buf, indent, state_var)
            hi = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("sr")
            lo_v = self._tmp("lo")
            hi_v = self._tmp("hi")
            cur_v = self._tmp("cur")
            self._line(buf, indent, f"let {lo_v}: i64 = {lo}")
            self._line(buf, indent, f"let {hi_v}: i64 = {hi}")
            self._line(buf, indent, f"var {v}: {info.kova_type} = empty_{info.cid}()")
            self._line(buf, indent, f"if {lo_v} <= {hi_v} {{")
            self._line(buf, indent + 1, f"var {cur_v}: i64 = {lo_v}")
            self._line(buf, indent + 1, "for {")
            self._line(buf, indent + 2, f"{v}->insert_mut({info.row_type} {{ c0: {cur_v} }})")
            self._line(buf, indent + 2, f"if {cur_v} == {hi_v} {{ break }}")
            self._line(buf, indent + 2, f"{cur_v} = {cur_v} + 1")
            self._line(buf, indent + 1, "}")
            self._line(buf, indent, "}")
            return v

        if op == "set_tuples":
            assert isinstance(ty, SetT)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_insert_mut")
            src_infos: list[tuple[str, ContainerInfo, str]] = []
            for s_e in a:
                assert isinstance(s_e.ty, SetT)
                sinfo = self.reg.register_container(s_e.ty)
                sv = self._emit_expr(s_e, buf, indent, state_var)
                sname = self._tmp("tsrc")
                iname = self._tmp("ti")
                self._line(buf, indent, f"let {sname}: {sinfo.kova_type} = {sv}")
                src_infos.append((sname, sinfo, iname))
            out_v = self._tmp("tout")
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            for depth, (sname, _si, iname) in enumerate(src_infos):
                self._line(buf, indent + depth, f"for {iname} in 0..<{sname}.len {{")
            parts: list[str] = []
            col = 0
            for sname, sinfo, iname in src_infos:
                for f_idx, lf in enumerate(sinfo.leaves):
                    raw_f = self._from_embedded(f"{sname}.items[{iname}].c{f_idx}", lf)
                    parts.append(f"c{col}: {self._to_embedded(raw_f, out_info.leaves[col])}")
                    col += 1
            row_lit = f"{out_info.row_type} {{ {', '.join(parts)} }}" if parts else f"{out_info.row_type} {{ unit: 0 }}"
            self._line(buf, indent + len(src_infos), f"{out_v}->insert_mut({row_lit})")
            for depth in range(len(src_infos) - 1, -1, -1):
                self._line(buf, indent + depth, "}")
            return out_v

        if op == "set_powerset_mat":
            assert isinstance(ty, SetT) and isinstance(a[0].ty, SetT)
            base_info = self.reg.register_container(a[0].ty)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{base_info.cid}_empty")
            self.helpers.add(f"{base_info.cid}_insert_mut")
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_insert_mut")
            src = self._emit_expr(a[0], buf, indent, state_var)
            src_v = self._tmp("psrc")
            out_v = self._tmp("pout")
            lim_v = self._tmp("plim")
            m_v = self._tmp("pm")
            sub_v = self._tmp("psub")
            q_v = self._tmp("pq")
            self._line(buf, indent, f"let {src_v}: {base_info.kova_type} = {src}")
            self._line(buf, indent, f'if {src_v}.len > 5 {{ panic("quint-kova: materialized powerset exceeds bound") }}')
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            self._line(buf, indent, f"let {lim_v}: u64 = u64(1) << u64({src_v}.len)")
            self._line(buf, indent, f"for {m_v} in 0..<{lim_v} {{")
            self._line(buf, indent + 1, f"var {sub_v}: {base_info.kova_type} = empty_{base_info.cid}()")
            self._line(buf, indent + 1, f"for {q_v} in 0..<{src_v}.len {{")
            self._line(buf, indent + 2, f"if ({m_v} & (u64(1) << u64({q_v}))) != 0 {{")
            self._line(buf, indent + 3, f"{sub_v}->insert_mut({src_v}.items[{q_v}])")
            self._line(buf, indent + 2, "}")
            self._line(buf, indent + 1, "}")
            emb_sub = self._to_embedded(sub_v, out_info.leaves[0])
            self._line(buf, indent + 1, f"{out_v}->insert_mut({out_info.row_type} {{ c0: {emb_sub} }})")
            self._line(buf, indent, "}")
            return out_v

        if op == "set_contains":
            s_e, v_leaves = a
            assert isinstance(s_e.ty, SetT)
            info = self.reg.register_container(s_e.ty)
            self.helpers.add(f"{info.cid}_contains")
            sv = self._emit_expr(s_e, buf, indent, state_var)
            row = self._pack_container_row(info, v_leaves, buf, indent, state_var)
            v = self._tmp("ct")
            self._line(buf, indent, f"let {v}: i64 = ({sv}).contains({row})")
            return v

        if op in ("set_union", "set_exclude", "set_intersect", "set_subseteq"):
            assert isinstance(a[0].ty, SetT)
            info = self.reg.register_container(a[0].ty)
            method = op[4:]
            self.helpers.add(f"{info.cid}_{method}")
            s1 = self._emit_expr(a[0], buf, indent, state_var)
            s2 = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("so")
            self._line(buf, indent, f"let {v} = ({s1}).{method}({s2})")
            return v

        if op == "set_eq":
            assert isinstance(a[0].ty, SetT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add(f"{info.cid}_eq")
            self.helpers.add("bit")
            s1 = self._emit_expr(a[0], buf, indent, state_var)
            s2 = self._emit_expr(a[1], buf, indent, state_var)
            return f"bit(({s1}) == ({s2}))"

        if op == "set_size":
            sv = self._emit_expr(a[0], buf, indent, state_var)
            return f"i64(({sv}).len)"

        if op == "set_at":
            s_e, idx_e = a
            assert isinstance(s_e.ty, SetT)
            info = self.reg.register_container(s_e.ty)
            self.helpers.add(f"{info.cid}_at")
            sv = self._emit_expr(s_e, buf, indent, state_var)
            iv = self._emit_expr(idx_e, buf, indent, state_var)
            v = self._tmp("sa")
            if isinstance(ty, CompoundRefT):
                self._line(buf, indent, f"let {v}: {info.row_type} = ({sv}).at({iv})")
                return v
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            self._line(buf, indent, f"let {v} = {self._from_embedded(f'({sv}).at({iv}).c0', ty)}")
            return v

        if op == "set_get_only":
            s_e = a[0]
            assert isinstance(s_e.ty, SetT)
            info = self.reg.register_container(s_e.ty)
            sv = self._emit_expr(s_e, buf, indent, state_var)
            src_v = self._tmp("sg")
            self._line(buf, indent, f"let {src_v}: {info.kova_type} = {sv}")
            self._line(buf, indent, f'if {src_v}.len != 1 {{ panic("quint-kova: getOnlyElement requires singleton set") }}')
            if isinstance(ty, CompoundRefT):
                v = self._tmp("sgr")
                self._line(buf, indent, f"let {v}: {info.row_type} = {src_v}.items[0]")
                return v
            if not info.leaves:
                return "i64(0)"
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            v = self._tmp("sgv")
            self._line(buf, indent, f"let {v} = {self._from_embedded(f'{src_v}.items[0].c0', ty)}")
            return v

        if op == "set_filter":
            s_e, tok, pred = a[0], int(a[1]), a[2]
            assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None
            info = self.reg.register_container(s_e.ty)
            self.helpers.add(f"{info.cid}_empty")
            self.helpers.add(f"{info.cid}_insert_mut")
            src = self._emit_expr(s_e, buf, indent, state_var)
            src_v = self._tmp("fsrc")
            out_v = self._tmp("fout")
            idx_v = self._tmp("fi")
            row_v = self._tmp("frow")
            self._line(buf, indent, f"let {src_v}: {info.kova_type} = {src}")
            self._line(buf, indent, f"var {out_v}: {info.kova_type} = empty_{info.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            self._line(buf, indent + 1, f"let {row_v}: {info.row_type} = {src_v}.items[{idx_v}]")
            self.rows[("row", tok)] = (row_v, s_e.ty.elem, True)
            pv = self._child_expr(pred, buf, indent + 1, state_var)
            del self.rows[("row", tok)]
            self._line(buf, indent + 1, f"if {pv} != 0 {{ {out_v}->insert_mut({row_v}) }}")
            self._line(buf, indent, "}")
            return out_v

        if op == "set_map":
            s_e, tok, out_leaves = a[0], int(a[1]), a[2]
            assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None and isinstance(ty, SetT)
            in_info = self.reg.register_container(s_e.ty)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_insert_mut")
            src = self._emit_expr(s_e, buf, indent, state_var)
            src_v = self._tmp("msrc")
            out_v = self._tmp("mout")
            uses_row = self._uses_row_tok(out_leaves, "row", tok)
            idx_v = self._tmp("mi") if uses_row else "_"
            self._line(buf, indent, f"let {src_v}: {in_info.kova_type} = {src}")
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            if uses_row:
                row_v = self._tmp("mrow")
                self._line(buf, indent + 1, f"let {row_v}: {in_info.row_type} = {src_v}.items[{idx_v}]")
                self.rows[("row", tok)] = (row_v, s_e.ty.elem, True)
            self.scopes.append({})
            r_lit = self._pack_container_row(out_info, out_leaves, buf, indent + 1, state_var)
            self.scopes.pop()
            if uses_row:
                del self.rows[("row", tok)]
            self._line(buf, indent + 1, f"{out_v}->insert_mut({r_lit})")
            self._line(buf, indent, "}")
            return out_v

        if op == "set_flat_map":
            s_e, tok, body_e = a[0], int(a[1]), a[2]
            assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None and isinstance(ty, SetT)
            in_info = self.reg.register_container(s_e.ty)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_insert_mut")
            src = self._emit_expr(s_e, buf, indent, state_var)
            src_v = self._tmp("fmsrc")
            out_v = self._tmp("fmout")
            uses_row = self._uses_row_tok(body_e, "row", tok)
            idx_v = self._tmp("fmi") if uses_row else "_"
            self._line(buf, indent, f"let {src_v}: {in_info.kova_type} = {src}")
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            if uses_row:
                row_v = self._tmp("fmrow")
                self._line(buf, indent + 1, f"let {row_v}: {in_info.row_type} = {src_v}.items[{idx_v}]")
                self.rows[("row", tok)] = (row_v, s_e.ty.elem, True)
            iv = self._child_expr(body_e, buf, indent + 1, state_var)
            if uses_row:
                del self.rows[("row", tok)]
            sub_v = self._tmp("fmsub")
            j_v = self._tmp("fmj")
            self._line(buf, indent + 1, f"let {sub_v}: {out_info.kova_type} = {iv}")
            self._line(buf, indent + 1, f"for {j_v} in 0..<{sub_v}.len {{ {out_v}->insert_mut({sub_v}.items[{j_v}]) }}")
            self._line(buf, indent, "}")
            return out_v

        if op == "set_flatten":
            s_e = a[0]
            assert isinstance(s_e.ty, SetT) and isinstance(ty, SetT)
            in_info = self.reg.register_container(s_e.ty)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_insert_mut")
            src = self._emit_expr(s_e, buf, indent, state_var)
            src_v = self._tmp("flsrc")
            out_v = self._tmp("flout")
            idx_v = self._tmp("fli")
            self._line(buf, indent, f"let {src_v}: {in_info.kova_type} = {src}")
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            inner_s = self._from_embedded(f"{src_v}.items[{idx_v}].c0", ty)
            sub_v = self._tmp("flsub")
            j_v = self._tmp("flj")
            self._line(buf, indent + 1, f"let {sub_v}: {out_info.kova_type} = {inner_s}")
            self._line(buf, indent + 1, f"for {j_v} in 0..<{sub_v}.len {{ {out_v}->insert_mut({sub_v}.items[{j_v}]) }}")
            self._line(buf, indent, "}")
            return out_v

        if op in ("set_forall", "set_exists"):
            is_all = op == "set_forall"
            s_e, tok, pred = a[0], int(a[1]), a[2]
            assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None
            info = self.reg.register_container(s_e.ty)
            src = self._emit_expr(s_e, buf, indent, state_var)
            src_v = self._tmp("qsrc")
            out_v = self._tmp("qout")
            uses_row = self._uses_row_tok(pred, "row", tok)
            idx_v = self._tmp("qi") if uses_row else "_"
            self._line(buf, indent, f"let {src_v}: {info.kova_type} = {src}")
            self._line(buf, indent, f"var {out_v}: i64 = {'1' if is_all else '0'}")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            if uses_row:
                row_v = self._tmp("qrow")
                self._line(buf, indent + 1, f"let {row_v}: {info.row_type} = {src_v}.items[{idx_v}]")
                self.rows[("row", tok)] = (row_v, s_e.ty.elem, True)
            pv = self._child_expr(pred, buf, indent + 1, state_var)
            if uses_row:
                del self.rows[("row", tok)]
            if is_all:
                self._line(buf, indent + 1, f"if {pv} == 0 {{")
                self._line(buf, indent + 2, f"{out_v} = 0")
                if pred.quint_total:
                    self._line(buf, indent + 2, "break")
                self._line(buf, indent + 1, "}")
            else:
                self._line(buf, indent + 1, f"if {pv} != 0 {{")
                self._line(buf, indent + 2, f"{out_v} = 1")
                if pred.quint_total:
                    self._line(buf, indent + 2, "break")
                self._line(buf, indent + 1, "}")
            self._line(buf, indent, "}")
            return out_v

        # ---- List Ops ----
        if op == "list_lit":
            assert isinstance(ty, ListT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_empty")
            if not a:
                return f"empty_{info.cid}()"
            self.helpers.add(f"{info.cid}_append_mut")
            v = self._tmp("ls")
            self._line(buf, indent, f"var {v}: {info.kova_type} = empty_{info.cid}()")
            for elem_leaves in a:
                r = self._pack_container_row(info, elem_leaves, buf, indent, state_var)
                self._line(buf, indent, f"{v}->append_mut({r})")
            return v

        if op == "list_range":
            assert isinstance(ty, ListT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_empty")
            self.helpers.add(f"{info.cid}_append_mut")
            lo = self._emit_expr(a[0], buf, indent, state_var)
            hi = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("lr")
            lo_v = self._tmp("lro")
            hi_v = self._tmp("lhi")
            cur_v = self._tmp("lcur")
            self._line(buf, indent, f"let {lo_v}: i64 = {lo}")
            self._line(buf, indent, f"let {hi_v}: i64 = {hi}")
            self._line(buf, indent, f"var {v}: {info.kova_type} = empty_{info.cid}()")
            self._line(buf, indent, f"if {lo_v} < {hi_v} {{")
            self._line(buf, indent + 1, f"var {cur_v}: i64 = {lo_v}")
            self._line(buf, indent + 1, "for {")
            self._line(buf, indent + 2, f"{v}->append_mut({info.row_type} {{ c0: {cur_v} }})")
            self._line(buf, indent + 2, f"{cur_v} = {cur_v} + 1")
            self._line(buf, indent + 2, f"if {cur_v} == {hi_v} {{ break }}")
            self._line(buf, indent + 1, "}")
            self._line(buf, indent, "}")
            return v

        if op == "list_append":
            xs_e, elem_leaves = a
            assert isinstance(ty, ListT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_append")
            xsv = self._emit_expr(xs_e, buf, indent, state_var)
            r = self._pack_container_row(info, elem_leaves, buf, indent, state_var)
            v = self._tmp("la")
            self._line(buf, indent, f"let {v} = ({xsv}).append({r})")
            return v

        if op == "list_concat":
            assert isinstance(ty, ListT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_concat")
            x1 = self._emit_expr(a[0], buf, indent, state_var)
            x2 = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("lc")
            self._line(buf, indent, f"let {v} = ({x1}).concat({x2})")
            return v

        if op == "list_length":
            xsv = self._emit_expr(a[0], buf, indent, state_var)
            return f"i64(({xsv}).len)"

        if op == "list_eq":
            assert isinstance(a[0].ty, ListT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add(f"{info.cid}_eq")
            self.helpers.add("bit")
            x1 = self._emit_expr(a[0], buf, indent, state_var)
            x2 = self._emit_expr(a[1], buf, indent, state_var)
            return f"bit(({x1}) == ({x2}))"

        if op == "list_indices":
            assert isinstance(a[0].ty, ListT) and isinstance(ty, SetT)
            linfo = self.reg.register_container(a[0].ty)
            sinfo = self.reg.register_container(ty)
            self.helpers.add(f"{sinfo.cid}_empty")
            self.helpers.add(f"{sinfo.cid}_insert_mut")
            xsv = self._emit_expr(a[0], buf, indent, state_var)
            src_v = self._tmp("isrc")
            out_v = self._tmp("iout")
            ii = self._tmp("ii")
            self._line(buf, indent, f"let {src_v}: {linfo.kova_type} = {xsv}")
            self._line(buf, indent, f"var {out_v}: {sinfo.kova_type} = empty_{sinfo.cid}()")
            self._line(buf, indent, f"for {ii} in 0..<{src_v}.len {{ {out_v}->insert_mut({sinfo.row_type} {{ c0: i64({ii}) }}) }}")
            return out_v

        if op == "list_nth":
            xs_e, idx_e = a
            assert isinstance(xs_e.ty, ListT)
            info = self.reg.register_container(xs_e.ty)
            self.helpers.add(f"{info.cid}_at")
            xsv = self._emit_expr(xs_e, buf, indent, state_var)
            iv = self._emit_expr(idx_e, buf, indent, state_var)
            v = self._tmp("ln")
            if isinstance(ty, CompoundRefT):
                self._line(buf, indent, f"let {v}: {info.row_type} = ({xsv}).at({iv})")
                return v
            if not info.leaves:
                self._line(buf, indent, f"let {v}: {info.row_type} = ({xsv}).at({iv})")
                return f"{v}.unit"
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            self._line(buf, indent, f"let {v} = {self._from_embedded(f'({xsv}).at({iv}).c0', ty)}")
            return v

        if op == "list_head":
            xs_e = a[0]
            assert isinstance(xs_e.ty, ListT)
            info = self.reg.register_container(xs_e.ty)
            self.helpers.add(f"{info.cid}_head")
            xsv = self._emit_expr(xs_e, buf, indent, state_var)
            v = self._tmp("lh")
            if isinstance(ty, CompoundRefT):
                self._line(buf, indent, f"let {v}: {info.row_type} = ({xsv}).head()")
                return v
            if not info.leaves:
                self._line(buf, indent, f"let {v}: {info.row_type} = ({xsv}).head()")
                return f"{v}.unit"
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            self._line(buf, indent, f"let {v} = {self._from_embedded(f'({xsv}).head().c0', ty)}")
            return v

        if op == "list_tail":
            assert isinstance(a[0].ty, ListT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add(f"{info.cid}_tail")
            xsv = self._emit_expr(a[0], buf, indent, state_var)
            v = self._tmp("lt")
            self._line(buf, indent, f"let {v} = ({xsv}).tail()")
            return v

        if op == "list_slice":
            assert isinstance(a[0].ty, ListT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add(f"{info.cid}_slice")
            xsv = self._emit_expr(a[0], buf, indent, state_var)
            lo = self._emit_expr(a[1], buf, indent, state_var)
            hi = self._emit_expr(a[2], buf, indent, state_var)
            v = self._tmp("lsl")
            self._line(buf, indent, f"let {v} = ({xsv}).slice({lo}, {hi})")
            return v

        if op == "list_replace_at":
            xs_e, idx_e, elem_leaves = a
            assert isinstance(ty, ListT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_replace_at")
            xsv = self._emit_expr(xs_e, buf, indent, state_var)
            iv = self._emit_expr(idx_e, buf, indent, state_var)
            r = self._pack_container_row(info, elem_leaves, buf, indent, state_var)
            v = self._tmp("lrp")
            self._line(buf, indent, f"let {v} = ({xsv}).replace_at({iv}, {r})")
            return v

        if op == "list_select":
            xs_e, tok, pred = a[0], int(a[1]), a[2]
            assert isinstance(xs_e.ty, ListT) and xs_e.ty.elem is not None
            info = self.reg.register_container(xs_e.ty)
            self.helpers.add(f"{info.cid}_empty")
            self.helpers.add(f"{info.cid}_append_mut")
            src = self._emit_expr(xs_e, buf, indent, state_var)
            src_v = self._tmp("ssrc")
            out_v = self._tmp("sout")
            idx_v = self._tmp("si")
            row_v = self._tmp("srow")
            self._line(buf, indent, f"let {src_v}: {info.kova_type} = {src}")
            self._line(buf, indent, f"var {out_v}: {info.kova_type} = empty_{info.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            self._line(buf, indent + 1, f"let {row_v}: {info.row_type} = {src_v}.items[{idx_v}]")
            self.rows[("list_row", tok)] = (row_v, xs_e.ty.elem, True)
            pv = self._child_expr(pred, buf, indent + 1, state_var)
            del self.rows[("list_row", tok)]
            self._line(buf, indent + 1, f"if {pv} != 0 {{ {out_v}->append_mut({row_v}) }}")
            self._line(buf, indent, "}")
            return out_v

        if op == "list_map":
            xs_e, tok, out_leaves = a[0], int(a[1]), a[2]
            assert isinstance(xs_e.ty, ListT) and xs_e.ty.elem is not None and isinstance(ty, ListT)
            in_info = self.reg.register_container(xs_e.ty)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_append_mut")
            src = self._emit_expr(xs_e, buf, indent, state_var)
            src_v = self._tmp("lmsrc")
            out_v = self._tmp("lmout")
            uses_row = self._uses_row_tok(out_leaves, "list_row", tok)
            idx_v = self._tmp("lmi") if uses_row else "_"
            self._line(buf, indent, f"let {src_v}: {in_info.kova_type} = {src}")
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            if uses_row:
                row_v = self._tmp("lmrow")
                self._line(buf, indent + 1, f"let {row_v}: {in_info.row_type} = {src_v}.items[{idx_v}]")
                self.rows[("list_row", tok)] = (row_v, xs_e.ty.elem, True)
            self.scopes.append({})
            r_lit = self._pack_container_row(out_info, out_leaves, buf, indent + 1, state_var)
            self.scopes.pop()
            if uses_row:
                del self.rows[("list_row", tok)]
            self._line(buf, indent + 1, f"{out_v}->append_mut({r_lit})")
            self._line(buf, indent, "}")
            return out_v

        # ---- Map Ops ----
        if op == "map_lit":
            assert isinstance(ty, MapT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_empty")
            if not a:
                return f"empty_{info.cid}()"
            self.helpers.add(f"{info.cid}_put_mut")
            v = self._tmp("mp")
            self._line(buf, indent, f"var {v}: {info.kova_type} = empty_{info.cid}()")
            for k_leaves, v_leaves in a:
                r = self._pack_container_row(info, k_leaves + v_leaves, buf, indent, state_var)
                self._line(buf, indent, f"{v}->put_row_mut({r})")
            return v

        if op == "set_to_map":
            s_e = a[0]
            assert isinstance(s_e.ty, SetT) and isinstance(ty, MapT)
            sinfo = self.reg.register_container(s_e.ty)
            minfo = self.reg.register_container(ty)
            self.helpers.add(f"{minfo.cid}_empty")
            self.helpers.add(f"{minfo.cid}_put_mut")
            sv = self._emit_expr(s_e, buf, indent, state_var)
            src_v = self._tmp("smsrc")
            out_v = self._tmp("smout")
            idx_v = self._tmp("smi")
            self._line(buf, indent, f"let {src_v}: {sinfo.kova_type} = {sv}")
            self._line(buf, indent, f"var {out_v}: {minfo.kova_type} = empty_{minfo.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            parts = []
            for j, lf in enumerate(minfo.leaves):
                raw_f = self._from_embedded(f"{src_v}.items[{idx_v}].c{j}", sinfo.leaves[j])
                parts.append(f"c{j}: {self._to_embedded(raw_f, lf)}")
            r_lit = f"{minfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{minfo.row_type} {{ unit: 0 }}"
            self._line(buf, indent + 1, f"{out_v}->put_row_mut({r_lit})")
            self._line(buf, indent, "}")
            return out_v

        if op == "map_keys":
            assert isinstance(a[0].ty, MapT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add(f"{info.cid}_keys")
            mv = self._emit_expr(a[0], buf, indent, state_var)
            v = self._tmp("mk")
            self._line(buf, indent, f"let {v} = ({mv}).keys()")
            return v

        if op == "map_lookup":
            m_e, k_leaves = a
            assert isinstance(m_e.ty, MapT) and m_e.ty.key is not None
            minfo = self.reg.register_container(m_e.ty)
            assert minfo.key_set_cid is not None
            kinfo = self.reg.by_cid[minfo.key_set_cid]
            self.helpers.add(f"{minfo.cid}_lookup")
            mv = self._emit_expr(m_e, buf, indent, state_var)
            krow = self._pack_container_row(kinfo, k_leaves, buf, indent, state_var)
            if isinstance(ty, ScalarT):
                self.helpers.add(f"{minfo.cid}_row_touch")
                self._line(buf, indent, f"({mv}).lookup({krow}).touch_row()")
                return "i64(0)"
            v = self._tmp("ml")
            self._line(buf, indent, f"let {v}: {minfo.row_type} = ({mv}).lookup({krow})")
            return v

        if op in ("map_put", "map_set"):
            m_e, k_leaves, v_leaves = a
            assert isinstance(ty, MapT)
            minfo = self.reg.register_container(ty)
            method = "put_row" if op == "map_put" else "set_row"
            self.helpers.add(f"{minfo.cid}_{'put' if op == 'map_put' else 'set'}")
            mv = self._emit_expr(m_e, buf, indent, state_var)
            row = self._pack_container_row(minfo, k_leaves + v_leaves, buf, indent, state_var)
            v = self._tmp("mu")
            self._line(buf, indent, f"let {v} = ({mv}).{method}({row})")
            return v

        if op == "map_set_by":
            m_e, k_leaves, val_tok, body_leaves = a[0], a[1], int(a[2]), a[3]
            assert isinstance(ty, MapT) and ty.val is not None
            minfo = self.reg.register_container(ty)
            assert minfo.key_set_cid is not None
            kinfo = self.reg.by_cid[minfo.key_set_cid]
            self.helpers.add(f"{minfo.cid}_lookup")
            self.helpers.add(f"{minfo.cid}_set")
            mv = self._emit_expr(m_e, buf, indent, state_var)
            m_tmp = self._tmp("sbm")
            self._line(buf, indent, f"let {m_tmp}: {minfo.kova_type} = {mv}")
            krow_lit = self._pack_container_row(kinfo, k_leaves, buf, indent, state_var)
            k_tmp = self._tmp("sbk")
            self._line(buf, indent, f"let {k_tmp}: {kinfo.row_type} = {krow_lit}")
            old_row = self._tmp("sbo")
            self._line(buf, indent, f"let {old_row}: {minfo.row_type} = {m_tmp}.lookup({k_tmp})")
            uses_val = self._uses_row_tok(body_leaves, "map_val", val_tok)
            if uses_val:
                vleaves = val_leaves(ty.val)
                if len(vleaves) == 1:
                    old_val = self._tmp("sbv")
                    raw0 = self._from_embedded(f"{old_row}.c{minfo.key_leaf_count}", vleaves[0])
                    self._line(buf, indent, f"let {old_val} = {raw0}")
                    self.rows[("map_val", val_tok)] = (old_val, ty.val, False)
                elif len(vleaves) >= 2:
                    cinfo = self.reg.register_compound(ty.val)
                    old_val = self._tmp("sbv")
                    cparts = [
                        f"c{j}: {self._from_embedded(f'{old_row}.c{minfo.key_leaf_count + j}', lf)}"
                        for j, lf in enumerate(vleaves)
                    ]
                    self._line(buf, indent, f"let {old_val}: {cinfo.kova_type} = {cinfo.kova_type} {{ {', '.join(cparts)} }}")
                    self.rows[("map_val", val_tok)] = (old_val, ty.val, False)
            else:
                self.helpers.add(f"{minfo.cid}_row_touch")
                self._line(buf, indent, f"{old_row}.touch_row()")
            self.scopes.append({})
            new_v_codes = [self._emit_expr(be, buf, indent, state_var) for be in body_leaves]
            self.scopes.pop()
            if uses_val and len(val_leaves(ty.val)) > 0:
                del self.rows[("map_val", val_tok)]
            parts = [f"c{j}: {k_tmp}.c{j}" for j in range(minfo.key_leaf_count)]
            for j, code in enumerate(new_v_codes):
                lf = minfo.leaves[minfo.key_leaf_count + j]
                parts.append(f"c{minfo.key_leaf_count + j}: {self._to_embedded(code, lf)}")
            r_lit = f"{minfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{minfo.row_type} {{ unit: 0 }}"
            v = self._tmp("sbr")
            self._line(buf, indent, f"let {v} = {m_tmp}.set_row({r_lit})")
            return v

        if op == "map_by":
            s_e, tok, val_leaves_e = a[0], int(a[1]), a[2]
            assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None and isinstance(ty, MapT)
            sinfo = self.reg.register_container(s_e.ty)
            minfo = self.reg.register_container(ty)
            self.helpers.add(f"{minfo.cid}_empty")
            self.helpers.add(f"{minfo.cid}_put_mut")
            sv = self._emit_expr(s_e, buf, indent, state_var)
            src_v = self._tmp("mbsrc")
            out_v = self._tmp("mbout")
            uses_row = minfo.key_leaf_count > 0 or self._uses_row_tok(val_leaves_e, "row", tok)
            idx_v = self._tmp("mbi") if uses_row else "_"
            krow_v = self._tmp("mbk") if uses_row else ""
            self._line(buf, indent, f"let {src_v}: {sinfo.kova_type} = {sv}")
            self._line(buf, indent, f"var {out_v}: {minfo.kova_type} = empty_{minfo.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            if uses_row:
                self._line(buf, indent + 1, f"let {krow_v}: {sinfo.row_type} = {src_v}.items[{idx_v}]")
                self.rows[("row", tok)] = (krow_v, s_e.ty.elem, True)
            self.scopes.append({})
            v_codes = [self._emit_expr(ve, buf, indent + 1, state_var) for ve in val_leaves_e]
            self.scopes.pop()
            if uses_row:
                del self.rows[("row", tok)]
            parts = []
            for j in range(minfo.key_leaf_count):
                raw_k = self._from_embedded(f"{krow_v}.c{j}", sinfo.leaves[j])
                parts.append(f"c{j}: {self._to_embedded(raw_k, minfo.leaves[j])}")
            for j, vc in enumerate(v_codes):
                lf = minfo.leaves[minfo.key_leaf_count + j]
                parts.append(f"c{minfo.key_leaf_count + j}: {self._to_embedded(vc, lf)}")
            r_lit = f"{minfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{minfo.row_type} {{ unit: 0 }}"
            self._line(buf, indent + 1, f"{out_v}->put_row_mut({r_lit})")
            self._line(buf, indent, "}")
            return out_v

        if op == "map_eq":
            assert isinstance(a[0].ty, MapT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add(f"{info.cid}_eq")
            self.helpers.add("bit")
            m1 = self._emit_expr(a[0], buf, indent, state_var)
            m2 = self._emit_expr(a[1], buf, indent, state_var)
            return f"bit(({m1}) == ({m2}))"

        # ---- Nondet Domain Evaluation (Powerset bitmask & setOfMaps mixed-radix) ----
        if op == "domain_powerset":
            s_e, ix_e, off = a[0], a[1], int(a[2])
            assert isinstance(ty, SetT) and isinstance(s_e.ty, SetT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_empty")
            self.helpers.add(f"{info.cid}_insert_mut")
            xs = self._emit_expr(s_e, buf, indent, state_var)
            ix = self._emit_expr(ix_e, buf, indent, state_var)
            xs_v = self._tmp("pxs")
            ix_v = self._tmp("pix")
            mask_v = self._tmp("pmk")
            out_v = self._tmp("pout")
            q_v = self._tmp("pq")
            self._line(buf, indent, f"let {xs_v}: {info.kova_type} = {xs}")
            self._line(buf, indent, f"let {ix_v}: i64 = {ix}")
            self._line(
                buf,
                indent,
                f'if {xs_v}.len > 30 || {ix_v} < 0 || u64({ix_v}) + {off} >= (u64(1) << u64({xs_v}.len)) {{ panic("quint-kova: powerset pick invalid") }}',
            )
            self._line(buf, indent, f"let {mask_v}: u64 = u64({ix_v}) + {off}")
            self._line(buf, indent, f"var {out_v}: {info.kova_type} = empty_{info.cid}()")
            self._line(buf, indent, f"for {q_v} in 0..<{xs_v}.len {{")
            self._line(buf, indent + 1, f"if ({mask_v} & (u64(1) << u64({q_v}))) != 0 {{ {out_v}->insert_mut({xs_v}.items[{q_v}]) }}")
            self._line(buf, indent, "}")
            return out_v

        if op == "domain_map":
            xs_e, ys_e, ix_e = a[0], a[1], a[2]
            assert isinstance(ty, MapT) and isinstance(xs_e.ty, SetT) and isinstance(ys_e.ty, SetT)
            xinfo = self.reg.register_container(xs_e.ty)
            yinfo = self.reg.register_container(ys_e.ty)
            minfo = self.reg.register_container(ty)
            self.helpers.add("map_domain_count")
            self.helpers.add(f"{minfo.cid}_empty")
            self.helpers.add(f"{minfo.cid}_put_mut")
            xs = self._emit_expr(xs_e, buf, indent, state_var)
            ys = self._emit_expr(ys_e, buf, indent, state_var)
            ix = self._emit_expr(ix_e, buf, indent, state_var)
            xs_v = self._tmp("mxs")
            ys_v = self._tmp("mys")
            ix_v = self._tmp("mix")
            out_v = self._tmp("mout")
            rest_v = self._tmp("mrst")
            dig_v = self._tmp("mdig")
            q_v = self._tmp("mq")
            r_v = self._tmp("mr")
            kr_v = self._tmp("mkr")
            vr_v = self._tmp("mvr")
            self._line(buf, indent, f"let {xs_v}: {xinfo.kova_type} = {xs}")
            self._line(buf, indent, f"let {ys_v}: {yinfo.kova_type} = {ys}")
            self._line(buf, indent, f"let {ix_v}: i64 = {ix}")
            self._line(
                buf,
                indent,
                f'if {ix_v} < 0 || {ix_v} >= map_domain_count({xs_v}.len, {ys_v}.len) {{ panic("quint-kova: setOfMaps pick invalid") }}',
            )
            self._line(buf, indent, f"var {out_v}: {minfo.kova_type} = empty_{minfo.cid}()")
            self._line(buf, indent, f"var {rest_v}: usize = usize({ix_v})")
            self._line(buf, indent, f"var {dig_v}: [64]usize = [64]usize.filled(0)")
            self._line(buf, indent, f"var {q_v}: usize = {xs_v}.len")
            self._line(buf, indent, f"for {q_v} > 0 {{")
            self._line(buf, indent + 1, f"{q_v} -= 1")
            self._line(buf, indent + 1, f'if {ys_v}.len == 0 {{ panic("quint-kova: setOfMaps empty range") }}')
            self._line(buf, indent + 1, f"{dig_v}[{q_v}] = {rest_v} % {ys_v}.len")
            self._line(buf, indent + 1, f"{rest_v} /= {ys_v}.len")
            self._line(buf, indent, "}")
            self._line(buf, indent, f"for {r_v} in 0..<{xs_v}.len {{")
            self._line(buf, indent + 1, f"let {kr_v}: {xinfo.row_type} = {xs_v}.items[{r_v}]")
            self._line(buf, indent + 1, f"let {vr_v}: {yinfo.row_type} = {ys_v}.items[{dig_v}[{r_v}]]")
            parts = []
            for j in range(minfo.key_leaf_count):
                raw_k = self._from_embedded(f"{kr_v}.c{j}", xinfo.leaves[j])
                parts.append(f"c{j}: {self._to_embedded(raw_k, minfo.leaves[j])}")
            for j in range(len(minfo.leaves) - minfo.key_leaf_count):
                raw_v = self._from_embedded(f"{vr_v}.c{j}", yinfo.leaves[j])
                m_idx = minfo.key_leaf_count + j
                parts.append(f"c{m_idx}: {self._to_embedded(raw_v, minfo.leaves[m_idx])}")
            r_lit = f"{minfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{minfo.row_type} {{ unit: 0 }}"
            self._line(buf, indent + 1, f"{out_v}->put_row_mut({r_lit})")
            self._line(buf, indent, "}")
            return out_v

        raise ValueError(f"unsupported IR op in emit: {op}")

    # ---- Emit Pending User Helpers & Extracted Fold Functions ----

    def _emit_helpers_and_folds(self, buf: list[str]) -> None:
        while (self.pending_helpers - self.done_helpers) or (self.pending_folds - self.done_folds):
            while self.pending_helpers - self.done_helpers:
                hid = min(self.pending_helpers - self.done_helpers)
                self.done_helpers.add(hid)
                hdef = self.m.helpers[hid]
                self._reset_ctx()
                free_in_body = self._expr_free(hdef.body_leaves)
                params: list[str] = []
                for pi, pt in enumerate(hdef.param_types):
                    pkty = self._val_kova_type(pt)
                    if ("helper_param", (hid, pi)) in free_in_body:
                        arg_name = f"arg_{pi}"
                        params.append(f"{arg_name}: {pkty}")
                        self.helper_args[(hid, pi)] = (arg_name, pt)
                    else:
                        params.append(f"_: {pkty}")
                ret_kty = self._val_kova_type(hdef.ret_type)
                if hdef.uses_state:
                    self._line(buf, 0, f"fn (s: State).helper_{hid}({', '.join(params)}) {ret_kty} {{")
                elif params and self._val_kova_type(hdef.param_types[0]) != "i64":
                    self._line(buf, 0, f"fn ({params[0]}).helper_{hid}({', '.join(params[1:])}) {ret_kty} {{")
                else:
                    self._line(buf, 0, f"fn helper_{hid}({', '.join(params)}) {ret_kty} {{")
                ret_expr = self._pack_compound(hdef.ret_type, hdef.body_leaves, buf, 1, "s")
                self._line(buf, 1, f"return {ret_expr}")
                self._line(buf, 0, "}")

            while self.pending_folds - self.done_folds:
                fid = min(self.pending_folds - self.done_folds)
                self.done_folds.add(fid)
                fd = self.m.folds[fid]
                self._reset_ctx()
                caps = self._fold_captures(fid)
                params = []
                for n, cap in enumerate(caps):
                    ckty, cty, is_crow = self._capture_kova_type(cap)
                    aname = f"cap_{n}"
                    params.append(f"{aname}: {ckty}")
                    ckind, ctok = cap
                    if ckind == "pick_index":
                        self.picks[ctok] = aname
                    elif ckind == "helper_param":
                        assert cty is not None
                        self.helper_args[ctok] = (aname, cty)
                    elif ckind == "fold_acc":
                        assert cty is not None
                        self.accs[ctok] = (aname, cty)
                    elif ckind == "local":
                        assert cty is not None
                        self.locals[ctok] = (aname, cty)
                    else:
                        assert cty is not None
                        self.rows[(ckind, ctok)] = (aname, cty, is_crow)
                acc_kty = self._val_kova_type(fd.acc_type)
                if fd.uses_state:
                    self._line(buf, 0, f"fn (s: State).eval_fold_{fid}({', '.join(params)}) {acc_kty} {{")
                elif caps and self._capture_kova_type(caps[0])[0] != "i64":
                    self._line(buf, 0, f"fn ({params[0]}).eval_fold_{fid}({', '.join(params[1:])}) {acc_kty} {{")
                else:
                    self._line(buf, 0, f"fn eval_fold_{fid}({', '.join(params)}) {acc_kty} {{")
                assert isinstance(fd.coll.ty, (SetT, ListT))
                cinfo = self.reg.register_container(fd.coll.ty)
                xs = self._emit_expr(fd.coll, buf, 1, "s")
                xs_v = self._tmp("fsrc")
                self._line(buf, 1, f"let {xs_v}: {cinfo.kova_type} = {xs}")
                if fd.op == "set_fold_single":
                    # Quint evaluates init eagerly before folding; check non-singleton fail-closed.
                    init_e = self._pack_compound(fd.acc_type, fd.init_leaves, buf, 1, "s")
                    res_v = self._tmp("fres")
                    self._line(buf, 1, f"var {res_v}: {acc_kty} = {init_e}")
                    self._line(buf, 1, f'if {xs_v}.len > 1 {{ panic("quint-kova: non-singleton Set.fold") }}')
                    self._line(buf, 1, f"if {xs_v}.len == 1 {{")
                    row_kind = "row"
                    uses_row = self._uses_row_tok(fd.body_leaves, row_kind, fd.row_tok)
                    if uses_row:
                        rv = self._tmp("frow")
                        self._line(buf, 2, f"let {rv}: {cinfo.row_type} = {xs_v}.items[0]")
                        self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
                    self.scopes.append({})
                    body_e = self._pack_compound(fd.acc_type, fd.body_leaves, buf, 2, "s")
                    self.scopes.pop()
                    if uses_row:
                        del self.rows[(row_kind, fd.row_tok)]
                    self._line(buf, 2, f"{res_v} = {body_e}")
                    self._line(buf, 1, "}")
                    self._line(buf, 1, f"return {res_v}")
                    self._line(buf, 0, "}")
                else:
                    if fd.op == "set_fold_singleton_acc":
                        self._line(
                            buf,
                            1,
                            f'if {xs_v}.len > 1 {{ panic("quint-kova: order-dependent non-singleton Set.fold") }}',
                        )
                    init_e = self._pack_compound(fd.acc_type, fd.init_leaves, buf, 1, "s")
                    acc_v = self._tmp("facc")
                    row_kind = "list_row" if fd.op == "list_foldl" else "row"
                    uses_row = self._uses_row_tok((fd.body_leaves, fd.sentinel_checks), row_kind, fd.row_tok)
                    uses_acc = ("fold_acc", fd.acc_tok) in self._expr_free(fd.body_leaves)
                    idx_v = self._tmp("fi") if uses_row else "_"
                    self._line(buf, 1, f"var {acc_v}: {acc_kty} = {init_e}")
                    self._line(buf, 1, f"for {idx_v} in 0..<{xs_v}.len {{")
                    if uses_row:
                        rv = self._tmp("frow")
                        self._line(buf, 2, f"let {rv}: {cinfo.row_type} = {xs_v}.items[{idx_v}]")
                        self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
                    if uses_acc:
                        self.accs[fd.acc_tok] = (acc_v, fd.acc_type)
                    self.scopes.append({})
                    for s_elem, s_val in fd.sentinel_checks:
                        ev_s = self._emit_expr(s_elem, buf, 2, "s")
                        sv_s = self._emit_expr(s_val, buf, 2, "s")
                        self._line(
                            buf,
                            2,
                            f'if ({ev_s}) == ({sv_s}) {{ panic("quint-kova: sentinel value inside Set.fold") }}',
                        )
                    nxt_e = self._pack_compound(fd.acc_type, fd.body_leaves, buf, 2, "s")
                    self.scopes.pop()
                    if uses_row:
                        del self.rows[(row_kind, fd.row_tok)]
                    if uses_acc:
                        del self.accs[fd.acc_tok]
                    self._line(buf, 2, f"{acc_v} = {nxt_e}")
                    self._line(buf, 1, "}")
                    self._line(buf, 1, f"return {acc_v}")
                    self._line(buf, 0, "}")

    # ---- ActionTree & Plan Emission (Sim, Match/Replay, Enabled, Directed) ----

    def _emit_zero_state_fn(self, buf: list[str]) -> None:
        self._line(buf, 0, "fn zero_state() State {")
        self._line(buf, 1, "return State {")
        for slot in self.m.slots:
            self._line(buf, 2, f"s{slot.index}: {self._zero_leaf(slot.ty)},")
        self._line(buf, 1, "}")
        self._line(buf, 0, "}")

    def _leaf_mutates(self, plan: Plan, is_init: bool) -> bool:
        if is_init:
            return True
        return any(not (rhs.op == "slot" and rhs.args[0] == slot) for slot, rhs in plan.assigns)

    def _emit_leaf_plan_fn(
        self,
        fn_name: str,
        plan: Plan,
        n_picks: int,
        uses_picks: bool,
        is_init: bool,
        buf: list[str],
    ) -> None:
        self._reset_ctx()
        if n_picks > 0 and uses_picks:
            self.picks = {j: f"picks[{j}]" for j in range(n_picks)}
            p_sig = f"picks: [{n_picks}]i64"
        elif n_picks > 0:
            p_sig = f"_: [{n_picks}]i64"
        else:
            p_sig = ""
        changed = [
            (slot, rhs)
            for slot, rhs in plan.assigns
            if is_init or not (rhs.op == "slot" and rhs.args[0] == slot)
        ]
        mutates = is_init or bool(changed)
        if mutates:
            self._line(buf, 0, f"fn (s: mut State)->{fn_name}({p_sig}) bool {{")
        else:
            reads_s = any(ce.has_slot for _, ce in plan.steps)
            recv = "s" if reads_s else "_"
            self._line(buf, 0, f"fn ({recv}: State).{fn_name}({p_sig}) bool {{")
        for kind, ce in plan.steps:
            v = self._emit_expr(ce, buf, 1, "s")
            if kind == "guard":
                self._line(buf, 1, f"if {v} == 0 {{ return false }}")
            else:
                msg = "quint-kova: init assertion failed" if is_init else "quint-kova: assertion failed"
                self._line(buf, 1, f'if {v} == 0 {{ panic("{msg}") }}')

        if is_init:
            self._line(buf, 1, "var next = zero_state()")
            for slot, rhs in changed:
                val = self._emit_expr(rhs, buf, 1, "s")
                self._line(buf, 1, f"next.s{slot.index} = {val}")
            self._line(buf, 1, "s.* = next")
        elif changed:
            self._line(buf, 1, "var next = s")
            for slot, rhs in changed:
                val = self._emit_expr(rhs, buf, 1, "s")
                self._line(buf, 1, f"next.s{slot.index} = {val}")
            self._line(buf, 1, "s.* = next")
        self._line(buf, 1, "return true")
        self._line(buf, 0, "}")

    def _emit_domain_card(self, dom: Domain, buf: list[str], indent: int, state_var: str) -> tuple[str, str | None, str | None]:
        """Emit cardinality expression; for setOfMaps also returns (xs_var, ys_var)."""
        if dom.kind == "set":
            assert isinstance(dom.xs.ty, SetT)
            xs_v = self._emit_expr(dom.xs, buf, indent, state_var)
            return f"i64(({xs_v}).len)", None, None
        if dom.kind == "powerset":
            assert isinstance(dom.xs.ty, SetT)
            info = self.reg.register_container(dom.xs.ty)
            xs = self._emit_expr(dom.xs, buf, indent, state_var)
            xs_v = self._tmp("dpx")
            card_v = self._tmp("dpc")
            self._line(buf, indent, f"let {xs_v}: {info.kova_type} = {xs}")
            self._line(buf, indent, f'if {xs_v}.len > 30 {{ panic("quint-kova: powerset dimension too large") }}')
            self._line(buf, indent, f"let {card_v}: i64 = i64(u64(1) << u64({xs_v}.len)) - {dom.offset}")
            return card_v, None, None
        assert dom.kind == "setOfMaps" and dom.ys is not None
        assert isinstance(dom.xs.ty, SetT) and isinstance(dom.ys.ty, SetT)
        xinfo = self.reg.register_container(dom.xs.ty)
        yinfo = self.reg.register_container(dom.ys.ty)
        self.helpers.add("map_domain_count")
        xs = self._emit_expr(dom.xs, buf, indent, state_var)
        ys = self._emit_expr(dom.ys, buf, indent, state_var)
        xs_v = self._tmp("dmx")
        ys_v = self._tmp("dmy")
        self._line(buf, indent, f"let {xs_v}: {xinfo.kova_type} = {xs}")
        self._line(buf, indent, f"let {ys_v}: {yinfo.kova_type} = {ys}")
        return f"map_domain_count({xs_v}.len, {ys_v}.len)", xs_v, ys_v

    def _tree_node_mutates(self, tree: ActionTree, is_init: bool) -> list[bool]:
        n = len(tree.nodes)
        mut = [False] * n
        done = [False] * n

        def visit(idx: int) -> None:
            if done[idx]:
                return
            done[idx] = True
            nd = tree.nodes[idx]
            if nd.kind == "leaf":
                mut[idx] = any(self._leaf_mutates(tree.plans[pid], is_init) for pid in nd.payload)
            elif nd.kind == "any":
                for c in nd.payload:
                    visit(c)
                    if mut[c]:
                        mut[idx] = True
            elif nd.kind == "guard":
                c = nd.payload[1]
                visit(c)
                mut[idx] = mut[c]
            elif nd.kind == "branch":
                _, l, r = nd.payload
                visit(l)
                visit(r)
                mut[idx] = mut[l] or mut[r]
            elif nd.kind == "pick":
                c = nd.payload[2]
                visit(c)
                mut[idx] = mut[c]

        if n > 0:
            visit(tree.root)
        return mut

    def _emit_sim_tree(self, prefix: str, tree: ActionTree, is_init: bool, buf: list[str]) -> list[bool]:
        n_picks = len(tree.pick_names)
        uses_rng, uses_picks_in, leaf_uses_picks, uses_state = analyze_tree_usage(tree, self.m.folds, self.m.helpers)
        node_mut = self._tree_node_mutates(tree, is_init)
        if tree_has_pick1(tree):
            self.helpers.add("pick1")
        if tree_has_set_of_maps(tree):
            self.helpers.add("pick_cursor")
            self.helpers.add("map_domain_count")

        for pid, plan in enumerate(tree.plans):
            self._emit_leaf_plan_fn(f"{prefix}_act_{pid}", plan, n_picks, leaf_uses_picks[pid], is_init, buf)

        ret_ty = "bool" if is_init else "i64"
        fail_ret = "false" if is_init else "-1"

        for idx, nd in enumerate(tree.nodes):
            self._reset_ctx()
            params: list[str] = []
            if uses_rng[idx]:
                params.append("rng: mut Rng")
            if n_picks > 0 and uses_picks_in[idx]:
                params.append(f"picks: [{n_picks}]i64")
                self.picks = {j: f"picks[{j}]" for j in range(n_picks)}
            if node_mut[idx]:
                self._line(buf, 0, f"fn (s: mut State)->{prefix}_tree_{idx}({', '.join(params)}) {ret_ty} {{")
            else:
                recv = "s" if (uses_state[idx] or nd.kind != "any" or len(nd.payload) > 0) else "_"
                self._line(buf, 0, f"fn ({recv}: State).{prefix}_tree_{idx}({', '.join(params)}) {ret_ty} {{")

            def call_child(cid: int, picks_expr: str) -> str:
                cargs: list[str] = []
                if uses_rng[cid]:
                    cargs.append("mut rng")
                if n_picks > 0 and uses_picks_in[cid]:
                    cargs.append(picks_expr)
                op_c = "->" if node_mut[cid] else "."
                return f"s{op_c}{prefix}_tree_{cid}({', '.join(cargs)})"

            k = nd.kind
            if k == "leaf":
                for pid in nd.payload:
                    parg = "picks" if (n_picks > 0 and uses_picks_in[idx]) else (f"[{n_picks}]i64.filled(0)" if n_picks > 0 else "")
                    op_call = "->" if self._leaf_mutates(tree.plans[pid], is_init) else "."
                    call = f"s{op_call}{prefix}_act_{pid}({parg})"
                    if is_init:
                        self._line(buf, 1, f"if {call} {{ return true }}")
                    else:
                        self._line(buf, 1, f"if {call} {{ return {pid} }}")
                self._line(buf, 1, f"return {fail_ret}")
            elif k == "any":
                children = nd.payload
                nc = len(children)
                if nc == 0:
                    self._line(buf, 1, f"return {fail_ret}")
                elif nc == 1:
                    self._line(buf, 1, f"return {call_child(children[0], 'picks')}")
                else:
                    self._line(buf, 1, f"var order: [{nc}]usize = [{nc}]usize.filled(0)")
                    self._line(buf, 1, f"for q in 0..<{nc} {{ order[q] = q }}")
                    self._line(buf, 1, f"var at: usize = {nc - 1}")
                    self._line(buf, 1, "for at > 0 {")
                    self._line(buf, 2, "let j: usize = usize(rng->draw(u64(at + 1)))")
                    self._line(buf, 2, "let tmp: usize = order[at]")
                    self._line(buf, 2, "order[at] = order[j]")
                    self._line(buf, 2, "order[j] = tmp")
                    self._line(buf, 2, "at -= 1")
                    self._line(buf, 1, "}")
                    self._line(buf, 1, "for choice in order {")
                    for j, cid in enumerate(children):
                        self._line(buf, 2, f"if choice == {j} {{")
                        if is_init:
                            self._line(buf, 3, f"if {call_child(cid, 'picks')} {{ return true }}")
                        else:
                            rv = self._tmp("cr")
                            self._line(buf, 3, f"let {rv}: i64 = {call_child(cid, 'picks')}")
                            self._line(buf, 3, f"if {rv} >= 0 {{ return {rv} }}")
                        self._line(buf, 2, "}")
                    self._line(buf, 1, "}")
                    self._line(buf, 1, f"return {fail_ret}")
            elif k == "guard":
                checks, cid = nd.payload
                for ck, ce in checks:
                    v = self._emit_expr(ce, buf, 1, "s")
                    if ck == "guard":
                        self._line(buf, 1, f"if {v} == 0 {{ return {fail_ret} }}")
                    else:
                        msg = "quint-kova: init assertion failed" if is_init else "quint-kova: assertion failed"
                        self._line(buf, 1, f'if {v} == 0 {{ panic("{msg}") }}')
                self._line(buf, 1, f"return {call_child(cid, 'picks')}")
            elif k == "branch":
                cond, left, right = nd.payload
                cv = self._emit_expr(cond, buf, 1, "s")
                self._line(buf, 1, f"if {cv} != 0 {{")
                self._line(buf, 2, f"return {call_child(left, 'picks')}")
                self._line(buf, 1, "} else {")
                self._line(buf, 2, f"return {call_child(right, 'picks')}")
                self._line(buf, 1, "}")
            elif k == "pick":
                pidx, dom, cid = nd.payload
                card_expr, xs_v, ys_v = self._emit_domain_card(dom, buf, 1, "s")
                base_picks = "picks" if uses_picks_in[idx] else f"[{n_picks}]i64.filled(0)"
                if dom.kind in ("set", "powerset"):
                    cv = self._tmp("bnd")
                    self._line(buf, 1, f"let {cv}: i64 = {card_expr}")
                    self._line(buf, 1, f'if {cv} < 0 {{ panic("quint-kova: negative domain bound") }}')
                    self._line(buf, 1, f"var cursor = pick1_begin(u64({cv}), mut rng)")
                    self._line(buf, 1, "for cursor.active {")
                    if uses_picks_in[cid]:
                        self._line(buf, 2, f"var next_picks: [{n_picks}]i64 = {base_picks}")
                        self._line(buf, 2, f"next_picks[{pidx}] = i64(cursor.current)")
                    if is_init:
                        self._line(buf, 2, f"if {call_child(cid, 'next_picks')} {{ return true }}")
                    else:
                        rv = self._tmp("pr")
                        self._line(buf, 2, f"let {rv}: i64 = {call_child(cid, 'next_picks')}")
                        self._line(buf, 2, f"if {rv} >= 0 {{ return {rv} }}")
                    self._line(buf, 2, "if !cursor->next_after_false() { break }")
                    self._line(buf, 1, "}")
                else:
                    assert dom.kind == "setOfMaps" and xs_v is not None and ys_v is not None
                    # Touch map_domain_count so overflow/bounds check fires before PickCursor!
                    self.helpers.add("touch_i64")
                    self._line(buf, 1, f"touch_i64({card_expr})")
                    self._line(buf, 1, "var bounds: [64]u64 = [64]u64.filled(0)")
                    self._line(buf, 1, f'if {xs_v}.len > 64 {{ panic("quint-kova: nondet dims overflow") }}')
                    self._line(buf, 1, f"for bi in 0..<{xs_v}.len {{ bounds[bi] = u64({ys_v}.len) }}")
                    self._line(buf, 1, f"var cursor = pick_cursor_begin(bounds[..<{xs_v}.len], mut rng)")
                    self._line(buf, 1, "for cursor.active {")
                    if uses_picks_in[cid]:
                        self._line(buf, 2, f"var next_picks: [{n_picks}]i64 = {base_picks}")
                        ord_v = self._tmp("ord")
                        pi_v = self._tmp("pi")
                        self._line(buf, 2, f"var {ord_v}: i64 = 0")
                        self._line(buf, 2, f"for {pi_v} in 0..<{xs_v}.len {{ {ord_v} = {ord_v} * i64({ys_v}.len) + i64(cursor.current[{pi_v}]) }}")
                        self._line(buf, 2, f"next_picks[{pidx}] = {ord_v}")
                    if is_init:
                        self._line(buf, 2, f"if {call_child(cid, 'next_picks')} {{ return true }}")
                    else:
                        rv = self._tmp("pr")
                        self._line(buf, 2, f"let {rv}: i64 = {call_child(cid, 'next_picks')}")
                        self._line(buf, 2, f"if {rv} >= 0 {{ return {rv} }}")
                    self._line(buf, 2, "if !cursor->next_after_false() { break }")
                    self._line(buf, 1, "}")
                self._line(buf, 1, f"return {fail_ret}")
            self._line(buf, 0, "}")
        return node_mut

    @staticmethod
    def _set_expr_guaranteed_nonempty(e: Expr) -> bool:
        if e.op == "set_lit":
            return len(e.args) > 0
        if e.op == "set_range":
            lo, hi = e.args[0], e.args[1]
            return lo.op == "const" and hi.op == "const" and int(lo.args[0]) <= int(hi.args[0])
        if e.op == "set_union":
            return CodeEmitter._set_expr_guaranteed_nonempty(e.args[0]) or CodeEmitter._set_expr_guaranteed_nonempty(e.args[1])
        return False

    def _dom_guaranteed_nonempty_and_total(self, dom: Domain) -> bool:
        if dom.kind == "set":
            if dom.xs.op == "set_range":
                lo, hi = dom.xs.args[0], dom.xs.args[1]
                if lo.op == "const" and hi.op == "const":
                    lo_v, hi_v = int(lo.args[0]), int(hi.args[0])
                    return lo_v <= hi_v and (hi_v - lo_v + 1) <= self.reg.set_cap
                return False
            return is_total_expr(dom.xs, set_cap=self.reg.set_cap, allow_locals=True) and self._set_expr_guaranteed_nonempty(dom.xs)
        if dom.kind == "powerset":
            return (
                dom.offset == 0
                and dom.xs.op == "set_lit"
                and len(dom.xs.args) <= 30
                and is_total_expr(dom.xs, set_cap=self.reg.set_cap, allow_locals=True)
            )
        return False

    @staticmethod
    def _extract_leaf_paths(tree: ActionTree, max_paths: int = 256) -> list[tuple[tuple[tuple[Any, ...], ...], int]] | None:
        out: list[tuple[tuple[tuple[Any, ...], ...], int]] = []

        def walk(idx: int, path: list[tuple[Any, ...]]) -> bool:
            nd = tree.nodes[idx]
            k = nd.kind
            if k == "leaf":
                for pid in nd.payload:
                    out.append((tuple(path), pid))
                    if len(out) > max_paths:
                        return False
                return True
            if k == "any":
                for cid in nd.payload:
                    if not walk(cid, path):
                        return False
                return True
            if k == "guard":
                checks, cid = nd.payload
                return walk(cid, path + [("guard", checks)])
            if k == "branch":
                cond, left, right = nd.payload
                return walk(left, path + [("branch", cond, True)]) and walk(right, path + [("branch", cond, False)])
            if k == "pick":
                pidx, dom, cid = nd.payload
                return walk(cid, path + [("pick", pidx, dom)])
            return False

        if not tree.nodes:
            return []
        if not walk(tree.root, []):
            return None
        return out

    def _emit_projected_path_fn(
        self,
        fn_sig: str,
        state_v: str,
        prefix: str,
        path: tuple[tuple[Any, ...], ...],
        pid: int,
        tree: ActionTree,
        n_picks: int,
        leaf_uses_picks: bool,
        mode: str,  # "match_init" | "match_step" | "enabled"
        buf: list[str],
    ) -> None:
        """Emit one leaf path function looping ONLY over picks actually needed by this leaf."""
        need_val: set[int] = collect_pick_indices(tree.plans[pid], self.m.folds, self.m.helpers)
        actions: list[str] = [""] * len(path)
        for i in range(len(path) - 1, -1, -1):
            item = path[i]
            ik = item[0]
            if ik == "guard":
                for _, ce in item[1]:
                    need_val.update(collect_pick_indices(ce, self.m.folds, self.m.helpers))
                actions[i] = "guard"
            elif ik == "branch":
                need_val.update(collect_pick_indices(item[1], self.m.folds, self.m.helpers))
                actions[i] = "branch"
            elif ik == "pick":
                pidx, dom = item[1], item[2]
                if pidx in need_val:
                    actions[i] = "loop"
                    need_val.discard(pidx)
                    need_val.update(collect_pick_indices(dom, self.m.folds, self.m.helpers))
                elif self._dom_guaranteed_nonempty_and_total(dom):
                    actions[i] = "skip"
                else:
                    actions[i] = "check_nonempty"
                    need_val.update(collect_pick_indices(dom, self.m.folds, self.m.helpers))

        self._reset_ctx()
        self._line(buf, 0, f"{fn_sig} {{")
        has_loops = any(a == "loop" for a in actions)
        if n_picks > 0 and has_loops:
            self._line(buf, 1, f"var picks: [{n_picks}]i64 = [{n_picks}]i64.filled(0)")
            self.picks = {j: f"picks[{j}]" for j in range(n_picks)}

        ind = 1
        open_loops = 0
        is_init = mode == "match_init"
        for item, act in zip(path, actions):
            fail_stmt = "continue" if open_loops > 0 else "return false"
            if act == "skip":
                continue
            if act == "guard":
                for ck, ce in item[1]:
                    v = self._emit_expr(ce, buf, ind, state_v)
                    if ck == "guard":
                        self._line(buf, ind, f"if {v} == 0 {{ {fail_stmt} }}")
                    else:
                        msg = "quint-kova: init assertion failed" if is_init else "quint-kova: assertion failed"
                        self._line(buf, ind, f'if {v} == 0 {{ panic("{msg}") }}')
            elif act == "branch":
                cond, taken = item[1], item[2]
                cv = self._emit_expr(cond, buf, ind, state_v)
                if taken:
                    self._line(buf, ind, f"if {cv} == 0 {{ {fail_stmt} }}")
                else:
                    self._line(buf, ind, f"if {cv} != 0 {{ {fail_stmt} }}")
            elif act == "check_nonempty":
                dom = item[2]
                card_expr, _, _ = self._emit_domain_card(dom, buf, ind, state_v)
                cv = self._tmp("cbnd")
                self._line(buf, ind, f"let {cv}: i64 = {card_expr}")
                self._line(buf, ind, f"if {cv} <= 0 {{ {fail_stmt} }}")
            elif act == "loop":
                pidx, dom = item[1], item[2]
                card_expr, _, _ = self._emit_domain_card(dom, buf, ind, state_v)
                cv = self._tmp("lbnd")
                lv = self._tmp("lpi")
                self._line(buf, ind, f"let {cv}: i64 = {card_expr}")
                self._line(buf, ind, f"if {cv} <= 0 {{ {fail_stmt} }}")
                self._line(buf, ind, f"for {lv} in 0..<usize({cv}) {{")
                ind += 1
                open_loops += 1
                self._line(buf, ind, f"picks[{pidx}] = i64({lv})")

        parg = "picks" if (n_picks > 0 and has_loops) else (f"[{n_picks}]i64.filled(0)" if n_picks > 0 else "")
        muts = self._leaf_mutates(tree.plans[pid], is_init)
        if mode == "match_init":
            self._line(buf, ind, "var cand = zero_state()")
            self._line(buf, ind, f"if cand->{prefix}_act_{pid}({parg}) && cand == target {{ return true }}")
        elif mode == "match_step":
            if muts:
                self._line(buf, ind, "var cand = s")
                self._line(buf, ind, f"if cand->{prefix}_act_{pid}({parg}) && cand == target {{ return true }}")
            else:
                self._line(buf, ind, f"if s.{prefix}_act_{pid}({parg}) && s == target {{ return true }}")
        else:
            if muts:
                self._line(buf, ind, "var cand = s")
                self._line(buf, ind, f"if cand->{prefix}_act_{pid}({parg}) {{ return true }}")
            else:
                self._line(buf, ind, f"if s.{prefix}_act_{pid}({parg}) {{ return true }}")

        while open_loops > 0:
            ind -= 1
            open_loops -= 1
            self._line(buf, ind, "}")
        self._line(buf, 1, "return false")
        self._line(buf, 0, "}")

    def _emit_match_tree(self, prefix: str, tree: ActionTree, is_init: bool, buf: list[str]) -> None:
        """Emit exhaustive replay matcher `match_{prefix}_tree_{root}` using per-leaf pick projection."""
        n_picks = len(tree.pick_names)
        _, uses_picks_in, leaf_uses_picks, uses_state = analyze_tree_usage(tree, self.m.folds, self.m.helpers)
        ret_ty = "bool" if is_init else "i64"
        fail_ret = "false" if is_init else "-1"

        paths = self._extract_leaf_paths(tree) if not uses_picks_in[tree.root] else None
        if paths is not None:
            mode = "match_init" if is_init else "match_step"
            for p_idx, (path, pid) in enumerate(paths):
                if is_init:
                    sig = f"fn (target: State).match_{prefix}_p_{p_idx}() bool"
                    st_v = "target"
                else:
                    sig = f"fn (s: State).match_{prefix}_p_{p_idx}(target: State) bool"
                    st_v = "s"
                self._emit_projected_path_fn(
                    sig, st_v, prefix, path, pid, tree, n_picks, leaf_uses_picks[pid], mode, buf
                )
            if is_init:
                recv = "target" if paths else "_"
                self._line(buf, 0, f"fn ({recv}: State).match_{prefix}_tree_{tree.root}() {ret_ty} {{")
                for p_idx, (_, _) in enumerate(paths):
                    self._line(buf, 1, f"if target.match_{prefix}_p_{p_idx}() {{ return true }}")
            else:
                recv = "s" if paths else "_"
                tp = "target: State" if paths else "_: State"
                self._line(buf, 0, f"fn ({recv}: State).match_{prefix}_tree_{tree.root}({tp}) {ret_ty} {{")
                for p_idx, (_, pid) in enumerate(paths):
                    self._line(buf, 1, f"if s.match_{prefix}_p_{p_idx}(target) {{ return {pid} }}")
            self._line(buf, 1, f"return {fail_ret}")
            self._line(buf, 0, "}")
            return

        for idx, nd in enumerate(tree.nodes):
            self._reset_ctx()
            params: list[str] = []
            if not is_init:
                params.append("target: State")
            if n_picks > 0 and uses_picks_in[idx]:
                params.append(f"picks: [{n_picks}]i64")
                self.picks = {j: f"picks[{j}]" for j in range(n_picks)}
            if is_init:
                recv = "target" if nd.kind in ("leaf", "any", "guard", "branch", "pick") else "_"
                self._line(buf, 0, f"fn ({recv}: State).match_{prefix}_tree_{idx}({', '.join(params)}) {ret_ty} {{")
            else:
                recv = "s" if (uses_state[idx] or nd.kind in ("leaf", "any", "guard", "branch", "pick")) else "_"
                self._line(buf, 0, f"fn ({recv}: State).match_{prefix}_tree_{idx}({', '.join(params)}) {ret_ty} {{")

            def call_child(cid: int, picks_expr: str) -> str:
                cargs: list[str] = []
                if not is_init:
                    cargs.append("target")
                if n_picks > 0 and uses_picks_in[cid]:
                    cargs.append(picks_expr)
                rname = "target" if is_init else "s"
                return f"{rname}.match_{prefix}_tree_{cid}({', '.join(cargs)})"

            k = nd.kind
            if k == "leaf":
                for pid in nd.payload:
                    parg = "picks" if (n_picks > 0 and uses_picks_in[idx]) else (f"[{n_picks}]i64.filled(0)" if n_picks > 0 else "")
                    muts = self._leaf_mutates(tree.plans[pid], is_init)
                    if is_init:
                        self._line(buf, 1, "var cand = zero_state()")
                        self._line(buf, 1, f"if cand->{prefix}_act_{pid}({parg}) && cand == target {{ return true }}")
                    elif muts:
                        self._line(buf, 1, "var cand = s")
                        self._line(buf, 1, f"if cand->{prefix}_act_{pid}({parg}) && cand == target {{ return {pid} }}")
                    else:
                        self._line(buf, 1, f"if s.{prefix}_act_{pid}({parg}) && s == target {{ return {pid} }}")
                self._line(buf, 1, f"return {fail_ret}")
            elif k == "any":
                for cid in nd.payload:
                    if is_init:
                        self._line(buf, 1, f"if {call_child(cid, 'picks')} {{ return true }}")
                    else:
                        rv = self._tmp("mr")
                        self._line(buf, 1, f"let {rv}: i64 = {call_child(cid, 'picks')}")
                        self._line(buf, 1, f"if {rv} >= 0 {{ return {rv} }}")
                self._line(buf, 1, f"return {fail_ret}")
            elif k == "guard":
                checks, cid = nd.payload
                state_v = "target" if is_init else "s"
                for ck, ce in checks:
                    v = self._emit_expr(ce, buf, 1, state_v)
                    if ck == "guard":
                        self._line(buf, 1, f"if {v} == 0 {{ return {fail_ret} }}")
                    else:
                        msg = "quint-kova: init assertion failed" if is_init else "quint-kova: assertion failed"
                        self._line(buf, 1, f'if {v} == 0 {{ panic("{msg}") }}')
                self._line(buf, 1, f"return {call_child(cid, 'picks')}")
            elif k == "branch":
                cond, left, right = nd.payload
                state_v = "target" if is_init else "s"
                cv = self._emit_expr(cond, buf, 1, state_v)
                self._line(buf, 1, f"if {cv} != 0 {{")
                self._line(buf, 2, f"return {call_child(left, 'picks')}")
                self._line(buf, 1, "} else {")
                self._line(buf, 2, f"return {call_child(right, 'picks')}")
                self._line(buf, 1, "}")
            elif k == "pick":
                pidx, dom, cid = nd.payload
                state_v = "target" if is_init else "s"
                card_expr, _, _ = self._emit_domain_card(dom, buf, 1, state_v)
                cv = self._tmp("mbnd")
                base_picks = "picks" if uses_picks_in[idx] else f"[{n_picks}]i64.filled(0)"
                self._line(buf, 1, f"let {cv}: i64 = {card_expr}")
                loop_var = self._tmp("mpi") if uses_picks_in[cid] else "_"
                self._line(buf, 1, f"if {cv} > 0 {{")
                self._line(buf, 2, f"for {loop_var} in 0..<usize({cv}) {{")
                if uses_picks_in[cid]:
                    self._line(buf, 3, f"var next_picks: [{n_picks}]i64 = {base_picks}")
                    self._line(buf, 3, f"next_picks[{pidx}] = i64({loop_var})")
                if is_init:
                    self._line(buf, 3, f"if {call_child(cid, 'next_picks')} {{ return true }}")
                else:
                    rv = self._tmp("mpr")
                    self._line(buf, 3, f"let {rv}: i64 = {call_child(cid, 'next_picks')}")
                    self._line(buf, 3, f"if {rv} >= 0 {{ return {rv} }}")
                self._line(buf, 2, "}")
                self._line(buf, 1, "}")
                self._line(buf, 1, f"return {fail_ret}")
            self._line(buf, 0, "}")

    def _emit_enabled_tree(self, prefix: str, tree: ActionTree, buf: list[str]) -> None:
        """Emit exhaustive enabledness check `enabled_{prefix}_tree_{root}` using per-leaf pick projection."""
        n_picks = len(tree.pick_names)
        _, uses_picks_in, leaf_uses_picks, _ = analyze_tree_usage(tree, self.m.folds, self.m.helpers)

        paths = self._extract_leaf_paths(tree) if not uses_picks_in[tree.root] else None
        if paths is not None:
            for p_idx, (path, pid) in enumerate(paths):
                sig = f"fn (s: State).enabled_{prefix}_p_{p_idx}() bool"
                self._emit_projected_path_fn(
                    sig, "s", prefix, path, pid, tree, n_picks, leaf_uses_picks[pid], "enabled", buf
                )
            recv = "s" if paths else "_"
            self._line(buf, 0, f"fn ({recv}: State).enabled_{prefix}_tree_{tree.root}() bool {{")
            for p_idx, (_, _) in enumerate(paths):
                self._line(buf, 1, f"if s.enabled_{prefix}_p_{p_idx}() {{ return true }}")
            self._line(buf, 1, "return false")
            self._line(buf, 0, "}")
            return

        for idx, nd in enumerate(tree.nodes):
            self._reset_ctx()
            params: list[str] = []
            if n_picks > 0 and uses_picks_in[idx]:
                params.append(f"picks: [{n_picks}]i64")
                self.picks = {j: f"picks[{j}]" for j in range(n_picks)}
            self._line(buf, 0, f"fn (s: State).enabled_{prefix}_tree_{idx}({', '.join(params)}) bool {{")

            def call_child(cid: int, picks_expr: str) -> str:
                cargs = [picks_expr] if (n_picks > 0 and uses_picks_in[cid]) else []
                return f"s.enabled_{prefix}_tree_{cid}({', '.join(cargs)})"

            k = nd.kind
            if k == "leaf":
                for pid in nd.payload:
                    parg = "picks" if (n_picks > 0 and uses_picks_in[idx]) else (f"[{n_picks}]i64.filled(0)" if n_picks > 0 else "")
                    if self._leaf_mutates(tree.plans[pid], False):
                        self._line(buf, 1, "var cand = s")
                        self._line(buf, 1, f"if cand->{prefix}_act_{pid}({parg}) {{ return true }}")
                    else:
                        self._line(buf, 1, f"if s.{prefix}_act_{pid}({parg}) {{ return true }}")
                self._line(buf, 1, "return false")
            elif k == "any":
                for cid in nd.payload:
                    self._line(buf, 1, f"if {call_child(cid, 'picks')} {{ return true }}")
                self._line(buf, 1, "return false")
            elif k == "guard":
                checks, cid = nd.payload
                for ck, ce in checks:
                    v = self._emit_expr(ce, buf, 1, "s")
                    if ck == "guard":
                        self._line(buf, 1, f"if {v} == 0 {{ return false }}")
                    else:
                        self._line(buf, 1, f'if {v} == 0 {{ panic("quint-kova: assertion failed") }}')
                self._line(buf, 1, f"return {call_child(cid, 'picks')}")
            elif k == "branch":
                cond, left, right = nd.payload
                cv = self._emit_expr(cond, buf, 1, "s")
                self._line(buf, 1, f"if {cv} != 0 {{")
                self._line(buf, 2, f"return {call_child(left, 'picks')}")
                self._line(buf, 1, "} else {")
                self._line(buf, 2, f"return {call_child(right, 'picks')}")
                self._line(buf, 1, "}")
            elif k == "pick":
                pidx, dom, cid = nd.payload
                card_expr, _, _ = self._emit_domain_card(dom, buf, 1, "s")
                cv = self._tmp("ebnd")
                base_picks = "picks" if uses_picks_in[idx] else f"[{n_picks}]i64.filled(0)"
                self._line(buf, 1, f"let {cv}: i64 = {card_expr}")
                loop_var = self._tmp("epi") if uses_picks_in[cid] else "_"
                self._line(buf, 1, f"if {cv} > 0 {{")
                self._line(buf, 2, f"for {loop_var} in 0..<usize({cv}) {{")
                if uses_picks_in[cid]:
                    self._line(buf, 3, f"var next_picks: [{n_picks}]i64 = {base_picks}")
                    self._line(buf, 3, f"next_picks[{pidx}] = i64({loop_var})")
                self._line(buf, 3, f"if {call_child(cid, 'next_picks')} {{ return true }}")
                self._line(buf, 2, "}")
                self._line(buf, 1, "}")
                self._line(buf, 1, "return false")
            self._line(buf, 0, "}")

    def _emit_directed_tree(self, dprefix: str, tree: ActionTree, fail_mode: bool, buf: list[str]) -> str:
        """Emit ambiguity-checked directed step wrapper (or fail_action check) from an ActionTree."""
        n_picks = len(tree.pick_names)
        _, uses_picks_in, leaf_uses_picks, _ = analyze_tree_usage(tree, self.m.folds, self.m.helpers)
        for pid, plan in enumerate(tree.plans):
            self._emit_leaf_plan_fn(f"{dprefix}_act_{pid}", plan, n_picks, leaf_uses_picks[pid], False, buf)

        if fail_mode:
            self._emit_enabled_tree(dprefix, tree, buf)
            wname = f"{dprefix}_run"
            self._line(buf, 0, f"fn (s: State).{wname}() bool {{")
            rargs = [f"[{n_picks}]i64.filled(0)"] if (n_picks > 0 and uses_picks_in[tree.root]) else []
            self._line(buf, 1, f"return !s.enabled_{dprefix}_tree_{tree.root}({', '.join(rargs)})")
            self._line(buf, 0, "}")
            return wname

        self.helpers.add("dir_acc")
        for idx, nd in enumerate(tree.nodes):
            self._reset_ctx()
            params = ["acc: mut DirAcc"]
            if n_picks > 0 and uses_picks_in[idx]:
                params.append(f"picks: [{n_picks}]i64")
                self.picks = {j: f"picks[{j}]" for j in range(n_picks)}
            self._line(buf, 0, f"fn (s: State).{dprefix}_node_{idx}({', '.join(params)}) {{")

            def call_child(cid: int, picks_expr: str) -> str:
                cargs = ["mut acc"]
                if n_picks > 0 and uses_picks_in[cid]:
                    cargs.append(picks_expr)
                return f"s.{dprefix}_node_{cid}({', '.join(cargs)})"

            k = nd.kind
            if k == "leaf":
                for pid in nd.payload:
                    parg = "picks" if (n_picks > 0 and uses_picks_in[idx]) else (f"[{n_picks}]i64.filled(0)" if n_picks > 0 else "")
                    muts = self._leaf_mutates(tree.plans[pid], False)
                    if muts:
                        self._line(buf, 1, "var cand = s")
                        self._line(buf, 1, f"if cand->{dprefix}_act_{pid}({parg}) {{")
                    else:
                        self._line(buf, 1, "let cand = s")
                        self._line(buf, 1, f"if cand.{dprefix}_act_{pid}({parg}) {{")
                    self._line(buf, 2, "if acc.found == 0 {")
                    self._line(buf, 3, "acc.state = cand")
                    self._line(buf, 2, "} else if !(cand == acc.state) {")
                    self._line(buf, 3, 'panic("quint-kova: ambiguous nondeterministic step in directed test")')
                    self._line(buf, 2, "}")
                    self._line(buf, 2, "acc.found += 1")
                    self._line(buf, 1, "}")
            elif k == "any":
                for cid in nd.payload:
                    self._line(buf, 1, call_child(cid, "picks"))
            elif k == "guard":
                checks, cid = nd.payload
                for ck, ce in checks:
                    v = self._emit_expr(ce, buf, 1, "s")
                    if ck == "guard":
                        self._line(buf, 1, f"if {v} == 0 {{ return }}")
                    else:
                        self._line(buf, 1, f'if {v} == 0 {{ panic("quint-kova: assertion failed") }}')
                self._line(buf, 1, call_child(cid, "picks"))
            elif k == "branch":
                cond, left, right = nd.payload
                cv = self._emit_expr(cond, buf, 1, "s")
                self._line(buf, 1, f"if {cv} != 0 {{")
                self._line(buf, 2, call_child(left, "picks"))
                self._line(buf, 1, "} else {")
                self._line(buf, 2, call_child(right, "picks"))
                self._line(buf, 1, "}")
            elif k == "pick":
                pidx, dom, cid = nd.payload
                card_expr, _, _ = self._emit_domain_card(dom, buf, 1, "s")
                cv = self._tmp("dbnd")
                base_picks = "picks" if uses_picks_in[idx] else f"[{n_picks}]i64.filled(0)"
                self._line(buf, 1, f"let {cv}: i64 = {card_expr}")
                loop_var = self._tmp("dpi") if uses_picks_in[cid] else "_"
                self._line(buf, 1, f"if {cv} > 0 {{")
                self._line(buf, 2, f"for {loop_var} in 0..<usize({cv}) {{")
                if uses_picks_in[cid]:
                    self._line(buf, 3, f"var next_picks: [{n_picks}]i64 = {base_picks}")
                    self._line(buf, 3, f"next_picks[{pidx}] = i64({loop_var})")
                self._line(buf, 3, call_child(cid, "next_picks"))
                self._line(buf, 2, "}")
                self._line(buf, 1, "}")
            self._line(buf, 0, "}")

        wname = f"{dprefix}_run"
        self._line(buf, 0, f"fn (s: mut State)->{wname}() bool {{")
        self._line(buf, 1, "var acc = DirAcc { found: 0, state: s }")
        rargs = ["mut acc"]
        if n_picks > 0 and uses_picks_in[tree.root]:
            rargs.append(f"[{n_picks}]i64.filled(0)")
        self._line(buf, 1, f"s.{dprefix}_node_{tree.root}({', '.join(rargs)})")
        self._line(buf, 1, "if acc.found == 0 { return false }")
        self._line(buf, 1, "s.* = acc.state")
        self._line(buf, 1, "return true")
        self._line(buf, 0, "}")
        return wname

    # ---- State Methods: Invariants, Observations, Equality, Digest, TokReader ----

    def _emit_state_methods(self, buf: list[str]) -> None:
        # Individual invariant methods + invariants() + first_violated_invariant()
        for i, (_, inv_e) in enumerate(self.m.invariants):
            self._reset_ctx()
            recv = "s" if inv_e.has_slot else "_"
            self._line(buf, 0, f"fn ({recv}: State).inv_{i}() bool {{")
            iv = self._emit_expr(inv_e, buf, 1, "s")
            self._line(buf, 1, f"return {iv} != 0")
            self._line(buf, 0, "}")

        inv_recv = "s" if self.m.invariants else "_"
        self._line(buf, 0, f"fn ({inv_recv}: State).first_failed_invariant() i64 {{")
        for i in range(len(self.m.invariants)):
            self._line(buf, 1, f"if !s.inv_{i}() {{ return {i} }}")
        self._line(buf, 1, "return -1")
        self._line(buf, 0, "}")

        self._line(buf, 0, f"fn ({inv_recv}: State).invariants() bool {{")
        if self.m.invariants:
            self._line(buf, 1, "return s.first_failed_invariant() < 0")
        else:
            self._line(buf, 1, "return true")
        self._line(buf, 0, "}")

        self._line(buf, 0, "fn invariant_name(idx: i64) String {")
        for i, (nm, _) in enumerate(self.m.invariants):
            self._line(buf, 1, f'if idx == {i} {{ return "{_escape_kova_str(nm)}" }}')
        self._line(buf, 1, 'return "unknown"')
        self._line(buf, 0, "}")

        # Observations (only emitted when configured)
        if self.m.observations:
            for i, (_, obs_e) in enumerate(self.m.observations):
                self._reset_ctx()
                recv = "s" if obs_e.has_slot else "_"
                self._line(buf, 0, f"fn ({recv}: State).obs_{i}() bool {{")
                ov = self._emit_expr(obs_e, buf, 1, "s")
                self._line(buf, 1, f"return {ov} != 0")
                self._line(buf, 0, "}")
            self._line(buf, 0, "fn (s: State).check_obs(idx: usize) bool {")
            for i in range(len(self.m.observations)):
                self._line(buf, 1, f"if idx == {i} {{ return s.obs_{i}() }}")
            self._line(buf, 1, 'panic("quint-kova: unknown observation index")')
            self._line(buf, 0, "}")
            self._line(buf, 0, "fn resolve_observation_arg(raw: String) usize {")
            for i, (nm, _) in enumerate(self.m.observations):
                self._line(buf, 1, f'if raw == "{_escape_kova_str(nm)}" {{ return {i} }}')
            self._line(buf, 1, "let parsed = parse_u64_arg(raw)")
            self._line(buf, 1, f'if parsed >= {len(self.m.observations)} {{ panic("quint-kova: unknown observation") }}')
            self._line(buf, 1, "return usize(parsed)")
            self._line(buf, 0, "}")
            self._line(buf, 0, "fn observation_name(idx: usize) String {")
            for i, (nm, _) in enumerate(self.m.observations):
                self._line(buf, 1, f'if idx == {i} {{ return "{_escape_kova_str(nm)}" }}')
            self._line(buf, 1, 'return "unknown"')
            self._line(buf, 0, "}")

        # State equality
        self._line(buf, 0, "fn (a: State) == (b: State) bool {")
        for slot in self.m.slots:
            if isinstance(slot.ty, ScalarT):
                self._line(buf, 1, f"if a.s{slot.index} != b.s{slot.index} {{ return false }}")
            else:
                info = self.reg.register_container(slot.ty)
                self.helpers.add(f"{info.cid}_eq")
                self._line(buf, 1, f"if !(a.s{slot.index} == b.s{slot.index}) {{ return false }}")
        self._line(buf, 1, "return true")
        self._line(buf, 0, "}")

        # State digest (canonical FNV-1a over all slots)
        self._line(buf, 0, "fn (s: State).digest() u64 {")
        self._line(buf, 1, "var h: u64 = 1469598103934665603")
        for slot in self.m.slots:
            if isinstance(slot.ty, ScalarT):
                self._line(buf, 1, f"h = (h ^ u64.wrap(s.s{slot.index})) *% 1099511628211")
            else:
                info = self.reg.register_container(slot.ty)
                self.helpers.add(f"{info.cid}_digest")
                self._line(buf, 1, f"h = s.s{slot.index}.digest(h)")
        self._line(buf, 1, "return h")
        self._line(buf, 0, "}")

        # Recursive ITF TokReader state loader
        self._line(buf, 0, "fn (r: mut TokReader)->read_encoded_state() State {")
        self._line(buf, 1, "var s = zero_state()")
        for slot in self.m.slots:
            if isinstance(slot.ty, ScalarT):
                self._line(buf, 1, f"s.s{slot.index} = r->next_i64()")
            else:
                info = self.reg.register_container(slot.ty)
                self.helpers.add(f"{info.cid}_read")
                self._line(buf, 1, f"s.s{slot.index} = r->read_{info.cid}()")
        self._line(buf, 1, "return s")
        self._line(buf, 0, "}")

    # ---- Runtime Preamble (Demand-Driven, Zero Unused Warnings) ----

    def _close_helper_deps(self) -> None:
        """Compute transitive closure of runtime container helpers so preamble is complete & warning-free."""
        changed = True
        while changed:
            changed = False
            snap = list(self.helpers)
            for h in snap:
                for info in self.reg.order:
                    cid = info.cid
                    if not h.startswith(f"{cid}_"):
                        continue
                    op = h[len(cid) + 1 :]
                    needed: list[str] = []
                    if op == "empty":
                        needed.append(f"{cid}_row_empty")
                    elif op == "row_empty":
                        for lf in info.leaves:
                            if not isinstance(lf, ScalarT):
                                ch = self.reg.by_type[lf]
                                if ch.has_small:
                                    self.reg.small_needed.add(ch.cid)
                                    needed.append(f"{ch.cid}_small_empty")
                                else:
                                    needed.append(f"{ch.cid}_empty")
                    elif op == "eq":
                        needed.append(f"{cid}_row_eq")
                    elif op == "row_eq":
                        for lf in info.leaves:
                            if not isinstance(lf, ScalarT):
                                ch = self.reg.by_type[lf]
                                if ch.has_small:
                                    self.reg.small_needed.add(ch.cid)
                                    needed.append(f"{ch.cid}_small_eq")
                                else:
                                    needed.append(f"{ch.cid}_eq")
                    elif op == "cmp":
                        needed.append(f"{cid}_row_cmp")
                    elif op == "row_cmp":
                        for lf in info.leaves:
                            if not isinstance(lf, ScalarT):
                                ch = self.reg.by_type[lf]
                                if ch.has_small:
                                    self.reg.small_needed.add(ch.cid)
                                    needed.append(f"{ch.cid}_small_cmp")
                                else:
                                    needed.append(f"{ch.cid}_cmp")
                    elif op == "row_cmp_key":
                        for lf in info.leaves[: info.key_leaf_count]:
                            if not isinstance(lf, ScalarT):
                                ch = self.reg.by_type[lf]
                                if ch.has_small:
                                    self.reg.small_needed.add(ch.cid)
                                    needed.append(f"{ch.cid}_small_cmp")
                                else:
                                    needed.append(f"{ch.cid}_cmp")
                    elif op == "insert":
                        needed.append(f"{cid}_insert_mut")
                    elif op in ("insert_mut", "contains"):
                        needed.append(f"{cid}_row_cmp")
                    elif op == "union":
                        needed.append(f"{cid}_insert_mut")
                    elif op in ("exclude", "intersect"):
                        needed.extend([f"{cid}_empty", f"{cid}_contains", f"{cid}_insert_mut"])
                    elif op == "subseteq":
                        needed.append(f"{cid}_contains")
                    elif op == "append":
                        needed.append(f"{cid}_append_mut")
                    elif op == "concat":
                        needed.append(f"{cid}_append_mut")
                    elif op in ("tail", "slice"):
                        needed.extend([f"{cid}_empty", f"{cid}_append_mut"])
                    elif op == "put":
                        needed.append(f"{cid}_put_mut")
                    elif op in ("put_mut", "set", "lookup"):
                        needed.append(f"{cid}_row_cmp_key")
                    elif op == "keys":
                        assert info.key_set_cid is not None
                        needed.extend([f"{info.key_set_cid}_empty", f"{info.key_set_cid}_insert_mut"])
                    elif op == "digest":
                        for lf in info.leaves:
                            if not isinstance(lf, ScalarT):
                                ch = self.reg.by_type[lf]
                                if ch.has_small:
                                    self.reg.small_needed.add(ch.cid)
                                    needed.append(f"{ch.cid}_small_digest")
                                else:
                                    needed.append(f"{ch.cid}_digest")
                    elif op == "small_digest":
                        for lf in info.leaves:
                            if not isinstance(lf, ScalarT):
                                ch = self.reg.by_type[lf]
                                if ch.has_small:
                                    self.reg.small_needed.add(ch.cid)
                                    needed.append(f"{ch.cid}_small_digest")
                                else:
                                    needed.append(f"{ch.cid}_digest")
                    elif op == "read":
                        needed.append(f"{cid}_empty")
                        if info.kind == "set":
                            needed.append(f"{cid}_insert_mut")
                        elif info.kind == "list":
                            needed.append(f"{cid}_append_mut")
                        else:
                            needed.append(f"{cid}_put_mut")
                        for lf in info.leaves:
                            if not isinstance(lf, ScalarT):
                                ch = self.reg.by_type[lf]
                                needed.append(f"{ch.cid}_read")
                                if ch.has_small:
                                    self.reg.small_needed.add(ch.cid)
                                    needed.append(f"{ch.cid}_to_small")
                    elif op == "small_empty":
                        needed.append(f"{cid}_row_empty")
                    elif op == "small_eq":
                        needed.append(f"{cid}_row_eq")
                    elif op == "small_cmp":
                        needed.append(f"{cid}_row_cmp")
                    elif op == "to_small":
                        needed.append(f"{cid}_small_empty")
                    elif op == "from_small":
                        needed.append(f"{cid}_empty")
                    for dep in needed:
                        if dep not in self.helpers:
                            self.helpers.add(dep)
                            changed = True
            for cinfo in self.reg.comp_order:
                if f"{cinfo.cid}_empty" in self.helpers:
                    for lf in cinfo.leaves:
                        if not isinstance(lf, ScalarT):
                            ch = self.reg.by_type[lf]
                            if f"{ch.cid}_empty" not in self.helpers:
                                self.helpers.add(f"{ch.cid}_empty")
                                changed = True

    def _emit_runtime_preamble(self, *, rng_used: bool = True, body_blob: str = "") -> list[str]:
        self._close_helper_deps()
        out: list[str] = [
            "import std",
            "import std::fs",
            "import std::stdout",
            "",
        ]
        out.extend(RNG_STRUCT_KOVA.splitlines())
        if rng_used:
            out.extend(SQUARES_RNG_METHODS_KOVA.splitlines())
        if "pick1" in self.helpers:
            out.extend(PICK1_KOVA.splitlines())
        if "pick_cursor" in self.helpers:
            out.extend(PICK_CURSOR_KOVA.splitlines())
        if "map_domain_count" in self.helpers:
            out.extend(DOMAIN_HELPERS_KOVA.splitlines())
        if "bit" in self.helpers:
            out.extend([
                "fn bit(v: bool) i64 {",
                "    if v { return 1 }",
                "    return 0",
                "}",
            ])
        if "touch_i64" in self.helpers:
            out.append("fn touch_i64(_: i64) {}")
        if "checked_idiv" in self.helpers:
            out.extend([
                "fn checked_idiv(a: i64, b: i64) i64 {",
                '    if b == 0 { panic("quint-kova: division by zero") }',
                '    if a == (-9223372036854775807 - 1) && b == -1 { panic("quint-kova: integer overflow") }',
                "    return a / b",
                "}",
            ])
        if "checked_imod" in self.helpers:
            out.extend([
                "fn checked_imod(a: i64, b: i64) i64 {",
                '    if b == 0 { panic("quint-kova: modulo by zero") }',
                "    if a == (-9223372036854775807 - 1) && b == -1 { return 0 }",
                "    return a % b",
                "}",
            ])
        if "checked_ipow" in self.helpers:
            out.extend([
                "fn checked_ipow(base: i64, exp: i64) i64 {",
                '    if exp < 0 { panic("quint-kova: negative exponent") }',
                '    if base == 0 && exp == 0 { panic("quint-kova: 0^0 undefined") }',
                "    var res: i64 = 1",
                "    var b: i64 = base",
                "    var e: i64 = exp",
                "    for e > 0 {",
                "        if (e % 2) != 0 { res = res * b }",
                "        e = e / 2",
                "        if e > 0 { b = b * b }",
                "    }",
                "    return res",
                "}",
            ])

        # TokReader and CLI integer parser (emitted before container read_* methods)
        out.extend([
            "struct TokReader { bytes: List<u8>, pos: usize }",
            "fn (r: mut TokReader)->next_i64() i64 {",
            "    for r.pos < r.bytes.len() && (r.bytes[r.pos] == 32 || r.bytes[r.pos] == 10 || r.bytes[r.pos] == 13 || r.bytes[r.pos] == 9) {",
            "        r.pos += 1",
            "    }",
            '    if r.pos >= r.bytes.len() { panic("quint-kova: unexpected EOF in replay trace") }',
            "    var neg = false",
            "    if r.bytes[r.pos] == 45 {",
            "        neg = true",
            "        r.pos += 1",
            "    }",
            "    var acc: u64 = 0",
            "    var digits: usize = 0",
            "    for r.pos < r.bytes.len() && r.bytes[r.pos] >= 48 && r.bytes[r.pos] <= 57 {",
            "        acc = acc * 10 + u64(r.bytes[r.pos] - 48)",
            "        r.pos += 1",
            "        digits += 1",
            "    }",
            '    if digits == 0 { panic("quint-kova: invalid integer in replay trace") }',
            "    if neg {",
            "        if acc == 9223372036854775808 { return (-9223372036854775807 - 1) }",
            "        return i64(0) - i64(acc)",
            "    }",
            "    return i64(acc)",
            "}",
            "fn parse_u64_arg(s: String) u64 {",
            "    let b = s.bytes()",
            "    var i: usize = 0",
            "    var base: u64 = 10",
            "    if b.len() >= 2 && b[0] == 48 && (b[1] == 120 || b[1] == 88) {",
            "        base = 16",
            "        i = 2",
            "    }",
            '    if i >= b.len() { panic("quint-kova: empty numeric CLI flag") }',
            "    var acc: u64 = 0",
            "    for i < b.len() {",
            "        let c = b[i]",
            "        var d: u64 = 0",
            "        if c >= 48 && c <= 57 {",
            "            d = u64(c - 48)",
            "        } else if base == 16 && c >= 97 && c <= 102 {",
            "            d = u64(c - 87)",
            "        } else if base == 16 && c >= 65 && c <= 70 {",
            "            d = u64(c - 55)",
            "        } else {",
            '            panic("quint-kova: invalid numeric CLI flag")',
            "        }",
            "        acc = acc * base + d",
            "        i += 1",
            "    }",
            "    return acc",
            "}",
        ])

        # Determine which container structs / row structs are actually referenced so zero unused types emit.
        row_or_small_ops = frozenset({
            "row_empty", "row_eq", "row_cmp", "row_cmp_key", "row_touch",
            "small_empty", "small_eq", "small_cmp", "small_digest",
        })
        slot_types = {s.ty for s in self.m.slots}
        comp_leaf_types = {lf for cinfo in self.reg.comp_order for lf in cinfo.leaves}
        used_top_cids: set[str] = set()
        for info in self.reg.order:
            cid = info.cid
            prefix = f"{cid}_"
            if info.ty in slot_types or info.ty in comp_leaf_types:
                used_top_cids.add(cid)
            elif any(h.startswith(prefix) and h[len(prefix):] not in row_or_small_ops for h in self.helpers):
                used_top_cids.add(cid)
            elif body_blob and re.search(rf"\b{re.escape(info.kova_type)}\b", body_blob):
                used_top_cids.add(cid)
        changed_u = True
        while changed_u:
            changed_u = False
            for info in self.reg.order:
                if info.cid in used_top_cids or info.cid in self.reg.small_needed:
                    for lf in info.leaves:
                        if not isinstance(lf, ScalarT):
                            ch = self.reg.by_type[lf]
                            if not ch.has_small and ch.cid not in used_top_cids:
                                used_top_cids.add(ch.cid)
                                changed_u = True
        used_row_cids: set[str] = set(used_top_cids) | set(self.reg.small_needed)
        for info in self.reg.order:
            if info.key_set_cid is not None and (info.cid in used_top_cids or info.cid in self.reg.small_needed):
                used_row_cids.add(info.key_set_cid)
            elif body_blob and re.search(rf"\b{re.escape(info.row_type)}\b", body_blob):
                used_row_cids.add(info.cid)

        # Bottom-up topological container definitions (zero cycles, zero unused methods/types)
        for info in self.reg.order:
            if info.cid in used_row_cids:
                self._emit_container_runtime(info, out, emit_top_struct=(info.cid in used_top_cids))

        # Compound structs (for compound_ite, helper_*, eval_fold_*)
        for cinfo in self.reg.comp_order:
            f_decls = ", ".join(f"c{j}: {self.reg.kova_type(lf)}" for j, lf in enumerate(cinfo.leaves)) or "unit: i64"
            out.append(f"struct {cinfo.kova_type} {{ {f_decls} }}")
            if f"{cinfo.cid}_empty" in self.helpers:
                f_inits = ", ".join(f"c{j}: {self._zero_leaf(lf)}" for j, lf in enumerate(cinfo.leaves)) or "unit: 0"
                out.append(f"fn empty_{cinfo.cid}() {cinfo.kova_type} {{ return {cinfo.kova_type} {{ {f_inits} }} }}")
            if f"{cinfo.cid}_touch" in self.helpers:
                out.append(f"fn (_: {cinfo.kova_type}).touch() {{}}")

        # State struct
        state_fields = ", ".join(
            f"s{slot.index}: {self.reg.kova_type(slot.ty)}" for slot in self.m.slots
        )
        out.append(f"struct State implements std::Equality {{ {state_fields} }}")
        if "dir_acc" in self.helpers:
            out.append("struct DirAcc { found: usize, state: State }")
        out.append("")
        return out

    def _emit_container_runtime(self, info: ContainerInfo, out: list[str], *, emit_top_struct: bool = True) -> None:
        cid = info.cid
        rt = info.row_type
        kt = info.kova_type
        cap = info.top_cap
        cap_msg = (
            "quint-kova: nested map/collection capacity exceeded"
            if info.depth >= 1
            else (
                "quint-kova: set capacity exceeded"
                if info.kind == "set"
                else (
                    "quint-kova: list capacity exceeded"
                    if info.kind == "list"
                    else "quint-kova: map capacity exceeded"
                )
            )
        )

        # Row struct
        if info.leaves:
            row_decls = ", ".join(f"c{j}: {self.reg.kova_embedded_type(lf)}" for j, lf in enumerate(info.leaves))
        else:
            row_decls = "unit: i64"
        need_row_eq = f"{cid}_row_eq" in self.helpers
        eq_clause = " implements std::Equality" if need_row_eq else ""
        out.append(f"struct {rt}{eq_clause} {{ {row_decls} }}")

        if f"{cid}_row_empty" in self.helpers:
            if info.leaves:
                inits = []
                for j, lf in enumerate(info.leaves):
                    if isinstance(lf, ScalarT):
                        inits.append(f"c{j}: 0")
                    else:
                        ch = self.reg.by_type[lf]
                        inits.append(f"c{j}: empty_{ch.cid}_small()" if ch.has_small else f"c{j}: empty_{ch.cid}()")
                init_s = ", ".join(inits)
            else:
                init_s = "unit: 0"
            out.append(f"fn empty_{cid}_row() {rt} {{ return {rt} {{ {init_s} }} }}")

        if need_row_eq:
            if info.leaves:
                out.append(f"fn (a: {rt}) == (b: {rt}) bool {{")
                for j, lf in enumerate(info.leaves):
                    if isinstance(lf, ScalarT):
                        out.append(f"    if a.c{j} != b.c{j} {{ return false }}")
                    else:
                        out.append(f"    if !(a.c{j} == b.c{j}) {{ return false }}")
                out.append("    return true")
                out.append("}")
            else:
                out.append(f"fn (_: {rt}) == (_: {rt}) bool {{ return true }}")

        if f"{cid}_row_cmp" in self.helpers:
            if info.leaves:
                out.append(f"fn (a: {rt}).cmp(b: {rt}) i64 {{")
                for j, lf in enumerate(info.leaves):
                    if isinstance(lf, ScalarT):
                        out.append(f"    if a.c{j} < b.c{j} {{ return -1 }}")
                        out.append(f"    if a.c{j} > b.c{j} {{ return 1 }}")
                    else:
                        out.append(f"    let d{j}: i64 = a.c{j}.cmp(b.c{j})")
                        out.append(f"    if d{j} != 0 {{ return d{j} }}")
                out.append("    return 0")
                out.append("}")
            else:
                out.append(f"fn (_: {rt}).cmp(_: {rt}) i64 {{ return 0 }}")

        if f"{cid}_row_cmp_key" in self.helpers:
            assert info.key_set_cid is not None
            krt = self.reg.by_cid[info.key_set_cid].row_type
            if info.key_leaf_count > 0:
                out.append(f"fn (a: {rt}).cmp_key(b: {krt}) i64 {{")
                for j in range(info.key_leaf_count):
                    lf = info.leaves[j]
                    if isinstance(lf, ScalarT):
                        out.append(f"    if a.c{j} < b.c{j} {{ return -1 }}")
                        out.append(f"    if a.c{j} > b.c{j} {{ return 1 }}")
                    else:
                        out.append(f"    let d{j}: i64 = a.c{j}.cmp(b.c{j})")
                        out.append(f"    if d{j} != 0 {{ return d{j} }}")
                out.append("    return 0")
                out.append("}")
            else:
                out.append(f"fn (_: {rt}).cmp_key(_: {krt}) i64 {{ return 0 }}")

        if f"{cid}_row_touch" in self.helpers:
            out.append(f"fn (_: {rt}).touch_row() {{}}")

        # Main container struct (only emitted when top-level container type is referenced)
        need_eq = f"{cid}_eq" in self.helpers
        eq_c = " implements std::Equality" if need_eq else ""
        if emit_top_struct:
            out.append(f"struct {kt}{eq_c} {{ len: usize, items: [{cap}]{rt} }}")

        if f"{cid}_empty" in self.helpers:
            out.append(f"fn empty_{cid}() {kt} {{ return {kt} {{ len: 0, items: [{cap}]{rt}.filled(empty_{cid}_row()) }} }}")

        if need_eq:
            out.extend([
                f"fn (a: {kt}) == (b: {kt}) bool {{",
                "    if a.len != b.len { return false }",
                "    for i in 0..<a.len {",
                "        if !(a.items[i] == b.items[i]) { return false }",
                "    }",
                "    return true",
                "}",
            ])

        if f"{cid}_cmp" in self.helpers:
            out.extend([
                f"fn (a: {kt}).cmp(b: {kt}) i64 {{",
                "    var n: usize = a.len",
                "    if b.len < n { n = b.len }",
                "    for i in 0..<n {",
                "        let d: i64 = a.items[i].cmp(b.items[i])",
                "        if d != 0 { return d }",
                "    }",
                "    if a.len < b.len { return -1 }",
                "    if a.len > b.len { return 1 }",
                "    return 0",
                "}",
            ])

        if f"{cid}_digest" in self.helpers:
            if info.leaves:
                out.extend([
                    f"fn (x: {kt}).digest(seed: u64) u64 {{",
                    "    var h: u64 = (seed ^ u64(x.len)) *% 1099511628211",
                    "    for i in 0..<x.len {",
                ])
                for j, lf in enumerate(info.leaves):
                    if isinstance(lf, ScalarT):
                        out.append(f"        h = (h ^ u64.wrap(x.items[i].c{j})) *% 1099511628211")
                    else:
                        out.append(f"        h = x.items[i].c{j}.digest(h)")
                out.extend(["    }", "    return h", "}"])
            else:
                out.append(f"fn (x: {kt}).digest(seed: u64) u64 {{ return (seed ^ u64(x.len)) *% 1099511628211 }}")

        if f"{cid}_read" in self.helpers:
            out.extend([
                f"fn (r: mut TokReader)->read_{cid}() {kt} {{",
                "    let n: usize = usize(r->next_i64())",
                f"    var out: {kt} = empty_{cid}()",
                "    for _ in 0..<n {",
            ])
            rparts: list[str] = []
            for j, lf in enumerate(info.leaves):
                if isinstance(lf, ScalarT):
                    out.append(f"        let f{j}: i64 = r->next_i64()")
                    rparts.append(f"c{j}: f{j}")
                else:
                    ch = self.reg.by_type[lf]
                    out.append(f"        let f{j}: {ch.kova_type} = r->read_{ch.cid}()")
                    rparts.append(f"c{j}: {f'f{j}.to_small()' if ch.has_small else f'f{j}'}")
            rlit = f"{rt} {{ {', '.join(rparts)} }}" if rparts else f"{rt} {{ unit: 0 }}"
            add_m = "insert_mut" if info.kind == "set" else ("append_mut" if info.kind == "list" else "put_row_mut")
            out.extend([
                f"        out->{add_m}({rlit})",
                "    }",
                "    return out",
                "}",
            ])

        if info.kind == "set":
            if f"{cid}_contains" in self.helpers:
                out.extend([
                    f"fn (s: {kt}).contains(v: {rt}) i64 {{",
                    "    for i in 0..<s.len {",
                    "        let d: i64 = s.items[i].cmp(v)",
                    "        if d == 0 { return 1 }",
                    "        if d > 0 { return 0 }",
                    "    }",
                    "    return 0",
                    "}",
                ])
            if f"{cid}_insert_mut" in self.helpers:
                out.extend([
                    f"fn (s: mut {kt})->insert_mut(v: {rt}) {{",
                    "    var pos: usize = 0",
                    "    for pos < s.len && s.items[pos].cmp(v) < 0 { pos += 1 }",
                    "    if pos < s.len && s.items[pos].cmp(v) == 0 { return }",
                    f'    if s.len >= {cap} {{ panic("{cap_msg}") }}',
                    "    var j: usize = s.len",
                    "    for j > pos {",
                    "        s.items[j] = s.items[j - 1]",
                    "        j -= 1",
                    "    }",
                    "    s.items[pos] = v",
                    "    s.len += 1",
                    "}",
                ])
            if f"{cid}_insert" in self.helpers:
                out.extend([
                    f"fn (s: {kt}).insert(v: {rt}) {kt} {{",
                    "    var out = s",
                    "    out->insert_mut(v)",
                    "    return out",
                    "}",
                ])
            if f"{cid}_at" in self.helpers:
                out.extend([
                    f"fn (s: {kt}).at(idx: i64) {rt} {{",
                    '    if idx < 0 || usize(idx) >= s.len { panic("quint-kova: set index out of bounds") }',
                    "    return s.items[usize(idx)]",
                    "}",
                ])
            if f"{cid}_union" in self.helpers:
                out.extend([
                    f"fn (a: {kt}).union(b: {kt}) {kt} {{",
                    "    var out = a",
                    "    for i in 0..<b.len { out->insert_mut(b.items[i]) }",
                    "    return out",
                    "}",
                ])
            if f"{cid}_exclude" in self.helpers:
                out.extend([
                    f"fn (a: {kt}).exclude(b: {kt}) {kt} {{",
                    f"    var out = empty_{cid}()",
                    "    for i in 0..<a.len {",
                    "        if b.contains(a.items[i]) == 0 { out->insert_mut(a.items[i]) }",
                    "    }",
                    "    return out",
                    "}",
                ])
            if f"{cid}_intersect" in self.helpers:
                out.extend([
                    f"fn (a: {kt}).intersect(b: {kt}) {kt} {{",
                    f"    var out = empty_{cid}()",
                    "    for i in 0..<a.len {",
                    "        if b.contains(a.items[i]) != 0 { out->insert_mut(a.items[i]) }",
                    "    }",
                    "    return out",
                    "}",
                ])
            if f"{cid}_subseteq" in self.helpers:
                out.extend([
                    f"fn (a: {kt}).subseteq(b: {kt}) i64 {{",
                    "    for i in 0..<a.len {",
                    "        if b.contains(a.items[i]) == 0 { return 0 }",
                    "    }",
                    "    return 1",
                    "}",
                ])
        elif info.kind == "list":
            if f"{cid}_append_mut" in self.helpers:
                out.extend([
                    f"fn (xs: mut {kt})->append_mut(v: {rt}) {{",
                    f'    if xs.len >= {cap} {{ panic("{cap_msg}") }}',
                    "    xs.items[xs.len] = v",
                    "    xs.len += 1",
                    "}",
                ])
            if f"{cid}_append" in self.helpers:
                out.extend([
                    f"fn (xs: {kt}).append(v: {rt}) {kt} {{",
                    "    var out = xs",
                    "    out->append_mut(v)",
                    "    return out",
                    "}",
                ])
            if f"{cid}_at" in self.helpers:
                out.extend([
                    f"fn (xs: {kt}).at(idx: i64) {rt} {{",
                    '    if idx < 0 || usize(idx) >= xs.len { panic("quint-kova: list index out of bounds") }',
                    "    return xs.items[usize(idx)]",
                    "}",
                ])
            if f"{cid}_head" in self.helpers:
                out.extend([
                    f"fn (xs: {kt}).head() {rt} {{",
                    '    if xs.len == 0 { panic("quint-kova: head on empty list") }',
                    "    return xs.items[0]",
                    "}",
                ])
            if f"{cid}_tail" in self.helpers:
                out.extend([
                    f"fn (xs: {kt}).tail() {kt} {{",
                    '    if xs.len == 0 { panic("quint-kova: tail on empty list") }',
                    f"    var out = empty_{cid}()",
                    "    for i in 1..<xs.len { out->append_mut(xs.items[i]) }",
                    "    return out",
                    "}",
                ])
            if f"{cid}_concat" in self.helpers:
                out.extend([
                    f"fn (a: {kt}).concat(b: {kt}) {kt} {{",
                    "    var out = a",
                    "    for i in 0..<b.len { out->append_mut(b.items[i]) }",
                    "    return out",
                    "}",
                ])
            if f"{cid}_slice" in self.helpers:
                out.extend([
                    f"fn (xs: {kt}).slice(lo: i64, hi: i64) {kt} {{",
                    '    if lo < 0 || hi < lo || usize(hi) > xs.len { panic("quint-kova: slice out of bounds") }',
                    f"    var out = empty_{cid}()",
                    "    for i in usize(lo)..<usize(hi) { out->append_mut(xs.items[i]) }",
                    "    return out",
                    "}",
                ])
            if f"{cid}_replace_at" in self.helpers:
                out.extend([
                    f"fn (xs: {kt}).replace_at(idx: i64, v: {rt}) {kt} {{",
                    '    if idx < 0 || usize(idx) >= xs.len { panic("quint-kova: replaceAt out of bounds") }',
                    "    var out = xs",
                    "    out.items[usize(idx)] = v",
                    "    return out",
                    "}",
                ])
        else:
            # Map
            assert info.key_set_cid is not None
            kinfo = self.reg.by_cid[info.key_set_cid]
            krt = kinfo.row_type
            kst = kinfo.kova_type
            kfields = ", ".join(f"c{j}: row.c{j}" for j in range(info.key_leaf_count)) or "unit: 0"
            if f"{cid}_put_mut" in self.helpers:
                out.extend([
                    f"fn (m: mut {kt})->put_row_mut(row: {rt}) {{",
                    f"    let krow = {krt} {{ {kfields} }}",
                    "    var pos: usize = 0",
                    "    for pos < m.len && m.items[pos].cmp_key(krow) < 0 { pos += 1 }",
                    "    if pos < m.len && m.items[pos].cmp_key(krow) == 0 {",
                    "        m.items[pos] = row",
                    "        return",
                    "    }",
                    f'    if m.len >= {cap} {{ panic("{cap_msg}") }}',
                    "    var j: usize = m.len",
                    "    for j > pos {",
                    "        m.items[j] = m.items[j - 1]",
                    "        j -= 1",
                    "    }",
                    "    m.items[pos] = row",
                    "    m.len += 1",
                    "}",
                ])
            if f"{cid}_put" in self.helpers:
                out.extend([
                    f"fn (m: {kt}).put_row(row: {rt}) {kt} {{",
                    "    var out = m",
                    "    out->put_row_mut(row)",
                    "    return out",
                    "}",
                ])
            if f"{cid}_set" in self.helpers:
                out.extend([
                    f"fn (m: {kt}).set_row(row: {rt}) {kt} {{",
                    f"    let krow = {krt} {{ {kfields} }}",
                    "    for i in 0..<m.len {",
                    "        let d: i64 = m.items[i].cmp_key(krow)",
                    "        if d == 0 {",
                    "            var out = m",
                    "            out.items[i] = row",
                    "            return out",
                    "        }",
                    "        if d > 0 { break }",
                    "    }",
                    '    panic("quint-kova: map set on missing key")',
                    "}",
                ])
            if f"{cid}_lookup" in self.helpers:
                out.extend([
                    f"fn (m: {kt}).lookup(krow: {krt}) {rt} {{",
                    "    for i in 0..<m.len {",
                    "        let d: i64 = m.items[i].cmp_key(krow)",
                    "        if d == 0 { return m.items[i] }",
                    "        if d > 0 { break }",
                    "    }",
                    '    panic("quint-kova: map get on missing key")',
                    "}",
                ])
            if f"{cid}_keys" in self.helpers:
                item_kfields = ", ".join(f"c{j}: m.items[i].c{j}" for j in range(info.key_leaf_count)) or "unit: 0"
                out.extend([
                    f"fn (m: {kt}).keys() {kst} {{",
                    f"    var out = empty_{kinfo.cid}()",
                    f"    for {'i' if info.key_leaf_count > 0 else '_'} in 0..<m.len {{ out->insert_mut({krt} {{ {item_kfields} }}) }}",
                    "    return out",
                    "}",
                ])

        if f"{cid}_touch" in self.helpers:
            out.append(f"fn (_: {kt}).touch() {{}}")

        # Compact inner storage struct (ONLY emitted if actually embedded inside another container)
        if cid in self.reg.small_needed:
            st = info.small_type
            icap = info.inner_cap
            need_seq = f"{cid}_small_eq" in self.helpers
            seq_c = " implements std::Equality" if need_seq else ""
            out.append(f"struct {st}{seq_c} {{ len: usize, items: [{icap}]{rt} }}")
            if f"{cid}_small_empty" in self.helpers:
                out.append(f"fn empty_{cid}_small() {st} {{ return {st} {{ len: 0, items: [{icap}]{rt}.filled(empty_{cid}_row()) }} }}")
            if need_seq:
                out.extend([
                    f"fn (a: {st}) == (b: {st}) bool {{",
                    "    if a.len != b.len { return false }",
                    "    for i in 0..<a.len {",
                    "        if !(a.items[i] == b.items[i]) { return false }",
                    "    }",
                    "    return true",
                    "}",
                ])
            if f"{cid}_small_cmp" in self.helpers:
                out.extend([
                    f"fn (a: {st}).cmp(b: {st}) i64 {{",
                    "    var n: usize = a.len",
                    "    if b.len < n { n = b.len }",
                    "    for i in 0..<n {",
                    "        let d: i64 = a.items[i].cmp(b.items[i])",
                    "        if d != 0 { return d }",
                    "    }",
                    "    if a.len < b.len { return -1 }",
                    "    if a.len > b.len { return 1 }",
                    "    return 0",
                    "}",
                ])
            if f"{cid}_small_digest" in self.helpers:
                if info.leaves:
                    out.extend([
                        f"fn (x: {st}).digest(seed: u64) u64 {{",
                        "    var h: u64 = (seed ^ u64(x.len)) *% 1099511628211",
                        "    for i in 0..<x.len {",
                    ])
                    for j, lf in enumerate(info.leaves):
                        if isinstance(lf, ScalarT):
                            out.append(f"        h = (h ^ u64.wrap(x.items[i].c{j})) *% 1099511628211")
                        else:
                            out.append(f"        h = x.items[i].c{j}.digest(h)")
                    out.extend(["    }", "    return h", "}"])
                else:
                    out.append(f"fn (x: {st}).digest(seed: u64) u64 {{ return (seed ^ u64(x.len)) *% 1099511628211 }}")
            if f"{cid}_to_small" in self.helpers:
                out.extend([
                    f"fn (x: {kt}).to_small() {st} {{",
                    f'    if x.len > {icap} {{ panic("quint-kova: nested map/collection capacity exceeded") }}',
                    f"    var out = empty_{cid}_small()",
                    "    for i in 0..<x.len { out.items[i] = x.items[i] }",
                    "    out.len = x.len",
                    "    return out",
                    "}",
                ])
            if f"{cid}_from_small" in self.helpers:
                out.extend([
                    f"fn (x: {st}).from_small() {kt} {{",
                    f'    if x.len > {cap} {{ panic("{cap_msg}") }}',
                    f"    var out = empty_{cid}()",
                    "    for i in 0..<x.len { out.items[i] = x.items[i] }",
                    "    out.len = x.len",
                    "    return out",
                    "}",
                ])

    # ---- Replay, Named Tests, and Unified CLI ----

    def _emit_replay_and_cli(self, buf: list[str], test_fns: list[tuple[str, str]]) -> None:
        n_step_leaves = len(self.m.step_tree.plans)
        n_obs = len(self.m.observations)
        init_is_det = self.m.init_is_det

        # Replay runner
        init_check = (
            [
                "    if !skip_init_match {",
                "        let exp_init = init_state()",
                "        if !(cur == exp_init) {",
                '            try stdout::print("REPLAY FAIL init state mismatch\\n", io)',
                "            return 1",
                "        }",
                "    }",
            ]
            if init_is_det
            else [
                "    if !skip_init_match && !cur.matches_init() {",
                '        try stdout::print("REPLAY FAIL init state mismatch\\n", io)',
                "        return 1",
                "    }",
            ]
        )
        buf.extend([
            "fn run_replay(path: String, expect_terminal: bool, skip_init_match: bool, io: std::Io) u8!std::IoError {",
            "    var f = try fs::FileReader.open(path, io)",
            "    let text = try f->read_all(64 * 1024 * 1024, io)",
            "    var rd = TokReader { bytes: text.bytes().clone(), pos: 0 }",
            "    let count = usize(rd->next_i64())",
            "    if count == 0 {",
            '        try stdout::print("REPLAY FAIL empty trace\\n", io)',
            "        return 1",
            "    }",
            "    var cur = rd->read_encoded_state()",
            *init_check,
            "    if !cur.invariants() {",
            '        try stdout::print("REPLAY FAIL init invariant false\\n", io)',
            "        return 1",
            "    }",
            "    var matched_transitions: usize = 0",
            f"    var hits: [{n_step_leaves}]u64 = [{n_step_leaves}]u64.filled(0)",
            "    for step in 1..<count {",
            "        let target = rd->read_encoded_state()",
            "        let code: i64 = cur.matches_step(target)",
            "        if code < 0 {",
            '            try stdout::print("REPLAY FAIL missing transition at step=${step}\\n", io)',
            "            return 1",
            "        }",
            "        hits[usize(code)] += 1",
            "        if !target.invariants() {",
            '            try stdout::print("REPLAY FAIL invariant false at step=${step}\\n", io)',
            "            return 1",
            "        }",
            "        cur = target",
            "        matched_transitions += 1",
            "    }",
            "    if expect_terminal {",
            "        if cur.has_enabled_step() {",
            '            try stdout::print("REPLAY FAIL expected terminal state but step is enabled\\n", io)',
            "            return 1",
            "        }",
            "    }",
            "    var distinct_plans: usize = 0",
            '    try stdout::print("REPLAY_HITS", io)',
            f"    for i in 0..<{n_step_leaves} {{",
            "        if hits[i] > 0 {",
            "            distinct_plans += 1",
            '            try stdout::print(" ${i}", io)',
            "        }",
            "    }",
            '    try stdout::print("\\nREPLAY OK states=${count} transitions=${matched_transitions} distinct_plans=${distinct_plans}\\n", io)',
            "    return 0",
            "}",
        ])

        # Named tests runner
        t_param = "check_invs: bool, " if test_fns else "_: bool, "
        self._line(buf, 0, f"fn run_named_tests({t_param}io: std::Io) u8!std::IoError {{")
        if test_fns:
            self._line(buf, 1, "var passed: usize = 0")
            for orig_name, fn_name in test_fns:
                self._line(buf, 1, f"if !{fn_name}(check_invs) {{")
                self._line(buf, 2, f'try stdout::print("TEST FAIL {_escape_kova_str(orig_name)}\\n", io)')
                self._line(buf, 2, "return 1")
                self._line(buf, 1, "}")
                self._line(buf, 1, f'try stdout::print("TEST PASS {_escape_kova_str(orig_name)}\\n", io)')
                self._line(buf, 1, "passed += 1")
            self._line(buf, 1, 'try stdout::print("TESTS OK passed=${passed}\\n", io)')
            self._line(buf, 1, "return 0")
        else:
            self._line(buf, 1, 'try stdout::print("TESTS FAIL no tests found\\n", io)')
            self._line(buf, 1, "return 1")
        self._line(buf, 0, "}")

        # Main CLI
        init_call = "init_state()" if init_is_det else "State.init_state_sim(mut rng)"
        obs_decl = (
            [
                f"    var obs_target: usize = {n_obs}",
                "    var check_all_obs = false",
            ]
            if n_obs > 0
            else []
        )
        obs_flags = (
            [
                '        } else if a.starts_with("--observation=") {',
                '            obs_target = resolve_observation_arg(a.trim_prefix("--observation="))',
                '        } else if a == "--check-all-observations" {',
                "            check_all_obs = true",
            ]
            if n_obs > 0
            else [
                '        } else if a.starts_with("--observation=") || a == "--check-all-observations" {',
                '            panic("quint-kova: no observations compiled into this binary")',
            ]
        )
        obs_state = (
            [f"    var obs_seen: [{n_obs}]bool = [{n_obs}]bool.filled(false)"]
            if n_obs > 0
            else []
        )
        obs_init_check = (
            [
                f"        if obs_target < {n_obs} {{",
                "            if s.check_obs(obs_target) {",
                "                let oname = observation_name(obs_target)",
                '                try stdout::print("OBSERVED name=${oname} idx=${obs_target} runs=${runs} steps=${steps} stopped=${terminal_traces}\\n", io)',
                "                return 0",
                "            }",
                "        } else if check_all_obs {",
                f"            for qi in 0..<{n_obs} {{ if !obs_seen[qi] && s.check_obs(qi) {{ obs_seen[qi] = true }} }}",
                "        }",
            ]
            if n_obs > 0
            else []
        )
        obs_step_check = (
            [
                f"            if obs_target < {n_obs} {{",
                "                if s.check_obs(obs_target) {",
                "                    let oname = observation_name(obs_target)",
                '                    try stdout::print("OBSERVED name=${oname} idx=${obs_target} runs=${runs} steps=${steps} stopped=${terminal_traces}\\n", io)',
                "                    return 0",
                "                }",
                "            } else if check_all_obs {",
                f"                for qi in 0..<{n_obs} {{ if !obs_seen[qi] && s.check_obs(qi) {{ obs_seen[qi] = true }} }}",
                "            }",
            ]
            if n_obs > 0
            else []
        )
        obs_finish = (
            [
                f"    if obs_target < {n_obs} {{",
                "        let oname = observation_name(obs_target)",
                '        try stdout::print("MISSED name=${oname} idx=${obs_target} runs=${runs} steps=${steps} stopped=${terminal_traces}\\n", io)',
                "        return 2",
                "    }",
                "    if check_all_obs {",
                '        try stdout::print("OBS", io)',
                f"        for qi in 0..<{n_obs} {{",
                '            if obs_seen[qi] { try stdout::print(" 1", io) } else { try stdout::print(" 0", io) }',
                "        }",
                '        try stdout::print("\\n", io)',
                "    }",
            ]
            if n_obs > 0
            else []
        )
        allow_term_expr = (
            f"!force_fail_deadlock && (allow_terminal || obs_target < {n_obs})"
            if n_obs > 0
            else "allow_terminal && !force_fail_deadlock"
        )

        step_mutates = self._tree_node_mutates(self.m.step_tree, False)[self.m.step_tree.root]
        step_sim_op = "->" if step_mutates else "."
        state_kw = "var" if step_mutates else "let"
        buf.extend([
            "fn main(args: []String, io: std::Io) u8!std::IoError {",
            "    var mode_tests = false",
            "    var check_test_invs = false",
            "    var allow_terminal = false",
            "    var force_fail_deadlock = false",
            "    var expect_terminal = false",
            "    var skip_init_match = false",
            "    var no_invariant = false",
            "    var mbt_trace = false",
            *obs_decl,
            '    var replay_path: String = ""',
            "    var max_samples: usize = 2000",
            "    var max_steps: usize = 30",
            "    var seed: u64 = 0x1234",
            "    for i in 1..<args.len() {",
            "        let a = args[i]",
            '        if a == "--sim" {',
            '        } else if a == "--tests" {',
            "            mode_tests = true",
            '        } else if a == "--check-invariants" {',
            "            check_test_invs = true",
            '        } else if a == "--allow-terminal" {',
            "            allow_terminal = true",
            '        } else if a == "--fail-on-deadlock" {',
            "            force_fail_deadlock = true",
            '        } else if a == "--expect-terminal" {',
            "            expect_terminal = true",
            '        } else if a == "--skip-init-match" {',
            "            skip_init_match = true",
            '        } else if a == "--no-invariant" {',
            "            no_invariant = true",
            '        } else if a == "--mbt-trace" {',
            "            mbt_trace = true",
            *obs_flags,
            '        } else if a.starts_with("--replay=") {',
            '            replay_path = a.trim_prefix("--replay=").clone()',
            '            if replay_path.len() == 0 { panic("quint-kova: empty --replay path") }',
            '        } else if a.starts_with("--max-samples=") {',
            '            max_samples = usize(parse_u64_arg(a.trim_prefix("--max-samples=")))',
            '            if max_samples == 0 { panic("quint-kova: --max-samples must be >= 1") }',
            '        } else if a.starts_with("--max-steps=") {',
            '            max_steps = usize(parse_u64_arg(a.trim_prefix("--max-steps=")))',
            '            if max_steps == 0 { panic("quint-kova: --max-steps must be >= 1") }',
            '        } else if a.starts_with("--seed=") {',
            '            seed = parse_u64_arg(a.trim_prefix("--seed="))',
            "        } else {",
            '            panic("quint-kova: unrecognized CLI flag")',
            "        }",
            "    }",
            "    if mode_tests { return try run_named_tests(check_test_invs, io) }",
            "    if replay_path.len() > 0 { return try run_replay(replay_path, expect_terminal, skip_init_match, io) }",
            f"    let eff_allow_terminal: bool = {allow_term_expr}",
            "    var rng = Rng { counter: seed }",
            "    var digest: u64 = 0",
            "    var attempted: usize = 0",
            "    var steps: usize = 0",
            "    var runs: usize = 0",
            "    var terminal_traces: usize = 0",
            f"    var plan_hits: [{n_step_leaves}]u64 = [{n_step_leaves}]u64.filled(0)",
            *obs_state,
            "    for sample_idx in 0..<max_samples {",
            "        runs += 1",
            f"        {state_kw} s = {init_call}",
            "        if !no_invariant {",
            "            let failed_i = s.first_failed_invariant()",
            "            if failed_i >= 0 {",
            "                let iname = invariant_name(failed_i)",
            '                try stdout::print("[violation] quint-kova: init invariant violated (${iname}) at run=${runs}\\n", io)',
            "                return 1",
            "            }",
            "        }",
            "        if mbt_trace {",
            "            let d0 = s.digest()",
            '            try stdout::print("TRACE\\t${sample_idx}\\t0\\t${rng.counter}\\t-1\\t${d0}\\n", io)',
            "        }",
            *obs_init_check,
            "        for step_idx in 0..<max_steps {",
            "            attempted += 1",
            f"            var chosen: i64 = s{step_sim_op}step_sim(mut rng)",
            "            if chosen < 0 {",
            "                if eff_allow_terminal {",
            "                    terminal_traces += 1",
            "                    break",
            "                }",
            "                var recovered = false",
            "                if s.has_enabled_step() {",
            f"                    for _ in 0..<{self.max_deadlock_retries} {{",
            "                        attempted += 1",
            f"                        let rch: i64 = s{step_sim_op}step_sim(mut rng)",
            "                        if rch >= 0 {",
            "                            chosen = rch",
            "                            plan_hits[usize(rch)] += 1",
            "                            recovered = true",
            "                            break",
            "                        }",
            "                    }",
            "                }",
            "                if !recovered {",
            '                    panic("quint-kova: deadlock or retry bound exhausted")',
            "                }",
            "            } else {",
            "                plan_hits[usize(chosen)] += 1",
            "            }",
            "            steps += 1",
            "            if !no_invariant {",
            "                let failed_i = s.first_failed_invariant()",
            "                if failed_i >= 0 {",
            "                    let iname = invariant_name(failed_i)",
            '                    try stdout::print("[violation] quint-kova: invariant violated (${iname}) at run=${runs} step=${step_idx + 1}\\n", io)',
            "                    return 1",
            "                }",
            "            }",
            "            let ds = s.digest()",
            "            digest = digest ^ ds",
            "            if mbt_trace {",
            '                try stdout::print("TRACE\\t${sample_idx}\\t${step_idx + 1}\\t${rng.counter}\\t${chosen}\\t${ds}\\n", io)',
            "            }",
            *obs_step_check,
            "        }",
            "    }",
            *obs_finish,
            '    if steps == 0 && !eff_allow_terminal { panic("quint-kova: zero steps executed across all traces") }',
            "    var covered_plans: usize = 0",
            f"    for i in 0..<{n_step_leaves} {{ if plan_hits[i] > 0 {{ covered_plans += 1 }} }}",
            '    try stdout::print("traces=${runs} steps=${steps} attempts=${attempted} digest=${digest} covered_plans=${covered_plans}/'
            + f'{n_step_leaves} terminal_traces=${{terminal_traces}}\\n", io)',
            "    return 0",
            "}",
        ])

    # ---- Build Package Sources ----

    def build_sources(self) -> tuple[str, str, str]:
        body: list[str] = []
        extra_fns: list[str] = []

        self._emit_zero_state_fn(body)

        # Init tree + wrappers
        init_tree = self.m.init_tree
        init_is_det = self.m.init_is_det
        i_uses_rng, i_uses_picks, _, _ = analyze_tree_usage(init_tree, self.m.folds, self.m.helpers)
        self._emit_sim_tree("init", init_tree, is_init=True, buf=body)
        if init_is_det:
            self._line(body, 0, "fn init_state() State {")
            self._line(body, 1, "var s = zero_state()")
            icargs: list[str] = []
            if len(init_tree.pick_names) > 0 and i_uses_picks[init_tree.root]:
                icargs.append(f"[{len(init_tree.pick_names)}]i64.filled(0)")
            self._line(body, 1, f'if !s->init_tree_{init_tree.root}({", ".join(icargs)}) {{ panic("quint-kova: disabled init") }}')
            self._line(body, 1, "return s")
            self._line(body, 0, "}")
        else:
            self._emit_match_tree("init", init_tree, is_init=True, buf=body)
            ir_param = "rng: mut Rng" if i_uses_rng[init_tree.root] else "_: mut Rng"
            self._line(body, 0, f"fn State.init_state_sim({ir_param}) State {{")
            self._line(body, 1, "var s = zero_state()")
            icargs = []
            if i_uses_rng[init_tree.root]:
                icargs.append("mut rng")
            if len(init_tree.pick_names) > 0 and i_uses_picks[init_tree.root]:
                icargs.append(f"[{len(init_tree.pick_names)}]i64.filled(0)")
            self._line(body, 1, f'if !s->init_tree_{init_tree.root}({", ".join(icargs)}) {{ panic("quint-kova: disabled init") }}')
            self._line(body, 1, "return s")
            self._line(body, 0, "}")
            self._line(body, 0, "fn (target: State).matches_init() bool {")
            mcargs = [f"[{len(init_tree.pick_names)}]i64.filled(0)"] if (len(init_tree.pick_names) > 0 and i_uses_picks[init_tree.root]) else []
            self._line(body, 1, f"return target.match_init_tree_{init_tree.root}({', '.join(mcargs)})")
            self._line(body, 0, "}")

        # Step tree + wrappers
        step_tree = self.m.step_tree
        s_uses_rng, s_uses_picks, _, _ = analyze_tree_usage(step_tree, self.m.folds, self.m.helpers)
        s_mut = self._emit_sim_tree("step", step_tree, is_init=False, buf=body)
        self._emit_match_tree("step", step_tree, is_init=False, buf=body)
        self._emit_enabled_tree("step", step_tree, buf=body)

        sr_param = "rng: mut Rng" if s_uses_rng[step_tree.root] else "_: mut Rng"
        if s_mut[step_tree.root]:
            self._line(body, 0, f"fn (s: mut State)->step_sim({sr_param}) i64 {{")
        else:
            self._line(body, 0, f"fn (s: State).step_sim({sr_param}) i64 {{")
        scargs: list[str] = []
        if s_uses_rng[step_tree.root]:
            scargs.append("mut rng")
        if len(step_tree.pick_names) > 0 and s_uses_picks[step_tree.root]:
            scargs.append(f"[{len(step_tree.pick_names)}]i64.filled(0)")
        step_root_op = "->" if s_mut[step_tree.root] else "."
        self._line(body, 1, f"return s{step_root_op}step_tree_{step_tree.root}({', '.join(scargs)})")
        self._line(body, 0, "}")

        self._line(body, 0, "fn (cur: State).matches_step(target: State) i64 {")
        smcargs = ["target"]
        if len(step_tree.pick_names) > 0 and s_uses_picks[step_tree.root]:
            smcargs.append(f"[{len(step_tree.pick_names)}]i64.filled(0)")
        self._line(body, 1, f"return cur.match_step_tree_{step_tree.root}({', '.join(smcargs)})")
        self._line(body, 0, "}")

        self._line(body, 0, "fn (cur: State).has_enabled_step() bool {")
        secargs = [f"[{len(step_tree.pick_names)}]i64.filled(0)"] if (len(step_tree.pick_names) > 0 and s_uses_picks[step_tree.root]) else []
        self._line(body, 1, f"return cur.enabled_step_tree_{step_tree.root}({', '.join(secargs)})")
        self._line(body, 0, "}")

        self._emit_state_methods(body)

        # Named tests
        cinit_n = 0
        dir_n = 0
        cinit_cache: dict[Plan, str] = {}
        dir_cache: dict[tuple[bool, ActionTree], str] = {}
        test_fns: list[tuple[str, str]] = []
        test_file_lines: list[str] = ["import std::testing", ""]

        for t_idx, dt in enumerate(self.m.tests):
            run_fn = f"named_test_{t_idx}"
            test_fns.append((dt.name, run_fn))
            groups = dt.all_case_groups
            simple_single = (
                len(groups) == 1
                and len(groups[0]) == 1
                and not dt.expect_fail
                and groups[0][0][0].kind != "nondet_init_branch"
            )
            group_fn_lists: list[tuple[bool, list[str]]] = []
            c_global = 0
            for grp in groups:
                has_nondet_init = any(cs[0].kind == "nondet_init_branch" for cs in grp)
                g_fns: list[str] = []
                for case_steps in grp:
                    base_name = run_fn if simple_single else f"{run_fn}_c{c_global}"
                    c_global += 1
                    g_fns.append(base_name)
                    ret_ty = "bool" if simple_single else "i64"
                    pass_ret = "true" if simple_single else "1"
                    fail_ret = "false" if simple_single else "2"
                    self._line(body, 0, f"fn {base_name}(check_invs: bool) {ret_ty} {{")
                    has_trailing = len(case_steps) > 1
                    if case_steps[0].kind == "init":
                        kw = "var" if any(st.kind == "action" for st in case_steps[1:]) else "let"
                        self._line(body, 1, f"{kw} s = init_state()")
                    else:
                        assert case_steps[0].kind in ("custom_init", "nondet_init_branch")
                        ci_plan: Plan = case_steps[0].payload
                        cname = cinit_cache.get(ci_plan)
                        if cname is None:
                            cname = f"custom_init_{cinit_n}"
                            cinit_n += 1
                            self._emit_leaf_plan_fn(cname, ci_plan, 0, False, True, extra_fns)
                            cinit_cache[ci_plan] = cname
                        self._line(body, 1, "var s = zero_state()")
                        if case_steps[0].kind == "nondet_init_branch":
                            self._line(body, 1, f"if !s->{cname}() {{ return 0 }}")
                        elif dt.expect_fail and has_trailing:
                            self._line(
                                body, 1, f'if !s->{cname}() {{ panic("quint-kova: prior step failed before .fail()") }}'
                            )
                        elif dt.expect_fail and not has_trailing:
                            self._line(body, 1, f"if !s->{cname}() {{ return {pass_ret} }}")
                        else:
                            self._line(body, 1, f"if !s->{cname}() {{ return {fail_ret} }}")
                    self._line(body, 1, f"if check_invs && !s.invariants() {{ return {fail_ret} }}")

                    for s_idx, st in enumerate(case_steps[1:], start=1):
                        is_last = s_idx == len(case_steps) - 1
                        if st.kind == "action":
                            dtree: ActionTree = st.payload
                            dkey = (False, dtree)
                            wname = dir_cache.get(dkey)
                            if wname is None:
                                wname = self._emit_directed_tree(f"dir_{dir_n}", dtree, False, extra_fns)
                                dir_n += 1
                                dir_cache[dkey] = wname
                            if dt.expect_fail and (not is_last or st.from_reps):
                                self._line(
                                    body,
                                    1,
                                    f'if !s->{wname}() {{ panic("quint-kova: prior step failed before .fail()") }}',
                                )
                            elif dt.expect_fail and is_last:
                                self._line(body, 1, f"if !s->{wname}() {{ return {pass_ret} }}")
                            else:
                                self._line(body, 1, f"if !s->{wname}() {{ return {fail_ret} }}")
                            self._line(body, 1, f"if check_invs && !s.invariants() {{ return {fail_ret} }}")
                        elif st.kind == "fail_action":
                            ftree: ActionTree = st.payload
                            dkey = (True, ftree)
                            wname = dir_cache.get(dkey)
                            if wname is None:
                                wname = self._emit_directed_tree(f"dirf_{dir_n}", ftree, True, extra_fns)
                                dir_n += 1
                                dir_cache[dkey] = wname
                            if dt.expect_fail:
                                self._line(body, 1, f"if !s.{wname}() {{ return {pass_ret} }}")
                            else:
                                self._line(body, 1, f"if !s.{wname}() {{ return {fail_ret} }}")
                        elif st.kind == "expect":
                            self._reset_ctx()
                            ev = self._emit_expr(st.payload, body, 1, "s")
                            if dt.expect_fail:
                                self._line(
                                    body,
                                    1,
                                    f'if {ev} == 0 {{ panic("quint-kova: expect failed inside .fail() test") }}',
                                )
                            else:
                                self._line(body, 1, f"if {ev} == 0 {{ return {fail_ret} }}")
                    end_ret = fail_ret if dt.expect_fail else pass_ret
                    self._line(body, 1, f"return {end_ret}")
                    self._line(body, 0, "}")
                group_fn_lists.append((has_nondet_init, g_fns))

            if not simple_single:
                self._line(body, 0, f"fn {run_fn}(check_invs: bool) bool {{")
                for g_idx, (has_nondet_init, g_fns) in enumerate(group_fn_lists):
                    if has_nondet_init:
                        rv = f"ran_{g_idx}"
                        self._line(body, 1, f"var {rv}: usize = 0")
                        for c_i, cfn in enumerate(g_fns):
                            res_v = f"r_{g_idx}_{c_i}"
                            self._line(body, 1, f"let {res_v}: i64 = {cfn}(check_invs)")
                            self._line(body, 1, f"if {res_v} == 2 {{ return false }}")
                            self._line(body, 1, f"if {res_v} == 1 {{ {rv} += 1 }}")
                        self._line(body, 1, f"if {rv} == 0 {{ return false }}")
                    else:
                        for cfn in g_fns:
                            self._line(body, 1, f"if {cfn}(check_invs) != 1 {{ return false }}")
                self._line(body, 1, "return true")
                self._line(body, 0, "}")

            test_file_lines.append(f'test "{_escape_kova_str(dt.name)}" {{')
            test_file_lines.append(f"    testing::expect({run_fn}(false))")
            test_file_lines.append("}")

        test_file_lines.append('test "quint_kova_init_invariant" {')
        if init_is_det:
            test_file_lines.append("    let s = init_state()")
            test_file_lines.append("    testing::expect(s.invariants())")
        else:
            test_file_lines.append("    var rng = Rng { counter: 0x1234 }")
            test_file_lines.append("    for _ in 0..<16 {")
            test_file_lines.append("        let s = State.init_state_sim(mut rng)")
            test_file_lines.append("        testing::expect(s.invariants())")
            test_file_lines.append("    }")
        test_file_lines.append("}")

        # Emit all transitively called pure helpers & folds
        helper_fold_lines: list[str] = []
        self._emit_helpers_and_folds(helper_fold_lines)

        self._emit_replay_and_cli(body, test_fns)
        rng_used = (
            (not init_is_det and i_uses_rng[init_tree.root])
            or s_uses_rng[step_tree.root]
            or ("pick1" in self.helpers)
            or ("pick_cursor" in self.helpers)
        )
        body_blob = "\n".join(helper_fold_lines + extra_fns + body)
        preamble = self._emit_runtime_preamble(rng_used=rng_used, body_blob=body_blob)

        raw_pkg = "".join(ch.lower() if ch.isalnum() else "_" for ch in self.m.module_name)
        safe_pkg = "_".join(part for part in raw_pkg.split("_") if part) or "model"
        if safe_pkg[0].isdigit():
            safe_pkg = f"m_{safe_pkg}"
        kova_toml = f'name = "{safe_pkg}_qk"\nversion = "0.1.0"\n'
        full_main = "\n".join(preamble + helper_fold_lines + extra_fns + body) + "\n"
        full_test = "\n".join(test_file_lines) + "\n"
        return kova_toml, full_main, full_test

    def emit_package(self, out_dir: pathlib.Path) -> None:
        kova_toml, full_main, full_test = self.build_sources()
        (out_dir / "src").mkdir(parents=True, exist_ok=True)
        (out_dir / "kova.toml").write_text(kova_toml, "utf-8")
        (out_dir / "src/main.kova").write_text(full_main, "utf-8")
        (out_dir / "src/model.test.kova").write_text(full_test, "utf-8")
