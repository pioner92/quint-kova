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

from dataclasses import dataclass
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
    TupT,
    TypeRegistry,
    Unsupported,
    ValT,
    is_total_expr,
    val_leaves,
)

MAX_EMIT_EXPR_VISITS = 150_000
LARGE_BYTES = 1024
OUT_PARAM_BYTES = 256
ARENA_MAX_TOTAL_BYTES = 8 * 1024 * 1024
_STABLE_REF_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*|\[[A-Za-z0-9_]+\])*$")
_PATH_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*|\[[A-Za-z0-9_]+\])*")
_IDX_NORM_RE = re.compile(r"\[[^\]]+\]")
_AR_SUB_RE = re.compile(r"__AR_SUB_(\d+)__")
_AR_PSUB_RE = re.compile(r"__AR_PSUB_(\d+)__")
_ZERO_COST_LEAF_OPS = frozenset({
    "const",
    "slot",
    "pick_index",
    "row_leaf",
    "list_row_leaf",
    "map_val_leaf",
    "fold_acc",
    "local_leaf",
    "helper_param",
    "set_empty",
    "list_empty",
    "map_empty",
})
_TRAP_FREE_QUERY_OPS = frozenset({
    "eq",
    "igt",
    "igte",
    "ilt",
    "ilte",
    "max",
    "min",
    "not",
    "set_subseteq",
    "set_size",
    "set_eq",
    "list_length",
    "list_eq",
    "map_eq",
})


@dataclass(frozen=True)
class _CompoundSlimInfo:
    identical: dict[int, tuple[Any, ...]]
    kept: tuple[int, ...]
    idx_map: dict[int, int]
    slim_ty: ValT | None
    has_t_eff: bool = False
    has_f_eff: bool = False


def _i64_lit(v: int) -> str:
    if v == I64_MIN:
        return "(-9223372036854775807 - 1)"
    return f"i64({v})"


def _q128_lit(v: int) -> str:
    lo = v & ((1 << 64) - 1)
    hi = (v - lo) >> 64
    return f"Qint128 {{ hi: {_i64_lit(hi)}, lo: {lo} }}"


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
            int_width=model.int_width,
        )
        self.m = model
        self.is_i128 = model.int_width == 128
        self.max_deadlock_retries = max_deadlock_retries
        self.tmp_n = 0
        self.emit_visits = 0
        self.helpers: set[str] = set()

        # Demand-driven user helpers and folds (emitted lazily bottom-up)
        self.done_helpers: set[int] = set()
        self.done_folds: set[int] = set()
        self.done_fold_muts: set[int] = set()
        self.helper_fold_lines: list[str] = []
        self._emitting_hf: set[tuple[str, int]] = set()
        self.fn_arena_h: dict[tuple[str, int], int | None] = {}
        self.arena_level_slots: dict[int, dict[str, int]] = {}
        self.arena_type_zexpr: dict[str, str] = {}
        self.arena_type_bytes: dict[str, int] = {}
        self._root_arena_slots: dict[str, int] = {}
        self._path_arena_slots: dict[str, int] = {}
        self._root_uses_arena: bool = False
        self._fold_captures_cache: dict[int, tuple[tuple[str, Any], ...]] = {}
        self._expr_free_leaves_cache: dict[int, set[tuple[str, Any]]] = {}
        self._expr_free_eff_cache: dict[int, set[tuple[str, Any]]] = {}
        self._cit_info_cache: dict[int, _CompoundSlimInfo] = {}
        self._clet_info_cache: dict[int, _CompoundSlimInfo] = {}
        self._fold_mut_cap_cache: dict[int, int | None] = {}

        # Helper leaf-slicing & return pass-through analysis
        self._analyzing_helpers: set[int] = set()
        self.helper_analyzed: set[int] = set()
        self.helper_passthrough: dict[int, dict[int, tuple[int, int]]] = {}
        self.helper_passthrough_targets: dict[int, set[tuple[int, int]]] = {}
        self.helper_kept_ret: dict[int, tuple[int, ...]] = {}
        self.helper_ret_index_map: dict[int, dict[int, int]] = {}
        self.helper_ret_slim_ty: dict[int, ValT | None] = {}
        self.helper_used_leaves: dict[int, tuple[tuple[int, int], ...]] = {}
        self.helper_used_leaves_set: dict[int, set[tuple[int, int]]] = {}

        # Active expression emission context
        self.scopes: list[dict[Expr, str]] = [{}]
        self.rows: dict[tuple[str, int], tuple[str, ValT, bool]] = {}
        # maps ("row"|"list_row"|"map_val", tok) -> (var_name, elem_ty, is_container_row)
        self.accs: dict[int, tuple[str, ValT]] = {}
        self.local_arg_leaves: dict[tuple[int, int], str] = {}
        self.helper_arg_leaves: dict[tuple[int, int, int], str] = {}
        self.picks: dict[int, str] = {}
        self.immut_vars: set[str] = set()
        self.loop_hoist_stack: list[list[str]] = []
        self._cur_arena_active: bool = False
        self._cur_arena_counts: dict[str, int] = {}
        self._cur_arena_bytes: int = 0
        self._cur_arena_max_callee: int = -1

        # Register all state slot types upfront so State layout is deterministic.
        for slot in self.m.slots:
            if not isinstance(slot.ty, ScalarT):
                self.reg.register_container(slot.ty)

        self._analyze_all_helpers()

    def _tmp(self, prefix: str = "v") -> str:
        self.tmp_n += 1
        return f"{prefix}{self.tmp_n}"

    def _line(self, buf: list[str], indent: int, text: str) -> None:
        buf.append("    " * indent + text)

    def _reset_ctx(self, *, arena_active: bool = False) -> None:
        self.scopes = [{}]
        self.rows = {}
        self.accs = {}
        self.local_arg_leaves = {}
        self.helper_arg_leaves = {}
        self.picks = {}
        self.immut_vars = set()
        self.loop_hoist_stack = []
        self._cur_arena_active = arena_active
        self._cur_arena_counts = {}
        self._cur_arena_bytes = 0
        self._cur_arena_max_callee = -1

    def _save_ctx(self) -> tuple[Any, ...]:
        return (
            self.scopes,
            self.rows,
            self.accs,
            self.local_arg_leaves,
            self.helper_arg_leaves,
            self.picks,
            self.immut_vars,
            self.loop_hoist_stack,
            self._cur_arena_active,
            self._cur_arena_counts,
            self._cur_arena_bytes,
            self._cur_arena_max_callee,
        )

    def _restore_ctx(self, snap: tuple[Any, ...]) -> None:
        (
            self.scopes,
            self.rows,
            self.accs,
            self.local_arg_leaves,
            self.helper_arg_leaves,
            self.picks,
            self.immut_vars,
            self.loop_hoist_stack,
            self._cur_arena_active,
            self._cur_arena_counts,
            self._cur_arena_bytes,
            self._cur_arena_max_callee,
        ) = snap

    def _arena_committed_bytes(self) -> int:
        total = 0
        for slots in self.arena_level_slots.values():
            for kty, cnt in slots.items():
                total += cnt * self.arena_type_bytes.get(kty, 0)
        for kty, cnt in self._root_arena_slots.items():
            total += cnt * self.arena_type_bytes.get(kty, 0)
        for kty, cnt in self._path_arena_slots.items():
            total += cnt * self.arena_type_bytes.get(kty, 0)
        return total

    def _alloc_buf_var(self, val_ty: ValT, prefix: str, buf: list[str], indent: int) -> str:
        kty, zexpr = self._zero_val_type(val_ty)
        bsize = self.reg.val_bytes(val_ty)
        if self._cur_arena_active and bsize >= OUT_PARAM_BYTES:
            if (
                self._cur_arena_bytes + bsize <= ARENA_MAX_TOTAL_BYTES // 2
                and self._arena_committed_bytes() + self._cur_arena_bytes + bsize <= ARENA_MAX_TOTAL_BYTES
            ):
                idx = self._cur_arena_counts.get(kty, 0)
                self._cur_arena_counts[kty] = idx + 1
                self._cur_arena_bytes += bsize
                self.arena_type_zexpr[kty] = zexpr
                self.arena_type_bytes[kty] = bsize
                return f"ar.s_{kty.lower()}_{idx}[0]"
        v = self._tmp(prefix)
        decl = f"var {v}: {kty} = {zexpr}"
        if self.loop_hoist_stack:
            self.loop_hoist_stack[-1].append(decl)
        else:
            self._line(buf, indent, decl)
        return v

    @staticmethod
    def _ar_param_tok(has_other_params: bool, uses_ar: bool) -> str:
        if uses_ar:
            return "__AR_PN__" if has_other_params else "__AR_P0__"
        return "__AR_PUN__" if has_other_params else "__AR_PU0__"

    @staticmethod
    def _ar_arg_tok(has_other_args: bool, *, box: bool = False) -> str:
        if box:
            return "__AR_BN__" if has_other_args else "__AR_B0__"
        return "__AR_AN__" if has_other_args else "__AR_A0__"

    @staticmethod
    def _ar_path_param_tok(has_other_params: bool, mode: str) -> str:
        # mode: "used" | "leaf" | "unused"
        if mode == "used":
            return "__AR_PPN__" if has_other_params else "__AR_PP0__"
        if mode == "leaf":
            return "__AR_PPNL__" if has_other_params else "__AR_PP0L__"
        return "__AR_PPUN__" if has_other_params else "__AR_PPU0__"

    @staticmethod
    def _ar_path_arg_tok(has_other_args: bool, *, to_leaf: bool = False, box: bool = False) -> str:
        if box:
            if to_leaf:
                return "__AR_BLN__" if has_other_args else "__AR_BL0__"
            return "__AR_BPN__" if has_other_args else "__AR_BP0__"
        if to_leaf:
            return "__AR_PLAN__" if has_other_args else "__AR_PLA0__"
        return "__AR_PAN__" if has_other_args else "__AR_PA0__"

    @staticmethod
    def _resolve_ar_subs(lines: list[str], my_h: int) -> list[str]:
        def repl(m: re.Match[str]) -> str:
            hg = int(m.group(1))
            assert my_h >= hg, f"arena height inversion: caller {my_h} < callee {hg}"
            return "ar" + ".sub" * (my_h - hg)

        return [_AR_SUB_RE.sub(repl, ln) for ln in lines]

    @staticmethod
    def _resolve_ar_psubs(lines: list[str], path_h: int) -> list[str]:
        def repl(m: re.Match[str]) -> str:
            hg = int(m.group(1))
            assert path_h >= hg, f"path arena height inversion: caller {path_h} < callee {hg}"
            return "ar" + ".sub" * (path_h - hg)

        return [_AR_PSUB_RE.sub(repl, ln) for ln in lines]

    def _finalize_root_fn_arena(self, fn_body: list[str]) -> bool:
        has_locals = bool(self._cur_arena_counts)
        if has_locals:
            for kty, cnt in self._cur_arena_counts.items():
                if cnt > self._root_arena_slots.get(kty, 0):
                    self._root_arena_slots[kty] = cnt
        if has_locals or self._cur_arena_max_callee >= 0:
            self._root_uses_arena = True
            return True
        return any("__AR_A" in ln or "__AR_SUB_" in ln for ln in fn_body)

    def _finalize_path_fn_arena(self, fn_body: list[str]) -> str:
        """Record path-tier arena usage, rewrite __AR_SUB_ -> __AR_PSUB_, return param mode."""
        has_locals = bool(self._cur_arena_counts)
        if has_locals:
            for kty, cnt in self._cur_arena_counts.items():
                if cnt > self._path_arena_slots.get(kty, 0):
                    self._path_arena_slots[kty] = cnt
        for i, ln in enumerate(fn_body):
            if "__AR_SUB_" in ln:
                fn_body[i] = ln.replace("__AR_SUB_", "__AR_PSUB_")
        if has_locals or self._cur_arena_max_callee >= 0:
            return "used"
        if any("__AR_PA" in ln or "__AR_PSUB_" in ln for ln in fn_body):
            return "used"
        if any("__AR_PLA" in ln for ln in fn_body):
            return "leaf"
        return "unused"

    def _flush_loop_hoists(self, hoists: list[str], buf: list[str], hdr_pos: int, indent: int) -> None:
        if not hoists:
            return
        if self.loop_hoist_stack:
            self.loop_hoist_stack[-1].extend(hoists)
        else:
            pad = "    " * indent
            buf[hdr_pos:hdr_pos] = [pad + h for h in hoists]

    def _helper_uses_out_param(self, hid: int) -> bool:
        slim = self.helper_ret_slim_ty[hid]
        return slim is not None and self.reg.val_bytes(slim) >= OUT_PARAM_BYTES

    def _fold_uses_out_param(self, fid: int) -> bool:
        return self.reg.val_bytes(self.m.folds[fid].acc_type) >= OUT_PARAM_BYTES

    def _fold_body_may_mutate_acc(self, acc_tok: int, e: Expr) -> bool:
        tgt, _ = self._resolve_pure_leaf(e, {})
        if tgt == ("fold_acc", acc_tok, 0):
            return False
        if e.op == "seq":
            return self._fold_body_may_mutate_acc(acc_tok, e.args[1])
        if e.op == "let_val":
            return self._fold_body_may_mutate_acc(acc_tok, e.args[3])
        if e.op == "ite":
            return self._fold_body_may_mutate_acc(acc_tok, e.args[1]) or self._fold_body_may_mutate_acc(acc_tok, e.args[2])
        return True

    def _fold_mut_init_cap(self, fid: int) -> int | None:
        if fid in self._fold_mut_cap_cache:
            return self._fold_mut_cap_cache[fid]
        fd = self.m.folds[fid]
        res: int | None = None
        if fd.op not in ("set_fold_single", "set_fold_singleton_acc"):
            acc_leaves = val_leaves(fd.acc_type)
            if (
                len(acc_leaves) == 1
                and not isinstance(acc_leaves[0], ScalarT)
                and self.reg.leaf_bytes(acc_leaves[0]) >= OUT_PARAM_BYTES
                and self._fold_body_may_mutate_acc(fd.acc_tok, fd.body_leaves[0])
            ):
                init_e = fd.init_leaves[0]
                init_cap: tuple[str, Any] | None = None
                if init_e.op == "fold_acc" and len(val_leaves(self.m.acc_types[int(init_e.args[0])])) == 1:
                    init_cap = ("fold_acc", int(init_e.args[0]))
                elif init_e.op == "local_leaf":
                    init_cap = ("local_leaf", (int(init_e.args[0]), int(init_e.args[1])))
                elif init_e.op == "helper_param":
                    init_cap = ("helper_param_leaf", (int(init_e.args[0]), int(init_e.args[1]), int(init_e.args[2])))
                if init_cap is not None:
                    caps = self._fold_captures(fid)
                    if init_cap in caps:
                        row_kind = "list_row" if fd.op == "list_foldl" else "row"
                        other_free = (
                            self._expr_free_leaves(fd.coll)
                            | (self._expr_free_leaves(fd.body_leaves) - {(row_kind, fd.row_tok), ("fold_acc", fd.acc_tok)})
                            | (self._expr_free_leaves(fd.sentinel_checks) - {(row_kind, fd.row_tok), ("fold_acc", fd.acc_tok)})
                        )
                        if init_cap not in other_free:
                            res = caps.index(init_cap)
        self._fold_mut_cap_cache[fid] = res
        return res

    @staticmethod
    def _args_alias_dst(dst: str, args: list[str]) -> bool:
        ndst = _IDX_NORM_RE.sub("[*]", dst)
        for arg in args:
            for m in _PATH_TOKEN_RE.finditer(arg):
                tok = _IDX_NORM_RE.sub("[*]", m.group(0))
                if (
                    tok == ndst
                    or tok.startswith(ndst + ".")
                    or tok.startswith(ndst + "[")
                    or ndst.startswith(tok + ".")
                    or ndst.startswith(tok + "[")
                ):
                    return True
        return False

    def _expr_reads_slot(self, x: Any, slot: SlotSpec) -> bool:
        visited: set[int] = set()

        def walk(v: Any) -> bool:
            if isinstance(v, tuple):
                return any(walk(c) for c in v)
            if not isinstance(v, Expr):
                return False
            eid = id(v)
            if eid in visited:
                return False
            visited.add(eid)
            if v.op == "slot":
                return v.args[0] == slot
            if v.op == "helper_call":
                if self.m.helpers[int(v.args[0])].uses_state:
                    return True
            elif v.op == "fold_eval":
                if self.m.folds[int(v.args[0])].uses_state:
                    return True
            return walk(v.args)

        return walk(x)

    def _is_stable_ref(self, code: str, state_var: str) -> bool:
        if not _STABLE_REF_RE.fullmatch(code):
            return False
        parts = code.split(".")
        root = parts[0]
        if root == state_var or root in self.immut_vars:
            return True
        if len(parts) >= 2 and (
            f"{parts[0]}.{parts[1]}" in self.immut_vars
            or f"{parts[0]}.{parts[1].split('[', 1)[0]}" in self.immut_vars
        ):
            return True
        return False

    def _bind_stable(
        self,
        code: str,
        kova_ty: str,
        prefix: str,
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> str:
        if self._is_stable_ref(code, state_var):
            return code
        v = self._tmp(prefix)
        self._line(buf, indent, f"let {v}: {kova_ty} = {code}")
        self.immut_vars.add(v)
        return v

    def _cap_msg(self, info: ContainerInfo) -> str:
        if info.depth >= 1:
            return "quint-kova: nested map/collection capacity exceeded"
        if info.kind == "set":
            return "quint-kova: set capacity exceeded"
        if info.kind == "list":
            return "quint-kova: list capacity exceeded"
        return "quint-kova: map capacity exceeded"

    def _is_q128(self, t: ExprT | ValT | None) -> bool:
        return self.is_i128 and isinstance(t, ScalarT) and t.kind == "int"

    def _int_kty(self) -> str:
        return "Qint128" if self.is_i128 else "i64"

    def _int_lit(self, v: int) -> str:
        return _q128_lit(v) if self.is_i128 else _i64_lit(v)

    def _from_i64_to_int(self, code: str) -> str:
        if self.is_i128:
            self.helpers.add("q128_from_i64")
            return f"q128_from_i64({code})"
        return code

    def _int_to_i64_checked(self, code: str) -> str:
        if self.is_i128:
            self.helpers.add("q128_to_i64_checked")
            return f"({code}).to_i64_checked()"
        return code

    def _zero_leaf(self, ty: LeafT) -> str:
        if isinstance(ty, ScalarT):
            return _q128_lit(0) if self._is_q128(ty) else "i64(0)"
        info = self.reg.register_container(ty)
        self.helpers.add(f"{info.cid}_empty")
        return f"empty_{info.cid}()"

    def _zero_val_type(self, ty: ValT) -> tuple[str, str]:
        """Return (kova_type, zero_expr) for a ValT (single leaf, Comp, or empty unit)."""
        leaves = val_leaves(ty)
        if len(leaves) == 0:
            return self._int_kty(), self._int_lit(0)
        if len(leaves) == 1:
            return self.reg.kova_type(leaves[0]), self._zero_leaf(leaves[0])
        cinfo = self.reg.register_compound(ty)
        self.helpers.add(f"{cinfo.cid}_empty")
        return cinfo.kova_type, f"empty_{cinfo.cid}()"

    def _val_kova_type(self, ty: ValT) -> str:
        leaves = val_leaves(ty)
        if len(leaves) == 0:
            return self._int_kty()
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
            if isinstance(lf, ScalarT):
                v = self._emit_expr(e, buf, indent, state_var)
                parts.append(f"c{j}: {v}")
            else:
                cinfo = self.reg.register_container(lf)
                if cinfo.has_small:
                    if e.op in ("set_empty", "list_empty", "map_empty"):
                        self.reg.small_needed.add(cinfo.cid)
                        self.helpers.add(f"{cinfo.cid}_small_empty")
                        parts.append(f"c{j}: empty_{cinfo.cid}_small()")
                    else:
                        v, is_sm = self._emit_expr_maybe_small(e, buf, indent, state_var)
                        if is_sm:
                            parts.append(f"c{j}: {v}")
                        else:
                            parts.append(f"c{j}: {self._to_embedded(v, lf)}")
                else:
                    v = self._emit_expr(e, buf, indent, state_var)
                    parts.append(f"c{j}: {v}")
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
            return self._int_lit(0)
        if len(leaves) == 1:
            return self._emit_expr(leaf_exprs[0], buf, indent, state_var)
        # Zero-copy pass-through when all leaves come verbatim in order from an existing compound var.
        first = leaf_exprs[0]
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
            first.op in ("compound_get", "helper_get", "fold_get")
            and self._effective_expr_ty(first.args[0]) == CompoundRefT(ty)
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
            if self._is_q128(ty):
                self.helpers.add("q128_touch")
                self._line(buf, indent, f"({val_code}).touch()")
            else:
                self.helpers.add("touch_i64")
                self._line(buf, indent, f"touch_i64({val_code})")
        elif isinstance(ty, CompoundRefT):
            leaves = val_leaves(ty.schema)
            if len(leaves) == 0:
                if self.is_i128:
                    self.helpers.add("q128_touch")
                    self._line(buf, indent, f"({val_code}).touch()")
                else:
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

    def _effective_expr_ty(self, e: Expr) -> ExprT | None:
        """Return the effective emitted ExprT of e (None if e is void/0-kept-leaf)."""
        op = e.op
        if op == "helper_call":
            slim = self.helper_ret_slim_ty[int(e.args[0])]
            if slim is None:
                return None
            leaves = val_leaves(slim)
            if len(leaves) == 0:
                return None
            if len(leaves) == 1:
                return leaves[0]
            return CompoundRefT(slim)
        if op == "compound_ite":
            info = self._analyze_compound_ite(e)
            if info.slim_ty is None:
                return None
            leaves = val_leaves(info.slim_ty)
            if len(leaves) == 0:
                return None
            if len(leaves) == 1:
                return leaves[0]
            return CompoundRefT(info.slim_ty)
        if op == "compound_let":
            info = self._analyze_compound_let(e)
            if info.slim_ty is None:
                return None
            leaves = val_leaves(info.slim_ty)
            if len(leaves) == 0:
                return None
            if len(leaves) == 1:
                return leaves[0]
            return CompoundRefT(info.slim_ty)
        return e.ty

    def _emit_effect_only(self, e: Expr, buf: list[str], indent: int, state_var: str) -> None:
        """Evaluate an expression strictly for runtime trap/panic side effects without unnecessary copies."""
        op = e.op
        a = e.args
        if op in _ZERO_COST_LEAF_OPS:
            return
        if op == "seq":
            self._emit_effect_only(a[0], buf, indent, state_var)
            self._emit_effect_only(a[1], buf, indent, state_var)
            return
        if op in _TRAP_FREE_QUERY_OPS:
            for child in a:
                if isinstance(child, Expr):
                    self._emit_effect_only(child, buf, indent, state_var)
            return
        if op == "set_contains":
            self._emit_effect_only(a[0], buf, indent, state_var)
            for ve in a[1]:
                self._emit_effect_only(ve, buf, indent, state_var)
            return
        if op == "let_val":
            lid, lty, rhs_leaves, body_e = int(a[0]), a[1], a[2], a[3]
            body_free = self._expr_free_leaves_effect(body_e)
            l_leaves = val_leaves(lty)
            bound: list[int] = []
            for li, re_e in enumerate(rhs_leaves):
                if ("local_leaf", (lid, li)) in body_free:
                    code = self._emit_expr(re_e, buf, indent, state_var)
                    ref = self._bind_stable(code, self.reg.kova_type(l_leaves[li]), "lv", buf, indent, state_var)
                    self.local_arg_leaves[(lid, li)] = ref
                    bound.append(li)
                else:
                    self._emit_effect_only(re_e, buf, indent, state_var)
            if bound:
                self.scopes.append({})
                try:
                    self._emit_effect_only(body_e, buf, indent, state_var)
                finally:
                    self.scopes.pop()
                    for li in bound:
                        del self.local_arg_leaves[(lid, li)]
            else:
                self._emit_effect_only(body_e, buf, indent, state_var)
            return
        if op in ("compound_get", "helper_get", "fold_get", "set_at_leaf", "list_nth_leaf", "list_head_leaf", "map_get_leaf"):
            base_e: Expr = a[0]
            # Already evaluated in an enclosing scope? Nothing to do!
            for scope in reversed(self.scopes):
                if base_e in scope:
                    return
            ev = self._emit_expr(base_e, buf, indent, state_var)
            if base_e.op in ("map_lookup", "set_at", "list_nth", "list_head", "set_get_only") and isinstance(base_e.ty, CompoundRefT):
                coll_e = base_e.args[0]
                assert isinstance(coll_e.ty, (SetT, ListT, MapT))
                cinfo = self.reg.register_container(coll_e.ty)
                self.helpers.add(f"{cinfo.cid}_row_touch")
                self._line(buf, indent, f"({ev}).touch_row()")
            else:
                eff_ty = self._effective_expr_ty(base_e)
                if eff_ty is not None:
                    self._emit_touch(ev, eff_ty, buf, indent)
            return
        for scope in reversed(self.scopes):
            if e in scope:
                return
        ev = self._emit_expr(e, buf, indent, state_var)
        eff_ty = self._effective_expr_ty(e)
        if eff_ty is not None:
            self._emit_touch(ev, eff_ty, buf, indent)

    def _emit_expr_maybe_small(self, e: Expr, buf: list[str], indent: int, state_var: str = "s") -> tuple[str, bool]:
        """Emit container expr, returning (code, True) when an embedded Small value can be used directly."""
        op = e.op
        a = e.args
        ty = e.ty
        if op == "seq":
            self._emit_effect_only(a[0], buf, indent, state_var)
            return self._emit_expr_maybe_small(a[1], buf, indent, state_var)
        if not isinstance(ty, (SetT, ListT, MapT)):
            return self._emit_expr(e, buf, indent, state_var), False
        info = self.reg.register_container(ty)
        if not info.has_small:
            return self._emit_expr(e, buf, indent, state_var), False
        if op in ("row_leaf", "list_row_leaf"):
            kind = "row" if op == "row_leaf" else "list_row"
            tok, idx = int(a[0]), int(a[1])
            var_name, _elem_ty, is_crow = self.rows[(kind, tok)]
            if is_crow:
                self.reg.small_needed.add(info.cid)
                return f"{var_name}.c{idx}", True
        elif op in ("set_at_leaf", "list_nth_leaf", "list_head_leaf"):
            base = self._emit_expr(a[0], buf, indent, state_var)
            self.reg.small_needed.add(info.cid)
            return f"{base}.c{int(a[1])}", True
        elif op == "map_get_leaf":
            lookup_e: Expr = a[0]
            base = self._emit_expr(lookup_e, buf, indent, state_var)
            m_expr: Expr = lookup_e.args[0]
            assert isinstance(m_expr.ty, MapT)
            minfo = self.reg.register_container(m_expr.ty)
            leaf_idx = minfo.key_leaf_count + int(a[1])
            self.reg.small_needed.add(info.cid)
            return f"{base}.c{leaf_idx}", True
        return self._emit_expr(e, buf, indent, state_var), False

    # ---- Helper Slicing, Pass-Through Resolution & Leaf-Level Free Analysis ----

    def _is_zero_effect(self, e: Expr) -> bool:
        op = e.op
        if op in _ZERO_COST_LEAF_OPS:
            return True
        if op == "seq":
            return self._is_zero_effect(e.args[0]) and self._is_zero_effect(e.args[1])
        if op in _TRAP_FREE_QUERY_OPS:
            return all(self._is_zero_effect(c) for c in e.args if isinstance(c, Expr))
        if op == "set_contains":
            return self._is_zero_effect(e.args[0]) and all(self._is_zero_effect(v) for v in e.args[1])
        return False

    def _should_precache_pt_arg(self, ae: Expr) -> bool:
        return ae.op == "let_val" and not self._is_zero_effect(ae) and self._resolve_pure_leaf(ae, {})[0] is None

    def _resolve_pure_leaf(
        self,
        e: Expr,
        local_map: dict[int, tuple[Expr, ...]],
    ) -> tuple[tuple[Any, ...] | None, tuple[Expr, ...]]:
        """Resolve an Expr to a zero-copy pure leaf identity + stripped effect dependencies."""
        op = e.op
        a = e.args
        if op == "helper_param":
            return ("helper_param", int(a[0]), int(a[1]), int(a[2])), ()
        if op == "slot":
            return ("slot", a[0]), ()
        if op == "fold_acc":
            return ("fold_acc", int(a[0]), int(a[1])), ()
        if op == "pick_index":
            return ("pick_index", int(a[0])), ()
        if op == "const":
            return ("const", e.ty, int(a[0])), ()
        if op in ("set_empty", "list_empty", "map_empty"):
            return ("empty", op, e.ty), ()
        if op == "local_leaf":
            lid, li = int(a[0]), int(a[1])
            if lid in local_map:
                return self._resolve_pure_leaf(local_map[lid][li], local_map)
            return ("local_leaf", lid, li), ()
        if op == "seq":
            tgt, effs = self._resolve_pure_leaf(a[1], local_map)
            if tgt is None:
                return None, ()
            if self._is_zero_effect(a[0]):
                return tgt, effs
            return tgt, (a[0],) + effs
        if op == "let_val":
            lid, _lty, rhs_leaves, body_e = int(a[0]), a[1], a[2], a[3]
            sub_map = dict(local_map)
            sub_map[lid] = rhs_leaves
            tgt, sub_effs = self._resolve_pure_leaf(body_e, sub_map)
            if tgt is None:
                return None, ()
            # Keep e itself as effect if any rhs leaf or sub_eff has non-zero effects.
            if sub_effs or any(not self._is_zero_effect(re_e) for re_e in rhs_leaves):
                return tgt, (e,)
            return tgt, ()
        if op == "compound_get":
            base: Expr = a[0]
            j = int(a[1])
            if base.op == "compound_ite":
                t_tgt, _ = self._resolve_pure_leaf(base.args[1][j], local_map)
                if t_tgt is None:
                    return None, ()
                f_tgt, _ = self._resolve_pure_leaf(base.args[2][j], local_map)
                if f_tgt == t_tgt:
                    return t_tgt, (base,)
                return None, ()
            if base.op == "compound_let":
                c_lid, _c_lty, c_rhs, c_body = int(base.args[0]), base.args[1], base.args[2], base.args[3]
                sub_map = dict(local_map)
                sub_map[c_lid] = c_rhs
                tgt, _ = self._resolve_pure_leaf(c_body[j], sub_map)
                if tgt is not None:
                    return tgt, (base,)
                return None, ()
            return None, ()
        if op == "helper_get":
            hc: Expr = a[0]
            j = int(a[1])
            callee_hid = int(hc.args[0])
            pt = self.helper_passthrough.get(callee_hid, {}).get(j)
            if pt is None:
                return None, ()
            c_pi, c_li = pt
            arg_expr: Expr = hc.args[1][c_pi][c_li]
            tgt, _ = self._resolve_pure_leaf(arg_expr, local_map)
            if tgt is None:
                return None, ()
            return tgt, (hc,)
        return None, ()

    def _target_free_leaves(self, target: tuple[Any, ...]) -> set[tuple[str, Any]]:
        kind = target[0]
        if kind == "helper_param":
            return {("helper_param_leaf", (target[1], target[2], target[3]))}
        if kind == "local_leaf":
            return {("local_leaf", (target[1], target[2]))}
        if kind == "fold_acc":
            return {("fold_acc", target[1])}
        if kind == "pick_index":
            return {("pick_index", target[1])}
        return set()

    def _emit_pure_target(
        self,
        target: tuple[Any, ...],
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> str:
        kind = target[0]
        if kind == "helper_param":
            return self.helper_arg_leaves[(target[1], target[2], target[3])]
        if kind == "slot":
            slot: SlotSpec = target[1]
            return f"{state_var}.s{slot.index}"
        if kind == "local_leaf":
            return self.local_arg_leaves[(target[1], target[2])]
        if kind == "fold_acc":
            tok, idx = target[1], target[2]
            var_name, acc_ty = self.accs[tok]
            return var_name if len(val_leaves(acc_ty)) == 1 else f"{var_name}.c{idx}"
        if kind == "pick_index":
            return self.picks[target[1]]
        if kind == "const":
            return _q128_lit(target[2]) if self._is_q128(target[1]) else _i64_lit(target[2])
        if kind == "empty":
            info = self.reg.register_container(target[2])
            if self._cur_arena_active and info.top_bytes >= OUT_PARAM_BYTES:
                v = self._alloc_buf_var(target[2], "em", buf, indent)
                self._line(buf, indent, f"{v}.len = 0")
                self.immut_vars.add(v)
                return v
            self.helpers.add(f"{info.cid}_empty")
            return f"empty_{info.cid}()"
        raise ValueError(f"unknown pure target: {target}")

    def _slim_val_type(self, orig_ty: ValT, orig_leaves: tuple[LeafT, ...], kept: tuple[int, ...]) -> ValT | None:
        if len(kept) == 0:
            return None
        if len(kept) == 1:
            return orig_leaves[kept[0]]
        if len(kept) == len(orig_leaves):
            return orig_ty
        return TupT(tuple(orig_leaves[k] for k in kept))

    def _analyze_compound_ite(self, e: Expr) -> _CompoundSlimInfo:
        eid = id(e)
        cached = self._cit_info_cache.get(eid)
        if cached is not None:
            return cached
        assert isinstance(e.ty, CompoundRefT)
        orig_leaves = val_leaves(e.ty.schema)
        t_leaves, f_leaves = e.args[1], e.args[2]
        identical: dict[int, tuple[Any, ...]] = {}
        if len(orig_leaves) >= 2:
            for j, (te, fe) in enumerate(zip(t_leaves, f_leaves)):
                t_tgt, _ = self._resolve_pure_leaf(te, {})
                if t_tgt is not None:
                    f_tgt, _ = self._resolve_pure_leaf(fe, {})
                    if f_tgt == t_tgt:
                        identical[j] = t_tgt
        kept = tuple(j for j in range(len(orig_leaves)) if j not in identical)
        idx_map = {k: ni for ni, k in enumerate(kept)}
        slim_ty = self._slim_val_type(e.ty.schema, orig_leaves, kept)
        has_t_eff = any(not self._is_zero_effect(t_leaves[j]) for j in identical)
        has_f_eff = any(not self._is_zero_effect(f_leaves[j]) for j in identical)
        info = _CompoundSlimInfo(
            identical=identical,
            kept=kept,
            idx_map=idx_map,
            slim_ty=slim_ty,
            has_t_eff=has_t_eff,
            has_f_eff=has_f_eff,
        )
        self._cit_info_cache[eid] = info
        return info

    def _analyze_compound_let(self, e: Expr) -> _CompoundSlimInfo:
        eid = id(e)
        cached = self._clet_info_cache.get(eid)
        if cached is not None:
            return cached
        assert isinstance(e.ty, CompoundRefT)
        orig_leaves = val_leaves(e.ty.schema)
        lid, _lty, rhs_leaves, body_leaves = int(e.args[0]), e.args[1], e.args[2], e.args[3]
        identical: dict[int, tuple[Any, ...]] = {}
        if len(orig_leaves) >= 2:
            lmap = {lid: rhs_leaves}
            for j, be in enumerate(body_leaves):
                tgt, _ = self._resolve_pure_leaf(be, lmap)
                if tgt is not None:
                    identical[j] = tgt
        kept = tuple(j for j in range(len(orig_leaves)) if j not in identical)
        idx_map = {k: ni for ni, k in enumerate(kept)}
        slim_ty = self._slim_val_type(e.ty.schema, orig_leaves, kept)
        info = _CompoundSlimInfo(
            identical=identical,
            kept=kept,
            idx_map=idx_map,
            slim_ty=slim_ty,
        )
        self._clet_info_cache[eid] = info
        return info

    def _analyze_all_helpers(self) -> None:
        for hid in sorted(self.m.helpers.keys()):
            self._analyze_helper(hid)

    def _analyze_helper(self, hid: int) -> None:
        if hid in self.helper_analyzed:
            return
        hdef = self.m.helpers[hid]
        if hid in self._analyzing_helpers:
            # Conservative fallback in case of unexpected cycle.
            orig_leaves = val_leaves(hdef.ret_type)
            self.helper_passthrough[hid] = {}
            self.helper_passthrough_targets[hid] = set()
            self.helper_kept_ret[hid] = tuple(range(len(orig_leaves)))
            self.helper_ret_index_map[hid] = {k: k for k in range(len(orig_leaves))}
            self.helper_ret_slim_ty[hid] = hdef.ret_type if len(orig_leaves) > 0 else None
            all_p = tuple(
                (pi, li)
                for pi, pt in enumerate(hdef.param_types)
                for li in range(len(val_leaves(pt)))
            )
            self.helper_used_leaves[hid] = all_p
            self.helper_used_leaves_set[hid] = set(all_p)
            return
        self._analyzing_helpers.add(hid)

        # Step 1: Analyze all transitively called callee helpers first (including through folds).
        visited_e: set[int] = set()
        visited_f: set[int] = set()

        def walk_callees(x: Any) -> None:
            if isinstance(x, tuple):
                for item in x:
                    walk_callees(item)
                return
            if not isinstance(x, Expr):
                return
            eid = id(x)
            if eid in visited_e:
                return
            visited_e.add(eid)
            if x.op == "helper_call":
                self._analyze_helper(int(x.args[0]))
            elif x.op == "fold_eval":
                fid = int(x.args[0])
                if fid not in visited_f:
                    visited_f.add(fid)
                    fd = self.m.folds[fid]
                    walk_callees(fd.coll)
                    walk_callees(fd.init_leaves)
                    walk_callees(fd.body_leaves)
                    walk_callees(fd.sentinel_checks)
            walk_callees(x.args)

        walk_callees(hdef.body_leaves)

        # Step 2: Compute return pass-throughs for multi-leaf helpers.
        orig_leaves = val_leaves(hdef.ret_type)
        passthrough: dict[int, tuple[int, int]] = {}
        if len(orig_leaves) >= 2:
            for k, be in enumerate(hdef.body_leaves):
                tgt, _ = self._resolve_pure_leaf(be, {})
                if tgt is not None and tgt[0] == "helper_param" and tgt[1] == hid:
                    passthrough[k] = (tgt[2], tgt[3])
        kept = tuple(k for k in range(len(orig_leaves)) if k not in passthrough)
        idx_map = {k: ni for ni, k in enumerate(kept)}
        slim_ty = self._slim_val_type(hdef.ret_type, orig_leaves, kept)
        self.helper_passthrough[hid] = passthrough
        self.helper_passthrough_targets[hid] = set(passthrough.values())
        self.helper_kept_ret[hid] = kept
        self.helper_ret_index_map[hid] = idx_map
        self.helper_ret_slim_ty[hid] = slim_ty

        # Step 3: Compute parameter leaves actually used by the slimmed body.
        if len(orig_leaves) == 0:
            free = self._expr_free_leaves_effect(hdef.body_leaves[0]) if hdef.body_leaves else set()
        elif len(orig_leaves) == 1:
            free = self._expr_free_leaves(hdef.body_leaves[0])
        else:
            free = set()
            for k, be in enumerate(hdef.body_leaves):
                if k in passthrough:
                    free |= self._expr_free_leaves_effect(be)
                else:
                    free |= self._expr_free_leaves(be)
        used_leaves = tuple(
            sorted(
                (c[1][1], c[1][2])
                for c in free
                if c[0] == "helper_param_leaf" and c[1][0] == hid
            )
        )
        self.helper_used_leaves[hid] = used_leaves
        self.helper_used_leaves_set[hid] = set(used_leaves)
        self._analyzing_helpers.discard(hid)
        self.helper_analyzed.add(hid)

    def _expr_free_leaves(self, x: Any) -> set[tuple[str, Any]]:
        if isinstance(x, tuple):
            out: set[tuple[str, Any]] = set()
            for v in x:
                out.update(self._expr_free_leaves(v))
            return out
        if not isinstance(x, Expr):
            return set()
        eid = id(x)
        cached = self._expr_free_leaves_cache.get(eid)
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
            out = {("local_leaf", (int(a[0]), int(a[1])))}
        elif op == "helper_param":
            out = {("helper_param_leaf", (int(a[0]), int(a[1]), int(a[2])))}
        elif op == "pick_index":
            out = {("pick_index", int(a[0]))}
        elif op == "fold_eval":
            out = set(self._fold_captures(int(a[0])))
        elif op == "seq":
            out = self._expr_free_leaves_effect(a[0]) | self._expr_free_leaves(a[1])
        elif op == "let_val":
            lid, _lty, rhs_leaves, body_e = int(a[0]), a[1], a[2], a[3]
            body_free = self._expr_free_leaves(body_e)
            out = {c for c in body_free if not (c[0] == "local_leaf" and c[1][0] == lid)}
            for li, re_e in enumerate(rhs_leaves):
                if ("local_leaf", (lid, li)) in body_free:
                    out |= self._expr_free_leaves(re_e)
                else:
                    out |= self._expr_free_leaves_effect(re_e)
        elif op == "compound_let":
            lid, _lty, rhs_leaves, body_leaves = int(a[0]), a[1], a[2], a[3]
            cl_info = self._analyze_compound_let(x)
            body_free: set[tuple[str, Any]] = set()
            for j, be in enumerate(body_leaves):
                if j in cl_info.identical:
                    body_free |= self._expr_free_leaves_effect(be)
                else:
                    body_free |= self._expr_free_leaves(be)
            out = {c for c in body_free if not (c[0] == "local_leaf" and c[1][0] == lid)}
            for li, re_e in enumerate(rhs_leaves):
                if ("local_leaf", (lid, li)) in body_free:
                    out |= self._expr_free_leaves(re_e)
                else:
                    out |= self._expr_free_leaves_effect(re_e)
        elif op == "compound_ite":
            cit_info = self._analyze_compound_ite(x)
            if len(cit_info.kept) == 0 and not cit_info.has_t_eff and not cit_info.has_f_eff:
                out = self._expr_free_leaves_effect(a[0])
            else:
                out = set(self._expr_free_leaves(a[0]))
                for j, (te, fe) in enumerate(zip(a[1], a[2])):
                    if j in cit_info.identical:
                        out |= self._expr_free_leaves_effect(te) | self._expr_free_leaves_effect(fe)
                    else:
                        out |= self._expr_free_leaves(te) | self._expr_free_leaves(fe)
        elif op == "helper_call":
            callee_hid, arg_leaf_tuples = int(a[0]), a[1]
            used_set = self.helper_used_leaves_set[callee_hid]
            pt_targets = self.helper_passthrough_targets[callee_hid]
            out = set()
            for pi, a_leaves in enumerate(arg_leaf_tuples):
                for li, ae in enumerate(a_leaves):
                    if (pi, li) in used_set or ((pi, li) in pt_targets and self._should_precache_pt_arg(ae)):
                        out |= self._expr_free_leaves(ae)
                    else:
                        out |= self._expr_free_leaves_effect(ae)
        elif op == "helper_get":
            hc: Expr = a[0]
            orig_idx = int(a[1])
            callee_hid = int(hc.args[0])
            out = set(self._expr_free_leaves(hc))
            pt = self.helper_passthrough[callee_hid].get(orig_idx)
            if pt is not None:
                out |= self._expr_free_leaves(hc.args[1][pt[0]][pt[1]])
        elif op == "compound_get":
            base_e: Expr = a[0]
            orig_idx = int(a[1])
            out = set(self._expr_free_leaves(base_e))
            if base_e.op == "compound_ite":
                cit_info = self._analyze_compound_ite(base_e)
                if orig_idx in cit_info.identical:
                    out |= self._target_free_leaves(cit_info.identical[orig_idx])
            elif base_e.op == "compound_let":
                cl_info = self._analyze_compound_let(base_e)
                if orig_idx in cl_info.identical:
                    out |= self._target_free_leaves(cl_info.identical[orig_idx])
        elif op in ("set_filter", "set_map", "set_flat_map", "set_forall", "set_exists", "map_by"):
            out = self._expr_free_leaves(a[0]) | (self._expr_free_leaves(a[2]) - {("row", int(a[1]))})
        elif op in ("list_select", "list_map"):
            out = self._expr_free_leaves(a[0]) | (self._expr_free_leaves(a[2]) - {("list_row", int(a[1]))})
        elif op == "map_set_by":
            out = (
                self._expr_free_leaves(a[0])
                | self._expr_free_leaves(a[1])
                | (self._expr_free_leaves(a[3]) - {("map_val", int(a[2]))})
            )
        else:
            out = self._expr_free_leaves(a)
        self._expr_free_leaves_cache[eid] = out
        return out

    def _expr_free_leaves_effect(self, x: Any) -> set[tuple[str, Any]]:
        if isinstance(x, tuple):
            out: set[tuple[str, Any]] = set()
            for v in x:
                out.update(self._expr_free_leaves_effect(v))
            return out
        if not isinstance(x, Expr):
            return set()
        eid = id(x)
        cached = self._expr_free_eff_cache.get(eid)
        if cached is not None:
            return cached
        op = x.op
        a = x.args
        if op in _ZERO_COST_LEAF_OPS:
            out = set()
        elif op == "seq":
            out = self._expr_free_leaves_effect(a[0]) | self._expr_free_leaves_effect(a[1])
        elif op in _TRAP_FREE_QUERY_OPS:
            out = set()
            for child in a:
                if isinstance(child, Expr):
                    out |= self._expr_free_leaves_effect(child)
        elif op == "set_contains":
            out = set(self._expr_free_leaves_effect(a[0]))
            for ve in a[1]:
                out |= self._expr_free_leaves_effect(ve)
        elif op == "let_val":
            lid, _lty, rhs_leaves, body_e = int(a[0]), a[1], a[2], a[3]
            body_free = self._expr_free_leaves_effect(body_e)
            out = {c for c in body_free if not (c[0] == "local_leaf" and c[1][0] == lid)}
            for li, re_e in enumerate(rhs_leaves):
                if ("local_leaf", (lid, li)) in body_free:
                    out |= self._expr_free_leaves(re_e)
                else:
                    out |= self._expr_free_leaves_effect(re_e)
        elif op in ("compound_get", "helper_get", "fold_get", "set_at_leaf", "list_nth_leaf", "list_head_leaf", "map_get_leaf"):
            out = set(self._expr_free_leaves(a[0]))
        else:
            out = set(self._expr_free_leaves(x))
        self._expr_free_eff_cache[eid] = out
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
            self._expr_free_leaves(fd.coll)
            | self._expr_free_leaves(fd.init_leaves)
            | (self._expr_free_leaves(fd.body_leaves) - {(row_kind, fd.row_tok), ("fold_acc", fd.acc_tok)})
            | (self._expr_free_leaves(fd.sentinel_checks) - {(row_kind, fd.row_tok), ("fold_acc", fd.acc_tok)})
        )
        res = tuple(sorted(free, key=lambda item: (item[0], str(item[1]))))
        self._fold_captures_cache[fid] = res
        return res

    def _capture_kova_type(self, cap: tuple[str, Any]) -> tuple[str, ValT | None, bool]:
        """Return (kova_type, elem_val_ty, is_container_row)."""
        kind, tok = cap
        if kind == "pick_index":
            return "i64", None, False
        if kind == "helper_param_leaf":
            hid, pi, li = tok
            lf = val_leaves(self.m.helpers[hid].param_types[pi])[li]
            return self.reg.kova_type(lf), lf, False
        if kind == "fold_acc":
            at = self.m.acc_types[tok]
            return self._val_kova_type(at), at, False
        if kind == "local_leaf":
            lid, li = tok
            lf = val_leaves(self.m.local_types[lid])[li]
            return self.reg.kova_type(lf), lf, False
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
        if kind == "helper_param_leaf":
            return self.helper_arg_leaves[tok]
        if kind == "fold_acc":
            return self.accs[tok][0]
        if kind == "local_leaf":
            return self.local_arg_leaves[tok]
        return self.rows[(kind, tok)][0]

    def _uses_row_tok(self, x: Any, kind: str, tok: int) -> bool:
        return (kind, tok) in self._expr_free_leaves(x)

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
            return _q128_lit(int(a[0])) if self._is_q128(ty) else _i64_lit(int(a[0]))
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
            return self.local_arg_leaves[(int(a[0]), int(a[1]))]
        if op == "helper_param":
            return self.helper_arg_leaves[(int(a[0]), int(a[1]), int(a[2]))]
        if op in ("set_empty", "list_empty", "map_empty"):
            assert isinstance(ty, (SetT, ListT, MapT))
            info = self.reg.register_container(ty)
            if not (self._cur_arena_active and info.top_bytes >= OUT_PARAM_BYTES):
                self.helpers.add(f"{info.cid}_empty")
                return f"empty_{info.cid}()"

        # Projection ops: delegate to cached underlying compound/row expression
        if op == "helper_get":
            hc: Expr = a[0]
            orig_idx = int(a[1])
            callee_hid = int(hc.args[0])
            pt = self.helper_passthrough[callee_hid].get(orig_idx)
            if pt is not None:
                self._emit_effect_only(hc, buf, indent, state_var)
                return self._emit_expr(hc.args[1][pt[0]][pt[1]], buf, indent, state_var)
            base = self._emit_expr(hc, buf, indent, state_var)
            kept = self.helper_kept_ret[callee_hid]
            if len(kept) == 1:
                return base
            return f"{base}.c{self.helper_ret_index_map[callee_hid][orig_idx]}"
        if op == "compound_get":
            base_e: Expr = a[0]
            orig_idx = int(a[1])
            if base_e.op == "compound_ite":
                cit_info = self._analyze_compound_ite(base_e)
                if orig_idx in cit_info.identical:
                    self._emit_effect_only(base_e, buf, indent, state_var)
                    return self._emit_pure_target(cit_info.identical[orig_idx], buf, indent, state_var)
                base = self._emit_expr(base_e, buf, indent, state_var)
                if len(cit_info.kept) == 1:
                    return base
                return f"{base}.c{cit_info.idx_map[orig_idx]}"
            if base_e.op == "compound_let":
                cl_info = self._analyze_compound_let(base_e)
                if orig_idx in cl_info.identical:
                    self._emit_effect_only(base_e, buf, indent, state_var)
                    return self._emit_pure_target(cl_info.identical[orig_idx], buf, indent, state_var)
                base = self._emit_expr(base_e, buf, indent, state_var)
                if len(cl_info.kept) == 1:
                    return base
                return f"{base}.c{cl_info.idx_map[orig_idx]}"
            base = self._emit_expr(base_e, buf, indent, state_var)
            return f"{base}.c{orig_idx}"
        if op == "fold_get":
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

        if op in ("set_empty", "list_empty", "map_empty"):
            assert isinstance(ty, (SetT, ListT, MapT))
            v = self._alloc_buf_var(ty, "em", buf, indent)
            self._line(buf, indent, f"{v}.len = 0")
            self.immut_vars.add(v)
            return v

        if op == "seq":
            eff_e, val_e = a[0], a[1]
            self._emit_effect_only(eff_e, buf, indent, state_var)
            return self._emit_expr(val_e, buf, indent, state_var)

        if op == "let_val":
            lid, lty, rhs_leaves, body_e = int(a[0]), a[1], a[2], a[3]
            body_free = self._expr_free_leaves(body_e)
            l_leaves = val_leaves(lty)
            bound: list[int] = []
            for li, re_e in enumerate(rhs_leaves):
                if ("local_leaf", (lid, li)) in body_free:
                    code = self._emit_expr(re_e, buf, indent, state_var)
                    ref = self._bind_stable(code, self.reg.kova_type(l_leaves[li]), "lv", buf, indent, state_var)
                    self.local_arg_leaves[(lid, li)] = ref
                    bound.append(li)
                else:
                    self._emit_effect_only(re_e, buf, indent, state_var)
            if bound:
                self.scopes.append({})
                try:
                    res = self._emit_expr(body_e, buf, indent, state_var)
                finally:
                    self.scopes.pop()
                    for li in bound:
                        del self.local_arg_leaves[(lid, li)]
                return res
            return self._emit_expr(body_e, buf, indent, state_var)

        if op == "compound_let":
            assert isinstance(ty, CompoundRefT)
            lid, lty, rhs_leaves, body_leaves = int(a[0]), a[1], a[2], a[3]
            cl_info = self._analyze_compound_let(e)
            body_free: set[tuple[str, Any]] = set()
            for j, be in enumerate(body_leaves):
                if j in cl_info.identical:
                    body_free |= self._expr_free_leaves_effect(be)
                else:
                    body_free |= self._expr_free_leaves(be)
            l_leaves = val_leaves(lty)
            bound = []
            for li, re_e in enumerate(rhs_leaves):
                if ("local_leaf", (lid, li)) in body_free:
                    code = self._emit_expr(re_e, buf, indent, state_var)
                    ref = self._bind_stable(code, self.reg.kova_type(l_leaves[li]), "lv", buf, indent, state_var)
                    self.local_arg_leaves[(lid, li)] = ref
                    bound.append(li)
                else:
                    self._emit_effect_only(re_e, buf, indent, state_var)
            self.scopes.append({})
            try:
                body_code = self._emit_slim_leaves_pack(
                    cl_info.slim_ty, body_leaves, cl_info.identical, cl_info.kept, buf, indent, state_var
                )
            finally:
                self.scopes.pop()
                for li in bound:
                    del self.local_arg_leaves[(lid, li)]
            if cl_info.slim_ty is None:
                return "i64(0)"
            if self._is_stable_ref(body_code, state_var):
                return body_code
            v = self._tmp("clt")
            kty = self._val_kova_type(cl_info.slim_ty)
            self._line(buf, indent, f"let {v}: {kty} = {body_code}")
            self.immut_vars.add(v)
            return v

        # ---- Pure Helper & Fold Calls ----
        if op == "helper_call":
            hid, arg_leaf_tuples = int(a[0]), a[1]
            hg = self._ensure_helper_emitted(hid)
            if hg is not None and hg > self._cur_arena_max_callee:
                self._cur_arena_max_callee = hg
            hdef = self.m.helpers[hid]
            used_set = self.helper_used_leaves_set[hid]
            used_order = self.helper_used_leaves[hid]
            pt_targets = self.helper_passthrough_targets[hid]
            evaluated: dict[tuple[int, int], str] = {}
            for pi, a_leaves in enumerate(arg_leaf_tuples):
                for li, ae in enumerate(a_leaves):
                    if (pi, li) in used_set:
                        evaluated[(pi, li)] = self._emit_expr(ae, buf, indent, state_var)
                    elif (pi, li) in pt_targets and self._should_precache_pt_arg(ae):
                        ev = self._emit_expr(ae, buf, indent, state_var)
                        assert isinstance(ae.ty, (ScalarT, SetT, ListT, MapT))
                        ev = self._bind_stable(ev, self.reg.kova_type(ae.ty), "hpt", buf, indent, state_var)
                        self.scopes[-1][ae] = ev
                        self._emit_touch(ev, ae.ty, buf, indent)
                    else:
                        self._emit_effect_only(ae, buf, indent, state_var)
            arg_codes = [evaluated[k] for k in used_order]
            slim_ty = self.helper_ret_slim_ty[hid]
            ar_tail = [f"mut __AR_SUB_{hg}__"] if hg is not None else []
            if self._helper_uses_out_param(hid):
                assert slim_ty is not None
                v = self._alloc_buf_var(slim_ty, "hc", buf, indent)
                all_args = ([state_var] if hdef.uses_state else []) + arg_codes + ar_tail
                self._line(buf, indent, f"{v}->helper_{hid}({', '.join(all_args)})")
                self.immut_vars.add(v)
                return v
            first_is_struct = bool(used_order) and self.reg.kova_type(
                val_leaves(hdef.param_types[used_order[0][0]])[used_order[0][1]]
            ) != "i64"
            if hdef.uses_state:
                call_expr = f"{state_var}.helper_{hid}({', '.join(arg_codes + ar_tail)})"
            elif first_is_struct:
                call_expr = f"({arg_codes[0]}).helper_{hid}({', '.join(arg_codes[1:] + ar_tail)})"
            elif not used_order and hg is not None:
                call_expr = f"(__AR_SUB_{hg}__)->helper_{hid}()"
            else:
                call_expr = f"helper_{hid}({', '.join(arg_codes + ar_tail)})"
            if slim_ty is None:
                self._line(buf, indent, call_expr)
                return "i64(0)"
            v = self._tmp("hc")
            self._line(buf, indent, f"let {v} = {call_expr}")
            self.immut_vars.add(v)
            return v

        if op == "fold_eval":
            fid = int(a[0])
            hg = self._ensure_fold_emitted(fid)
            if hg is not None and hg > self._cur_arena_max_callee:
                self._cur_arena_max_callee = hg
            fd = self.m.folds[fid]
            caps = self._fold_captures(fid)
            cap_args = [self._capture_arg_expr(c) for c in caps]
            ar_tail = [f"mut __AR_SUB_{hg}__"] if hg is not None else []
            if self._fold_uses_out_param(fid):
                v = self._alloc_buf_var(fd.acc_type, "fd", buf, indent)
                all_args = ([state_var] if fd.uses_state else []) + cap_args + ar_tail
                self._line(buf, indent, f"{v}->eval_fold_{fid}({', '.join(all_args)})")
                self.immut_vars.add(v)
                return v
            v = self._tmp("fd")
            if fd.uses_state:
                self._line(buf, indent, f"let {v} = {state_var}.eval_fold_{fid}({', '.join(cap_args + ar_tail)})")
            elif caps and self._capture_kova_type(caps[0])[0] != "i64":
                self._line(buf, indent, f"let {v} = ({cap_args[0]}).eval_fold_{fid}({', '.join(cap_args[1:] + ar_tail)})")
            elif not caps and hg is not None:
                self._line(buf, indent, f"let {v} = (__AR_SUB_{hg}__)->eval_fold_{fid}()")
            else:
                self._line(buf, indent, f"let {v} = eval_fold_{fid}({', '.join(cap_args + ar_tail)})")
            self.immut_vars.add(v)
            return v

        # ---- Conditionals (leaf ite and whole-compound lazy compound_ite) ----
        if op == "ite":
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            cond = self._emit_expr(a[0], buf, indent, state_var)
            kty = self.reg.kova_type(ty)
            if not isinstance(ty, ScalarT) and self.reg.leaf_bytes(ty) >= OUT_PARAM_BYTES:
                v = self._alloc_buf_var(ty, "ifv", buf, indent)
                self._line(buf, indent, f"if {cond} != 0 {{")
                self.scopes.append({})
                self._emit_into(v, ty, a[1], buf, indent + 1, state_var)
                self.scopes.pop()
                self._line(buf, indent, "} else {")
                self.scopes.append({})
                self._emit_into(v, ty, a[2], buf, indent + 1, state_var)
                self.scopes.pop()
                self._line(buf, indent, "}")
                self.immut_vars.add(v)
                return v
            v = self._tmp("ifv")
            self._line(buf, indent, f"var {v}: {kty} = {self._zero_leaf(ty)}")
            self._line(buf, indent, f"if {cond} != 0 {{")
            tv = self._child_expr(a[1], buf, indent + 1, state_var)
            self._line(buf, indent + 1, f"{v} = {tv}")
            self._line(buf, indent, "} else {")
            fv = self._child_expr(a[2], buf, indent + 1, state_var)
            self._line(buf, indent + 1, f"{v} = {fv}")
            self._line(buf, indent, "}")
            self.immut_vars.add(v)
            return v

        if op == "compound_ite":
            assert isinstance(ty, CompoundRefT)
            cit_info = self._analyze_compound_ite(e)
            if cit_info.slim_ty is None:
                if not cit_info.has_t_eff and not cit_info.has_f_eff:
                    self._emit_effect_only(a[0], buf, indent, state_var)
                    return "i64(0)"
                cond = self._emit_expr(a[0], buf, indent, state_var)
                if cit_info.has_t_eff and cit_info.has_f_eff:
                    self._line(buf, indent, f"if {cond} != 0 {{")
                    self.scopes.append({})
                    for te in a[1]:
                        self._emit_effect_only(te, buf, indent + 1, state_var)
                    self.scopes.pop()
                    self._line(buf, indent, "} else {")
                    self.scopes.append({})
                    for fe in a[2]:
                        self._emit_effect_only(fe, buf, indent + 1, state_var)
                    self.scopes.pop()
                    self._line(buf, indent, "}")
                elif cit_info.has_t_eff:
                    self._line(buf, indent, f"if {cond} != 0 {{")
                    self.scopes.append({})
                    for te in a[1]:
                        self._emit_effect_only(te, buf, indent + 1, state_var)
                    self.scopes.pop()
                    self._line(buf, indent, "}")
                else:
                    self._line(buf, indent, f"if {cond} == 0 {{")
                    self.scopes.append({})
                    for fe in a[2]:
                        self._emit_effect_only(fe, buf, indent + 1, state_var)
                    self.scopes.pop()
                    self._line(buf, indent, "}")
                return "i64(0)"
            cond = self._emit_expr(a[0], buf, indent, state_var)
            if self.reg.val_bytes(cit_info.slim_ty) >= OUT_PARAM_BYTES:
                v = self._alloc_buf_var(cit_info.slim_ty, "cit", buf, indent)
                self._line(buf, indent, f"if {cond} != 0 {{")
                self.scopes.append({})
                self._emit_compound_into(
                    v, cit_info.slim_ty, a[1], cit_info.identical, cit_info.kept, buf, indent + 1, state_var
                )
                self.scopes.pop()
                self._line(buf, indent, "} else {")
                self.scopes.append({})
                self._emit_compound_into(
                    v, cit_info.slim_ty, a[2], cit_info.identical, cit_info.kept, buf, indent + 1, state_var
                )
                self.scopes.pop()
                self._line(buf, indent, "}")
                self.immut_vars.add(v)
                return v
            kty, zexpr = self._zero_val_type(cit_info.slim_ty)
            v = self._tmp("cit")
            self._line(buf, indent, f"var {v}: {kty} = {zexpr}")
            self._line(buf, indent, f"if {cond} != 0 {{")
            self.scopes.append({})
            tv = self._emit_slim_leaves_pack(
                cit_info.slim_ty, a[1], cit_info.identical, cit_info.kept, buf, indent + 1, state_var
            )
            self.scopes.pop()
            self._line(buf, indent + 1, f"{v} = {tv}")
            self._line(buf, indent, "} else {")
            self.scopes.append({})
            fv = self._emit_slim_leaves_pack(
                cit_info.slim_ty, a[2], cit_info.identical, cit_info.kept, buf, indent + 1, state_var
            )
            self.scopes.pop()
            self._line(buf, indent + 1, f"{v} = {fv}")
            self._line(buf, indent, "}")
            self.immut_vars.add(v)
            return v

        # ---- Large Container Construction / Functional Updates (Zero-Copy Out-Buffer) ----
        if (
            op in (
                "set_lit",
                "set_range",
                "set_union",
                "set_exclude",
                "set_intersect",
                "set_filter",
                "set_map",
                "set_flat_map",
                "set_flatten",
                "list_lit",
                "list_range",
                "list_append",
                "list_concat",
                "list_replace_at",
                "list_tail",
                "list_slice",
                "list_select",
                "list_map",
                "map_lit",
                "map_put",
                "map_set",
                "map_set_by",
                "map_by",
                "set_to_map",
                "list_indices",
                "map_keys",
            )
            and isinstance(ty, (SetT, ListT, MapT))
            and self.reg.register_container(ty).top_bytes >= OUT_PARAM_BYTES
        ):
            v = self._alloc_buf_var(ty, "cv", buf, indent)
            self._emit_into(v, ty, e, buf, indent, state_var)
            self.immut_vars.add(v)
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
            if self.is_i128:
                self.helpers.add("q128_neg")
                return f"({x}).neg()"
            return f"(i64(0) - {x})"

        if op == "idiv":
            lhs = self._emit_expr(a[0], buf, indent, state_var)
            rhs = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("dv")
            if self.is_i128:
                self.helpers.add("q128_div")
                self._line(buf, indent, f"let {v}: Qint128 = ({lhs}).div({rhs})")
            else:
                self.helpers.add("checked_idiv")
                self._line(buf, indent, f"let {v}: i64 = checked_idiv({lhs}, {rhs})")
            return v

        if op == "imod":
            lhs = self._emit_expr(a[0], buf, indent, state_var)
            rhs = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("md")
            if self.is_i128:
                self.helpers.add("q128_rem")
                self._line(buf, indent, f"let {v}: Qint128 = ({lhs}).rem({rhs})")
            else:
                self.helpers.add("checked_imod")
                self._line(buf, indent, f"let {v}: i64 = checked_imod({lhs}, {rhs})")
            return v

        if op == "ipow":
            lhs = self._emit_expr(a[0], buf, indent, state_var)
            rhs = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("pw")
            if self.is_i128:
                self.helpers.add("q128_pow")
                self._line(buf, indent, f"let {v}: Qint128 = ({lhs}).pow({rhs})")
            else:
                self.helpers.add("checked_ipow")
                self._line(buf, indent, f"let {v}: i64 = checked_ipow({lhs}, {rhs})")
            return v

        if op in ("max", "min"):
            lhs = self._emit_expr(a[0], buf, indent, state_var)
            rhs = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("mm")
            if self.is_i128:
                self.helpers.add("q128_cmp")
                self._line(buf, indent, f"var {v}: Qint128 = {lhs}")
                rv = self._tmp("mmr")
                self._line(buf, indent, f"let {rv}: Qint128 = {rhs}")
                cmp_op = ">" if op == "max" else "<"
                self._line(buf, indent, f"if {rv}.cmp({v}) {cmp_op} 0 {{ {v} = {rv} }}")
            else:
                self._line(buf, indent, f"var {v}: i64 = {lhs}")
                cmp_op = ">" if op == "max" else "<"
                self._line(buf, indent, f"if {rhs} {cmp_op} {v} {{ {v} = {rhs} }}")
            return v

        if op in ("iadd", "isub", "imul", "eq", "igt", "igte", "ilt", "ilte"):
            lhs = self._emit_expr(a[0], buf, indent, state_var)
            rhs = self._emit_expr(a[1], buf, indent, state_var)
            if self._is_q128(a[0].ty):
                if op == "iadd":
                    self.helpers.add("q128_add")
                    return f"({lhs}).add({rhs})"
                if op == "isub":
                    self.helpers.add("q128_sub")
                    return f"({lhs}).sub({rhs})"
                if op == "imul":
                    self.helpers.add("q128_mul")
                    return f"({lhs}).mul({rhs})"
                self.helpers.add("bit")
                if op == "eq":
                    return f"bit(({lhs}) == ({rhs}))"
                self.helpers.add("q128_cmp")
                cmp_s = {"igt": ">", "igte": ">=", "ilt": "<", "ilte": "<="}[op]
                return f"bit(({lhs}).cmp({rhs}) {cmp_s} 0)"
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
            self.immut_vars.add(v)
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
            if self.is_i128:
                self.helpers.add("q128_range_len")
                self.helpers.add("q128_add")
                self.helpers.add("q128_from_i64")
                rc_v = self._tmp("rc")
                ri_v = self._tmp("ri")
                self._line(buf, indent, f"let {lo_v}: Qint128 = {lo}")
                self._line(buf, indent, f"let {hi_v}: Qint128 = {hi}")
                self._line(buf, indent, f"var {v}: {info.kova_type} = empty_{info.cid}()")
                self._line(buf, indent, f"let {rc_v}: i64 = {lo_v}.range_len_or_ovf({hi_v}, {info.top_cap}, true)")
                self._line(buf, indent, f'if {rc_v} < 0 {{ panic("{self._cap_msg(info)}") }}')
                self._line(buf, indent, f"for {ri_v} in 0..<usize({rc_v}) {{")
                self._line(buf, indent + 1, f"{v}->insert_mut({info.row_type} {{ c0: {lo_v}.add(q128_from_i64(i64({ri_v}))) }})")
                self._line(buf, indent, "}")
            else:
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
            self.immut_vars.add(v)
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
                sv, is_sm = self._emit_expr_maybe_small(s_e, buf, indent, state_var)
                sname = self._bind_stable(sv, sinfo.small_type if is_sm else sinfo.kova_type, "tsrc", buf, indent, state_var)
                iname = self._tmp("ti")
                src_infos.append((sname, sinfo, iname))
            out_v = self._tmp("tout")
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            for depth, (sname, _si, iname) in enumerate(src_infos):
                self._line(buf, indent + depth, f"for {iname} in 0..<{sname}.len {{")
            parts: list[str] = []
            col = 0
            for sname, sinfo, iname in src_infos:
                for f_idx, lf in enumerate(sinfo.leaves):
                    # Both sinfo.row_type and out_info.row_type embed lf with the exact same type!
                    parts.append(f"c{col}: {sname}.items[{iname}].c{f_idx}")
                    col += 1
            row_lit = f"{out_info.row_type} {{ {', '.join(parts)} }}" if parts else f"{out_info.row_type} {{ unit: 0 }}"
            self._line(buf, indent + len(src_infos), f"{out_v}->insert_mut({row_lit})")
            for depth in range(len(src_infos) - 1, -1, -1):
                self._line(buf, indent + depth, "}")
            self.immut_vars.add(out_v)
            return out_v

        if op == "set_powerset_mat":
            assert isinstance(ty, SetT) and isinstance(a[0].ty, SetT)
            base_info = self.reg.register_container(a[0].ty)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{base_info.cid}_empty")
            self.helpers.add(f"{base_info.cid}_insert_mut")
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_insert_mut")
            src, is_sm = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            src_v = self._bind_stable(src, base_info.small_type if is_sm else base_info.kova_type, "psrc", buf, indent, state_var)
            out_v = self._tmp("pout")
            lim_v = self._tmp("plim")
            m_v = self._tmp("pm")
            sub_v = self._tmp("psub")
            q_v = self._tmp("pq")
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
            self.immut_vars.add(out_v)
            return out_v

        if op == "set_contains":
            s_e, v_leaves = a
            assert isinstance(s_e.ty, SetT)
            info = self.reg.register_container(s_e.ty)
            # Fast path 1: map_keys(m).contains(k) -> m.has_key(k) without materializing keys Set.
            if s_e.op == "map_keys" and not self._is_cached(s_e):
                m_e = s_e.args[0]
                assert isinstance(m_e.ty, MapT)
                minfo = self.reg.register_container(m_e.ty)
                mv, is_sm = self._emit_expr_maybe_small(m_e, buf, indent, state_var)
                m_ref = self._bind_stable(mv, minfo.small_type if is_sm else minfo.kova_type, "mhc", buf, indent, state_var)
                src_cap = minfo.inner_cap if is_sm else minfo.top_cap
                if src_cap > info.top_cap:
                    self._line(buf, indent, f'if {m_ref}.len > {info.top_cap} {{ panic("{self._cap_msg(info)}") }}')
                krow = self._pack_container_row(info, v_leaves, buf, indent, state_var)
                self.helpers.add(f"{minfo.cid}_small_has_key" if is_sm else f"{minfo.cid}_has_key")
                v = self._tmp("ct")
                self._line(buf, indent, f"let {v}: i64 = ({m_ref}).has_key({krow})")
                self.immut_vars.add(v)
                return v
            # Fast path 2: scalar set_lit with pure total elements -> direct comparison without empty_set bzero.
            if (
                s_e.op == "set_lit"
                and not self._is_cached(s_e)
                and len(info.leaves) == 1
                and isinstance(info.leaves[0], ScalarT)
                and len(s_e.args) <= info.top_cap
                and all(
                    el[0].op in ("const", "slot", "helper_param", "local_leaf", "row_leaf", "list_row_leaf", "map_val_leaf", "fold_acc")
                    for el in s_e.args
                )
            ):
                if not s_e.args:
                    self._emit_effect_only(v_leaves[0], buf, indent, state_var)
                    return "i64(0)"
                vv = self._emit_expr(v_leaves[0], buf, indent, state_var)
                v_ref = self._bind_stable(vv, self.reg.kova_type(info.leaves[0]), "cv", buf, indent, state_var)
                el_codes = [self._emit_expr(el[0], buf, indent, state_var) for el in s_e.args]
                self.helpers.add("bit")
                cond = " || ".join(f"({v_ref}) == ({ec})" for ec in el_codes)
                return f"bit({cond})"
            sv, is_sm = self._emit_expr_maybe_small(s_e, buf, indent, state_var)
            self.helpers.add(f"{info.cid}_small_contains" if is_sm else f"{info.cid}_contains")
            row = self._pack_container_row(info, v_leaves, buf, indent, state_var)
            v = self._tmp("ct")
            self._line(buf, indent, f"let {v}: i64 = ({sv}).contains({row})")
            self.immut_vars.add(v)
            return v

        if op == "set_subseteq":
            assert isinstance(a[0].ty, SetT)
            info = self.reg.register_container(a[0].ty)
            s1, sm1 = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            s2, sm2 = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
            v = self._tmp("so")
            if sm1 and sm2:
                self.helpers.add(f"{info.cid}_small_subseteq")
                self._line(buf, indent, f"let {v} = ({s1}).subseteq({s2})")
            elif sm1 and not sm2:
                self.helpers.add(f"{info.cid}_small_subseteq_top")
                self._line(buf, indent, f"let {v} = ({s1}).subseteq_top({s2})")
            elif not sm1 and sm2:
                self.helpers.add(f"{info.cid}_subseteq_small")
                self._line(buf, indent, f"let {v} = ({s1}).subseteq_small({s2})")
            else:
                self.helpers.add(f"{info.cid}_subseteq")
                self._line(buf, indent, f"let {v} = ({s1}).subseteq({s2})")
            self.immut_vars.add(v)
            return v

        if op == "set_union":
            assert isinstance(a[0].ty, SetT)
            info = self.reg.register_container(a[0].ty)
            # Fast path: s.union(Set(e1, ...)) avoids allocating a second full Set!
            if a[1].op == "set_lit" and not self._is_cached(a[1]) and len(a[1].args) <= info.top_cap:
                s1 = self._emit_expr(a[0], buf, indent, state_var)
                if not a[1].args:
                    return s1
                rows: list[str] = []
                for el in a[1].args:
                    r = self._pack_container_row(info, el, buf, indent, state_var)
                    rv = self._tmp("sur")
                    self._line(buf, indent, f"let {rv}: {info.row_type} = {r}")
                    rows.append(rv)
                self.helpers.add(f"{info.cid}_insert_mut")
                v = self._tmp("so")
                self._line(buf, indent, f"var {v}: {info.kova_type} = {s1}")
                for rv in rows:
                    self._line(buf, indent, f"{v}->insert_mut({rv})")
                self.immut_vars.add(v)
                return v
            self.helpers.add(f"{info.cid}_union")
            s1 = self._emit_expr(a[0], buf, indent, state_var)
            s2 = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("so")
            self._line(buf, indent, f"let {v} = ({s1}).union({s2})")
            self.immut_vars.add(v)
            return v

        if op in ("set_exclude", "set_intersect"):
            assert isinstance(a[0].ty, SetT)
            info = self.reg.register_container(a[0].ty)
            method = op[4:]
            self.helpers.add(f"{info.cid}_{method}")
            s1 = self._emit_expr(a[0], buf, indent, state_var)
            s2 = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("so")
            self._line(buf, indent, f"let {v} = ({s1}).{method}({s2})")
            self.immut_vars.add(v)
            return v

        if op == "set_eq":
            assert isinstance(a[0].ty, SetT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add("bit")
            if a[0].op == "set_empty" and a[1].op == "set_empty":
                return "i64(1)"
            if a[1].op == "set_empty":
                s1, _ = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
                return f"bit(({s1}).len == 0)"
            if a[0].op == "set_empty":
                s2, _ = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
                return f"bit(({s2}).len == 0)"
            s1, sm1 = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            s2, sm2 = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
            if sm1 and sm2:
                self.helpers.add(f"{info.cid}_small_eq")
                return f"bit(({s1}) == ({s2}))"
            if sm1 and not sm2:
                self.helpers.add(f"{info.cid}_small_eq_top")
                return f"bit(({s1}).eq_top({s2}))"
            if not sm1 and sm2:
                self.helpers.add(f"{info.cid}_small_eq_top")
                return f"bit(({s2}).eq_top({s1}))"
            self.helpers.add(f"{info.cid}_eq")
            return f"bit(({s1}) == ({s2}))"

        if op == "set_size":
            if isinstance(a[0].ty, SetT):
                cvals = self._const_scalar_set_vals(a[0], self.reg.register_container(a[0].ty))
                if cvals is not None:
                    return self._int_lit(len(cvals))
            if a[0].op == "map_keys" and not self._is_cached(a[0]):
                m_e = a[0].args[0]
                assert isinstance(m_e.ty, MapT) and isinstance(a[0].ty, SetT)
                minfo = self.reg.register_container(m_e.ty)
                sinfo = self.reg.register_container(a[0].ty)
                mv, is_sm = self._emit_expr_maybe_small(m_e, buf, indent, state_var)
                src_cap = minfo.inner_cap if is_sm else minfo.top_cap
                if src_cap > sinfo.top_cap:
                    m_ref = self._bind_stable(mv, minfo.small_type if is_sm else minfo.kova_type, "msz", buf, indent, state_var)
                    self._line(buf, indent, f'if {m_ref}.len > {sinfo.top_cap} {{ panic("{self._cap_msg(sinfo)}") }}')
                    return self._from_i64_to_int(f"i64(({m_ref}).len)")
                return self._from_i64_to_int(f"i64(({mv}).len)")
            sv, _ = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            return self._from_i64_to_int(f"i64(({sv}).len)")

        if op == "set_at":
            s_e, idx_e = a
            assert isinstance(s_e.ty, SetT)
            info = self.reg.register_container(s_e.ty)
            cvals = self._const_scalar_set_vals(s_e, info)
            if cvals is not None and len(cvals) > 0 and isinstance(ty, ScalarT):
                iv = self._emit_expr(idx_e, buf, indent, state_var)
                iv_t = self._tmp("sai")
                arr_v = self._tmp("saa")
                v = self._tmp("sa")
                et_k = self.reg.kova_type(ty)
                lit_fn = _q128_lit if self._is_q128(ty) else _i64_lit
                self._line(buf, indent, f"let {iv_t}: i64 = {iv}")
                self._line(buf, indent, f'if {iv_t} < 0 || usize({iv_t}) >= {len(cvals)} {{ panic("quint-kova: set index out of bounds") }}')
                self._line(buf, indent, f"let {arr_v}: [{len(cvals)}]{et_k} = [{', '.join(lit_fn(c) for c in cvals)}]")
                self._line(buf, indent, f"let {v}: {et_k} = {arr_v}[usize({iv_t})]")
                self.immut_vars.add(v)
                return v
            sv, is_sm = self._emit_expr_maybe_small(s_e, buf, indent, state_var)
            iv = self._emit_expr(idx_e, buf, indent, state_var)
            if isinstance(ty, CompoundRefT) and info.row_bytes >= 32 and self._is_stable_ref(sv, state_var):
                iv_t = self._tmp("sai")
                idx_u = self._tmp("sau")
                self._line(buf, indent, f"let {iv_t}: i64 = {iv}")
                self._line(buf, indent, f'if {iv_t} < 0 || usize({iv_t}) >= {sv}.len {{ panic("quint-kova: set index out of bounds") }}')
                self._line(buf, indent, f"let {idx_u}: usize = usize({iv_t})")
                return f"{sv}.items[{idx_u}]"
            self.helpers.add(f"{info.cid}_small_at" if is_sm else f"{info.cid}_at")
            v = self._tmp("sa")
            if isinstance(ty, CompoundRefT):
                self._line(buf, indent, f"let {v}: {info.row_type} = ({sv}).at({iv})")
                self.immut_vars.add(v)
                return v
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            self._line(buf, indent, f"let {v} = {self._from_embedded(f'({sv}).at({iv}).c0', ty)}")
            self.immut_vars.add(v)
            return v

        if op == "set_get_only":
            s_e = a[0]
            assert isinstance(s_e.ty, SetT)
            info = self.reg.register_container(s_e.ty)
            sv, is_sm = self._emit_expr_maybe_small(s_e, buf, indent, state_var)
            src_v = self._bind_stable(sv, info.small_type if is_sm else info.kova_type, "sg", buf, indent, state_var)
            self._line(buf, indent, f'if {src_v}.len != 1 {{ panic("quint-kova: getOnlyElement requires singleton set") }}')
            if isinstance(ty, CompoundRefT):
                if info.row_bytes >= 32:
                    return f"{src_v}.items[0]"
                v = self._tmp("sgr")
                self._line(buf, indent, f"let {v}: {info.row_type} = {src_v}.items[0]")
                self.immut_vars.add(v)
                return v
            if not info.leaves:
                return self._int_lit(0)
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            v = self._tmp("sgv")
            self._line(buf, indent, f"let {v} = {self._from_embedded(f'{src_v}.items[0].c0', ty)}")
            self.immut_vars.add(v)
            return v

        if op == "set_filter":
            s_e, tok, pred = a[0], int(a[1]), a[2]
            assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None
            info = self.reg.register_container(s_e.ty)
            self.helpers.add(f"{info.cid}_empty")
            out_v = self._tmp("fout")
            self._line(buf, indent, f"var {out_v}: {info.kova_type} = empty_{info.cid}()")
            body_ind, n_close, row_v = self._emit_set_iter_open(s_e, tok, True, buf, indent, state_var)
            pv = self._child_expr(pred, buf, body_ind, state_var)
            del self.rows[("row", tok)]
            # Source set is already strictly sorted & deduplicated; direct append preserves canonical order!
            self._line(buf, body_ind, f"if {pv} != 0 {{")
            self._line(buf, body_ind + 1, f"{out_v}.items[{out_v}.len] = {row_v}")
            self._line(buf, body_ind + 1, f"{out_v}.len += 1")
            self._line(buf, body_ind, "}")
            self._emit_closes(buf, indent, n_close)
            self.immut_vars.add(out_v)
            return out_v

        if op == "set_map":
            s_e, tok, out_leaves = a[0], int(a[1]), a[2]
            assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None and isinstance(ty, SetT)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_insert_mut")
            out_v = self._tmp("mout")
            uses_row = self._uses_row_tok(out_leaves, "row", tok)
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            body_ind, n_close, _ = self._emit_set_iter_open(s_e, tok, uses_row, buf, indent, state_var)
            self.scopes.append({})
            r_lit = self._pack_container_row(out_info, out_leaves, buf, body_ind, state_var)
            self.scopes.pop()
            if uses_row:
                del self.rows[("row", tok)]
            self._line(buf, body_ind, f"{out_v}->insert_mut({r_lit})")
            self._emit_closes(buf, indent, n_close)
            self.immut_vars.add(out_v)
            return out_v

        if op == "set_flat_map":
            s_e, tok, body_e = a[0], int(a[1]), a[2]
            assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None and isinstance(ty, SetT)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_insert_mut")
            out_v = self._tmp("fmout")
            uses_row = self._uses_row_tok(body_e, "row", tok)
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            body_ind, n_close, _ = self._emit_set_iter_open(s_e, tok, uses_row, buf, indent, state_var)
            self.scopes.append({})
            iv, iv_sm = self._emit_expr_maybe_small(body_e, buf, body_ind, state_var)
            self.scopes.pop()
            if uses_row:
                del self.rows[("row", tok)]
            sub_v = self._bind_stable(iv, out_info.small_type if iv_sm else out_info.kova_type, "fmsub", buf, body_ind, state_var)
            j_v = self._tmp("fmj")
            self._line(buf, body_ind, f"for {j_v} in 0..<{sub_v}.len {{ {out_v}->insert_mut({sub_v}.items[{j_v}]) }}")
            self._emit_closes(buf, indent, n_close)
            self.immut_vars.add(out_v)
            return out_v

        if op == "set_flatten":
            s_e = a[0]
            assert isinstance(s_e.ty, SetT) and isinstance(ty, SetT)
            in_info = self.reg.register_container(s_e.ty)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_insert_mut")
            src, is_sm = self._emit_expr_maybe_small(s_e, buf, indent, state_var)
            src_v = self._bind_stable(src, in_info.small_type if is_sm else in_info.kova_type, "flsrc", buf, indent, state_var)
            out_v = self._tmp("flout")
            idx_v = self._tmp("fli")
            j_v = self._tmp("flj")
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            self._line(buf, indent + 1, f"for {j_v} in 0..<{src_v}.items[{idx_v}].c0.len {{ {out_v}->insert_mut({src_v}.items[{idx_v}].c0.items[{j_v}]) }}")
            self._line(buf, indent, "}")
            self.immut_vars.add(out_v)
            return out_v

        if op in ("set_forall", "set_exists"):
            is_all = op == "set_forall"
            s_e, tok, pred = a[0], int(a[1]), a[2]
            assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None
            out_v = self._tmp("qout")
            uses_row = self._uses_row_tok(pred, "row", tok)
            self._line(buf, indent, f"var {out_v}: i64 = {'1' if is_all else '0'}")
            hdr_pos = len(buf)
            body_ind, n_close, _ = self._emit_set_iter_open(s_e, tok, uses_row, buf, indent, state_var)
            hoists: list[str] = []
            self.loop_hoist_stack.append(hoists)
            try:
                pv = self._child_expr(pred, buf, body_ind, state_var)
            finally:
                self.loop_hoist_stack.pop()
            if uses_row:
                del self.rows[("row", tok)]
            if is_all:
                self._line(buf, body_ind, f"if {pv} == 0 {{")
                self._line(buf, body_ind + 1, f"{out_v} = 0")
                if pred.quint_total:
                    self._line(buf, body_ind + 1, "break")
                self._line(buf, body_ind, "}")
            else:
                self._line(buf, body_ind, f"if {pv} != 0 {{")
                self._line(buf, body_ind + 1, f"{out_v} = 1")
                if pred.quint_total:
                    self._line(buf, body_ind + 1, "break")
                self._line(buf, body_ind, "}")
            self._emit_closes(buf, indent, n_close)
            self._flush_loop_hoists(hoists, buf, hdr_pos, indent)
            self.immut_vars.add(out_v)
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
            self.immut_vars.add(v)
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
            if self.is_i128:
                self.helpers.add("q128_range_len")
                self.helpers.add("q128_add")
                self.helpers.add("q128_from_i64")
                rc_v = self._tmp("lrc")
                ri_v = self._tmp("lri")
                self._line(buf, indent, f"let {lo_v}: Qint128 = {lo}")
                self._line(buf, indent, f"let {hi_v}: Qint128 = {hi}")
                self._line(buf, indent, f"var {v}: {info.kova_type} = empty_{info.cid}()")
                self._line(buf, indent, f"let {rc_v}: i64 = {lo_v}.range_len_or_ovf({hi_v}, {info.top_cap}, false)")
                self._line(buf, indent, f'if {rc_v} < 0 {{ panic("{self._cap_msg(info)}") }}')
                self._line(buf, indent, f"for {ri_v} in 0..<usize({rc_v}) {{")
                self._line(buf, indent + 1, f"{v}->append_mut({info.row_type} {{ c0: {lo_v}.add(q128_from_i64(i64({ri_v}))) }})")
                self._line(buf, indent, "}")
            else:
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
            self.immut_vars.add(v)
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
            self.immut_vars.add(v)
            return v

        if op == "list_concat":
            assert isinstance(ty, ListT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_concat")
            x1 = self._emit_expr(a[0], buf, indent, state_var)
            x2 = self._emit_expr(a[1], buf, indent, state_var)
            v = self._tmp("lc")
            self._line(buf, indent, f"let {v} = ({x1}).concat({x2})")
            self.immut_vars.add(v)
            return v

        if op == "list_length":
            xsv, _ = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            return self._from_i64_to_int(f"i64(({xsv}).len)")

        if op == "list_eq":
            assert isinstance(a[0].ty, ListT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add("bit")
            if a[0].op == "list_empty" and a[1].op == "list_empty":
                return "i64(1)"
            if a[1].op == "list_empty":
                x1, _ = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
                return f"bit(({x1}).len == 0)"
            if a[0].op == "list_empty":
                x2, _ = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
                return f"bit(({x2}).len == 0)"
            x1, sm1 = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            x2, sm2 = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
            if sm1 and sm2:
                self.helpers.add(f"{info.cid}_small_eq")
                return f"bit(({x1}) == ({x2}))"
            if sm1 and not sm2:
                self.helpers.add(f"{info.cid}_small_eq_top")
                return f"bit(({x1}).eq_top({x2}))"
            if not sm1 and sm2:
                self.helpers.add(f"{info.cid}_small_eq_top")
                return f"bit(({x2}).eq_top({x1}))"
            self.helpers.add(f"{info.cid}_eq")
            return f"bit(({x1}) == ({x2}))"

        if op == "list_indices":
            assert isinstance(a[0].ty, ListT) and isinstance(ty, SetT)
            linfo = self.reg.register_container(a[0].ty)
            sinfo = self.reg.register_container(ty)
            self.helpers.add(f"{sinfo.cid}_empty")
            xsv, is_sm = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            src_v = self._bind_stable(xsv, linfo.small_type if is_sm else linfo.kova_type, "isrc", buf, indent, state_var)
            if (linfo.inner_cap if is_sm else linfo.top_cap) > sinfo.top_cap:
                self._line(buf, indent, f'if {src_v}.len > {sinfo.top_cap} {{ panic("{self._cap_msg(sinfo)}") }}')
            out_v = self._tmp("iout")
            ii = self._tmp("ii")
            self._line(buf, indent, f"var {out_v}: {sinfo.kova_type} = empty_{sinfo.cid}()")
            idx_val_expr = self._from_i64_to_int(f"i64({ii})")
            self._line(buf, indent, f"for {ii} in 0..<{src_v}.len {{ {out_v}.items[{ii}] = {sinfo.row_type} {{ c0: {idx_val_expr} }} }}")
            self._line(buf, indent, f"{out_v}.len = {src_v}.len")
            self.immut_vars.add(out_v)
            return out_v

        if op == "list_nth":
            xs_e, idx_e = a
            assert isinstance(xs_e.ty, ListT)
            info = self.reg.register_container(xs_e.ty)
            xsv, is_sm = self._emit_expr_maybe_small(xs_e, buf, indent, state_var)
            iv = self._int_to_i64_checked(self._emit_expr(idx_e, buf, indent, state_var))
            if isinstance(ty, CompoundRefT) and info.row_bytes >= 32 and self._is_stable_ref(xsv, state_var):
                iv_t = self._tmp("lni")
                idx_u = self._tmp("lnu")
                self._line(buf, indent, f"let {iv_t}: i64 = {iv}")
                self._line(buf, indent, f'if {iv_t} < 0 || usize({iv_t}) >= {xsv}.len {{ panic("quint-kova: list index out of bounds") }}')
                self._line(buf, indent, f"let {idx_u}: usize = usize({iv_t})")
                return f"{xsv}.items[{idx_u}]"
            self.helpers.add(f"{info.cid}_small_at" if is_sm else f"{info.cid}_at")
            v = self._tmp("ln")
            if isinstance(ty, CompoundRefT):
                self._line(buf, indent, f"let {v}: {info.row_type} = ({xsv}).at({iv})")
                self.immut_vars.add(v)
                return v
            if not info.leaves:
                self._line(buf, indent, f"let {v}: {info.row_type} = ({xsv}).at({iv})")
                self.immut_vars.add(v)
                return self._from_i64_to_int(f"{v}.unit")
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            self._line(buf, indent, f"let {v} = {self._from_embedded(f'({xsv}).at({iv}).c0', ty)}")
            self.immut_vars.add(v)
            return v

        if op == "list_head":
            xs_e = a[0]
            assert isinstance(xs_e.ty, ListT)
            info = self.reg.register_container(xs_e.ty)
            xsv, is_sm = self._emit_expr_maybe_small(xs_e, buf, indent, state_var)
            if isinstance(ty, CompoundRefT) and info.row_bytes >= 32 and self._is_stable_ref(xsv, state_var):
                self._line(buf, indent, f'if {xsv}.len == 0 {{ panic("quint-kova: head on empty list") }}')
                return f"{xsv}.items[0]"
            self.helpers.add(f"{info.cid}_small_head" if is_sm else f"{info.cid}_head")
            v = self._tmp("lh")
            if isinstance(ty, CompoundRefT):
                self._line(buf, indent, f"let {v}: {info.row_type} = ({xsv}).head()")
                self.immut_vars.add(v)
                return v
            if not info.leaves:
                self._line(buf, indent, f"let {v}: {info.row_type} = ({xsv}).head()")
                self.immut_vars.add(v)
                return self._from_i64_to_int(f"{v}.unit")
            assert isinstance(ty, (ScalarT, SetT, ListT, MapT))
            self._line(buf, indent, f"let {v} = {self._from_embedded(f'({xsv}).head().c0', ty)}")
            self.immut_vars.add(v)
            return v

        if op == "list_tail":
            assert isinstance(a[0].ty, ListT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add(f"{info.cid}_tail")
            xsv = self._emit_expr(a[0], buf, indent, state_var)
            v = self._tmp("lt")
            self._line(buf, indent, f"let {v} = ({xsv}).tail()")
            self.immut_vars.add(v)
            return v

        if op == "list_slice":
            assert isinstance(a[0].ty, ListT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add(f"{info.cid}_slice")
            xsv = self._emit_expr(a[0], buf, indent, state_var)
            lo = self._int_to_i64_checked(self._emit_expr(a[1], buf, indent, state_var))
            hi = self._int_to_i64_checked(self._emit_expr(a[2], buf, indent, state_var))
            v = self._tmp("lsl")
            self._line(buf, indent, f"let {v} = ({xsv}).slice({lo}, {hi})")
            self.immut_vars.add(v)
            return v

        if op == "list_replace_at":
            xs_e, idx_e, elem_leaves = a
            assert isinstance(ty, ListT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_replace_at")
            xsv = self._emit_expr(xs_e, buf, indent, state_var)
            iv = self._int_to_i64_checked(self._emit_expr(idx_e, buf, indent, state_var))
            r = self._pack_container_row(info, elem_leaves, buf, indent, state_var)
            v = self._tmp("lrp")
            self._line(buf, indent, f"let {v} = ({xsv}).replace_at({iv}, {r})")
            self.immut_vars.add(v)
            return v

        if op == "list_select":
            xs_e, tok, pred = a[0], int(a[1]), a[2]
            assert isinstance(xs_e.ty, ListT) and xs_e.ty.elem is not None
            info = self.reg.register_container(xs_e.ty)
            self.helpers.add(f"{info.cid}_empty")
            src, is_sm = self._emit_expr_maybe_small(xs_e, buf, indent, state_var)
            src_v = self._bind_stable(src, info.small_type if is_sm else info.kova_type, "ssrc", buf, indent, state_var)
            out_v = self._tmp("sout")
            idx_v = self._tmp("si")
            self._line(buf, indent, f"var {out_v}: {info.kova_type} = empty_{info.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            if info.row_bytes >= 32:
                row_v = f"{src_v}.items[{idx_v}]"
            else:
                row_v = self._tmp("srow")
                self._line(buf, indent + 1, f"let {row_v}: {info.row_type} = {src_v}.items[{idx_v}]")
                self.immut_vars.add(row_v)
            self.rows[("list_row", tok)] = (row_v, xs_e.ty.elem, True)
            pv = self._child_expr(pred, buf, indent + 1, state_var)
            del self.rows[("list_row", tok)]
            self._line(buf, indent + 1, f"if {pv} != 0 {{")
            self._line(buf, indent + 2, f"{out_v}.items[{out_v}.len] = {row_v}")
            self._line(buf, indent + 2, f"{out_v}.len += 1")
            self._line(buf, indent + 1, "}")
            self._line(buf, indent, "}")
            self.immut_vars.add(out_v)
            return out_v

        if op == "list_map":
            xs_e, tok, out_leaves = a[0], int(a[1]), a[2]
            assert isinstance(xs_e.ty, ListT) and xs_e.ty.elem is not None and isinstance(ty, ListT)
            in_info = self.reg.register_container(xs_e.ty)
            out_info = self.reg.register_container(ty)
            self.helpers.add(f"{out_info.cid}_empty")
            self.helpers.add(f"{out_info.cid}_append_mut")
            src, is_sm = self._emit_expr_maybe_small(xs_e, buf, indent, state_var)
            src_v = self._bind_stable(src, in_info.small_type if is_sm else in_info.kova_type, "lmsrc", buf, indent, state_var)
            out_v = self._tmp("lmout")
            uses_row = self._uses_row_tok(out_leaves, "list_row", tok)
            idx_v = self._tmp("lmi") if uses_row else "_"
            self._line(buf, indent, f"var {out_v}: {out_info.kova_type} = empty_{out_info.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            if uses_row:
                if in_info.row_bytes >= 32:
                    row_v = f"{src_v}.items[{idx_v}]"
                else:
                    row_v = self._tmp("lmrow")
                    self._line(buf, indent + 1, f"let {row_v}: {in_info.row_type} = {src_v}.items[{idx_v}]")
                    self.immut_vars.add(row_v)
                self.rows[("list_row", tok)] = (row_v, xs_e.ty.elem, True)
            self.scopes.append({})
            r_lit = self._pack_container_row(out_info, out_leaves, buf, indent + 1, state_var)
            self.scopes.pop()
            if uses_row:
                del self.rows[("list_row", tok)]
            self._line(buf, indent + 1, f"{out_v}->append_mut({r_lit})")
            self._line(buf, indent, "}")
            self.immut_vars.add(out_v)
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
            self.immut_vars.add(v)
            return v

        if op == "set_to_map":
            s_e = a[0]
            assert isinstance(s_e.ty, SetT) and isinstance(ty, MapT)
            sinfo = self.reg.register_container(s_e.ty)
            minfo = self.reg.register_container(ty)
            self.helpers.add(f"{minfo.cid}_empty")
            self.helpers.add(f"{minfo.cid}_put_mut")
            sv, is_sm = self._emit_expr_maybe_small(s_e, buf, indent, state_var)
            src_v = self._bind_stable(sv, sinfo.small_type if is_sm else sinfo.kova_type, "smsrc", buf, indent, state_var)
            out_v = self._tmp("smout")
            idx_v = self._tmp("smi")
            self._line(buf, indent, f"var {out_v}: {minfo.kova_type} = empty_{minfo.cid}()")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            parts = [f"c{j}: {src_v}.items[{idx_v}].c{j}" for j in range(len(minfo.leaves))]
            r_lit = f"{minfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{minfo.row_type} {{ unit: 0 }}"
            self._line(buf, indent + 1, f"{out_v}->put_row_mut({r_lit})")
            self._line(buf, indent, "}")
            self.immut_vars.add(out_v)
            return out_v

        if op == "map_keys":
            assert isinstance(a[0].ty, MapT)
            info = self.reg.register_container(a[0].ty)
            mv, is_sm = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            self.helpers.add(f"{info.cid}_small_keys" if is_sm else f"{info.cid}_keys")
            v = self._tmp("mk")
            self._line(buf, indent, f"let {v} = ({mv}).keys()")
            self.immut_vars.add(v)
            return v

        if op == "map_lookup":
            m_e, k_leaves = a
            assert isinstance(m_e.ty, MapT) and m_e.ty.key is not None
            minfo = self.reg.register_container(m_e.ty)
            assert minfo.key_set_cid is not None
            kinfo = self.reg.by_cid[minfo.key_set_cid]
            # Fast path: constant scalar-key / scalar-value map_lit lookup (zero Map bzero/inserts!).
            if (
                not self.is_i128
                and m_e.op == "map_lit"
                and not self._is_cached(m_e)
                and minfo.key_leaf_count == 1
                and all(isinstance(lf, ScalarT) for lf in minfo.leaves)
                and len(k_leaves) == 1
                and all(
                    len(kl) == 1 and kl[0].op == "const" and all(ve.op == "const" for ve in vl)
                    for kl, vl in m_e.args
                )
            ):
                table: dict[int, tuple[int, ...]] = {}
                for kl, vl in m_e.args:
                    table[int(kl[0].args[0])] = tuple(int(ve.args[0]) for ve in vl)
                if 1 <= len(table) <= minfo.top_cap:
                    kv_expr = self._emit_expr(k_leaves[0], buf, indent, state_var)
                    kv = self._bind_stable(kv_expr, "i64", "mlk", buf, indent, state_var)
                    if isinstance(ty, ScalarT):
                        cond = " || ".join(f"{kv} == {_i64_lit(ck)}" for ck in table)
                        self._line(buf, indent, f'if !({cond}) {{ panic("quint-kova: map get on missing key") }}')
                        return "i64(0)"
                    v = self._tmp("ml")
                    zero_fields = ", ".join(f"c{j}: 0" for j in range(len(minfo.leaves))) or "unit: 0"
                    self._line(buf, indent, f"var {v}: {minfo.row_type} = {minfo.row_type} {{ {zero_fields} }}")
                    items = list(table.items())
                    for idx_c, (ck, cv_tup) in enumerate(items):
                        kw = "if" if idx_c == 0 else "} else if"
                        self._line(buf, indent, f"{kw} {kv} == {_i64_lit(ck)} {{")
                        rfields = [f"c0: {_i64_lit(ck)}"] + [f"c{j + 1}: {_i64_lit(cv)}" for j, cv in enumerate(cv_tup)]
                        self._line(buf, indent + 1, f"{v} = {minfo.row_type} {{ {', '.join(rfields)} }}")
                    self._line(buf, indent, "} else {")
                    self._line(buf, indent + 1, 'panic("quint-kova: map get on missing key")')
                    self._line(buf, indent, "}")
                    self.immut_vars.add(v)
                    return v
            mv, is_sm = self._emit_expr_maybe_small(m_e, buf, indent, state_var)
            krow = self._pack_container_row(kinfo, k_leaves, buf, indent, state_var)
            if isinstance(ty, ScalarT):
                if minfo.row_bytes >= 32:
                    self.helpers.add(f"{minfo.cid}_small_find_key_idx" if is_sm else f"{minfo.cid}_find_key_idx")
                    self.helpers.add("touch_i64")
                    self._line(buf, indent, f"touch_i64(i64(({mv}).find_key_idx({krow})))")
                    return self._int_lit(0)
                self.helpers.add(f"{minfo.cid}_small_lookup" if is_sm else f"{minfo.cid}_lookup")
                self.helpers.add(f"{minfo.cid}_row_touch")
                self._line(buf, indent, f"({mv}).lookup({krow}).touch_row()")
                return self._int_lit(0)
            if minfo.row_bytes >= 32 and self._is_stable_ref(mv, state_var):
                self.helpers.add(f"{minfo.cid}_small_find_key_idx" if is_sm else f"{minfo.cid}_find_key_idx")
                idx_u = self._tmp("mli")
                self._line(buf, indent, f"let {idx_u}: usize = ({mv}).find_key_idx({krow})")
                return f"{mv}.items[{idx_u}]"
            self.helpers.add(f"{minfo.cid}_small_lookup" if is_sm else f"{minfo.cid}_lookup")
            v = self._tmp("ml")
            self._line(buf, indent, f"let {v}: {minfo.row_type} = ({mv}).lookup({krow})")
            self.immut_vars.add(v)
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
            self.immut_vars.add(v)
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
            m_tmp = self._bind_stable(mv, minfo.kova_type, "sbm", buf, indent, state_var)
            krow_lit = self._pack_container_row(kinfo, k_leaves, buf, indent, state_var)
            k_tmp = self._tmp("sbk")
            self._line(buf, indent, f"let {k_tmp}: {kinfo.row_type} = {krow_lit}")
            self.immut_vars.add(k_tmp)
            old_row = self._tmp("sbo")
            self._line(buf, indent, f"let {old_row}: {minfo.row_type} = {m_tmp}.lookup({k_tmp})")
            self.immut_vars.add(old_row)
            uses_val = self._uses_row_tok(body_leaves, "map_val", val_tok)
            if uses_val:
                vleaves = val_leaves(ty.val)
                if len(vleaves) == 1:
                    old_val = self._tmp("sbv")
                    raw0 = self._from_embedded(f"{old_row}.c{minfo.key_leaf_count}", vleaves[0])
                    self._line(buf, indent, f"let {old_val} = {raw0}")
                    self.immut_vars.add(old_val)
                    self.rows[("map_val", val_tok)] = (old_val, ty.val, False)
                elif len(vleaves) >= 2:
                    cinfo = self.reg.register_compound(ty.val)
                    old_val = self._tmp("sbv")
                    cparts = [
                        f"c{j}: {self._from_embedded(f'{old_row}.c{minfo.key_leaf_count + j}', lf)}"
                        for j, lf in enumerate(vleaves)
                    ]
                    self._line(buf, indent, f"let {old_val}: {cinfo.kova_type} = {cinfo.kova_type} {{ {', '.join(cparts)} }}")
                    self.immut_vars.add(old_val)
                    self.rows[("map_val", val_tok)] = (old_val, ty.val, False)
            else:
                self.helpers.add(f"{minfo.cid}_row_touch")
                self._line(buf, indent, f"{old_row}.touch_row()")
            self.scopes.append({})
            new_v_codes = [self._pack_leaf_embedded(be, minfo.leaves[minfo.key_leaf_count + j], buf, indent, state_var) for j, be in enumerate(body_leaves)]
            self.scopes.pop()
            if uses_val and len(val_leaves(ty.val)) > 0:
                del self.rows[("map_val", val_tok)]
            parts = [f"c{j}: {k_tmp}.c{j}" for j in range(minfo.key_leaf_count)]
            for j, code in enumerate(new_v_codes):
                parts.append(f"c{minfo.key_leaf_count + j}: {code}")
            r_lit = f"{minfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{minfo.row_type} {{ unit: 0 }}"
            v = self._tmp("sbr")
            self._line(buf, indent, f"let {v} = {m_tmp}.set_row({r_lit})")
            self.immut_vars.add(v)
            return v

        if op == "map_by":
            s_e, tok, val_leaves_e = a[0], int(a[1]), a[2]
            assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None and isinstance(ty, MapT)
            minfo = self.reg.register_container(ty)
            self.helpers.add(f"{minfo.cid}_empty")
            out_v = self._tmp("mbout")
            uses_row = minfo.key_leaf_count > 0 or self._uses_row_tok(val_leaves_e, "row", tok)
            self._line(buf, indent, f"var {out_v}: {minfo.kova_type} = empty_{minfo.cid}()")
            body_ind, n_close, krow_v = self._emit_set_iter_open(s_e, tok, uses_row, buf, indent, state_var)
            self.scopes.append({})
            v_codes = [
                self._pack_leaf_embedded(ve, minfo.leaves[minfo.key_leaf_count + j], buf, body_ind, state_var)
                for j, ve in enumerate(val_leaves_e)
            ]
            self.scopes.pop()
            if uses_row:
                del self.rows[("row", tok)]
            parts = [f"c{j}: {krow_v}.c{j}" for j in range(minfo.key_leaf_count)]
            for j, vc in enumerate(v_codes):
                parts.append(f"c{minfo.key_leaf_count + j}: {vc}")
            r_lit = f"{minfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{minfo.row_type} {{ unit: 0 }}"
            # Keys from s_e are strictly sorted & unique; direct append with capacity guard is O(1)!
            self._line(buf, body_ind, f'if {out_v}.len >= {minfo.top_cap} {{ panic("{self._cap_msg(minfo)}") }}')
            self._line(buf, body_ind, f"{out_v}.items[{out_v}.len] = {r_lit}")
            self._line(buf, body_ind, f"{out_v}.len += 1")
            self._emit_closes(buf, indent, n_close)
            self.immut_vars.add(out_v)
            return out_v

        if op == "map_eq":
            assert isinstance(a[0].ty, MapT)
            info = self.reg.register_container(a[0].ty)
            self.helpers.add("bit")
            if a[0].op == "map_empty" and a[1].op == "map_empty":
                return "i64(1)"
            if a[1].op == "map_empty":
                m1, _ = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
                return f"bit(({m1}).len == 0)"
            if a[0].op == "map_empty":
                m2, _ = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
                return f"bit(({m2}).len == 0)"
            m1, sm1 = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            m2, sm2 = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
            if sm1 and sm2:
                self.helpers.add(f"{info.cid}_small_eq")
                return f"bit(({m1}) == ({m2}))"
            if sm1 and not sm2:
                self.helpers.add(f"{info.cid}_small_eq_top")
                return f"bit(({m1}).eq_top({m2}))"
            if not sm1 and sm2:
                self.helpers.add(f"{info.cid}_small_eq_top")
                return f"bit(({m2}).eq_top({m1}))"
            self.helpers.add(f"{info.cid}_eq")
            return f"bit(({m1}) == ({m2}))"

        # ---- Nondet Domain Evaluation (Powerset bitmask & setOfMaps mixed-radix) ----
        if op == "domain_powerset":
            s_e, ix_e, off = a[0], a[1], int(a[2])
            assert isinstance(ty, SetT) and isinstance(s_e.ty, SetT)
            info = self.reg.register_container(ty)
            self.helpers.add(f"{info.cid}_empty")
            xs, is_sm = self._emit_expr_maybe_small(s_e, buf, indent, state_var)
            ix = self._emit_expr(ix_e, buf, indent, state_var)
            xs_v = self._bind_stable(xs, info.small_type if is_sm else info.kova_type, "pxs", buf, indent, state_var)
            ix_v = self._tmp("pix")
            mask_v = self._tmp("pmk")
            out_v = self._tmp("pout")
            q_v = self._tmp("pq")
            self._line(buf, indent, f"let {ix_v}: i64 = {ix}")
            self._line(
                buf,
                indent,
                f'if {xs_v}.len > 30 || {ix_v} < 0 || u64({ix_v}) + {off} >= (u64(1) << u64({xs_v}.len)) {{ panic("quint-kova: powerset pick invalid") }}',
            )
            self._line(buf, indent, f"let {mask_v}: u64 = u64({ix_v}) + {off}")
            self._line(buf, indent, f"var {out_v}: {info.kova_type} = empty_{info.cid}()")
            self._line(buf, indent, f"for {q_v} in 0..<{xs_v}.len {{")
            self._line(buf, indent + 1, f"if ({mask_v} & (u64(1) << u64({q_v}))) != 0 {{")
            self._line(buf, indent + 2, f"{out_v}.items[{out_v}.len] = {xs_v}.items[{q_v}]")
            self._line(buf, indent + 2, f"{out_v}.len += 1")
            self._line(buf, indent + 1, "}")
            self._line(buf, indent, "}")
            self.immut_vars.add(out_v)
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
            xs, xsm = self._emit_expr_maybe_small(xs_e, buf, indent, state_var)
            ys, ysm = self._emit_expr_maybe_small(ys_e, buf, indent, state_var)
            ix = self._emit_expr(ix_e, buf, indent, state_var)
            xs_v = self._bind_stable(xs, xinfo.small_type if xsm else xinfo.kova_type, "mxs", buf, indent, state_var)
            ys_v = self._bind_stable(ys, yinfo.small_type if ysm else yinfo.kova_type, "mys", buf, indent, state_var)
            ix_v = self._tmp("mix")
            out_v = self._tmp("mout")
            rest_v = self._tmp("mrst")
            dig_v = self._tmp("mdig")
            q_v = self._tmp("mq")
            r_v = self._tmp("mr")
            kr_v = self._tmp("mkr")
            vr_v = self._tmp("mvr")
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
            parts = [f"c{j}: {kr_v}.c{j}" for j in range(minfo.key_leaf_count)]
            for j in range(len(minfo.leaves) - minfo.key_leaf_count):
                m_idx = minfo.key_leaf_count + j
                parts.append(f"c{m_idx}: {vr_v}.c{j}")
            r_lit = f"{minfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{minfo.row_type} {{ unit: 0 }}"
            self._line(buf, indent + 1, f"{out_v}->put_row_mut({r_lit})")
            self._line(buf, indent, "}")
            self.immut_vars.add(out_v)
            return out_v

        raise ValueError(f"unsupported IR op in emit: {op}")

    def _is_cached(self, e: Expr) -> bool:
        return any(e in sc for sc in self.scopes)

    def _pack_leaf_embedded(self, e: Expr, lf: LeafT, buf: list[str], indent: int, state_var: str) -> str:
        if isinstance(lf, ScalarT):
            return self._emit_expr(e, buf, indent, state_var)
        cinfo = self.reg.register_container(lf)
        if cinfo.has_small:
            if e.op in ("set_empty", "list_empty", "map_empty"):
                self.reg.small_needed.add(cinfo.cid)
                self.helpers.add(f"{cinfo.cid}_small_empty")
                return f"empty_{cinfo.cid}_small()"
            v, is_sm = self._emit_expr_maybe_small(e, buf, indent, state_var)
            return v if is_sm else self._to_embedded(v, lf)
        return self._emit_expr(e, buf, indent, state_var)

    def _const_scalar_set_vals(self, s_e: Expr, sinfo: ContainerInfo) -> list[int] | None:
        if (
            s_e.op == "set_lit"
            and not self._is_cached(s_e)
            and len(sinfo.leaves) == 1
            and isinstance(sinfo.leaves[0], ScalarT)
            and all(len(el) == 1 and el[0].op == "const" for el in s_e.args)
        ):
            vals = sorted({int(el[0].args[0]) for el in s_e.args})
            if len(vals) <= sinfo.top_cap:
                return vals
        return None

    def _emit_closes(self, buf: list[str], base_indent: int, n_close: int) -> None:
        for k in range(n_close - 1, -1, -1):
            self._line(buf, base_indent + k, "}")

    def _emit_set_iter_open(
        self,
        s_e: Expr,
        tok: int,
        uses_row: bool,
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> tuple[int, int, str]:
        """Open a fused loop over a Set expression, binding self.rows[('row', tok)] when uses_row."""
        assert isinstance(s_e.ty, SetT) and s_e.ty.elem is not None
        sinfo = self.reg.register_container(s_e.ty)
        cached = self._is_cached(s_e)
        cvals = self._const_scalar_set_vals(s_e, sinfo)
        if cvals is not None and len(cvals) >= 1:
            idx_v = self._tmp("ci") if uses_row else "_"
            row_v = ""
            if uses_row:
                arr_v = self._tmp("ca")
                et_k = self.reg.kova_type(sinfo.leaves[0])
                lit_fn = _q128_lit if self._is_q128(sinfo.leaves[0]) else _i64_lit
                self._line(buf, indent, f"let {arr_v}: [{len(cvals)}]{et_k} = [{', '.join(lit_fn(c) for c in cvals)}]")
                self._line(buf, indent, f"for {idx_v} in 0..<usize({len(cvals)}) {{")
                row_v = self._tmp("crow")
                self._line(buf, indent + 1, f"let {row_v}: {sinfo.row_type} = {sinfo.row_type} {{ c0: {arr_v}[{idx_v}] }}")
                self.immut_vars.add(row_v)
                self.rows[("row", tok)] = (row_v, s_e.ty.elem, True)
            else:
                self._line(buf, indent, f"for _ in 0..<usize({len(cvals)}) {{")
            return indent + 1, 1, row_v

        if not cached and s_e.op == "list_indices":
            xs_e = s_e.args[0]
            assert isinstance(xs_e.ty, ListT)
            linfo = self.reg.register_container(xs_e.ty)
            xsv, is_sm = self._emit_expr_maybe_small(xs_e, buf, indent, state_var)
            src_v = self._bind_stable(xsv, linfo.small_type if is_sm else linfo.kova_type, "isrc", buf, indent, state_var)
            if (linfo.inner_cap if is_sm else linfo.top_cap) > sinfo.top_cap:
                self._line(buf, indent, f'if {src_v}.len > {sinfo.top_cap} {{ panic("{self._cap_msg(sinfo)}") }}')
            idx_v = self._tmp("ii") if uses_row else "_"
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            row_v = ""
            if uses_row:
                row_v = self._tmp("irow")
                c0_expr = self._from_i64_to_int(f"i64({idx_v})")
                self._line(buf, indent + 1, f"let {row_v}: {sinfo.row_type} = {sinfo.row_type} {{ c0: {c0_expr} }}")
                self.immut_vars.add(row_v)
                self.rows[("row", tok)] = (row_v, s_e.ty.elem, True)
            return indent + 1, 1, row_v

        if not cached and s_e.op == "map_keys":
            m_e = s_e.args[0]
            assert isinstance(m_e.ty, MapT)
            minfo = self.reg.register_container(m_e.ty)
            mv, is_sm = self._emit_expr_maybe_small(m_e, buf, indent, state_var)
            src_v = self._bind_stable(mv, minfo.small_type if is_sm else minfo.kova_type, "msrc", buf, indent, state_var)
            if (minfo.inner_cap if is_sm else minfo.top_cap) > sinfo.top_cap:
                self._line(buf, indent, f'if {src_v}.len > {sinfo.top_cap} {{ panic("{self._cap_msg(sinfo)}") }}')
            need_idx = uses_row and minfo.key_leaf_count > 0
            idx_v = self._tmp("ki") if need_idx else "_"
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            row_v = ""
            if uses_row:
                row_v = self._tmp("krow")
                kfields = ", ".join(f"c{j}: {src_v}.items[{idx_v}].c{j}" for j in range(minfo.key_leaf_count)) or "unit: 0"
                self._line(buf, indent + 1, f"let {row_v}: {sinfo.row_type} = {sinfo.row_type} {{ {kfields} }}")
                self.immut_vars.add(row_v)
                self.rows[("row", tok)] = (row_v, s_e.ty.elem, True)
            return indent + 1, 1, row_v

        if not cached and s_e.op == "set_range":
            lo = self._emit_expr(s_e.args[0], buf, indent, state_var)
            hi = self._emit_expr(s_e.args[1], buf, indent, state_var)
            lo_v = self._tmp("rlo")
            hi_v = self._tmp("rhi")
            if self.is_i128:
                self.helpers.add("q128_range_len")
                rc_v = self._tmp("rc")
                self._line(buf, indent, f"let {lo_v}: Qint128 = {lo}")
                self._line(buf, indent, f"let {hi_v}: Qint128 = {hi}")
                self._line(buf, indent, f"let {rc_v}: i64 = {lo_v}.range_len_or_ovf({hi_v}, {sinfo.top_cap}, true)")
                self._line(buf, indent, f'if {rc_v} < 0 {{ panic("{self._cap_msg(sinfo)}") }}')
                idx_v = self._tmp("ri") if uses_row else "_"
                self._line(buf, indent, f"for {idx_v} in 0..<usize({rc_v}) {{")
                row_v = ""
                if uses_row:
                    self.helpers.add("q128_add")
                    self.helpers.add("q128_from_i64")
                    row_v = self._tmp("rrow")
                    self._line(buf, indent + 1, f"let {row_v}: {sinfo.row_type} = {sinfo.row_type} {{ c0: {lo_v}.add(q128_from_i64(i64({idx_v}))) }}")
                    self.immut_vars.add(row_v)
                    self.rows[("row", tok)] = (row_v, s_e.ty.elem, True)
                return indent + 1, 1, row_v
            rcnt_v = self._tmp("rcnt")
            self._line(buf, indent, f"let {lo_v}: i64 = {lo}")
            self._line(buf, indent, f"let {hi_v}: i64 = {hi}")
            self._line(buf, indent, f"if {lo_v} <= {hi_v} {{")
            self._line(buf, indent + 1, f'if (u64.wrap({hi_v}) -% u64.wrap({lo_v})) >= u64({sinfo.top_cap}) {{ panic("{self._cap_msg(sinfo)}") }}')
            self._line(buf, indent + 1, f"let {rcnt_v}: usize = usize(u64.wrap({hi_v}) -% u64.wrap({lo_v})) + 1")
            idx_v = self._tmp("ri") if uses_row else "_"
            self._line(buf, indent + 1, f"for {idx_v} in 0..<{rcnt_v} {{")
            row_v = ""
            if uses_row:
                row_v = self._tmp("rrow")
                self._line(buf, indent + 2, f"let {row_v}: {sinfo.row_type} = {sinfo.row_type} {{ c0: {lo_v} + i64({idx_v}) }}")
                self.immut_vars.add(row_v)
                self.rows[("row", tok)] = (row_v, s_e.ty.elem, True)
            return indent + 2, 2, row_v

        src, is_sm = self._emit_expr_maybe_small(s_e, buf, indent, state_var)
        src_v = self._bind_stable(src, sinfo.small_type if is_sm else sinfo.kova_type, "ssrc", buf, indent, state_var)
        idx_v = self._tmp("si") if uses_row else "_"
        self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
        row_v = ""
        if uses_row:
            if sinfo.row_bytes >= 32:
                row_v = f"{src_v}.items[{idx_v}]"
            else:
                row_v = self._tmp("srow")
                self._line(buf, indent + 1, f"let {row_v}: {sinfo.row_type} = {src_v}.items[{idx_v}]")
                self.immut_vars.add(row_v)
            self.rows[("row", tok)] = (row_v, s_e.ty.elem, True)
        return indent + 1, 1, row_v

    def _projection_reads_base(self, e: Expr) -> bool:
        if e.op == "fold_get":
            return True
        if e.op == "helper_get":
            callee_hid = int(e.args[0].args[0])
            return int(e.args[1]) not in self.helper_passthrough[callee_hid]
        if e.op == "compound_get":
            base_e: Expr = e.args[0]
            idx = int(e.args[1])
            if base_e.op == "compound_ite":
                return idx not in self._analyze_compound_ite(base_e).identical
            if base_e.op == "compound_let":
                return idx not in self._analyze_compound_let(base_e).identical
            return True
        return False

    def _emit_slim_leaves_pack(
        self,
        slim_ty: ValT | None,
        all_leaves: tuple[Expr, ...],
        stripped: dict[int, Any],
        kept: tuple[int, ...],
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> str:
        """Emit effects for stripped leaves and pack kept leaves in exact left-to-right order."""
        # Zero-copy pass-through when all kept leaves project verbatim in order from one compound expr.
        if slim_ty is not None and len(kept) >= 2:
            k_exprs = tuple(all_leaves[k] for k in kept)
            first = k_exprs[0]
            if (
                first.op in ("compound_get", "helper_get", "fold_get")
                and self._effective_expr_ty(first.args[0]) == CompoundRefT(slim_ty)
                and all(
                    self._is_zero_effect(all_leaves[j])
                    or (all_leaves[j].op == first.op and all_leaves[j].args[0] == first.args[0])
                    for j in stripped
                )
            ):
                base_e = first.args[0]
                if base_e.op == "compound_ite":
                    ci = self._analyze_compound_ite(base_e)
                    if all(
                        e.op == "compound_get" and e.args[0] == base_e and ci.idx_map.get(int(e.args[1])) == ni
                        for ni, e in enumerate(k_exprs)
                    ):
                        return self._emit_expr(base_e, buf, indent, state_var)
                elif base_e.op == "compound_let":
                    cl = self._analyze_compound_let(base_e)
                    if all(
                        e.op == "compound_get" and e.args[0] == base_e and cl.idx_map.get(int(e.args[1])) == ni
                        for ni, e in enumerate(k_exprs)
                    ):
                        return self._emit_expr(base_e, buf, indent, state_var)
                elif base_e.op == "helper_call":
                    chid = int(base_e.args[0])
                    imap = self.helper_ret_index_map[chid]
                    if all(
                        e.op == "helper_get" and e.args[0] == base_e and imap.get(int(e.args[1])) == ni
                        for ni, e in enumerate(k_exprs)
                    ):
                        return self._emit_expr(base_e, buf, indent, state_var)
                elif base_e.op == "fold_eval":
                    if all(
                        e.op == "fold_get" and e.args[0] == base_e and int(e.args[1]) == ni
                        for ni, e in enumerate(k_exprs)
                    ):
                        return self._emit_expr(base_e, buf, indent, state_var)

        kept_bases = {
            all_leaves[k].args[0]
            for k in kept
            if self._projection_reads_base(all_leaves[k])
        }
        kept_vals: list[str] = []
        for j, le in enumerate(all_leaves):
            if j in stripped:
                if le.op in ("compound_get", "helper_get", "fold_get") and le.args[0] in kept_bases:
                    self._emit_expr(le.args[0], buf, indent, state_var)
                else:
                    self._emit_effect_only(le, buf, indent, state_var)
            else:
                kept_vals.append(self._emit_expr(le, buf, indent, state_var))
        if slim_ty is None or len(kept_vals) == 0:
            return "i64(0)"
        if len(kept_vals) == 1:
            return kept_vals[0]
        cinfo = self.reg.register_compound(slim_ty)
        parts = [f"c{ni}: {v}" for ni, v in enumerate(kept_vals)]
        return f"{cinfo.kova_type} {{ {', '.join(parts)} }}"

    # ---- Zero-Copy Out-Buffer Emission (_emit_into & _emit_compound_into) ----

    def _emit_copy_into_dst(
        self,
        dst: str,
        lf: LeafT,
        val_code: str,
        is_small: bool,
        buf: list[str],
        indent: int,
    ) -> None:
        if isinstance(lf, ScalarT):
            self._line(buf, indent, f"{dst} = {val_code}")
            return
        if val_code == dst:
            return
        cinfo = self.reg.register_container(lf)
        if is_small:
            self.helpers.add(f"{cinfo.cid}_copy_small_into")
            self._line(buf, indent, f"({val_code}).copy_small_into(mut {dst})")
        elif cinfo.top_bytes >= OUT_PARAM_BYTES:
            self.helpers.add(f"{cinfo.cid}_copy_live")
            self._line(buf, indent, f"({val_code}).copy_live_into(mut {dst})")
        else:
            self._line(buf, indent, f"{dst} = {val_code}")

    def _emit_copy_val_into_dst(
        self,
        dst: str,
        val_ty: ValT,
        src_var: str,
        buf: list[str],
        indent: int,
    ) -> None:
        leaves = val_leaves(val_ty)
        if len(leaves) == 0:
            return
        if len(leaves) == 1:
            self._emit_copy_into_dst(dst, leaves[0], src_var, False, buf, indent)
            return
        for j, lf in enumerate(leaves):
            self._emit_copy_into_dst(f"{dst}.c{j}", lf, f"{src_var}.c{j}", False, buf, indent)

    def _emit_row_leaf_into(
        self,
        dst_field: str,
        lf: LeafT,
        e: Expr,
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> None:
        if isinstance(lf, ScalarT):
            v = self._emit_expr(e, buf, indent, state_var)
            self._line(buf, indent, f"{dst_field} = {v}")
            return
        ch = self.reg.register_container(lf)
        if e.op in ("set_empty", "list_empty", "map_empty"):
            self._line(buf, indent, f"{dst_field}.len = 0")
            return
        if ch.has_small:
            v, is_sm = self._emit_expr_maybe_small(e, buf, indent, state_var)
            if is_sm:
                self.helpers.add(f"{ch.cid}_small_copy_live")
                self._line(buf, indent, f"({v}).copy_live_into(mut {dst_field})")
            else:
                self.helpers.add(f"{ch.cid}_copy_to_small_into")
                self._line(buf, indent, f"({v}).copy_to_small_into(mut {dst_field})")
        else:
            self._emit_into(dst_field, lf, e, buf, indent, state_var)

    def _emit_row_into(
        self,
        info: ContainerInfo,
        dst_row: str,
        leaf_exprs: tuple[Expr, ...],
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> None:
        if not info.leaves:
            self._line(buf, indent, f"{dst_row}.unit = 0")
            return
        for j, (lf, e) in enumerate(zip(info.leaves, leaf_exprs)):
            self._emit_row_leaf_into(f"{dst_row}.c{j}", lf, e, buf, indent, state_var)

    def _emit_into(
        self,
        dst: str,
        dst_ty: LeafT,
        e: Expr,
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> None:
        """Emit expression `e` writing its result directly into mutable `dst` (zero bzero / zero return copy)."""
        if isinstance(dst_ty, ScalarT):
            v = self._emit_expr(e, buf, indent, state_var)
            self._line(buf, indent, f"{dst} = {v}")
            return

        # CSE cache hit -> copy live from cached value
        for scope in reversed(self.scopes):
            hit = scope.get(e)
            if hit is not None:
                self._emit_copy_into_dst(dst, dst_ty, hit, False, buf, indent)
                return

        self.emit_visits += 1
        if self.emit_visits > MAX_EMIT_EXPR_VISITS:
            raise Unsupported(f"emitted expression size exceeds safe bound ({MAX_EMIT_EXPR_VISITS})")

        op = e.op
        a = e.args
        cinfo = self.reg.register_container(dst_ty)

        if op == "seq":
            self._emit_effect_only(a[0], buf, indent, state_var)
            self._emit_into(dst, dst_ty, a[1], buf, indent, state_var)
            return

        if op == "let_val":
            lid, lty, rhs_leaves, body_e = int(a[0]), a[1], a[2], a[3]
            body_free = self._expr_free_leaves(body_e)
            l_leaves = val_leaves(lty)
            bound: list[int] = []
            for li, re_e in enumerate(rhs_leaves):
                if ("local_leaf", (lid, li)) in body_free:
                    code = self._emit_expr(re_e, buf, indent, state_var)
                    ref = self._bind_stable(code, self.reg.kova_type(l_leaves[li]), "lv", buf, indent, state_var)
                    self.local_arg_leaves[(lid, li)] = ref
                    bound.append(li)
                else:
                    self._emit_effect_only(re_e, buf, indent, state_var)
            if bound:
                self.scopes.append({})
                try:
                    self._emit_into(dst, dst_ty, body_e, buf, indent, state_var)
                finally:
                    self.scopes.pop()
                    for li in bound:
                        del self.local_arg_leaves[(lid, li)]
            else:
                self._emit_into(dst, dst_ty, body_e, buf, indent, state_var)
            return

        if op in ("set_empty", "list_empty", "map_empty"):
            self._line(buf, indent, f"{dst}.len = 0")
            return

        if op == "compound_get":
            base_e: Expr = a[0]
            orig_idx = int(a[1])
            ident_tgt: tuple[Any, ...] | None = None
            if base_e.op == "compound_ite":
                ident_tgt = self._analyze_compound_ite(base_e).identical.get(orig_idx)
            elif base_e.op == "compound_let":
                ident_tgt = self._analyze_compound_let(base_e).identical.get(orig_idx)
            if ident_tgt is not None and ident_tgt[0] == "empty":
                self._emit_effect_only(base_e, buf, indent, state_var)
                self._line(buf, indent, f"{dst}.len = 0")
                return

        if op == "ite":
            cond = self._emit_expr(a[0], buf, indent, state_var)
            self._line(buf, indent, f"if {cond} != 0 {{")
            self.scopes.append({})
            self._emit_into(dst, dst_ty, a[1], buf, indent + 1, state_var)
            self.scopes.pop()
            self._line(buf, indent, "} else {")
            self.scopes.append({})
            self._emit_into(dst, dst_ty, a[2], buf, indent + 1, state_var)
            self.scopes.pop()
            self._line(buf, indent, "}")
            return

        if op == "helper_call":
            hid, arg_leaf_tuples = int(a[0]), a[1]
            if self._helper_uses_out_param(hid):
                hg = self._ensure_helper_emitted(hid)
                if hg is not None and hg > self._cur_arena_max_callee:
                    self._cur_arena_max_callee = hg
                hdef = self.m.helpers[hid]
                used_set = self.helper_used_leaves_set[hid]
                used_order = self.helper_used_leaves[hid]
                pt_targets = self.helper_passthrough_targets[hid]
                evaluated: dict[tuple[int, int], str] = {}
                for pi, a_leaves in enumerate(arg_leaf_tuples):
                    for li, ae in enumerate(a_leaves):
                        if (pi, li) in used_set:
                            evaluated[(pi, li)] = self._emit_expr(ae, buf, indent, state_var)
                        elif (pi, li) in pt_targets and self._should_precache_pt_arg(ae):
                            ev = self._emit_expr(ae, buf, indent, state_var)
                            assert isinstance(ae.ty, (ScalarT, SetT, ListT, MapT))
                            ev = self._bind_stable(ev, self.reg.kova_type(ae.ty), "hpt", buf, indent, state_var)
                            self.scopes[-1][ae] = ev
                            self._emit_touch(ev, ae.ty, buf, indent)
                        else:
                            self._emit_effect_only(ae, buf, indent, state_var)
                all_args = ([state_var] if hdef.uses_state else []) + [evaluated[k] for k in used_order]
                ar_tail = [f"mut __AR_SUB_{hg}__"] if hg is not None else []
                if not self._args_alias_dst(dst, all_args):
                    self._line(buf, indent, f"{dst}->helper_{hid}({', '.join(all_args + ar_tail)})")
                else:
                    scr = self._alloc_buf_var(dst_ty, "hscr", buf, indent)
                    self._line(buf, indent, f"{scr}->helper_{hid}({', '.join(all_args + ar_tail)})")
                    self._emit_copy_into_dst(dst, dst_ty, scr, False, buf, indent)
                return

        if op == "fold_eval":
            fid = int(a[0])
            if self._fold_uses_out_param(fid):
                hg = self._ensure_fold_emitted(fid)
                if hg is not None and hg > self._cur_arena_max_callee:
                    self._cur_arena_max_callee = hg
                fd = self.m.folds[fid]
                caps = self._fold_captures(fid)
                all_args = ([state_var] if fd.uses_state else []) + [self._capture_arg_expr(c) for c in caps]
                ar_tail = [f"mut __AR_SUB_{hg}__"] if hg is not None else []
                if not self._args_alias_dst(dst, all_args):
                    self._line(buf, indent, f"{dst}->eval_fold_{fid}({', '.join(all_args + ar_tail)})")
                else:
                    scr = self._alloc_buf_var(dst_ty, "fscr", buf, indent)
                    self._line(buf, indent, f"{scr}->eval_fold_{fid}({', '.join(all_args + ar_tail)})")
                    self._emit_copy_into_dst(dst, dst_ty, scr, False, buf, indent)
                return

        if op == "set_lit":
            self._line(buf, indent, f"{dst}.len = 0")
            if a:
                self.helpers.add(f"{cinfo.cid}_insert_mut")
                for elem_leaves in a:
                    r = self._pack_container_row(cinfo, elem_leaves, buf, indent, state_var)
                    self._line(buf, indent, f"{dst}->insert_mut({r})")
            return

        if op == "set_range":
            self.helpers.add(f"{cinfo.cid}_insert_mut")
            lo = self._emit_expr(a[0], buf, indent, state_var)
            hi = self._emit_expr(a[1], buf, indent, state_var)
            lo_v = self._tmp("lo")
            hi_v = self._tmp("hi")
            if self.is_i128:
                self.helpers.add("q128_range_len")
                self.helpers.add("q128_add")
                self.helpers.add("q128_from_i64")
                rc_v = self._tmp("rc")
                ri_v = self._tmp("ri")
                self._line(buf, indent, f"let {lo_v}: Qint128 = {lo}")
                self._line(buf, indent, f"let {hi_v}: Qint128 = {hi}")
                self._line(buf, indent, f"{dst}.len = 0")
                self._line(buf, indent, f"let {rc_v}: i64 = {lo_v}.range_len_or_ovf({hi_v}, {cinfo.top_cap}, true)")
                self._line(buf, indent, f'if {rc_v} < 0 {{ panic("{self._cap_msg(cinfo)}") }}')
                self._line(buf, indent, f"for {ri_v} in 0..<usize({rc_v}) {{")
                self._line(buf, indent + 1, f"{dst}->insert_mut({cinfo.row_type} {{ c0: {lo_v}.add(q128_from_i64(i64({ri_v}))) }})")
                self._line(buf, indent, "}")
            else:
                cur_v = self._tmp("cur")
                self._line(buf, indent, f"let {lo_v}: i64 = {lo}")
                self._line(buf, indent, f"let {hi_v}: i64 = {hi}")
                self._line(buf, indent, f"{dst}.len = 0")
                self._line(buf, indent, f"if {lo_v} <= {hi_v} {{")
                self._line(buf, indent + 1, f"var {cur_v}: i64 = {lo_v}")
                self._line(buf, indent + 1, "for {")
                self._line(buf, indent + 2, f"{dst}->insert_mut({cinfo.row_type} {{ c0: {cur_v} }})")
                self._line(buf, indent + 2, f"if {cur_v} == {hi_v} {{ break }}")
                self._line(buf, indent + 2, f"{cur_v} = {cur_v} + 1")
                self._line(buf, indent + 1, "}")
                self._line(buf, indent, "}")
            return

        if op == "set_union":
            self.helpers.add(f"{cinfo.cid}_insert_mut")
            self._emit_into(dst, dst_ty, a[0], buf, indent, state_var)
            if a[1].op == "set_lit" and not self._is_cached(a[1]) and len(a[1].args) <= cinfo.top_cap:
                rows: list[str] = []
                for el in a[1].args:
                    r = self._pack_container_row(cinfo, el, buf, indent, state_var)
                    rv = self._tmp("sur")
                    self._line(buf, indent, f"let {rv}: {cinfo.row_type} = {r}")
                    rows.append(rv)
                for rv in rows:
                    self._line(buf, indent, f"{dst}->insert_mut({rv})")
                return
            ov, is_sm = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
            o_ref = self._bind_stable(ov, cinfo.small_type if is_sm else cinfo.kova_type, "suo", buf, indent, state_var)
            qi = self._tmp("suq")
            self._line(buf, indent, f"for {qi} in 0..<{o_ref}.len {{ {dst}->insert_mut({o_ref}.items[{qi}]) }}")
            return

        if op == "set_exclude":
            self._emit_into(dst, dst_ty, a[0], buf, indent, state_var)
            if a[1].op == "set_lit" and not self._is_cached(a[1]) and len(a[1].args) == 1:
                r = self._pack_container_row(cinfo, a[1].args[0], buf, indent, state_var)
                self.helpers.add(f"{cinfo.cid}_remove_mut")
                self._line(buf, indent, f"{dst}->remove_mut({r})")
                return
            ov, is_sm = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
            o_ref = self._bind_stable(ov, cinfo.small_type if is_sm else cinfo.kova_type, "seo", buf, indent, state_var)
            self.helpers.add(f"{cinfo.cid}_exclude_small_mut" if is_sm else f"{cinfo.cid}_exclude_mut")
            mname = "exclude_small_mut" if is_sm else "exclude_mut"
            self._line(buf, indent, f"{dst}->{mname}({o_ref})")
            return

        if op == "set_intersect":
            s1, sm1 = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            s2, sm2 = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
            s1_ref = self._bind_stable(s1, cinfo.small_type if sm1 else cinfo.kova_type, "sia", buf, indent, state_var)
            s2_ref = self._bind_stable(s2, cinfo.small_type if sm2 else cinfo.kova_type, "sib", buf, indent, state_var)
            self.helpers.add(f"{cinfo.cid}_small_contains" if sm2 else f"{cinfo.cid}_contains")
            qi = self._tmp("siq")
            self._line(buf, indent, f"{dst}.len = 0")
            self._line(buf, indent, f"for {qi} in 0..<{s1_ref}.len {{")
            self._line(buf, indent + 1, f"if ({s2_ref}).contains({s1_ref}.items[{qi}]) != 0 {{")
            self._line(buf, indent + 2, f"{dst}.items[{dst}.len] = {s1_ref}.items[{qi}]")
            self._line(buf, indent + 2, f"{dst}.len += 1")
            self._line(buf, indent + 1, "}")
            self._line(buf, indent, "}")
            return

        if op == "set_filter":
            s_e, tok, pred = a[0], int(a[1]), a[2]
            self._line(buf, indent, f"{dst}.len = 0")
            hdr_pos = len(buf)
            body_ind, n_close, row_v = self._emit_set_iter_open(s_e, tok, True, buf, indent, state_var)
            hoists: list[str] = []
            self.loop_hoist_stack.append(hoists)
            try:
                pv = self._child_expr(pred, buf, body_ind, state_var)
            finally:
                self.loop_hoist_stack.pop()
            del self.rows[("row", tok)]
            self._line(buf, body_ind, f"if {pv} != 0 {{")
            self._line(buf, body_ind + 1, f"{dst}.items[{dst}.len] = {row_v}")
            self._line(buf, body_ind + 1, f"{dst}.len += 1")
            self._line(buf, body_ind, "}")
            self._emit_closes(buf, indent, n_close)
            self._flush_loop_hoists(hoists, buf, hdr_pos, indent)
            return

        if op == "set_map":
            s_e, tok, out_leaves = a[0], int(a[1]), a[2]
            self.helpers.add(f"{cinfo.cid}_insert_mut")
            uses_row = self._uses_row_tok(out_leaves, "row", tok)
            self._line(buf, indent, f"{dst}.len = 0")
            hdr_pos = len(buf)
            body_ind, n_close, _ = self._emit_set_iter_open(s_e, tok, uses_row, buf, indent, state_var)
            hoists = []
            self.loop_hoist_stack.append(hoists)
            self.scopes.append({})
            try:
                r_lit = self._pack_container_row(cinfo, out_leaves, buf, body_ind, state_var)
            finally:
                self.scopes.pop()
                self.loop_hoist_stack.pop()
            if uses_row:
                del self.rows[("row", tok)]
            self._line(buf, body_ind, f"{dst}->insert_mut({r_lit})")
            self._emit_closes(buf, indent, n_close)
            self._flush_loop_hoists(hoists, buf, hdr_pos, indent)
            return

        if op == "set_flat_map":
            s_e, tok, body_e = a[0], int(a[1]), a[2]
            self.helpers.add(f"{cinfo.cid}_insert_mut")
            uses_row = self._uses_row_tok(body_e, "row", tok)
            self._line(buf, indent, f"{dst}.len = 0")
            hdr_pos = len(buf)
            body_ind, n_close, _ = self._emit_set_iter_open(s_e, tok, uses_row, buf, indent, state_var)
            hoists = []
            self.loop_hoist_stack.append(hoists)
            self.scopes.append({})
            try:
                iv, iv_sm = self._emit_expr_maybe_small(body_e, buf, body_ind, state_var)
            finally:
                self.scopes.pop()
                self.loop_hoist_stack.pop()
            if uses_row:
                del self.rows[("row", tok)]
            sub_v = self._bind_stable(iv, cinfo.small_type if iv_sm else cinfo.kova_type, "fmsub", buf, body_ind, state_var)
            j_v = self._tmp("fmj")
            self._line(buf, body_ind, f"for {j_v} in 0..<{sub_v}.len {{ {dst}->insert_mut({sub_v}.items[{j_v}]) }}")
            self._emit_closes(buf, indent, n_close)
            self._flush_loop_hoists(hoists, buf, hdr_pos, indent)
            return

        if op == "set_flatten":
            s_e = a[0]
            assert isinstance(s_e.ty, SetT)
            in_info = self.reg.register_container(s_e.ty)
            self.helpers.add(f"{cinfo.cid}_insert_mut")
            src, is_sm = self._emit_expr_maybe_small(s_e, buf, indent, state_var)
            src_v = self._bind_stable(src, in_info.small_type if is_sm else in_info.kova_type, "flsrc", buf, indent, state_var)
            idx_v = self._tmp("fli")
            j_v = self._tmp("flj")
            self._line(buf, indent, f"{dst}.len = 0")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            self._line(buf, indent + 1, f"for {j_v} in 0..<{src_v}.items[{idx_v}].c0.len {{ {dst}->insert_mut({src_v}.items[{idx_v}].c0.items[{j_v}]) }}")
            self._line(buf, indent, "}")
            return

        if op == "list_lit":
            self._line(buf, indent, f"{dst}.len = 0")
            if a:
                self.helpers.add(f"{cinfo.cid}_append_mut")
                for elem_leaves in a:
                    r = self._pack_container_row(cinfo, elem_leaves, buf, indent, state_var)
                    self._line(buf, indent, f"{dst}->append_mut({r})")
            return

        if op == "list_range":
            self.helpers.add(f"{cinfo.cid}_append_mut")
            lo = self._emit_expr(a[0], buf, indent, state_var)
            hi = self._emit_expr(a[1], buf, indent, state_var)
            lo_v = self._tmp("lro")
            hi_v = self._tmp("lhi")
            if self.is_i128:
                self.helpers.add("q128_range_len")
                self.helpers.add("q128_add")
                self.helpers.add("q128_from_i64")
                rc_v = self._tmp("lrc")
                ri_v = self._tmp("lri")
                self._line(buf, indent, f"let {lo_v}: Qint128 = {lo}")
                self._line(buf, indent, f"let {hi_v}: Qint128 = {hi}")
                self._line(buf, indent, f"{dst}.len = 0")
                self._line(buf, indent, f"let {rc_v}: i64 = {lo_v}.range_len_or_ovf({hi_v}, {cinfo.top_cap}, false)")
                self._line(buf, indent, f'if {rc_v} < 0 {{ panic("{self._cap_msg(cinfo)}") }}')
                self._line(buf, indent, f"for {ri_v} in 0..<usize({rc_v}) {{")
                self._line(buf, indent + 1, f"{dst}->append_mut({cinfo.row_type} {{ c0: {lo_v}.add(q128_from_i64(i64({ri_v}))) }})")
                self._line(buf, indent, "}")
            else:
                cur_v = self._tmp("lcur")
                self._line(buf, indent, f"let {lo_v}: i64 = {lo}")
                self._line(buf, indent, f"let {hi_v}: i64 = {hi}")
                self._line(buf, indent, f"{dst}.len = 0")
                self._line(buf, indent, f"if {lo_v} < {hi_v} {{")
                self._line(buf, indent + 1, f"var {cur_v}: i64 = {lo_v}")
                self._line(buf, indent + 1, "for {")
                self._line(buf, indent + 2, f"{dst}->append_mut({cinfo.row_type} {{ c0: {cur_v} }})")
                self._line(buf, indent + 2, f"{cur_v} = {cur_v} + 1")
                self._line(buf, indent + 2, f"if {cur_v} == {hi_v} {{ break }}")
                self._line(buf, indent + 1, "}")
                self._line(buf, indent, "}")
            return

        if op == "list_append":
            self._emit_into(dst, dst_ty, a[0], buf, indent, state_var)
            if cinfo.row_bytes >= 64:
                if all(le.quint_total for le in a[1]):
                    self._line(buf, indent, f'if {dst}.len >= {cinfo.top_cap} {{ panic("{self._cap_msg(cinfo)}") }}')
                    widx = self._tmp("widx")
                    self._line(buf, indent, f"let {widx}: usize = {dst}.len")
                    self._emit_row_into(cinfo, f"{dst}.items[{widx}]", a[1], buf, indent, state_var)
                    self._line(buf, indent, f"{dst}.len += 1")
                else:
                    self._line(buf, indent, f"if {dst}.len < {cinfo.top_cap} {{")
                    self.scopes.append({})
                    widx = self._tmp("widx")
                    self._line(buf, indent + 1, f"let {widx}: usize = {dst}.len")
                    self._emit_row_into(cinfo, f"{dst}.items[{widx}]", a[1], buf, indent + 1, state_var)
                    self._line(buf, indent + 1, f"{dst}.len += 1")
                    self.scopes.pop()
                    self._line(buf, indent, "} else {")
                    self.scopes.append({})
                    for le in a[1]:
                        self._emit_effect_only(le, buf, indent + 1, state_var)
                    self.scopes.pop()
                    self._line(buf, indent + 1, f'panic("{self._cap_msg(cinfo)}")')
                    self._line(buf, indent, "}")
            else:
                self.helpers.add(f"{cinfo.cid}_append_mut")
                r = self._pack_container_row(cinfo, a[1], buf, indent, state_var)
                self._line(buf, indent, f"{dst}->append_mut({r})")
            return

        if op == "list_concat":
            self.helpers.add(f"{cinfo.cid}_append_mut")
            self._emit_into(dst, dst_ty, a[0], buf, indent, state_var)
            ov, is_sm = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
            o_ref = self._bind_stable(ov, cinfo.small_type if is_sm else cinfo.kova_type, "lco", buf, indent, state_var)
            qi = self._tmp("lcq")
            self._line(buf, indent, f"for {qi} in 0..<{o_ref}.len {{ {dst}->append_mut({o_ref}.items[{qi}]) }}")
            return

        if op == "list_replace_at":
            self.helpers.add(f"{cinfo.cid}_replace_at_mut")
            self._emit_into(dst, dst_ty, a[0], buf, indent, state_var)
            iv = self._int_to_i64_checked(self._emit_expr(a[1], buf, indent, state_var))
            r = self._pack_container_row(cinfo, a[2], buf, indent, state_var)
            self._line(buf, indent, f"{dst}->replace_at_mut({iv}, {r})")
            return

        if op == "list_tail":
            xsv, is_sm = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            src_v = self._bind_stable(xsv, cinfo.small_type if is_sm else cinfo.kova_type, "lts", buf, indent, state_var)
            self._line(buf, indent, f'if {src_v}.len == 0 {{ panic("quint-kova: tail on empty list") }}')
            qi = self._tmp("lti")
            self._line(buf, indent, f"for {qi} in 1..<{src_v}.len {{ {dst}.items[{qi} - 1] = {src_v}.items[{qi}] }}")
            self._line(buf, indent, f"{dst}.len = {src_v}.len - 1")
            return

        if op == "list_slice":
            xsv, is_sm = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            src_v = self._bind_stable(xsv, cinfo.small_type if is_sm else cinfo.kova_type, "lss", buf, indent, state_var)
            lo = self._int_to_i64_checked(self._emit_expr(a[1], buf, indent, state_var))
            hi = self._int_to_i64_checked(self._emit_expr(a[2], buf, indent, state_var))
            lo_v = self._tmp("lslo")
            hi_v = self._tmp("lshi")
            qi = self._tmp("lsi")
            self._line(buf, indent, f"let {lo_v}: i64 = {lo}")
            self._line(buf, indent, f"let {hi_v}: i64 = {hi}")
            self._line(buf, indent, f'if {lo_v} < 0 || {hi_v} < {lo_v} || usize({hi_v}) > {src_v}.len {{ panic("quint-kova: slice out of bounds") }}')
            self._line(buf, indent, f"{dst}.len = 0")
            self._line(buf, indent, f"for {qi} in usize({lo_v})..<usize({hi_v}) {{")
            self._line(buf, indent + 1, f"{dst}.items[{dst}.len] = {src_v}.items[{qi}]")
            self._line(buf, indent + 1, f"{dst}.len += 1")
            self._line(buf, indent, "}")
            return

        if op == "list_indices":
            assert isinstance(a[0].ty, ListT)
            linfo = self.reg.register_container(a[0].ty)
            xsv, is_sm = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            src_v = self._bind_stable(xsv, linfo.small_type if is_sm else linfo.kova_type, "isrc", buf, indent, state_var)
            if (linfo.inner_cap if is_sm else linfo.top_cap) > cinfo.top_cap:
                self._line(buf, indent, f'if {src_v}.len > {cinfo.top_cap} {{ panic("{self._cap_msg(cinfo)}") }}')
            ii = self._tmp("ii")
            c0_expr = self._from_i64_to_int(f"i64({ii})")
            self._line(buf, indent, f"for {ii} in 0..<{src_v}.len {{ {dst}.items[{ii}] = {cinfo.row_type} {{ c0: {c0_expr} }} }}")
            self._line(buf, indent, f"{dst}.len = {src_v}.len")
            return

        if op == "list_select":
            xs_e, tok, pred = a[0], int(a[1]), a[2]
            assert isinstance(xs_e.ty, ListT) and xs_e.ty.elem is not None
            src, is_sm = self._emit_expr_maybe_small(xs_e, buf, indent, state_var)
            src_v = self._bind_stable(src, cinfo.small_type if is_sm else cinfo.kova_type, "ssrc", buf, indent, state_var)
            idx_v = self._tmp("si")
            self._line(buf, indent, f"{dst}.len = 0")
            hdr_pos = len(buf)
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            if cinfo.row_bytes >= 32:
                row_v = f"{src_v}.items[{idx_v}]"
            else:
                row_v = self._tmp("srow")
                self._line(buf, indent + 1, f"let {row_v}: {cinfo.row_type} = {src_v}.items[{idx_v}]")
                self.immut_vars.add(row_v)
            self.rows[("list_row", tok)] = (row_v, xs_e.ty.elem, True)
            hoists = []
            self.loop_hoist_stack.append(hoists)
            try:
                pv = self._child_expr(pred, buf, indent + 1, state_var)
            finally:
                self.loop_hoist_stack.pop()
            del self.rows[("list_row", tok)]
            self._line(buf, indent + 1, f"if {pv} != 0 {{")
            self._line(buf, indent + 2, f"{dst}.items[{dst}.len] = {row_v}")
            self._line(buf, indent + 2, f"{dst}.len += 1")
            self._line(buf, indent + 1, "}")
            self._line(buf, indent, "}")
            self._flush_loop_hoists(hoists, buf, hdr_pos, indent)
            return

        if op == "list_map":
            xs_e, tok, out_leaves = a[0], int(a[1]), a[2]
            assert isinstance(xs_e.ty, ListT) and xs_e.ty.elem is not None
            in_info = self.reg.register_container(xs_e.ty)
            src, is_sm = self._emit_expr_maybe_small(xs_e, buf, indent, state_var)
            src_v = self._bind_stable(src, in_info.small_type if is_sm else in_info.kova_type, "lmsrc", buf, indent, state_var)
            uses_row = self._uses_row_tok(out_leaves, "list_row", tok)
            idx_v = self._tmp("lmi") if uses_row else "_"
            self._line(buf, indent, f"{dst}.len = 0")
            hdr_pos = len(buf)
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            if uses_row:
                if in_info.row_bytes >= 32:
                    row_v = f"{src_v}.items[{idx_v}]"
                else:
                    row_v = self._tmp("lmrow")
                    self._line(buf, indent + 1, f"let {row_v}: {in_info.row_type} = {src_v}.items[{idx_v}]")
                    self.immut_vars.add(row_v)
                self.rows[("list_row", tok)] = (row_v, xs_e.ty.elem, True)
            hoists = []
            self.loop_hoist_stack.append(hoists)
            self.scopes.append({})
            try:
                src_cap_lm = in_info.inner_cap if is_sm else in_info.top_cap
                if cinfo.row_bytes >= 64:
                    if src_cap_lm <= cinfo.top_cap or all(le.quint_total for le in out_leaves):
                        self._line(buf, indent + 1, f'if {dst}.len >= {cinfo.top_cap} {{ panic("{self._cap_msg(cinfo)}") }}')
                        widx = self._tmp("widx")
                        self._line(buf, indent + 1, f"let {widx}: usize = {dst}.len")
                        self._emit_row_into(cinfo, f"{dst}.items[{widx}]", out_leaves, buf, indent + 1, state_var)
                        self._line(buf, indent + 1, f"{dst}.len += 1")
                    else:
                        self._line(buf, indent + 1, f"if {dst}.len < {cinfo.top_cap} {{")
                        self.scopes.append({})
                        widx = self._tmp("widx")
                        self._line(buf, indent + 2, f"let {widx}: usize = {dst}.len")
                        self._emit_row_into(cinfo, f"{dst}.items[{widx}]", out_leaves, buf, indent + 2, state_var)
                        self._line(buf, indent + 2, f"{dst}.len += 1")
                        self.scopes.pop()
                        self._line(buf, indent + 1, "} else {")
                        self.scopes.append({})
                        for le in out_leaves:
                            self._emit_effect_only(le, buf, indent + 2, state_var)
                        self.scopes.pop()
                        self._line(buf, indent + 2, f'panic("{self._cap_msg(cinfo)}")')
                        self._line(buf, indent + 1, "}")
                else:
                    self.helpers.add(f"{cinfo.cid}_append_mut")
                    r_lit = self._pack_container_row(cinfo, out_leaves, buf, indent + 1, state_var)
                    self._line(buf, indent + 1, f"{dst}->append_mut({r_lit})")
            finally:
                self.scopes.pop()
                self.loop_hoist_stack.pop()
            if uses_row:
                del self.rows[("list_row", tok)]
            self._line(buf, indent, "}")
            self._flush_loop_hoists(hoists, buf, hdr_pos, indent)
            return

        if op == "map_lit":
            self._line(buf, indent, f"{dst}.len = 0")
            if a:
                self.helpers.add(f"{cinfo.cid}_put_mut")
                for k_leaves, v_leaves in a:
                    r = self._pack_container_row(cinfo, k_leaves + v_leaves, buf, indent, state_var)
                    self._line(buf, indent, f"{dst}->put_row_mut({r})")
            return

        if op == "set_to_map":
            s_e = a[0]
            assert isinstance(s_e.ty, SetT)
            sinfo = self.reg.register_container(s_e.ty)
            self.helpers.add(f"{cinfo.cid}_put_mut")
            sv, is_sm = self._emit_expr_maybe_small(s_e, buf, indent, state_var)
            src_v = self._bind_stable(sv, sinfo.small_type if is_sm else sinfo.kova_type, "smsrc", buf, indent, state_var)
            idx_v = self._tmp("smi")
            self._line(buf, indent, f"{dst}.len = 0")
            self._line(buf, indent, f"for {idx_v} in 0..<{src_v}.len {{")
            parts = [f"c{j}: {src_v}.items[{idx_v}].c{j}" for j in range(len(cinfo.leaves))]
            r_lit = f"{cinfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{cinfo.row_type} {{ unit: 0 }}"
            self._line(buf, indent + 1, f"{dst}->put_row_mut({r_lit})")
            self._line(buf, indent, "}")
            return

        if op == "map_keys":
            assert isinstance(a[0].ty, MapT)
            minfo = self.reg.register_container(a[0].ty)
            mv, is_sm = self._emit_expr_maybe_small(a[0], buf, indent, state_var)
            src_v = self._bind_stable(mv, minfo.small_type if is_sm else minfo.kova_type, "mks", buf, indent, state_var)
            if (minfo.inner_cap if is_sm else minfo.top_cap) > cinfo.top_cap:
                self._line(buf, indent, f'if {src_v}.len > {cinfo.top_cap} {{ panic("{self._cap_msg(cinfo)}") }}')
            qi = self._tmp("mki")
            kfields = ", ".join(f"c{j}: {src_v}.items[{qi}].c{j}" for j in range(minfo.key_leaf_count)) or "unit: 0"
            self._line(buf, indent, f"for {qi} in 0..<{src_v}.len {{ {dst}.items[{qi}] = {cinfo.row_type} {{ {kfields} }} }}")
            self._line(buf, indent, f"{dst}.len = {src_v}.len")
            return

        if op in ("map_put", "map_set"):
            self._emit_into(dst, dst_ty, a[0], buf, indent, state_var)
            r = self._pack_container_row(cinfo, a[1] + a[2], buf, indent, state_var)
            if op == "map_put":
                self.helpers.add(f"{cinfo.cid}_put_mut")
                self._line(buf, indent, f"{dst}->put_row_mut({r})")
            else:
                self.helpers.add(f"{cinfo.cid}_set_mut")
                self._line(buf, indent, f"{dst}->set_row_mut({r})")
            return

        if op == "map_set_by":
            k_leaves, val_tok, body_leaves = a[1], int(a[2]), a[3]
            assert isinstance(cinfo.ty, MapT) and cinfo.ty.val is not None and cinfo.key_set_cid is not None
            kinfo = self.reg.by_cid[cinfo.key_set_cid]
            self.helpers.add(f"{cinfo.cid}_find_key_idx")
            self._emit_into(dst, dst_ty, a[0], buf, indent, state_var)
            krow_lit = self._pack_container_row(kinfo, k_leaves, buf, indent, state_var)
            k_tmp = self._tmp("sbk")
            self._line(buf, indent, f"let {k_tmp}: {kinfo.row_type} = {krow_lit}")
            self.immut_vars.add(k_tmp)
            pos_v = self._tmp("sbpos")
            self._line(buf, indent, f"let {pos_v}: usize = {dst}.find_key_idx({k_tmp})")
            uses_val = self._uses_row_tok(body_leaves, "map_val", val_tok)
            if uses_val:
                vleaves = val_leaves(cinfo.ty.val)
                if len(vleaves) == 1:
                    old_val = self._tmp("sbv")
                    raw0 = self._from_embedded(f"{dst}.items[{pos_v}].c{cinfo.key_leaf_count}", vleaves[0])
                    self._line(buf, indent, f"let {old_val} = {raw0}")
                    self.immut_vars.add(old_val)
                    self.rows[("map_val", val_tok)] = (old_val, cinfo.ty.val, False)
                elif len(vleaves) >= 2:
                    comp_i = self.reg.register_compound(cinfo.ty.val)
                    old_val = self._tmp("sbv")
                    cparts = [
                        f"c{j}: {self._from_embedded(f'{dst}.items[{pos_v}].c{cinfo.key_leaf_count + j}', lf)}"
                        for j, lf in enumerate(vleaves)
                    ]
                    self._line(buf, indent, f"let {old_val}: {comp_i.kova_type} = {comp_i.kova_type} {{ {', '.join(cparts)} }}")
                    self.immut_vars.add(old_val)
                    self.rows[("map_val", val_tok)] = (old_val, cinfo.ty.val, False)
            self.scopes.append({})
            new_v_codes = [
                self._pack_leaf_embedded(be, cinfo.leaves[cinfo.key_leaf_count + j], buf, indent, state_var)
                for j, be in enumerate(body_leaves)
            ]
            self.scopes.pop()
            if uses_val and len(val_leaves(cinfo.ty.val)) > 0:
                del self.rows[("map_val", val_tok)]
            parts = [f"c{j}: {k_tmp}.c{j}" for j in range(cinfo.key_leaf_count)]
            for j, code in enumerate(new_v_codes):
                parts.append(f"c{cinfo.key_leaf_count + j}: {code}")
            r_lit = f"{cinfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{cinfo.row_type} {{ unit: 0 }}"
            self._line(buf, indent, f"{dst}.items[{pos_v}] = {r_lit}")
            return

        if op == "map_by":
            s_e, tok, val_leaves_e = a[0], int(a[1]), a[2]
            uses_row = cinfo.key_leaf_count > 0 or self._uses_row_tok(val_leaves_e, "row", tok)
            self._line(buf, indent, f"{dst}.len = 0")
            hdr_pos = len(buf)
            body_ind, n_close, krow_v = self._emit_set_iter_open(s_e, tok, uses_row, buf, indent, state_var)
            hoists = []
            self.loop_hoist_stack.append(hoists)
            self.scopes.append({})
            assert isinstance(s_e.ty, SetT)
            sinfo_mb = self.reg.register_container(s_e.ty)
            try:
                if cinfo.row_bytes >= 64:
                    def _emit_mb_row_direct(mb_ind: int) -> None:
                        widx = self._tmp("widx")
                        self._line(buf, mb_ind, f"let {widx}: usize = {dst}.len")
                        for j in range(cinfo.key_leaf_count):
                            klf = cinfo.leaves[j]
                            if isinstance(klf, ScalarT):
                                self._line(buf, mb_ind, f"{dst}.items[{widx}].c{j} = {krow_v}.c{j}")
                            else:
                                kch = self.reg.register_container(klf)
                                if kch.has_small:
                                    self.helpers.add(f"{kch.cid}_small_copy_live")
                                    self._line(buf, mb_ind, f"({krow_v}.c{j}).copy_live_into(mut {dst}.items[{widx}].c{j})")
                                elif kch.top_bytes >= OUT_PARAM_BYTES:
                                    self.helpers.add(f"{kch.cid}_copy_live")
                                    self._line(buf, mb_ind, f"({krow_v}.c{j}).copy_live_into(mut {dst}.items[{widx}].c{j})")
                                else:
                                    self._line(buf, mb_ind, f"{dst}.items[{widx}].c{j} = {krow_v}.c{j}")
                        for j, ve in enumerate(val_leaves_e):
                            self._emit_row_leaf_into(
                                f"{dst}.items[{widx}].c{cinfo.key_leaf_count + j}",
                                cinfo.leaves[cinfo.key_leaf_count + j],
                                ve,
                                buf,
                                mb_ind,
                                state_var,
                            )
                        self._line(buf, mb_ind, f"{dst}.len += 1")

                    if sinfo_mb.top_cap <= cinfo.top_cap or all(ve.quint_total for ve in val_leaves_e):
                        self._line(buf, body_ind, f'if {dst}.len >= {cinfo.top_cap} {{ panic("{self._cap_msg(cinfo)}") }}')
                        _emit_mb_row_direct(body_ind)
                    else:
                        self._line(buf, body_ind, f"if {dst}.len < {cinfo.top_cap} {{")
                        self.scopes.append({})
                        _emit_mb_row_direct(body_ind + 1)
                        self.scopes.pop()
                        self._line(buf, body_ind, "} else {")
                        self.scopes.append({})
                        for ve in val_leaves_e:
                            self._emit_effect_only(ve, buf, body_ind + 1, state_var)
                        self.scopes.pop()
                        self._line(buf, body_ind + 1, f'panic("{self._cap_msg(cinfo)}")')
                        self._line(buf, body_ind, "}")
                else:
                    v_codes = [
                        self._pack_leaf_embedded(ve, cinfo.leaves[cinfo.key_leaf_count + j], buf, body_ind, state_var)
                        for j, ve in enumerate(val_leaves_e)
                    ]
                    parts = [f"c{j}: {krow_v}.c{j}" for j in range(cinfo.key_leaf_count)]
                    for j, vc in enumerate(v_codes):
                        parts.append(f"c{cinfo.key_leaf_count + j}: {vc}")
                    r_lit = f"{cinfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{cinfo.row_type} {{ unit: 0 }}"
                    rv = self._tmp("mbr")
                    self._line(buf, body_ind, f"let {rv}: {cinfo.row_type} = {r_lit}")
                    self._line(buf, body_ind, f'if {dst}.len >= {cinfo.top_cap} {{ panic("{self._cap_msg(cinfo)}") }}')
                    self._line(buf, body_ind, f"{dst}.items[{dst}.len] = {rv}")
                    self._line(buf, body_ind, f"{dst}.len += 1")
            finally:
                self.scopes.pop()
                self.loop_hoist_stack.pop()
            if uses_row:
                del self.rows[("row", tok)]
            self._emit_closes(buf, indent, n_close)
            self._flush_loop_hoists(hoists, buf, hdr_pos, indent)
            return

        # Fallback: evaluate maybe_small and copy live into dst
        v, is_sm = self._emit_expr_maybe_small(e, buf, indent, state_var)
        self._emit_copy_into_dst(dst, dst_ty, v, is_sm, buf, indent)

    def _emit_compound_into(
        self,
        dst: str,
        slim_ty: ValT,
        all_leaves: tuple[Expr, ...],
        stripped: dict[int, Any],
        kept: tuple[int, ...],
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> None:
        """Write slimmed compound or single leaf directly into mutable `dst` (zero bzero / zero copy)."""
        self.emit_visits += 1
        if self.emit_visits > MAX_EMIT_EXPR_VISITS:
            raise Unsupported(f"emitted expression size exceeds safe bound ({MAX_EMIT_EXPR_VISITS})")
        slim_leaves = val_leaves(slim_ty)
        assert len(slim_leaves) == len(kept) and len(kept) >= 1

        # Whole-compound forwarding when all kept leaves project verbatim in order from ONE uncached base expr!
        k_exprs = tuple(all_leaves[k] for k in kept)
        first = k_exprs[0]
        expected_eff_ty: ExprT = slim_leaves[0] if len(kept) == 1 else CompoundRefT(slim_ty)
        if (
            first.op in ("compound_get", "helper_get", "fold_get")
            and not self._is_cached(first.args[0])
            and self._effective_expr_ty(first.args[0]) == expected_eff_ty
            and all(
                self._is_zero_effect(all_leaves[j])
                or (all_leaves[j].op == first.op and all_leaves[j].args[0] == first.args[0])
                for j in stripped
            )
        ):
            base_e: Expr = first.args[0]
            if base_e.op == "compound_ite":
                ci = self._analyze_compound_ite(base_e)
                if all(
                    e.op == "compound_get" and e.args[0] == base_e and ci.idx_map.get(int(e.args[1])) == ni
                    for ni, e in enumerate(k_exprs)
                ):
                    cond = self._emit_expr(base_e.args[0], buf, indent, state_var)
                    self._line(buf, indent, f"if {cond} != 0 {{")
                    self.scopes.append({})
                    self._emit_compound_into(dst, slim_ty, base_e.args[1], ci.identical, ci.kept, buf, indent + 1, state_var)
                    self.scopes.pop()
                    self._line(buf, indent, "} else {")
                    self.scopes.append({})
                    self._emit_compound_into(dst, slim_ty, base_e.args[2], ci.identical, ci.kept, buf, indent + 1, state_var)
                    self.scopes.pop()
                    self._line(buf, indent, "}")
                    return
            elif base_e.op == "compound_let":
                cl = self._analyze_compound_let(base_e)
                if all(
                    e.op == "compound_get" and e.args[0] == base_e and cl.idx_map.get(int(e.args[1])) == ni
                    for ni, e in enumerate(k_exprs)
                ):
                    lid, lty, rhs_leaves, body_leaves = int(base_e.args[0]), base_e.args[1], base_e.args[2], base_e.args[3]
                    body_free: set[tuple[str, Any]] = set()
                    for j, be in enumerate(body_leaves):
                        if j in cl.identical:
                            body_free |= self._expr_free_leaves_effect(be)
                        else:
                            body_free |= self._expr_free_leaves(be)
                    l_leaves = val_leaves(lty)
                    bound: list[int] = []
                    for li, re_e in enumerate(rhs_leaves):
                        if ("local_leaf", (lid, li)) in body_free:
                            code = self._emit_expr(re_e, buf, indent, state_var)
                            ref = self._bind_stable(code, self.reg.kova_type(l_leaves[li]), "lv", buf, indent, state_var)
                            self.local_arg_leaves[(lid, li)] = ref
                            bound.append(li)
                        else:
                            self._emit_effect_only(re_e, buf, indent, state_var)
                    self.scopes.append({})
                    try:
                        self._emit_compound_into(dst, slim_ty, body_leaves, cl.identical, cl.kept, buf, indent, state_var)
                    finally:
                        self.scopes.pop()
                        for li in bound:
                            del self.local_arg_leaves[(lid, li)]
                    return
            elif base_e.op == "helper_call":
                chid = int(base_e.args[0])
                imap = self.helper_ret_index_map[chid]
                if self._helper_uses_out_param(chid) and all(
                    e.op == "helper_get" and e.args[0] == base_e and imap.get(int(e.args[1])) == ni
                    for ni, e in enumerate(k_exprs)
                ):
                    hg = self._ensure_helper_emitted(chid)
                    if hg is not None and hg > self._cur_arena_max_callee:
                        self._cur_arena_max_callee = hg
                    hdef = self.m.helpers[chid]
                    used_set = self.helper_used_leaves_set[chid]
                    used_order = self.helper_used_leaves[chid]
                    pt_targets = self.helper_passthrough_targets[chid]
                    evaluated: dict[tuple[int, int], str] = {}
                    for pi, a_leaves in enumerate(base_e.args[1]):
                        for li, ae in enumerate(a_leaves):
                            if (pi, li) in used_set:
                                evaluated[(pi, li)] = self._emit_expr(ae, buf, indent, state_var)
                            elif (pi, li) in pt_targets and self._should_precache_pt_arg(ae):
                                ev = self._emit_expr(ae, buf, indent, state_var)
                                assert isinstance(ae.ty, (ScalarT, SetT, ListT, MapT))
                                ev = self._bind_stable(ev, self.reg.kova_type(ae.ty), "hpt", buf, indent, state_var)
                                self.scopes[-1][ae] = ev
                                self._emit_touch(ev, ae.ty, buf, indent)
                            else:
                                self._emit_effect_only(ae, buf, indent, state_var)
                    all_args = ([state_var] if hdef.uses_state else []) + [evaluated[k] for k in used_order]
                    ar_tail = [f"mut __AR_SUB_{hg}__"] if hg is not None else []
                    if not self._args_alias_dst(dst, all_args):
                        self._line(buf, indent, f"{dst}->helper_{chid}({', '.join(all_args + ar_tail)})")
                    else:
                        scr = self._alloc_buf_var(slim_ty, "hscr", buf, indent)
                        self._line(buf, indent, f"{scr}->helper_{chid}({', '.join(all_args + ar_tail)})")
                        self._emit_copy_val_into_dst(dst, slim_ty, scr, buf, indent)
                    return
            elif base_e.op == "fold_eval":
                fid = int(base_e.args[0])
                if self._fold_uses_out_param(fid) and all(
                    e.op == "fold_get" and e.args[0] == base_e and int(e.args[1]) == ni
                    for ni, e in enumerate(k_exprs)
                ):
                    hg = self._ensure_fold_emitted(fid)
                    if hg is not None and hg > self._cur_arena_max_callee:
                        self._cur_arena_max_callee = hg
                    fd = self.m.folds[fid]
                    caps = self._fold_captures(fid)
                    all_args = ([state_var] if fd.uses_state else []) + [self._capture_arg_expr(c) for c in caps]
                    ar_tail = [f"mut __AR_SUB_{hg}__"] if hg is not None else []
                    if not self._args_alias_dst(dst, all_args):
                        self._line(buf, indent, f"{dst}->eval_fold_{fid}({', '.join(all_args + ar_tail)})")
                    else:
                        scr = self._alloc_buf_var(slim_ty, "fscr", buf, indent)
                        self._line(buf, indent, f"{scr}->eval_fold_{fid}({', '.join(all_args + ar_tail)})")
                        self._emit_copy_val_into_dst(dst, slim_ty, scr, buf, indent)
                    return

        kept_bases = {
            all_leaves[k].args[0]
            for k in kept
            if self._projection_reads_base(all_leaves[k])
        }
        ni = 0
        for j, le in enumerate(all_leaves):
            if j in stripped:
                if le.op in ("compound_get", "helper_get", "fold_get") and le.args[0] in kept_bases:
                    self._emit_expr(le.args[0], buf, indent, state_var)
                else:
                    self._emit_effect_only(le, buf, indent, state_var)
            else:
                leaf_dst = dst if len(kept) == 1 else f"{dst}.c{ni}"
                self._emit_into(leaf_dst, slim_leaves[ni], le, buf, indent, state_var)
                ni += 1

    # ---- In-place update helpers for fold accumulators & leaf state transitions ----

    def _is_fold_acc_leaf(self, e: Expr, acc_tok: int, leaf_idx: int = 0) -> bool:
        return e.op == "fold_acc" and int(e.args[0]) == acc_tok and int(e.args[1]) == leaf_idx

    def _can_emit_fold_acc_inplace(self, acc_tok: int, ainfo: ContainerInfo, e: Expr) -> bool:
        if self._is_fold_acc_leaf(e, acc_tok):
            return True
        op = e.op
        a = e.args
        if op == "seq":
            return self._can_emit_fold_acc_inplace(acc_tok, ainfo, a[1])
        if op == "let_val":
            return self._can_emit_fold_acc_inplace(acc_tok, ainfo, a[3])
        if op == "ite":
            return self._can_emit_fold_acc_inplace(acc_tok, ainfo, a[1]) or self._can_emit_fold_acc_inplace(acc_tok, ainfo, a[2])
        if op == "list_append" and self._is_fold_acc_leaf(a[0], acc_tok):
            return True
        if op == "list_concat":
            if self._is_fold_acc_leaf(a[0], acc_tok) and ("fold_acc", acc_tok) not in self._expr_free_leaves(a[1]):
                return True
            if (
                self._is_fold_acc_leaf(a[1], acc_tok)
                and a[0].op == "list_lit"
                and not self._is_cached(a[0])
                and len(a[0].args) <= ainfo.top_cap
            ):
                return True
        if op == "list_replace_at" and self._is_fold_acc_leaf(a[0], acc_tok):
            return True
        if op == "set_union":
            if self._is_fold_acc_leaf(a[0], acc_tok) and ("fold_acc", acc_tok) not in self._expr_free_leaves(a[1]):
                return True
            if self._is_fold_acc_leaf(a[1], acc_tok) and ("fold_acc", acc_tok) not in self._expr_free_leaves(a[0]):
                return True
        if op == "set_exclude" and self._is_fold_acc_leaf(a[0], acc_tok) and ("fold_acc", acc_tok) not in self._expr_free_leaves(a[1]):
            return True
        if op in ("map_put", "map_set", "map_set_by") and self._is_fold_acc_leaf(a[0], acc_tok):
            return True
        if op == "fold_eval":
            inner_fid = int(a[0])
            mci = self._fold_mut_init_cap(inner_fid)
            if mci is not None:
                icaps = self._fold_captures(inner_fid)
                if icaps[mci] == ("fold_acc", acc_tok) and all(
                    c != ("fold_acc", acc_tok) for ci, c in enumerate(icaps) if ci != mci
                ):
                    return True
        return False

    def _emit_fold_acc_inplace(
        self,
        acc_v: str,
        acc_tok: int,
        ainfo: ContainerInfo,
        e: Expr,
        buf: list[str],
        indent: int,
        state_var: str,
    ) -> None:
        if self._is_fold_acc_leaf(e, acc_tok):
            return
        op = e.op
        a = e.args
        if op == "seq":
            self._emit_effect_only(a[0], buf, indent, state_var)
            self._emit_fold_acc_inplace(acc_v, acc_tok, ainfo, a[1], buf, indent, state_var)
            return
        if op == "let_val":
            lid, lty, rhs_leaves, body_e = int(a[0]), a[1], a[2], a[3]
            body_free = self._expr_free_leaves(body_e)
            l_leaves = val_leaves(lty)
            bound: list[int] = []
            for li, re_e in enumerate(rhs_leaves):
                if ("local_leaf", (lid, li)) in body_free:
                    code = self._emit_expr(re_e, buf, indent, state_var)
                    if ("fold_acc", acc_tok) in self._expr_free_leaves(re_e):
                        tv = self._tmp("flv")
                        self._line(buf, indent, f"let {tv}: {self.reg.kova_type(l_leaves[li])} = {code}")
                        self.immut_vars.add(tv)
                        ref = tv
                    else:
                        ref = self._bind_stable(code, self.reg.kova_type(l_leaves[li]), "lv", buf, indent, state_var)
                    self.local_arg_leaves[(lid, li)] = ref
                    bound.append(li)
                else:
                    self._emit_effect_only(re_e, buf, indent, state_var)
            if bound:
                self.scopes.append({})
                try:
                    self._emit_fold_acc_inplace(acc_v, acc_tok, ainfo, body_e, buf, indent, state_var)
                finally:
                    self.scopes.pop()
                    for li in bound:
                        del self.local_arg_leaves[(lid, li)]
            else:
                self._emit_fold_acc_inplace(acc_v, acc_tok, ainfo, body_e, buf, indent, state_var)
            return
        if op == "ite":
            t_noop = self._is_fold_acc_leaf(a[1], acc_tok)
            f_noop = self._is_fold_acc_leaf(a[2], acc_tok)
            if t_noop and f_noop:
                self._emit_effect_only(a[0], buf, indent, state_var)
                return
            cond = self._emit_expr(a[0], buf, indent, state_var)
            if t_noop:
                self._line(buf, indent, f"if {cond} == 0 {{")
                self.scopes.append({})
                self._emit_fold_acc_inplace(acc_v, acc_tok, ainfo, a[2], buf, indent + 1, state_var)
                self.scopes.pop()
                self._line(buf, indent, "}")
                return
            if f_noop:
                self._line(buf, indent, f"if {cond} != 0 {{")
                self.scopes.append({})
                self._emit_fold_acc_inplace(acc_v, acc_tok, ainfo, a[1], buf, indent + 1, state_var)
                self.scopes.pop()
                self._line(buf, indent, "}")
                return
            self._line(buf, indent, f"if {cond} != 0 {{")
            self.scopes.append({})
            self._emit_fold_acc_inplace(acc_v, acc_tok, ainfo, a[1], buf, indent + 1, state_var)
            self.scopes.pop()
            self._line(buf, indent, "} else {")
            self.scopes.append({})
            self._emit_fold_acc_inplace(acc_v, acc_tok, ainfo, a[2], buf, indent + 1, state_var)
            self.scopes.pop()
            self._line(buf, indent, "}")
            return
        if op == "list_append" and self._is_fold_acc_leaf(a[0], acc_tok):
            if ainfo.row_bytes >= 64 and ("fold_acc", acc_tok) not in self._expr_free_leaves(a[1]):
                if all(le.quint_total for le in a[1]):
                    self._line(buf, indent, f'if {acc_v}.len >= {ainfo.top_cap} {{ panic("{self._cap_msg(ainfo)}") }}')
                    widx = self._tmp("widx")
                    self._line(buf, indent, f"let {widx}: usize = {acc_v}.len")
                    self._emit_row_into(ainfo, f"{acc_v}.items[{widx}]", a[1], buf, indent, state_var)
                    self._line(buf, indent, f"{acc_v}.len += 1")
                else:
                    self._line(buf, indent, f"if {acc_v}.len < {ainfo.top_cap} {{")
                    self.scopes.append({})
                    widx = self._tmp("widx")
                    self._line(buf, indent + 1, f"let {widx}: usize = {acc_v}.len")
                    self._emit_row_into(ainfo, f"{acc_v}.items[{widx}]", a[1], buf, indent + 1, state_var)
                    self._line(buf, indent + 1, f"{acc_v}.len += 1")
                    self.scopes.pop()
                    self._line(buf, indent, "} else {")
                    self.scopes.append({})
                    for le in a[1]:
                        self._emit_effect_only(le, buf, indent + 1, state_var)
                    self.scopes.pop()
                    self._line(buf, indent + 1, f'panic("{self._cap_msg(ainfo)}")')
                    self._line(buf, indent, "}")
                return
            r = self._pack_container_row(ainfo, a[1], buf, indent, state_var)
            rv = self._tmp("far")
            self._line(buf, indent, f"let {rv}: {ainfo.row_type} = {r}")
            self.helpers.add(f"{ainfo.cid}_append_mut")
            self._line(buf, indent, f"{acc_v}->append_mut({rv})")
            return
        if op == "list_concat" and self._is_fold_acc_leaf(a[0], acc_tok) and ("fold_acc", acc_tok) not in self._expr_free_leaves(a[1]):
            ov, is_sm = self._emit_expr_maybe_small(a[1], buf, indent, state_var)
            o_ref = self._bind_stable(ov, ainfo.small_type if is_sm else ainfo.kova_type, "fco", buf, indent, state_var)
            qi = self._tmp("fcq")
            self.helpers.add(f"{ainfo.cid}_append_mut")
            self._line(buf, indent, f"for {qi} in 0..<{o_ref}.len {{ {acc_v}->append_mut({o_ref}.items[{qi}]) }}")
            return
        if (
            op == "list_concat"
            and self._is_fold_acc_leaf(a[1], acc_tok)
            and a[0].op == "list_lit"
            and not self._is_cached(a[0])
            and len(a[0].args) <= ainfo.top_cap
        ):
            self.helpers.add(f"{ainfo.cid}_prepend_mut")
            rows: list[str] = []
            for el in a[0].args:
                r = self._pack_container_row(ainfo, el, buf, indent, state_var)
                rv = self._tmp("fpr")
                self._line(buf, indent, f"let {rv}: {ainfo.row_type} = {r}")
                rows.append(rv)
            for rv in reversed(rows):
                self._line(buf, indent, f"{acc_v}->prepend_mut({rv})")
            return
        if op == "list_replace_at" and self._is_fold_acc_leaf(a[0], acc_tok):
            iv = self._int_to_i64_checked(self._emit_expr(a[1], buf, indent, state_var))
            r = self._pack_container_row(ainfo, a[2], buf, indent, state_var)
            iv_t = self._tmp("fai")
            rv = self._tmp("far")
            self._line(buf, indent, f"let {iv_t}: i64 = {iv}")
            self._line(buf, indent, f"let {rv}: {ainfo.row_type} = {r}")
            self.helpers.add(f"{ainfo.cid}_replace_at_mut")
            self._line(buf, indent, f"{acc_v}->replace_at_mut({iv_t}, {rv})")
            return
        if op == "set_union" and (
            (self._is_fold_acc_leaf(a[0], acc_tok) and ("fold_acc", acc_tok) not in self._expr_free_leaves(a[1]))
            or (self._is_fold_acc_leaf(a[1], acc_tok) and ("fold_acc", acc_tok) not in self._expr_free_leaves(a[0]))
        ):
            other_e = a[1] if self._is_fold_acc_leaf(a[0], acc_tok) else a[0]
            self.helpers.add(f"{ainfo.cid}_insert_mut")
            if other_e.op == "set_lit" and not self._is_cached(other_e) and len(other_e.args) <= ainfo.top_cap:
                rows = []
                for el in other_e.args:
                    r = self._pack_container_row(ainfo, el, buf, indent, state_var)
                    rv = self._tmp("fur")
                    self._line(buf, indent, f"let {rv}: {ainfo.row_type} = {r}")
                    rows.append(rv)
                for rv in rows:
                    self._line(buf, indent, f"{acc_v}->insert_mut({rv})")
                return
            ov, is_sm = self._emit_expr_maybe_small(other_e, buf, indent, state_var)
            o_ref = self._bind_stable(ov, ainfo.small_type if is_sm else ainfo.kova_type, "fuo", buf, indent, state_var)
            qi = self._tmp("fuq")
            self._line(buf, indent, f"for {qi} in 0..<{o_ref}.len {{ {acc_v}->insert_mut({o_ref}.items[{qi}]) }}")
            return
        if op == "set_exclude" and self._is_fold_acc_leaf(a[0], acc_tok) and ("fold_acc", acc_tok) not in self._expr_free_leaves(a[1]):
            other_e = a[1]
            if other_e.op == "set_lit" and not self._is_cached(other_e) and len(other_e.args) == 1:
                r = self._pack_container_row(ainfo, other_e.args[0], buf, indent, state_var)
                rv = self._tmp("fer")
                self._line(buf, indent, f"let {rv}: {ainfo.row_type} = {r}")
                self.helpers.add(f"{ainfo.cid}_remove_mut")
                self._line(buf, indent, f"{acc_v}->remove_mut({rv})")
                return
            ov, is_sm = self._emit_expr_maybe_small(other_e, buf, indent, state_var)
            o_ref = self._bind_stable(ov, ainfo.small_type if is_sm else ainfo.kova_type, "feo", buf, indent, state_var)
            self.helpers.add(f"{ainfo.cid}_exclude_small_mut" if is_sm else f"{ainfo.cid}_exclude_mut")
            mname = "exclude_small_mut" if is_sm else "exclude_mut"
            self._line(buf, indent, f"{acc_v}->{mname}({o_ref})")
            return
        if op in ("map_put", "map_set") and self._is_fold_acc_leaf(a[0], acc_tok):
            r = self._pack_container_row(ainfo, a[1] + a[2], buf, indent, state_var)
            rv = self._tmp("fmr")
            self._line(buf, indent, f"let {rv}: {ainfo.row_type} = {r}")
            if op == "map_put":
                self.helpers.add(f"{ainfo.cid}_put_mut")
                self._line(buf, indent, f"{acc_v}->put_row_mut({rv})")
            else:
                self.helpers.add(f"{ainfo.cid}_set_mut")
                self._line(buf, indent, f"{acc_v}->set_row_mut({rv})")
            return
        if op == "map_set_by" and self._is_fold_acc_leaf(a[0], acc_tok):
            k_leaves, val_tok, body_leaves = a[1], int(a[2]), a[3]
            assert isinstance(ainfo.ty, MapT) and ainfo.ty.val is not None and ainfo.key_set_cid is not None
            kinfo = self.reg.by_cid[ainfo.key_set_cid]
            self.helpers.add(f"{ainfo.cid}_find_key_idx")
            krow_lit = self._pack_container_row(kinfo, k_leaves, buf, indent, state_var)
            k_tmp = self._tmp("fsbk")
            self._line(buf, indent, f"let {k_tmp}: {kinfo.row_type} = {krow_lit}")
            self.immut_vars.add(k_tmp)
            pos_v = self._tmp("fpos")
            self._line(buf, indent, f"let {pos_v}: usize = {acc_v}.find_key_idx({k_tmp})")
            uses_val = self._uses_row_tok(body_leaves, "map_val", val_tok)
            if uses_val:
                vleaves = val_leaves(ainfo.ty.val)
                if len(vleaves) == 1:
                    old_val = self._tmp("fsbv")
                    raw0 = self._from_embedded(f"{acc_v}.items[{pos_v}].c{ainfo.key_leaf_count}", vleaves[0])
                    self._line(buf, indent, f"let {old_val} = {raw0}")
                    self.immut_vars.add(old_val)
                    self.rows[("map_val", val_tok)] = (old_val, ainfo.ty.val, False)
                elif len(vleaves) >= 2:
                    cinfo = self.reg.register_compound(ainfo.ty.val)
                    old_val = self._tmp("fsbv")
                    cparts = [
                        f"c{j}: {self._from_embedded(f'{acc_v}.items[{pos_v}].c{ainfo.key_leaf_count + j}', lf)}"
                        for j, lf in enumerate(vleaves)
                    ]
                    self._line(buf, indent, f"let {old_val}: {cinfo.kova_type} = {cinfo.kova_type} {{ {', '.join(cparts)} }}")
                    self.immut_vars.add(old_val)
                    self.rows[("map_val", val_tok)] = (old_val, ainfo.ty.val, False)
            self.scopes.append({})
            new_v_codes = [
                self._pack_leaf_embedded(be, ainfo.leaves[ainfo.key_leaf_count + j], buf, indent, state_var)
                for j, be in enumerate(body_leaves)
            ]
            self.scopes.pop()
            if uses_val and len(val_leaves(ainfo.ty.val)) > 0:
                del self.rows[("map_val", val_tok)]
            parts = [f"c{j}: {k_tmp}.c{j}" for j in range(ainfo.key_leaf_count)]
            for j, code in enumerate(new_v_codes):
                parts.append(f"c{ainfo.key_leaf_count + j}: {code}")
            r_lit = f"{ainfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{ainfo.row_type} {{ unit: 0 }}"
            self._line(buf, indent, f"{acc_v}.items[{pos_v}] = {r_lit}")
            return
        if op == "fold_eval":
            inner_fid = int(a[0])
            mci = self._fold_mut_init_cap(inner_fid)
            if mci is not None:
                icaps = self._fold_captures(inner_fid)
                if icaps[mci] == ("fold_acc", acc_tok) and all(
                    c != ("fold_acc", acc_tok) for ci, c in enumerate(icaps) if ci != mci
                ):
                    hg = self._ensure_fold_mut_emitted(inner_fid)
                    if hg is not None and hg > self._cur_arena_max_callee:
                        self._cur_arena_max_callee = hg
                    inner_fd = self.m.folds[inner_fid]
                    rem_args = (
                        ([state_var] if inner_fd.uses_state else [])
                        + [self._capture_arg_expr(c) for ci, c in enumerate(icaps) if ci != mci]
                        + ([f"mut __AR_SUB_{hg}__"] if hg is not None else [])
                    )
                    self._line(buf, indent, f"{acc_v}->eval_fold_{inner_fid}_mut({', '.join(rem_args)})")
                    return
        # Fallback for an ite branch whose expr is not directly in-place:
        nv = self._emit_expr(e, buf, indent, state_var)
        self._emit_copy_into_dst(acc_v, ainfo.ty, nv, False, buf, indent)

    def _decompose_slot_inplace(self, slot: SlotSpec, rhs: Expr) -> list[tuple[str, Any]] | None:
        """If rhs is a functional self-update chain rooted at slot, return ordered mutation steps."""
        if isinstance(slot.ty, ScalarT):
            return None
        tgt, effs = self._resolve_pure_leaf(rhs, {})
        if tgt == ("slot", slot):
            return [("seq_eff", ef) for ef in effs]
        op = rhs.op
        a = rhs.args
        if op == "seq":
            inner = self._decompose_slot_inplace(slot, a[1])
            return [("seq_eff", a[0])] + inner if inner is not None else None
        if op in ("map_put", "map_set"):
            inner = self._decompose_slot_inplace(slot, a[0])
            return inner + [(op, (a[1], a[2]))] if inner is not None else None
        if op == "map_set_by":
            btgt, beffs = self._resolve_pure_leaf(a[0], {})
            if btgt == ("slot", slot):
                return [("seq_eff", ef) for ef in beffs] + [("map_set_by", (a[1], int(a[2]), a[3]))]
            return None
        if op == "list_append":
            inner = self._decompose_slot_inplace(slot, a[0])
            return inner + [("list_append", a[1])] if inner is not None else None
        if op == "list_concat":
            inner = self._decompose_slot_inplace(slot, a[0])
            return inner + [("list_concat", a[1])] if inner is not None else None
        if op == "list_replace_at":
            inner = self._decompose_slot_inplace(slot, a[0])
            return inner + [("list_replace_at", (a[1], a[2]))] if inner is not None else None
        if op == "set_union":
            inner = self._decompose_slot_inplace(slot, a[0])
            if inner is not None:
                return inner + [("set_union", a[1])]
            inner2 = self._decompose_slot_inplace(slot, a[1])
            if inner2 is not None and (not inner2 or a[0].quint_total):
                return inner2 + [("set_union", a[0])]
            return None
        if op == "set_exclude":
            inner = self._decompose_slot_inplace(slot, a[0])
            return inner + [("set_exclude", a[1])] if inner is not None else None
        return None

    @staticmethod
    def _inplace_payload_total(op_kind: str, payload: Any) -> bool:
        if op_kind == "seq_eff":
            return bool(payload.quint_total)
        if op_kind in ("map_put", "map_set"):
            k_l, v_l = payload
            return all(e.quint_total for e in k_l) and all(e.quint_total for e in v_l)
        if op_kind == "map_set_by":
            k_l, _vt, body_l = payload
            return all(e.quint_total for e in k_l) and all(e.quint_total for e in body_l)
        if op_kind == "list_append":
            return all(e.quint_total for e in payload)
        if op_kind == "list_replace_at":
            idx_e, elem_l = payload
            return bool(idx_e.quint_total) and all(e.quint_total for e in elem_l)
        if op_kind in ("list_concat", "set_union", "set_exclude"):
            return bool(payload.quint_total)
        return False

    # ---- Demand-Driven Bottom-Up Emission of Helpers & Folds (Height-Stratified Arena) ----

    def _ensure_helper_emitted(self, hid: int) -> int | None:
        key = ("h", hid)
        if hid in self.done_helpers:
            return self.fn_arena_h[key]
        if key in self._emitting_hf:
            raise Unsupported(f"recursive helper cycle detected: helper_{hid}")
        self._emitting_hf.add(key)
        snap = self._save_ctx()
        try:
            my_h = self._emit_one_helper_fn(hid, self.helper_fold_lines)
        finally:
            self._restore_ctx(snap)
            self._emitting_hf.discard(key)
        self.fn_arena_h[key] = my_h
        self.done_helpers.add(hid)
        return my_h

    def _ensure_fold_emitted(self, fid: int) -> int | None:
        key = ("f", fid)
        if fid in self.done_folds:
            return self.fn_arena_h[key]
        if key in self._emitting_hf:
            raise Unsupported(f"recursive fold cycle detected: eval_fold_{fid}")
        self._emitting_hf.add(key)
        snap = self._save_ctx()
        try:
            my_h = self._emit_one_fold_fn(fid, in_place_mut=False, buf=self.helper_fold_lines)
        finally:
            self._restore_ctx(snap)
            self._emitting_hf.discard(key)
        self.fn_arena_h[key] = my_h
        self.done_folds.add(fid)
        return my_h

    def _ensure_fold_mut_emitted(self, fid: int) -> int | None:
        key = ("fm", fid)
        if fid in self.done_fold_muts:
            return self.fn_arena_h[key]
        if key in self._emitting_hf:
            raise Unsupported(f"recursive fold cycle detected: eval_fold_{fid}_mut")
        self._emitting_hf.add(key)
        snap = self._save_ctx()
        try:
            my_h = self._emit_one_fold_fn(fid, in_place_mut=True, buf=self.helper_fold_lines)
        finally:
            self._restore_ctx(snap)
            self._emitting_hf.discard(key)
        self.fn_arena_h[key] = my_h
        self.done_fold_muts.add(fid)
        return my_h

    def _finalize_hf_arena(self, fn_body: list[str]) -> tuple[int | None, list[str]]:
        has_locals = bool(self._cur_arena_counts)
        max_c = self._cur_arena_max_callee
        my_h: int | None = (max_c + 1) if has_locals else (max_c if max_c >= 0 else None)
        if my_h is not None:
            if has_locals:
                lvl = self.arena_level_slots.setdefault(my_h, {})
                for kty, cnt in self._cur_arena_counts.items():
                    if cnt > lvl.get(kty, 0):
                        lvl[kty] = cnt
            fn_body = self._resolve_ar_subs(fn_body, my_h)
        return my_h, fn_body

    def _emit_one_fold_fn(self, fid: int, *, in_place_mut: bool, buf: list[str]) -> int | None:
        fd = self.m.folds[fid]
        self._reset_ctx(arena_active=True)
        caps = self._fold_captures(fid)
        mut_ci = self._fold_mut_init_cap(fid) if in_place_mut else None
        uses_out = in_place_mut or self._fold_uses_out_param(fid)

        raw_params: list[tuple[str, str]] = []
        for n, cap in enumerate(caps):
            if n == mut_ci:
                continue
            ckty, cty, is_crow = self._capture_kova_type(cap)
            aname = f"cap_{n}"
            raw_params.append((aname, ckty))
            self.immut_vars.add(aname)
            ckind, ctok = cap
            if ckind == "pick_index":
                self.picks[ctok] = aname
            elif ckind == "helper_param_leaf":
                self.helper_arg_leaves[ctok] = aname
            elif ckind == "fold_acc":
                assert cty is not None
                self.accs[ctok] = (aname, cty)
            elif ckind == "local_leaf":
                self.local_arg_leaves[ctok] = aname
            else:
                assert cty is not None
                self.rows[(ckind, ctok)] = (aname, cty, is_crow)

        acc_kty = self._val_kova_type(fd.acc_type)
        acc_leaves = val_leaves(fd.acc_type)
        fn_body: list[str] = []
        assert isinstance(fd.coll.ty, (SetT, ListT))
        cinfo = self.reg.register_container(fd.coll.ty)

        if fd.op == "set_fold_single":
            xs, xs_sm = self._emit_expr_maybe_small(fd.coll, fn_body, 1, "s")
            xs_v = self._bind_stable(xs, cinfo.small_type if xs_sm else cinfo.kova_type, "fsrc", fn_body, 1, "s")
            if uses_out:
                if len(acc_leaves) == 1:
                    self._emit_into("out", acc_leaves[0], fd.init_leaves[0], fn_body, 1, "s")
                else:
                    self._emit_compound_into("out", fd.acc_type, fd.init_leaves, {}, tuple(range(len(acc_leaves))), fn_body, 1, "s")
                self._line(fn_body, 1, f'if {xs_v}.len > 1 {{ panic("quint-kova: non-singleton Set.fold") }}')
                self._line(fn_body, 1, f"if {xs_v}.len == 1 {{")
                row_kind = "row"
                uses_row = self._uses_row_tok(fd.body_leaves, row_kind, fd.row_tok)
                if uses_row:
                    if cinfo.row_bytes >= 32:
                        rv = f"{xs_v}.items[0]"
                    else:
                        rv = self._tmp("frow")
                        self._line(fn_body, 2, f"let {rv}: {cinfo.row_type} = {xs_v}.items[0]")
                        self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
                self.scopes.append({})
                if len(acc_leaves) == 1:
                    self._emit_into("out", acc_leaves[0], fd.body_leaves[0], fn_body, 2, "s")
                else:
                    self._emit_compound_into("out", fd.acc_type, fd.body_leaves, {}, tuple(range(len(acc_leaves))), fn_body, 2, "s")
                self.scopes.pop()
                if uses_row:
                    del self.rows[(row_kind, fd.row_tok)]
                self._line(fn_body, 1, "}")
            else:
                init_e = self._pack_compound(fd.acc_type, fd.init_leaves, fn_body, 1, "s")
                res_v = self._tmp("fres")
                self._line(fn_body, 1, f"var {res_v}: {acc_kty} = {init_e}")
                self._line(fn_body, 1, f'if {xs_v}.len > 1 {{ panic("quint-kova: non-singleton Set.fold") }}')
                self._line(fn_body, 1, f"if {xs_v}.len == 1 {{")
                row_kind = "row"
                uses_row = self._uses_row_tok(fd.body_leaves, row_kind, fd.row_tok)
                if uses_row:
                    if cinfo.row_bytes >= 32:
                        rv = f"{xs_v}.items[0]"
                    else:
                        rv = self._tmp("frow")
                        self._line(fn_body, 2, f"let {rv}: {cinfo.row_type} = {xs_v}.items[0]")
                        self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
                self.scopes.append({})
                body_e = self._pack_compound(fd.acc_type, fd.body_leaves, fn_body, 2, "s")
                self.scopes.pop()
                if uses_row:
                    del self.rows[(row_kind, fd.row_tok)]
                self._line(fn_body, 2, f"{res_v} = {body_e}")
                self._line(fn_body, 1, "}")
                self._line(fn_body, 1, f"return {res_v}")
        else:
            row_kind = "list_row" if fd.op == "list_foldl" else "row"
            uses_row = self._uses_row_tok((fd.body_leaves, fd.sentinel_checks), row_kind, fd.row_tok)
            uses_acc = ("fold_acc", fd.acc_tok) in self._expr_free_leaves(fd.body_leaves)
            acc_v = "out" if uses_out else self._tmp("facc")

            # Phase A: Evaluate collection operands & capacity checks strictly BEFORE init (exact Quint trap order!).
            fused_mode = "plain"
            fused_data: Any = None
            if fd.op == "list_foldl" and fd.coll.op == "list_range" and not self._is_cached(fd.coll):
                lo = self._emit_expr(fd.coll.args[0], fn_body, 1, "s")
                hi = self._emit_expr(fd.coll.args[1], fn_body, 1, "s")
                lo_v = self._tmp("flo")
                hi_v = self._tmp("fhi")
                if self.is_i128:
                    self.helpers.add("q128_range_len")
                    rc_v = self._tmp("frc")
                    self._line(fn_body, 1, f"let {lo_v}: Qint128 = {lo}")
                    self._line(fn_body, 1, f"let {hi_v}: Qint128 = {hi}")
                    self._line(fn_body, 1, f"let {rc_v}: i64 = {lo_v}.range_len_or_ovf({hi_v}, {cinfo.top_cap}, false)")
                    self._line(fn_body, 1, f'if {rc_v} < 0 {{ panic("{self._cap_msg(cinfo)}") }}')
                    fused_mode = "list_range_128"
                    fused_data = (lo_v, rc_v)
                else:
                    self._line(fn_body, 1, f"let {lo_v}: i64 = {lo}")
                    self._line(fn_body, 1, f"let {hi_v}: i64 = {hi}")
                    self._line(fn_body, 1, f"if {lo_v} < {hi_v} && (u64.wrap({hi_v}) -% u64.wrap({lo_v})) > u64({cinfo.top_cap}) {{")
                    self._line(fn_body, 2, f'panic("{self._cap_msg(cinfo)}")')
                    self._line(fn_body, 1, "}")
                    fused_mode = "list_range"
                    fused_data = (lo_v, hi_v)
            elif fd.op == "list_foldl" and fd.coll.op == "list_slice" and not self._is_cached(fd.coll):
                xs_e, lo_e, hi_e = fd.coll.args[0], fd.coll.args[1], fd.coll.args[2]
                assert isinstance(xs_e.ty, ListT)
                linfo = self.reg.register_container(xs_e.ty)
                xsv, is_sm = self._emit_expr_maybe_small(xs_e, fn_body, 1, "s")
                src_v = self._bind_stable(xsv, linfo.small_type if is_sm else linfo.kova_type, "fslsrc", fn_body, 1, "s")
                lo = self._int_to_i64_checked(self._emit_expr(lo_e, fn_body, 1, "s"))
                hi = self._int_to_i64_checked(self._emit_expr(hi_e, fn_body, 1, "s"))
                lo_v = self._tmp("fslo")
                hi_v = self._tmp("fshi")
                self._line(fn_body, 1, f"let {lo_v}: i64 = {lo}")
                self._line(fn_body, 1, f"let {hi_v}: i64 = {hi}")
                self._line(fn_body, 1, f'if {lo_v} < 0 || {hi_v} < {lo_v} || usize({hi_v}) > {src_v}.len {{ panic("quint-kova: slice out of bounds") }}')
                fused_mode = "list_slice"
                fused_data = (src_v, lo_v, hi_v)
            elif fd.op == "list_foldl" and fd.coll.op == "list_tail" and not self._is_cached(fd.coll):
                xs_e = fd.coll.args[0]
                assert isinstance(xs_e.ty, ListT)
                linfo = self.reg.register_container(xs_e.ty)
                xsv, is_sm = self._emit_expr_maybe_small(xs_e, fn_body, 1, "s")
                src_v = self._bind_stable(xsv, linfo.small_type if is_sm else linfo.kova_type, "ftlsrc", fn_body, 1, "s")
                self._line(fn_body, 1, f'if {src_v}.len == 0 {{ panic("quint-kova: tail on empty list") }}')
                fused_mode = "list_tail"
                fused_data = src_v
            elif fd.op in ("set_fold", "set_fold_sentinel") and not self._is_cached(fd.coll):
                cvals = self._const_scalar_set_vals(fd.coll, cinfo)
                if cvals is not None and len(cvals) >= 1:
                    fused_mode = "set_const"
                    fused_data = cvals
                elif fd.coll.op == "map_keys":
                    m_e = fd.coll.args[0]
                    assert isinstance(m_e.ty, MapT)
                    minfo = self.reg.register_container(m_e.ty)
                    mv, is_sm = self._emit_expr_maybe_small(m_e, fn_body, 1, "s")
                    src_v = self._bind_stable(mv, minfo.small_type if is_sm else minfo.kova_type, "fmsrc", fn_body, 1, "s")
                    if (minfo.inner_cap if is_sm else minfo.top_cap) > cinfo.top_cap:
                        self._line(fn_body, 1, f'if {src_v}.len > {cinfo.top_cap} {{ panic("{self._cap_msg(cinfo)}") }}')
                    fused_mode = "map_keys"
                    fused_data = (src_v, minfo)
                elif fd.coll.op == "list_indices":
                    xs_e = fd.coll.args[0]
                    assert isinstance(xs_e.ty, ListT)
                    linfo = self.reg.register_container(xs_e.ty)
                    xsv, is_sm = self._emit_expr_maybe_small(xs_e, fn_body, 1, "s")
                    src_v = self._bind_stable(xsv, linfo.small_type if is_sm else linfo.kova_type, "fisrc", fn_body, 1, "s")
                    if (linfo.inner_cap if is_sm else linfo.top_cap) > cinfo.top_cap:
                        self._line(fn_body, 1, f'if {src_v}.len > {cinfo.top_cap} {{ panic("{self._cap_msg(cinfo)}") }}')
                    fused_mode = "list_indices"
                    fused_data = src_v
                elif fd.coll.op == "set_range":
                    lo = self._emit_expr(fd.coll.args[0], fn_body, 1, "s")
                    hi = self._emit_expr(fd.coll.args[1], fn_body, 1, "s")
                    lo_v = self._tmp("frlo")
                    hi_v = self._tmp("frhi")
                    if self.is_i128:
                        self.helpers.add("q128_range_len")
                        rc_v = self._tmp("frc")
                        self._line(fn_body, 1, f"let {lo_v}: Qint128 = {lo}")
                        self._line(fn_body, 1, f"let {hi_v}: Qint128 = {hi}")
                        self._line(fn_body, 1, f"let {rc_v}: i64 = {lo_v}.range_len_or_ovf({hi_v}, {cinfo.top_cap}, true)")
                        self._line(fn_body, 1, f'if {rc_v} < 0 {{ panic("{self._cap_msg(cinfo)}") }}')
                        fused_mode = "set_range_128"
                        fused_data = (lo_v, rc_v)
                    else:
                        self._line(fn_body, 1, f"let {lo_v}: i64 = {lo}")
                        self._line(fn_body, 1, f"let {hi_v}: i64 = {hi}")
                        self._line(fn_body, 1, f"if {lo_v} <= {hi_v} && (u64.wrap({hi_v}) -% u64.wrap({lo_v})) >= u64({cinfo.top_cap}) {{")
                        self._line(fn_body, 2, f'panic("{self._cap_msg(cinfo)}")')
                        self._line(fn_body, 1, "}")
                        fused_mode = "set_range"
                        fused_data = (lo_v, hi_v)

            if fused_mode == "plain":
                xs, xs_sm = self._emit_expr_maybe_small(fd.coll, fn_body, 1, "s")
                xs_v = self._bind_stable(xs, cinfo.small_type if xs_sm else cinfo.kova_type, "fsrc", fn_body, 1, "s")
                if fd.op == "set_fold_singleton_acc":
                    self._line(
                        fn_body,
                        1,
                        f'if {xs_v}.len > 1 {{ panic("quint-kova: order-dependent non-singleton Set.fold") }}',
                    )
                fused_data = xs_v

            # Phase B: Initialize accumulator (skip when in_place_mut because `out` already holds init!)
            if not in_place_mut:
                if uses_out:
                    if len(acc_leaves) == 1:
                        self._emit_into("out", acc_leaves[0], fd.init_leaves[0], fn_body, 1, "s")
                    else:
                        self._emit_compound_into("out", fd.acc_type, fd.init_leaves, {}, tuple(range(len(acc_leaves))), fn_body, 1, "s")
                else:
                    init_e = self._pack_compound(fd.acc_type, fd.init_leaves, fn_body, 1, "s")
                    self._line(fn_body, 1, f"var {acc_v}: {acc_kty} = {init_e}")

            # Phase C: Open fused loop & bind row (with loop scratch hoisting!)
            hdr_pos = len(fn_body)
            n_close = 1
            body_ind = 2
            if fused_mode in ("list_range_128", "set_range_128"):
                lo_v, rc_v = fused_data
                idx_v = self._tmp("fi") if uses_row else "_"
                self._line(fn_body, 1, f"for {idx_v} in 0..<usize({rc_v}) {{")
                if uses_row:
                    self.helpers.add("q128_add")
                    self.helpers.add("q128_from_i64")
                    rv = self._tmp("frow")
                    self._line(fn_body, 2, f"let {rv}: {cinfo.row_type} = {cinfo.row_type} {{ c0: {lo_v}.add(q128_from_i64(i64({idx_v}))) }}")
                    self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
            elif fused_mode == "list_range":
                lo_v, hi_v = fused_data
                rcnt_v = self._tmp("frcnt")
                idx_v = self._tmp("fi") if uses_row else "_"
                self._line(fn_body, 1, f"if {lo_v} < {hi_v} {{")
                self._line(fn_body, 2, f"let {rcnt_v}: usize = usize(u64.wrap({hi_v}) -% u64.wrap({lo_v}))")
                self._line(fn_body, 2, f"for {idx_v} in 0..<{rcnt_v} {{")
                n_close = 2
                body_ind = 3
                if uses_row:
                    rv = self._tmp("frow")
                    self._line(fn_body, body_ind, f"let {rv}: {cinfo.row_type} = {cinfo.row_type} {{ c0: {lo_v} + i64({idx_v}) }}")
                    self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
            elif fused_mode == "list_slice":
                src_v, lo_v, hi_v = fused_data
                idx_v = self._tmp("fi") if uses_row else "_"
                self._line(fn_body, 1, f"for {idx_v} in usize({lo_v})..<usize({hi_v}) {{")
                if uses_row:
                    if cinfo.row_bytes >= 32:
                        rv = f"{src_v}.items[{idx_v}]"
                    else:
                        rv = self._tmp("frow")
                        self._line(fn_body, 2, f"let {rv}: {cinfo.row_type} = {src_v}.items[{idx_v}]")
                        self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
            elif fused_mode == "list_tail":
                src_v = fused_data
                idx_v = self._tmp("fi") if uses_row else "_"
                self._line(fn_body, 1, f"for {idx_v} in 1..<{src_v}.len {{")
                if uses_row:
                    if cinfo.row_bytes >= 32:
                        rv = f"{src_v}.items[{idx_v}]"
                    else:
                        rv = self._tmp("frow")
                        self._line(fn_body, 2, f"let {rv}: {cinfo.row_type} = {src_v}.items[{idx_v}]")
                        self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
            elif fused_mode == "set_range":
                lo_v, hi_v = fused_data
                rcnt_v = self._tmp("frcnt")
                idx_v = self._tmp("fi") if uses_row else "_"
                self._line(fn_body, 1, f"if {lo_v} <= {hi_v} {{")
                self._line(fn_body, 2, f"let {rcnt_v}: usize = usize(u64.wrap({hi_v}) -% u64.wrap({lo_v})) + 1")
                self._line(fn_body, 2, f"for {idx_v} in 0..<{rcnt_v} {{")
                n_close = 2
                body_ind = 3
                if uses_row:
                    rv = self._tmp("frow")
                    self._line(fn_body, body_ind, f"let {rv}: {cinfo.row_type} = {cinfo.row_type} {{ c0: {lo_v} + i64({idx_v}) }}")
                    self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
            elif fused_mode == "set_const":
                cvals = fused_data
                idx_v = self._tmp("fi") if uses_row else "_"
                if uses_row:
                    arr_v = self._tmp("fca")
                    et_k = self.reg.kova_type(cinfo.leaves[0])
                    lit_fn = _q128_lit if self._is_q128(cinfo.leaves[0]) else _i64_lit
                    self._line(fn_body, 1, f"let {arr_v}: [{len(cvals)}]{et_k} = [{', '.join(lit_fn(c) for c in cvals)}]")
                    self._line(fn_body, 1, f"for {idx_v} in 0..<usize({len(cvals)}) {{")
                    rv = self._tmp("frow")
                    self._line(fn_body, 2, f"let {rv}: {cinfo.row_type} = {cinfo.row_type} {{ c0: {arr_v}[{idx_v}] }}")
                    self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
                else:
                    self._line(fn_body, 1, f"for _ in 0..<usize({len(cvals)}) {{")
            elif fused_mode == "map_keys":
                src_v, minfo = fused_data
                need_idx = uses_row and minfo.key_leaf_count > 0
                idx_v = self._tmp("fi") if need_idx else "_"
                self._line(fn_body, 1, f"for {idx_v} in 0..<{src_v}.len {{")
                if uses_row:
                    rv = self._tmp("frow")
                    kfields = ", ".join(f"c{j}: {src_v}.items[{idx_v}].c{j}" for j in range(minfo.key_leaf_count)) or "unit: 0"
                    self._line(fn_body, 2, f"let {rv}: {cinfo.row_type} = {cinfo.row_type} {{ {kfields} }}")
                    self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
            elif fused_mode == "list_indices":
                src_v = fused_data
                idx_v = self._tmp("fi") if uses_row else "_"
                self._line(fn_body, 1, f"for {idx_v} in 0..<{src_v}.len {{")
                if uses_row:
                    rv = self._tmp("frow")
                    c0_expr = self._from_i64_to_int(f"i64({idx_v})")
                    self._line(fn_body, 2, f"let {rv}: {cinfo.row_type} = {cinfo.row_type} {{ c0: {c0_expr} }}")
                    self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)
            else:
                xs_v = fused_data
                idx_v = self._tmp("fi") if uses_row else "_"
                self._line(fn_body, 1, f"for {idx_v} in 0..<{xs_v}.len {{")
                if uses_row:
                    if cinfo.row_bytes >= 32:
                        rv = f"{xs_v}.items[{idx_v}]"
                    else:
                        rv = self._tmp("frow")
                        self._line(fn_body, 2, f"let {rv}: {cinfo.row_type} = {xs_v}.items[{idx_v}]")
                        self.immut_vars.add(rv)
                    self.rows[(row_kind, fd.row_tok)] = (rv, fd.elem_type, True)

            if uses_acc:
                self.accs[fd.acc_tok] = (acc_v, fd.acc_type)
            hoists: list[str] = []
            self.loop_hoist_stack.append(hoists)
            self.scopes.append({})
            try:
                for s_guard, s_elem, s_val in fd.sentinel_checks:
                    if s_guard is not None:
                        gv_s = self._emit_expr(s_guard, fn_body, body_ind, "s")
                        self._line(fn_body, body_ind, f"if ({gv_s}) != 0 {{")
                        self.scopes.append({})
                        try:
                            ev_s = self._emit_expr(s_elem, fn_body, body_ind + 1, "s")
                            sv_s = self._emit_expr(s_val, fn_body, body_ind + 1, "s")
                        finally:
                            self.scopes.pop()
                        self._line(
                            fn_body,
                            body_ind + 1,
                            f'if ({ev_s}) == ({sv_s}) {{ panic("quint-kova: sentinel value inside Set.fold") }}',
                        )
                        self._line(fn_body, body_ind, "}")
                    else:
                        ev_s = self._emit_expr(s_elem, fn_body, body_ind, "s")
                        sv_s = self._emit_expr(s_val, fn_body, body_ind, "s")
                        self._line(
                            fn_body,
                            body_ind,
                            f'if ({ev_s}) == ({sv_s}) {{ panic("quint-kova: sentinel value inside Set.fold") }}',
                        )
                did_inplace = False
                if len(acc_leaves) == 1 and not isinstance(acc_leaves[0], ScalarT):
                    ainfo = self.reg.register_container(acc_leaves[0])
                    if self._can_emit_fold_acc_inplace(fd.acc_tok, ainfo, fd.body_leaves[0]):
                        self._emit_fold_acc_inplace(acc_v, fd.acc_tok, ainfo, fd.body_leaves[0], fn_body, body_ind, "s")
                        did_inplace = True
                if not did_inplace:
                    if uses_out and not uses_acc:
                        if len(acc_leaves) == 1:
                            self._emit_into(acc_v, acc_leaves[0], fd.body_leaves[0], fn_body, body_ind, "s")
                        else:
                            self._emit_compound_into(acc_v, fd.acc_type, fd.body_leaves, {}, tuple(range(len(acc_leaves))), fn_body, body_ind, "s")
                    elif uses_out:
                        if len(acc_leaves) == 1:
                            nxt_e = self._pack_compound(fd.acc_type, fd.body_leaves, fn_body, body_ind, "s")
                            self._emit_copy_into_dst(acc_v, acc_leaves[0], nxt_e, False, fn_body, body_ind)
                        else:
                            # Stack-safe leaf-by-leaf commit into `out.c{j}`: avoids allocating
                            # full `Comp` structs on stack and skips unchanged `out.c{j}` fields!
                            staged_updates: list[tuple[int, LeafT, str]] = []
                            for j, (lf, be) in enumerate(zip(acc_leaves, fd.body_leaves)):
                                dst_f = f"{acc_v}.c{j}"
                                ptgt, peffs = self._resolve_pure_leaf(be, {})
                                if ptgt == ("fold_acc", fd.acc_tok, j) and not peffs:
                                    continue
                                val_j = self._emit_expr(be, fn_body, body_ind, "s")
                                if val_j == dst_f:
                                    continue
                                if isinstance(lf, ScalarT):
                                    sv = self._tmp("fsv")
                                    self._line(fn_body, body_ind, f"let {sv}: {self.reg.kova_type(lf)} = {val_j}")
                                    staged_updates.append((j, lf, sv))
                                elif val_j.startswith(f"{acc_v}."):
                                    # Aliases another field of `out` (e.g. swap) -> snapshot into arena buffer.
                                    snap_v = self._alloc_buf_var(lf, "fsnp", fn_body, body_ind)
                                    self._emit_copy_into_dst(snap_v, lf, val_j, False, fn_body, body_ind)
                                    staged_updates.append((j, lf, snap_v))
                                else:
                                    staged_updates.append((j, lf, val_j))
                            for j, lf, ref_j in staged_updates:
                                self._emit_copy_into_dst(f"{acc_v}.c{j}", lf, ref_j, False, fn_body, body_ind)
                    else:
                        nxt_e = self._pack_compound(fd.acc_type, fd.body_leaves, fn_body, body_ind, "s")
                        self._line(fn_body, body_ind, f"{acc_v} = {nxt_e}")
            finally:
                self.scopes.pop()
                self.loop_hoist_stack.pop()
            if uses_row:
                del self.rows[(row_kind, fd.row_tok)]
            if uses_acc:
                del self.accs[fd.acc_tok]
            self._emit_closes(fn_body, 1, n_close)
            self._flush_loop_hoists(hoists, fn_body, hdr_pos, 1)
            if not uses_out:
                self._line(fn_body, 1, f"return {acc_v}")

        if in_place_mut:
            # Defense-in-depth: ensure Kova sees `out: mut T` mutated even if branches reduced to no-ops.
            if not re.search(
                r"out->|\bmut out\b|out\.len\s*=(?!=)|out\.items\[[^\]]+\][^=\n]*=(?!=)",
                "\n".join(fn_body),
            ):
                self._line(fn_body, 1, "out.len = out.len")
        my_h, fn_body = self._finalize_hf_arena(fn_body)
        body_code = re.sub(r'"[^"]*"', '""', "\n".join(fn_body))
        params: list[str] = []
        if uses_out and fd.uses_state:
            s_name = "s" if re.search(r"\bs\b", body_code) else "_"
            params.append(f"{s_name}: State")
        for aname, ckty in raw_params:
            if re.search(rf"\b{re.escape(aname)}\b", body_code):
                params.append(f"{aname}: {ckty}")
            else:
                params.append(f"_: {ckty}")
        ar_as_recv = (not uses_out) and (not fd.uses_state) and (not raw_params) and (my_h is not None)
        if my_h is not None and not ar_as_recv:
            params.append(f"ar: mut Arena{my_h}")
        fname = f"eval_fold_{fid}_mut" if in_place_mut else f"eval_fold_{fid}"
        if uses_out:
            self._line(buf, 0, f"fn (out: mut {acc_kty})->{fname}({', '.join(params)}) {{")
        elif fd.uses_state:
            s_name = "s" if re.search(r"\bs\b", body_code) else "_"
            self._line(buf, 0, f"fn ({s_name}: State).{fname}({', '.join(params)}) {acc_kty} {{")
        elif raw_params and raw_params[0][1] != "i64":
            self._line(buf, 0, f"fn ({params[0]}).{fname}({', '.join(params[1:])}) {acc_kty} {{")
        elif ar_as_recv:
            assert my_h is not None
            self._line(buf, 0, f"fn (ar: mut Arena{my_h})->{fname}() {acc_kty} {{")
        else:
            self._line(buf, 0, f"fn {fname}({', '.join(params)}) {acc_kty} {{")
        buf.extend(fn_body)
        self._line(buf, 0, "}")
        return my_h

    def _emit_one_helper_fn(self, hid: int, buf: list[str]) -> int | None:
        hdef = self.m.helpers[hid]
        self._reset_ctx(arena_active=True)
        used_order = self.helper_used_leaves[hid]
        raw_params: list[tuple[str, str]] = []
        for pi, li in used_order:
            lf = val_leaves(hdef.param_types[pi])[li]
            kty = self.reg.kova_type(lf)
            pname = f"p{pi}_{li}"
            raw_params.append((pname, kty))
            self.helper_arg_leaves[(hid, pi, li)] = pname
            self.immut_vars.add(pname)

        fn_body: list[str] = []
        orig_leaves = val_leaves(hdef.ret_type)
        slim_ty = self.helper_ret_slim_ty[hid]
        uses_out = self._helper_uses_out_param(hid)
        if uses_out:
            assert slim_ty is not None
            if len(orig_leaves) == 1:
                self._emit_into("out", orig_leaves[0], hdef.body_leaves[0], fn_body, 1, "s")
            else:
                self._emit_compound_into(
                    "out",
                    slim_ty,
                    hdef.body_leaves,
                    self.helper_passthrough[hid],
                    self.helper_kept_ret[hid],
                    fn_body,
                    1,
                    "s",
                )
        elif len(orig_leaves) == 0:
            if hdef.body_leaves:
                self._emit_effect_only(hdef.body_leaves[0], fn_body, 1, "s")
        elif len(orig_leaves) == 1:
            ret_expr = self._emit_expr(hdef.body_leaves[0], fn_body, 1, "s")
            self._line(fn_body, 1, f"return {ret_expr}")
        else:
            ret_expr = self._emit_slim_leaves_pack(
                slim_ty,
                hdef.body_leaves,
                self.helper_passthrough[hid],
                self.helper_kept_ret[hid],
                fn_body,
                1,
                "s",
            )
            if slim_ty is not None:
                self._line(fn_body, 1, f"return {ret_expr}")

        my_h, fn_body = self._finalize_hf_arena(fn_body)
        body_code = re.sub(r'"[^"]*"', '""', "\n".join(fn_body))
        params: list[str] = []
        if uses_out and hdef.uses_state:
            s_name = "s" if re.search(r"\bs\b", body_code) else "_"
            params.append(f"{s_name}: State")
        for pname, kty in raw_params:
            if re.search(rf"\b{re.escape(pname)}\b", body_code):
                params.append(f"{pname}: {kty}")
            else:
                params.append(f"_: {kty}")
        ar_as_recv = (not uses_out) and (not hdef.uses_state) and (not raw_params) and (my_h is not None)
        if my_h is not None and not ar_as_recv:
            params.append(f"ar: mut Arena{my_h}")
        if uses_out:
            assert slim_ty is not None
            ret_kty = self._val_kova_type(slim_ty)
            self._line(buf, 0, f"fn (out: mut {ret_kty})->helper_{hid}({', '.join(params)}) {{")
        else:
            ret_suffix = f" {self._val_kova_type(slim_ty)}" if slim_ty is not None else ""
            first_is_struct = bool(raw_params) and raw_params[0][1] != "i64"
            if hdef.uses_state:
                s_name = "s" if re.search(r"\bs\b", body_code) else "_"
                self._line(buf, 0, f"fn ({s_name}: State).helper_{hid}({', '.join(params)}){ret_suffix} {{")
            elif first_is_struct:
                self._line(buf, 0, f"fn ({params[0]}).helper_{hid}({', '.join(params[1:])}){ret_suffix} {{")
            elif ar_as_recv:
                assert my_h is not None
                self._line(buf, 0, f"fn (ar: mut Arena{my_h})->helper_{hid}(){ret_suffix} {{")
            else:
                self._line(buf, 0, f"fn helper_{hid}({', '.join(params)}){ret_suffix} {{")
        buf.extend(fn_body)
        self._line(buf, 0, "}")
        return my_h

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
        for slot, rhs in plan.assigns:
            tgt, _ = self._resolve_pure_leaf(rhs, {})
            if tgt != ("slot", slot):
                return True
        return False

    def _is_zero_literal(self, rhs: Expr) -> bool:
        if rhs.op == "const" and int(rhs.args[0]) == 0:
            return True
        return rhs.op in ("set_empty", "list_empty", "map_empty")

    def _emit_leaf_plan_fn(
        self,
        fn_name: str,
        plan: Plan,
        n_picks: int,
        uses_picks: bool,
        is_init: bool,
        buf: list[str],
    ) -> None:
        self._reset_ctx(arena_active=True)
        if n_picks > 0 and uses_picks:
            self.picks = {j: f"picks[{j}]" for j in range(n_picks)}
            p_sig = f"picks: [{n_picks}]i64"
        elif n_picks > 0:
            p_sig = f"_: [{n_picks}]i64"
        else:
            p_sig = ""
        changed: list[tuple[SlotSpec, Expr]] = []
        ordered_assigns: list[tuple[SlotSpec, Expr | None, tuple[Expr, ...]]] = []
        for slot, rhs in plan.assigns:
            if not is_init:
                tgt, id_effs = self._resolve_pure_leaf(rhs, {})
                if tgt == ("slot", slot):
                    if id_effs:
                        ordered_assigns.append((slot, None, id_effs))
                    continue
            changed.append((slot, rhs))
            ordered_assigns.append((slot, rhs, ()))
        mutates = is_init or bool(changed)
        fn_body: list[str] = []

        # Phase 1: Guards & asserts evaluated strictly against original `s` before ANY mutation!
        for kind, ce in plan.steps:
            v = self._emit_expr(ce, fn_body, 1, "s")
            if kind == "guard":
                self._line(fn_body, 1, f"if {v} == 0 {{ return false }}")
            else:
                msg = "quint-kova: init assertion failed" if is_init else "quint-kova: assertion failed"
                self._line(fn_body, 1, f'if {v} == 0 {{ panic("{msg}") }}')

        if is_init:
            # Caller ALWAYS provides a freshly zeroed `s`; skip literal zeros and write slots directly!
            non_zero = [(slot, rhs) for slot, rhs in changed if not self._is_zero_literal(rhs)]
            any_reads_slot = any(rhs.has_slot for _, rhs in non_zero)
            if not any_reads_slot:
                for slot, rhs in non_zero:
                    if not isinstance(slot.ty, ScalarT) and self.reg.leaf_bytes(slot.ty) >= OUT_PARAM_BYTES:
                        self._emit_into(f"s.s{slot.index}", slot.ty, rhs, fn_body, 1, "s")
                    else:
                        val = self._emit_expr(rhs, fn_body, 1, "s")
                        self._line(fn_body, 1, f"s.s{slot.index} = {val}")
            else:
                staged: list[tuple[SlotSpec, str]] = []
                for slot, rhs in non_zero:
                    val = self._emit_expr(rhs, fn_body, 1, "s")
                    tv = self._tmp("ini")
                    kty = self.reg.kova_type(slot.ty)
                    self._line(fn_body, 1, f"let {tv}: {kty} = {val}")
                    staged.append((slot, tv))
                for slot, tv in staged:
                    if not isinstance(slot.ty, ScalarT):
                        cinfo = self.reg.register_container(slot.ty)
                        if cinfo.top_bytes >= LARGE_BYTES:
                            self.helpers.add(f"{cinfo.cid}_copy_live")
                            self._line(fn_body, 1, f"{tv}.copy_live_into(mut s.s{slot.index})")
                            continue
                    self._line(fn_body, 1, f"s.s{slot.index} = {tv}")
            if not non_zero:
                # Touch s.s0 to avoid unused `s: mut State` warning when init leaves every slot at zero.
                slot0 = self.m.slots[0]
                if isinstance(slot0.ty, ScalarT):
                    self._line(fn_body, 1, f"s.s0 = {_q128_lit(0) if self._is_q128(slot0.ty) else '0'}")
                else:
                    self._line(fn_body, 1, "s.s0.len = 0")
        elif changed:
            # Phase 2: Evaluate ALL changed-slot RHSs & in-place operands against original `s`!
            # Phase 3: Commit ONLY changed slots directly into `s` (zero full-State copy, exact swap & trap order!).
            changed_indices = {slot.index for slot, _ in changed}
            commit_lines: list[str] = []
            phase3_trapping_ops = frozenset({"map_put", "map_set", "list_append", "list_concat", "list_replace_at", "set_union"})
            has_deferred_trap = False

            def _safe_commit_ref(code: str, kty: str, prefix: str) -> str:
                # If `code` reads any slot that will be mutated in Phase 3, snapshot it in Phase 2!
                if code.startswith("s.s"):
                    rest = code[3:]
                    num_s = rest.split(".", 1)[0].split("[", 1)[0]
                    if num_s.isdigit() and int(num_s) in changed_indices:
                        tv = self._tmp(prefix)
                        self._line(fn_body, 1, f"let {tv}: {kty} = {code}")
                        self.immut_vars.add(tv)
                        return tv
                return self._bind_stable(code, kty, prefix, fn_body, 1, "s")

            def _invalidate_slot_cse(mut_slot: SlotSpec) -> None:
                for sc in self.scopes:
                    stale = [ek for ek in sc if self._expr_reads_slot(ek, mut_slot)]
                    for ek in stale:
                        del sc[ek]

            for pos, (slot, rhs, id_effs) in enumerate(ordered_assigns):
                if rhs is None:
                    for ef in id_effs:
                        self._emit_effect_only(ef, fn_body, 1, "s")
                    continue
                s_field = f"s.s{slot.index}"
                rest = ordered_assigns[pos + 1 :]
                rest_reads_slot = any(
                    self._expr_reads_slot(r_rhs if r_rhs is not None else r_efs, slot)
                    for _, r_rhs, r_efs in rest
                )
                rest_all_total = all(
                    (r_rhs.quint_total if r_rhs is not None else all(ef.quint_total for ef in r_efs))
                    for _, r_rhs, r_efs in rest
                )
                ops = self._decompose_slot_inplace(slot, rhs)
                can_immediate = False
                if ops is not None:
                    can_immediate = (
                        not has_deferred_trap
                        and not rest_reads_slot
                        and all(not self._expr_reads_slot(ops[j][1], slot) for j in range(1, len(ops)))
                    )
                    if not can_immediate:
                        # Deferring a trapping Phase 3 op is only sound if no later step/slot can trap first.
                        defer_ok = True
                        for oi, (ok, _) in enumerate(ops):
                            if ok in phase3_trapping_ops:
                                if not rest_all_total:
                                    defer_ok = False
                                    break
                                for oj in range(oi + 1, len(ops)):
                                    if ops[oj][0] == "map_set_by" or not self._inplace_payload_total(ops[oj][0], ops[oj][1]):
                                        defer_ok = False
                                        break
                                if not defer_ok:
                                    break
                        if not defer_ok:
                            ops = None

                if ops is not None:
                    assert not isinstance(slot.ty, ScalarT)
                    cinfo = self.reg.register_container(slot.ty)

                    def _emit_mut_line(line_str: str) -> None:
                        if can_immediate:
                            self._line(fn_body, 1, line_str)
                        else:
                            commit_lines.append(line_str)

                    if not can_immediate and any(ok in phase3_trapping_ops for ok, _ in ops):
                        has_deferred_trap = True
                    for op_kind, payload in ops:
                        if op_kind == "seq_eff":
                            self._emit_effect_only(payload, fn_body, 1, "s")
                        elif op_kind in ("map_put", "map_set"):
                            k_l, v_l = payload
                            r = self._pack_container_row(cinfo, k_l + v_l, fn_body, 1, "s")
                            rv = self._tmp("cr")
                            self._line(fn_body, 1, f"let {rv}: {cinfo.row_type} = {r}")
                            self.immut_vars.add(rv)
                            if op_kind == "map_put":
                                self.helpers.add(f"{cinfo.cid}_put_mut")
                                _emit_mut_line(f"{s_field}->put_row_mut({rv})")
                            else:
                                self.helpers.add(f"{cinfo.cid}_set_mut")
                                _emit_mut_line(f"{s_field}->set_row_mut({rv})")
                        elif op_kind == "map_set_by":
                            k_l, val_tok, body_l = payload
                            assert isinstance(cinfo.ty, MapT) and cinfo.ty.val is not None and cinfo.key_set_cid is not None
                            kinfo = self.reg.by_cid[cinfo.key_set_cid]
                            self.helpers.add(f"{cinfo.cid}_find_key_idx")
                            krow_lit = self._pack_container_row(kinfo, k_l, fn_body, 1, "s")
                            k_tmp = self._tmp("csbk")
                            self._line(fn_body, 1, f"let {k_tmp}: {kinfo.row_type} = {krow_lit}")
                            self.immut_vars.add(k_tmp)
                            pos_v = self._tmp("cpos")
                            self._line(fn_body, 1, f"let {pos_v}: usize = {s_field}.find_key_idx({k_tmp})")
                            uses_val = self._uses_row_tok(body_l, "map_val", val_tok)
                            if uses_val:
                                vleaves = val_leaves(cinfo.ty.val)
                                if len(vleaves) == 1:
                                    old_val = self._tmp("csbv")
                                    raw0 = self._from_embedded(f"{s_field}.items[{pos_v}].c{cinfo.key_leaf_count}", vleaves[0])
                                    self._line(fn_body, 1, f"let {old_val} = {raw0}")
                                    self.immut_vars.add(old_val)
                                    self.rows[("map_val", val_tok)] = (old_val, cinfo.ty.val, False)
                                elif len(vleaves) >= 2:
                                    comp_i = self.reg.register_compound(cinfo.ty.val)
                                    old_val = self._tmp("csbv")
                                    cparts = [
                                        f"c{j}: {self._from_embedded(f'{s_field}.items[{pos_v}].c{cinfo.key_leaf_count + j}', lf)}"
                                        for j, lf in enumerate(vleaves)
                                    ]
                                    self._line(fn_body, 1, f"let {old_val}: {comp_i.kova_type} = {comp_i.kova_type} {{ {', '.join(cparts)} }}")
                                    self.immut_vars.add(old_val)
                                    self.rows[("map_val", val_tok)] = (old_val, cinfo.ty.val, False)
                            self.scopes.append({})
                            new_v_codes = [
                                self._pack_leaf_embedded(be, cinfo.leaves[cinfo.key_leaf_count + j], fn_body, 1, "s")
                                for j, be in enumerate(body_l)
                            ]
                            self.scopes.pop()
                            if uses_val and len(val_leaves(cinfo.ty.val)) > 0:
                                del self.rows[("map_val", val_tok)]
                            parts = [f"c{j}: {k_tmp}.c{j}" for j in range(cinfo.key_leaf_count)]
                            for j, code in enumerate(new_v_codes):
                                parts.append(f"c{cinfo.key_leaf_count + j}: {code}")
                            r_lit = f"{cinfo.row_type} {{ {', '.join(parts)} }}" if parts else f"{cinfo.row_type} {{ unit: 0 }}"
                            rv = self._tmp("csbr")
                            self._line(fn_body, 1, f"let {rv}: {cinfo.row_type} = {r_lit}")
                            self.immut_vars.add(rv)
                            _emit_mut_line(f"{s_field}.items[{pos_v}] = {rv}")
                        elif op_kind == "list_append":
                            r = self._pack_container_row(cinfo, payload, fn_body, 1, "s")
                            rv = self._tmp("car")
                            self._line(fn_body, 1, f"let {rv}: {cinfo.row_type} = {r}")
                            self.immut_vars.add(rv)
                            self.helpers.add(f"{cinfo.cid}_append_mut")
                            _emit_mut_line(f"{s_field}->append_mut({rv})")
                        elif op_kind == "list_replace_at":
                            idx_e, elem_l = payload
                            iv = self._int_to_i64_checked(self._emit_expr(idx_e, fn_body, 1, "s"))
                            r = self._pack_container_row(cinfo, elem_l, fn_body, 1, "s")
                            iv_t = self._tmp("cri")
                            rv = self._tmp("crr")
                            self._line(fn_body, 1, f"let {iv_t}: i64 = {iv}")
                            self._line(fn_body, 1, f"let {rv}: {cinfo.row_type} = {r}")
                            self.helpers.add(f"{cinfo.cid}_replace_at_mut")
                            _emit_mut_line(f"{s_field}->replace_at_mut({iv_t}, {rv})")
                        elif op_kind == "list_concat":
                            ov, is_sm = self._emit_expr_maybe_small(payload, fn_body, 1, "s")
                            o_ref = _safe_commit_ref(ov, cinfo.small_type if is_sm else cinfo.kova_type, "cco")
                            qi = self._tmp("ccq")
                            self.helpers.add(f"{cinfo.cid}_append_mut")
                            _emit_mut_line(f"for {qi} in 0..<{o_ref}.len {{ {s_field}->append_mut({o_ref}.items[{qi}]) }}")
                        elif op_kind == "set_union":
                            other_e = payload
                            self.helpers.add(f"{cinfo.cid}_insert_mut")
                            if other_e.op == "set_lit" and not self._is_cached(other_e) and len(other_e.args) <= cinfo.top_cap:
                                u_rows: list[str] = []
                                for el in other_e.args:
                                    r = self._pack_container_row(cinfo, el, fn_body, 1, "s")
                                    rv = self._tmp("cur")
                                    self._line(fn_body, 1, f"let {rv}: {cinfo.row_type} = {r}")
                                    self.immut_vars.add(rv)
                                    u_rows.append(rv)
                                for rv in u_rows:
                                    _emit_mut_line(f"{s_field}->insert_mut({rv})")
                            else:
                                ov, is_sm = self._emit_expr_maybe_small(other_e, fn_body, 1, "s")
                                o_ref = _safe_commit_ref(ov, cinfo.small_type if is_sm else cinfo.kova_type, "cuo")
                                qi = self._tmp("cuq")
                                _emit_mut_line(f"for {qi} in 0..<{o_ref}.len {{ {s_field}->insert_mut({o_ref}.items[{qi}]) }}")
                        elif op_kind == "set_exclude":
                            other_e = payload
                            if other_e.op == "set_lit" and not self._is_cached(other_e) and len(other_e.args) == 1:
                                r = self._pack_container_row(cinfo, other_e.args[0], fn_body, 1, "s")
                                rv = self._tmp("cer")
                                self._line(fn_body, 1, f"let {rv}: {cinfo.row_type} = {r}")
                                self.immut_vars.add(rv)
                                self.helpers.add(f"{cinfo.cid}_remove_mut")
                                _emit_mut_line(f"{s_field}->remove_mut({rv})")
                            else:
                                ov, is_sm = self._emit_expr_maybe_small(other_e, fn_body, 1, "s")
                                o_ref = _safe_commit_ref(ov, cinfo.small_type if is_sm else cinfo.kova_type, "ceo")
                                self.helpers.add(f"{cinfo.cid}_exclude_small_mut" if is_sm else f"{cinfo.cid}_exclude_mut")
                                mname = "exclude_small_mut" if is_sm else "exclude_mut"
                                _emit_mut_line(f"{s_field}->{mname}({o_ref})")
                    if can_immediate:
                        _invalidate_slot_cse(slot)
                else:
                    if not isinstance(slot.ty, ScalarT) and rhs.op in ("set_empty", "list_empty", "map_empty"):
                        commit_lines.append(f"{s_field}.len = 0")
                        continue
                    if (
                        not has_deferred_trap
                        and not rest_reads_slot
                        and not isinstance(slot.ty, ScalarT)
                        and self.reg.leaf_bytes(slot.ty) >= OUT_PARAM_BYTES
                        and not self._expr_reads_slot(rhs, slot)
                    ):
                        self._emit_into(s_field, slot.ty, rhs, fn_body, 1, "s")
                        _invalidate_slot_cse(slot)
                        continue
                    val = self._emit_expr(rhs, fn_body, 1, "s")
                    kty = self.reg.kova_type(slot.ty)
                    if isinstance(slot.ty, ScalarT):
                        if len(changed) == 1 and not rest:
                            commit_lines.append(f"{s_field} = {val}")
                        else:
                            tv = self._tmp("ns")
                            self._line(fn_body, 1, f"let {tv}: {kty} = {val}")
                            commit_lines.append(f"{s_field} = {tv}")
                    else:
                        cinfo = self.reg.register_container(slot.ty)
                        v_ref = _safe_commit_ref(val, kty, "nc")
                        if cinfo.top_bytes >= OUT_PARAM_BYTES:
                            self.helpers.add(f"{cinfo.cid}_copy_live")
                            commit_lines.append(f"{v_ref}.copy_live_into(mut {s_field})")
                        else:
                            commit_lines.append(f"{s_field} = {v_ref}")

            for cl in commit_lines:
                self._line(fn_body, 1, cl)
        else:
            for _, _, id_effs in ordered_assigns:
                for ef in id_effs:
                    self._emit_effect_only(ef, fn_body, 1, "s")

        self._line(fn_body, 1, "return true")
        uses_ar = self._finalize_root_fn_arena(fn_body)
        ar_p = self._ar_param_tok(bool(p_sig), uses_ar)
        if mutates:
            self._line(buf, 0, f"fn (s: mut State)->{fn_name}({p_sig}{ar_p}) bool {{")
        else:
            body_code = re.sub(r'"[^"]*"', '""', "\n".join(fn_body))
            recv = "s" if re.search(r"\bs\b", body_code) else "_"
            self._line(buf, 0, f"fn ({recv}: State).{fn_name}({p_sig}{ar_p}) bool {{")
        buf.extend(fn_body)
        self._line(buf, 0, "}")

    def _emit_domain_card(self, dom: Domain, buf: list[str], indent: int, state_var: str) -> tuple[str, str | None, str | None]:
        """Emit cardinality expression; for setOfMaps also returns (xs_var, ys_var)."""
        if dom.kind == "set":
            assert isinstance(dom.xs.ty, SetT)
            sinfo = self.reg.register_container(dom.xs.ty)
            cvals = self._const_scalar_set_vals(dom.xs, sinfo)
            if cvals is not None:
                return _i64_lit(len(cvals)), None, None
            if dom.xs.op == "map_keys" and not self._is_cached(dom.xs):
                m_e = dom.xs.args[0]
                assert isinstance(m_e.ty, MapT)
                minfo = self.reg.register_container(m_e.ty)
                mv, is_sm = self._emit_expr_maybe_small(m_e, buf, indent, state_var)
                m_ref = self._bind_stable(mv, minfo.small_type if is_sm else minfo.kova_type, "dmk", buf, indent, state_var)
                if (minfo.inner_cap if is_sm else minfo.top_cap) > sinfo.top_cap:
                    self._line(buf, indent, f'if {m_ref}.len > {sinfo.top_cap} {{ panic("{self._cap_msg(sinfo)}") }}')
                return f"i64(({m_ref}).len)", None, None
            if dom.xs.op == "list_indices" and not self._is_cached(dom.xs):
                xs_e = dom.xs.args[0]
                assert isinstance(xs_e.ty, ListT)
                linfo = self.reg.register_container(xs_e.ty)
                xsv, is_sm = self._emit_expr_maybe_small(xs_e, buf, indent, state_var)
                x_ref = self._bind_stable(xsv, linfo.small_type if is_sm else linfo.kova_type, "dli", buf, indent, state_var)
                if (linfo.inner_cap if is_sm else linfo.top_cap) > sinfo.top_cap:
                    self._line(buf, indent, f'if {x_ref}.len > {sinfo.top_cap} {{ panic("{self._cap_msg(sinfo)}") }}')
                return f"i64(({x_ref}).len)", None, None
            if dom.xs.op == "set_range" and not self._is_cached(dom.xs):
                lo = self._emit_expr(dom.xs.args[0], buf, indent, state_var)
                hi = self._emit_expr(dom.xs.args[1], buf, indent, state_var)
                lo_v = self._tmp("drl")
                hi_v = self._tmp("drh")
                cv = self._tmp("drc")
                if self.is_i128:
                    self.helpers.add("q128_range_len")
                    self._line(buf, indent, f"let {lo_v}: Qint128 = {lo}")
                    self._line(buf, indent, f"let {hi_v}: Qint128 = {hi}")
                    self._line(buf, indent, f"let {cv}: i64 = {lo_v}.range_len_or_ovf({hi_v}, {sinfo.top_cap}, true)")
                    self._line(buf, indent, f'if {cv} < 0 {{ panic("{self._cap_msg(sinfo)}") }}')
                    return cv, None, None
                self._line(buf, indent, f"let {lo_v}: i64 = {lo}")
                self._line(buf, indent, f"let {hi_v}: i64 = {hi}")
                self._line(buf, indent, f"var {cv}: i64 = 0")
                self._line(buf, indent, f"if {lo_v} <= {hi_v} {{")
                self._line(buf, indent + 1, f'if (u64.wrap({hi_v}) -% u64.wrap({lo_v})) >= u64({sinfo.top_cap}) {{ panic("{self._cap_msg(sinfo)}") }}')
                self._line(buf, indent + 1, f"{cv} = i64(u64.wrap({hi_v}) -% u64.wrap({lo_v})) + 1")
                self._line(buf, indent, "}")
                return cv, None, None
            xs_v, _ = self._emit_expr_maybe_small(dom.xs, buf, indent, state_var)
            return f"i64(({xs_v}).len)", None, None
        if dom.kind == "powerset":
            assert isinstance(dom.xs.ty, SetT)
            info = self.reg.register_container(dom.xs.ty)
            xs, is_sm = self._emit_expr_maybe_small(dom.xs, buf, indent, state_var)
            xs_v = self._bind_stable(xs, info.small_type if is_sm else info.kova_type, "dpx", buf, indent, state_var)
            card_v = self._tmp("dpc")
            self._line(buf, indent, f'if {xs_v}.len > 30 {{ panic("quint-kova: powerset dimension too large") }}')
            self._line(buf, indent, f"let {card_v}: i64 = i64(u64(1) << u64({xs_v}.len)) - {dom.offset}")
            return card_v, None, None
        assert dom.kind == "setOfMaps" and dom.ys is not None
        assert isinstance(dom.xs.ty, SetT) and isinstance(dom.ys.ty, SetT)
        xinfo = self.reg.register_container(dom.xs.ty)
        yinfo = self.reg.register_container(dom.ys.ty)
        self.helpers.add("map_domain_count")
        xs, xsm = self._emit_expr_maybe_small(dom.xs, buf, indent, state_var)
        ys, ysm = self._emit_expr_maybe_small(dom.ys, buf, indent, state_var)
        xs_v = self._bind_stable(xs, xinfo.small_type if xsm else xinfo.kova_type, "dmx", buf, indent, state_var)
        ys_v = self._bind_stable(ys, yinfo.small_type if ysm else yinfo.kova_type, "dmy", buf, indent, state_var)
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
            self._reset_ctx(arena_active=True)
            params: list[str] = []
            if uses_rng[idx]:
                params.append("rng: mut Rng")
            if n_picks > 0 and uses_picks_in[idx]:
                params.append(f"picks: [{n_picks}]i64")
                self.picks = {j: f"picks[{j}]" for j in range(n_picks)}
            fn_body: list[str] = []

            def call_child(cid: int, picks_expr: str) -> str:
                cargs: list[str] = []
                if uses_rng[cid]:
                    cargs.append("mut rng")
                if n_picks > 0 and uses_picks_in[cid]:
                    cargs.append(picks_expr)
                op_c = "->" if node_mut[cid] else "."
                return f"s{op_c}{prefix}_tree_{cid}({', '.join(cargs)}{self._ar_arg_tok(bool(cargs))})"

            k = nd.kind
            if k == "leaf":
                for pid in nd.payload:
                    parg = "picks" if (n_picks > 0 and uses_picks_in[idx]) else (f"[{n_picks}]i64.filled(0)" if n_picks > 0 else "")
                    op_call = "->" if self._leaf_mutates(tree.plans[pid], is_init) else "."
                    call = f"s{op_call}{prefix}_act_{pid}({parg}{self._ar_arg_tok(bool(parg))})"
                    if is_init:
                        self._line(fn_body, 1, f"if {call} {{ return true }}")
                    else:
                        self._line(fn_body, 1, f"if {call} {{ return {pid} }}")
                self._line(fn_body, 1, f"return {fail_ret}")
            elif k == "any":
                children = nd.payload
                nc = len(children)
                if nc == 0:
                    self._line(fn_body, 1, f"return {fail_ret}")
                elif nc == 1:
                    self._line(fn_body, 1, f"return {call_child(children[0], 'picks')}")
                else:
                    self._line(fn_body, 1, f"var order: [{nc}]usize = [{nc}]usize.filled(0)")
                    self._line(fn_body, 1, f"for q in 0..<{nc} {{ order[q] = q }}")
                    self._line(fn_body, 1, f"var at: usize = {nc - 1}")
                    self._line(fn_body, 1, "for at > 0 {")
                    self._line(fn_body, 2, "let j: usize = usize(rng->draw(u64(at + 1)))")
                    self._line(fn_body, 2, "let tmp: usize = order[at]")
                    self._line(fn_body, 2, "order[at] = order[j]")
                    self._line(fn_body, 2, "order[j] = tmp")
                    self._line(fn_body, 2, "at -= 1")
                    self._line(fn_body, 1, "}")
                    self._line(fn_body, 1, "for choice in order {")
                    for j, cid in enumerate(children):
                        self._line(fn_body, 2, f"if choice == {j} {{")
                        if is_init:
                            self._line(fn_body, 3, f"if {call_child(cid, 'picks')} {{ return true }}")
                        else:
                            rv = self._tmp("cr")
                            self._line(fn_body, 3, f"let {rv}: i64 = {call_child(cid, 'picks')}")
                            self._line(fn_body, 3, f"if {rv} >= 0 {{ return {rv} }}")
                        self._line(fn_body, 2, "}")
                    self._line(fn_body, 1, "}")
                    self._line(fn_body, 1, f"return {fail_ret}")
            elif k == "guard":
                checks, cid = nd.payload
                for ck, ce in checks:
                    v = self._emit_expr(ce, fn_body, 1, "s")
                    if ck == "guard":
                        self._line(fn_body, 1, f"if {v} == 0 {{ return {fail_ret} }}")
                    else:
                        msg = "quint-kova: init assertion failed" if is_init else "quint-kova: assertion failed"
                        self._line(fn_body, 1, f'if {v} == 0 {{ panic("{msg}") }}')
                self._line(fn_body, 1, f"return {call_child(cid, 'picks')}")
            elif k == "branch":
                cond, left, right = nd.payload
                cv = self._emit_expr(cond, fn_body, 1, "s")
                self._line(fn_body, 1, f"if {cv} != 0 {{")
                self._line(fn_body, 2, f"return {call_child(left, 'picks')}")
                self._line(fn_body, 1, "} else {")
                self._line(fn_body, 2, f"return {call_child(right, 'picks')}")
                self._line(fn_body, 1, "}")
            elif k == "pick":
                pidx, dom, cid = nd.payload
                card_expr, xs_v, ys_v = self._emit_domain_card(dom, fn_body, 1, "s")
                base_picks = "picks" if uses_picks_in[idx] else f"[{n_picks}]i64.filled(0)"
                if dom.kind in ("set", "powerset"):
                    cv = self._tmp("bnd")
                    self._line(fn_body, 1, f"let {cv}: i64 = {card_expr}")
                    self._line(fn_body, 1, f'if {cv} < 0 {{ panic("quint-kova: negative domain bound") }}')
                    self._line(fn_body, 1, f"var cursor = pick1_begin(u64({cv}), mut rng)")
                    self._line(fn_body, 1, "for cursor.active {")
                    if uses_picks_in[cid]:
                        self._line(fn_body, 2, f"var next_picks: [{n_picks}]i64 = {base_picks}")
                        self._line(fn_body, 2, f"next_picks[{pidx}] = i64(cursor.current)")
                    if is_init:
                        self._line(fn_body, 2, f"if {call_child(cid, 'next_picks')} {{ return true }}")
                    else:
                        rv = self._tmp("pr")
                        self._line(fn_body, 2, f"let {rv}: i64 = {call_child(cid, 'next_picks')}")
                        self._line(fn_body, 2, f"if {rv} >= 0 {{ return {rv} }}")
                    self._line(fn_body, 2, "if !cursor->next_after_false() { break }")
                    self._line(fn_body, 1, "}")
                else:
                    assert dom.kind == "setOfMaps" and xs_v is not None and ys_v is not None
                    # Touch map_domain_count so overflow/bounds check fires before PickCursor!
                    self.helpers.add("touch_i64")
                    self._line(fn_body, 1, f"touch_i64({card_expr})")
                    xl_v = self._tmp("dxl")
                    yl_v = self._tmp("dyl")
                    self._line(fn_body, 1, f"let {xl_v}: usize = {xs_v}.len")
                    self._line(fn_body, 1, f"let {yl_v}: usize = {ys_v}.len")
                    self._line(fn_body, 1, "var bounds: [64]u64 = [64]u64.filled(0)")
                    self._line(fn_body, 1, f'if {xl_v} > 64 {{ panic("quint-kova: nondet dims overflow") }}')
                    self._line(fn_body, 1, f"for bi in 0..<{xl_v} {{ bounds[bi] = u64({yl_v}) }}")
                    self._line(fn_body, 1, f"var cursor = pick_cursor_begin(bounds[..<{xl_v}], mut rng)")
                    self._line(fn_body, 1, "for cursor.active {")
                    if uses_picks_in[cid]:
                        self._line(fn_body, 2, f"var next_picks: [{n_picks}]i64 = {base_picks}")
                        ord_v = self._tmp("ord")
                        pi_v = self._tmp("pi")
                        self._line(fn_body, 2, f"var {ord_v}: i64 = 0")
                        self._line(fn_body, 2, f"for {pi_v} in 0..<{xl_v} {{ {ord_v} = {ord_v} * i64({yl_v}) + i64(cursor.current[{pi_v}]) }}")
                        self._line(fn_body, 2, f"next_picks[{pidx}] = {ord_v}")
                    if is_init:
                        self._line(fn_body, 2, f"if {call_child(cid, 'next_picks')} {{ return true }}")
                    else:
                        rv = self._tmp("pr")
                        self._line(fn_body, 2, f"let {rv}: i64 = {call_child(cid, 'next_picks')}")
                        self._line(fn_body, 2, f"if {rv} >= 0 {{ return {rv} }}")
                    self._line(fn_body, 2, "if !cursor->next_after_false() { break }")
                    self._line(fn_body, 1, "}")
                self._line(fn_body, 1, f"return {fail_ret}")
            uses_ar = self._finalize_root_fn_arena(fn_body)
            ar_p = self._ar_param_tok(bool(params), uses_ar)
            if node_mut[idx]:
                self._line(buf, 0, f"fn (s: mut State)->{prefix}_tree_{idx}({', '.join(params)}{ar_p}) {ret_ty} {{")
            else:
                recv = "s" if (uses_state[idx] or nd.kind != "any" or len(nd.payload) > 0) else "_"
                self._line(buf, 0, f"fn ({recv}: State).{prefix}_tree_{idx}({', '.join(params)}{ar_p}) {ret_ty} {{")
            buf.extend(fn_body)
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
        sig_head: str,
        has_other_params: bool,
        ret_ty: str,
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

        self._reset_ctx(arena_active=True)
        fn_body: list[str] = []
        has_loops = any(a == "loop" for a in actions)
        if n_picks > 0 and has_loops:
            self._line(fn_body, 1, f"var picks: [{n_picks}]i64 = [{n_picks}]i64.filled(0)")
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
                    v = self._emit_expr(ce, fn_body, ind, state_v)
                    if ck == "guard":
                        self._line(fn_body, ind, f"if {v} == 0 {{ {fail_stmt} }}")
                    else:
                        msg = "quint-kova: init assertion failed" if is_init else "quint-kova: assertion failed"
                        self._line(fn_body, ind, f'if {v} == 0 {{ panic("{msg}") }}')
            elif act == "branch":
                cond, taken = item[1], item[2]
                cv = self._emit_expr(cond, fn_body, ind, state_v)
                if taken:
                    self._line(fn_body, ind, f"if {cv} == 0 {{ {fail_stmt} }}")
                else:
                    self._line(fn_body, ind, f"if {cv} != 0 {{ {fail_stmt} }}")
            elif act == "check_nonempty":
                dom = item[2]
                card_expr, _, _ = self._emit_domain_card(dom, fn_body, ind, state_v)
                cv = self._tmp("cbnd")
                self._line(fn_body, ind, f"let {cv}: i64 = {card_expr}")
                self._line(fn_body, ind, f"if {cv} <= 0 {{ {fail_stmt} }}")
            elif act == "loop":
                pidx, dom = item[1], item[2]
                card_expr, _, _ = self._emit_domain_card(dom, fn_body, ind, state_v)
                cv = self._tmp("lbnd")
                lv = self._tmp("lpi")
                self._line(fn_body, ind, f"let {cv}: i64 = {card_expr}")
                self._line(fn_body, ind, f"if {cv} <= 0 {{ {fail_stmt} }}")
                self._line(fn_body, ind, f"for {lv} in 0..<usize({cv}) {{")
                ind += 1
                open_loops += 1
                self.scopes.append({})
                self._line(fn_body, ind, f"picks[{pidx}] = i64({lv})")

        parg = "picks" if (n_picks > 0 and has_loops) else (f"[{n_picks}]i64.filled(0)" if n_picks > 0 else "")
        ar_a = self._ar_path_arg_tok(bool(parg), to_leaf=True)
        muts = self._leaf_mutates(tree.plans[pid], is_init)
        if mode == "match_init":
            self._line(fn_body, ind, "var cand = zero_state()")
            self._line(fn_body, ind, f"if cand->{prefix}_act_{pid}({parg}{ar_a}) && cand == target {{ return true }}")
        elif mode == "match_step":
            if muts:
                self._line(fn_body, ind, "var cand = s")
                self._line(fn_body, ind, f"if cand->{prefix}_act_{pid}({parg}{ar_a}) && cand == target {{ return true }}")
            else:
                self._line(fn_body, ind, f"if s.{prefix}_act_{pid}({parg}{ar_a}) && s == target {{ return true }}")
        else:
            if muts:
                self._line(fn_body, ind, "var cand = s")
                self._line(fn_body, ind, f"if cand->{prefix}_act_{pid}({parg}{ar_a}) {{ return true }}")
            else:
                self._line(fn_body, ind, f"if s.{prefix}_act_{pid}({parg}{ar_a}) {{ return true }}")

        while open_loops > 0:
            self.scopes.pop()
            ind -= 1
            open_loops -= 1
            self._line(fn_body, ind, "}")
        self._line(fn_body, 1, "return false")
        pmode = self._finalize_path_fn_arena(fn_body)
        ar_p = self._ar_path_param_tok(has_other_params, pmode)
        self._line(buf, 0, f"{sig_head}{ar_p}) {ret_ty} {{")
        buf.extend(fn_body)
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
                    sig_head = f"fn (target: State).match_{prefix}_p_{p_idx}("
                    has_op = False
                    st_v = "target"
                else:
                    sig_head = f"fn (s: State).match_{prefix}_p_{p_idx}(target: State"
                    has_op = True
                    st_v = "s"
                self._emit_projected_path_fn(
                    sig_head, has_op, "bool", st_v, prefix, path, pid, tree, n_picks, leaf_uses_picks[pid], mode, buf
                )
            if is_init:
                recv = "target" if paths else "_"
                ar_p = self._ar_path_param_tok(False, "used" if paths else "unused")
                self._line(buf, 0, f"fn ({recv}: State).match_{prefix}_tree_{tree.root}({ar_p}) {ret_ty} {{")
                for p_idx, (_, _) in enumerate(paths):
                    self._line(buf, 1, f"if target.match_{prefix}_p_{p_idx}(__AR_PA0__) {{ return true }}")
            else:
                recv = "s" if paths else "_"
                tp = "target: State" if paths else "_: State"
                ar_p = self._ar_path_param_tok(True, "used" if paths else "unused")
                self._line(buf, 0, f"fn ({recv}: State).match_{prefix}_tree_{tree.root}({tp}{ar_p}) {ret_ty} {{")
                for p_idx, (_, pid) in enumerate(paths):
                    self._line(buf, 1, f"if s.match_{prefix}_p_{p_idx}(target__AR_PAN__) {{ return {pid} }}")
            self._line(buf, 1, f"return {fail_ret}")
            self._line(buf, 0, "}")
            return

        for idx, nd in enumerate(tree.nodes):
            self._reset_ctx(arena_active=True)
            params: list[str] = []
            if not is_init:
                params.append("target: State")
            if n_picks > 0 and uses_picks_in[idx]:
                params.append(f"picks: [{n_picks}]i64")
                self.picks = {j: f"picks[{j}]" for j in range(n_picks)}
            fn_body: list[str] = []

            def call_child(cid: int, picks_expr: str) -> str:
                cargs: list[str] = []
                if not is_init:
                    cargs.append("target")
                if n_picks > 0 and uses_picks_in[cid]:
                    cargs.append(picks_expr)
                rname = "target" if is_init else "s"
                return f"{rname}.match_{prefix}_tree_{cid}({', '.join(cargs)}{self._ar_path_arg_tok(bool(cargs))})"

            k = nd.kind
            if k == "leaf":
                for pid in nd.payload:
                    parg = "picks" if (n_picks > 0 and uses_picks_in[idx]) else (f"[{n_picks}]i64.filled(0)" if n_picks > 0 else "")
                    ar_a = self._ar_path_arg_tok(bool(parg), to_leaf=True)
                    muts = self._leaf_mutates(tree.plans[pid], is_init)
                    if is_init:
                        self._line(fn_body, 1, "var cand = zero_state()")
                        self._line(fn_body, 1, f"if cand->{prefix}_act_{pid}({parg}{ar_a}) && cand == target {{ return true }}")
                    elif muts:
                        self._line(fn_body, 1, "var cand = s")
                        self._line(fn_body, 1, f"if cand->{prefix}_act_{pid}({parg}{ar_a}) && cand == target {{ return {pid} }}")
                    else:
                        self._line(fn_body, 1, f"if s.{prefix}_act_{pid}({parg}{ar_a}) && s == target {{ return {pid} }}")
                self._line(fn_body, 1, f"return {fail_ret}")
            elif k == "any":
                for cid in nd.payload:
                    if is_init:
                        self._line(fn_body, 1, f"if {call_child(cid, 'picks')} {{ return true }}")
                    else:
                        rv = self._tmp("mr")
                        self._line(fn_body, 1, f"let {rv}: i64 = {call_child(cid, 'picks')}")
                        self._line(fn_body, 1, f"if {rv} >= 0 {{ return {rv} }}")
                self._line(fn_body, 1, f"return {fail_ret}")
            elif k == "guard":
                checks, cid = nd.payload
                state_v = "target" if is_init else "s"
                for ck, ce in checks:
                    v = self._emit_expr(ce, fn_body, 1, state_v)
                    if ck == "guard":
                        self._line(fn_body, 1, f"if {v} == 0 {{ return {fail_ret} }}")
                    else:
                        msg = "quint-kova: init assertion failed" if is_init else "quint-kova: assertion failed"
                        self._line(fn_body, 1, f'if {v} == 0 {{ panic("{msg}") }}')
                self._line(fn_body, 1, f"return {call_child(cid, 'picks')}")
            elif k == "branch":
                cond, left, right = nd.payload
                state_v = "target" if is_init else "s"
                cv = self._emit_expr(cond, fn_body, 1, state_v)
                self._line(fn_body, 1, f"if {cv} != 0 {{")
                self._line(fn_body, 2, f"return {call_child(left, 'picks')}")
                self._line(fn_body, 1, "} else {")
                self._line(fn_body, 2, f"return {call_child(right, 'picks')}")
                self._line(fn_body, 1, "}")
            elif k == "pick":
                pidx, dom, cid = nd.payload
                state_v = "target" if is_init else "s"
                card_expr, _, _ = self._emit_domain_card(dom, fn_body, 1, state_v)
                cv = self._tmp("mbnd")
                base_picks = "picks" if uses_picks_in[idx] else f"[{n_picks}]i64.filled(0)"
                self._line(fn_body, 1, f"let {cv}: i64 = {card_expr}")
                loop_var = self._tmp("mpi") if uses_picks_in[cid] else "_"
                self._line(fn_body, 1, f"if {cv} > 0 {{")
                self._line(fn_body, 2, f"for {loop_var} in 0..<usize({cv}) {{")
                if uses_picks_in[cid]:
                    self._line(fn_body, 3, f"var next_picks: [{n_picks}]i64 = {base_picks}")
                    self._line(fn_body, 3, f"next_picks[{pidx}] = i64({loop_var})")
                if is_init:
                    self._line(fn_body, 3, f"if {call_child(cid, 'next_picks')} {{ return true }}")
                else:
                    rv = self._tmp("mpr")
                    self._line(fn_body, 3, f"let {rv}: i64 = {call_child(cid, 'next_picks')}")
                    self._line(fn_body, 3, f"if {rv} >= 0 {{ return {rv} }}")
                self._line(fn_body, 2, "}")
                self._line(fn_body, 1, "}")
                self._line(fn_body, 1, f"return {fail_ret}")
            pmode = self._finalize_path_fn_arena(fn_body)
            ar_p = self._ar_path_param_tok(bool(params), pmode)
            if is_init:
                recv = "target" if nd.kind in ("leaf", "any", "guard", "branch", "pick") else "_"
                self._line(buf, 0, f"fn ({recv}: State).match_{prefix}_tree_{idx}({', '.join(params)}{ar_p}) {ret_ty} {{")
            else:
                recv = "s" if (uses_state[idx] or nd.kind in ("leaf", "any", "guard", "branch", "pick")) else "_"
                self._line(buf, 0, f"fn ({recv}: State).match_{prefix}_tree_{idx}({', '.join(params)}{ar_p}) {ret_ty} {{")
            buf.extend(fn_body)
            self._line(buf, 0, "}")

    def _emit_enabled_tree(self, prefix: str, tree: ActionTree, buf: list[str]) -> None:
        """Emit exhaustive enabledness check `enabled_{prefix}_tree_{root}` using per-leaf pick projection."""
        n_picks = len(tree.pick_names)
        _, uses_picks_in, leaf_uses_picks, _ = analyze_tree_usage(tree, self.m.folds, self.m.helpers)

        paths = self._extract_leaf_paths(tree) if not uses_picks_in[tree.root] else None
        if paths is not None:
            for p_idx, (path, pid) in enumerate(paths):
                sig_head = f"fn (s: State).enabled_{prefix}_p_{p_idx}("
                self._emit_projected_path_fn(
                    sig_head, False, "bool", "s", prefix, path, pid, tree, n_picks, leaf_uses_picks[pid], "enabled", buf
                )
            recv = "s" if paths else "_"
            ar_p = self._ar_path_param_tok(False, "used" if paths else "unused")
            self._line(buf, 0, f"fn ({recv}: State).enabled_{prefix}_tree_{tree.root}({ar_p}) bool {{")
            for p_idx, (_, _) in enumerate(paths):
                self._line(buf, 1, f"if s.enabled_{prefix}_p_{p_idx}(__AR_PA0__) {{ return true }}")
            self._line(buf, 1, "return false")
            self._line(buf, 0, "}")
            return

        for idx, nd in enumerate(tree.nodes):
            self._reset_ctx(arena_active=True)
            params: list[str] = []
            if n_picks > 0 and uses_picks_in[idx]:
                params.append(f"picks: [{n_picks}]i64")
                self.picks = {j: f"picks[{j}]" for j in range(n_picks)}
            fn_body: list[str] = []

            def call_child(cid: int, picks_expr: str) -> str:
                cargs = [picks_expr] if (n_picks > 0 and uses_picks_in[cid]) else []
                return f"s.enabled_{prefix}_tree_{cid}({', '.join(cargs)}{self._ar_path_arg_tok(bool(cargs))})"

            k = nd.kind
            if k == "leaf":
                for pid in nd.payload:
                    parg = "picks" if (n_picks > 0 and uses_picks_in[idx]) else (f"[{n_picks}]i64.filled(0)" if n_picks > 0 else "")
                    ar_a = self._ar_path_arg_tok(bool(parg), to_leaf=True)
                    if self._leaf_mutates(tree.plans[pid], False):
                        self._line(fn_body, 1, "var cand = s")
                        self._line(fn_body, 1, f"if cand->{prefix}_act_{pid}({parg}{ar_a}) {{ return true }}")
                    else:
                        self._line(fn_body, 1, f"if s.{prefix}_act_{pid}({parg}{ar_a}) {{ return true }}")
                self._line(fn_body, 1, "return false")
            elif k == "any":
                for cid in nd.payload:
                    self._line(fn_body, 1, f"if {call_child(cid, 'picks')} {{ return true }}")
                self._line(fn_body, 1, "return false")
            elif k == "guard":
                checks, cid = nd.payload
                for ck, ce in checks:
                    v = self._emit_expr(ce, fn_body, 1, "s")
                    if ck == "guard":
                        self._line(fn_body, 1, f"if {v} == 0 {{ return false }}")
                    else:
                        self._line(fn_body, 1, f'if {v} == 0 {{ panic("quint-kova: assertion failed") }}')
                self._line(fn_body, 1, f"return {call_child(cid, 'picks')}")
            elif k == "branch":
                cond, left, right = nd.payload
                cv = self._emit_expr(cond, fn_body, 1, "s")
                self._line(fn_body, 1, f"if {cv} != 0 {{")
                self._line(fn_body, 2, f"return {call_child(left, 'picks')}")
                self._line(fn_body, 1, "} else {")
                self._line(fn_body, 2, f"return {call_child(right, 'picks')}")
                self._line(fn_body, 1, "}")
            elif k == "pick":
                pidx, dom, cid = nd.payload
                card_expr, _, _ = self._emit_domain_card(dom, fn_body, 1, "s")
                cv = self._tmp("ebnd")
                base_picks = "picks" if uses_picks_in[idx] else f"[{n_picks}]i64.filled(0)"
                self._line(fn_body, 1, f"let {cv}: i64 = {card_expr}")
                loop_var = self._tmp("epi") if uses_picks_in[cid] else "_"
                self._line(fn_body, 1, f"if {cv} > 0 {{")
                self._line(fn_body, 2, f"for {loop_var} in 0..<usize({cv}) {{")
                if uses_picks_in[cid]:
                    self._line(fn_body, 3, f"var next_picks: [{n_picks}]i64 = {base_picks}")
                    self._line(fn_body, 3, f"next_picks[{pidx}] = i64({loop_var})")
                self._line(fn_body, 3, f"if {call_child(cid, 'next_picks')} {{ return true }}")
                self._line(fn_body, 2, "}")
                self._line(fn_body, 1, "}")
                self._line(fn_body, 1, "return false")
            pmode = self._finalize_path_fn_arena(fn_body)
            ar_p = self._ar_path_param_tok(bool(params), pmode)
            self._line(buf, 0, f"fn (s: State).enabled_{prefix}_tree_{idx}({', '.join(params)}{ar_p}) bool {{")
            buf.extend(fn_body)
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
            self._line(buf, 0, f"fn (s: State).{wname}(__AR_PP0__) bool {{")
            rargs = [f"[{n_picks}]i64.filled(0)"] if (n_picks > 0 and uses_picks_in[tree.root]) else []
            self._line(buf, 1, f"return !s.enabled_{dprefix}_tree_{tree.root}({', '.join(rargs)}{self._ar_path_arg_tok(bool(rargs))})")
            self._line(buf, 0, "}")
            return wname

        self.helpers.add("dir_acc")
        for idx, nd in enumerate(tree.nodes):
            self._reset_ctx(arena_active=True)
            params = ["acc: mut DirAcc"]
            if n_picks > 0 and uses_picks_in[idx]:
                params.append(f"picks: [{n_picks}]i64")
                self.picks = {j: f"picks[{j}]" for j in range(n_picks)}
            fn_body: list[str] = []

            def call_child(cid: int, picks_expr: str) -> str:
                cargs = ["mut acc"]
                if n_picks > 0 and uses_picks_in[cid]:
                    cargs.append(picks_expr)
                return f"s.{dprefix}_node_{cid}({', '.join(cargs)}__AR_AN__)"

            k = nd.kind
            if k == "leaf":
                for pid in nd.payload:
                    parg = "picks" if (n_picks > 0 and uses_picks_in[idx]) else (f"[{n_picks}]i64.filled(0)" if n_picks > 0 else "")
                    ar_a = self._ar_arg_tok(bool(parg))
                    muts = self._leaf_mutates(tree.plans[pid], False)
                    if muts:
                        self._line(fn_body, 1, "var cand = s")
                        self._line(fn_body, 1, f"if cand->{dprefix}_act_{pid}({parg}{ar_a}) {{")
                    else:
                        self._line(fn_body, 1, "let cand = s")
                        self._line(fn_body, 1, f"if cand.{dprefix}_act_{pid}({parg}{ar_a}) {{")
                    self._line(fn_body, 2, "if acc.found == 0 {")
                    self._line(fn_body, 3, "acc.state = cand")
                    self._line(fn_body, 2, "} else if !(cand == acc.state) {")
                    self._line(fn_body, 3, 'panic("quint-kova: ambiguous nondeterministic step in directed test")')
                    self._line(fn_body, 2, "}")
                    self._line(fn_body, 2, "acc.found += 1")
                    self._line(fn_body, 1, "}")
            elif k == "any":
                for cid in nd.payload:
                    self._line(fn_body, 1, call_child(cid, "picks"))
            elif k == "guard":
                checks, cid = nd.payload
                for ck, ce in checks:
                    v = self._emit_expr(ce, fn_body, 1, "s")
                    if ck == "guard":
                        self._line(fn_body, 1, f"if {v} == 0 {{ return }}")
                    else:
                        self._line(fn_body, 1, f'if {v} == 0 {{ panic("quint-kova: assertion failed") }}')
                self._line(fn_body, 1, call_child(cid, "picks"))
            elif k == "branch":
                cond, left, right = nd.payload
                cv = self._emit_expr(cond, fn_body, 1, "s")
                self._line(fn_body, 1, f"if {cv} != 0 {{")
                self._line(fn_body, 2, call_child(left, "picks"))
                self._line(fn_body, 1, "} else {")
                self._line(fn_body, 2, call_child(right, "picks"))
                self._line(fn_body, 1, "}")
            elif k == "pick":
                pidx, dom, cid = nd.payload
                card_expr, _, _ = self._emit_domain_card(dom, fn_body, 1, "s")
                cv = self._tmp("dbnd")
                base_picks = "picks" if uses_picks_in[idx] else f"[{n_picks}]i64.filled(0)"
                self._line(fn_body, 1, f"let {cv}: i64 = {card_expr}")
                loop_var = self._tmp("dpi") if uses_picks_in[cid] else "_"
                self._line(fn_body, 1, f"if {cv} > 0 {{")
                self._line(fn_body, 2, f"for {loop_var} in 0..<usize({cv}) {{")
                if uses_picks_in[cid]:
                    self._line(fn_body, 3, f"var next_picks: [{n_picks}]i64 = {base_picks}")
                    self._line(fn_body, 3, f"next_picks[{pidx}] = i64({loop_var})")
                self._line(fn_body, 3, call_child(cid, "next_picks"))
                self._line(fn_body, 2, "}")
                self._line(fn_body, 1, "}")
            uses_ar = self._finalize_root_fn_arena(fn_body)
            ar_p = self._ar_param_tok(True, uses_ar)
            self._line(buf, 0, f"fn (s: State).{dprefix}_node_{idx}({', '.join(params)}{ar_p}) {{")
            buf.extend(fn_body)
            self._line(buf, 0, "}")

        wname = f"{dprefix}_run"
        self._line(buf, 0, f"fn (s: mut State)->{wname}(__AR_P0__) bool {{")
        self._line(buf, 1, "var acc = DirAcc { found: 0, state: s }")
        rargs = ["mut acc"]
        if n_picks > 0 and uses_picks_in[tree.root]:
            rargs.append(f"[{n_picks}]i64.filled(0)")
        self._line(buf, 1, f"s.{dprefix}_node_{tree.root}({', '.join(rargs)}__AR_AN__)")
        self._line(buf, 1, "if acc.found == 0 { return false }")
        self._line(buf, 1, "s.* = acc.state")
        self._line(buf, 1, "return true")
        self._line(buf, 0, "}")
        return wname

    # ---- State Methods: Invariants, Observations, Equality, Digest, TokReader ----

    def _emit_state_methods(self, buf: list[str]) -> None:
        # Individual invariant methods + invariants() + first_violated_invariant()
        for i, (_, inv_e) in enumerate(self.m.invariants):
            self._reset_ctx(arena_active=True)
            fn_body: list[str] = []
            iv = self._emit_expr(inv_e, fn_body, 1, "s")
            self._line(fn_body, 1, f"return {iv} != 0")
            uses_ar = self._finalize_root_fn_arena(fn_body)
            recv = "s" if inv_e.has_slot else "_"
            ar_p = self._ar_param_tok(False, uses_ar)
            self._line(buf, 0, f"fn ({recv}: State).inv_{i}({ar_p}) bool {{")
            buf.extend(fn_body)
            self._line(buf, 0, "}")

        inv_recv = "s" if self.m.invariants else "_"
        inv_ar_p = self._ar_param_tok(False, bool(self.m.invariants))
        self._line(buf, 0, f"fn ({inv_recv}: State).first_failed_invariant({inv_ar_p}) i64 {{")
        for i in range(len(self.m.invariants)):
            self._line(buf, 1, f"if !s.inv_{i}(__AR_A0__) {{ return {i} }}")
        self._line(buf, 1, "return -1")
        self._line(buf, 0, "}")

        self._line(buf, 0, f"fn ({inv_recv}: State).invariants() bool {{")
        if self.m.invariants:
            self._line(buf, 1, "__AR_LBOX_DECL__")
            self._line(buf, 1, "return s.first_failed_invariant(__AR_B0__) < 0")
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
                self._reset_ctx(arena_active=True)
                fn_body = []
                ov = self._emit_expr(obs_e, fn_body, 1, "s")
                self._line(fn_body, 1, f"return {ov} != 0")
                uses_ar = self._finalize_root_fn_arena(fn_body)
                recv = "s" if obs_e.has_slot else "_"
                ar_p = self._ar_param_tok(False, uses_ar)
                self._line(buf, 0, f"fn ({recv}: State).obs_{i}({ar_p}) bool {{")
                buf.extend(fn_body)
                self._line(buf, 0, "}")
            self._line(buf, 0, "fn (s: State).check_obs(idx: usize__AR_PN__) bool {")
            for i in range(len(self.m.observations)):
                self._line(buf, 1, f"if idx == {i} {{ return s.obs_{i}(__AR_A0__) }}")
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
            if isinstance(slot.ty, ScalarT) and not self._is_q128(slot.ty):
                self._line(buf, 1, f"if a.s{slot.index} != b.s{slot.index} {{ return false }}")
            else:
                if not isinstance(slot.ty, ScalarT):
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
                if self._is_q128(slot.ty):
                    self.helpers.add("q128_digest")
                    self._line(buf, 1, f"h = s.s{slot.index}.digest(h)")
                else:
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
                if self._is_q128(slot.ty):
                    self.helpers.add("q128_read")
                    self._line(buf, 1, f"s.s{slot.index} = r->next_q128()")
                else:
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
                if h == "q128_mul":
                    for dep in ("q128_abs_u128", "q128_mul_u64_wide", "q128_from_signed_mag"):
                        if dep not in self.helpers:
                            self.helpers.add(dep)
                            changed = True
                elif h in ("q128_div", "q128_rem"):
                    for dep in ("q128_abs_u128", "q128_divmod", "q128_from_signed_mag"):
                        if dep not in self.helpers:
                            self.helpers.add(dep)
                            changed = True
                elif h == "q128_pow":
                    if "q128_mul" not in self.helpers:
                        self.helpers.add("q128_mul")
                        changed = True
                elif h == "q128_range_len":
                    if "q128_cmp" not in self.helpers:
                        self.helpers.add("q128_cmp")
                        changed = True
                elif h == "q128_read":
                    if "q128_from_signed_mag" not in self.helpers:
                        self.helpers.add("q128_from_signed_mag")
                        changed = True
                elif h == "q128_to_str":
                    for dep in ("q128_abs_u128", "q128_divmod"):
                        if dep not in self.helpers:
                            self.helpers.add(dep)
                            changed = True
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
                            if self._is_q128(lf):
                                needed.append("q128_cmp")
                            elif not isinstance(lf, ScalarT):
                                ch = self.reg.by_type[lf]
                                if ch.has_small:
                                    self.reg.small_needed.add(ch.cid)
                                    needed.append(f"{ch.cid}_small_cmp")
                                else:
                                    needed.append(f"{ch.cid}_cmp")
                    elif op == "row_cmp_key":
                        for lf in info.leaves[: info.key_leaf_count]:
                            if self._is_q128(lf):
                                needed.append("q128_cmp")
                            elif not isinstance(lf, ScalarT):
                                ch = self.reg.by_type[lf]
                                if ch.has_small:
                                    self.reg.small_needed.add(ch.cid)
                                    needed.append(f"{ch.cid}_small_cmp")
                                else:
                                    needed.append(f"{ch.cid}_cmp")
                    elif op == "insert":
                        needed.append(f"{cid}_insert_mut")
                    elif op in ("insert_mut", "contains", "remove_mut"):
                        needed.append(f"{cid}_row_cmp")
                    elif op in ("union", "union_mut"):
                        needed.append(f"{cid}_insert_mut")
                    elif op in ("exclude", "intersect"):
                        needed.extend([f"{cid}_empty", f"{cid}_contains", f"{cid}_insert_mut"])
                    elif op == "exclude_mut":
                        needed.append(f"{cid}_contains")
                    elif op == "exclude_small_mut":
                        self.reg.small_needed.add(cid)
                        needed.append(f"{cid}_small_contains")
                    elif op == "subseteq":
                        needed.append(f"{cid}_contains")
                    elif op == "subseteq_small":
                        self.reg.small_needed.add(cid)
                        needed.append(f"{cid}_small_contains")
                    elif op == "append":
                        needed.append(f"{cid}_append_mut")
                    elif op in ("concat", "concat_mut"):
                        needed.append(f"{cid}_append_mut")
                    elif op in ("tail", "slice"):
                        needed.extend([f"{cid}_empty", f"{cid}_append_mut"])
                    elif op == "put":
                        needed.append(f"{cid}_put_mut")
                    elif op in ("put_mut", "set", "set_mut", "lookup", "find_key_idx", "has_key"):
                        needed.append(f"{cid}_row_cmp_key")
                    elif op == "keys":
                        assert info.key_set_cid is not None
                        needed.append(f"{info.key_set_cid}_empty")
                    elif op == "small_contains":
                        self.reg.small_needed.add(cid)
                        needed.append(f"{cid}_row_cmp")
                    elif op in ("small_lookup", "small_find_key_idx", "small_has_key"):
                        self.reg.small_needed.add(cid)
                        needed.append(f"{cid}_row_cmp_key")
                    elif op == "copy_small_into":
                        self.reg.small_needed.add(cid)
                    elif op == "copy_to_small_into":
                        self.reg.small_needed.add(cid)
                    elif op == "small_copy_live":
                        self.reg.small_needed.add(cid)
                    elif op == "small_keys":
                        self.reg.small_needed.add(cid)
                        assert info.key_set_cid is not None
                        needed.append(f"{info.key_set_cid}_empty")
                    elif op == "small_eq_top":
                        self.reg.small_needed.add(cid)
                        needed.append(f"{cid}_row_eq")
                    elif op == "small_subseteq":
                        self.reg.small_needed.add(cid)
                        needed.append(f"{cid}_small_contains")
                    elif op == "small_subseteq_top":
                        self.reg.small_needed.add(cid)
                        needed.append(f"{cid}_contains")
                    elif op in ("small_at", "small_head"):
                        self.reg.small_needed.add(cid)
                    elif op == "digest":
                        for lf in info.leaves:
                            if self._is_q128(lf):
                                needed.append("q128_digest")
                            elif not isinstance(lf, ScalarT):
                                ch = self.reg.by_type[lf]
                                if ch.has_small:
                                    self.reg.small_needed.add(ch.cid)
                                    needed.append(f"{ch.cid}_small_digest")
                                else:
                                    needed.append(f"{ch.cid}_digest")
                    elif op == "small_digest":
                        for lf in info.leaves:
                            if self._is_q128(lf):
                                needed.append("q128_digest")
                            elif not isinstance(lf, ScalarT):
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
                            if self._is_q128(lf):
                                needed.append("q128_read")
                            elif not isinstance(lf, ScalarT):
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

    def _resolve_root_arena_lines(
        self,
        lines: list[str],
        leaf_h: int | None,
        path_h: int | None,
    ) -> list[str]:
        out: list[str] = []
        if leaf_h is None and path_h is None:
            for ln in lines:
                if "__AR_BOX_DECL__" in ln or "__AR_LBOX_DECL__" in ln:
                    continue
                for tok in (
                    "__AR_P0__", "__AR_PN__", "__AR_PU0__", "__AR_PUN__",
                    "__AR_A0__", "__AR_AN__", "__AR_B0__", "__AR_BN__",
                    "__AR_PP0__", "__AR_PPN__", "__AR_PP0L__", "__AR_PPNL__",
                    "__AR_PPU0__", "__AR_PPUN__", "__AR_PA0__", "__AR_PAN__",
                    "__AR_PLA0__", "__AR_PLAN__", "__AR_BP0__", "__AR_BPN__",
                    "__AR_BL0__", "__AR_BLN__",
                ):
                    if tok in ln:
                        ln = ln.replace(tok, "")
                out.append(ln)
            return out

        if leaf_h is not None:
            lbox_decl = f"var ar_box = empty_arena_{leaf_h}()"
            lp0 = f"ar: mut Arena{leaf_h}"
            lpn = f", {lp0}"
            lpu0 = f"_: mut Arena{leaf_h}"
            lpun = f", {lpu0}"
            la0, lan = "mut ar", ", mut ar"
            lb0, lbn = "mut ar_box", ", mut ar_box"
            if path_h == leaf_h:
                pla0, plan = "mut ar", ", mut ar"
                bl0, bln = "mut ar_box", ", mut ar_box"
            else:
                pla0, plan = "mut ar.sub", ", mut ar.sub"
                bl0, bln = "mut ar_box.sub", ", mut ar_box.sub"
        else:
            lbox_decl = ""
            lp0 = lpn = lpu0 = lpun = la0 = lan = lb0 = lbn = pla0 = plan = bl0 = bln = ""

        assert path_h is not None
        box_decl = f"var ar_box = empty_arena_{path_h}()"
        pp0 = f"ar: mut Arena{path_h}"
        ppn = f", {pp0}"
        ppu0 = f"_: mut Arena{path_h}"
        ppun = f", {ppu0}"
        pp0l = pp0 if leaf_h is not None else ppu0
        ppnl = ppn if leaf_h is not None else ppun
        pa0, pan = "mut ar", ", mut ar"
        bp0, bpn = "mut ar_box", ", mut ar_box"

        for ln in lines:
            if "__AR_LBOX_DECL__" in ln and leaf_h is None:
                continue
            if "__AR_" in ln:
                ln = (
                    ln.replace("__AR_LBOX_DECL__", lbox_decl)
                    .replace("__AR_BOX_DECL__", box_decl)
                    .replace("__AR_PP0L__", pp0l)
                    .replace("__AR_PPNL__", ppnl)
                    .replace("__AR_PPU0__", ppu0)
                    .replace("__AR_PPUN__", ppun)
                    .replace("__AR_PP0__", pp0)
                    .replace("__AR_PPN__", ppn)
                    .replace("__AR_PLA0__", pla0)
                    .replace("__AR_PLAN__", plan)
                    .replace("__AR_PA0__", pa0)
                    .replace("__AR_PAN__", pan)
                    .replace("__AR_BP0__", bp0)
                    .replace("__AR_BPN__", bpn)
                    .replace("__AR_BL0__", bl0)
                    .replace("__AR_BLN__", bln)
                    .replace("__AR_PU0__", lpu0)
                    .replace("__AR_PUN__", lpun)
                    .replace("__AR_P0__", lp0)
                    .replace("__AR_PN__", lpn)
                    .replace("__AR_A0__", la0)
                    .replace("__AR_AN__", lan)
                    .replace("__AR_B0__", lb0)
                    .replace("__AR_BN__", lbn)
                )
            out.append(ln)
        if leaf_h is not None:
            out = self._resolve_ar_subs(out, leaf_h)
        out = self._resolve_ar_psubs(out, path_h)
        return out

    def _emit_runtime_preamble(
        self,
        *,
        rng_used: bool = True,
        body_blob: str = "",
        arena_top_h: int | None = None,
    ) -> list[str]:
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

        if self.is_i128:
            out.extend([
                "struct Qint128 implements std::Equality { hi: i64, lo: u64 }",
                "fn (a: Qint128) == (b: Qint128) bool { return a.hi == b.hi && a.lo == b.lo }",
            ])
            if "q128_touch" in self.helpers:
                out.append("fn (_: Qint128).touch() {}")
            if "q128_cmp" in self.helpers:
                out.extend([
                    "fn (a: Qint128).cmp(b: Qint128) i64 {",
                    "    if a.hi < b.hi { return -1 }",
                    "    if a.hi > b.hi { return 1 }",
                    "    if a.lo < b.lo { return -1 }",
                    "    if a.lo > b.lo { return 1 }",
                    "    return 0",
                    "}",
                ])
            if "q128_from_i64" in self.helpers:
                out.extend([
                    "fn q128_from_i64(v: i64) Qint128 {",
                    "    if v < 0 { return Qint128 { hi: -1, lo: u64.wrap(v) } }",
                    "    return Qint128 { hi: 0, lo: u64.wrap(v) }",
                    "}",
                ])
            if "q128_to_i64_checked" in self.helpers:
                out.extend([
                    "fn (a: Qint128).to_i64_checked() i64 {",
                    "    if (a.hi == 0 && a.lo <= 9223372036854775807) || (a.hi == -1 && a.lo >= 9223372036854775808) {",
                    "        return i64.wrap(a.lo)",
                    "    }",
                    '    panic("quint-kova: integer index out of i64 range")',
                    "}",
                ])
            if any(k in self.helpers for k in ("q128_abs_u128", "q128_mul_u64_wide", "q128_divmod")):
                out.append("struct Q128u { hi: u64, lo: u64 }")
            if "q128_divmod" in self.helpers:
                out.append("struct Q128dm { q_hi: u64, q_lo: u64, r_hi: u64, r_lo: u64 }")
            if "q128_abs_u128" in self.helpers:
                out.extend([
                    "fn (a: Qint128).abs_u128() Q128u {",
                    "    if a.hi >= 0 { return Q128u { hi: u64.wrap(a.hi), lo: a.lo } }",
                    "    let lo: u64 = u64(0) -% a.lo",
                    "    var hi: u64 = u64(0) -% u64.wrap(a.hi)",
                    "    if a.lo != 0 { hi = hi -% 1 }",
                    "    return Q128u { hi: hi, lo: lo }",
                    "}",
                ])
            if "q128_from_signed_mag" in self.helpers:
                out.extend([
                    "fn q128_from_signed_mag(neg: bool, hi: u64, lo: u64) Qint128 {",
                    "    if neg {",
                    '        if hi > 9223372036854775808 || (hi == 9223372036854775808 && lo > 0) { panic("quint-kova: integer overflow") }',
                    "        let rlo: u64 = u64(0) -% lo",
                    "        var rhi: u64 = u64(0) -% hi",
                    "        if lo != 0 { rhi = rhi -% 1 }",
                    "        return Qint128 { hi: i64.wrap(rhi), lo: rlo }",
                    "    }",
                    '    if hi >= 9223372036854775808 { panic("quint-kova: integer overflow") }',
                    "    return Qint128 { hi: i64.wrap(hi), lo: lo }",
                    "}",
                ])
            if "q128_neg" in self.helpers:
                out.extend([
                    "fn (a: Qint128).neg() Qint128 {",
                    '    if a.hi == (-9223372036854775807 - 1) && a.lo == 0 { panic("quint-kova: integer overflow") }',
                    "    let lo: u64 = u64(0) -% a.lo",
                    "    var hi: u64 = u64(0) -% u64.wrap(a.hi)",
                    "    if a.lo != 0 { hi = hi -% 1 }",
                    "    return Qint128 { hi: i64.wrap(hi), lo: lo }",
                    "}",
                ])
            if "q128_add" in self.helpers:
                out.extend([
                    "fn (a: Qint128).add(b: Qint128) Qint128 {",
                    "    let lo: u64 = a.lo +% b.lo",
                    "    var carry: u64 = 0",
                    "    if lo < a.lo { carry = 1 }",
                    "    let hi_u: u64 = (u64.wrap(a.hi) +% u64.wrap(b.hi)) +% carry",
                    "    let hi: i64 = i64.wrap(hi_u)",
                    '    if (a.hi >= 0 && b.hi >= 0 && hi < 0) || (a.hi < 0 && b.hi < 0 && hi >= 0) { panic("quint-kova: integer overflow") }',
                    "    return Qint128 { hi: hi, lo: lo }",
                    "}",
                ])
            if "q128_sub" in self.helpers:
                out.extend([
                    "fn (a: Qint128).sub(b: Qint128) Qint128 {",
                    "    let lo: u64 = a.lo -% b.lo",
                    "    var borrow: u64 = 0",
                    "    if a.lo < b.lo { borrow = 1 }",
                    "    let hi_u: u64 = (u64.wrap(a.hi) -% u64.wrap(b.hi)) -% borrow",
                    "    let hi: i64 = i64.wrap(hi_u)",
                    '    if (a.hi >= 0 && b.hi < 0 && hi < 0) || (a.hi < 0 && b.hi >= 0 && hi >= 0) { panic("quint-kova: integer overflow") }',
                    "    return Qint128 { hi: hi, lo: lo }",
                    "}",
                ])
            if "q128_mul_u64_wide" in self.helpers:
                out.extend([
                    "fn q128_mul_u64_wide(x: u64, y: u64) Q128u {",
                    "    let a0: u64 = x & 0xFFFFFFFF",
                    "    let a1: u64 = x >> 32",
                    "    let b0: u64 = y & 0xFFFFFFFF",
                    "    let b1: u64 = y >> 32",
                    "    let p00: u64 = a0 * b0",
                    "    let p01: u64 = a0 * b1",
                    "    let p10: u64 = a1 * b0",
                    "    let p11: u64 = a1 * b1",
                    "    let mid: u64 = (p00 >> 32) +% (p01 & 0xFFFFFFFF) +% (p10 & 0xFFFFFFFF)",
                    "    let lo: u64 = (p00 & 0xFFFFFFFF) | ((mid & 0xFFFFFFFF) << 32)",
                    "    let hi: u64 = p11 +% (p01 >> 32) +% (p10 >> 32) +% (mid >> 32)",
                    "    return Q128u { hi: hi, lo: lo }",
                    "}",
                ])
            if "q128_mul" in self.helpers:
                out.extend([
                    "fn (a: Qint128).mul(b: Qint128) Qint128 {",
                    "    if (a.hi == 0 && a.lo == 0) || (b.hi == 0 && b.lo == 0) { return Qint128 { hi: 0, lo: 0 } }",
                    "    let neg: bool = (a.hi < 0) != (b.hi < 0)",
                    "    let au = a.abs_u128()",
                    "    let bu = b.abs_u128()",
                    '    if au.hi != 0 && bu.hi != 0 { panic("quint-kova: integer overflow") }',
                    "    let prod = q128_mul_u64_wide(au.lo, bu.lo)",
                    "    var p_hi: u64 = prod.hi",
                    "    let p_lo: u64 = prod.lo",
                    "    if au.hi != 0 {",
                    "        let cr = q128_mul_u64_wide(au.hi, bu.lo)",
                    '        if cr.hi != 0 { panic("quint-kova: integer overflow") }',
                    "        let nh: u64 = p_hi +% cr.lo",
                    '        if nh < p_hi { panic("quint-kova: integer overflow") }',
                    "        p_hi = nh",
                    "    } else if bu.hi != 0 {",
                    "        let cr = q128_mul_u64_wide(bu.hi, au.lo)",
                    '        if cr.hi != 0 { panic("quint-kova: integer overflow") }',
                    "        let nh: u64 = p_hi +% cr.lo",
                    '        if nh < p_hi { panic("quint-kova: integer overflow") }',
                    "        p_hi = nh",
                    "    }",
                    "    return q128_from_signed_mag(neg, p_hi, p_lo)",
                    "}",
                ])
            if "q128_divmod" in self.helpers:
                out.extend([
                    "fn (n: Q128u).divmod(d: Q128u) Q128dm {",
                    "    if n.hi == 0 && d.hi == 0 {",
                    "        return Q128dm { q_hi: 0, q_lo: n.lo / d.lo, r_hi: 0, r_lo: n.lo % d.lo }",
                    "    }",
                    "    var q_hi: u64 = 0",
                    "    var q_lo: u64 = 0",
                    "    var r_hi: u64 = 0",
                    "    var r_lo: u64 = 0",
                    "    var i: usize = 128",
                    "    for i > 0 {",
                    "        i -= 1",
                    "        var bit_n: u64 = 0",
                    "        if i >= 64 { bit_n = (n.hi >> u64(i - 64)) & 1 } else { bit_n = (n.lo >> u64(i)) & 1 }",
                    "        r_hi = (r_hi << 1) | (r_lo >> 63)",
                    "        r_lo = (r_lo << 1) | bit_n",
                    "        if r_hi > d.hi || (r_hi == d.hi && r_lo >= d.lo) {",
                    "            var brw: u64 = 0",
                    "            if r_lo < d.lo { brw = 1 }",
                    "            r_lo = r_lo -% d.lo",
                    "            r_hi = (r_hi -% d.hi) -% brw",
                    "            if i >= 64 { q_hi = q_hi | (u64(1) << u64(i - 64)) } else { q_lo = q_lo | (u64(1) << u64(i)) }",
                    "        }",
                    "    }",
                    "    return Q128dm { q_hi: q_hi, q_lo: q_lo, r_hi: r_hi, r_lo: r_lo }",
                    "}",
                ])
            if "q128_div" in self.helpers:
                out.extend([
                    "fn (a: Qint128).div(b: Qint128) Qint128 {",
                    '    if b.hi == 0 && b.lo == 0 { panic("quint-kova: division by zero") }',
                    '    if a.hi == (-9223372036854775807 - 1) && a.lo == 0 && b.hi == -1 && b.lo == 18446744073709551615 { panic("quint-kova: integer overflow") }',
                    "    let dm = a.abs_u128().divmod(b.abs_u128())",
                    "    let neg: bool = (a.hi < 0) != (b.hi < 0)",
                    "    return q128_from_signed_mag(neg, dm.q_hi, dm.q_lo)",
                    "}",
                ])
            if "q128_rem" in self.helpers:
                out.extend([
                    "fn (a: Qint128).rem(b: Qint128) Qint128 {",
                    '    if b.hi == 0 && b.lo == 0 { panic("quint-kova: modulo by zero") }',
                    "    if a.hi == (-9223372036854775807 - 1) && a.lo == 0 && b.hi == -1 && b.lo == 18446744073709551615 { return Qint128 { hi: 0, lo: 0 } }",
                    "    let dm = a.abs_u128().divmod(b.abs_u128())",
                    "    return q128_from_signed_mag(a.hi < 0, dm.r_hi, dm.r_lo)",
                    "}",
                ])
            if "q128_pow" in self.helpers:
                out.extend([
                    "fn (base: Qint128).pow(exp: Qint128) Qint128 {",
                    '    if exp.hi < 0 { panic("quint-kova: negative exponent") }',
                    '    if base.hi == 0 && base.lo == 0 && exp.hi == 0 && exp.lo == 0 { panic("quint-kova: 0^0 undefined") }',
                    "    var res = Qint128 { hi: 0, lo: 1 }",
                    "    if exp.hi == 0 && exp.lo == 0 { return res }",
                    "    if base.hi == 0 && base.lo == 0 { return Qint128 { hi: 0, lo: 0 } }",
                    "    if base.hi == 0 && base.lo == 1 { return res }",
                    "    if base.hi == -1 && base.lo == 18446744073709551615 {",
                    "        if (exp.lo & 1) == 0 { return res }",
                    "        return base",
                    "    }",
                    '    if exp.hi != 0 || exp.lo >= 128 { panic("quint-kova: integer overflow") }',
                    "    var b = base",
                    "    var e: u64 = exp.lo",
                    "    for e > 0 {",
                    "        if (e & 1) != 0 { res = res.mul(b) }",
                    "        e = e >> 1",
                    "        if e > 0 { b = b.mul(b) }",
                    "    }",
                    "    return res",
                    "}",
                ])
            if "q128_range_len" in self.helpers:
                out.extend([
                    "fn (lo: Qint128).range_len_or_ovf(hi: Qint128, cap: usize, inclusive: bool) i64 {",
                    "    let cmp_lh = lo.cmp(hi)",
                    "    if inclusive { if cmp_lh > 0 { return 0 } } else { if cmp_lh >= 0 { return 0 } }",
                    "    let dlo: u64 = hi.lo -% lo.lo",
                    "    var brw: u64 = 0",
                    "    if hi.lo < lo.lo { brw = 1 }",
                    "    let dhi: u64 = (u64.wrap(hi.hi) -% u64.wrap(lo.hi)) -% brw",
                    "    if dhi != 0 { return -1 }",
                    "    if inclusive {",
                    "        if dlo >= u64(cap) { return -1 }",
                    "        return i64(dlo) + 1",
                    "    }",
                    "    if dlo > u64(cap) { return -1 }",
                    "    return i64(dlo)",
                    "}",
                ])
            if "q128_digest" in self.helpers:
                out.extend([
                    "fn (v: Qint128).digest(seed: u64) u64 {",
                    "    let h: u64 = (seed ^ u64.wrap(v.hi)) *% 1099511628211",
                    "    return (h ^ v.lo) *% 1099511628211",
                    "}",
                ])
            if "q128_to_str" in self.helpers:
                out.extend([
                    "fn (v: Qint128).to_str() String {",
                    '    if v.hi == 0 && v.lo == 0 { return "0" }',
                    "    let neg: bool = v.hi < 0",
                    "    var cur = v.abs_u128()",
                    "    let ten = Q128u { hi: 0, lo: 10 }",
                    "    var rev: List<u8> = List<u8>.new()",
                    "    for cur.hi != 0 || cur.lo != 0 {",
                    "        let dm = cur.divmod(ten)",
                    "        rev->push(u8(48 + dm.r_lo))",
                    "        cur = Q128u { hi: dm.q_hi, lo: dm.q_lo }",
                    "    }",
                    "    var out: List<u8> = List<u8>.new()",
                    "    if neg { out->push(45) }",
                    "    var j: usize = rev.len()",
                    "    for j > 0 {",
                    "        j -= 1",
                    "        out->push(rev[j])",
                    "    }",
                    "    return String.from(own out)",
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
        ])
        if self.is_i128 and "q128_read" in self.helpers:
            out.extend([
                "fn (r: mut TokReader)->next_q128() Qint128 {",
                "    for r.pos < r.bytes.len() && (r.bytes[r.pos] == 32 || r.bytes[r.pos] == 10 || r.bytes[r.pos] == 13 || r.bytes[r.pos] == 9) {",
                "        r.pos += 1",
                "    }",
                '    if r.pos >= r.bytes.len() { panic("quint-kova: unexpected EOF in replay trace") }',
                "    var neg = false",
                "    if r.bytes[r.pos] == 45 {",
                "        neg = true",
                "        r.pos += 1",
                "    }",
                "    var hi: u64 = 0",
                "    var lo: u64 = 0",
                "    var digits: usize = 0",
                "    for r.pos < r.bytes.len() && r.bytes[r.pos] >= 48 && r.bytes[r.pos] <= 57 {",
                "        let d: u64 = u64(r.bytes[r.pos] - 48)",
                '        if hi >= 1844674407370955162 { panic("quint-kova: integer overflow in replay trace") }',
                "        let lo2: u64 = lo << 1",
                "        let hi2: u64 = (hi << 1) | (lo >> 63)",
                "        let lo8: u64 = lo << 3",
                "        let hi8: u64 = (hi << 3) | (lo >> 61)",
                "        let nlo1: u64 = lo8 +% lo2",
                "        var c1: u64 = 0",
                "        if nlo1 < lo8 { c1 = 1 }",
                "        let nhi1: u64 = (hi8 +% hi2) +% c1",
                '        if nhi1 < hi8 { panic("quint-kova: integer overflow in replay trace") }',
                "        let nlo2: u64 = nlo1 +% d",
                "        var c2: u64 = 0",
                "        if nlo2 < nlo1 { c2 = 1 }",
                "        let nhi2: u64 = nhi1 +% c2",
                '        if nhi2 < nhi1 { panic("quint-kova: integer overflow in replay trace") }',
                "        hi = nhi2",
                "        lo = nlo2",
                "        r.pos += 1",
                "        digits += 1",
                "    }",
                '    if digits == 0 { panic("quint-kova: invalid integer in replay trace") }',
                "    return q128_from_signed_mag(neg, hi, lo)",
                "}",
            ])
        out.extend([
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
            "small_empty", "small_eq", "small_cmp", "small_digest", "small_copy_live",
            "small_contains", "small_at", "small_head",
            "small_lookup", "small_find_key_idx", "small_has_key", "small_keys", "small_subseteq",
        })
        used_comp_cids: set[str] = set()
        for cinfo in self.reg.comp_order:
            if (
                f"{cinfo.cid}_empty" in self.helpers
                or f"{cinfo.cid}_touch" in self.helpers
                or (body_blob and re.search(rf"\b{re.escape(cinfo.kova_type)}\b", body_blob))
            ):
                used_comp_cids.add(cinfo.cid)
        slot_types = {s.ty for s in self.m.slots}
        comp_leaf_types = {lf for cinfo in self.reg.comp_order if cinfo.cid in used_comp_cids for lf in cinfo.leaves}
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
            if cinfo.cid not in used_comp_cids:
                continue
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
        if arena_top_h is not None:
            used_arena_ktys = sorted(
                {kty for slots in self.arena_level_slots.values() for kty, cnt in slots.items() if cnt > 0}
            )
            for kty in used_arena_ktys:
                zexpr = self.arena_type_zexpr[kty]
                out.extend([
                    f"fn box_ar_{kty.lower()}() List<{kty}> {{",
                    f"    var b: List<{kty}> = List<{kty}>.new()",
                    f"    b->push({zexpr})",
                    "    return b",
                    "}",
                ])
            for h in range(arena_top_h + 1):
                slots = self.arena_level_slots.get(h, {})
                afields: list[str] = []
                ainits: list[str] = []
                for kty in sorted(slots.keys()):
                    for idx in range(slots[kty]):
                        fname_ar = f"s_{kty.lower()}_{idx}"
                        afields.append(f"{fname_ar}: List<{kty}>")
                        ainits.append(f"{fname_ar}: box_ar_{kty.lower()}()")
                if h > 0:
                    afields.append(f"sub: Arena{h - 1}")
                    ainits.append(f"sub: empty_arena_{h - 1}()")
                out.append(f"struct Arena{h} {{ {', '.join(afields)} }}")
                out.append(f"fn empty_arena_{h}() Arena{h} {{ return Arena{h} {{ {', '.join(ainits)} }} }}")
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
                        inits.append(f"c{j}: {_q128_lit(0) if self._is_q128(lf) else '0'}")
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
                    if isinstance(lf, ScalarT) and not self._is_q128(lf):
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
                    if isinstance(lf, ScalarT) and not self._is_q128(lf):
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
                    if isinstance(lf, ScalarT) and not self._is_q128(lf):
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

        if f"{cid}_copy_live" in self.helpers:
            out.extend([
                f"fn (src: {kt}).copy_live_into(dst: mut {kt}) {{",
                "    dst.len = src.len",
                "    for i in 0..<src.len { dst.items[i] = src.items[i] }",
                "}",
            ])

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
                    if isinstance(lf, ScalarT) and not self._is_q128(lf):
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
                    if self._is_q128(lf):
                        out.append(f"        let rf{j}: Qint128 = r->next_q128()")
                    else:
                        out.append(f"        let rf{j}: i64 = r->next_i64()")
                    rparts.append(f"c{j}: rf{j}")
                else:
                    ch = self.reg.by_type[lf]
                    out.append(f"        let rf{j}: {ch.kova_type} = r->read_{ch.cid}()")
                    rparts.append(f"c{j}: {f'rf{j}.to_small()' if ch.has_small else f'rf{j}'}")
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
            if f"{cid}_remove_mut" in self.helpers:
                out.extend([
                    f"fn (s: mut {kt})->remove_mut(v: {rt}) {{",
                    "    for i in 0..<s.len {",
                    "        let d: i64 = s.items[i].cmp(v)",
                    "        if d == 0 {",
                    "            var j: usize = i",
                    "            for j + 1 < s.len {",
                    "                s.items[j] = s.items[j + 1]",
                    "                j += 1",
                    "            }",
                    "            s.len -= 1",
                    "            return",
                    "        }",
                    "        if d > 0 { return }",
                    "    }",
                    "}",
                ])
            if f"{cid}_exclude_mut" in self.helpers:
                out.extend([
                    f"fn (a: mut {kt})->exclude_mut(b: {kt}) {{",
                    "    var w: usize = 0",
                    "    for i in 0..<a.len {",
                    "        if b.contains(a.items[i]) == 0 {",
                    "            if w != i { a.items[w] = a.items[i] }",
                    "            w += 1",
                    "        }",
                    "    }",
                    "    a.len = w",
                    "}",
                ])
            if f"{cid}_exclude_small_mut" in self.helpers:
                out.extend([
                    f"fn (a: mut {kt})->exclude_small_mut(b: {info.small_type}) {{",
                    "    var w: usize = 0",
                    "    for i in 0..<a.len {",
                    "        if b.contains(a.items[i]) == 0 {",
                    "            if w != i { a.items[w] = a.items[i] }",
                    "            w += 1",
                    "        }",
                    "    }",
                    "    a.len = w",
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
                    "        if b.contains(a.items[i]) == 0 {",
                    "            out.items[out.len] = a.items[i]",
                    "            out.len += 1",
                    "        }",
                    "    }",
                    "    return out",
                    "}",
                ])
            if f"{cid}_intersect" in self.helpers:
                out.extend([
                    f"fn (a: {kt}).intersect(b: {kt}) {kt} {{",
                    f"    var out = empty_{cid}()",
                    "    for i in 0..<a.len {",
                    "        if b.contains(a.items[i]) != 0 {",
                    "            out.items[out.len] = a.items[i]",
                    "            out.len += 1",
                    "        }",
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
            if f"{cid}_subseteq_small" in self.helpers:
                out.extend([
                    f"fn (a: {kt}).subseteq_small(b: {info.small_type}) i64 {{",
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
            if f"{cid}_prepend_mut" in self.helpers:
                out.extend([
                    f"fn (xs: mut {kt})->prepend_mut(v: {rt}) {{",
                    f'    if xs.len >= {cap} {{ panic("{cap_msg}") }}',
                    "    var j: usize = xs.len",
                    "    for j > 0 {",
                    "        xs.items[j] = xs.items[j - 1]",
                    "        j -= 1",
                    "    }",
                    "    xs.items[0] = v",
                    "    xs.len += 1",
                    "}",
                ])
            if f"{cid}_replace_at_mut" in self.helpers:
                out.extend([
                    f"fn (xs: mut {kt})->replace_at_mut(idx: i64, v: {rt}) {{",
                    '    if idx < 0 || usize(idx) >= xs.len { panic("quint-kova: replaceAt out of bounds") }',
                    "    xs.items[usize(idx)] = v",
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
            if f"{cid}_set_mut" in self.helpers:
                out.extend([
                    f"fn (m: mut {kt})->set_row_mut(row: {rt}) {{",
                    f"    let krow = {krt} {{ {kfields} }}",
                    "    for i in 0..<m.len {",
                    "        let d: i64 = m.items[i].cmp_key(krow)",
                    "        if d == 0 {",
                    "            m.items[i] = row",
                    "            return",
                    "        }",
                    "        if d > 0 { break }",
                    "    }",
                    '    panic("quint-kova: map set on missing key")',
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
            if f"{cid}_find_key_idx" in self.helpers:
                out.extend([
                    f"fn (m: {kt}).find_key_idx(krow: {krt}) usize {{",
                    "    for i in 0..<m.len {",
                    "        let d: i64 = m.items[i].cmp_key(krow)",
                    "        if d == 0 { return i }",
                    "        if d > 0 { break }",
                    "    }",
                    '    panic("quint-kova: map get on missing key")',
                    "}",
                ])
            if f"{cid}_has_key" in self.helpers:
                out.extend([
                    f"fn (m: {kt}).has_key(krow: {krt}) i64 {{",
                    "    for i in 0..<m.len {",
                    "        let d: i64 = m.items[i].cmp_key(krow)",
                    "        if d == 0 { return 1 }",
                    "        if d > 0 { return 0 }",
                    "    }",
                    "    return 0",
                    "}",
                ])
            if f"{cid}_keys" in self.helpers:
                item_kfields = ", ".join(f"c{j}: m.items[i].c{j}" for j in range(info.key_leaf_count)) or "unit: 0"
                cap_chk = [f'    if m.len > {kinfo.top_cap} {{ panic("{self._cap_msg(kinfo)}") }}'] if cap > kinfo.top_cap else []
                out.extend([
                    f"fn (m: {kt}).keys() {kst} {{",
                    *cap_chk,
                    f"    var out = empty_{kinfo.cid}()",
                    f"    for i in 0..<m.len {{ out.items[i] = {krt} {{ {item_kfields} }} }}",
                    "    out.len = m.len",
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
            if f"{cid}_small_copy_live" in self.helpers:
                out.extend([
                    f"fn (src: {st}).copy_live_into(dst: mut {st}) {{",
                    "    dst.len = src.len",
                    "    for i in 0..<src.len { dst.items[i] = src.items[i] }",
                    "}",
                ])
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
            if f"{cid}_small_eq_top" in self.helpers:
                out.extend([
                    f"fn (a: {st}).eq_top(b: {kt}) bool {{",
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
                        if isinstance(lf, ScalarT) and not self._is_q128(lf):
                            out.append(f"        h = (h ^ u64.wrap(x.items[i].c{j})) *% 1099511628211")
                        else:
                            out.append(f"        h = x.items[i].c{j}.digest(h)")
                    out.extend(["    }", "    return h", "}"])
                else:
                    out.append(f"fn (x: {st}).digest(seed: u64) u64 {{ return (seed ^ u64(x.len)) *% 1099511628211 }}")
            if info.kind == "set":
                if f"{cid}_small_contains" in self.helpers:
                    out.extend([
                        f"fn (s: {st}).contains(v: {rt}) i64 {{",
                        "    for i in 0..<s.len {",
                        "        let d: i64 = s.items[i].cmp(v)",
                        "        if d == 0 { return 1 }",
                        "        if d > 0 { return 0 }",
                        "    }",
                        "    return 0",
                        "}",
                    ])
                if f"{cid}_small_at" in self.helpers:
                    out.extend([
                        f"fn (s: {st}).at(idx: i64) {rt} {{",
                        '    if idx < 0 || usize(idx) >= s.len { panic("quint-kova: set index out of bounds") }',
                        "    return s.items[usize(idx)]",
                        "}",
                    ])
                if f"{cid}_small_subseteq" in self.helpers:
                    out.extend([
                        f"fn (a: {st}).subseteq(b: {st}) i64 {{",
                        "    for i in 0..<a.len {",
                        "        if b.contains(a.items[i]) == 0 { return 0 }",
                        "    }",
                        "    return 1",
                        "}",
                    ])
                if f"{cid}_small_subseteq_top" in self.helpers:
                    out.extend([
                        f"fn (a: {st}).subseteq_top(b: {kt}) i64 {{",
                        "    for i in 0..<a.len {",
                        "        if b.contains(a.items[i]) == 0 { return 0 }",
                        "    }",
                        "    return 1",
                        "}",
                    ])
            elif info.kind == "list":
                if f"{cid}_small_at" in self.helpers:
                    out.extend([
                        f"fn (xs: {st}).at(idx: i64) {rt} {{",
                        '    if idx < 0 || usize(idx) >= xs.len { panic("quint-kova: list index out of bounds") }',
                        "    return xs.items[usize(idx)]",
                        "}",
                    ])
                if f"{cid}_small_head" in self.helpers:
                    out.extend([
                        f"fn (xs: {st}).head() {rt} {{",
                        '    if xs.len == 0 { panic("quint-kova: head on empty list") }',
                        "    return xs.items[0]",
                        "}",
                    ])
            else:
                assert info.key_set_cid is not None
                kinfo = self.reg.by_cid[info.key_set_cid]
                krt = kinfo.row_type
                kst = kinfo.kova_type
                if f"{cid}_small_lookup" in self.helpers:
                    out.extend([
                        f"fn (m: {st}).lookup(krow: {krt}) {rt} {{",
                        "    for i in 0..<m.len {",
                        "        let d: i64 = m.items[i].cmp_key(krow)",
                        "        if d == 0 { return m.items[i] }",
                        "        if d > 0 { break }",
                        "    }",
                        '    panic("quint-kova: map get on missing key")',
                        "}",
                    ])
                if f"{cid}_small_find_key_idx" in self.helpers:
                    out.extend([
                        f"fn (m: {st}).find_key_idx(krow: {krt}) usize {{",
                        "    for i in 0..<m.len {",
                        "        let d: i64 = m.items[i].cmp_key(krow)",
                        "        if d == 0 { return i }",
                        "        if d > 0 { break }",
                        "    }",
                        '    panic("quint-kova: map get on missing key")',
                        "}",
                    ])
                if f"{cid}_small_has_key" in self.helpers:
                    out.extend([
                        f"fn (m: {st}).has_key(krow: {krt}) i64 {{",
                        "    for i in 0..<m.len {",
                        "        let d: i64 = m.items[i].cmp_key(krow)",
                        "        if d == 0 { return 1 }",
                        "        if d > 0 { return 0 }",
                        "    }",
                        "    return 0",
                        "}",
                    ])
                if f"{cid}_small_keys" in self.helpers:
                    item_kfields = ", ".join(f"c{j}: m.items[i].c{j}" for j in range(info.key_leaf_count)) or "unit: 0"
                    cap_chk = [f'    if m.len > {kinfo.top_cap} {{ panic("{self._cap_msg(kinfo)}") }}'] if icap > kinfo.top_cap else []
                    out.extend([
                        f"fn (m: {st}).keys() {kst} {{",
                        *cap_chk,
                        f"    var out = empty_{kinfo.cid}()",
                        f"    for i in 0..<m.len {{ out.items[i] = {krt} {{ {item_kfields} }} }}",
                        "    out.len = m.len",
                        "    return out",
                        "}",
                    ])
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
            if f"{cid}_copy_to_small_into" in self.helpers:
                out.extend([
                    f"fn (x: {kt}).copy_to_small_into(dst: mut {st}) {{",
                    f'    if x.len > {icap} {{ panic("quint-kova: nested map/collection capacity exceeded") }}',
                    "    dst.len = x.len",
                    "    for i in 0..<x.len { dst.items[i] = x.items[i] }",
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
            if f"{cid}_copy_small_into" in self.helpers:
                out.extend([
                    f"fn (x: {st}).copy_small_into(dst: mut {kt}) {{",
                    f'    if x.len > {cap} {{ panic("{cap_msg}") }}',
                    "    dst.len = x.len",
                    "    for i in 0..<x.len { dst.items[i] = x.items[i] }",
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
                "    if !skip_init_match && !cur.matches_init(__AR_BP0__) {",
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
            "    __AR_BOX_DECL__",
            *init_check,
            "    if !cur.invariants() {",
            '        try stdout::print("REPLAY FAIL init invariant false\\n", io)',
            "        return 1",
            "    }",
            "    var matched_transitions: usize = 0",
            f"    var hits: [{n_step_leaves}]u64 = [{n_step_leaves}]u64.filled(0)",
            "    for step in 1..<count {",
            "        let target = rd->read_encoded_state()",
            "        let code: i64 = cur.matches_step(target__AR_BPN__)",
            "        if code < 0 {",
            '            try stdout::print("REPLAY FAIL missing transition at step=${step}\\n", io)',
            "            return 1",
            "        }",
            "        hits[usize(code)] += 1",
            "        if target.first_failed_invariant(__AR_BL0__) >= 0 {",
            '            try stdout::print("REPLAY FAIL invariant false at step=${step}\\n", io)',
            "            return 1",
            "        }",
            "        cur = target",
            "        matched_transitions += 1",
            "    }",
            "    if expect_terminal {",
            "        if cur.has_enabled_step(__AR_BP0__) {",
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
                "            if s.check_obs(obs_target__AR_BLN__) {",
                "                let oname = observation_name(obs_target)",
                '                try stdout::print("OBSERVED name=${oname} idx=${obs_target} runs=${runs} steps=${steps} stopped=${terminal_traces}\\n", io)',
                "                return 0",
                "            }",
                "        } else if check_all_obs {",
                f"            for qi in 0..<{n_obs} {{ if !obs_seen[qi] && s.check_obs(qi__AR_BLN__) {{ obs_seen[qi] = true }} }}",
                "        }",
            ]
            if n_obs > 0
            else []
        )
        obs_step_check = (
            [
                f"            if obs_target < {n_obs} {{",
                "                if s.check_obs(obs_target__AR_BLN__) {",
                "                    let oname = observation_name(obs_target)",
                '                    try stdout::print("OBSERVED name=${oname} idx=${obs_target} runs=${runs} steps=${steps} stopped=${terminal_traces}\\n", io)',
                "                    return 0",
                "                }",
                "            } else if check_all_obs {",
                f"                for qi in 0..<{n_obs} {{ if !obs_seen[qi] && s.check_obs(qi__AR_BLN__) {{ obs_seen[qi] = true }} }}",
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
        if init_is_det and step_mutates:
            self._line(buf, 0, "fn (src: State).copy_live_into(dst: mut State) {")
            for slot in self.m.slots:
                if isinstance(slot.ty, ScalarT):
                    self._line(buf, 1, f"dst.s{slot.index} = src.s{slot.index}")
                else:
                    cinfo = self.reg.register_container(slot.ty)
                    if cinfo.top_bytes >= LARGE_BYTES:
                        self.helpers.add(f"{cinfo.cid}_copy_live")
                        self._line(buf, 1, f"src.s{slot.index}.copy_live_into(mut dst.s{slot.index})")
                    else:
                        self._line(buf, 1, f"dst.s{slot.index} = src.s{slot.index}")
            self._line(buf, 0, "}")
        init_tree = self.m.init_tree
        i_uses_rng, i_uses_picks, _, _ = analyze_tree_usage(init_tree, self.m.folds, self.m.helpers)
        nd_icargs: list[str] = []
        if i_uses_rng[init_tree.root]:
            nd_icargs.append("mut rng")
        if len(init_tree.pick_names) > 0 and i_uses_picks[init_tree.root]:
            nd_icargs.append(f"[{len(init_tree.pick_names)}]i64.filled(0)")
        nd_init_call = f"s->init_tree_{init_tree.root}({', '.join(nd_icargs)}{self._ar_path_arg_tok(bool(nd_icargs), to_leaf=True, box=True)})"
        init_pre_loop = (
            ["    let init_snap = init_state()", "    var s = zero_state()"]
            if (init_is_det and step_mutates)
            else (["    let s = init_state()"] if init_is_det else [])
        )
        init_in_loop = (
            ["        init_snap.copy_live_into(mut s)"]
            if (init_is_det and step_mutates)
            else (
                []
                if init_is_det
                else [
                    "        var s = zero_state()",
                    f'        if !{nd_init_call} {{ panic("quint-kova: disabled init") }}',
                ]
            )
        )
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
            "    __AR_BOX_DECL__",
            *init_pre_loop,
            "    for sample_idx in 0..<max_samples {",
            "        runs += 1",
            *init_in_loop,
            "        if !no_invariant {",
            "            let failed_i = s.first_failed_invariant(__AR_BL0__)",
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
            f"            var chosen: i64 = s{step_sim_op}step_sim(mut rng__AR_BLN__)",
            "            if chosen < 0 {",
            "                if eff_allow_terminal {",
            "                    terminal_traces += 1",
            "                    break",
            "                }",
            "                var recovered = false",
            "                if s.has_enabled_step(__AR_BP0__) {",
            f"                    for _ in 0..<{self.max_deadlock_retries} {{",
            "                        attempted += 1",
            f"                        let rch: i64 = s{step_sim_op}step_sim(mut rng__AR_BLN__)",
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
            "                let failed_i = s.first_failed_invariant(__AR_BL0__)",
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
            self._line(body, 1, "__AR_LBOX_DECL__")
            icargs: list[str] = []
            if len(init_tree.pick_names) > 0 and i_uses_picks[init_tree.root]:
                icargs.append(f"[{len(init_tree.pick_names)}]i64.filled(0)")
            self._line(
                body,
                1,
                f'if !s->init_tree_{init_tree.root}({", ".join(icargs)}{self._ar_arg_tok(bool(icargs), box=True)}) {{ panic("quint-kova: disabled init") }}',
            )
            self._line(body, 1, "return s")
            self._line(body, 0, "}")
        else:
            self._emit_match_tree("init", init_tree, is_init=True, buf=body)
            ir_param = "rng: mut Rng" if i_uses_rng[init_tree.root] else "_: mut Rng"
            self._line(body, 0, f"fn State.init_state_sim({ir_param}) State {{")
            self._line(body, 1, "var s = zero_state()")
            self._line(body, 1, "__AR_LBOX_DECL__")
            icargs = []
            if i_uses_rng[init_tree.root]:
                icargs.append("mut rng")
            if len(init_tree.pick_names) > 0 and i_uses_picks[init_tree.root]:
                icargs.append(f"[{len(init_tree.pick_names)}]i64.filled(0)")
            self._line(
                body,
                1,
                f'if !s->init_tree_{init_tree.root}({", ".join(icargs)}{self._ar_arg_tok(bool(icargs), box=True)}) {{ panic("quint-kova: disabled init") }}',
            )
            self._line(body, 1, "return s")
            self._line(body, 0, "}")
            self._line(body, 0, "fn (target: State).matches_init(__AR_PP0__) bool {")
            mcargs = [f"[{len(init_tree.pick_names)}]i64.filled(0)"] if (len(init_tree.pick_names) > 0 and i_uses_picks[init_tree.root]) else []
            self._line(body, 1, f"return target.match_init_tree_{init_tree.root}({', '.join(mcargs)}{self._ar_path_arg_tok(bool(mcargs))})")
            self._line(body, 0, "}")

        # Step tree + wrappers
        step_tree = self.m.step_tree
        s_uses_rng, s_uses_picks, _, _ = analyze_tree_usage(step_tree, self.m.folds, self.m.helpers)
        s_mut = self._emit_sim_tree("step", step_tree, is_init=False, buf=body)
        self._emit_match_tree("step", step_tree, is_init=False, buf=body)
        self._emit_enabled_tree("step", step_tree, buf=body)

        sr_param = "rng: mut Rng" if s_uses_rng[step_tree.root] else "_: mut Rng"
        if s_mut[step_tree.root]:
            self._line(body, 0, f"fn (s: mut State)->step_sim({sr_param}__AR_PN__) i64 {{")
        else:
            self._line(body, 0, f"fn (s: State).step_sim({sr_param}__AR_PN__) i64 {{")
        scargs: list[str] = []
        if s_uses_rng[step_tree.root]:
            scargs.append("mut rng")
        if len(step_tree.pick_names) > 0 and s_uses_picks[step_tree.root]:
            scargs.append(f"[{len(step_tree.pick_names)}]i64.filled(0)")
        step_root_op = "->" if s_mut[step_tree.root] else "."
        self._line(body, 1, f"return s{step_root_op}step_tree_{step_tree.root}({', '.join(scargs)}{self._ar_arg_tok(bool(scargs))})")
        self._line(body, 0, "}")

        self._line(body, 0, "fn (cur: State).matches_step(target: State__AR_PPN__) i64 {")
        smcargs = ["target"]
        if len(step_tree.pick_names) > 0 and s_uses_picks[step_tree.root]:
            smcargs.append(f"[{len(step_tree.pick_names)}]i64.filled(0)")
        self._line(body, 1, f"return cur.match_step_tree_{step_tree.root}({', '.join(smcargs)}__AR_PAN__)")
        self._line(body, 0, "}")

        self._line(body, 0, "fn (cur: State).has_enabled_step(__AR_PP0__) bool {")
        secargs = [f"[{len(step_tree.pick_names)}]i64.filled(0)"] if (len(step_tree.pick_names) > 0 and s_uses_picks[step_tree.root]) else []
        self._line(body, 1, f"return cur.enabled_step_tree_{step_tree.root}({', '.join(secargs)}{self._ar_path_arg_tok(bool(secargs))})")
        self._line(body, 0, "}")

        self._emit_state_methods(body)

        # Named tests
        cinit_n = 0
        dir_n = 0
        texp_n = 0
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
                and not any(st.kind == "nondet_init_branch" for st in groups[0][0])
            )
            group_fn_lists: list[tuple[bool, list[str]]] = []
            c_global = 0
            for grp in groups:
                has_nondet_init = any(st.kind == "nondet_init_branch" for cs in grp for st in cs)
                g_fns: list[str] = []
                for case_steps in grp:
                    base_name = run_fn if simple_single else f"{run_fn}_c{c_global}"
                    c_global += 1
                    g_fns.append(base_name)
                    ret_ty = "bool" if simple_single else "i64"
                    pass_ret = "true" if simple_single else "1"
                    fail_ret = "false" if simple_single else "2"
                    has_fail_act = any(st.kind == "fail_action" for st in case_steps[1:])
                    t_box_decl = "__AR_BOX_DECL__" if has_fail_act else "__AR_LBOX_DECL__"
                    t_leaf_arg = "__AR_BL0__" if has_fail_act else "__AR_B0__"
                    self._line(body, 0, f"fn {base_name}(check_invs: bool) {ret_ty} {{")
                    self._line(body, 1, t_box_decl)
                    has_trailing = len(case_steps) > 1
                    if case_steps[0].kind == "init":
                        kw = (
                            "var"
                            if any(
                                st.kind in ("action", "init", "custom_init", "nondet_init_branch")
                                for st in case_steps[1:]
                            )
                            else "let"
                        )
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
                            self._line(body, 1, f"if !s->{cname}({t_leaf_arg}) {{ return 0 }}")
                        elif dt.expect_fail and has_trailing:
                            self._line(
                                body, 1, f'if !s->{cname}({t_leaf_arg}) {{ panic("quint-kova: prior step failed before .fail()") }}'
                            )
                        elif dt.expect_fail and not has_trailing:
                            self._line(body, 1, f"if !s->{cname}({t_leaf_arg}) {{ return {pass_ret} }}")
                        else:
                            self._line(body, 1, f"if !s->{cname}({t_leaf_arg}) {{ return {fail_ret} }}")
                    self._line(body, 1, f"if check_invs && s.first_failed_invariant({t_leaf_arg}) >= 0 {{ return {fail_ret} }}")

                    for s_idx, st in enumerate(case_steps[1:], start=1):
                        is_last = s_idx == len(case_steps) - 1
                        if st.kind == "init":
                            self._line(body, 1, "s = init_state()")
                            self._line(body, 1, f"if check_invs && s.first_failed_invariant({t_leaf_arg}) >= 0 {{ return {fail_ret} }}")
                        elif st.kind in ("custom_init", "nondet_init_branch"):
                            ci_plan2: Plan = st.payload
                            cname2 = cinit_cache.get(ci_plan2)
                            if cname2 is None:
                                cname2 = f"custom_init_{cinit_n}"
                                cinit_n += 1
                                self._emit_leaf_plan_fn(cname2, ci_plan2, 0, False, True, extra_fns)
                                cinit_cache[ci_plan2] = cname2
                            self._line(body, 1, "s = zero_state()")
                            if st.kind == "nondet_init_branch":
                                self._line(body, 1, f"if !s->{cname2}({t_leaf_arg}) {{ return 0 }}")
                            elif dt.expect_fail and (not is_last or st.from_reps):
                                self._line(
                                    body,
                                    1,
                                    f'if !s->{cname2}({t_leaf_arg}) {{ panic("quint-kova: prior step failed before .fail()") }}',
                                )
                            elif dt.expect_fail and is_last:
                                self._line(body, 1, f"if !s->{cname2}({t_leaf_arg}) {{ return {pass_ret} }}")
                            else:
                                self._line(body, 1, f"if !s->{cname2}({t_leaf_arg}) {{ return {fail_ret} }}")
                            self._line(body, 1, f"if check_invs && s.first_failed_invariant({t_leaf_arg}) >= 0 {{ return {fail_ret} }}")
                        elif st.kind == "action":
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
                                    f'if !s->{wname}({t_leaf_arg}) {{ panic("quint-kova: prior step failed before .fail()") }}',
                                )
                            elif dt.expect_fail and is_last:
                                self._line(body, 1, f"if !s->{wname}({t_leaf_arg}) {{ return {pass_ret} }}")
                            else:
                                self._line(body, 1, f"if !s->{wname}({t_leaf_arg}) {{ return {fail_ret} }}")
                            self._line(body, 1, f"if check_invs && s.first_failed_invariant({t_leaf_arg}) >= 0 {{ return {fail_ret} }}")
                        elif st.kind == "fail_action":
                            ftree: ActionTree = st.payload
                            dkey = (True, ftree)
                            wname = dir_cache.get(dkey)
                            if wname is None:
                                wname = self._emit_directed_tree(f"dirf_{dir_n}", ftree, True, extra_fns)
                                dir_n += 1
                                dir_cache[dkey] = wname
                            if dt.expect_fail:
                                self._line(body, 1, f"if !s.{wname}(__AR_BP0__) {{ return {pass_ret} }}")
                            else:
                                self._line(body, 1, f"if !s.{wname}(__AR_BP0__) {{ return {fail_ret} }}")
                        elif st.kind == "expect":
                            exp_fn = f"test_exp_{texp_n}"
                            texp_n += 1
                            self._reset_ctx(arena_active=True)
                            ebody: list[str] = []
                            ev = self._emit_expr(st.payload, ebody, 1, "s")
                            self._line(ebody, 1, f"return {ev}")
                            e_uses_ar = self._finalize_root_fn_arena(ebody)
                            e_recv = "s" if st.payload.has_slot else "_"
                            e_ar_p = self._ar_param_tok(False, e_uses_ar)
                            self._line(extra_fns, 0, f"fn ({e_recv}: State).{exp_fn}({e_ar_p}) i64 {{")
                            extra_fns.extend(ebody)
                            self._line(extra_fns, 0, "}")
                            if dt.expect_fail:
                                self._line(
                                    body,
                                    1,
                                    f'if s.{exp_fn}({t_leaf_arg}) == 0 {{ panic("quint-kova: expect failed inside .fail() test") }}',
                                )
                            else:
                                self._line(body, 1, f"if s.{exp_fn}({t_leaf_arg}) == 0 {{ return {fail_ret} }}")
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

        self._emit_replay_and_cli(body, test_fns)

        # Finalize height-stratified Arena (helpers/folds < leaf_h < path_h) and resolve all placeholders.
        max_hf_h = max(self.arena_level_slots.keys()) if self.arena_level_slots else -1
        leaf_h: int | None
        if self._root_arena_slots:
            leaf_h = max_hf_h + 1
            self.arena_level_slots[leaf_h] = dict(self._root_arena_slots)
        elif max_hf_h >= 0:
            leaf_h = max_hf_h
        else:
            leaf_h = None

        path_h: int | None
        if self._path_arena_slots:
            path_h = (leaf_h + 1) if leaf_h is not None else 0
            self.arena_level_slots[path_h] = dict(self._path_arena_slots)
        else:
            path_h = leaf_h
        arena_top_h = path_h

        extra_fns = self._resolve_root_arena_lines(extra_fns, leaf_h, path_h)
        body = self._resolve_root_arena_lines(body, leaf_h, path_h)

        rng_used = (
            (not init_is_det and i_uses_rng[init_tree.root])
            or s_uses_rng[step_tree.root]
            or ("pick1" in self.helpers)
            or ("pick_cursor" in self.helpers)
        )
        body_blob = "\n".join(self.helper_fold_lines + extra_fns + body)
        preamble = self._emit_runtime_preamble(
            rng_used=rng_used,
            body_blob=body_blob,
            arena_top_h=arena_top_h,
        )

        raw_pkg = "".join(ch.lower() if ch.isalnum() else "_" for ch in self.m.module_name)
        safe_pkg = "_".join(part for part in raw_pkg.split("_") if part) or "model"
        if safe_pkg[0].isdigit():
            safe_pkg = f"m_{safe_pkg}"
        kova_toml = f'name = "{safe_pkg}_qk"\nversion = "0.1.0"\n'
        full_main = "\n".join(preamble + self.helper_fold_lines + extra_fns + body) + "\n"
        full_test = "\n".join(test_file_lines) + "\n"
        return kova_toml, full_main, full_test

    def emit_package(self, out_dir: pathlib.Path) -> None:
        kova_toml, full_main, full_test = self.build_sources()
        (out_dir / "src").mkdir(parents=True, exist_ok=True)
        (out_dir / "kova.toml").write_text(kova_toml, "utf-8")
        (out_dir / "src/main.kova").write_text(full_main, "utf-8")
        (out_dir / "src/model.test.kova").write_text(full_test, "utf-8")
