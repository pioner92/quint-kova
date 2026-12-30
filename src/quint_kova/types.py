"""Unified recursive structural type system, TypeRegistry, and typed IR nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any, Sequence, Union

from . import (
    DEFAULT_INNER_LIST_CAP,
    DEFAULT_INNER_SET_CAP,
    DEFAULT_LIST_CAP,
    DEFAULT_MAP_CAP,
    DEFAULT_MAX_CONTAINER_BYTES,
    DEFAULT_NESTED_MAP_CAP,
    DEFAULT_SET_CAP,
)


class Unsupported(Exception):
    """Raised before backend selection when a model uses an unsupported construct."""


class LoweringError(Exception):
    """Raised when an internal lowering invariant fails after pre-validation."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise Unsupported(msg)


# ---- Unified Recursive Structural Types ----


@dataclass(frozen=True)
class ScalarT:
    kind: str  # "int" | "bool" | "str"


@dataclass(frozen=True)
class RecT:
    """Closed record type (arbitrary recursive field types, sorted by field name)."""

    fields: tuple[tuple[str, "ValT"], ...]


@dataclass(frozen=True)
class TupT:
    """Closed tuple type (0-indexed positional items; empty () is unit)."""

    items: tuple["ValT", ...]


@dataclass(frozen=True)
class SumT:
    """Closed algebraic sum type (sorted by tag name; 1-based #tag + #case:<tag>)."""

    cases: tuple[tuple[str, "ValT"], ...]

    def tag_index(self, tag: str) -> int:
        for i, (t, _) in enumerate(self.cases, start=1):
            if t == tag:
                return i
        raise Unsupported(f"unknown sum variant tag: {tag}")

    def case_type(self, tag: str) -> "ValT":
        for t, ty in self.cases:
            if t == tag:
                return ty
        raise Unsupported(f"unknown sum variant tag: {tag}")


@dataclass(frozen=True)
class SetT:
    elem: "ValT | None"  # None = polymorphic empty Set()


@dataclass(frozen=True)
class ListT:
    elem: "ValT | None"  # None = polymorphic empty List()


@dataclass(frozen=True)
class MapT:
    key: "ValT | None"  # None = polymorphic empty Map()
    val: "ValT | None"  # None = polymorphic empty Map()


LeafT = Union[ScalarT, SetT, ListT, MapT]
ValT = Union[ScalarT, RecT, TupT, SumT, SetT, ListT, MapT]


@dataclass(frozen=True)
class CompoundRefT:
    """Internal IR type for a multi-leaf compound struct result (compound_ite / helper / fold / map_lookup)."""

    schema: ValT


ExprT = Union[LeafT, CompoundRefT]

INT_T = ScalarT("int")
BOOL_T = ScalarT("bool")
STR_T = ScalarT("str")
UNIT_T = TupT(())
EMPTY_SET_T = SetT(None)
EMPTY_LIST_T = ListT(None)
EMPTY_MAP_T = MapT(None, None)


def is_concrete_type(t: ValT | None) -> bool:
    if t is None:
        return False
    if isinstance(t, ScalarT):
        return True
    if isinstance(t, SetT):
        return t.elem is not None and is_concrete_type(t.elem)
    if isinstance(t, ListT):
        return t.elem is not None and is_concrete_type(t.elem)
    if isinstance(t, MapT):
        return (
            t.key is not None
            and t.val is not None
            and is_concrete_type(t.key)
            and is_concrete_type(t.val)
        )
    if isinstance(t, RecT):
        return all(is_concrete_type(sub) for _, sub in t.fields)
    if isinstance(t, TupT):
        return all(is_concrete_type(sub) for sub in t.items)
    if isinstance(t, SumT):
        return all(is_concrete_type(sub) for _, sub in t.cases)
    return False


def container_depth(t: ValT) -> int:
    """Return max nesting depth of containers inside t (0 for scalars/flat compounds)."""
    if isinstance(t, ScalarT):
        return 0
    if isinstance(t, RecT):
        return max((container_depth(sub) for _, sub in t.fields), default=0)
    if isinstance(t, TupT):
        return max((container_depth(sub) for sub in t.items), default=0)
    if isinstance(t, SumT):
        return max((container_depth(sub) for _, sub in t.cases), default=0)
    if isinstance(t, (SetT, ListT)):
        return 1 + (container_depth(t.elem) if t.elem is not None else 0)
    if isinstance(t, MapT):
        kd = container_depth(t.key) if t.key is not None else 0
        vd = container_depth(t.val) if t.val is not None else 0
        return 1 + max(kd, vd)
    return 0


def contains_list_type(t: ValT) -> bool:
    """Return True iff t contains any ListT at any nesting depth."""
    if isinstance(t, ListT):
        return True
    if isinstance(t, ScalarT):
        return False
    if isinstance(t, SetT):
        return t.elem is not None and contains_list_type(t.elem)
    if isinstance(t, MapT):
        return (t.key is not None and contains_list_type(t.key)) or (
            t.val is not None and contains_list_type(t.val)
        )
    if isinstance(t, RecT):
        return any(contains_list_type(sub) for _, sub in t.fields)
    if isinstance(t, TupT):
        return any(contains_list_type(sub) for sub in t.items)
    if isinstance(t, SumT):
        return any(contains_list_type(sub) for _, sub in t.cases)
    return False


def val_leaves(t: ValT) -> tuple[LeafT, ...]:
    """Flatten compound RecT/TupT/SumT into its canonical leaf tuple of LeafTs."""
    if isinstance(t, (ScalarT, SetT, ListT, MapT)):
        return (t,)
    if isinstance(t, RecT):
        out: list[LeafT] = []
        for _, sub in t.fields:
            out.extend(val_leaves(sub))
        return tuple(out)
    if isinstance(t, TupT):
        out = []
        for sub in t.items:
            out.extend(val_leaves(sub))
        return tuple(out)
    if isinstance(t, SumT):
        out = [INT_T]
        for _, sub in t.cases:
            out.extend(val_leaves(sub))
        return tuple(out)
    raise Unsupported(f"unexpected ValT: {t}")


def val_leaf_paths(t: ValT, prefix: tuple[str, ...] = ()) -> tuple[tuple[tuple[str, ...], LeafT], ...]:
    if isinstance(t, (ScalarT, SetT, ListT, MapT)):
        return ((prefix, t),)
    if isinstance(t, RecT):
        out: list[tuple[tuple[str, ...], LeafT]] = []
        for k, sub in t.fields:
            out.extend(val_leaf_paths(sub, prefix + (k,)))
        return tuple(out)
    if isinstance(t, TupT):
        out = []
        for i, sub in enumerate(t.items):
            out.extend(val_leaf_paths(sub, prefix + (f"#{i}",)))
        return tuple(out)
    if isinstance(t, SumT):
        out = [(prefix + ("#tag",), INT_T)]
        for tag, sub in t.cases:
            out.extend(val_leaf_paths(sub, prefix + (f"#case:{tag}",)))
        return tuple(out)
    raise Unsupported(f"unexpected ValT: {t}")


def val_type_to_json(t: ValT | None) -> dict[str, Any]:
    if t is None:
        return {"kind": "unknown"}
    if isinstance(t, ScalarT):
        return {"kind": "scalar", "scalar": t.kind}
    if isinstance(t, SetT):
        return {"kind": "set", "elem": val_type_to_json(t.elem)}
    if isinstance(t, ListT):
        return {"kind": "list", "elem": val_type_to_json(t.elem)}
    if isinstance(t, MapT):
        return {"kind": "map", "key": val_type_to_json(t.key), "val": val_type_to_json(t.val)}
    if isinstance(t, RecT):
        return {
            "kind": "rec",
            "fields": [{"name": k, "type": val_type_to_json(sub)} for k, sub in t.fields],
        }
    if isinstance(t, TupT):
        return {"kind": "tup", "items": [val_type_to_json(sub) for sub in t.items]}
    if isinstance(t, SumT):
        return {
            "kind": "sum",
            "cases": [{"tag": tag, "type": val_type_to_json(sub)} for tag, sub in t.cases],
        }
    raise Unsupported(f"cannot serialize ValT: {t}")


def unify_val_type(a: ValT, b: ValT) -> ValT | None:
    if a == b:
        return a
    if isinstance(a, ScalarT) and isinstance(b, ScalarT):
        return a if a.kind == b.kind else None
    if isinstance(a, SetT) and isinstance(b, SetT):
        if a.elem is None:
            return b
        if b.elem is None:
            return a
        ue = unify_val_type(a.elem, b.elem)
        return SetT(ue) if ue is not None else None
    if isinstance(a, ListT) and isinstance(b, ListT):
        if a.elem is None:
            return b
        if b.elem is None:
            return a
        ue = unify_val_type(a.elem, b.elem)
        return ListT(ue) if ue is not None else None
    if isinstance(a, MapT) and isinstance(b, MapT):
        if a.key is None and a.val is None:
            return b
        if b.key is None and b.val is None:
            return a
        if a.key is None or b.key is None or a.val is None or b.val is None:
            return None
        uk = unify_val_type(a.key, b.key)
        uv = unify_val_type(a.val, b.val)
        return MapT(uk, uv) if uk is not None and uv is not None else None
    if isinstance(a, RecT) and isinstance(b, RecT):
        if len(a.fields) != len(b.fields):
            return None
        out_f: list[tuple[str, ValT]] = []
        for (ka, sa), (kb, sb) in zip(a.fields, b.fields):
            if ka != kb:
                return None
            u = unify_val_type(sa, sb)
            if u is None:
                return None
            out_f.append((ka, u))
        return RecT(tuple(out_f))
    if isinstance(a, TupT) and isinstance(b, TupT):
        if len(a.items) != len(b.items):
            return None
        out_i: list[ValT] = []
        for sa, sb in zip(a.items, b.items):
            u = unify_val_type(sa, sb)
            if u is None:
                return None
            out_i.append(u)
        return TupT(tuple(out_i))
    if isinstance(a, SumT) and isinstance(b, SumT):
        if len(a.cases) != len(b.cases):
            return None
        out_c: list[tuple[str, ValT]] = []
        for (ta, sa), (tb, sb) in zip(a.cases, b.cases):
            if ta != tb:
                return None
            u = unify_val_type(sa, sb)
            if u is None:
                return None
            out_c.append((ta, u))
        return SumT(tuple(out_c))
    return None


def effective_set_cap(set_cap: int, elem: ValT | None) -> int:
    """Scalar Set uses set_cap; compound/nested Set caps at min(set_cap, 64)."""
    if elem is None or isinstance(elem, ScalarT):
        return set_cap
    return min(set_cap, 64)


# ---- Bottom-Up Topological TypeRegistry with Stack-Safe Adaptive Capacities ----


@dataclass
class ContainerInfo:
    cid: str  # e.g. "set_0", "list_0", "map_0"
    kind: str  # "set" | "list" | "map"
    ty: LeafT
    kova_type: str  # e.g. "Set0", "List0", "Map0"
    row_type: str  # e.g. "Set0Row", "List0Row", "Map0Row"
    leaves: tuple[LeafT, ...]  # element leaves (for map: key_leaves + val_leaves)
    key_leaf_count: int  # >0 only for map
    key_set_cid: str | None  # cid of SetT(key) for map
    depth: int  # 0 = holds only flat scalars/compounds; >=1 = holds nested containers
    top_cap: int
    inner_cap: int
    has_small: bool  # True iff inner_cap < top_cap (used when embedded inside another container)
    small_type: str  # e.g. "Set0Small"
    row_bytes: int
    top_bytes: int
    inner_bytes: int


@dataclass
class CompoundInfo:
    cid: str  # e.g. "comp_0"
    ty: ValT
    kova_type: str  # e.g. "Comp0"
    leaves: tuple[LeafT, ...]


def _pick_cap(ceil: int, candidates: Sequence[int], row_bytes: int, max_bytes: int, floor: int) -> int:
    """Pick largest capacity <= ceil keeping 8 + cap * row_bytes <= max_bytes."""
    eff_ceil = max(1, ceil)
    uniq = sorted({c for c in candidates if 1 <= c <= eff_ceil} | {eff_ceil}, reverse=True)
    eff_floor = min(eff_ceil, max(1, floor))
    for c in uniq:
        if c < eff_floor:
            continue
        if 8 + c * row_bytes <= max_bytes:
            return c
    return eff_floor


class TypeRegistry:
    """Bottom-up topological registry of all concrete container & compound struct types."""

    def __init__(
        self,
        set_cap: int = DEFAULT_SET_CAP,
        list_cap: int = DEFAULT_LIST_CAP,
        map_cap: int = DEFAULT_MAP_CAP,
        nested_map_cap: int = DEFAULT_NESTED_MAP_CAP,
        inner_set_cap: int = DEFAULT_INNER_SET_CAP,
        inner_list_cap: int = DEFAULT_INNER_LIST_CAP,
        max_container_bytes: int = DEFAULT_MAX_CONTAINER_BYTES,
        int_width: int = 64,
    ) -> None:
        if inner_set_cap > set_cap:
            raise ValueError(f"inner_set_cap ({inner_set_cap}) must be <= set_cap ({set_cap})")
        if inner_list_cap > list_cap:
            raise ValueError(f"inner_list_cap ({inner_list_cap}) must be <= list_cap ({list_cap})")
        if int_width not in (64, 128):
            raise ValueError(f"unsupported int_width: {int_width}")
        self.set_cap = set_cap
        self.list_cap = list_cap
        self.map_cap = map_cap
        self.nested_map_cap = nested_map_cap
        self.inner_set_cap = inner_set_cap
        self.inner_list_cap = inner_list_cap
        self.max_container_bytes = max_container_bytes
        self.int_width = int_width

        self.by_type: dict[LeafT, ContainerInfo] = {}
        self.by_cid: dict[str, ContainerInfo] = {}
        self.order: list[ContainerInfo] = []
        self._counts = {"set": 0, "list": 0, "map": 0}
        self.small_needed: set[str] = set()

        self.comp_by_type: dict[ValT, CompoundInfo] = {}
        self.comp_order: list[CompoundInfo] = []

    def is_int128(self, t: ExprT | ValT | None) -> bool:
        return self.int_width == 128 and isinstance(t, ScalarT) and t.kind == "int"

    def _leaf_embedded_bytes(self, lf: LeafT) -> int:
        if isinstance(lf, ScalarT):
            return 16 if self.is_int128(lf) else 8
        info = self.by_type[lf]
        return info.inner_bytes

    def register_val_type(self, t: ValT) -> None:
        if isinstance(t, ScalarT):
            return
        if isinstance(t, RecT):
            for _, sub in t.fields:
                self.register_val_type(sub)
            return
        if isinstance(t, TupT):
            for sub in t.items:
                self.register_val_type(sub)
            return
        if isinstance(t, SumT):
            for _, sub in t.cases:
                self.register_val_type(sub)
            return
        if isinstance(t, (SetT, ListT, MapT)):
            self.register_container(t)
            return
        raise Unsupported(f"unexpected type in TypeRegistry: {t}")

    def register_container(self, t: LeafT) -> ContainerInfo:
        if t in self.by_type:
            return self.by_type[t]
        require(is_concrete_type(t), f"cannot register polymorphic container type: {t}")

        if isinstance(t, SetT):
            assert t.elem is not None
            self.register_val_type(t.elem)
            leaves = val_leaves(t.elem)
            kind = "set"
            key_leaf_count = 0
            key_set_cid = None
            depth = container_depth(t.elem)
        elif isinstance(t, ListT):
            assert t.elem is not None
            self.register_val_type(t.elem)
            leaves = val_leaves(t.elem)
            kind = "list"
            key_leaf_count = 0
            key_set_cid = None
            depth = container_depth(t.elem)
        elif isinstance(t, MapT):
            assert t.key is not None and t.val is not None
            key_set_info = self.register_container(SetT(t.key))
            self.register_val_type(t.val)
            kl = val_leaves(t.key)
            vl = val_leaves(t.val)
            leaves = kl + vl
            kind = "map"
            key_leaf_count = len(kl)
            key_set_cid = key_set_info.cid
            depth = max(container_depth(t.key), container_depth(t.val))
        else:
            raise Unsupported(f"not a container type: {t}")

        # Mark child containers that need their compact inner representation when embedded in this row.
        for lf in leaves:
            if not isinstance(lf, ScalarT):
                child = self.by_type[lf]
                if child.has_small:
                    self.small_needed.add(child.cid)

        row_bytes = max(8, sum(self._leaf_embedded_bytes(lf) for lf in leaves))
        budget = self.max_container_bytes
        inner_field_budget = max(2048, budget // 4)
        # Keep floor=8 for shallow (depth <= 1) containers under default budget; scale down to
        # floor=2 at depth >= 2 or under tight custom budgets so max_container_bytes is respected.
        shallow_floor = 8 if budget >= DEFAULT_MAX_CONTAINER_BYTES else 2

        if kind == "set":
            assert isinstance(t, SetT)
            if depth == 0:
                if isinstance(t.elem, ScalarT):
                    top_cap = self.set_cap
                    inner_cap = min(top_cap, self.inner_set_cap)
                else:
                    ceil = min(self.set_cap, 64)
                    top_cap = _pick_cap(ceil, [64, 32, 16, 8, 4, 2], row_bytes, budget, floor=shallow_floor)
                    iceil = min(top_cap, self.inner_set_cap)
                    inner_cap = _pick_cap(iceil, [32, 16, 8, 4, 2], row_bytes, inner_field_budget, floor=shallow_floor)
            else:
                ceil = min(self.set_cap, self.nested_map_cap)
                eff_budget = max(budget, 86016) if (depth == 2 and budget >= DEFAULT_MAX_CONTAINER_BYTES) else budget
                dfloor = shallow_floor if depth == 1 else 2
                top_cap = _pick_cap(ceil, [32, 16, 8, 4, 2], row_bytes, eff_budget, floor=dfloor)
                iceil = min(top_cap, self.inner_set_cap, 8)
                inner_cap = _pick_cap(iceil, [8, 4, 2], row_bytes, min(2048, inner_field_budget), floor=dfloor)
        elif kind == "list":
            assert isinstance(t, ListT)
            if depth == 0:
                if isinstance(t.elem, ScalarT):
                    top_cap = self.list_cap
                    inner_cap = min(top_cap, self.inner_list_cap)
                else:
                    top_cap = _pick_cap(self.list_cap, [64, 32, 16, 8, 4, 2], row_bytes, budget, floor=shallow_floor)
                    iceil = min(top_cap, self.inner_list_cap)
                    inner_cap = _pick_cap(iceil, [32, 16, 8, 4, 2], row_bytes, inner_field_budget, floor=shallow_floor)
            else:
                ceil = min(self.list_cap, self.nested_map_cap)
                eff_budget = max(budget, 98304) if (depth == 2 and budget >= DEFAULT_MAX_CONTAINER_BYTES) else budget
                dfloor = shallow_floor if depth == 1 else 2
                top_cap = _pick_cap(ceil, [32, 16, 8, 4, 2], row_bytes, eff_budget, floor=dfloor)
                iceil = min(top_cap, self.inner_list_cap, 16)
                inner_cap = _pick_cap(iceil, [16, 8, 4, 2], row_bytes, inner_field_budget, floor=dfloor)
        else:
            # map
            if depth == 0:
                top_cap = _pick_cap(self.map_cap, [64, 32, 16, 8, 4, 2], row_bytes, budget, floor=shallow_floor)
                iceil = min(top_cap, self.nested_map_cap, 16)
                inner_cap = _pick_cap(iceil, [16, 8, 4, 2], row_bytes, inner_field_budget, floor=shallow_floor)
            else:
                ceil = self.nested_map_cap
                eff_budget = max(budget, 86016) if (depth == 2 and budget >= DEFAULT_MAX_CONTAINER_BYTES) else budget
                dfloor = shallow_floor if depth == 1 else 2
                top_cap = _pick_cap(ceil, [32, 16, 8, 4, 2], row_bytes, eff_budget, floor=dfloor)
                iceil = min(top_cap, self.nested_map_cap, 8)
                inner_cap = _pick_cap(iceil, [8, 4, 2], row_bytes, min(2048, inner_field_budget), floor=dfloor)

        idx = self._counts[kind]
        self._counts[kind] = idx + 1
        cid = f"{kind}_{idx}"
        prefix = kind.capitalize()
        kova_type = f"{prefix}{idx}"
        row_type = f"{prefix}{idx}Row"
        small_type = f"{prefix}{idx}Small"
        has_small = inner_cap < top_cap

        info = ContainerInfo(
            cid=cid,
            kind=kind,
            ty=t,
            kova_type=kova_type,
            row_type=row_type,
            leaves=leaves,
            key_leaf_count=key_leaf_count,
            key_set_cid=key_set_cid,
            depth=depth,
            top_cap=top_cap,
            inner_cap=inner_cap,
            has_small=has_small,
            small_type=small_type,
            row_bytes=row_bytes,
            top_bytes=8 + top_cap * row_bytes,
            inner_bytes=8 + inner_cap * row_bytes,
        )
        self.by_type[t] = info
        self.by_cid[cid] = info
        self.order.append(info)
        return info

    def register_compound(self, t: ValT) -> CompoundInfo:
        if t in self.comp_by_type:
            return self.comp_by_type[t]
        self.register_val_type(t)
        leaves = val_leaves(t)
        idx = len(self.comp_order)
        info = CompoundInfo(
            cid=f"comp_{idx}",
            ty=t,
            kova_type=f"Comp{idx}",
            leaves=leaves,
        )
        self.comp_by_type[t] = info
        self.comp_order.append(info)
        return info

    def kova_type(self, t: ExprT) -> str:
        if isinstance(t, ScalarT):
            return "Qint128" if self.is_int128(t) else "i64"
        if isinstance(t, CompoundRefT):
            return self.register_compound(t.schema).kova_type
        return self.register_container(t).kova_type

    def kova_embedded_type(self, lf: LeafT) -> str:
        if isinstance(lf, ScalarT):
            return "Qint128" if self.is_int128(lf) else "i64"
        info = self.register_container(lf)
        if info.has_small:
            self.small_needed.add(info.cid)
            return info.small_type
        return info.kova_type

    def leaf_bytes(self, lf: LeafT) -> int:
        if isinstance(lf, ScalarT):
            return 16 if self.is_int128(lf) else 8
        return self.register_container(lf).top_bytes

    def leaves_bytes(self, leaves: Sequence[LeafT]) -> int:
        return sum(self.leaf_bytes(lf) for lf in leaves)

    def val_bytes(self, t: ValT) -> int:
        leaves = val_leaves(t)
        if not leaves:
            return 8
        return self.leaves_bytes(leaves)


# ---- Expression IR & Structural Values ----


def _struct_eq(a: Any, b: Any, memo: set[tuple[int, int]]) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, Expr):
        if a._hash != b._hash or a.op != b.op or a.ty != b.ty:
            return False
        pair = (id(a), id(b))
        if pair in memo:
            return True
        ok = _struct_eq(a.args, b.args, memo)
        if ok:
            memo.add(pair)
        return ok
    if isinstance(a, tuple):
        return len(a) == len(b) and all(_struct_eq(x, y, memo) for x, y in zip(a, b))
    return bool(a == b)


QUINT_PARTIAL_OPS = frozenset({
    "idiv",
    "imod",
    "ipow",
    "set_get_only",
    "set_choose_some",
    "set_powerset_mat",
    "set_fold_single",
    "list_nth",
    "list_head",
    "list_tail",
    "list_slice",
    "list_replace_at",
    "map_lookup",
    "map_get_leaf",
    "map_set",
    "map_set_by",
    "helper_call",
    "fold_eval",
    "domain_powerset",
    "domain_map",
    "domain_pow_count",
    "domain_map_count",
})


TOTAL_OPS = frozenset({
    "const",
    "slot",
    "eq",
    "igt",
    "igte",
    "ilt",
    "ilte",
    "max",
    "min",
    "not",
    "and",
    "or",
    "implies",
    "ite",
    "compound_ite",
    "compound_get",
    "set_empty",
    "set_contains",
    "set_subseteq",
    "set_size",
    "set_eq",
    "list_empty",
    "list_length",
    "list_eq",
    "map_empty",
    "map_eq",
})


def _arg_quint_total(x: Any) -> bool:
    if isinstance(x, Expr):
        return x.quint_total
    if isinstance(x, (tuple, list)):
        return all(_arg_quint_total(a) for a in x)
    return True


def _arg_has_slot(x: Any) -> bool:
    if isinstance(x, Expr):
        return x.has_slot
    if isinstance(x, (tuple, list)):
        return any(_arg_has_slot(a) for a in x)
    return False


@dataclass(frozen=True, eq=False)
class Expr:
    ty: ExprT
    op: str
    args: tuple[Any, ...] = ()
    _hash: int = field(init=False, repr=False, compare=False)
    quint_total: bool = field(init=False, repr=False, compare=False)
    has_slot: bool = field(init=False, repr=False, compare=False)
    _force_has_slot: bool = field(default=False, repr=False, compare=False)
    _force_total: bool | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((self.ty, self.op, self.args)))
        if self._force_total is not None:
            qt = self._force_total and all(_arg_quint_total(a) for a in self.args)
        else:
            qt = (self.op not in QUINT_PARTIAL_OPS) and all(_arg_quint_total(a) for a in self.args)
        hs = self._force_has_slot or (self.op == "slot") or any(_arg_has_slot(a) for a in self.args)
        object.__setattr__(self, "quint_total", qt)
        object.__setattr__(self, "has_slot", hs)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Expr):
            return False
        if self._hash != other._hash:
            return False
        return _struct_eq(self, other, set())


@dataclass(frozen=True)
class TupVal:
    """Compile-time closed tuple value (positional items; empty () for unit, carrying any unit effects)."""

    items: tuple["Val", ...]
    effects: tuple[Expr, ...] = ()


@dataclass(frozen=True)
class SumVal:
    """Compile-time closed algebraic sum value."""

    schema: SumT
    tag: Expr  # ScalarT("int"), 1-based tag index into sorted schema.cases
    cases: tuple[tuple[str, "Val"], ...]  # sorted by tag name matching schema.cases


@dataclass(frozen=True)
class ClosureVal:
    """Compile-time lambda closure (for higher-order user defs and local puredef/def/action)."""

    lam: dict[str, Any]
    env: tuple[tuple[str, "Val"], ...]
    is_action: bool = False
    lexical_defs: frozenset[str] = frozenset()


Val = Union[Expr, dict[str, "Val"], TupVal, SumVal, ClosureVal]


def is_rec(x: Any) -> bool:
    return isinstance(x, dict)


def is_tup(x: Any) -> bool:
    return isinstance(x, TupVal)


def is_sum(x: Any) -> bool:
    return isinstance(x, SumVal)


def is_closure(x: Any) -> bool:
    return isinstance(x, ClosureVal)


def is_compound(x: Any) -> bool:
    return isinstance(x, (dict, TupVal, SumVal))


def is_scalar_expr(x: Any, kind: str | None = None) -> bool:
    return isinstance(x, Expr) and isinstance(x.ty, ScalarT) and (kind is None or x.ty.kind == kind)


def is_set_expr(x: Any) -> bool:
    return isinstance(x, Expr) and isinstance(x.ty, SetT)


def is_list_expr(x: Any) -> bool:
    return isinstance(x, Expr) and isinstance(x.ty, ListT)


def is_map_expr(x: Any) -> bool:
    return isinstance(x, Expr) and isinstance(x.ty, MapT)


def type_of_val(v: Val) -> ValT:
    if isinstance(v, Expr):
        if isinstance(v.ty, CompoundRefT):
            return v.ty.schema
        return v.ty
    if isinstance(v, dict):
        return RecT(tuple((k, type_of_val(v[k])) for k in sorted(v.keys())))
    if isinstance(v, TupVal):
        return TupT(tuple(type_of_val(it) for it in v.items))
    if isinstance(v, SumVal):
        return SumT(tuple((tag, type_of_val(cv)) for tag, cv in v.cases))
    raise Unsupported("closure value has no data type")


def types_compatible(a: Val, b: Val) -> bool:
    if is_closure(a) or is_closure(b):
        return False
    return unify_val_type(type_of_val(a), type_of_val(b)) is not None


_PROBE_TLS = threading.local()


def in_fold_probe() -> bool:
    return bool(getattr(_PROBE_TLS, "active", False))


def set_in_fold_probe(val: bool) -> bool:
    prev = in_fold_probe()
    _PROBE_TLS.active = val
    return prev


def _coerce_shared_compound_ref(val: Val, target_ty: ValT) -> Val | None:
    """If all leaves of val project 0..k-1 from one CompoundRefT row_e, coerce row_e once."""
    lps = [e for _, e in leaf_paths(val)]
    if not lps:
        return None
    op0 = lps[0].op
    if op0 not in ("list_nth_leaf", "list_head_leaf", "set_at_leaf", "map_get_leaf"):
        return None
    row_e = lps[0].args[0]
    if not (isinstance(row_e, Expr) and isinstance(row_e.ty, CompoundRefT)):
        return None
    if len(lps) != len(val_leaves(row_e.ty.schema)):
        return None
    for i, e in enumerate(lps):
        if e.op != op0 or e.args[0] is not row_e or int(e.args[1]) != i:
            return None
    u_full = unify_val_type(row_e.ty.schema, target_ty)
    if u_full is None:
        return None
    if u_full == row_e.ty.schema:
        return val
    new_row: Expr | None = None
    if row_e.op in ("list_nth", "list_head"):
        new_coll = coerce_val(row_e.args[0], ListT(u_full))
        assert isinstance(new_coll, Expr)
        new_row = Expr(CompoundRefT(u_full), row_e.op, (new_coll,) + row_e.args[1:])
    elif row_e.op in ("set_get_only", "set_at"):
        new_coll = coerce_val(row_e.args[0], SetT(u_full))
        assert isinstance(new_coll, Expr)
        new_row = Expr(CompoundRefT(u_full), row_e.op, (new_coll,) + row_e.args[1:])
    elif row_e.op == "map_lookup":
        m_e = row_e.args[0]
        if isinstance(m_e, Expr) and isinstance(m_e.ty, MapT):
            new_m = coerce_val(m_e, MapT(m_e.ty.key, u_full))
            assert isinstance(new_m, Expr)
            new_row = Expr(CompoundRefT(u_full), "map_lookup", (new_m, row_e.args[1]))
    if new_row is None:
        return None
    rebuilt = unflatten_val(
        [Expr(lf, op0, (new_row, i)) for i, lf in enumerate(val_leaves(u_full))],
        u_full,
    )
    if isinstance(val, TupVal) and val.effects and isinstance(rebuilt, TupVal):
        return TupVal(rebuilt.items, effects=val.effects)
    return rebuilt


def coerce_val(val: Val, target_ty: ValT) -> Val:
    """Coerce polymorphic empty Set()/List()/Map() literals inside val to target_ty."""
    if isinstance(target_ty, (RecT, TupT, SumT)):
        shared = _coerce_shared_compound_ref(val, target_ty)
        if shared is not None:
            return shared
    if isinstance(target_ty, RecT):
        require(isinstance(val, dict), "record shape mismatch")
        assert isinstance(val, dict)
        require(len(val) == len(target_ty.fields), "record field count mismatch")
        out: dict[str, Val] = {}
        for k, sub_ty in target_ty.fields:
            require(k in val, f"record missing field {k}")
            out[k] = coerce_val(val[k], sub_ty)
        return out
    if isinstance(target_ty, TupT):
        require(isinstance(val, TupVal) and len(val.items) == len(target_ty.items), "tuple shape mismatch")
        assert isinstance(val, TupVal)
        return TupVal(
            tuple(coerce_val(it, st) for it, st in zip(val.items, target_ty.items)),
            effects=val.effects,
        )
    if isinstance(target_ty, SumT):
        require(isinstance(val, SumVal) and len(val.cases) == len(target_ty.cases), "sum shape mismatch")
        assert isinstance(val, SumVal)
        new_cases: list[tuple[str, Val]] = []
        for (vt, vv), (tt, tty) in zip(val.cases, target_ty.cases):
            require(vt == tt, "sum tag mismatch")
            new_cases.append((tt, coerce_val(vv, tty)))
        return SumVal(schema=target_ty, tag=val.tag, cases=tuple(new_cases))

    require(isinstance(val, Expr), "leaf value expected")
    assert isinstance(val, Expr)
    if val.ty == target_ty:
        return val
    require(not isinstance(val.ty, CompoundRefT), "unexpected CompoundRefT in leaf coercion")
    assert not isinstance(val.ty, CompoundRefT)
    u = unify_val_type(val.ty, target_ty)
    require(u is not None, f"incompatible types: {val.ty} vs {target_ty}")
    assert u is not None
    if val.op in ("set_empty", "list_empty", "map_empty", "local") or (
        in_fold_probe()
        and val.op in (
            "fold_acc",
            "fold_get",
            "fold_eval",
            "local_leaf",
            "helper_param",
            "helper_get",
            "row_leaf",
            "list_row_leaf",
            "map_val_leaf",
            "compound_get",
        )
    ):
        return Expr(u, val.op, val.args, _force_has_slot=val.has_slot, _force_total=val.quint_total)
    if val.op == "seq":
        c1 = coerce_val(val.args[1], u)
        assert isinstance(c1, Expr)
        return Expr(u, "seq", (val.args[0], c1))
    if val.op == "ite":
        c1 = coerce_val(val.args[1], u)
        c2 = coerce_val(val.args[2], u)
        assert isinstance(c1, Expr) and isinstance(c2, Expr)
        return Expr(u, "ite", (val.args[0], c1, c2))
    if val.op == "let_val":
        c3 = coerce_val(val.args[3], u)
        assert isinstance(c3, Expr)
        return Expr(u, "let_val", (val.args[0], val.args[1], val.args[2], c3))

    def _replace_leaf_in_schema(sc: ValT, leaf_idx: int, new_leaf: LeafT) -> ValT:
        pos = 0

        def rebuild(cur: ValT) -> ValT:
            nonlocal pos
            if isinstance(cur, (ScalarT, SetT, ListT, MapT)):
                res = new_leaf if pos == leaf_idx else cur
                pos += 1
                return res
            if isinstance(cur, RecT):
                return RecT(tuple((k, rebuild(sub)) for k, sub in cur.fields))
            if isinstance(cur, TupT):
                return TupT(tuple(rebuild(sub) for sub in cur.items))
            if isinstance(cur, SumT):
                pos += 1  # #tag leaf
                return SumT(tuple((tag, rebuild(sub)) for tag, sub in cur.cases))
            return cur

        return rebuild(sc)

    if val.op in ("list_nth", "list_head"):
        a0 = coerce_val(val.args[0], ListT(u))
        assert isinstance(a0, Expr)
        return Expr(u, val.op, (a0,) + val.args[1:])
    if val.op in ("set_get_only", "set_at"):
        a0 = coerce_val(val.args[0], SetT(u))
        assert isinstance(a0, Expr)
        return Expr(u, val.op, (a0,) + val.args[1:])
    if val.op in ("list_nth_leaf", "list_head_leaf", "set_at_leaf"):
        row_e = val.args[0]
        lidx = int(val.args[1])
        if isinstance(row_e, Expr) and isinstance(row_e.ty, CompoundRefT):
            new_sc = _replace_leaf_in_schema(row_e.ty.schema, lidx, u)
            if row_e.op in ("list_nth", "list_head"):
                new_coll = coerce_val(row_e.args[0], ListT(new_sc))
                assert isinstance(new_coll, Expr)
                new_row = Expr(CompoundRefT(new_sc), row_e.op, (new_coll,) + row_e.args[1:])
                return Expr(u, val.op, (new_row, lidx))
            if row_e.op in ("set_get_only", "set_at"):
                new_coll = coerce_val(row_e.args[0], SetT(new_sc))
                assert isinstance(new_coll, Expr)
                new_row = Expr(CompoundRefT(new_sc), row_e.op, (new_coll,) + row_e.args[1:])
                return Expr(u, val.op, (new_row, lidx))
        if in_fold_probe():
            return Expr(u, val.op, val.args, _force_has_slot=val.has_slot, _force_total=val.quint_total)
    if val.op == "map_get_leaf":
        lk_e = val.args[0]
        lidx = int(val.args[1])
        if isinstance(lk_e, Expr) and lk_e.op == "map_lookup" and isinstance(lk_e.ty, CompoundRefT):
            m_e = lk_e.args[0]
            if isinstance(m_e, Expr) and isinstance(m_e.ty, MapT):
                new_vsc = _replace_leaf_in_schema(lk_e.ty.schema, lidx, u)
                new_m = coerce_val(m_e, MapT(m_e.ty.key, new_vsc))
                assert isinstance(new_m, Expr)
                new_lk = Expr(CompoundRefT(new_vsc), "map_lookup", (new_m, lk_e.args[1]))
                return Expr(u, "map_get_leaf", (new_lk, lidx))
        if in_fold_probe():
            return Expr(u, val.op, val.args, _force_has_slot=val.has_slot, _force_total=val.quint_total)

    def _coerce_leaf_tuple(tup: tuple[Expr, ...], old_sc: ValT, new_sc: ValT) -> tuple[Expr, ...]:
        if old_sc == new_sc:
            return tup
        return flatten_val(coerce_val(unflatten_val(tup, old_sc), new_sc), new_sc)

    if isinstance(u, SetT) and isinstance(val.ty, SetT) and u.elem is not None:
        if val.op == "set_lit":
            if val.ty.elem is None:
                return Expr(u, "set_empty", ())
            new_elems = tuple(_coerce_leaf_tuple(et, val.ty.elem, u.elem) for et in val.args)
            return Expr(u, "set_lit", new_elems)
        if val.op in ("set_union", "set_exclude", "set_intersect"):
            a0 = coerce_val(val.args[0], u)
            a1 = coerce_val(val.args[1], u)
            assert isinstance(a0, Expr) and isinstance(a1, Expr)
            return Expr(u, val.op, (a0, a1))
        if val.op == "set_filter":
            a0 = coerce_val(val.args[0], u)
            assert isinstance(a0, Expr)
            return Expr(u, "set_filter", (a0, val.args[1], val.args[2]))
        if val.op == "set_map" and val.ty.elem is not None:
            out_l = _coerce_leaf_tuple(val.args[2], val.ty.elem, u.elem)
            return Expr(u, "set_map", (val.args[0], val.args[1], out_l))
        if val.op == "set_flat_map":
            a2 = coerce_val(val.args[2], u)
            assert isinstance(a2, Expr)
            return Expr(u, "set_flat_map", (val.args[0], val.args[1], a2))
        if val.op == "set_flatten":
            a0 = coerce_val(val.args[0], SetT(u))
            assert isinstance(a0, Expr)
            return Expr(u, "set_flatten", (a0,))
        if val.op == "map_keys":
            m0 = val.args[0]
            if isinstance(m0, Expr) and isinstance(m0.ty, MapT) and m0.ty.val is not None:
                cm0 = coerce_val(m0, MapT(u.elem, m0.ty.val))
                assert isinstance(cm0, Expr)
                return Expr(u, "map_keys", (cm0,))
    if isinstance(u, ListT) and isinstance(val.ty, ListT) and u.elem is not None:
        if val.op == "list_lit":
            if val.ty.elem is None:
                return Expr(u, "list_empty", ())
            new_elems = tuple(_coerce_leaf_tuple(et, val.ty.elem, u.elem) for et in val.args)
            return Expr(u, "list_lit", new_elems)
        if val.op == "list_append":
            a0 = coerce_val(val.args[0], u)
            assert isinstance(a0, Expr) and val.ty.elem is not None
            el = _coerce_leaf_tuple(val.args[1], val.ty.elem, u.elem)
            return Expr(u, "list_append", (a0, el))
        if val.op == "list_concat":
            a0 = coerce_val(val.args[0], u)
            a1 = coerce_val(val.args[1], u)
            assert isinstance(a0, Expr) and isinstance(a1, Expr)
            return Expr(u, "list_concat", (a0, a1))
        if val.op in ("list_tail", "list_slice", "list_select"):
            a0 = coerce_val(val.args[0], u)
            assert isinstance(a0, Expr)
            return Expr(u, val.op, (a0,) + val.args[1:])
        if val.op == "list_map" and val.ty.elem is not None:
            out_l = _coerce_leaf_tuple(val.args[2], val.ty.elem, u.elem)
            return Expr(u, "list_map", (val.args[0], val.args[1], out_l))
        if val.op == "list_replace_at":
            a0 = coerce_val(val.args[0], u)
            assert isinstance(a0, Expr) and val.ty.elem is not None
            el = _coerce_leaf_tuple(val.args[2], val.ty.elem, u.elem)
            return Expr(u, "list_replace_at", (a0, val.args[1], el))
    if isinstance(u, MapT) and isinstance(val.ty, MapT) and u.key is not None and u.val is not None:
        if val.op == "map_lit":
            if val.ty.key is None or val.ty.val is None:
                return Expr(u, "map_empty", ())
            new_pairs = tuple(
                (
                    _coerce_leaf_tuple(kt, val.ty.key, u.key),
                    _coerce_leaf_tuple(vt, val.ty.val, u.val),
                )
                for kt, vt in val.args
            )
            return Expr(u, "map_lit", new_pairs)
        if val.op in ("map_put", "map_set"):
            a0 = coerce_val(val.args[0], u)
            assert isinstance(a0, Expr) and val.ty.key is not None and val.ty.val is not None
            kt = _coerce_leaf_tuple(val.args[1], val.ty.key, u.key)
            vt = _coerce_leaf_tuple(val.args[2], val.ty.val, u.val)
            return Expr(u, val.op, (a0, kt, vt))
        if val.op == "map_set_by":
            a0 = coerce_val(val.args[0], u)
            assert isinstance(a0, Expr) and val.ty.key is not None and val.ty.val is not None
            kt = _coerce_leaf_tuple(val.args[1], val.ty.key, u.key)
            vt = _coerce_leaf_tuple(val.args[3], val.ty.val, u.val)
            return Expr(u, "map_set_by", (a0, kt, val.args[2], vt))
        if val.op == "map_by" and val.ty.val is not None:
            s0 = coerce_val(val.args[0], SetT(u.key))
            assert isinstance(s0, Expr)
            vt = _coerce_leaf_tuple(val.args[2], val.ty.val, u.val)
            return Expr(u, "map_by", (s0, val.args[1], vt))
        if val.op == "set_to_map":
            s0 = coerce_val(val.args[0], SetT(TupT((u.key, u.val))))
            assert isinstance(s0, Expr)
            return Expr(u, "set_to_map", (s0,))
    raise Unsupported(f"cannot coerce polymorphic collection expression of op {val.op!r}")


def coerce_empty(val: Val, target: Val) -> Val:
    return coerce_val(val, type_of_val(target))


def leaf_paths(v: Val, prefix: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], Expr]]:
    if isinstance(v, dict):
        out: list[tuple[tuple[str, ...], Expr]] = []
        for k in sorted(v.keys()):
            out.extend(leaf_paths(v[k], prefix + (k,)))
        return out
    if isinstance(v, TupVal):
        out = []
        for i, item in enumerate(v.items):
            out.extend(leaf_paths(item, prefix + (f"#{i}",)))
        return out
    if isinstance(v, SumVal):
        out = [(prefix + ("#tag",), v.tag)]
        for tag, cv in v.cases:
            out.extend(leaf_paths(cv, prefix + (f"#case:{tag}",)))
        return out
    if isinstance(v, ClosureVal):
        raise Unsupported("closure value cannot be flattened into data leaves")
    assert isinstance(v, Expr)
    return [(prefix, v)]


def val_effects(v: Val) -> list[Expr]:
    """Collect any eager partial side effects attached to zero-leaf unit TupVals inside v."""
    if isinstance(v, dict):
        out: list[Expr] = []
        for k in sorted(v.keys()):
            out.extend(val_effects(v[k]))
        return out
    if isinstance(v, TupVal):
        out = list(v.effects)
        for item in v.items:
            out.extend(val_effects(item))
        return out
    if isinstance(v, SumVal):
        out = []
        for _, cv in v.cases:
            out.extend(val_effects(cv))
        return out
    return []


def flatten_val(v: Val, schema: ValT | None = None) -> tuple[Expr, ...]:
    if schema is not None:
        v = coerce_val(v, schema)
    leaves = [e for _, e in leaf_paths(v)]
    effs = val_effects(v)
    if effs and leaves:
        cur = leaves[0]
        for eff in reversed(effs):
            cur = Expr(cur.ty, "seq", (eff, cur))
        leaves[0] = cur
    return tuple(leaves)


def unflatten_val(exprs: Sequence[Expr], schema: ValT) -> Val:
    pos = 0

    def build(sc: ValT) -> Val:
        nonlocal pos
        if isinstance(sc, (ScalarT, SetT, ListT, MapT)):
            e = exprs[pos]
            pos += 1
            return e
        if isinstance(sc, RecT):
            return {k: build(sub) for k, sub in sc.fields}
        if isinstance(sc, TupT):
            return TupVal(tuple(build(sub) for sub in sc.items))
        if isinstance(sc, SumT):
            tag_e = exprs[pos]
            pos += 1
            cases = tuple((tag, build(sub)) for tag, sub in sc.cases)
            return SumVal(schema=sc, tag=tag_e, cases=cases)
        raise Unsupported(f"cannot unflatten schema: {sc}")

    res = build(schema)
    assert pos == len(exprs), f"unflatten length mismatch: consumed {pos}, got {len(exprs)}"
    return res


def default_val_for_type(t: ValT) -> Val:
    """Return canonical zero/empty Val for any concrete ValT (used for inactive Sum payloads)."""
    if isinstance(t, ScalarT):
        return Expr(t, "const", (0,))
    if isinstance(t, SetT):
        return Expr(t, "set_empty", ())
    if isinstance(t, ListT):
        return Expr(t, "list_empty", ())
    if isinstance(t, MapT):
        return Expr(t, "map_empty", ())
    if isinstance(t, RecT):
        return {k: default_val_for_type(sub) for k, sub in t.fields}
    if isinstance(t, TupT):
        return TupVal(tuple(default_val_for_type(sub) for sub in t.items))
    if isinstance(t, SumT):
        return SumVal(
            schema=t,
            tag=Expr(INT_T, "const", (0,)),
            cases=tuple((tag, default_val_for_type(sub)) for tag, sub in t.cases),
        )
    raise Unsupported(f"cannot create default value for type: {t}")


def quint_total_expr(e: Expr) -> bool:
    return e.quint_total


def quint_total_val(v: Val) -> bool:
    if isinstance(v, dict):
        return all(quint_total_val(x) for x in v.values())
    if isinstance(v, TupVal):
        return (not v.effects) and all(quint_total_val(x) for x in v.items)
    if isinstance(v, SumVal):
        return v.tag.quint_total and all(quint_total_val(cv) for _, cv in v.cases)
    if isinstance(v, ClosureVal):
        return True
    assert isinstance(v, Expr)
    return v.quint_total


def is_total_expr(
    e: Expr,
    set_cap: int = DEFAULT_SET_CAP,
    memo: dict[int, bool] | None = None,
    allow_locals: bool = False,
) -> bool:
    if memo is None:
        memo = {}
    eid = id(e)
    if eid in memo:
        return memo[eid]
    if e.op in ("const", "slot", "set_empty", "list_empty", "map_empty"):
        memo[eid] = True
        return True
    if allow_locals and e.op in ("local", "pick_index", "helper_param", "fold_acc", "row_leaf"):
        memo[eid] = True
        return True
    if e.op == "set_lit":
        def arg_ok(a: Any) -> bool:
            if isinstance(a, Expr):
                return is_total_expr(a, set_cap, memo, allow_locals)
            if isinstance(a, tuple):
                return all(
                    isinstance(x, Expr) and is_total_expr(x, set_cap, memo, allow_locals)
                    for x in a
                )
            return False

        eff_cap = effective_set_cap(set_cap, e.ty.elem) if isinstance(e.ty, SetT) else 1
        ok = len(e.args) <= eff_cap and all(arg_ok(a) for a in e.args)
        memo[eid] = ok
        return ok
    if e.op in TOTAL_OPS:
        def total_arg(a: Any) -> bool:
            if isinstance(a, Expr):
                return is_total_expr(a, set_cap, memo, allow_locals)
            if isinstance(a, tuple):
                return all(total_arg(x) for x in a)
            return True

        ok = all(total_arg(a) for a in e.args)
        memo[eid] = ok
        return ok
    memo[eid] = False
    return False


# ---- Domains, Action Tree, Plans, Helpers, Folds, and LoweredModel ----


@dataclass(frozen=True)
class Domain:
    """Nondeterministic finite domain for one lexical `nondet x = ...oneOf()`."""

    kind: str  # "set" | "powerset" | "setOfMaps"
    xs: Expr  # base Set expr
    ys: Expr | None = None  # value Set expr (only for setOfMaps)
    offset: int = 0  # 1 for powerset().exclude(Set(Set())), else 0
    result_ty: ValT | None = None  # concrete ValT of one picked value


@dataclass(frozen=True)
class SlotSpec:
    path: tuple[str, ...]
    ty: LeafT
    index: int  # 0..len(slots)-1 in State struct (`s0`, `s1`, ...)


@dataclass(frozen=True, eq=False)
class Plan:
    """A single transactional leaf action plan."""

    steps: tuple[tuple[Any, ...], ...]  # ("guard", bool_expr) | ("assert", bool_expr)
    assigns: tuple[tuple[SlotSpec, Expr], ...]
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((self.steps, self.assigns)))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Plan):
            return False
        if self._hash != other._hash:
            return False
        memo: set[tuple[int, int]] = set()
        return _struct_eq(self.steps, other.steps, memo) and _struct_eq(
            self.assigns, other.assigns, memo
        )


@dataclass(frozen=True)
class ActionNode:
    """Node in the hierarchical nondeterministic scheduler tree."""

    kind: str  # "any" | "guard" | "branch" | "pick" | "leaf"
    # Payloads:
    # - "any": tuple[int, ...] (child node indices)
    # - "guard": (tuple[tuple[str, Expr], ...], int) (checks, child_idx)
    # - "branch": (Expr, int, int) (cond, left_idx, right_idx)
    # - "pick": (int, Domain, int) (pick_idx, domain, child_idx)
    # - "leaf": tuple[int, ...] (leaf plan indices)
    payload: Any


@dataclass(frozen=True)
class ActionTree:
    nodes: tuple[ActionNode, ...]
    root: int
    plans: tuple[Plan, ...]
    pick_names: tuple[str, ...]  # 0..N-1 unique pick slots


@dataclass(frozen=True)
class HelperDef:
    hid: int
    name: str
    param_types: tuple[ValT, ...]
    ret_type: ValT
    body_leaves: tuple[Expr, ...]
    uses_state: bool
    is_total: bool


@dataclass(frozen=True)
class FoldDef:
    fid: int
    op: str  # "list_foldl" | "set_fold" | "set_fold_single" | "set_fold_singleton_acc" | "set_fold_sentinel"
    coll: Expr
    acc_type: ValT
    elem_type: ValT
    row_tok: int
    acc_tok: int
    init_leaves: tuple[Expr, ...]
    body_leaves: tuple[Expr, ...]
    uses_state: bool
    is_total: bool
    sentinel_checks: tuple[tuple[Expr | None, Expr, Expr], ...] = ()


@dataclass(frozen=True)
class DirectedStep:
    kind: str  # "init" | "custom_init" | "nondet_init_branch" | "action" | "fail_action" | "expect"
    payload: Any  # None | Plan | ActionTree | Expr
    from_reps: bool = False


@dataclass(frozen=True)
class DirectedTest:
    name: str
    steps: tuple[DirectedStep, ...]
    expect_fail: bool = False
    case_groups: tuple[tuple[tuple[DirectedStep, ...], ...], ...] = ()

    @property
    def all_case_groups(self) -> tuple[tuple[tuple[DirectedStep, ...], ...], ...]:
        return self.case_groups if self.case_groups else ((self.steps,),)

    @property
    def all_cases(self) -> tuple[tuple[DirectedStep, ...], ...]:
        return tuple(c for grp in self.all_case_groups for c in grp)


@dataclass
class LoweredModel:
    module_name: str
    state_vars: list[tuple[str, ValT]]  # top-level var names & ValT in exact State slot order
    slots: list[SlotSpec]
    strings: dict[str, int]
    init_tree: ActionTree
    step_tree: ActionTree
    invariants: list[tuple[str, Expr]]
    observations: list[tuple[str, Expr]]
    helpers: dict[int, HelperDef]
    folds: dict[int, FoldDef]
    row_types: dict[tuple[str, int], ValT]  # ("row"|"list_row", tok) -> elem ValT
    acc_types: dict[int, ValT]  # acc_tok -> acc ValT
    local_types: dict[int, ValT]  # local_tok -> local ValT
    tests: list[DirectedTest]
    semantic_classes: list[str]
    init_is_det: bool = True
    retained_imported_runs_count: int = 0
    int_width: int = 64
    set_fold_order: str = "strict"
    include_tests: bool = True
    has_order_dependent_set_fold: bool = False
    order_dependent_fold_count: int = 0

    @property
    def scalar_count(self) -> int:
        return sum(1 for s in self.slots if isinstance(s.ty, ScalarT))

    @property
    def set_count(self) -> int:
        return sum(1 for s in self.slots if isinstance(s.ty, SetT))

    @property
    def list_count(self) -> int:
        return sum(1 for s in self.slots if isinstance(s.ty, ListT))

    @property
    def map_count(self) -> int:
        return sum(1 for s in self.slots if isinstance(s.ty, MapT))

    @property
    def invariant(self) -> Expr:
        if len(self.invariants) == 1:
            return self.invariants[0][1]
        if not self.invariants:
            return Expr(BOOL_T, "const", (1,))
        return Expr(BOOL_T, "and", tuple(e for _, e in self.invariants))

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "semantic_classes": list(self.semantic_classes),
            "scalar_count": self.scalar_count,
            "set_count": self.set_count,
            "list_count": self.list_count,
            "map_count": self.map_count,
            "strings": dict(self.strings),
            "state_vars": [
                {"name": name, "schema": val_type_to_json(vty)}
                for name, vty in self.state_vars
            ],
            "slots": [
                {
                    "path": list(s.path),
                    "index": s.index,
                    "type": val_type_to_json(s.ty),
                }
                for s in self.slots
            ],
            "invariants": [name for name, _ in self.invariants],
            "observations": [name for name, _ in self.observations],
            "init_leaves": len(self.init_tree.plans),
            "step_leaves": len(self.step_tree.plans),
            "step_nodes": len(self.step_tree.nodes),
            "init_is_det": self.init_is_det,
            "retained_imported_runs_count": self.retained_imported_runs_count,
            "int_width": self.int_width,
            "set_fold_order": self.set_fold_order,
            "include_tests": self.include_tests,
            "has_order_dependent_set_fold": self.has_order_dependent_set_fold,
            "order_dependent_fold_count": self.order_dependent_fold_count,
            "tests": [t.name for t in self.tests],
        }
