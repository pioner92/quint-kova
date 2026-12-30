"""Unified fail-closed typed Quint AST -> typed IR lowering.

Supports:
  - Official single-module typechecked AST (`stage == "typechecking"`) and
    official flattened multi-module / parameterized-instance AST (`stage == "compiling"`)
  - Contextual polymorphic empty-collection specialization (`specialize_empty_collections`)
  - Arbitrary finite recursive types: Scalar, Rec, Tup (incl. unit `()`), Sum (`variant`/`matchVariant`),
    Set, List, and Map to arbitrary nesting depth
  - Polymorphic `def` type unification (`type_scopes`) and compact pure helper extraction (`helper_<hid>`)
  - Whole-compound lazy `ite` (`compound_ite` / `compound_get`)
  - Higher-order compile-time closures (`ClosureVal`) and extracted folds (`eval_fold_<fid>`)
  - Sound `Set.fold` (order-independent reducers & runtime-checked singleton extraction; rejects List/Map-of-List)
  - Lazy non-materialized `powerset`, `powerset().exclude(Set(Set()))`, and `setOfMaps` in `oneOf`,
    plus bounded materialized `powerset` in value position
  - CPS hierarchical `ActionTree` preserving exact `actionAny` / `ite` / `actionAll` / per-lexical-`nondet` nesting
  - Multi-invariant auto-discovery, native observations, and configurable `test_match` named runs
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Sequence

from . import DEFAULT_MAX_PLANS, DEFAULT_SET_CAP, I128_MAX, I128_MIN, I64_MAX, I64_MIN
from . import types as _qtypes
from .specialize import specialize_empty_collections
from .types import (
    BOOL_T,
    EMPTY_LIST_T,
    EMPTY_MAP_T,
    EMPTY_SET_T,
    INT_T,
    STR_T,
    UNIT_T,
    ActionNode,
    ActionTree,
    ClosureVal,
    CompoundRefT,
    DirectedStep,
    DirectedTest,
    Domain,
    Expr,
    FoldDef,
    HelperDef,
    LeafT,
    ListT,
    LoweredModel,
    MapT,
    Plan,
    RecT,
    ScalarT,
    SetT,
    SlotSpec,
    SumT,
    SumVal,
    TupT,
    TupVal,
    Unsupported,
    Val,
    ValT,
    coerce_empty,
    coerce_val,
    container_depth,
    contains_list_type,
    default_val_for_type,
    effective_set_cap,
    flatten_val,
    is_closure,
    is_compound,
    is_concrete_type,
    is_list_expr,
    is_map_expr,
    is_rec,
    is_scalar_expr,
    is_set_expr,
    is_sum,
    is_total_expr,
    is_tup,
    leaf_paths,
    quint_total_expr,
    quint_total_val,
    require,
    type_of_val,
    types_compatible,
    unflatten_val,
    unify_val_type,
    val_effects,
    val_leaves,
)

MAX_CALL_DEPTH = 32
MAX_TREE_NODES = 4096


def con(ty: ScalarT, v: int) -> Expr:
    require(I128_MIN <= v <= I128_MAX, f"integer constant out of i128 range: {v}")
    return Expr(ty, "const", (v,))


def _seq_zero(effects: Sequence[Expr]) -> Expr:
    cur: Expr = con(INT_T, 0)
    for eff in reversed(effects):
        cur = Expr(INT_T, "seq", (eff, cur))
    return cur


def make_seq(effects: list[Expr], result: Val) -> Val:
    """Attach eager evaluation of partial expressions ahead of result (exact Quint eager semantics)."""
    if not effects:
        return result
    if isinstance(result, dict):
        keys = sorted(result.keys())
        if not keys:
            raise Unsupported("cannot attach partial side effect to empty record")
        first = keys[0]
        return {**result, first: make_seq(effects, result[first])}
    if isinstance(result, TupVal):
        if not result.items:
            return TupVal((), effects=result.effects + tuple(effects))
        for idx, it in enumerate(result.items):
            if leaf_paths(it):
                new_items = list(result.items)
                new_items[idx] = make_seq(effects, it)
                return TupVal(tuple(new_items), effects=result.effects)
        return TupVal(result.items, effects=result.effects + tuple(effects))
    if isinstance(result, SumVal):
        new_tag = make_seq(effects, result.tag)
        assert isinstance(new_tag, Expr)
        return SumVal(schema=result.schema, tag=new_tag, cases=result.cases)
    if isinstance(result, ClosureVal):
        raise Unsupported("cannot attach partial side effect to closure value")
    assert isinstance(result, Expr)
    cur = result
    for eff in reversed(effects):
        cur = Expr(cur.ty, "seq", (eff, cur))
    return cur


def _partial_leaves(v: Val) -> list[Expr]:
    if isinstance(v, ClosureVal):
        return []
    return [e for _, e in leaf_paths(v) if not e.quint_total] + [
        e for e in val_effects(v) if not e.quint_total
    ]


def _partial_guard_key(e: Expr) -> Any:
    """Return a hashable equivalence key for identical partial bounds/key/call evaluations."""
    if e.op in ("map_get_leaf", "compound_get", "helper_get", "fold_get", "set_at_leaf", "list_nth_leaf", "list_head_leaf"):
        return (e.op, id(e.args[0]))
    if e.op == "list_nth":
        return ("list_nth", id(e.args[0]), id(e.args[1]))
    if e.op == "list_head":
        return ("list_head", id(e.args[0]))
    if e.op == "set_get_only":
        return ("set_get_only", id(e.args[0]))
    if e.op == "set_choose_some":
        return ("set_choose_some", id(e.args[0]))
    return None


def _collect_eager_guard_keys(v: Val) -> set[Any]:
    keys: set[Any] = set()

    def walk_eager(e: Expr) -> None:
        if e.op == "seq":
            walk_eager(e.args[0])
            walk_eager(e.args[1])
            return
        gk = _partial_guard_key(e)
        if gk is not None:
            keys.add(gk)

    for _, leaf in leaf_paths(v):
        walk_eager(leaf)
    return keys


def make_eq(a: Val, b: Val) -> Expr:
    require(types_compatible(a, b), "equality type mismatch")
    u = unify_val_type(type_of_val(a), type_of_val(b))
    require(u is not None, "equality type unification failed")
    assert u is not None
    ca = coerce_val(a, u)
    cb = coerce_val(b, u)
    if isinstance(u, (RecT, TupT, SumT)):
        la = flatten_val(ca, u)
        lb = flatten_val(cb, u)
        if not la:
            effs = val_effects(ca) + val_effects(cb)
            res = make_seq(effs, con(BOOL_T, 1))
            assert isinstance(res, Expr)
            return res
        parts = [make_eq(x, y) for x, y in zip(la, lb)]
        return parts[0] if len(parts) == 1 else Expr(BOOL_T, "and", tuple(parts))
    assert isinstance(ca, Expr) and isinstance(cb, Expr)
    if isinstance(u, ScalarT):
        return Expr(BOOL_T, "eq", (ca, cb))
    if isinstance(u, SetT):
        if u.elem is None:
            effs = [e for e in (ca, cb) if not e.quint_total]
            res = make_seq(effs, con(BOOL_T, 1))
            assert isinstance(res, Expr)
            return res
        return Expr(BOOL_T, "set_eq", (ca, cb))
    if isinstance(u, ListT):
        if u.elem is None:
            effs = [e for e in (ca, cb) if not e.quint_total]
            res = make_seq(effs, con(BOOL_T, 1))
            assert isinstance(res, Expr)
            return res
        return Expr(BOOL_T, "list_eq", (ca, cb))
    if isinstance(u, MapT):
        if u.key is None and u.val is None:
            effs = [e for e in (ca, cb) if not e.quint_total]
            res = make_seq(effs, con(BOOL_T, 1))
            assert isinstance(res, Expr)
            return res
        return Expr(BOOL_T, "map_eq", (ca, cb))
    raise Unsupported(f"unsupported equality type: {u}")


def make_not(a: Val) -> Expr:
    require(is_scalar_expr(a, "bool"), "not requires bool")
    assert isinstance(a, Expr)
    return Expr(BOOL_T, "not", (a,))


def make_ite(c: Val, a: Val, b: Val) -> Val:
    require(is_scalar_expr(c, "bool") and types_compatible(a, b), "ite type mismatch")
    assert isinstance(c, Expr)
    u = unify_val_type(type_of_val(a), type_of_val(b))
    require(u is not None, "ite type unification failed")
    assert u is not None
    ca = coerce_val(a, u)
    cb = coerce_val(b, u)
    if isinstance(u, (ScalarT, SetT, ListT, MapT)):
        assert isinstance(ca, Expr) and isinstance(cb, Expr)
        if ca is cb and is_total_expr(c):
            return ca
        return Expr(u, "ite", (c, ca, cb))
    leaves = val_leaves(u)
    if len(leaves) == 0:
        eff_a = val_effects(ca)
        eff_b = val_effects(cb)
        if not eff_a and not eff_b:
            return make_seq([] if c.quint_total else [c], default_val_for_type(u))
        ite_eff = Expr(INT_T, "ite", (c, _seq_zero(eff_a), _seq_zero(eff_b)))
        return make_seq([ite_eff], default_val_for_type(u))
    if len(leaves) == 1:
        fa = flatten_val(ca, u)[0]
        fb = flatten_val(cb, u)[0]
        leaf_ite = fa if (fa is fb and is_total_expr(c)) else Expr(leaves[0], "ite", (c, fa, fb))
        return unflatten_val([leaf_ite], u)
    if is_concrete_type(u):
        fa_t = flatten_val(ca, u)
        fb_t = flatten_val(cb, u)
        row = Expr(CompoundRefT(u), "compound_ite", (c, fa_t, fb_t))
        return unflatten_val([Expr(lf, "compound_get", (row, i)) for i, lf in enumerate(leaves)], u)
    # Polymorphic compound fallback (rare; field-wise ite).
    if isinstance(u, RecT):
        assert isinstance(ca, dict) and isinstance(cb, dict)
        return {k: make_ite(c, ca[k], cb[k]) for k, _ in u.fields}
    if isinstance(u, TupT):
        assert isinstance(ca, TupVal) and isinstance(cb, TupVal)
        return TupVal(tuple(make_ite(c, x, y) for x, y in zip(ca.items, cb.items)))
    assert isinstance(u, SumT) and isinstance(ca, SumVal) and isinstance(cb, SumVal)
    t_ite = make_ite(c, ca.tag, cb.tag)
    assert isinstance(t_ite, Expr)
    return SumVal(
        schema=u,
        tag=t_ite,
        cases=tuple((tag, make_ite(c, xv, yv)) for (tag, xv), (_, yv) in zip(ca.cases, cb.cases)),
    )


def has_state_dep(val: Any) -> bool:
    if isinstance(val, Expr):
        return val.has_slot
    if isinstance(val, dict):
        return any(has_state_dep(v) for v in val.values())
    if isinstance(val, TupVal):
        return any(has_state_dep(e) for e in val.effects) or any(has_state_dep(v) for v in val.items)
    if isinstance(val, SumVal):
        return val.tag.has_slot or any(has_state_dep(cv) for _, cv in val.cases)
    if isinstance(val, ClosureVal):
        return any(has_state_dep(v) for _, v in val.env)
    if isinstance(val, Domain):
        return val.xs.has_slot or (val.ys is not None and val.ys.has_slot)
    if isinstance(val, Plan):
        return any(st[1].has_slot for st in val.steps) or any(rhs.has_slot for _, rhs in val.assigns)
    if isinstance(val, (tuple, list)):
        return any(has_state_dep(a) for a in val)
    return False


def _param_evaluated_unconditionally(x: dict[str, Any], pname: str) -> bool:
    k = x.get("kind")
    if k == "name":
        return x.get("name") == pname
    if k == "let":
        d = x["opdef"]
        q = d.get("qualifier")
        if q == "nondet":
            return _param_evaluated_unconditionally(d["expr"], pname)
        if q in ("val", "pureval"):
            body = x["expr"]
            bname = d["name"]
            direct = bname != pname and _param_evaluated_unconditionally(body, pname)
            via_val = (
                bname != "_"
                and _param_evaluated_unconditionally(body, bname)
                and _param_evaluated_unconditionally(d["expr"], pname)
            )
            return direct or via_val
        if q in ("def", "puredef", "action"):
            return d["name"] != pname and _param_evaluated_unconditionally(x["expr"], pname)
        return False
    if k == "app":
        op = x["opcode"]
        a = x["args"]
        if op == "ite":
            return _param_evaluated_unconditionally(a[0], pname) or (
                _param_evaluated_unconditionally(a[1], pname)
                and _param_evaluated_unconditionally(a[2], pname)
            )
        if op in ("and", "or", "implies", "actionAll"):
            return bool(a) and _param_evaluated_unconditionally(a[0], pname)
        if op == "actionAny":
            return bool(a) and all(_param_evaluated_unconditionally(c, pname) for c in a)
        if op in ("then", "expect", "reps", "fail"):
            return bool(a) and _param_evaluated_unconditionally(a[0], pname)
        if op in ("filter", "map", "forall", "exists", "select", "mapBy"):
            return bool(a) and _param_evaluated_unconditionally(a[0], pname)
        if op in ("fold", "foldl", "setBy"):
            return len(a) >= 2 and (
                _param_evaluated_unconditionally(a[0], pname)
                or _param_evaluated_unconditionally(a[1], pname)
            )
        if op == "matchVariant":
            return bool(a) and _param_evaluated_unconditionally(a[0], pname)
        return any(_param_evaluated_unconditionally(c, pname) for c in a)
    return False


def _expr_uses_tok(
    x: Any,
    op_name: str,
    tok: int,
    folds: dict[int, FoldDef] | None = None,
    local_exprs: dict[int, tuple[Expr, ...]] | None = None,
) -> bool:
    seen: set[int] = set()
    seen_folds: set[int] = set()
    seen_locals: set[tuple[int, int]] = set()

    def walk(node: Any) -> bool:
        if isinstance(node, Expr):
            nid = id(node)
            if nid in seen:
                return False
            seen.add(nid)
            if node.op == op_name and node.args and node.args[0] == tok:
                return True
            if node.op == "fold_eval" and folds is not None:
                fid = int(node.args[0])
                if fid not in seen_folds and fid in folds:
                    seen_folds.add(fid)
                    fd = folds[fid]
                    if (
                        walk(fd.coll)
                        or walk(fd.init_leaves)
                        or walk(fd.body_leaves)
                        or walk(fd.sentinel_checks)
                    ):
                        return True
            if node.op == "local_leaf" and local_exprs is not None:
                lk = (int(node.args[0]), int(node.args[1]))
                if lk not in seen_locals and lk[0] in local_exprs and lk[1] < len(local_exprs[lk[0]]):
                    seen_locals.add(lk)
                    if walk(local_exprs[lk[0]][lk[1]]):
                        return True
            return any(walk(a) for a in node.args)
        if isinstance(node, (tuple, list)):
            return any(walk(a) for a in node)
        return False

    return walk(x)


def _expr_uses_op(x: Any, op_name: str) -> bool:
    seen: set[int] = set()

    def walk(node: Any) -> bool:
        if isinstance(node, Expr):
            nid = id(node)
            if nid in seen:
                return False
            seen.add(nid)
            if node.op == op_name:
                return True
            return any(walk(a) for a in node.args)
        if isinstance(node, (tuple, list)):
            return any(walk(a) for a in node)
        return False

    return walk(x)


class _TreeBuilder:
    def __init__(self, max_nodes: int = MAX_TREE_NODES) -> None:
        self.nodes: list[ActionNode] = []
        self.plans: list[Plan] = []
        self.plan_ids: dict[Plan, int] = {}
        self.pick_names: list[str] = []
        self.max_nodes = max_nodes

    def add_node(self, kind: str, payload: Any) -> int:
        require(len(self.nodes) < self.max_nodes, f"action tree exceeds safe node bound ({self.max_nodes})")
        idx = len(self.nodes)
        self.nodes.append(ActionNode(kind=kind, payload=payload))
        return idx

    def add_plan(self, plan: Plan) -> int:
        hit = self.plan_ids.get(plan)
        if hit is not None:
            return hit
        pid = len(self.plans)
        self.plans.append(plan)
        self.plan_ids[plan] = pid
        return pid

    def alloc_pick(self, hint: str) -> int:
        idx = len(self.pick_names)
        self.pick_names.append(f"{hint}_{idx}")
        return idx

    def finish(self, root: int) -> ActionTree:
        return ActionTree(
            nodes=tuple(self.nodes),
            root=root,
            plans=tuple(self.plans),
            pick_names=tuple(self.pick_names),
        )


class Lowerer:
    def __init__(
        self,
        mod: dict[str, Any],
        max_plans: int = DEFAULT_MAX_PLANS,
        set_cap: int = DEFAULT_SET_CAP,
        type_table: dict[str, Any] | None = None,
        set_fold_order: str = "strict",
        int_width: int | None = None,
    ) -> None:
        require(
            set_fold_order in ("strict", "canonical"),
            f"invalid set_fold_order: {set_fold_order!r} (expected 'strict' or 'canonical')",
        )
        require(
            int_width in (None, 64, 128),
            f"invalid int_width: {int_width!r} (expected None, 64, or 128)",
        )
        self.mod = mod
        self.max_plans = max_plans
        self.set_cap = set_cap
        self.type_table = type_table or {}
        self.set_fold_order = set_fold_order
        self._requested_int_width = int_width
        self._detected_int_width = 128 if int_width == 128 else 64
        self.order_dependent_fold_count = 0
        self._in_fold_probe = False
        decls = mod.get("declarations", [])
        for d in decls:
            kind = d.get("kind")
            require(
                kind in ("typedef", "var", "def"),
                f"unsupported declaration kind: {kind}",
            )
            if kind == "typedef":
                require("type" in d and d["type"] is not None, f"uninterpreted type: {d.get('name')}")
        self.typedefs: dict[str, dict[str, Any]] = {
            d["name"]: d["type"] for d in decls if d["kind"] == "typedef"
        }
        self.defs: dict[str, dict[str, Any]] = {
            d["name"]: d for d in decls if d["kind"] == "def"
        }
        self.slots: list[SlotSpec] = []
        self.state_vars: list[tuple[str, ValT]] = []
        self.state: dict[str, Val] = {}
        self.strings: dict[str, int] = {}
        self.classes: set[str] = {"scalar_record"}
        if self._detected_int_width == 128:
            self.classes.add("int128")
        self._lexical_defs: frozenset[str] = frozenset()
        self._dyn_call_stack: list[str] = []
        self._tok_id = 0
        self.type_scopes: list[dict[str, ValT]] = []

        self.helper_sigs: dict[tuple[str, tuple[ValT, ...]], int] = {}
        self.helpers: dict[int, HelperDef] = {}
        self._active_helpers: set[tuple[str, tuple[ValT, ...]]] = set()
        self._next_hid = 0

        self.folds: dict[int, FoldDef] = {}
        self.row_types: dict[tuple[str, int], ValT] = {}
        self.acc_types: dict[int, ValT] = {}
        self.local_types: dict[int, ValT] = {}
        self.local_exprs: dict[int, tuple[Expr, ...]] = {}

        # Identify init aliases (for both typechecking and flattened compiling stages).
        self.init_def_name = "q::init" if "q::init" in self.defs else "init"
        self.step_def_name = "q::step" if "q::step" in self.defs else "step"
        self.init_aliases: set[str] = {"init", "q::init"}
        if "q::init" in self.defs:
            q_body = self.defs["q::init"].get("expr", {})
            if q_body.get("kind") == "name":
                self.init_aliases.add(q_body["name"])

        for d in decls:
            if d["kind"] == "var":
                vty = self._ast_type_to_val_t(d["typeAnnotation"])
                self.state_vars.append((d["name"], vty))
                self.state[d["name"]] = self._layout_val_t(vty, (d["name"],))
        require(bool(self.slots), "model has no state variables")

    def _fresh_tok(self) -> int:
        self._tok_id += 1
        return self._tok_id

    def _resolve_type(self, t: dict[str, Any], seen: frozenset[str] = frozenset()) -> dict[str, Any]:
        k = t.get("kind")
        if k == "const":
            name = t["name"]
            require(name in self.typedefs and name not in seen, f"unknown or cyclic typedef: {name}")
            return self._resolve_type(self.typedefs[name], seen | {name})
        return t

    def _note_type_classes(self, t: ValT) -> None:
        if isinstance(t, ScalarT):
            return
        if isinstance(t, SetT):
            self.classes.add("bounded_set")
            if t.elem is not None:
                if container_depth(t.elem) >= 1:
                    self.classes.add("nested_collection")
                self._note_type_classes(t.elem)
        elif isinstance(t, ListT):
            self.classes.add("bounded_list")
            if t.elem is not None:
                if container_depth(t.elem) >= 1:
                    self.classes.add("nested_collection")
                self._note_type_classes(t.elem)
        elif isinstance(t, MapT):
            self.classes.add("bounded_map")
            if t.key is not None:
                if container_depth(t.key) >= 1:
                    self.classes.add("nested_collection")
                self._note_type_classes(t.key)
            if t.val is not None:
                if container_depth(t.val) >= 1:
                    self.classes.add("nested_map")
                    self.classes.add("nested_collection")
                self._note_type_classes(t.val)
        elif isinstance(t, TupT):
            self.classes.add("tuple_compound")
            for it in t.items:
                self._note_type_classes(it)
        elif isinstance(t, SumT):
            self.classes.add("sum_variant")
            for _, ct in t.cases:
                self._note_type_classes(ct)
        elif isinstance(t, RecT):
            for _, ft in t.fields:
                self._note_type_classes(ft)

    def _ast_type_to_val_t(self, t: dict[str, Any], allow_unknown_var: bool = False) -> ValT | None:
        rt = self._resolve_type(t)
        k = rt.get("kind")
        if k in ("bool", "int", "str"):
            return ScalarT(k)
        if k == "var":
            vname = rt["name"]
            for scope in reversed(self.type_scopes):
                if vname in scope:
                    return scope[vname]
            if allow_unknown_var:
                return None
            raise Unsupported(f"unbound polymorphic type variable: {vname}")
        if k == "set":
            et = self._ast_type_to_val_t(rt["elem"], allow_unknown_var=allow_unknown_var)
            if et is None:
                return EMPTY_SET_T
            st = SetT(et)
            self._note_type_classes(st)
            return st
        if k == "list":
            et = self._ast_type_to_val_t(rt["elem"], allow_unknown_var=allow_unknown_var)
            if et is None:
                return EMPTY_LIST_T
            lt = ListT(et)
            self._note_type_classes(lt)
            return lt
        if k == "fun":
            kt = self._ast_type_to_val_t(rt["arg"], allow_unknown_var=allow_unknown_var)
            vt = self._ast_type_to_val_t(rt["res"], allow_unknown_var=allow_unknown_var)
            if kt is None or vt is None:
                return EMPTY_MAP_T
            mt = MapT(kt, vt)
            self._note_type_classes(mt)
            return mt
        if k == "rec":
            row = rt["fields"]
            require(
                row.get("kind") == "row" and row.get("other", {}).get("kind") == "empty",
                "open record type unsupported",
            )
            fields_list = sorted(row["fields"], key=lambda r: r["fieldName"])
            out_f: list[tuple[str, ValT]] = []
            for f in fields_list:
                ft = self._ast_type_to_val_t(f["fieldType"], allow_unknown_var=allow_unknown_var)
                if ft is None:
                    return None
                out_f.append((f["fieldName"], ft))
            return RecT(tuple(out_f))
        if k == "tup":
            row = rt["fields"]
            if row.get("kind") == "empty":
                return UNIT_T
            require(
                row.get("kind") == "row" and row.get("other", {}).get("kind") == "empty",
                "open tuple type unsupported",
            )
            self.classes.add("tuple_compound")
            fields_list = sorted(row["fields"], key=lambda r: int(r["fieldName"]))
            out_i: list[ValT] = []
            for f in fields_list:
                ft = self._ast_type_to_val_t(f["fieldType"], allow_unknown_var=allow_unknown_var)
                if ft is None:
                    return None
                out_i.append(ft)
            return TupT(tuple(out_i))
        if k == "sum":
            row = rt["fields"]
            require(
                row.get("kind") == "row" and row.get("other", {}).get("kind") == "empty",
                "open sum type unsupported",
            )
            self.classes.add("sum_variant")
            fields_list = sorted(row["fields"], key=lambda r: r["fieldName"])
            out_c: list[tuple[str, ValT]] = []
            for f in fields_list:
                ft = self._ast_type_to_val_t(f["fieldType"], allow_unknown_var=allow_unknown_var)
                if ft is None:
                    return None
                out_c.append((f["fieldName"], ft))
            return SumT(tuple(out_c))
        raise Unsupported(f"unsupported type kind: {k}")

    def _inferred_node_type(self, x: dict[str, Any]) -> ValT | None:
        xid = x.get("id")
        if xid is None:
            return None
        entry = self.type_table.get(str(xid))
        if not entry or not isinstance(entry.get("type"), dict):
            return None
        saved_classes = set(self.classes)
        try:
            res = self._ast_type_to_val_t(entry["type"], allow_unknown_var=True)
            if res is not None and is_concrete_type(res):
                return res
            self.classes = saved_classes
            return None
        except Unsupported:
            self.classes = saved_classes
            return None

    def _unify_ast_type(self, ast_t: dict[str, Any], actual: ValT, bound: dict[str, ValT]) -> bool:
        rt = self._resolve_type(ast_t)
        k = rt.get("kind")
        if k == "var":
            vname = rt["name"]
            if not is_concrete_type(actual):
                return True
            if vname in bound:
                u = unify_val_type(bound[vname], actual)
                if u is None:
                    return False
                bound[vname] = u
                return True
            bound[vname] = actual
            return True
        if k in ("int", "str", "bool"):
            return isinstance(actual, ScalarT) and actual.kind == k
        if k == "set":
            if not isinstance(actual, SetT):
                return False
            return True if actual.elem is None else self._unify_ast_type(rt["elem"], actual.elem, bound)
        if k == "list":
            if not isinstance(actual, ListT):
                return False
            return True if actual.elem is None else self._unify_ast_type(rt["elem"], actual.elem, bound)
        if k == "fun":
            if not isinstance(actual, MapT):
                return False
            if actual.key is None or actual.val is None:
                return True
            return self._unify_ast_type(rt["arg"], actual.key, bound) and self._unify_ast_type(
                rt["res"], actual.val, bound
            )
        if k == "rec" and isinstance(actual, RecT):
            row = rt.get("fields", {})
            if row.get("kind") != "row":
                return False
            amap = dict(actual.fields)
            for f in row.get("fields", []):
                fn = f["fieldName"]
                if fn not in amap or not self._unify_ast_type(f["fieldType"], amap[fn], bound):
                    return False
            return True
        if k == "tup" and isinstance(actual, TupT):
            row = rt.get("fields", {})
            if row.get("kind") == "empty":
                return len(actual.items) == 0
            if row.get("kind") != "row":
                return False
            flds = sorted(row.get("fields", []), key=lambda f: int(f["fieldName"]))
            if len(flds) != len(actual.items):
                return False
            return all(
                self._unify_ast_type(f["fieldType"], it, bound) for f, it in zip(flds, actual.items)
            )
        if k == "sum" and isinstance(actual, SumT):
            row = rt.get("fields", {})
            if row.get("kind") != "row":
                return False
            amap = dict(actual.cases)
            for f in row.get("fields", []):
                fn = f["fieldName"]
                if fn not in amap or not self._unify_ast_type(f["fieldType"], amap[fn], bound):
                    return False
            return True
        return False

    def _alloc_slot(self, path: tuple[str, ...], ty: LeafT) -> Expr:
        require(is_concrete_type(ty), f"untyped state slot at {'.'.join(path)}")
        self._note_type_classes(ty)
        idx = len(self.slots)
        slot = SlotSpec(path=path, ty=ty, index=idx)
        self.slots.append(slot)
        return Expr(ty, "slot", (slot,))

    def _layout_val_t(self, ty: ValT, path: tuple[str, ...]) -> Val:
        if isinstance(ty, (ScalarT, SetT, ListT, MapT)):
            return self._alloc_slot(path, ty)
        if isinstance(ty, RecT):
            return {k: self._layout_val_t(sub, path + (k,)) for k, sub in ty.fields}
        if isinstance(ty, TupT):
            return TupVal(tuple(self._layout_val_t(sub, path + (f"#{i}",)) for i, sub in enumerate(ty.items)))
        if isinstance(ty, SumT):
            tag_slot = self._alloc_slot(path + ("#tag",), INT_T)
            cases = tuple((tag, self._layout_val_t(sub, path + (f"#case:{tag}",))) for tag, sub in ty.cases)
            return SumVal(schema=ty, tag=tag_slot, cases=cases)
        raise Unsupported(f"unsupported state layout type: {ty}")

    def str_id(self, s: str) -> int:
        if s not in self.strings:
            self.strings[s] = len(self.strings) + 1
        return self.strings[s]

    def _make_row_val(self, kind: str, elem_ty: ValT) -> tuple[int, Val]:
        tok = self._fresh_tok()
        self.row_types[(kind, tok)] = elem_ty
        leaves = val_leaves(elem_ty)
        exprs = [Expr(lf, f"{kind}_leaf", (tok, i)) for i, lf in enumerate(leaves)]
        return tok, unflatten_val(exprs, elem_ty)

    def _bind_lambda(
        self,
        lam: dict[str, Any],
        args: list[Val],
        base_env: dict[str, Val],
        label: str,
    ) -> tuple[dict[str, Any], dict[str, Val], list[Expr]]:
        params = lam["params"]
        require(len(params) == len(args), f"arity mismatch for {label}")
        body = lam["expr"]
        env = dict(base_env)
        eager: list[Expr] = []
        for p, a in zip(params, args):
            pname = p["name"]
            if pname == "_":
                eager.extend(_partial_leaves(a))
                continue
            if not quint_total_val(a) and not _param_evaluated_unconditionally(body, pname):
                eager.extend(_partial_leaves(a))
            env[pname] = a
        return body, env, eager

    def _int_con(self, v: int) -> Expr:
        if self._requested_int_width == 64:
            require(I64_MIN <= v <= I64_MAX, f"integer constant out of i64 range: {v}")
        else:
            require(I128_MIN <= v <= I128_MAX, f"integer constant out of i128 range: {v}")
            if v < I64_MIN or v > I64_MAX:
                self._detected_int_width = 128
                self.classes.add("int128")
        return con(INT_T, v)

    def _bind(self, name: str, args: list[Val]) -> tuple[dict[str, Any], dict[str, Val], list[Expr]]:
        require(name in self.defs, f"unknown definition: {name}")
        require(name not in self._lexical_defs, f"recursive definition unsupported: {name}")
        if len(self._dyn_call_stack) >= MAX_CALL_DEPTH:
            if name in self._dyn_call_stack:
                raise Unsupported(f"recursive definition unsupported: {name}")
            raise Unsupported("call depth exceeded")
        d = self.defs[name]
        expr = d["expr"]
        if expr["kind"] == "lambda":
            return self._bind_lambda(expr, args, {}, name)
        require(not args, f"unexpected args for zero-arg def {name}")
        return expr, {}, []

    def _call_pure_def(self, name: str, args: list[Val]) -> Val:
        require(name in self.defs, f"unknown definition: {name}")
        d = self.defs[name]
        q = d.get("qualifier")
        require(
            q in ("val", "pureval", "def", "puredef", "invariant"),
            f"non-pure def {name} ({q}) in value",
        )
        # Keep zero-arg pureval constants inline so static oneOf/reps/item see literals directly.
        # Keep higher-order calls with ClosureVal args inline (and avoid caching helpers during fold type probes).
        if self._in_fold_probe or (q == "pureval" and not args) or any(is_closure(a) for a in args):
            return self._inline_pure_def(name, args)

        # Unify formal parameter AST types against actual concrete shapes (supports polymorphic helpers!).
        bound: dict[str, ValT] = {}
        coerced_args = list(args)
        entry = self.type_table.get(str(d["id"]))
        if entry and isinstance(entry.get("type"), dict):
            dt = self._resolve_type(entry["type"])
            if dt.get("kind") == "oper" and len(dt.get("args", [])) == len(args):
                for ft, act in zip(dt["args"], args):
                    self._unify_ast_type(ft, type_of_val(act), bound)
                # Coerce any polymorphic empty arg against now-concrete formal parameter type.
                self.type_scopes.append(bound)
                try:
                    for i, ft in enumerate(dt["args"]):
                        if not is_concrete_type(type_of_val(coerced_args[i])):
                            try:
                                concrete_ft = self._ast_type_to_val_t(ft, allow_unknown_var=True)
                                if concrete_ft is not None and is_concrete_type(concrete_ft):
                                    coerced_args[i] = coerce_val(coerced_args[i], concrete_ft)
                            except Unsupported:
                                pass
                finally:
                    self.type_scopes.pop()

        if any(not is_concrete_type(type_of_val(a)) for a in coerced_args):
            return self._inline_pure_def(name, coerced_args, bound)

        arg_types = tuple(type_of_val(a) for a in coerced_args)
        sig_key = (name, arg_types)
        require(sig_key not in self._active_helpers, f"recursive definition unsupported: {name}")

        if sig_key not in self.helper_sigs:
            hid = self._next_hid
            self._next_hid += 1
            self._active_helpers.add(sig_key)
            self.type_scopes.append(bound)
            try:
                formal_vals: list[Val] = []
                for pi, pt in enumerate(arg_types):
                    pleaves = val_leaves(pt)
                    pexprs = [
                        Expr(lf, "helper_param", (hid, pi, li))
                        for li, lf in enumerate(pleaves)
                    ]
                    formal_vals.append(unflatten_val(pexprs, pt))
                body, env, _eager = self._bind(name, formal_vals)
                prev_lex = self._lexical_defs
                self._lexical_defs = prev_lex | {name}
                self._dyn_call_stack.append(name)
                try:
                    res = self.value(body, env)
                finally:
                    self._dyn_call_stack.pop()
                    self._lexical_defs = prev_lex
                if is_closure(res) or not is_concrete_type(type_of_val(res)):
                    # Cannot specialize closure or polymorphic return as Kova fn; inline instead.
                    return self._inline_pure_def(name, coerced_args, bound)
                ret_ty = type_of_val(res)
                body_leaves = flatten_val(res, ret_ty)
                ret_unit_effs = val_effects(res) if len(body_leaves) == 0 else []
                if ret_unit_effs:
                    body_leaves = (_seq_zero(ret_unit_effs),)
                uses_st = any(e.has_slot for e in body_leaves)
                is_tot = (not ret_unit_effs) and all(e.quint_total for e in body_leaves)
                self.helper_sigs[sig_key] = hid
                self.helpers[hid] = HelperDef(
                    hid=hid,
                    name=name,
                    param_types=arg_types,
                    ret_type=ret_ty,
                    body_leaves=body_leaves,
                    uses_state=uses_st,
                    is_total=is_tot,
                )
            finally:
                self.type_scopes.pop()
                self._active_helpers.discard(sig_key)

        hid = self.helper_sigs[sig_key]
        hdef = self.helpers[hid]
        call_arg_leaves = tuple(flatten_val(a, pt) for a, pt in zip(coerced_args, hdef.param_types))
        arg_unit_effs = [
            eff
            for a, pt in zip(coerced_args, hdef.param_types)
            if len(val_leaves(pt)) == 0
            for eff in val_effects(a)
        ]
        ret_leaves = val_leaves(hdef.ret_type)
        if len(ret_leaves) == 0:
            call_e = Expr(
                INT_T,
                "helper_call",
                (hid, call_arg_leaves),
                _force_has_slot=hdef.uses_state,
                _force_total=hdef.is_total,
            )
            effs = list(arg_unit_effs)
            if not call_e.quint_total:
                effs.append(call_e)
            return make_seq(effs, default_val_for_type(hdef.ret_type))
        if len(ret_leaves) == 1:
            call_e = Expr(
                ret_leaves[0],
                "helper_call",
                (hid, call_arg_leaves),
                _force_has_slot=hdef.uses_state,
                _force_total=hdef.is_total,
            )
            return make_seq(arg_unit_effs, unflatten_val([call_e], hdef.ret_type))
        call_e = Expr(
            CompoundRefT(hdef.ret_type),
            "helper_call",
            (hid, call_arg_leaves),
            _force_has_slot=hdef.uses_state,
            _force_total=hdef.is_total,
        )
        return make_seq(
            arg_unit_effs,
            unflatten_val(
                [
                    Expr(
                        lf,
                        "helper_get",
                        (call_e, j),
                        _force_has_slot=call_e.has_slot,
                        _force_total=call_e.quint_total,
                    )
                    for j, lf in enumerate(ret_leaves)
                ],
                hdef.ret_type,
            ),
        )

    def _inline_pure_def(
        self,
        name: str,
        args: list[Val],
        bound: dict[str, ValT] | None = None,
    ) -> Val:
        body, env, eager = self._bind(name, args)
        prev_lex = self._lexical_defs
        self._lexical_defs = prev_lex | {name}
        self._dyn_call_stack.append(name)
        if bound:
            self.type_scopes.append(bound)
        try:
            return make_seq(eager, self.value(body, env))
        finally:
            if bound:
                self.type_scopes.pop()
            self._dyn_call_stack.pop()
            self._lexical_defs = prev_lex

    def _call_closure_value(self, closure: ClosureVal, args: list[Val]) -> Val:
        require(len(self._dyn_call_stack) < MAX_CALL_DEPTH, "closure call depth exceeded")
        require(not closure.is_action, "action closure used in value context")
        body, env, eager = self._bind_lambda(closure.lam, args, dict(closure.env), "<lambda>")
        prev_lex = self._lexical_defs
        self._lexical_defs = closure.lexical_defs
        self._dyn_call_stack.append("<closure>")
        try:
            return make_seq(eager, self.value(body, env))
        finally:
            self._dyn_call_stack.pop()
            self._lexical_defs = prev_lex

    def _eval_lambda1_row(
        self, lam: dict[str, Any], row_kind: str, elem_ty: ValT, env: dict[str, Val]
    ) -> tuple[int, Val]:
        tok, sym = self._make_row_val(row_kind, elem_ty)
        if lam.get("kind") == "name":
            fn_name = lam["name"]
            if fn_name in env and is_closure(env[fn_name]):
                cl = env[fn_name]
                assert isinstance(cl, ClosureVal)
                return tok, self._call_closure_value(cl, [sym])
            if fn_name not in env and fn_name in self.defs:
                return tok, self._call_pure_def(fn_name, [sym])
        require(lam.get("kind") == "lambda" and len(lam.get("params", [])) == 1, "expected 1-arg lambda")
        pname = lam["params"][0]["name"]
        new_env = dict(env)
        if pname != "_":
            new_env[pname] = sym
        return tok, self.value(lam["expr"], new_env)

    def _eval_fold_lambda(
        self, lam: dict[str, Any], init_ty: ValT, row_kind: str, elem_ty: ValT, env: dict[str, Val]
    ) -> tuple[int, int, Val]:
        acc_tok = self._fresh_tok()
        self.acc_types[acc_tok] = init_ty
        acc_leaves = val_leaves(init_ty)
        acc_sym = unflatten_val([Expr(lf, "fold_acc", (acc_tok, i)) for i, lf in enumerate(acc_leaves)], init_ty)
        row_tok, elem_sym = self._make_row_val(row_kind, elem_ty)
        if lam.get("kind") == "name":
            fn_name = lam["name"]
            if fn_name in env and is_closure(env[fn_name]):
                cl = env[fn_name]
                assert isinstance(cl, ClosureVal)
                body = self._call_closure_value(cl, [acc_sym, elem_sym])
            elif fn_name not in env and fn_name in self.defs:
                body = self._call_pure_def(fn_name, [acc_sym, elem_sym])
            else:
                raise Unsupported(f"unknown 2-arg fold function: {fn_name}")
            require(types_compatible(default_val_for_type(init_ty), body), "fold accumulator type mismatch")
            return acc_tok, row_tok, body
        require(lam.get("kind") == "lambda" and len(lam.get("params", [])) == 2, "expected 2-arg fold lambda")
        acc_param = lam["params"][0]["name"]
        elem_param = lam["params"][1]["name"]
        new_env = dict(env)
        if acc_param != "_":
            new_env[acc_param] = acc_sym
        if elem_param != "_":
            new_env[elem_param] = elem_sym
        body = self.value(lam["expr"], new_env)
        require(types_compatible(default_val_for_type(init_ty), body), "fold accumulator type mismatch")
        return acc_tok, row_tok, body

    def value(self, x: dict[str, Any], env: dict[str, Val]) -> Val:
        k = x["kind"]
        if k == "int":
            return self._int_con(int(x["value"]))
        if k == "bool":
            return con(BOOL_T, 1 if x["value"] else 0)
        if k == "str":
            return con(STR_T, self.str_id(x["value"]))
        if k == "lambda":
            return ClosureVal(x, tuple(env.items()), is_action=False, lexical_defs=self._lexical_defs)
        if k == "name":
            n = x["name"]
            if n in env:
                return env[n]
            if n in self.state:
                return self.state[n]
            if n == "Bool":
                self.classes.add("bounded_set")
                return Expr(SetT(BOOL_T), "set_lit", ((con(BOOL_T, 0),), (con(BOOL_T, 1),)))
            return self._call_pure_def(n, [])
        if k == "let":
            d = x["opdef"]
            q = d.get("qualifier")
            if q in ("def", "puredef") and d["expr"].get("kind") == "lambda":
                new_env = dict(env)
                if d["name"] != "_":
                    new_env[d["name"]] = ClosureVal(
                        d["expr"], tuple(env.items()), is_action=False, lexical_defs=self._lexical_defs
                    )
                return self.value(x["expr"], new_env)
            require(q in ("val", "pureval"), f"unsupported value let qualifier: {q}")
            bound = self.value(d["expr"], env)
            vname = d["name"]
            if (
                vname != "_"
                and not is_closure(bound)
                and self._should_bind_local_let(vname, bound, x["expr"])
            ):
                bty = type_of_val(bound)
                bleaves = val_leaves(bty)
                if len(bleaves) > 0 and is_concrete_type(bty):
                    saved_folds = dict(self.folds)
                    saved_acc_types = dict(self.acc_types)
                    saved_row_types = dict(self.row_types)
                    saved_local_types = dict(self.local_types)
                    saved_local_exprs = dict(self.local_exprs)
                    saved_od_count = self.order_dependent_fold_count
                    saved_classes = set(self.classes)
                    saved_helpers = dict(self.helpers)
                    saved_helper_sigs = dict(self.helper_sigs)
                    saved_next_hid = self._next_hid
                    lid = self._fresh_tok()
                    self.local_types[lid] = bty
                    b_flat = flatten_val(bound, bty)
                    self.local_exprs[lid] = b_flat
                    b_has_slot = any(e.has_slot for e in b_flat)
                    b_is_tot = all(e.quint_total for e in b_flat)
                    ref_leaves = [
                        Expr(
                            lf,
                            "local_leaf",
                            (lid, i),
                            _force_has_slot=b_has_slot,
                            _force_total=b_is_tot,
                        )
                        for i, lf in enumerate(bleaves)
                    ]
                    new_env = dict(env)
                    new_env[vname] = unflatten_val(ref_leaves, bty)
                    body_val = self.value(x["expr"], new_env)
                    body_ty = type_of_val(body_val)
                    if is_concrete_type(body_ty):
                        body_leaves_t = val_leaves(body_ty)
                        if len(body_leaves_t) == 0:
                            le = Expr(INT_T, "let_val", (lid, bty, b_flat, _seq_zero(val_effects(body_val))))
                            return make_seq([le], default_val_for_type(body_ty))
                        body_flat = flatten_val(body_val, body_ty)
                        if len(body_leaves_t) == 1:
                            le = Expr(body_leaves_t[0], "let_val", (lid, bty, b_flat, body_flat[0]))
                            return unflatten_val([le], body_ty)
                        ce = Expr(CompoundRefT(body_ty), "compound_let", (lid, bty, b_flat, body_flat))
                        return unflatten_val(
                            [Expr(lf, "compound_get", (ce, i)) for i, lf in enumerate(body_leaves_t)],
                            body_ty,
                        )
                    self.folds = saved_folds
                    self.acc_types = saved_acc_types
                    self.row_types = saved_row_types
                    self.local_types = saved_local_types
                    self.local_exprs = saved_local_exprs
                    self.order_dependent_fold_count = saved_od_count
                    self.classes = saved_classes
                    self.helpers = saved_helpers
                    self.helper_sigs = saved_helper_sigs
                    self._next_hid = saved_next_hid
            new_env = dict(env)
            if vname != "_":
                new_env[vname] = bound
            return self.value(x["expr"], new_env)

        require(k == "app", f"unsupported value expr kind: {k}")
        op = x["opcode"]
        a = x["args"]

        # ---- Record construction, projection & update ----
        if op == "Rec":
            require(len(a) % 2 == 0, "odd Rec args")
            rec: dict[str, Val] = {}
            for i in range(0, len(a), 2):
                require(a[i]["kind"] == "str", "non-string Rec field")
                rec[a[i]["value"]] = self.value(a[i + 1], env)
            return rec
        if op == "field":
            rec = self.value(a[0], env)
            require(is_rec(rec) and a[1]["kind"] == "str" and a[1]["value"] in rec, "invalid field access")
            assert isinstance(rec, dict)
            fname = a[1]["value"]
            kept = rec[fname]
            covered_keys = _collect_eager_guard_keys(kept)
            eager_drop: list[Expr] = []
            for k2, v2 in rec.items():
                if k2 != fname:
                    for leaf in _partial_leaves(v2):
                        gk = _partial_guard_key(leaf)
                        if gk is not None:
                            if gk in covered_keys:
                                continue
                            covered_keys.add(gk)
                        eager_drop.append(leaf)
            return make_seq(eager_drop, kept)
        if op == "with":
            rec = self.value(a[0], env)
            require(is_rec(rec) and a[1]["kind"] == "str", "with requires closed record")
            assert isinstance(rec, dict)
            fname = a[1]["value"]
            require(fname in rec, f"with unknown field: {fname}")
            eager_over = _partial_leaves(rec[fname])
            new_v = self.value(a[2], env)
            u = unify_val_type(type_of_val(rec[fname]), type_of_val(new_v))
            require(u is not None, f"with field type mismatch on {fname}")
            assert u is not None
            val = coerce_val(new_v, u)
            return {**rec, fname: make_seq(eager_over, val)}

        # ---- Tuple construction & projection (including unit ()) ----
        if op == "Tup":
            if len(a) == 0:
                return TupVal(())
            require(len(a) >= 2, "tuple requires 0 or >= 2 elements")
            self.classes.add("tuple_compound")
            return TupVal(tuple(self.value(y, env) for y in a))
        if op == "item":
            tup = self.value(a[0], env)
            require(is_tup(tup) and a[1].get("kind") == "int", "invalid tuple item access")
            assert isinstance(tup, TupVal)
            idx = int(a[1]["value"]) - 1
            require(0 <= idx < len(tup.items), f"tuple index out of bounds: {idx + 1}")
            kept = tup.items[idx]
            covered_keys = _collect_eager_guard_keys(kept)
            eager_drop = list(tup.effects)
            for j, item_v in enumerate(tup.items):
                if j != idx:
                    for leaf in _partial_leaves(item_v):
                        gk = _partial_guard_key(leaf)
                        if gk is not None:
                            if gk in covered_keys:
                                continue
                            covered_keys.add(gk)
                        eager_drop.append(leaf)
            return make_seq(eager_drop, kept)

        # ---- Algebraic Sum types (variant / matchVariant) ----
        if op == "variant":
            self.classes.add("sum_variant")
            sum_ty = self._inferred_node_type(x)
            require(isinstance(sum_ty, SumT), "variant requires concrete sum type annotation/inference")
            assert isinstance(sum_ty, SumT)
            require(a[0].get("kind") == "str", "variant tag must be string")
            tag = a[0]["value"]
            payload_v = coerce_val(self.value(a[1], env), sum_ty.case_type(tag))
            payload_unit_effs = val_effects(payload_v) if len(val_leaves(sum_ty.case_type(tag))) == 0 else []
            tag_expr = make_seq(payload_unit_effs, con(INT_T, sum_ty.tag_index(tag)))
            assert isinstance(tag_expr, Expr)
            cases = tuple(
                (ctag, payload_v if ctag == tag else default_val_for_type(cty))
                for ctag, cty in sum_ty.cases
            )
            return SumVal(schema=sum_ty, tag=tag_expr, cases=cases)
        if op == "matchVariant":
            self.classes.add("sum_variant")
            v = self.value(a[0], env)
            require(is_sum(v), "matchVariant requires sum value")
            assert isinstance(v, SumVal)
            case_map = dict(v.cases)
            ordered_arms: list[tuple[str, Val]] = []
            seen_tags: set[str] = set()
            has_wildcard = False
            for t_node, f_node in zip(a[1::2], a[2::2]):
                require(t_node.get("kind") == "str", "matchVariant tag must be string")
                tag = t_node["value"]
                require(f_node.get("kind") == "lambda" and len(f_node.get("params", [])) == 1, "match lambda")
                require(tag not in seen_tags, f"duplicate matchVariant case: {tag}")
                seen_tags.add(tag)
                pname = f_node["params"][0]["name"]
                if tag == "_":
                    if pname != "_":
                        p_uses, _ = self._ast_use_stats(f_node["expr"], pname)
                        require(p_uses == 0, "named wildcard binding in matchVariant unsupported")
                    ordered_arms.append(("_", self.value(f_node["expr"], env)))
                    has_wildcard = True
                    # Quint matches arms in source order (Array.find); any arms after `_` are unreachable.
                    break
                require(tag in case_map, f"unknown matchVariant tag: {tag}")
                new_env = dict(env)
                if pname != "_":
                    new_env[pname] = case_map[tag]
                ordered_arms.append((tag, self.value(f_node["expr"], new_env)))
            names = [ctag for ctag, _ in v.schema.cases]
            require(
                has_wildcard or set(names) == {t for t, _ in ordered_arms},
                "nonexhaustive matchVariant",
            )
            out_v = ordered_arms[-1][1]
            tag_evaluated = len(ordered_arms) > 1
            for tag, arm_v in reversed(ordered_arms[:-1]):
                out_v = make_ite(make_eq(v.tag, con(INT_T, v.schema.tag_index(tag))), arm_v, out_v)
            # Preserve all eager runtime errors in scrutinee `v` (tag and payload), deduplicating
            # evaluations already guaranteed by the outermost tag comparison.
            eager_keys: set[Any] = set()
            seen_expr_ids: set[int] = set()
            if tag_evaluated:
                seen_expr_ids.add(id(v.tag))
                tk = _partial_guard_key(v.tag)
                if tk is not None:
                    eager_keys.add(tk)
            eager_effs: list[Expr] = []
            for pe in _partial_leaves(v):
                if id(pe) in seen_expr_ids:
                    continue
                pk = _partial_guard_key(pe)
                if pk is not None and pk in eager_keys:
                    continue
                seen_expr_ids.add(id(pe))
                if pk is not None:
                    eager_keys.add(pk)
                eager_effs.append(pe)
            return make_seq(eager_effs, out_v)

        # ---- Closures & user-defined pure defs ----
        if op in env and is_closure(env[op]):
            arg_vals = [self.value(y, env) for y in a]
            cl = env[op]
            assert isinstance(cl, ClosureVal)
            return self._call_closure_value(cl, arg_vals)
        if op not in env and op in self.defs:
            arg_vals = [self.value(y, env) for y in a]
            return self._call_pure_def(op, arg_vals)

        # ---- Set operations ----
        if op == "Set":
            self.classes.add("bounded_set")
            if not a:
                inf = self._inferred_node_type(x)
                if isinstance(inf, SetT) and is_concrete_type(inf):
                    self._note_type_classes(inf)
                    return Expr(inf, "set_empty", ())
                return Expr(EMPTY_SET_T, "set_empty", ())
            elems = [self.value(y, env) for y in a]
            ety = type_of_val(elems[0])
            for e_val in elems[1:]:
                u = unify_val_type(ety, type_of_val(e_val))
                require(u is not None, "Set elements must share identical schema")
                assert u is not None
                ety = u
            if not is_concrete_type(ety):
                inf = self._inferred_node_type(x)
                if isinstance(inf, SetT) and inf.elem is not None:
                    u2 = unify_val_type(ety, inf.elem)
                    if u2 is not None:
                        ety = u2
            st = SetT(ety)
            self._note_type_classes(st)
            eff_cap = effective_set_cap(self.set_cap, ety)
            require(len(elems) <= eff_cap, "Set literal exceeds capacity")
            flat_elems = tuple(flatten_val(e_val, ety) for e_val in elems)
            unit_effs = [eff for e_val in elems for eff in val_effects(e_val)] if len(val_leaves(ety)) == 0 else []
            return make_seq(unit_effs, Expr(st, "set_lit", flat_elems))
        if op == "to":
            self.classes.add("bounded_set")
            lo = self.value(a[0], env)
            hi = self.value(a[1], env)
            require(is_scalar_expr(lo, "int") and is_scalar_expr(hi, "int"), "to requires ints")
            return Expr(SetT(INT_T), "set_range", (lo, hi))
        if op == "tuples":
            self.classes.add("bounded_set")
            self.classes.add("tuple_compound")
            require(len(a) >= 2, "tuples requires at least 2 sets")
            sets = [self.value(y, env) for y in a]
            require(all(is_set_expr(s) for s in sets), "tuples requires Set operands")
            if any(s.ty.elem is None for s in sets):  # type: ignore[union-attr]
                effs = [s for s in sets if isinstance(s, Expr) and not s.quint_total]
                inf = self._inferred_node_type(x)
                out_t = inf if isinstance(inf, SetT) else EMPTY_SET_T
                return make_seq(effs, Expr(out_t, "set_empty", ()))
            elem_ty = TupT(tuple(s.ty.elem for s in sets))  # type: ignore[union-attr]
            out_ty = SetT(elem_ty)
            self._note_type_classes(out_ty)
            return Expr(out_ty, "set_tuples", tuple(sets))
        if op == "powerset":
            self.classes.add("bounded_set")
            self.classes.add("nested_collection")
            s = self.value(a[0], env)
            require(is_set_expr(s), "powerset requires Set")
            assert isinstance(s, Expr)
            if s.ty.elem is None:
                inf = self._inferred_node_type(x)
                out_t = inf if isinstance(inf, SetT) else SetT(EMPTY_SET_T)
                inner_t = out_t.elem if isinstance(out_t.elem, SetT) else EMPTY_SET_T
                lit = Expr(out_t, "set_lit", ((Expr(inner_t, "set_empty", ()),),))
                return make_seq([] if s.quint_total else [s], lit)
            out_ty = SetT(s.ty)
            self._note_type_classes(out_ty)
            return Expr(out_ty, "set_powerset_mat", (s,))
        if op == "contains":
            self.classes.add("bounded_set")
            s = self.value(a[0], env)
            v = self.value(a[1], env)
            require(is_set_expr(s), "contains requires Set")
            assert isinstance(s, Expr)
            if s.ty.elem is None:
                effs = ([] if s.quint_total else [s]) + _partial_leaves(v)
                return make_seq(effs, con(BOOL_T, 0))
            u = unify_val_type(s.ty.elem, type_of_val(v))
            require(u is not None, "contains element type mismatch")
            assert u is not None
            cs = coerce_val(s, SetT(u))
            ueffs = val_effects(v) if len(val_leaves(u)) == 0 else []
            return make_seq(ueffs, Expr(BOOL_T, "set_contains", (cs, flatten_val(v, u))))
        if op == "in":
            self.classes.add("bounded_set")
            v = self.value(a[0], env)
            s = self.value(a[1], env)
            require(is_set_expr(s), "in requires Set")
            assert isinstance(s, Expr)
            if s.ty.elem is None:
                effs = _partial_leaves(v) + ([] if s.quint_total else [s])
                return make_seq(effs, con(BOOL_T, 0))
            u = unify_val_type(s.ty.elem, type_of_val(v))
            require(u is not None, "in element type mismatch")
            assert u is not None
            cs = coerce_val(s, SetT(u))
            ueffs = val_effects(v) if len(val_leaves(u)) == 0 else []
            return make_seq(ueffs, Expr(BOOL_T, "set_contains", (cs, flatten_val(v, u))))
        if op in ("union", "exclude", "intersect"):
            self.classes.add("bounded_set")
            s1 = self.value(a[0], env)
            s2 = self.value(a[1], env)
            require(is_set_expr(s1) and is_set_expr(s2), f"{op} requires two sets")
            assert isinstance(s1, Expr) and isinstance(s2, Expr)
            u = unify_val_type(s1.ty, s2.ty)
            require(u is not None and isinstance(u, SetT), f"{op} set type mismatch")
            assert isinstance(u, SetT)
            if u.elem is None:
                effs = [e for e in (s1, s2) if not e.quint_total]
                return make_seq(effs, Expr(u, "set_empty", ()))
            return Expr(u, f"set_{op}", (coerce_val(s1, u), coerce_val(s2, u)))
        if op == "subseteq":
            self.classes.add("bounded_set")
            s1 = self.value(a[0], env)
            s2 = self.value(a[1], env)
            require(is_set_expr(s1) and is_set_expr(s2), "subseteq requires two sets")
            assert isinstance(s1, Expr) and isinstance(s2, Expr)
            u = unify_val_type(s1.ty, s2.ty)
            require(u is not None and isinstance(u, SetT), "subseteq set type mismatch")
            assert isinstance(u, SetT)
            if u.elem is None:
                effs = [e for e in (s1, s2) if not e.quint_total]
                return make_seq(effs, con(BOOL_T, 1))
            return Expr(BOOL_T, "set_subseteq", (coerce_val(s1, u), coerce_val(s2, u)))
        if op == "size":
            self.classes.add("bounded_set")
            s = self.value(a[0], env)
            require(is_set_expr(s), "size requires Set")
            assert isinstance(s, Expr)
            if s.ty.elem is None:
                return make_seq([] if s.quint_total else [s], con(INT_T, 0))
            return Expr(INT_T, "set_size", (s,))
        if op == "isFinite":
            s = self.value(a[0], env)
            require(is_set_expr(s), "isFinite requires Set")
            assert isinstance(s, Expr)
            return make_seq([] if s.quint_total else [s], con(BOOL_T, 1))
        if op == "chooseSome":
            raise Unsupported("chooseSome is unsupported (QNT501 in Quint TS / arbitrary choice)")
        if op == "getOnlyElement":
            self.classes.add("bounded_set")
            s = self.value(a[0], env)
            require(is_set_expr(s), "getOnlyElement requires Set")
            assert isinstance(s, Expr)
            require(s.ty.elem is not None, "getOnlyElement on untyped empty Set")
            assert s.ty.elem is not None
            leaves = val_leaves(s.ty.elem)
            if len(leaves) == 0:
                chk = Expr(INT_T, "set_get_only", (s,))
                return make_seq([chk], default_val_for_type(s.ty.elem))
            if len(leaves) == 1:
                return unflatten_val([Expr(leaves[0], "set_get_only", (s,))], s.ty.elem)
            row = Expr(CompoundRefT(s.ty.elem), "set_get_only", (s,))
            return unflatten_val([Expr(lf, "set_at_leaf", (row, i)) for i, lf in enumerate(leaves)], s.ty.elem)
        if op == "filter":
            self.classes.add("bounded_set")
            s = self.value(a[0], env)
            require(is_set_expr(s), "filter requires Set")
            assert isinstance(s, Expr)
            if s.ty.elem is None:
                return s
            tok, pred = self._eval_lambda1_row(a[1], "row", s.ty.elem, env)
            require(is_scalar_expr(pred, "bool"), "filter predicate must be bool")
            return Expr(s.ty, "set_filter", (s, tok, pred))
        if op == "map":
            src = self.value(a[0], env)
            if is_list_expr(src):
                self.classes.add("bounded_list")
                assert isinstance(src, Expr)
                if src.ty.elem is None:
                    inf = self._inferred_node_type(x)
                    out_t = inf if isinstance(inf, ListT) else EMPTY_LIST_T
                    return make_seq([] if src.quint_total else [src], Expr(out_t, "list_empty", ()))
                tok, body = self._eval_lambda1_row(a[1], "list_row", src.ty.elem, env)
                bty = type_of_val(body)
                if not is_concrete_type(bty):
                    inf = self._inferred_node_type(x)
                    if isinstance(inf, ListT) and inf.elem is not None:
                        u2 = unify_val_type(bty, inf.elem)
                        if u2 is not None:
                            bty = u2
                out_ty = ListT(bty)
                require(
                    not (len(val_leaves(bty)) == 0 and val_effects(body)),
                    "partial unit expression inside map body unsupported",
                )
                self._note_type_classes(out_ty)
                return Expr(out_ty, "list_map", (src, tok, flatten_val(body, bty)))
            self.classes.add("bounded_set")
            require(is_set_expr(src), "map requires Set or List")
            assert isinstance(src, Expr)
            if src.ty.elem is None:
                inf = self._inferred_node_type(x)
                out_t = inf if isinstance(inf, SetT) else EMPTY_SET_T
                return make_seq([] if src.quint_total else [src], Expr(out_t, "set_empty", ()))
            tok, body = self._eval_lambda1_row(a[1], "row", src.ty.elem, env)
            bty = type_of_val(body)
            if not is_concrete_type(bty):
                inf = self._inferred_node_type(x)
                if isinstance(inf, SetT) and inf.elem is not None:
                    u2 = unify_val_type(bty, inf.elem)
                    if u2 is not None:
                        bty = u2
            out_ty = SetT(bty)
            require(
                not (len(val_leaves(bty)) == 0 and val_effects(body)),
                "partial unit expression inside map body unsupported",
            )
            self._note_type_classes(out_ty)
            return Expr(out_ty, "set_map", (src, tok, flatten_val(body, bty)))
        if op in ("forall", "exists"):
            self.classes.add("bounded_set")
            s = self.value(a[0], env)
            require(is_set_expr(s), f"{op} requires Set")
            assert isinstance(s, Expr)
            if s.ty.elem is None:
                return make_seq(
                    [] if s.quint_total else [s],
                    con(BOOL_T, 1 if op == "forall" else 0),
                )
            tok, pred = self._eval_lambda1_row(a[1], "row", s.ty.elem, env)
            require(is_scalar_expr(pred, "bool"), f"{op} predicate must be bool")
            return Expr(BOOL_T, f"set_{op}", (s, tok, pred))
        if op == "fold":
            self.classes.add("bounded_set")
            return self._lower_fold("set_fold", a, env, node=x)
        if op == "flatten":
            self.classes.add("bounded_set")
            arg0 = a[0]
            # Fused S.map(f).flatten() optimization (avoids intermediate Set[Set[T]] allocation!)
            if arg0.get("kind") == "app" and arg0.get("opcode") == "map":
                src = self.value(arg0["args"][0], env)
                if is_set_expr(src):
                    assert isinstance(src, Expr)
                    if src.ty.elem is None:
                        inf = self._inferred_node_type(x)
                        out_t = inf if isinstance(inf, SetT) else EMPTY_SET_T
                        return make_seq([] if src.quint_total else [src], Expr(out_t, "set_empty", ()))
                    tok, body = self._eval_lambda1_row(arg0["args"][1], "row", src.ty.elem, env)
                    require(is_set_expr(body), "flatten(map(...)) body must return Set")
                    assert isinstance(body, Expr)
                    if body.ty.elem is None:
                        require(body.quint_total, "partial empty-set body in flatten(map(...)) unsupported")
                        inf = self._inferred_node_type(x)
                        out_t = inf if isinstance(inf, SetT) else EMPTY_SET_T
                        return make_seq([] if src.quint_total else [src], Expr(out_t, "set_empty", ()))
                    self._note_type_classes(body.ty)
                    return Expr(body.ty, "set_flat_map", (src, tok, body))
            # Fused Set(s1, s2, ...).flatten() optimization
            if arg0.get("kind") == "app" and arg0.get("opcode") == "Set":
                inner_args = arg0["args"]
                if not inner_args:
                    inf = self._inferred_node_type(x)
                    out_t = inf if isinstance(inf, SetT) else EMPTY_SET_T
                    return Expr(out_t, "set_empty", ())
                sets = [self.value(y, env) for y in inner_args]
                require(all(is_set_expr(s) for s in sets), "flatten(Set(...)) requires Set elements")
                u_s: SetT = sets[0].ty  # type: ignore[union-attr]
                for s_item in sets[1:]:
                    un = unify_val_type(u_s, s_item.ty)  # type: ignore[union-attr]
                    require(un is not None and isinstance(un, SetT), "flatten Set element type mismatch")
                    assert isinstance(un, SetT)
                    u_s = un
                if u_s.elem is None:
                    inf = self._inferred_node_type(x)
                    if isinstance(inf, SetT) and inf.elem is not None:
                        u_s = inf
                if u_s.elem is None:
                    effs = [s_item for s_item in sets if isinstance(s_item, Expr) and not s_item.quint_total]
                    return make_seq(effs, Expr(u_s, "set_empty", ()))
                coerced = [coerce_val(s_item, u_s) for s_item in sets]
                acc_e = coerced[0]
                assert isinstance(acc_e, Expr)
                for cs in coerced[1:]:
                    assert isinstance(cs, Expr)
                    acc_e = Expr(u_s, "set_union", (acc_e, cs))
                return acc_e
            # General Set[Set[T]].flatten() via unified recursive types!
            nested_s = self.value(arg0, env)
            require(is_set_expr(nested_s), "flatten requires Set[Set[T]]")
            assert isinstance(nested_s, Expr)
            if nested_s.ty.elem is None:
                inf = self._inferred_node_type(x)
                out_t = inf if isinstance(inf, SetT) else EMPTY_SET_T
                return make_seq([] if nested_s.quint_total else [nested_s], Expr(out_t, "set_empty", ()))
            require(isinstance(nested_s.ty.elem, SetT), "flatten requires Set of Sets")
            inner_ty = nested_s.ty.elem
            assert isinstance(inner_ty, SetT)
            if inner_ty.elem is None:
                inf = self._inferred_node_type(x)
                out_t = inf if isinstance(inf, SetT) else EMPTY_SET_T
                return make_seq([] if nested_s.quint_total else [nested_s], Expr(out_t, "set_empty", ()))
            return Expr(inner_ty, "set_flatten", (nested_s,))

        # ---- List operations ----
        if op == "List":
            self.classes.add("bounded_list")
            if not a:
                inf = self._inferred_node_type(x)
                if isinstance(inf, ListT) and is_concrete_type(inf):
                    self._note_type_classes(inf)
                    return Expr(inf, "list_empty", ())
                return Expr(EMPTY_LIST_T, "list_empty", ())
            elems = [self.value(y, env) for y in a]
            ety = type_of_val(elems[0])
            for e_val in elems[1:]:
                u = unify_val_type(ety, type_of_val(e_val))
                require(u is not None, "List elements must share identical schema")
                assert u is not None
                ety = u
            if not is_concrete_type(ety):
                inf = self._inferred_node_type(x)
                if isinstance(inf, ListT) and inf.elem is not None:
                    u2 = unify_val_type(ety, inf.elem)
                    if u2 is not None:
                        ety = u2
            lt = ListT(ety)
            self._note_type_classes(lt)
            flat_elems = tuple(flatten_val(e_val, ety) for e_val in elems)
            unit_effs = [eff for e_val in elems for eff in val_effects(e_val)] if len(val_leaves(ety)) == 0 else []
            return make_seq(unit_effs, Expr(lt, "list_lit", flat_elems))
        if op == "range":
            self.classes.add("bounded_list")
            lo = self.value(a[0], env)
            hi = self.value(a[1], env)
            require(is_scalar_expr(lo, "int") and is_scalar_expr(hi, "int"), "range requires ints")
            return Expr(ListT(INT_T), "list_range", (lo, hi))
        if op == "append":
            self.classes.add("bounded_list")
            xs = self.value(a[0], env)
            v = self.value(a[1], env)
            require(is_list_expr(xs), "append requires List")
            assert isinstance(xs, Expr)
            vty = type_of_val(v)
            if xs.ty.elem is not None:
                u = unify_val_type(xs.ty.elem, vty)
                require(u is not None, "append element type mismatch")
                assert u is not None
                vty = u
            lt = ListT(vty)
            self._note_type_classes(lt)
            unit_effs = val_effects(v) if len(val_leaves(vty)) == 0 else []
            return make_seq(unit_effs, Expr(lt, "list_append", (coerce_val(xs, lt), flatten_val(v, vty))))
        if op == "concat":
            self.classes.add("bounded_list")
            x1 = self.value(a[0], env)
            x2 = self.value(a[1], env)
            require(is_list_expr(x1) and is_list_expr(x2), "concat requires two lists")
            assert isinstance(x1, Expr) and isinstance(x2, Expr)
            u = unify_val_type(x1.ty, x2.ty)
            require(u is not None and isinstance(u, ListT), "concat list type mismatch")
            assert isinstance(u, ListT)
            if u.elem is None:
                effs = [e for e in (x1, x2) if not e.quint_total]
                return make_seq(effs, Expr(u, "list_empty", ()))
            return Expr(u, "list_concat", (coerce_val(x1, u), coerce_val(x2, u)))
        if op == "length":
            self.classes.add("bounded_list")
            xs = self.value(a[0], env)
            require(is_list_expr(xs), "length requires List")
            assert isinstance(xs, Expr)
            if xs.ty.elem is None:
                return make_seq([] if xs.quint_total else [xs], con(INT_T, 0))
            return Expr(INT_T, "list_length", (xs,))
        if op == "indices":
            self.classes.add("bounded_list")
            self.classes.add("bounded_set")
            xs = self.value(a[0], env)
            require(is_list_expr(xs), "indices requires List")
            assert isinstance(xs, Expr)
            if xs.ty.elem is None:
                return make_seq([] if xs.quint_total else [xs], Expr(SetT(INT_T), "set_empty", ()))
            return Expr(SetT(INT_T), "list_indices", (xs,))
        if op == "nth":
            self.classes.add("bounded_list")
            xs = self.value(a[0], env)
            idx = self.value(a[1], env)
            require(is_list_expr(xs) and is_scalar_expr(idx, "int"), "nth requires List and int")
            assert isinstance(xs, Expr)
            require(xs.ty.elem is not None, "nth on untyped empty list")
            assert xs.ty.elem is not None
            leaves = val_leaves(xs.ty.elem)
            if len(leaves) == 0:
                return make_seq([Expr(INT_T, "list_nth", (xs, idx))], default_val_for_type(xs.ty.elem))
            if len(leaves) == 1:
                return unflatten_val([Expr(leaves[0], "list_nth", (xs, idx))], xs.ty.elem)
            row = Expr(CompoundRefT(xs.ty.elem), "list_nth", (xs, idx))
            return unflatten_val([Expr(lf, "list_nth_leaf", (row, i)) for i, lf in enumerate(leaves)], xs.ty.elem)
        if op == "head":
            self.classes.add("bounded_list")
            xs = self.value(a[0], env)
            require(is_list_expr(xs), "head requires List")
            assert isinstance(xs, Expr)
            require(xs.ty.elem is not None, "head on untyped empty list")
            assert xs.ty.elem is not None
            leaves = val_leaves(xs.ty.elem)
            if len(leaves) == 0:
                return make_seq([Expr(INT_T, "list_head", (xs,))], default_val_for_type(xs.ty.elem))
            if len(leaves) == 1:
                return unflatten_val([Expr(leaves[0], "list_head", (xs,))], xs.ty.elem)
            row = Expr(CompoundRefT(xs.ty.elem), "list_head", (xs,))
            return unflatten_val([Expr(lf, "list_head_leaf", (row, i)) for i, lf in enumerate(leaves)], xs.ty.elem)
        if op == "tail":
            self.classes.add("bounded_list")
            xs = self.value(a[0], env)
            require(is_list_expr(xs), "tail requires List")
            assert isinstance(xs, Expr)
            require(xs.ty.elem is not None, "tail on untyped empty list")
            return Expr(xs.ty, "list_tail", (xs,))
        if op == "slice":
            self.classes.add("bounded_list")
            xs = self.value(a[0], env)
            lo = self.value(a[1], env)
            hi = self.value(a[2], env)
            require(
                is_list_expr(xs) and is_scalar_expr(lo, "int") and is_scalar_expr(hi, "int"),
                "slice requires List, int, int",
            )
            assert isinstance(xs, Expr)
            return Expr(xs.ty, "list_slice", (xs, lo, hi))
        if op == "replaceAt":
            self.classes.add("bounded_list")
            xs = self.value(a[0], env)
            idx = self.value(a[1], env)
            v = self.value(a[2], env)
            require(is_list_expr(xs) and is_scalar_expr(idx, "int"), "replaceAt requires List and int")
            assert isinstance(xs, Expr)
            vty = type_of_val(v)
            if xs.ty.elem is not None:
                u = unify_val_type(xs.ty.elem, vty)
                require(u is not None, "replaceAt element type mismatch")
                assert u is not None
                vty = u
            lt = ListT(vty)
            self._note_type_classes(lt)
            unit_effs = val_effects(v) if len(val_leaves(vty)) == 0 else []
            return make_seq(unit_effs, Expr(lt, "list_replace_at", (coerce_val(xs, lt), idx, flatten_val(v, vty))))
        if op == "select":
            self.classes.add("bounded_list")
            xs = self.value(a[0], env)
            require(is_list_expr(xs), "select requires List")
            assert isinstance(xs, Expr)
            if xs.ty.elem is None:
                return xs
            tok, pred = self._eval_lambda1_row(a[1], "list_row", xs.ty.elem, env)
            require(is_scalar_expr(pred, "bool"), "select predicate must be bool")
            return Expr(xs.ty, "list_select", (xs, tok, pred))
        if op == "foldl":
            self.classes.add("bounded_list")
            return self._lower_fold("list_foldl", a, env, node=x)

        # ---- Map operations ----
        if op == "Map":
            self.classes.add("bounded_map")
            if not a:
                inf = self._inferred_node_type(x)
                if isinstance(inf, MapT) and is_concrete_type(inf):
                    self._note_type_classes(inf)
                    return Expr(inf, "map_empty", ())
                return Expr(EMPTY_MAP_T, "map_empty", ())
            raw_pairs: list[tuple[Val, Val]] = []
            key_ty: ValT | None = None
            val_ty: ValT | None = None
            for item in a:
                require(
                    item.get("kind") == "app" and item.get("opcode") == "Tup" and len(item["args"]) == 2,
                    "Map entries must be k -> v tuples",
                )
                kv = self.value(item["args"][0], env)
                vv = self.value(item["args"][1], env)
                ks = type_of_val(kv)
                vs = type_of_val(vv)
                if key_ty is None:
                    key_ty, val_ty = ks, vs
                else:
                    uk = unify_val_type(key_ty, ks)
                    assert val_ty is not None
                    uv = unify_val_type(val_ty, vs)
                    require(uk is not None and uv is not None, "Map entry type mismatch")
                    assert uk is not None and uv is not None
                    key_ty, val_ty = uk, uv
                raw_pairs.append((kv, vv))
            assert key_ty is not None and val_ty is not None
            if not is_concrete_type(key_ty) or not is_concrete_type(val_ty):
                inf = self._inferred_node_type(x)
                if isinstance(inf, MapT) and inf.key is not None and inf.val is not None:
                    uk = unify_val_type(key_ty, inf.key)
                    uv = unify_val_type(val_ty, inf.val)
                    if uk is not None and uv is not None:
                        key_ty, val_ty = uk, uv
            mt = MapT(key_ty, val_ty)
            self._note_type_classes(mt)
            pairs = tuple(
                (flatten_val(kv, key_ty), flatten_val(vv, val_ty)) for kv, vv in raw_pairs
            )
            unit_effs: list[Expr] = []
            if len(val_leaves(key_ty)) == 0:
                for kv, _ in raw_pairs:
                    unit_effs.extend(val_effects(kv))
            if len(val_leaves(val_ty)) == 0:
                for _, vv in raw_pairs:
                    unit_effs.extend(val_effects(vv))
            return make_seq(unit_effs, Expr(mt, "map_lit", pairs))
        if op == "setToMap":
            self.classes.add("bounded_map")
            self.classes.add("bounded_set")
            s = self.value(a[0], env)
            require(is_set_expr(s), "setToMap requires Set[(K, V)]")
            assert isinstance(s, Expr)
            if s.ty.elem is None:
                inf = self._inferred_node_type(x)
                out_t = inf if isinstance(inf, MapT) else EMPTY_MAP_T
                return make_seq([] if s.quint_total else [s], Expr(out_t, "map_empty", ()))
            require(isinstance(s.ty.elem, TupT) and len(s.ty.elem.items) == 2, "setToMap requires Set of 2-tuples")
            kt, vt = s.ty.elem.items
            mt = MapT(kt, vt)
            self._note_type_classes(mt)
            return Expr(mt, "set_to_map", (s,))
        if op == "keys":
            self.classes.add("bounded_map")
            self.classes.add("bounded_set")
            m = self.value(a[0], env)
            require(is_map_expr(m), "keys requires Map")
            assert isinstance(m, Expr)
            if m.ty.key is None:
                return make_seq([] if m.quint_total else [m], Expr(EMPTY_SET_T, "set_empty", ()))
            out_ty = SetT(m.ty.key)
            self._note_type_classes(out_ty)
            return Expr(out_ty, "map_keys", (m,))
        if op == "get":
            self.classes.add("bounded_map")
            m = self.value(a[0], env)
            kv = self.value(a[1], env)
            require(is_map_expr(m), "get requires Map")
            assert isinstance(m, Expr)
            require(m.ty.key is not None and m.ty.val is not None, "get on untyped empty Map")
            assert m.ty.key is not None and m.ty.val is not None
            uk = unify_val_type(m.ty.key, type_of_val(kv))
            require(uk is not None, "get key type mismatch")
            assert uk is not None
            cm = coerce_val(m, MapT(uk, m.ty.val))
            k_flat = flatten_val(kv, uk)
            k_unit_effs = val_effects(kv) if len(val_leaves(uk)) == 0 else []
            val_leaves_t = val_leaves(m.ty.val)
            if len(val_leaves_t) == 0:
                lookup_chk = Expr(INT_T, "map_lookup", (cm, k_flat))
                return make_seq(k_unit_effs + [lookup_chk], default_val_for_type(m.ty.val))
            lookup_e = Expr(CompoundRefT(m.ty.val), "map_lookup", (cm, k_flat))
            return make_seq(
                k_unit_effs,
                unflatten_val(
                    [Expr(lf, "map_get_leaf", (lookup_e, i)) for i, lf in enumerate(val_leaves_t)],
                    m.ty.val,
                ),
            )
        if op in ("put", "set"):
            self.classes.add("bounded_map")
            m = self.value(a[0], env)
            kv = self.value(a[1], env)
            vv = self.value(a[2], env)
            require(is_map_expr(m), f"{op} requires Map")
            assert isinstance(m, Expr)
            mt = MapT(type_of_val(kv), type_of_val(vv))
            u = unify_val_type(m.ty, mt)
            require(u is not None and isinstance(u, MapT) and u.key is not None and u.val is not None, f"{op} map type mismatch")
            assert isinstance(u, MapT) and u.key is not None and u.val is not None
            self._note_type_classes(u)
            cm = coerce_val(m, u)
            unit_effs = (
                (val_effects(kv) if len(val_leaves(u.key)) == 0 else [])
                + (val_effects(vv) if len(val_leaves(u.val)) == 0 else [])
            )
            return make_seq(unit_effs, Expr(u, f"map_{op}", (cm, flatten_val(kv, u.key), flatten_val(vv, u.val))))
        if op == "setBy":
            self.classes.add("bounded_map")
            m = self.value(a[0], env)
            kv = self.value(a[1], env)
            require(is_map_expr(m), "setBy requires Map")
            assert isinstance(m, Expr)
            require(m.op != "map_empty", "setBy on empty Map literal unsupported")
            require(m.ty.key is not None and m.ty.val is not None, "setBy requires typed map")
            assert m.ty.key is not None and m.ty.val is not None
            uk = unify_val_type(m.ty.key, type_of_val(kv))
            require(uk is not None, "setBy key type mismatch")
            assert uk is not None
            val_tok, body = self._eval_lambda1_row(a[2], "map_val", m.ty.val, env)
            uv = unify_val_type(m.ty.val, type_of_val(body))
            require(uv is not None, "setBy body type mismatch")
            assert uv is not None
            if uv != m.ty.val:
                val_tok, body = self._eval_lambda1_row(a[2], "map_val", uv, env)
            out_ty = MapT(uk, uv)
            self._note_type_classes(out_ty)
            cm = coerce_val(m, out_ty)
            if len(val_leaves(uv)) == 0:
                require(not val_effects(body), "partial side effect inside zero-leaf setBy body unsupported")
            k_unit_effs = val_effects(kv) if len(val_leaves(uk)) == 0 else []
            return make_seq(k_unit_effs, Expr(out_ty, "map_set_by", (cm, flatten_val(kv, uk), val_tok, flatten_val(body, uv))))
        if op == "mapBy":
            self.classes.add("bounded_map")
            self.classes.add("bounded_set")
            s = self.value(a[0], env)
            require(is_set_expr(s), "mapBy requires Set")
            assert isinstance(s, Expr)
            if s.ty.elem is None:
                inf = self._inferred_node_type(x)
                out_t = inf if isinstance(inf, MapT) else EMPTY_MAP_T
                return make_seq([] if s.quint_total else [s], Expr(out_t, "map_empty", ()))
            tok, body = self._eval_lambda1_row(a[1], "row", s.ty.elem, env)
            vty = type_of_val(body)
            if not is_concrete_type(vty):
                inf = self._inferred_node_type(x)
                if isinstance(inf, MapT) and inf.val is not None:
                    u2 = unify_val_type(vty, inf.val)
                    if u2 is not None:
                        vty = u2
            mt = MapT(s.ty.elem, vty)
            self._note_type_classes(mt)
            if len(val_leaves(vty)) == 0:
                require(not val_effects(body), "partial side effect inside zero-leaf mapBy body unsupported")
            return Expr(mt, "map_by", (s, tok, flatten_val(body, vty)))

        # Handle literal boundary minimums (-2^63 and -2^127)
        if op == "iuminus" and len(a) == 1 and a[0].get("kind") == "int":
            lit_v = int(a[0]["value"])
            if lit_v == -I64_MIN:
                return self._int_con(I64_MIN)
            if lit_v == -I128_MIN:
                return self._int_con(I128_MIN)

        # ---- Scalar / boolean / arithmetic ops ----
        vs = [self.value(y, env) for y in a]
        if op == "eq":
            return make_eq(vs[0], vs[1])
        if op == "neq":
            return make_not(make_eq(vs[0], vs[1]))
        if op == "ite":
            return make_ite(vs[0], vs[1], vs[2])
        if op == "not":
            return make_not(vs[0])
        if op in ("and", "or", "implies"):
            require(all(is_scalar_expr(y, "bool") for y in vs), f"{op} requires bool operands")
            return Expr(BOOL_T, op, tuple(vs))
        if op == "actionAll":
            require(all(is_scalar_expr(y, "bool") for y in vs), "actionAll in value context requires bool operands")
            return Expr(BOOL_T, "and", tuple(vs))
        if op == "actionAny":
            require(all(is_scalar_expr(y, "bool") for y in vs), "actionAny in value context requires bool operands")
            return Expr(BOOL_T, "or", tuple(vs))
        if op == "iff":
            require(
                len(vs) == 2 and is_scalar_expr(vs[0], "bool") and is_scalar_expr(vs[1], "bool"),
                "iff requires two bool operands",
            )
            return Expr(BOOL_T, "eq", (vs[0], vs[1]))
        if op in ("iadd", "isub", "imul", "idiv", "imod", "ipow", "iuminus", "max", "min", "igt", "igte", "ilt", "ilte"):
            require(all(is_scalar_expr(y, "int") for y in vs), f"{op} requires int operands")
            out_t = INT_T if op in ("iadd", "isub", "imul", "idiv", "imod", "ipow", "iuminus", "max", "min") else BOOL_T
            return Expr(out_t, op, tuple(vs))
        raise Unsupported(f"unsupported opcode: {op}")

    def _lower_fold(
        self,
        op_name: str,
        args: list[dict[str, Any]],
        env: dict[str, Val],
        node: dict[str, Any] | None = None,
    ) -> Val:
        coll = self.value(args[0], env)
        init_val = self.value(args[1], env)
        if op_name == "set_fold":
            require(is_set_expr(coll), "fold requires Set")
            row_kind = "row"
        else:
            require(is_list_expr(coll), "foldl requires List")
            row_kind = "list_row"
        assert isinstance(coll, Expr)
        elem_ty = coll.ty.elem  # type: ignore[union-attr]
        if elem_ty is None:
            return make_seq([] if coll.quint_total else [coll], init_val)

        # Fixed-point type inference discovers concrete types for polymorphic empty collections.
        acc_ty = type_of_val(init_val)
        if not is_concrete_type(acc_ty) and node is not None:
            inf_ty = self._inferred_node_type(node)
            if inf_ty is not None:
                u_inf = unify_val_type(acc_ty, inf_ty)
                if u_inf is not None:
                    acc_ty = u_inf
        if not is_concrete_type(acc_ty):
            max_rounds = max(2, len(val_leaves(acc_ty)) + 1)
            prev_probe = self._in_fold_probe
            prev_qtypes_probe = _qtypes.set_in_fold_probe(True)
            saved_folds = dict(self.folds)
            saved_acc_types = dict(self.acc_types)
            saved_row_types = dict(self.row_types)
            saved_local_types = dict(self.local_types)
            saved_local_exprs = dict(self.local_exprs)
            saved_od_count = self.order_dependent_fold_count
            saved_classes = set(self.classes)
            self._in_fold_probe = True
            try:
                for _ in range(max_rounds):
                    _, _, probe_body = self._eval_fold_lambda(args[2], acc_ty, row_kind, elem_ty, env)
                    next_ty = unify_val_type(acc_ty, type_of_val(probe_body))
                    require(next_ty is not None, "fold accumulator type unification failed")
                    assert next_ty is not None
                    if next_ty == acc_ty:
                        break
                    acc_ty = next_ty
            finally:
                self._in_fold_probe = prev_probe
                _qtypes.set_in_fold_probe(prev_qtypes_probe)
                self.folds = saved_folds
                self.acc_types = saved_acc_types
                self.row_types = saved_row_types
                self.local_types = saved_local_types
                self.local_exprs = saved_local_exprs
                self.order_dependent_fold_count = saved_od_count
                self.classes = saved_classes

        require(is_concrete_type(acc_ty), f"unresolved polymorphic collection in fold accumulator: {acc_ty}")
        self._note_type_classes(acc_ty)
        acc_tok, row_tok, body_val = self._eval_fold_lambda(args[2], acc_ty, row_kind, elem_ty, env)
        init_leaves = flatten_val(init_val, acc_ty)
        body_leaves = flatten_val(body_val, acc_ty)
        init_unit_effs = val_effects(init_val) if len(init_leaves) == 0 else []
        body_unit_effs = val_effects(body_val) if len(body_leaves) == 0 else []
        if init_unit_effs:
            init_leaves = (_seq_zero(init_unit_effs),)
        if body_unit_effs:
            body_leaves = (_seq_zero(body_unit_effs),)

        eff_op = op_name
        sentinel_checks: tuple[tuple[Expr | None, Expr, Expr], ...] = ()
        if op_name == "set_fold":
            uses_acc = any(
                _expr_uses_tok(be, "fold_acc", acc_tok, self.folds, self.local_exprs) for be in body_leaves
            )
            uses_row = any(
                _expr_uses_tok(be, "row_leaf", row_tok, self.folds, self.local_exprs) for be in body_leaves
            )
            if not uses_acc and uses_row:
                if self.set_fold_order == "canonical":
                    if not self._in_fold_probe:
                        self.order_dependent_fold_count += 1
                        self.classes.add("canonical_set_fold")
                    eff_op = "set_fold"
                else:
                    require(
                        coll.op != "fold_acc",
                        "non-singleton worklist Set.fold extraction unsupported",
                    )
                    unwrapped = coll
                    if unwrapped.op == "local_leaf":
                        lid0, idx0 = int(unwrapped.args[0]), int(unwrapped.args[1])
                        if lid0 in self.local_exprs and idx0 < len(self.local_exprs[lid0]):
                            unwrapped = self.local_exprs[lid0][idx0]
                    if unwrapped.op == "set_filter":
                        fsrc, fpred = unwrapped.args[0], unwrapped.args[2]
                        if (
                            isinstance(fsrc, Expr)
                            and fsrc.op in ("helper_call", "local_leaf")
                            and not _expr_uses_op(fpred, "eq")
                        ):
                            raise Unsupported("non-singleton filtered Set.fold extraction unsupported")
                    eff_op = "set_fold_single"
            elif uses_acc and uses_row:
                ok_oi, s_checks = self._check_set_fold_order_independent(
                    coll, acc_ty, elem_ty, acc_tok, row_tok, init_leaves, body_leaves
                )
                if ok_oi and not s_checks:
                    pass
                elif ok_oi and s_checks and self.set_fold_order != "canonical":
                    sentinel_checks = s_checks
                    eff_op = "set_fold_sentinel"
                elif self.set_fold_order == "canonical":
                    if not self._in_fold_probe:
                        self.order_dependent_fold_count += 1
                        self.classes.add("canonical_set_fold")
                    eff_op = "set_fold"
                else:
                    if contains_list_type(acc_ty):
                        is_indexed_singleton_filter = (
                            coll.op == "set_filter" and _expr_uses_op(coll, "list_row_leaf")
                        )
                        require(
                            isinstance(acc_ty, RecT)
                            and (coll.op == "helper_param" or is_indexed_singleton_filter),
                            "order-dependent Set.fold into List or Map-of-List unsupported (Quint Set iteration order is unspecified)",
                        )
                        eff_op = "set_fold_singleton_acc"
                    else:
                        raise Unsupported(
                            "order-dependent Set.fold unsupported (Quint Set iteration order is unspecified)"
                        )

        fid = self._fresh_tok()
        uses_st = (
            coll.has_slot
            or any(e.has_slot for e in init_leaves)
            or any(e.has_slot for e in body_leaves)
            or any((sg is not None and sg.has_slot) or se.has_slot or sv.has_slot for sg, se, sv in sentinel_checks)
        )
        is_tot = (
            eff_op not in ("set_fold_single", "set_fold_singleton_acc", "set_fold_sentinel")
            and not init_unit_effs
            and not body_unit_effs
            and coll.quint_total
            and all(e.quint_total for e in init_leaves)
            and all(e.quint_total for e in body_leaves)
        )
        self.folds[fid] = FoldDef(
            fid=fid,
            op=eff_op,
            coll=coll,
            acc_type=acc_ty,
            elem_type=elem_ty,
            row_tok=row_tok,
            acc_tok=acc_tok,
            init_leaves=init_leaves,
            body_leaves=body_leaves,
            uses_state=uses_st,
            is_total=is_tot,
            sentinel_checks=sentinel_checks,
        )

        acc_leaves_t = val_leaves(acc_ty)
        if len(acc_leaves_t) == 0:
            fe = Expr(INT_T, "fold_eval", (fid,), _force_has_slot=uses_st, _force_total=is_tot)
            return make_seq([] if fe.quint_total else [fe], default_val_for_type(acc_ty))
        if len(acc_leaves_t) == 1:
            fe = Expr(acc_leaves_t[0], "fold_eval", (fid,), _force_has_slot=uses_st, _force_total=is_tot)
            return unflatten_val([fe], acc_ty)
        fe = Expr(CompoundRefT(acc_ty), "fold_eval", (fid,), _force_has_slot=uses_st, _force_total=is_tot)
        return unflatten_val(
            [
                Expr(lf, "fold_get", (fe, i), _force_has_slot=uses_st, _force_total=is_tot)
                for i, lf in enumerate(acc_leaves_t)
            ],
            acc_ty,
        )

    def _unfold_for_order_check(self, e: Expr, depth: int = 0) -> Expr:
        """Unfold pure helper calls, compound_ite projections, and local lets for order-independence analysis."""
        if depth >= 8:
            return e

        memo: dict[int, Any] = {}
        aborted = False

        def subst_expr(
            node: Any,
            h_map: dict[tuple[int, int, int], Expr] | None,
            l_map: dict[tuple[int, int], Expr] | None,
        ) -> Any:
            nonlocal aborted
            if aborted:
                return node
            if isinstance(node, Expr):
                nid = id(node)
                hit = memo.get(nid)
                if hit is not None:
                    return hit
                if len(memo) >= 512:
                    aborted = True
                    return node
                if node.op in ("fold_eval", "fold_get"):
                    # FoldDef captures helper_param / local_leaf outside node.args; never unfold through it.
                    aborted = True
                    return node
                if h_map is not None and node.op == "helper_param":
                    k = (int(node.args[0]), int(node.args[1]), int(node.args[2]))
                    res = h_map.get(k, node)
                    memo[nid] = res
                    return res
                if l_map is not None and node.op == "local_leaf":
                    k2 = (int(node.args[0]), int(node.args[1]))
                    res = l_map.get(k2, node)
                    memo[nid] = res
                    return res
                new_args = tuple(subst_expr(a, h_map, l_map) for a in node.args)
                if aborted or new_args == node.args:
                    memo[nid] = node
                    return node
                res = Expr(
                    node.ty,
                    node.op,
                    new_args,
                    _force_has_slot=node._force_has_slot,
                    _force_total=node._force_total,
                )
                memo[nid] = res
                return res
            if isinstance(node, tuple):
                return tuple(subst_expr(a, h_map, l_map) for a in node)
            return node

        if e.op == "local_leaf":
            lid, li = int(e.args[0]), int(e.args[1])
            if lid in self.local_exprs and li < len(self.local_exprs[lid]):
                target = self.local_exprs[lid][li]
                if not _expr_uses_op(target, "helper_param") and not _expr_uses_op(target, "fold_eval"):
                    return self._unfold_for_order_check(target, depth + 1)
        elif e.op == "helper_call":
            hid, arg_tuples = int(e.args[0]), e.args[1]
            hdef = self.helpers.get(hid)
            if hdef is not None and len(hdef.body_leaves) == 1:
                h_map: dict[tuple[int, int, int], Expr] = {}
                for pi, atup in enumerate(arg_tuples):
                    for li, aexpr in enumerate(atup):
                        h_map[(hid, pi, li)] = aexpr
                unfolded = subst_expr(hdef.body_leaves[0], h_map, None)
                if not aborted and isinstance(unfolded, Expr):
                    return self._unfold_for_order_check(unfolded, depth + 1)
        elif e.op == "helper_get":
            hc, li = e.args[0], int(e.args[1])
            if isinstance(hc, Expr) and hc.op == "helper_call":
                hid, arg_tuples = int(hc.args[0]), hc.args[1]
                hdef = self.helpers.get(hid)
                if hdef is not None and li < len(hdef.body_leaves):
                    h_map = {}
                    for pi, atup in enumerate(arg_tuples):
                        for j, aexpr in enumerate(atup):
                            h_map[(hid, pi, j)] = aexpr
                    unfolded = subst_expr(hdef.body_leaves[li], h_map, None)
                    if not aborted and isinstance(unfolded, Expr):
                        return self._unfold_for_order_check(unfolded, depth + 1)
        elif e.op == "compound_get":
            cc, li = e.args[0], int(e.args[1])
            if isinstance(cc, Expr) and cc.op == "compound_ite":
                cond, t_tup, e_tup = cc.args
                return self._unfold_for_order_check(
                    Expr(e.ty, "ite", (cond, t_tup[li], e_tup[li])), depth + 1
                )
            if isinstance(cc, Expr) and cc.op == "compound_let":
                lid, _, rhs_t, body_t = cc.args
                l_map = {(int(lid), j): re_e for j, re_e in enumerate(rhs_t)}
                unfolded = subst_expr(body_t[li], None, l_map)
                if not aborted and isinstance(unfolded, Expr):
                    return self._unfold_for_order_check(unfolded, depth + 1)
        elif e.op == "let_val":
            lid, _, rhs_t, body_e = e.args
            l_map = {(int(lid), j): re_e for j, re_e in enumerate(rhs_t)}
            unfolded = subst_expr(body_e, None, l_map)
            if not aborted and isinstance(unfolded, Expr):
                return self._unfold_for_order_check(unfolded, depth + 1)
        return e

    def _check_set_fold_order_independent(
        self,
        coll: Expr,
        acc_ty: ValT,
        elem_ty: ValT,
        acc_tok: int,
        row_tok: int,
        init_leaves: tuple[Expr, ...],
        body_leaves: tuple[Expr, ...],
    ) -> tuple[bool, tuple[tuple[Expr | None, Expr, Expr], ...]]:
        """Strict structural proof that a Set.fold accumulator is independent of iteration order."""
        acc_leaves_t = val_leaves(acc_ty)
        if len(body_leaves) != len(acc_leaves_t) or len(init_leaves) != len(acc_leaves_t):
            return False, ()

        def _and_guard(g1: Expr | None, g2: Expr | None) -> Expr | None:
            if g1 is None:
                return g2
            if g2 is None:
                return g1
            return Expr(BOOL_T, "and", (g1, g2))

        def _conjoin_all(parts: Sequence[Expr]) -> Expr | None:
            if not parts:
                return None
            if len(parts) == 1:
                return parts[0]
            return Expr(BOOL_T, "and", tuple(parts))

        def uses_any_acc(ex: Any) -> bool:
            if isinstance(ex, Expr):
                return _expr_uses_tok(ex, "fold_acc", acc_tok, self.folds, self.local_exprs)
            if isinstance(ex, tuple):
                return any(uses_any_acc(a) for a in ex)
            return False

        def uses_other_acc(ex: Any, self_idx: int) -> bool:
            seen: set[int] = set()
            seen_folds: set[int] = set()
            seen_locals: set[tuple[int, int]] = set()

            def walk(n: Any) -> bool:
                if isinstance(n, Expr):
                    nid = id(n)
                    if nid in seen:
                        return False
                    seen.add(nid)
                    if n.op == "fold_acc" and int(n.args[0]) == acc_tok and int(n.args[1]) != self_idx:
                        return True
                    if n.op == "fold_eval":
                        fid2 = int(n.args[0])
                        if fid2 not in seen_folds and fid2 in self.folds:
                            seen_folds.add(fid2)
                            fd2 = self.folds[fid2]
                            return (
                                walk(fd2.coll)
                                or walk(fd2.init_leaves)
                                or walk(fd2.body_leaves)
                                or walk(fd2.sentinel_checks)
                            )
                    if n.op == "local_leaf":
                        lk = (int(n.args[0]), int(n.args[1]))
                        if lk not in seen_locals and lk[0] in self.local_exprs and lk[1] < len(self.local_exprs[lk[0]]):
                            seen_locals.add(lk)
                            if walk(self.local_exprs[lk[0]][lk[1]]):
                                return True
                    return any(walk(a) for a in n.args)
                if isinstance(n, tuple):
                    return any(walk(a) for a in n)
                return False

            return walk(ex)

        def uses_row(ex: Any) -> bool:
            if isinstance(ex, Expr):
                return _expr_uses_tok(ex, "row_leaf", row_tok, self.folds, self.local_exprs)
            if isinstance(ex, tuple):
                return any(uses_row(a) for a in ex)
            return False

        def is_var(ex: Expr, kind: str, tok: int, idx: int) -> bool:
            return ex.op == kind and int(ex.args[0]) == tok and int(ex.args[1]) == idx

        def is_expr_plus_const(ex: Expr, base: Expr, delta: int) -> bool:
            ex = self._unfold_for_order_check(ex)
            if ex.op == "iadd":
                a0, a1 = self._unfold_for_order_check(ex.args[0]), self._unfold_for_order_check(ex.args[1])
                if a0 == base and a1.op == "const" and int(a1.args[0]) == delta:
                    return True
                if a1 == base and a0.op == "const" and int(a0.args[0]) == delta:
                    return True
            if ex.op == "isub":
                a0, a1 = self._unfold_for_order_check(ex.args[0]), self._unfold_for_order_check(ex.args[1])
                if a0 == base and a1.op == "const" and int(a1.args[0]) == -delta:
                    return True
            return False

        elem_n = len(val_leaves(elem_ty))

        # Discover provably unique subsets of row leaves when `coll` is `set_map(...)` (or filtered).
        unique_row_subsets: list[set[int]] = []
        coll_unwrapped = self._unfold_for_order_check(coll)
        while coll_unwrapped.op == "set_filter":
            coll_unwrapped = self._unfold_for_order_check(coll_unwrapped.args[0])
        if coll_unwrapped.op == "set_map":
            src_s, map_tok, out_l = coll_unwrapped.args[0], int(coll_unwrapped.args[1]), coll_unwrapped.args[2]
            if isinstance(src_s, Expr) and isinstance(src_s.ty, SetT) and src_s.ty.elem is not None:
                base_n = len(val_leaves(src_s.ty.elem))
                if base_n >= 1:
                    # Map each base row leaf to which output leaf position(s) directly expose it.
                    src_to_out: dict[int, int] = {}
                    for oi, oe in enumerate(out_l):
                        oe_u = self._unfold_for_order_check(oe)
                        if oe_u.op == "row_leaf" and int(oe_u.args[0]) == map_tok:
                            src_to_out.setdefault(int(oe_u.args[1]), oi)
                    if len(src_to_out) == base_n:
                        unique_row_subsets.append(set(src_to_out.values()))

        def is_injective_key(k_leaves: tuple[Expr, ...]) -> bool:
            if any(uses_any_acc(ke) for ke in k_leaves):
                return False
            if elem_n >= 1:
                unfolded_k = tuple(self._unfold_for_order_check(ke) for ke in k_leaves)
                row_idxs = {
                    int(ke.args[1])
                    for ke in unfolded_k
                    if ke.op == "row_leaf" and int(ke.args[0]) == row_tok
                }
                if row_idxs == set(range(elem_n)):
                    return True
                for uset in unique_row_subsets:
                    if uset.issubset(row_idxs):
                        return True
            # Provable bijections on single scalar int element: affine offset / negation / rank.
            if elem_n == 1 and elem_ty == INT_T and len(k_leaves) == 1:
                ke0 = self._unfold_for_order_check(k_leaves[0])
                if ke0.op == "iuminus" and is_var(self._unfold_for_order_check(ke0.args[0]), "row_leaf", row_tok, 0):
                    return True
                if ke0.op in ("iadd", "isub"):
                    x0 = self._unfold_for_order_check(ke0.args[0])
                    y0 = self._unfold_for_order_check(ke0.args[1])
                    if (is_var(x0, "row_leaf", row_tok, 0) and not uses_any_acc(y0) and not uses_row(y0)) or (
                        is_var(y0, "row_leaf", row_tok, 0) and not uses_any_acc(x0) and not uses_row(x0)
                    ):
                        return True
                # Integer rank: `base + coll.filter(o => o < e).size()` on Set[int].
                rank_cand: Expr | None = None
                if ke0.op == "iadd":
                    x0, y0 = ke0.args[0], ke0.args[1]
                    if not uses_any_acc(x0) and not uses_row(x0):
                        rank_cand = self._unfold_for_order_check(y0)
                    elif not uses_any_acc(y0) and not uses_row(y0):
                        rank_cand = self._unfold_for_order_check(x0)
                else:
                    rank_cand = ke0
                if rank_cand is not None and rank_cand.op == "set_size":
                    sf = self._unfold_for_order_check(rank_cand.args[0])
                    if sf.op == "set_filter" and sf.args[0] == coll:
                        ftok, fpred = int(sf.args[1]), self._unfold_for_order_check(sf.args[2])
                        if fpred.op in ("ilt", "igt"):
                            fa, fb = fpred.args[0], fpred.args[1]
                            if (
                                is_var(fa, "row_leaf", ftok, 0) and is_var(fb, "row_leaf", row_tok, 0)
                            ) or (
                                is_var(fb, "row_leaf", ftok, 0) and is_var(fa, "row_leaf", row_tok, 0)
                            ):
                                return True
            return False

        def only_reads_self_at_key(ex: Any, self_idx: int, k_leaves: tuple[Expr, ...]) -> bool:
            if isinstance(ex, Expr):
                ex = self._unfold_for_order_check(ex)
                if not uses_any_acc(ex):
                    return True
                if (
                    ex.op == "map_lookup"
                    and is_var(ex.args[0], "fold_acc", acc_tok, self_idx)
                    and ex.args[1] == k_leaves
                ):
                    return True
                if (
                    ex.op == "set_contains"
                    and ex.args[0].op == "map_keys"
                    and is_var(ex.args[0].args[0], "fold_acc", acc_tok, self_idx)
                    and ex.args[1] == k_leaves
                ):
                    return True
                if ex.op in ("fold_acc", "fold_eval", "local_leaf"):
                    return False
                return all(only_reads_self_at_key(a, self_idx, k_leaves) for a in ex.args)
            if isinstance(ex, tuple):
                return all(only_reads_self_at_key(a, self_idx, k_leaves) for a in ex)
            return True

        def only_reads_self_list_at_idx(ex: Any, self_idx: int, idx_e: Expr) -> bool:
            if isinstance(ex, Expr):
                ex = self._unfold_for_order_check(ex)
                if not uses_any_acc(ex):
                    return True
                if (
                    ex.op == "list_nth"
                    and is_var(ex.args[0], "fold_acc", acc_tok, self_idx)
                    and self._unfold_for_order_check(ex.args[1]) == idx_e
                ):
                    return True
                if (
                    ex.op == "list_length"
                    and is_var(ex.args[0], "fold_acc", acc_tok, self_idx)
                ):
                    return True
                if ex.op in ("fold_acc", "fold_eval", "local_leaf"):
                    return False
                return all(only_reads_self_list_at_idx(a, self_idx, idx_e) for a in ex.args)
            if isinstance(ex, tuple):
                return all(only_reads_self_list_at_idx(a, self_idx, idx_e) for a in ex)
            return True

        def merge_tags(t1: Any, t2: Any) -> Any:
            if t1 is None or t2 is None:
                return None
            if t1 == "id":
                return t2
            if t2 == "id":
                return t1
            if t1 == t2:
                return t1
            if (
                isinstance(t1, tuple)
                and isinstance(t2, tuple)
                and len(t1) == 2
                and len(t2) == 2
                and t1[0] == "map_ac"
                and t2[0] == "map_ac"
                and len(t1[1]) == len(t2[1])
            ):
                merged_sub = tuple(merge_tags(a, b) for a, b in zip(t1[1], t2[1]))
                if all(m is not None for m in merged_sub):
                    return ("map_ac", merged_sub)
            return None

        # Whole-accumulator record/tuple max/min check (e.g. `if (cand.k > best.k) cand else best`
        # when key is injective or has a deterministic tie-break covering injective leaves).
        def check_whole_record_minmax() -> tuple[bool, tuple[tuple[Expr | None, Expr, Expr], ...]]:
            if len(body_leaves) < 2:
                return False, ()
            shared_cond: Expr | None = None
            cand_leaves: list[Expr | None] = []
            for idx, bl in enumerate(body_leaves):
                u = self._unfold_for_order_check(bl)
                while u.op == "seq":
                    if uses_any_acc(u.args[0]):
                        return False, ()
                    u = self._unfold_for_order_check(u.args[1])
                if is_var(u, "fold_acc", acc_tok, idx):
                    cand_leaves.append(None)
                    continue
                if u.op != "ite":
                    return False, ()
                c_e = self._unfold_for_order_check(u.args[0])
                t_e, e_e = self._unfold_for_order_check(u.args[1]), self._unfold_for_order_check(u.args[2])
                if is_var(e_e, "fold_acc", acc_tok, idx) and not uses_any_acc(t_e):
                    pass
                elif is_var(t_e, "fold_acc", acc_tok, idx) and not uses_any_acc(e_e):
                    c_e = Expr(BOOL_T, "not", (c_e,))
                    t_e = e_e
                else:
                    return False, ()
                if shared_cond is None:
                    shared_cond = c_e
                elif shared_cond != c_e:
                    return False, ()
                cand_leaves.append(t_e)
            if shared_cond is None:
                return False, ()

            # Strip outer row-only filter conjuncts from shared_cond: `P(row) and Q(acc, row)`.
            core_cond = shared_cond
            filter_conjs: list[Expr] = []
            while core_cond.op == "and":
                acc_positions = [i for i, a in enumerate(core_cond.args) if uses_any_acc(a)]
                if len(acc_positions) != 1:
                    return False, ()
                acc_pos = acc_positions[0]
                if not all(a.quint_total for a in core_cond.args[acc_pos + 1:]):
                    return False, ()
                for i, a in enumerate(core_cond.args):
                    if i != acc_pos:
                        filter_conjs.append(a)
                core_cond = self._unfold_for_order_check(core_cond.args[acc_pos])

            def parse_strict_order(
                cnd: Expr,
            ) -> tuple[list[tuple[int, Expr, str]], list[tuple[Expr | None, Expr, Expr]]] | None:
                """Return (order_keys, sentinels) functionally without mutating shared state."""
                cnd = self._unfold_for_order_check(cnd)
                if cnd.op in ("ilt", "igt"):
                    ca, cb = self._unfold_for_order_check(cnd.args[0]), self._unfold_for_order_check(cnd.args[1])
                    if ca.op == "fold_acc" and int(ca.args[0]) == acc_tok and not uses_any_acc(cb):
                        k_idx = int(ca.args[1])
                        if cand_leaves[k_idx] == cb:
                            return ([(k_idx, cb, "max" if cnd.op == "ilt" else "min")], [])
                    if cb.op == "fold_acc" and int(cb.args[0]) == acc_tok and not uses_any_acc(ca):
                        k_idx = int(cb.args[1])
                        if cand_leaves[k_idx] == ca:
                            return ([(k_idx, ca, "max" if cnd.op == "igt" else "min")], [])
                if cnd.op == "or" and len(cnd.args) == 2:
                    d0, d1 = self._unfold_for_order_check(cnd.args[0]), self._unfold_for_order_check(cnd.args[1])
                    # Case 1: Sentinel `acc[k] == init[k] or cmp`
                    for eq_p, rest_p in ((d0, d1), (d1, d0)):
                        if eq_p.op == "eq":
                            ea, eb = self._unfold_for_order_check(eq_p.args[0]), self._unfold_for_order_check(eq_p.args[1])
                            s_idx: int | None = None
                            s_val: Expr | None = None
                            if ea.op == "fold_acc" and int(ea.args[0]) == acc_tok and not uses_any_acc(eb) and not uses_row(eb):
                                s_idx, s_val = int(ea.args[1]), eb
                            elif eb.op == "fold_acc" and int(eb.args[0]) == acc_tok and not uses_any_acc(ea) and not uses_row(ea):
                                s_idx, s_val = int(eb.args[1]), ea
                            if s_idx is not None and s_val is not None and s_val == init_leaves[s_idx] and cand_leaves[s_idx] is not None:
                                sub = parse_strict_order(rest_p)
                                if sub is not None:
                                    sub_keys, sub_sents = sub
                                    c_lf = cand_leaves[s_idx]
                                    assert c_lf is not None
                                    return (sub_keys, [(None, c_lf, s_val)] + sub_sents)
                    # Case 2: Lexicographic tie-break `(k1 > best.k1) or (k1 == best.k1 and rest)`
                    for p_head, p_tie in ((d0, d1), (d1, d0)):
                        head_res = parse_strict_order(p_head)
                        if head_res is not None and len(head_res[0]) == 1 and p_tie.op == "and" and len(p_tie.args) == 2:
                            hk_idx, h_cand, _ = head_res[0][0]
                            t0, t1 = self._unfold_for_order_check(p_tie.args[0]), self._unfold_for_order_check(p_tie.args[1])
                            for eq_t, next_ord_e in ((t0, t1), (t1, t0)):
                                if eq_t.op == "eq":
                                    ea, eb = self._unfold_for_order_check(eq_t.args[0]), self._unfold_for_order_check(eq_t.args[1])
                                    eq_ok = (
                                        (is_var(ea, "fold_acc", acc_tok, hk_idx) and eb == h_cand)
                                        or (is_var(eb, "fold_acc", acc_tok, hk_idx) and ea == h_cand)
                                    )
                                    if eq_ok:
                                        tail_res = parse_strict_order(next_ord_e)
                                        if tail_res is not None:
                                            return (head_res[0] + tail_res[0], head_res[1] + tail_res[1])
                return None

            parsed = parse_strict_order(core_cond)
            if parsed is not None:
                ord_keys, parsed_sents = parsed
                if is_injective_key(tuple(ce for _, ce, _ in ord_keys)):
                    active_g = _conjoin_all(filter_conjs)
                    guarded_sents = tuple((_and_guard(active_g, sg), se, sv) for sg, se, sv in parsed_sents)
                    return True, guarded_sents
            return False, ()

        ok_rec, rec_s = check_whole_record_minmax()
        if ok_rec:
            return True, rec_s

        def check_ac_expr(
            raw_b: Expr,
            self_kind: str,
            self_tok: int,
            self_idx: int,
            init_i: Expr | None,
            sentinels: list[tuple[Expr | None, Expr, Expr]],
            allow_map: bool,
            active_guard: Expr | None = None,
        ) -> Any:
            b = self._unfold_for_order_check(raw_b)
            while b.op == "seq":
                if _expr_uses_tok(b.args[0], self_kind, self_tok, self.folds, self.local_exprs):
                    return None
                b = self._unfold_for_order_check(b.args[1])

            def uses_self_tok(ex: Any) -> bool:
                if isinstance(ex, Expr):
                    return _expr_uses_tok(ex, self_kind, self_tok, self.folds, self.local_exprs)
                if isinstance(ex, tuple):
                    return any(uses_self_tok(a) for a in ex)
                return False

            if self_kind == "fold_acc" and uses_other_acc(b, self_idx):
                return None
            if is_var(b, self_kind, self_tok, self_idx):
                return "id"
            if not uses_self_tok(b) and not uses_row(b):
                return ("const", b)

            if b.op in ("and", "or"):
                self_positions = [i for i, arg in enumerate(b.args) if is_var(arg, self_kind, self_tok, self_idx)]
                if (
                    len(self_positions) == 1
                    and all(not uses_self_tok(arg) for i, arg in enumerate(b.args) if i != self_positions[0])
                    and all(arg.quint_total for arg in b.args[self_positions[0] + 1:])
                ):
                    return b.op
            if b.op in ("iadd", "imul", "max", "min"):
                x, y = b.args[0], b.args[1]
                if (is_var(x, self_kind, self_tok, self_idx) and not uses_self_tok(y)) or (
                    is_var(y, self_kind, self_tok, self_idx) and not uses_self_tok(x)
                ):
                    return b.op
            if b.op == "isub":
                x, y = b.args[0], b.args[1]
                if is_var(x, self_kind, self_tok, self_idx) and not uses_self_tok(y):
                    return "isub"

            if b.op in ("set_union", "set_intersect"):
                x, y = b.args[0], b.args[1]
                if (is_var(x, self_kind, self_tok, self_idx) and not uses_self_tok(y)) or (
                    is_var(y, self_kind, self_tok, self_idx) and not uses_self_tok(x)
                ):
                    return b.op
            if b.op == "set_exclude":
                x, y = b.args[0], b.args[1]
                if is_var(x, self_kind, self_tok, self_idx) and not uses_self_tok(y):
                    return "set_exclude"

            if b.op == "ite":
                cond, t_br, e_br = self._unfold_for_order_check(b.args[0]), b.args[1], b.args[2]
                if not uses_self_tok(cond):
                    t_s: list[tuple[Expr | None, Expr, Expr]] = []
                    t_tag = check_ac_expr(
                        t_br, self_kind, self_tok, self_idx, init_i, t_s, allow_map,
                        active_guard=_and_guard(active_guard, cond),
                    )
                    if t_tag is None:
                        return None
                    e_s: list[tuple[Expr | None, Expr, Expr]] = []
                    e_tag = check_ac_expr(
                        e_br, self_kind, self_tok, self_idx, init_i, e_s, allow_map,
                        active_guard=_and_guard(active_guard, make_not(cond)),
                    )
                    merged = merge_tags(t_tag, e_tag)
                    if merged is not None:
                        sentinels.extend(t_s)
                        sentinels.extend(e_s)
                    return merged
                # Filtered AC reduction: `if (P(row) and Q(acc, row)) t else acc` <=> `if (P) (if (Q) t else acc) else acc`.
                if cond.op == "and" and is_var(self._unfold_for_order_check(e_br), self_kind, self_tok, self_idx):
                    acc_positions = [i for i, a in enumerate(cond.args) if uses_self_tok(a)]
                    if len(acc_positions) == 1:
                        acc_pos = acc_positions[0]
                        if all(a.quint_total for a in cond.args[acc_pos + 1:]):
                            filter_parts = [a for i, a in enumerate(cond.args) if i != acc_pos]
                            next_g = _and_guard(active_guard, _conjoin_all(filter_parts))
                            return check_ac_expr(
                                Expr(b.ty, "ite", (cond.args[acc_pos], t_br, e_br)),
                                self_kind,
                                self_tok,
                                self_idx,
                                init_i,
                                sentinels,
                                allow_map,
                                active_guard=next_g,
                            )
                if cond.op in ("ilt", "ilte", "igt", "igte"):
                    ca = self._unfold_for_order_check(cond.args[0])
                    cb = self._unfold_for_order_check(cond.args[1])
                    t_u = self._unfold_for_order_check(t_br)
                    e_u = self._unfold_for_order_check(e_br)
                    other: Expr | None = None
                    acc_is_left = False
                    if is_var(ca, self_kind, self_tok, self_idx) and not uses_self_tok(cb):
                        other = cb
                        acc_is_left = True
                    elif is_var(cb, self_kind, self_tok, self_idx) and not uses_self_tok(ca):
                        other = ca
                        acc_is_left = False
                    if other is not None:
                        is_lt_like = cond.op in ("ilt", "ilte")
                        is_non_strict = cond.op in ("ilte", "igte")
                        # acc_smaller_when_true: True iff cond==true means acc <= other (or acc < other)
                        acc_smaller_when_true = is_lt_like if acc_is_left else (not is_lt_like)
                        if t_u == other and is_var(e_u, self_kind, self_tok, self_idx):
                            return "max" if acc_smaller_when_true else "min"
                        if is_var(t_u, self_kind, self_tok, self_idx) and e_u == other:
                            return "min" if acc_smaller_when_true else "max"
                        # `if (c >= acc) c + 1 else acc` == `max(acc, c + 1)`
                        # `if (acc > c) acc else c + 1` == `max(acc, c + 1)`
                        if acc_smaller_when_true and is_non_strict and is_expr_plus_const(t_u, other, 1) and is_var(e_u, self_kind, self_tok, self_idx):
                            return "max"
                        if (not acc_smaller_when_true) and (not is_non_strict) and is_var(t_u, self_kind, self_tok, self_idx) and is_expr_plus_const(e_u, other, 1):
                            return "max"
                        # `if (c <= acc) c - 1 else acc` == `min(acc, c - 1)`
                        # `if (acc < c) acc else c - 1` == `min(acc, c - 1)`
                        if (not acc_smaller_when_true) and is_non_strict and is_expr_plus_const(t_u, other, -1) and is_var(e_u, self_kind, self_tok, self_idx):
                            return "min"
                        if acc_smaller_when_true and (not is_non_strict) and is_var(t_u, self_kind, self_tok, self_idx) and is_expr_plus_const(e_u, other, -1):
                            return "min"
                if (
                    init_i is not None
                    and cond.op == "or"
                    and len(cond.args) == 2
                    and is_var(self._unfold_for_order_check(e_br), self_kind, self_tok, self_idx)
                    and not uses_self_tok(t_br)
                ):
                    t_u = self._unfold_for_order_check(t_br)
                    d0, d1 = self._unfold_for_order_check(cond.args[0]), self._unfold_for_order_check(cond.args[1])
                    for eq_part, cmp_part in ((d0, d1), (d1, d0)):
                        if eq_part.op == "eq" and cmp_part.op in ("ilt", "ilte", "igt", "igte"):
                            ea, eb = self._unfold_for_order_check(eq_part.args[0]), self._unfold_for_order_check(eq_part.args[1])
                            s_cand: Expr | None = None
                            if is_var(ea, self_kind, self_tok, self_idx) and not uses_self_tok(eb) and not uses_row(eb):
                                s_cand = eb
                            elif is_var(eb, self_kind, self_tok, self_idx) and not uses_self_tok(ea) and not uses_row(ea):
                                s_cand = ea
                            if s_cand is not None and s_cand == init_i:
                                ca, cb = self._unfold_for_order_check(cmp_part.args[0]), self._unfold_for_order_check(cmp_part.args[1])
                                is_lt_like = cmp_part.op in ("ilt", "ilte")
                                if is_var(ca, self_kind, self_tok, self_idx) and cb == t_u:
                                    sentinels.append((active_guard, t_u, s_cand))
                                    return ("sentinel_max" if is_lt_like else "sentinel_min", s_cand)
                                if is_var(cb, self_kind, self_tok, self_idx) and ca == t_u:
                                    sentinels.append((active_guard, t_u, s_cand))
                                    return ("sentinel_min" if is_lt_like else "sentinel_max", s_cand)

            if allow_map and self_kind == "fold_acc":
                if b.op == "list_replace_at":
                    xs_e, idx_e, elem_leaves = b.args[0], self._unfold_for_order_check(b.args[1]), b.args[2]
                    if (
                        is_var(xs_e, self_kind, self_tok, self_idx)
                        and not uses_any_acc(idx_e)
                        and is_injective_key((idx_e,))
                        and all(only_reads_self_list_at_idx(ve, self_idx, idx_e) for ve in elem_leaves)
                    ):
                        return ("list_inj", idx_e)
                if b.op in ("map_put", "map_set"):
                    m_e, k_leaves, v_leaves = b.args[0], b.args[1], b.args[2]
                    if is_var(m_e, self_kind, self_tok, self_idx) and all(not uses_any_acc(ke) for ke in k_leaves):
                        if is_injective_key(k_leaves) and all(
                            only_reads_self_at_key(ve, self_idx, k_leaves) for ve in v_leaves
                        ):
                            return ("map_inj", k_leaves)
                        if all(not uses_any_acc(ve) and not uses_row(ve) for ve in v_leaves):
                            return ("map_const", b.op, v_leaves)
                if b.op == "map_set_by":
                    m_e, k_leaves, mtok, v_leaves = b.args[0], b.args[1], int(b.args[2]), b.args[3]
                    if (
                        is_var(m_e, self_kind, self_tok, self_idx)
                        and all(not uses_any_acc(ke) for ke in k_leaves)
                        and all(not uses_any_acc(ve) for ve in v_leaves)
                    ):
                        if is_injective_key(k_leaves):
                            return ("map_inj", k_leaves)
                        sub_s: list[tuple[Expr | None, Expr, Expr]] = []
                        sub_tags = tuple(
                            check_ac_expr(ve, "map_val_leaf", mtok, j, None, sub_s, allow_map=False)
                            for j, ve in enumerate(v_leaves)
                        )
                        if all(st is not None for st in sub_tags):
                            return ("map_ac", sub_tags)

            return None

        sentinels: list[tuple[Expr | None, Expr, Expr]] = []
        for idx, (bl, il) in enumerate(zip(body_leaves, init_leaves)):
            if check_ac_expr(bl, "fold_acc", acc_tok, idx, il, sentinels, allow_map=True) is None:
                return False, ()
        return True, tuple(sentinels)

    # ---- Nondeterministic Domains & CPS Hierarchical ActionTree Builder ----

    def _lower_domain(self, x: dict[str, Any], env: dict[str, Val]) -> Domain | None:
        """Lower a oneOf domain AST node into a Domain (returns None for empty set literal)."""
        off = 0
        if x.get("kind") == "app" and x.get("opcode") == "exclude":
            a0, a1 = x["args"]
            if a0.get("kind") == "app" and a0.get("opcode") == "powerset":
                if (
                    a1.get("kind") == "app"
                    and a1.get("opcode") == "Set"
                    and len(a1.get("args", [])) == 1
                    and a1["args"][0].get("kind") == "app"
                    and a1["args"][0].get("opcode") == "Set"
                    and len(a1["args"][0].get("args", [])) == 0
                ):
                    off = 1
                    x = a0
                else:
                    raise Unsupported("powerset exclusion other than Set(Set()) unsupported")
        if x.get("kind") == "app" and x.get("opcode") == "powerset":
            self.classes.add("powerset_domain")
            xs = self.value(x["args"][0], env)
            require(is_set_expr(xs), "powerset requires Set")
            assert isinstance(xs, Expr)
            if xs.ty.elem is None:
                # powerset(Set()) = Set(Set()); exclude(Set(Set())) = empty
                require(xs.quint_total, "partial empty powerset domain unsupported")
                if off == 1:
                    return None
                inf = self._inferred_node_type(x)
                res_t = inf.elem if isinstance(inf, SetT) and inf.elem is not None else EMPTY_SET_T
                xs_c = coerce_val(xs, res_t) if isinstance(res_t, SetT) and is_concrete_type(res_t) else xs
                assert isinstance(xs_c, Expr)
                return Domain("powerset", xs_c, offset=0, result_ty=res_t)
            return Domain("powerset", xs, offset=off, result_ty=xs.ty)
        if x.get("kind") == "app" and x.get("opcode") == "setOfMaps":
            self.classes.add("set_of_maps_domain")
            xs = self.value(x["args"][0], env)
            ys = self.value(x["args"][1], env)
            require(is_set_expr(xs) and is_set_expr(ys), "setOfMaps requires two Sets")
            assert isinstance(xs, Expr) and isinstance(ys, Expr)
            inf = self._inferred_node_type(x)
            kt = xs.ty.elem
            vt = ys.ty.elem
            if isinstance(inf, SetT) and isinstance(inf.elem, MapT):
                if kt is None:
                    kt = inf.elem.key
                if vt is None:
                    vt = inf.elem.val
            require(kt is not None and vt is not None, "untyped empty setOfMaps domain unsupported")
            assert kt is not None and vt is not None
            xs_c = coerce_val(xs, SetT(kt))
            ys_c = coerce_val(ys, SetT(vt))
            assert isinstance(xs_c, Expr) and isinstance(ys_c, Expr)
            mt = MapT(kt, vt)
            self._note_type_classes(mt)
            return Domain("setOfMaps", xs_c, ys_c, result_ty=mt)

        xs = self.value(x, env)
        require(is_set_expr(xs), "oneOf requires bounded Set")
        assert isinstance(xs, Expr)
        if xs.op == "set_empty" or xs.ty.elem is None:
            require(xs.quint_total, "partial empty oneOf domain unsupported")
            return None
        if has_state_dep(xs) or xs.op not in ("set_lit", "set_range"):
            self.classes.add("dynamic_oneof")
        return Domain("set", xs, result_ty=xs.ty.elem)

    def _pick_val(self, dom: Domain, pick_idx: int) -> Val:
        idx = Expr(INT_T, "pick_index", (pick_idx,))
        if dom.kind == "powerset":
            assert isinstance(dom.result_ty, SetT)
            return Expr(dom.result_ty, "domain_powerset", (dom.xs, idx, dom.offset))
        if dom.kind == "setOfMaps":
            assert isinstance(dom.result_ty, MapT) and dom.ys is not None
            return Expr(dom.result_ty, "domain_map", (dom.xs, dom.ys, idx))
        assert dom.result_ty is not None
        leaves = val_leaves(dom.result_ty)
        if len(leaves) == 0:
            return TupVal(())
        if len(leaves) == 1:
            return unflatten_val([Expr(leaves[0], "set_at", (dom.xs, idx))], dom.result_ty)
        row = Expr(CompoundRefT(dom.result_ty), "set_at", (dom.xs, idx))
        return unflatten_val([Expr(lf, "set_at_leaf", (row, i)) for i, lf in enumerate(leaves)], dom.result_ty)

    def _flatten_assign(self, target: Val, rhs: Val) -> list[tuple[SlotSpec, Expr]]:
        if isinstance(target, dict):
            assert isinstance(rhs, dict)
            out: list[tuple[SlotSpec, Expr]] = []
            for k in sorted(target.keys()):
                out.extend(self._flatten_assign(target[k], rhs[k]))
            return out
        if isinstance(target, TupVal):
            assert isinstance(rhs, TupVal)
            out = []
            for tx, rx in zip(target.items, rhs.items):
                out.extend(self._flatten_assign(tx, rx))
            return out
        if isinstance(target, SumVal):
            assert isinstance(rhs, SumVal)
            out = self._flatten_assign(target.tag, rhs.tag)
            for (_, tc), (_, rc) in zip(target.cases, rhs.cases):
                out.extend(self._flatten_assign(tc, rc))
            return out
        assert isinstance(target, Expr) and target.op == "slot" and isinstance(rhs, Expr)
        slot: SlotSpec = target.args[0]
        crhs = coerce_val(rhs, slot.ty)
        assert isinstance(crhs, Expr)
        return [(slot, crhs)]

    def _make_leaf_node(
        self,
        tb: _TreeBuilder,
        checks: list[tuple[str, Expr]],
        writes: dict[str, Val],
        flushed_writes: frozenset[str] = frozenset(),
    ) -> int:
        require(
            writes.keys() == self.state.keys(),
            "incomplete next-state assignment (missing state vars)",
        )
        assigns: list[tuple[SlotSpec, Expr]] = []
        eff_checks: list[tuple[str, Expr]] = list(checks)
        for vname, _ in self.state_vars:
            if vname not in flushed_writes:
                for eff in val_effects(writes[vname]):
                    eff_checks.append(("assert", Expr(BOOL_T, "seq", (eff, con(BOOL_T, 1)))))
            assigns.extend(self._flatten_assign(self.state[vname], writes[vname]))
        pid = tb.add_plan(Plan(steps=tuple(eff_checks), assigns=tuple(assigns)))
        return tb.add_node("leaf", (pid,))

    def _flush_partial_writes(
        self,
        checks: list[tuple[str, Expr]],
        writes: dict[str, Val],
        flushed_writes: frozenset[str],
    ) -> tuple[list[tuple[str, Expr]], frozenset[str]]:
        """Force partial RHS traps of pending writes in exact lexical order before control ops."""
        new_checks = list(checks)
        new_flushed = set(flushed_writes)
        seen_ids: set[int] = set()
        seen_row_keys: set[tuple[str, int]] = set()
        for vname, rhs_val in writes.items():
            if vname in new_flushed:
                continue
            if quint_total_val(rhs_val):
                continue
            for pe in _partial_leaves(rhs_val):
                if id(pe) in seen_ids:
                    continue
                if pe.op in ("map_get_leaf", "set_at_leaf", "list_nth_leaf", "list_head_leaf"):
                    rk = (pe.op, id(pe.args[0]))
                    if rk in seen_row_keys:
                        continue
                    seen_row_keys.add(rk)
                seen_ids.add(id(pe))
                new_checks.append(("assert", Expr(BOOL_T, "seq", (pe, con(BOOL_T, 1)))))
            new_flushed.add(vname)
        return new_checks, frozenset(new_flushed)

    def _build_tree_cps(
        self,
        tb: _TreeBuilder,
        x: dict[str, Any],
        env: dict[str, Val],
        cont: tuple[tuple[dict[str, Any], dict[str, Val]], ...],
        checks: list[tuple[str, Expr]],
        writes: dict[str, Val],
        flushed_writes: frozenset[str] = frozenset(),
    ) -> int:
        k = x["kind"]

        def wrap_checks(chk_list: list[tuple[str, Expr]], child_id: int) -> int:
            if not chk_list:
                return child_id
            return tb.add_node("guard", (tuple(chk_list), child_id))

        def finish_step(
            next_checks: list[tuple[str, Expr]],
            next_writes: dict[str, Val],
            next_flushed: frozenset[str],
        ) -> int:
            if cont:
                nxt_node, nxt_env = cont[0]
                return self._build_tree_cps(
                    tb, nxt_node, nxt_env, cont[1:], next_checks, next_writes, next_flushed
                )
            return self._make_leaf_node(tb, next_checks, next_writes, next_flushed)

        if k == "let":
            d = x["opdef"]
            q = d.get("qualifier")
            name = d["name"]
            expr = d["expr"]
            if q == "nondet":
                cur_checks, cur_flushed = self._flush_partial_writes(checks, writes, flushed_writes)
                require(
                    expr.get("kind") == "app" and expr.get("opcode") == "oneOf",
                    "only finite oneOf supported in nondet",
                )
                dom_arg = expr["args"][0]
                if dom_arg.get("kind") == "app" and dom_arg.get("opcode") == "setOfMaps":
                    xs_probe = self.value(dom_arg["args"][0], env)
                    ys_probe = self.value(dom_arg["args"][1], env)
                    require(is_set_expr(xs_probe) and is_set_expr(ys_probe), "setOfMaps requires two Sets")
                    assert isinstance(xs_probe, Expr) and isinstance(ys_probe, Expr)
                    if xs_probe.op == "set_empty" and xs_probe.ty.elem is None:
                        require(xs_probe.quint_total, "partial empty setOfMaps domain unsupported")
                        empty_map_val: Expr = Expr(EMPTY_MAP_T, "map_empty", ())
                        if not ys_probe.quint_total:
                            empty_map_val = Expr(EMPTY_MAP_T, "seq", (ys_probe, empty_map_val))
                        new_env = dict(env)
                        if name != "_":
                            new_env[name] = empty_map_val
                        return self._build_tree_cps(tb, x["expr"], new_env, cont, cur_checks, writes, cur_flushed)
                dom = self._lower_domain(dom_arg, env)
                if dom is None:
                    dead = tb.add_node("any", ())
                    return wrap_checks(cur_checks, dead)
                pidx = tb.alloc_pick(name if name != "_" else "pick")
                pval = self._pick_val(dom, pidx)
                new_env = dict(env)
                if name != "_":
                    new_env[name] = pval
                child_id = self._build_tree_cps(tb, x["expr"], new_env, cont, [], writes, cur_flushed)
                pick_node = tb.add_node("pick", (pidx, dom, child_id))
                return wrap_checks(cur_checks, pick_node)
            if q in ("def", "puredef", "action") and expr.get("kind") == "lambda":
                new_env = dict(env)
                if name != "_":
                    new_env[name] = ClosureVal(
                        expr, tuple(env.items()), is_action=(q == "action"), lexical_defs=self._lexical_defs
                    )
                return self._build_tree_cps(tb, x["expr"], new_env, cont, checks, writes, flushed_writes)
            require(q in ("val", "pureval"), f"unsupported action let qualifier: {q}")
            bound = self.value(expr, env)
            new_env = dict(env)
            if name != "_":
                new_env[name] = bound
            return self._build_tree_cps(tb, x["expr"], new_env, cont, checks, writes, flushed_writes)

        if k == "name":
            n = x["name"]
            if n in env and is_closure(env[n]):
                cl = env[n]
                assert isinstance(cl, ClosureVal)
                require(len(self._dyn_call_stack) < MAX_CALL_DEPTH, "closure call depth exceeded")
                body, b_env, eager = self._bind_lambda(cl.lam, [], dict(cl.env), "<action-closure>")
                cur_checks, cur_flushed = (
                    self._flush_partial_writes(checks, writes, flushed_writes) if eager else (checks, flushed_writes)
                )
                pre = [("assert", Expr(BOOL_T, "seq", (eff, con(BOOL_T, 1)))) for eff in eager]
                prev_lex = self._lexical_defs
                self._lexical_defs = cl.lexical_defs
                self._dyn_call_stack.append("<closure>")
                try:
                    return self._build_tree_cps(tb, body, b_env, cont, cur_checks + pre, writes, cur_flushed)
                finally:
                    self._dyn_call_stack.pop()
                    self._lexical_defs = prev_lex
            if n not in env and n in self.defs and self.defs[n].get("qualifier") == "action":
                body, b_env, eager = self._bind(n, [])
                cur_checks, cur_flushed = (
                    self._flush_partial_writes(checks, writes, flushed_writes) if eager else (checks, flushed_writes)
                )
                pre = [("assert", Expr(BOOL_T, "seq", (eff, con(BOOL_T, 1)))) for eff in eager]
                prev_lex = self._lexical_defs
                self._lexical_defs = prev_lex | {n}
                self._dyn_call_stack.append(n)
                try:
                    return self._build_tree_cps(tb, body, b_env, cont, cur_checks + pre, writes, cur_flushed)
                finally:
                    self._dyn_call_stack.pop()
                    self._lexical_defs = prev_lex

        if k == "app":
            op = x["opcode"]
            a = x["args"]
            if op in env and is_closure(env[op]):
                cl = env[op]
                assert isinstance(cl, ClosureVal)
                require(len(self._dyn_call_stack) < MAX_CALL_DEPTH, "closure call depth exceeded")
                arg_vals = [self.value(v, env) for v in a]
                body, b_env, eager = self._bind_lambda(cl.lam, arg_vals, dict(cl.env), "<action-closure>")
                cur_checks, cur_flushed = (
                    self._flush_partial_writes(checks, writes, flushed_writes) if eager else (checks, flushed_writes)
                )
                pre = [("assert", Expr(BOOL_T, "seq", (eff, con(BOOL_T, 1)))) for eff in eager]
                prev_lex = self._lexical_defs
                self._lexical_defs = cl.lexical_defs
                self._dyn_call_stack.append("<closure>")
                try:
                    return self._build_tree_cps(tb, body, b_env, cont, cur_checks + pre, writes, cur_flushed)
                finally:
                    self._dyn_call_stack.pop()
                    self._lexical_defs = prev_lex
            if op not in env and op in self.defs and self.defs[op].get("qualifier") == "action":
                arg_vals = [self.value(v, env) for v in a]
                body, b_env, eager = self._bind(op, arg_vals)
                cur_checks, cur_flushed = (
                    self._flush_partial_writes(checks, writes, flushed_writes) if eager else (checks, flushed_writes)
                )
                pre = [("assert", Expr(BOOL_T, "seq", (eff, con(BOOL_T, 1)))) for eff in eager]
                prev_lex = self._lexical_defs
                self._lexical_defs = prev_lex | {op}
                self._dyn_call_stack.append(op)
                try:
                    return self._build_tree_cps(tb, body, b_env, cont, cur_checks + pre, writes, cur_flushed)
                finally:
                    self._dyn_call_stack.pop()
                    self._lexical_defs = prev_lex
            if op == "assign":
                require(a[0].get("kind") == "name", "assign target must be state var")
                vname = a[0]["name"]
                require(vname in self.state, f"assign to unknown var: {vname}")
                require(vname not in writes, "multiple writes to same var in actionAll")
                rhs = coerce_empty(self.value(a[1], env), self.state[vname])
                return finish_step(checks, {**writes, vname: rhs}, flushed_writes)
            if op == "assert":
                cur_checks, cur_flushed = self._flush_partial_writes(checks, writes, flushed_writes)
                cond = self.value(a[0], env)
                require(is_scalar_expr(cond, "bool"), "assert requires bool")
                assert isinstance(cond, Expr)
                return finish_step(cur_checks + [("assert", cond)], writes, cur_flushed)
            if op == "actionAll":
                if not a:
                    return finish_step(checks, writes, flushed_writes)
                new_cont = tuple((c, env) for c in a[1:]) + cont
                return self._build_tree_cps(tb, a[0], env, new_cont, checks, writes, flushed_writes)
            if op == "actionAny":
                cur_checks, cur_flushed = self._flush_partial_writes(checks, writes, flushed_writes)
                if not a:
                    return wrap_checks(cur_checks, tb.add_node("any", ()))
                if len(a) == 1:
                    return self._build_tree_cps(tb, a[0], env, cont, cur_checks, writes, cur_flushed)
                children = tuple(
                    self._build_tree_cps(tb, child, env, cont, [], writes, cur_flushed) for child in a
                )
                return wrap_checks(cur_checks, tb.add_node("any", children))
            if op == "ite":
                cur_checks, cur_flushed = self._flush_partial_writes(checks, writes, flushed_writes)
                cond = self.value(a[0], env)
                require(is_scalar_expr(cond, "bool"), "action ite condition must be bool")
                assert isinstance(cond, Expr)
                left_id = self._build_tree_cps(tb, a[1], env, cont, [], writes, cur_flushed)
                right_id = self._build_tree_cps(tb, a[2], env, cont, [], writes, cur_flushed)
                return wrap_checks(cur_checks, tb.add_node("branch", (cond, left_id, right_id)))

        cur_checks, cur_flushed = self._flush_partial_writes(checks, writes, flushed_writes)
        guard = self.value(x, env)
        require(is_scalar_expr(guard, "bool"), f"expected bool guard in action, got {k}")
        assert isinstance(guard, Expr)
        return finish_step(cur_checks + [("guard", guard)], writes, cur_flushed)

    def build_action_tree(self, x: dict[str, Any], env: dict[str, Val] | None = None) -> ActionTree:
        tb = _TreeBuilder(max_nodes=max(MAX_TREE_NODES, self.max_plans * 16))
        root = self._build_tree_cps(tb, x, dict(env or {}), (), [], {})
        return tb.finish(root)

    # ---- Named Tests (`run`) Lowering ----

    def _try_static_nondet_choices(self, val: Expr) -> list[Val] | None:
        if val.op == "set_lit":
            require(len(val.args) > 0 and val.ty.elem is not None, "empty oneOf domain")
            require(
                all(all(fe.quint_total for fe in item) for item in val.args),
                "partial element inside oneOf domain unsupported",
            )
            if has_state_dep(val):
                return None
            out: list[Val] = []
            seen_items: list[tuple[Expr, ...]] = []
            assert val.ty.elem is not None
            for item in val.args:
                if item not in seen_items:
                    seen_items.append(item)
                    out.append(unflatten_val(item, val.ty.elem))
            return out
        if val.op == "set_range":
            lo_e, hi_e = val.args
            if lo_e.op == "const" and hi_e.op == "const":
                lo_v, hi_v = int(lo_e.args[0]), int(hi_e.args[0])
                if lo_v > hi_v:
                    return []
                require((hi_v - lo_v + 1) <= self.set_cap, "oneOf range too large")
                return [con(INT_T, v) for v in range(lo_v, hi_v + 1)]
            return None
        return None

    def _contains_run_ops(self, node: dict[str, Any]) -> bool:
        k = node.get("kind")
        if k == "name" and node.get("name") in self.init_aliases:
            return True
        if k == "app" and node.get("opcode") in ("then", "expect", "fail", "reps"):
            return True
        if k == "let" and node.get("opdef", {}).get("qualifier") in ("val", "pureval"):
            return self._contains_run_ops(node["expr"])
        return False

    def _eval_const_int(self, e: Val) -> int | None:
        if not isinstance(e, Expr) or e.ty != INT_T:
            return None
        if e.op == "const":
            return int(e.args[0])
        if e.op == "iadd":
            a, b = self._eval_const_int(e.args[0]), self._eval_const_int(e.args[1])
            return (a + b) if (a is not None and b is not None) else None
        if e.op == "isub":
            a, b = self._eval_const_int(e.args[0]), self._eval_const_int(e.args[1])
            return (a - b) if (a is not None and b is not None) else None
        if e.op == "imul":
            a, b = self._eval_const_int(e.args[0]), self._eval_const_int(e.args[1])
            return (a * b) if (a is not None and b is not None) else None
        if e.op == "iuminus":
            a = self._eval_const_int(e.args[0])
            return (-a) if a is not None else None
        if e.op == "set_size":
            s = e.args[0]
            if isinstance(s, Expr) and s.op == "set_range":
                lo = self._eval_const_int(s.args[0])
                hi = self._eval_const_int(s.args[1])
                if lo is not None and hi is not None:
                    return max(0, hi - lo + 1)
            if isinstance(s, Expr) and s.op == "set_lit" and all(
                all(fe.op == "const" for fe in row) for row in s.args
            ):
                return len({tuple(int(fe.args[0]) for fe in row) for row in s.args})
        if e.op == "list_length":
            xs = e.args[0]
            if isinstance(xs, Expr) and xs.op == "list_lit":
                return len(xs.args)
            if isinstance(xs, Expr) and xs.op == "list_range":
                lo = self._eval_const_int(xs.args[0])
                hi = self._eval_const_int(xs.args[1])
                if lo is not None and hi is not None:
                    return max(0, hi - lo)
        return None

    def _is_tree_deterministic(self, tree: ActionTree) -> bool:
        return (
            len(tree.plans) == 1
            and len(tree.pick_names) == 0
            and all(nd.kind in ("leaf", "guard") for nd in tree.nodes)
        )

    def _tree_has_state_dep(self, tree: ActionTree) -> bool:
        for nd in tree.nodes:
            if nd.kind == "guard" and any(has_state_dep(ce) for _, ce in nd.payload[0]):
                return True
            if nd.kind == "branch" and has_state_dep(nd.payload[0]):
                return True
            if nd.kind == "pick" and has_state_dep(nd.payload[1]):
                return True
        return any(has_state_dep(p) for p in tree.plans)

    def _expand_static_init_plans(self) -> list[Plan]:
        """Expand small static init trees (e.g. any { ... } or small literal oneOf) into concrete Plans."""
        plans: list[Plan] = []

        def walk(
            node: dict[str, Any],
            env: dict[str, Val],
            checks: list[tuple[str, Expr]],
            writes: dict[str, Val],
            cont: tuple[tuple[dict[str, Any], dict[str, Val]], ...],
            flushed_writes: frozenset[str] = frozenset(),
        ) -> None:
            require(len(plans) <= 16, "directed test starts with too many nondeterministic init branches")
            k = node["kind"]

            def done_step(nc: list[tuple[str, Expr]], nw: dict[str, Val], nf: frozenset[str]) -> None:
                if cont:
                    walk(cont[0][0], cont[0][1], nc, nw, cont[1:], nf)
                else:
                    require(nw.keys() == self.state.keys(), "incomplete init assignment")
                    assigns: list[tuple[SlotSpec, Expr]] = []
                    eff_checks: list[tuple[str, Expr]] = []
                    for vn, _ in self.state_vars:
                        rhs_v = nw[vn]
                        if vn not in nf:
                            for eff in val_effects(rhs_v):
                                eff_checks.append(("assert", Expr(BOOL_T, "seq", (eff, con(BOOL_T, 1)))))
                        assigns.extend(self._flatten_assign(self.state[vn], rhs_v))
                    p = Plan(steps=tuple(nc) + tuple(eff_checks), assigns=tuple(assigns))
                    if p not in plans:
                        plans.append(p)

            if k == "let":
                d = node["opdef"]
                q = d.get("qualifier")
                if q == "nondet":
                    cur_checks, cur_flushed = self._flush_partial_writes(checks, writes, flushed_writes)
                    ex = d["expr"]
                    require(ex.get("kind") == "app" and ex.get("opcode") == "oneOf", "only oneOf in init")
                    dom_ast = ex["args"][0]
                    # Support small static powerset in init (e.g. Set(8, 9).powerset().oneOf())
                    if dom_ast.get("kind") == "app" and dom_ast.get("opcode") == "powerset":
                        base_v = self.value(dom_ast["args"][0], env)
                        require(is_set_expr(base_v), "powerset requires Set")
                        assert isinstance(base_v, Expr)
                        base_ch = self._try_static_nondet_choices(base_v)
                        require(base_ch is not None and len(base_ch) <= 4, "static init powerset too large")
                        assert base_ch is not None and base_v.ty.elem is not None
                        for mask in range(1 << len(base_ch)):
                            sub_elems = [flatten_val(base_ch[bi], base_v.ty.elem) for bi in range(len(base_ch)) if (mask & (1 << bi))]
                            sub_set = Expr(base_v.ty, "set_lit", tuple(sub_elems)) if sub_elems else Expr(base_v.ty, "set_empty", ())
                            new_env = dict(env)
                            if d["name"] != "_":
                                new_env[d["name"]] = sub_set
                            walk(node["expr"], new_env, cur_checks, writes, cont, cur_flushed)
                        return
                    dom_v = self.value(dom_ast, env)
                    require(is_set_expr(dom_v), "oneOf requires Set")
                    assert isinstance(dom_v, Expr)
                    ch = self._try_static_nondet_choices(dom_v)
                    require(ch is not None and 1 <= len(ch) <= 16, "directed test starts with dynamic nondet init")
                    assert ch is not None
                    for c_val in ch:
                        new_env = dict(env)
                        if d["name"] != "_":
                            new_env[d["name"]] = c_val
                        walk(node["expr"], new_env, cur_checks, writes, cont, cur_flushed)
                    return
                require(q in ("val", "pureval"), f"unsupported init let: {q}")
                new_env = dict(env)
                if d["name"] != "_":
                    new_env[d["name"]] = self.value(d["expr"], env)
                walk(node["expr"], new_env, checks, writes, cont, flushed_writes)
                return
            if k == "name" and node["name"] not in env and node["name"] in self.defs and self.defs[node["name"]].get("qualifier") == "action":
                body, b_env, eager = self._bind(node["name"], [])
                cur_checks, cur_flushed = (
                    self._flush_partial_writes(checks, writes, flushed_writes)
                    if eager
                    else (checks, flushed_writes)
                )
                pre = [("assert", Expr(BOOL_T, "seq", (eff, con(BOOL_T, 1)))) for eff in eager]
                walk(body, b_env, cur_checks + pre, writes, cont, cur_flushed)
                return
            if k == "app":
                op = node["opcode"]
                a = node["args"]
                if op not in env and op in self.defs and self.defs[op].get("qualifier") == "action":
                    arg_vals = [self.value(v, env) for v in a]
                    body, b_env, eager = self._bind(op, arg_vals)
                    cur_checks, cur_flushed = (
                        self._flush_partial_writes(checks, writes, flushed_writes)
                        if eager
                        else (checks, flushed_writes)
                    )
                    pre = [("assert", Expr(BOOL_T, "seq", (eff, con(BOOL_T, 1)))) for eff in eager]
                    walk(body, b_env, cur_checks + pre, writes, cont, cur_flushed)
                    return
                if op == "assign":
                    vn = a[0]["name"]
                    rhs = coerce_empty(self.value(a[1], env), self.state[vn])
                    done_step(checks, {**writes, vn: rhs}, flushed_writes - {vn})
                    return
                if op == "assert":
                    cur_checks, cur_flushed = self._flush_partial_writes(checks, writes, flushed_writes)
                    cond = self.value(a[0], env)
                    assert isinstance(cond, Expr)
                    done_step(cur_checks + [("assert", cond)], writes, cur_flushed)
                    return
                if op == "actionAll":
                    if not a:
                        done_step(checks, writes, flushed_writes)
                    else:
                        walk(a[0], env, checks, writes, tuple((c, env) for c in a[1:]) + cont, flushed_writes)
                    return
                if op == "actionAny":
                    cur_checks, cur_flushed = self._flush_partial_writes(checks, writes, flushed_writes)
                    for child in a:
                        walk(child, env, list(cur_checks), dict(writes), cont, cur_flushed)
                    return
                if op == "ite":
                    cur_checks, cur_flushed = self._flush_partial_writes(checks, writes, flushed_writes)
                    cond = self.value(a[0], env)
                    assert isinstance(cond, Expr)
                    walk(a[1], env, cur_checks + [("guard", cond)], dict(writes), cont, cur_flushed)
                    walk(a[2], env, cur_checks + [("guard", make_not(cond))], dict(writes), cont, cur_flushed)
                    return
            cur_checks, cur_flushed = self._flush_partial_writes(checks, writes, flushed_writes)
            g = self.value(node, env)
            require(is_scalar_expr(g, "bool"), "expected bool guard in init")
            assert isinstance(g, Expr)
            done_step(cur_checks + [("guard", g)], writes, cur_flushed)

        walk({"kind": "name", "name": self.init_def_name}, {}, [], {}, (), frozenset())
        require(1 <= len(plans) <= 16, f"unsupported nondet init branch count in directed test ({len(plans)})")
        return plans

    def _lower_tests(self, init_is_det: bool, test_match: str) -> list[DirectedTest]:
        static_init_plans_cache: list[Plan] | None = None

        def get_static_init_plans() -> list[Plan]:
            nonlocal static_init_plans_cache
            if static_init_plans_cache is None:
                static_init_plans_cache = self._expand_static_init_plans()
            return static_init_plans_cache

        def expand_test_nondets(
            node: dict[str, Any], env: dict[str, Val], budget: int = 32
        ) -> list[tuple[dict[str, Any], dict[str, Val]]]:
            if node.get("kind") == "let":
                d = node["opdef"]
                q = d.get("qualifier")
                if q == "nondet":
                    ex = d["expr"]
                    require(
                        ex.get("kind") == "app" and ex.get("opcode") == "oneOf",
                        "only finite oneOf supported in test nondet",
                    )
                    dom_val = self.value(ex["args"][0], env)
                    require(is_set_expr(dom_val), "oneOf requires bounded Set")
                    assert isinstance(dom_val, Expr)
                    choices = self._try_static_nondet_choices(dom_val)
                    require(
                        choices is not None and 1 <= len(choices) <= budget,
                        "test nondet requires small finite static Set",
                    )
                    assert choices is not None
                    sub_budget = max(1, budget // len(choices))
                    out_cases: list[tuple[dict[str, Any], dict[str, Val]]] = []
                    for ch in choices:
                        new_env = dict(env)
                        if d["name"] != "_":
                            new_env[d["name"]] = ch
                        out_cases.extend(expand_test_nondets(node["expr"], new_env, sub_budget))
                        require(len(out_cases) <= 32, "test nondet case explosion")
                    return out_cases
                if q in ("val", "pureval") and self._contains_run_ops(node["expr"]):
                    bound = self.value(d["expr"], env)
                    new_env = dict(env)
                    if d["name"] != "_":
                        new_env[d["name"]] = bound
                    return expand_test_nondets(node["expr"], new_env, budget)
            return [(node, env)]

        def seq(node: dict[str, Any], env: dict[str, Val], stack: frozenset[str]) -> list[DirectedStep]:
            k = node.get("kind")
            if k == "let":
                d = node["opdef"]
                q = d.get("qualifier")
                if q in ("val", "pureval"):
                    bound = self.value(d["expr"], env)
                    new_env = dict(env)
                    if d["name"] != "_":
                        new_env[d["name"]] = bound
                    if self._contains_run_ops(node["expr"]):
                        return seq(node["expr"], new_env, stack)
                return [DirectedStep("action", self.build_action_tree(node, env))]

            if k == "name":
                n = node["name"]
                if n in self.init_aliases:
                    return [DirectedStep("init", None)]
                if n not in env and n in self.defs:
                    d = self.defs[n]
                    q = d.get("qualifier")
                    if q == "run" or (q == "action" and self._contains_run_ops(d["expr"])):
                        require(n not in stack, f"cyclic run helper: {n}")
                        return seq(d["expr"], {}, stack | {n})
                return [DirectedStep("action", self.build_action_tree(node, env))]

            if k == "app":
                op = node.get("opcode")
                a = node["args"]
                if op == "then":
                    return seq(a[0], env, stack) + seq(a[1], env, stack)
                if op == "expect":
                    cond = self.value(a[1], env)
                    require(is_scalar_expr(cond, "bool"), "expect condition must be bool")
                    assert isinstance(cond, Expr)
                    return seq(a[0], env, stack) + [DirectedStep("expect", cond)]
                if op == "fail":
                    ftree = self.build_action_tree(a[0], env)
                    require(
                        len(ftree.pick_names) == 0,
                        "dynamic oneOf in .fail() step unsupported",
                    )
                    return [DirectedStep("fail_action", ftree)]
                if op == "reps":
                    cnt_v = self.value(a[0], env)
                    n = self._eval_const_int(cnt_v)
                    require(n is not None, "non-constant reps count unsupported")
                    assert n is not None
                    require(1 <= n <= 64, f"reps count {n} outside 1..64")
                    lam = a[1]
                    require(lam.get("kind") == "lambda" and len(lam.get("params", [])) == 1, "invalid reps lambda")
                    pname = lam["params"][0]["name"]
                    steps_out: list[DirectedStep] = []
                    for i in range(n):
                        new_env = dict(env)
                        if pname != "_":
                            new_env[pname] = con(INT_T, i)
                        steps_out.extend(
                            replace(st, from_reps=True) for st in seq(lam["expr"], new_env, stack)
                        )
                    return steps_out
                if op not in env and op in self.defs:
                    d = self.defs[op]
                    q = d.get("qualifier")
                    body_expr = d["expr"].get("expr", d["expr"]) if isinstance(d["expr"], dict) else {}
                    if q == "run" or (q == "action" and self._contains_run_ops(body_expr)):
                        require(op not in stack, f"cyclic run helper: {op}")
                        arg_vals = [self.value(y, env) for y in a]
                        body, b_env, eager = self._bind(op, arg_vals)
                        require(not eager, f"partial unused arg in run helper {op} unsupported")
                        return seq(body, b_env, stack | {op})

            return [DirectedStep("action", self.build_action_tree(node, env))]

        # Collect candidate test runs, deduplicating __qk_retain_<base> against *::<base>.
        rx = re.compile(test_match)
        retained_bases: set[str] = set()
        for d in self.mod["declarations"]:
            if d.get("kind") == "def" and d.get("qualifier") == "run":
                nm = d["name"]
                if nm.startswith("__qk_retain_"):
                    retained_bases.add(nm[len("__qk_retain_"):])

        out: list[DirectedTest] = []
        seen_test_names: set[str] = set()
        retained_count = 0
        strict_non_run_match = test_match not in (".*", "^.*$")
        for d in self.mod["declarations"]:
            if d.get("kind") != "def":
                continue
            raw_name = d["name"]
            if raw_name.startswith("q::"):
                continue
            q = d.get("qualifier")
            is_retained = raw_name.startswith("__qk_retain_")
            if is_retained:
                disp_name = raw_name[len("__qk_retain_"):]
            else:
                disp_name = raw_name.split("::")[-1]
                if disp_name in retained_bases:
                    continue
            if (
                strict_non_run_match
                and "::" not in raw_name
                and not is_retained
                and q != "run"
                and d.get("expr", {}).get("kind") != "lambda"
                and rx.search(disp_name)
            ):
                raise Unsupported(f"non-run test definition unsupported: {raw_name} ({q})")
            if q != "run":
                continue
            if not rx.search(disp_name):
                continue
            if disp_name in seen_test_names:
                continue
            seen_test_names.add(disp_name)
            if is_retained:
                retained_count += 1

            raw_expr = d["expr"]
            expect_fail = False
            if raw_expr.get("kind") == "app" and raw_expr.get("opcode") == "fail":
                expect_fail = True
                raw_expr = raw_expr["args"][0]
            expanded_inputs = expand_test_nondets(raw_expr, {})
            case_groups: list[tuple[tuple[DirectedStep, ...], ...]] = []
            total_cases = 0
            for case_expr, case_env in expanded_inputs:
                steps = seq(case_expr, case_env, frozenset({raw_name}))
                require(bool(steps), f"empty test {disp_name}")
                case_variants: list[list[DirectedStep]] = [[]]
                for s_pos, raw_st in enumerate(steps):
                    if raw_st.kind == "init":
                        if init_is_det:
                            for cv in case_variants:
                                cv.append(raw_st)
                        else:
                            sips = get_static_init_plans()
                            next_variants: list[list[DirectedStep]] = []
                            for cv in case_variants:
                                for sip in sips:
                                    next_variants.append(
                                        cv + [DirectedStep("nondet_init_branch", sip, from_reps=raw_st.from_reps)]
                                    )
                                    require(
                                        total_cases + len(next_variants) <= 32,
                                        f"too many expanded cases in test {disp_name}",
                                    )
                            case_variants = next_variants
                    elif s_pos == 0 and raw_st.kind == "action":
                        t0: ActionTree = raw_st.payload
                        step0 = raw_st
                        if self._is_tree_deterministic(t0) and not self._tree_has_state_dep(t0):
                            # Collect any guard checks above the single leaf plan.
                            top_checks: list[tuple[str, Expr]] = []
                            cur_idx = t0.root
                            while t0.nodes[cur_idx].kind == "guard":
                                top_checks.extend(t0.nodes[cur_idx].payload[0])
                                cur_idx = t0.nodes[cur_idx].payload[1]
                            p0 = t0.plans[t0.nodes[cur_idx].payload[0]]
                            merged_p0 = Plan(steps=tuple(top_checks) + p0.steps, assigns=p0.assigns)
                            step0 = DirectedStep("custom_init", merged_p0, from_reps=raw_st.from_reps)
                        for cv in case_variants:
                            cv.append(step0)
                    else:
                        for cv in case_variants:
                            cv.append(raw_st)

                grp_variants: list[tuple[DirectedStep, ...]] = []
                for variant in case_variants:
                    require(
                        variant[0].kind in ("init", "custom_init", "nondet_init_branch"),
                        f"test {disp_name} must start with init",
                    )
                    for s_idx, st in enumerate(variant[1:], start=1):
                        if st.kind == "action":
                            dtree: ActionTree = st.payload
                            root_nd = dtree.nodes[dtree.root]
                            if (
                                root_nd.kind == "pick"
                                and root_nd.payload[1].kind == "set"
                                and root_nd.payload[1].xs.op == "set_filter"
                            ):
                                raise Unsupported(
                                    f"unguarded nondeterministic filter pick inside directed test {disp_name} unsupported"
                                )
                            if not expect_fail and len(dtree.pick_names) >= 2:
                                cur_i = dtree.root
                                while dtree.nodes[cur_i].kind == "guard":
                                    cur_i = dtree.nodes[cur_i].payload[1]
                                p_doms: list[Domain] = []
                                while dtree.nodes[cur_i].kind == "pick":
                                    p_doms.append(dtree.nodes[cur_i].payload[1])
                                    cur_i = dtree.nodes[cur_i].payload[2]
                                if len(p_doms) >= 2 and dtree.nodes[cur_i].kind == "leaf":
                                    def _uses_pick(x: Any) -> bool:
                                        if isinstance(x, Expr):
                                            if x.op == "pick_index":
                                                return True
                                            return any(_uses_pick(a) for a in x.args)
                                        if isinstance(x, tuple):
                                            return any(_uses_pick(a) for a in x)
                                        return False
                                    leaf_plans = [dtree.plans[pid] for pid in dtree.nodes[cur_i].payload]
                                    has_pick_guard = any(
                                        ck == "guard" and _uses_pick(ce)
                                        for lp in leaf_plans
                                        for ck, ce in lp.steps
                                    )
                                    has_pick_assign = any(
                                        _uses_pick(rhs)
                                        for lp in leaf_plans
                                        for _, rhs in lp.assigns
                                    )
                                    has_multi_dom = any(
                                        d.kind == "set"
                                        and (
                                            d.xs.op == "set_filter"
                                            or (
                                                self._eval_const_int(Expr(INT_T, "set_size", (d.xs,))) is not None
                                                and (self._eval_const_int(Expr(INT_T, "set_size", (d.xs,))) or 0) >= 2
                                            )
                                        )
                                        for d in p_doms
                                    )
                                    if not has_pick_guard and has_pick_assign and has_multi_dom:
                                        raise Unsupported(
                                            f"unguarded multi-pick nondeterministic step inside directed test {disp_name} unsupported"
                                        )
                        if st.kind == "fail_action":
                            require(
                                s_idx == len(variant) - 1,
                                f"non-final .fail() inside .then() in {disp_name} unsupported",
                            )
                    grp_variants.append(tuple(variant))
                    total_cases += 1
                case_groups.append(tuple(grp_variants))
            require(total_cases <= 32, f"too many expanded cases in test {disp_name}")
            out.append(
                DirectedTest(
                    name=disp_name,
                    steps=case_groups[0][0],
                    expect_fail=expect_fail,
                    case_groups=tuple(case_groups),
                )
            )
        return out, retained_count

    # ---- Validation & String Canonicalization ----

    def _validate_concrete_types(self, model: LoweredModel) -> None:
        seen: set[int] = set()
        lo_i, hi_i = (I128_MIN, I128_MAX) if model.int_width == 128 else (I64_MIN, I64_MAX)

        def walk(x: Any) -> None:
            if isinstance(x, Expr):
                eid = id(x)
                if eid in seen:
                    return
                seen.add(eid)
                if isinstance(x.ty, (SetT, ListT, MapT)):
                    require(
                        is_concrete_type(x.ty),
                        f"unresolved polymorphic empty collection in op {x.op!r}: {x.ty}",
                    )
                elif isinstance(x.ty, CompoundRefT):
                    require(
                        is_concrete_type(x.ty.schema),
                        f"unresolved polymorphic compound ref in op {x.op!r}: {x.ty.schema}",
                    )
                if x.op == "const" and x.ty == INT_T:
                    v = int(x.args[0])
                    require(lo_i <= v <= hi_i, f"integer constant out of i{model.int_width} range: {v}")
                for a in x.args:
                    walk(a)
            elif isinstance(x, Plan):
                for st in x.steps:
                    walk(st[1])
                for _, rhs in x.assigns:
                    walk(rhs)
            elif isinstance(x, Domain):
                walk(x.xs)
                if x.ys is not None:
                    walk(x.ys)
            elif isinstance(x, ActionTree):
                for nd in x.nodes:
                    if nd.kind == "guard":
                        for _, ce in nd.payload[0]:
                            walk(ce)
                    elif nd.kind == "branch":
                        walk(nd.payload[0])
                    elif nd.kind == "pick":
                        walk(nd.payload[1])
                for p in x.plans:
                    walk(p)
            elif isinstance(x, (tuple, list)):
                for a in x:
                    walk(a)

        for _, vty in model.state_vars:
            require(is_concrete_type(vty), f"unresolved polymorphic state var type: {vty}")
        for rt in model.row_types.values():
            require(is_concrete_type(rt), f"unresolved polymorphic row type: {rt}")
        for at in model.acc_types.values():
            require(is_concrete_type(at), f"unresolved polymorphic acc type: {at}")
        for lt in model.local_types.values():
            require(is_concrete_type(lt), f"unresolved polymorphic local type: {lt}")
        for h in model.helpers.values():
            for pt in h.param_types:
                require(is_concrete_type(pt), f"unresolved polymorphic helper param type: {pt}")
            require(is_concrete_type(h.ret_type), f"unresolved polymorphic helper ret type: {h.ret_type}")
            walk(h.body_leaves)
        for f in model.folds.values():
            require(is_concrete_type(f.acc_type), f"unresolved polymorphic fold acc type: {f.acc_type}")
            require(is_concrete_type(f.elem_type), f"unresolved polymorphic fold elem type: {f.elem_type}")
            walk(f.coll)
            walk(f.init_leaves)
            walk(f.body_leaves)
            walk(f.sentinel_checks)
        walk(model.init_tree)
        walk(model.step_tree)
        for _, ie in model.invariants:
            walk(ie)
        for _, oe in model.observations:
            walk(oe)
        for t in model.tests:
            for cs in t.all_cases:
                for st in cs:
                    if st.kind in ("custom_init", "nondet_init_branch", "action", "fail_action", "expect"):
                        walk(st.payload)

    def _canonicalize_strings(self, model: LoweredModel) -> None:
        if not model.strings:
            return
        sorted_strs = sorted(model.strings.keys())
        new_map = {s: idx + 1 for idx, s in enumerate(sorted_strs)}
        id_remap = {old_id: new_map[s] for s, old_id in model.strings.items()}
        if all(k == v for k, v in id_remap.items()):
            model.strings = new_map
            return

        memo: dict[int, Any] = {}

        def remap_any(x: Any) -> Any:
            if isinstance(x, Expr):
                eid = id(x)
                if eid in memo:
                    return memo[eid]
                if x.op == "const" and x.ty == STR_T:
                    res = Expr(STR_T, "const", (id_remap[int(x.args[0])],))
                else:
                    new_args = tuple(remap_any(a) for a in x.args)
                    res = Expr(
                        x.ty,
                        x.op,
                        new_args,
                        _force_has_slot=x._force_has_slot,
                        _force_total=x._force_total,
                    )
                memo[eid] = res
                return res
            if isinstance(x, Plan):
                return Plan(
                    steps=tuple((st[0], remap_any(st[1])) for st in x.steps),
                    assigns=tuple((s, remap_any(rhs)) for s, rhs in x.assigns),
                )
            if isinstance(x, Domain):
                return Domain(
                    kind=x.kind,
                    xs=remap_any(x.xs),
                    ys=remap_any(x.ys) if x.ys is not None else None,
                    offset=x.offset,
                    result_ty=x.result_ty,
                )
            if isinstance(x, ActionNode):
                if x.kind == "guard":
                    return ActionNode("guard", (tuple((k, remap_any(e)) for k, e in x.payload[0]), x.payload[1]))
                if x.kind == "branch":
                    return ActionNode("branch", (remap_any(x.payload[0]), x.payload[1], x.payload[2]))
                if x.kind == "pick":
                    return ActionNode("pick", (x.payload[0], remap_any(x.payload[1]), x.payload[2]))
                return x
            if isinstance(x, ActionTree):
                return ActionTree(
                    nodes=tuple(remap_any(nd) for nd in x.nodes),
                    root=x.root,
                    plans=tuple(remap_any(p) for p in x.plans),
                    pick_names=x.pick_names,
                )
            if isinstance(x, DirectedStep):
                if x.kind in ("custom_init", "nondet_init_branch", "action", "fail_action", "expect"):
                    return DirectedStep(kind=x.kind, payload=remap_any(x.payload), from_reps=x.from_reps)
                return x
            if isinstance(x, tuple):
                return tuple(remap_any(a) for a in x)
            if isinstance(x, list):
                return [remap_any(a) for a in x]
            return x

        model.init_tree = remap_any(model.init_tree)
        model.step_tree = remap_any(model.step_tree)
        model.invariants = [(nm, remap_any(e)) for nm, e in model.invariants]
        model.observations = [(nm, remap_any(e)) for nm, e in model.observations]
        model.helpers = {
            hid: HelperDef(
                hid=h.hid,
                name=h.name,
                param_types=h.param_types,
                ret_type=h.ret_type,
                body_leaves=remap_any(h.body_leaves),
                uses_state=h.uses_state,
                is_total=h.is_total,
            )
            for hid, h in model.helpers.items()
        }
        model.folds = {
            fid: FoldDef(
                fid=f.fid,
                op=f.op,
                coll=remap_any(f.coll),
                acc_type=f.acc_type,
                elem_type=f.elem_type,
                row_tok=f.row_tok,
                acc_tok=f.acc_tok,
                init_leaves=remap_any(f.init_leaves),
                body_leaves=remap_any(f.body_leaves),
                uses_state=f.uses_state,
                is_total=f.is_total,
                sentinel_checks=remap_any(f.sentinel_checks),
            )
            for fid, f in model.folds.items()
        }
        new_tests: list[DirectedTest] = []
        for t in model.tests:
            remapped_groups = tuple(
                tuple(tuple(remap_any(st) for st in cs) for cs in grp)
                for grp in t.all_case_groups
            )
            new_tests.append(
                DirectedTest(
                    name=t.name,
                    expect_fail=t.expect_fail,
                    steps=remapped_groups[0][0],
                    case_groups=remapped_groups,
                )
            )
        model.tests = new_tests
        model.strings = new_map

    # ---- Resolution of Invariants & Observations ----

    def _resolve_def_name(self, name: str, required: bool = True) -> str | None:
        if name in self.defs:
            return name
        suffix = f"::{name}"
        matches = [k for k in self.defs if not k.startswith("q::") and k.endswith(suffix)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise Unsupported(f"ambiguous definition name {name!r}: {matches}")
        if required:
            raise Unsupported(f"missing definition: {name}")
        return None

    def _lower_invariants(self, invariant_name: str | None) -> list[tuple[str, Expr]]:
        if invariant_name == "none":
            return []
        if invariant_name in (None, "", "auto"):
            inv_all_key = self._resolve_def_name("inv_all", required=False)
            if inv_all_key is not None:
                e = self.value({"kind": "name", "name": inv_all_key}, {})
                require(is_scalar_expr(e, "bool"), "inv_all must be bool")
                assert isinstance(e, Expr)
                return [("inv_all", e)]
            invs: list[tuple[str, Expr]] = []
            seen_names: set[str] = set()
            for d in self.mod["declarations"]:
                if d.get("kind") == "def" and d.get("qualifier") == "invariant":
                    raw_n = d["name"]
                    if raw_n.startswith("q::"):
                        continue
                    disp = raw_n.split("::")[-1]
                    if disp in seen_names:
                        continue
                    seen_names.add(disp)
                    e = self.value({"kind": "name", "name": raw_n}, {})
                    require(is_scalar_expr(e, "bool"), f"invariant {disp} must be bool")
                    assert isinstance(e, Expr)
                    invs.append((disp, e))
            require(bool(invs), "missing invariant (neither inv_all nor invariant declarations found)")
            return invs

        names = [s.strip() for s in invariant_name.split(",") if s.strip()]
        require(bool(names), "empty invariant specification")
        out: list[tuple[str, Expr]] = []
        for nm in names:
            key = self._resolve_def_name(nm, required=True)
            assert key is not None
            e = self.value({"kind": "name", "name": key}, {})
            require(is_scalar_expr(e, "bool"), f"invariant {nm} must be bool")
            assert isinstance(e, Expr)
            out.append((nm, e))
        return out

    def _val_is_expensive(self, v: Val) -> bool:
        expensive_ops = {
            "fold_eval",
            "fold_get",
            "helper_call",
            "helper_get",
            "map_by",
            "set_filter",
            "set_map",
            "set_flat_map",
            "set_forall",
            "set_exists",
            "list_select",
            "list_map",
            "set_powerset_mat",
            "set_tuples",
            "set_flatten",
        }
        nodes = 0
        seen: set[int] = set()

        def walk(x: Any) -> bool:
            nonlocal nodes
            if isinstance(x, Expr):
                eid = id(x)
                if eid in seen:
                    return False
                seen.add(eid)
                if x.op in expensive_ops:
                    return True
                nodes += 1
                if nodes > 16:
                    return True
                return any(walk(a) for a in x.args)
            if isinstance(x, dict):
                return any(walk(sub) for sub in x.values())
            if isinstance(x, TupVal):
                return any(walk(sub) for sub in x.items)
            if isinstance(x, SumVal):
                return walk(x.tag) or any(walk(sub) for _, sub in x.cases)
            if isinstance(x, (tuple, list)):
                return any(walk(a) for a in x)
            return False

        return walk(v)

    def _ast_use_stats(self, node: dict[str, Any], target: str) -> tuple[int, bool]:
        """Return (free_use_count, used_inside_lambda) of `target` in AST `node`."""
        count = 0
        in_lam = False

        def walk(n: dict[str, Any], under_lam: bool) -> None:
            nonlocal count, in_lam
            nk = n.get("kind")
            if nk == "name":
                if n.get("name") == target:
                    count += 1
                    if under_lam:
                        in_lam = True
            elif nk == "lambda":
                pnames = {p["name"] for p in n.get("params", [])}
                if target not in pnames:
                    walk(n["expr"], True)
            elif nk == "let":
                d = n["opdef"]
                walk(d["expr"], under_lam)
                if d.get("name") != target:
                    walk(n["expr"], under_lam)
            elif nk == "app":
                for arg in n.get("args", []):
                    walk(arg, under_lam)

        walk(node, False)
        return count, in_lam

    def _ast_definitely_evaluates(self, node: dict[str, Any], target: str) -> bool:
        """Conservatively return True only if `node` unconditionally evaluates `target`."""
        nk = node.get("kind")
        if nk == "name":
            return node.get("name") == target
        if nk == "lambda":
            return False
        if nk == "let":
            d = node["opdef"]
            lname = d.get("name", "")
            q = d.get("qualifier")
            body = node["expr"]
            if lname != target and self._ast_definitely_evaluates(body, target):
                return True
            if (
                q in ("val", "pureval")
                and lname != "_"
                and self._ast_definitely_evaluates(body, lname)
                and self._ast_definitely_evaluates(d["expr"], target)
            ):
                return True
            return False
        if nk == "app":
            op = node.get("opcode", "")
            args = node.get("args", [])
            if op == "ite":
                return len(args) == 3 and (
                    self._ast_definitely_evaluates(args[0], target)
                    or (
                        self._ast_definitely_evaluates(args[1], target)
                        and self._ast_definitely_evaluates(args[2], target)
                    )
                )
            if op in ("and", "or", "implies"):
                return bool(args) and self._ast_definitely_evaluates(args[0], target)
            if op in ("actionAll", "actionAny", "assign", "assert", "then", "expect", "fail", "reps"):
                return False
            if op in ("forall", "exists", "filter", "map", "mapBy", "select"):
                return bool(args) and self._ast_definitely_evaluates(args[0], target)
            if op in ("fold", "foldl"):
                return len(args) >= 2 and (
                    self._ast_definitely_evaluates(args[0], target)
                    or self._ast_definitely_evaluates(args[1], target)
                )
            if op == "matchVariant":
                return bool(args) and self._ast_definitely_evaluates(args[0], target)
            if op == "setBy":
                return len(args) >= 2 and (
                    self._ast_definitely_evaluates(args[0], target)
                    or self._ast_definitely_evaluates(args[1], target)
                )
            return any(
                arg.get("kind") != "lambda" and self._ast_definitely_evaluates(arg, target)
                for arg in args
            )
        return False

    def _should_bind_local_let(self, name: str, bound: Val, body_ast: dict[str, Any]) -> bool:
        bty = type_of_val(bound)
        if not is_concrete_type(bty):
            return False
        if not self._val_is_expensive(bound):
            return False
        uses, in_lam = self._ast_use_stats(body_ast, name)
        if uses == 0:
            return False
        if uses < 2 and not in_lam:
            return False
        # Always require unconditional evaluation in body_ast (never eagerly evaluate on dead
        # branches, because quint_total_val does not guarantee Kova capacity/i64 totality).
        return self._ast_definitely_evaluates(body_ast, name)

    def _lower_observations(self, observations: tuple[str, ...]) -> list[tuple[str, Expr]]:
        out: list[tuple[str, Expr]] = []
        for nm in observations:
            key = self._resolve_def_name(nm, required=True)
            assert key is not None
            e = self.value({"kind": "name", "name": key}, {})
            require(is_scalar_expr(e, "bool"), f"observation {nm} must be bool")
            assert isinstance(e, Expr)
            out.append((nm, e))
        return out

    def lower(
        self,
        invariant_name: str | None = "inv_all",
        observations: tuple[str, ...] = (),
        test_match: str = "^test_",
        include_tests: bool = True,
    ) -> LoweredModel:
        require(self.init_def_name in self.defs, "missing init action")
        require(self.step_def_name in self.defs, "missing step action")

        init_tree = self.build_action_tree({"kind": "name", "name": self.init_def_name})
        require(len(init_tree.plans) >= 1, "init has no reachable plans")
        require(not self._tree_has_state_dep(init_tree), "init checks/binds/assignments must be state-independent")
        init_is_det = self._is_tree_deterministic(init_tree)
        if not init_is_det:
            self.classes.add("nondet_init")

        step_tree = self.build_action_tree({"kind": "name", "name": self.step_def_name})
        require(len(step_tree.plans) >= 1, "step has no reachable plans")

        invs = self._lower_invariants(invariant_name)
        obs = self._lower_observations(observations)
        if include_tests:
            tests, retained_count = self._lower_tests(init_is_det, test_match)
        else:
            tests, retained_count = [], 0

        model = LoweredModel(
            module_name=self.mod["name"],
            state_vars=list(self.state_vars),
            slots=list(self.slots),
            strings=dict(self.strings),
            init_tree=init_tree,
            step_tree=step_tree,
            invariants=invs,
            observations=obs,
            helpers=dict(self.helpers),
            folds=dict(self.folds),
            row_types=dict(self.row_types),
            acc_types=dict(self.acc_types),
            local_types=dict(self.local_types),
            tests=tests,
            semantic_classes=sorted(self.classes),
            init_is_det=init_is_det,
            retained_imported_runs_count=retained_count,
            int_width=self._detected_int_width,
            set_fold_order=self.set_fold_order,
            include_tests=include_tests,
            has_order_dependent_set_fold=self.order_dependent_fold_count > 0,
            order_dependent_fold_count=self.order_dependent_fold_count,
        )
        self._validate_concrete_types(model)
        self._canonicalize_strings(model)
        return model


def lower_typed_ast(
    ast_doc: dict[str, Any],
    invariant_name: str | None = "inv_all",
    max_plans: int = DEFAULT_MAX_PLANS,
    set_cap: int = DEFAULT_SET_CAP,
    observations: tuple[str, ...] = (),
    test_match: str = "^test_",
    set_fold_order: str = "strict",
    include_tests: bool = True,
    int_width: int | None = None,
) -> LoweredModel:
    stage = ast_doc.get("stage")
    require(
        stage in ("typechecking", "compiling"),
        f"typed or compiled Quint AST required (got stage={stage})",
    )
    require(not ast_doc.get("errors"), "typed AST contains errors")
    modules = ast_doc.get("modules", [])
    require(len(modules) == 1, f"single-module Quint spec required (got {len(modules)})")
    specialized_doc, _ = specialize_empty_collections(ast_doc)
    return Lowerer(
        specialized_doc["modules"][0],
        max_plans=max_plans,
        set_cap=set_cap,
        type_table=specialized_doc.get("types", {}),
        set_fold_order=set_fold_order,
        int_width=int_width,
    ).lower(
        invariant_name=invariant_name,
        observations=observations,
        test_match=test_match,
        include_tests=include_tests,
    )
