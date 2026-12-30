"""Contextual polymorphic empty-collection specialization on official typed Quint ASTs.

Resolves unconstrained type variables appearing in empty collection literals inside
closed record, tuple, or sum expressions by matching against unique compatible
declared concrete schemas in the module. Strictly fail-closed on ambiguous or
conflicting substitutions; uses zero hardcoded field names.
"""

from __future__ import annotations

import copy
from typing import Any

from .types import Unsupported, require


def specialize_empty_collections(ast_doc: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a copy of `ast_doc` with uniquely determined type variables resolved."""
    modules = ast_doc.get("modules", [])
    if len(modules) != 1 or not isinstance(ast_doc.get("types"), dict):
        return ast_doc, {"resolved": {}, "evidence": []}

    decls = modules[0].get("declarations", [])
    aliases: dict[str, dict[str, Any]] = {
        d["name"]: d["type"]
        for d in decls
        if d.get("kind") == "typedef" and isinstance(d.get("type"), dict)
    }

    def resolve(t: dict[str, Any], seen: tuple[str, ...] = ()) -> dict[str, Any]:
        if t.get("kind") == "const":
            name = t.get("name", "")
            if name in aliases and name not in seen:
                return resolve(aliases[name], seen + (name,))
            raise Unsupported(f"recursive or unknown type alias during specialization: {name}")
        return t

    def canon(t: dict[str, Any]) -> Any:
        t = resolve(t)
        k = t.get("kind")
        if k in ("int", "str", "bool"):
            return (k,)
        if k == "var":
            return ("var", t.get("name"))
        if k in ("set", "list"):
            return (k, canon(t["elem"]))
        if k == "fun":
            return (k, canon(t["arg"]), canon(t["res"]))
        if k in ("rec", "tup", "sum"):
            row = t.get("fields", {})
            if k == "tup" and row.get("kind") == "empty":
                return ("tup", ())
            if row.get("kind") == "row" and row.get("other", {}).get("kind") == "empty":
                return (
                    k,
                    tuple(
                        (f["fieldName"], canon(f["fieldType"]))
                        for f in sorted(row.get("fields", []), key=lambda f: f["fieldName"])
                    ),
                )
        raise Unsupported(f"unhandled declared type kind in specialization: {k}")

    def has_var(c: Any) -> bool:
        if isinstance(c, tuple):
            if c and c[0] == "var":
                return True
            return any(has_var(x) for x in c)
        return False

    def is_concrete(t: dict[str, Any]) -> bool:
        try:
            return not has_var(canon(t))
        except Unsupported:
            return False

    declared_recs: dict[Any, dict[str, Any]] = {}
    declared_sums: dict[Any, dict[str, Any]] = {}

    def discover(t: dict[str, Any]) -> None:
        try:
            t = resolve(t)
        except Unsupported:
            return
        k = t.get("kind")
        if k == "rec":
            if is_concrete(t):
                declared_recs[canon(t)] = t
            row = t.get("fields", {})
            if row.get("kind") == "row":
                for f in row.get("fields", []):
                    discover(f["fieldType"])
        elif k == "sum":
            if is_concrete(t):
                declared_sums[canon(t)] = t
            row = t.get("fields", {})
            if row.get("kind") == "row":
                for f in row.get("fields", []):
                    discover(f["fieldType"])
        elif k == "tup":
            row = t.get("fields", {})
            if row.get("kind") == "row":
                for f in row.get("fields", []):
                    discover(f["fieldType"])
        elif k in ("set", "list"):
            discover(t["elem"])
        elif k == "fun":
            discover(t["arg"])
            discover(t["res"])

    for t in aliases.values():
        discover(t)
    for d in decls:
        if isinstance(d.get("typeAnnotation"), dict):
            discover(d["typeAnnotation"])

    # Protect any type variable appearing in an operator parameter type (`oper.args`) or
    # explicit `def` typeAnnotation so polymorphic helpers are never mutated or conflated.
    protected_vars: set[str] = set()

    def collect_type_vars(t: Any) -> None:
        if isinstance(t, dict):
            if t.get("kind") == "var" and isinstance(t.get("name"), str):
                protected_vars.add(t["name"])
            else:
                for v in t.values():
                    collect_type_vars(v)
        elif isinstance(t, list):
            for v in t:
                collect_type_vars(v)

    for d in decls:
        if isinstance(d.get("typeAnnotation"), dict):
            collect_type_vars(d["typeAnnotation"])
    for item in ast_doc["types"].values():
        if not isinstance(item, dict) or not isinstance(item.get("type"), dict):
            continue
        t = item["type"]
        if t.get("kind") == "oper":
            for arg_t in t.get("args", []):
                collect_type_vars(arg_t)

    def match(t: dict[str, Any], u: dict[str, Any], bindings: dict[str, dict[str, Any]]) -> bool:
        try:
            t = resolve(t)
            u = resolve(u)
        except Unsupported:
            return False
        k = t.get("kind")
        if k == "var":
            vname = t["name"]
            if vname in protected_vars or not is_concrete(u):
                return False
            cu = canon(u)
            if vname in bindings:
                return canon(bindings[vname]) == cu
            bindings[vname] = u
            return True
        if k != u.get("kind"):
            return False
        if k in ("int", "str", "bool"):
            return True
        if k in ("set", "list"):
            return match(t["elem"], u["elem"], bindings)
        if k == "fun":
            return match(t["arg"], u["arg"], bindings) and match(t["res"], u["res"], bindings)
        if k in ("rec", "tup", "sum"):
            tr = t.get("fields", {})
            ur = u.get("fields", {})
            if k == "tup" and tr.get("kind") == "empty" and ur.get("kind") == "empty":
                return True
            if (
                tr.get("kind") != "row"
                or ur.get("kind") != "row"
                or tr.get("other", {}).get("kind") != "empty"
                or ur.get("other", {}).get("kind") != "empty"
            ):
                return False
            qf = {f["fieldName"]: f["fieldType"] for f in tr.get("fields", [])}
            zf = {f["fieldName"]: f["fieldType"] for f in ur.get("fields", [])}
            return qf.keys() == zf.keys() and all(match(qf[n], zf[n], bindings) for n in qf)
        return False

    def collect_node_ids(node: Any, out_ids: set[str]) -> None:
        if isinstance(node, dict):
            nid = node.get("id")
            if isinstance(nid, int):
                out_ids.add(str(nid))
            for v in node.values():
                collect_node_ids(v, out_ids)
        elif isinstance(node, list):
            for v in node:
                collect_node_ids(v, out_ids)

    def replace_scoped(node: Any, local_subst: dict[str, dict[str, Any]]) -> Any:
        if isinstance(node, dict):
            if node.get("kind") == "var" and node.get("name") in local_subst:
                return copy.deepcopy(local_subst[node["name"]])
            if node.get("kind") == "oper":
                return {
                    k: (v if k == "args" else replace_scoped(v, local_subst))
                    for k, v in node.items()
                }
            return {k: replace_scoped(v, local_subst) for k, v in node.items()}
        if isinstance(node, list):
            return [replace_scoped(v, local_subst) for v in node]
        return node

    # Scope specialization per top-level declaration so unrelated defs never pollute each other.
    new_types = dict(ast_doc["types"])
    resolved_report: dict[str, str] = {}
    evidence: list[tuple[str, list[str]]] = []
    any_changed = False

    for d in decls:
        decl_ids: set[str] = set()
        collect_node_ids(d, decl_ids)
        local_subst: dict[str, dict[str, Any]] = {}
        local_evidence: list[tuple[str, list[str]]] = []

        for node_id in sorted(decl_ids):
            item = ast_doc["types"].get(node_id)
            if not isinstance(item, dict) or not isinstance(item.get("type"), dict):
                continue
            t = item["type"]
            tk = t.get("kind")
            if tk not in ("rec", "sum") or is_concrete(t):
                continue
            pool = declared_recs.values() if tk == "rec" else declared_sums.values()
            matches: list[dict[str, dict[str, Any]]] = []
            for u in pool:
                b: dict[str, dict[str, Any]] = {}
                if match(t, u, b) and b:
                    matches.append(b)
            if len(matches) == 1:
                for vname, u in matches[0].items():
                    if vname in local_subst:
                        require(
                            canon(local_subst[vname]) == canon(u),
                            f"conflicting contextual type specialization for type variable {vname}",
                        )
                    local_subst[vname] = u
                local_evidence.append((str(node_id), sorted(matches[0].keys())))

        if not local_subst:
            continue
        any_changed = True
        for node_id in decl_ids:
            if node_id in new_types:
                new_types[node_id] = replace_scoped(new_types[node_id], local_subst)
        for k, v in local_subst.items():
            resolved_report[k] = repr(canon(v))
        evidence.extend(local_evidence)

    if not any_changed:
        return ast_doc, {"resolved": {}, "evidence": []}

    out = copy.copy(ast_doc)
    out["types"] = new_types
    return out, {
        "resolved": resolved_report,
        "evidence": evidence,
    }
