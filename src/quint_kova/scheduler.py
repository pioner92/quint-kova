"""Hierarchical nondeterministic scheduler (Squares RNG, Pick1/PickCursor, ActionTree).

Preserves Quint's exact AST action hierarchy:
  - `any`: Fisher-Yates shuffle over immediate children (true Quint branch weighting)
  - `guard`: pure guard & assert prefix evaluated before entering child
  - `branch`: lazy `if (cond) left else right`
  - `pick`: ONE independent Pick1/PickCursor per lexical `nondet` let (re-drawing inner
    nondet choices on outer retry; multidimensional PickCursor only for a single `setOfMaps`)
  - `leaf`: transactional old-state evaluation (`var next = s; ...; s.* = next`)

Also emits exact exhaustive replay matching (`match_*`), terminal-state probing
(`enabled_*`), and ambiguity-checked directed test execution (`dir_*`) from the same IR.
"""

from __future__ import annotations

from typing import Any

from .types import ActionNode, ActionTree, Domain, Expr, Plan

RNG_STRUCT_KOVA = """\
struct Rng {
    counter: u64,
}
"""

SQUARES_RNG_METHODS_KOVA = """\
fn rot32(x: u64) u64 {
    return ((x & 0xFFFFFFFF) << 32) | (x >> 32)
}

fn squares(counter: u64) u64 {
    let y: u64 = counter *% 0xfb9e125878fa6cb3
    let z: u64 = y +% 0xfb9e125878fa6cb3
    var x: u64 = y
    x = rot32((x *% x) +% y)
    x = rot32((x *% x) +% z)
    x = rot32((x *% x) +% y)
    return ((x *% x) +% z) >> 32
}

fn (r: mut Rng)->word() u64 {
    let x: u64 = squares(r.counter)
    r.counter = r.counter +% 1
    return x
}

fn (r: mut Rng)->draw(bound: u64) u64 {
    if bound == 0 {
        panic("quint-kova: empty RNG domain")
    }
    if bound < 4294967296 {
        return r->word() % bound
    }
    let low: u64 = r->word()
    let high: u64 = r->word() % (bound / 4294967296)
    return high * 4294967296 + low
}
"""

SQUARES_RNG_KOVA = RNG_STRUCT_KOVA + "\n" + SQUARES_RNG_METHODS_KOVA

PICK1_KOVA = """\
struct Pick1 {
    bound: u64,
    original: u64,
    current: u64,
    active: bool,
    retry: bool,
}

fn pick1_begin(bound: u64, rng: mut Rng) Pick1 {
    if bound == 0 {
        return Pick1 { bound: 0, original: 0, current: 0, active: false, retry: false }
    }
    let p: u64 = rng->draw(bound)
    return Pick1 { bound: bound, original: p, current: p, active: true, retry: bound < 100 }
}

fn (c: mut Pick1)->next_after_false() bool {
    if !c.active || !c.retry {
        c.active = false
        return false
    }
    c.current += 1
    if c.current >= c.bound {
        c.current = 0
    }
    if c.current == c.original {
        c.active = false
        return false
    }
    return true
}
"""

PICK_CURSOR_KOVA = """\
struct PickCursor {
    bound: [64]u64,
    original: [64]u64,
    current: [64]u64,
    len: usize,
    active: bool,
    retry: bool,
}

fn pick_cursor_begin(bounds: []u64, rng: mut Rng) PickCursor {
    if bounds.len() > 64 {
        panic("quint-kova: unsupported nondet dimension budget")
    }
    var result = PickCursor {
        bound: [64]u64.filled(0),
        original: [64]u64.filled(0),
        current: [64]u64.filled(0),
        len: bounds.len(),
        active: true,
        retry: true,
    }
    for i, b in bounds {
        result.bound[i] = b
        if b == 0 {
            result.active = false
        }
        if b >= 100 {
            result.retry = false
        }
    }
    if result.active {
        for i, b in bounds {
            let p: u64 = rng->draw(b)
            result.current[i] = p
            result.original[i] = p
        }
    }
    return result
}

fn (c: mut PickCursor)->next_after_false() bool {
    if !c.active || !c.retry {
        c.active = false
        return false
    }
    var i: usize = c.len
    for i > 0 {
        i -= 1
        if c.current[i] < c.bound[i] - 1 {
            c.current[i] += 1
            break
        }
        c.current[i] = 0
    }
    var same = true
    for j in 0..<c.len {
        if c.current[j] != c.original[j] {
            same = false
            break
        }
    }
    c.active = !same
    return c.active
}
"""

DOMAIN_HELPERS_KOVA = """\
fn map_domain_count(keys: usize, values: usize) i64 {
    if keys > 64 {
        panic("quint-kova: setOfMaps key bound exceeded")
    }
    var total: i64 = 1
    for _ in 0..<keys {
        if values > 4294967295 {
            panic("quint-kova: setOfMaps range bound exceeded")
        }
        if values > 0 && total > 4294967295 / i64(values) {
            panic("quint-kova: setOfMaps cardinality exceeds supported bound")
        }
        total = total * i64(values)
    }
    return total
}
"""


def collect_pick_indices(x: Any, folds: dict[int, Any], helpers: dict[int, Any]) -> set[int]:
    """Return set of pick_index slots referenced anywhere inside IR object x."""
    out: set[int] = set()
    seen: set[int] = set()
    seen_folds: set[int] = set()

    def walk(node: Any) -> None:
        if isinstance(node, Expr):
            nid = id(node)
            if nid in seen:
                return
            seen.add(nid)
            if node.op == "pick_index":
                out.add(int(node.args[0]))
            elif node.op == "fold_eval":
                fid = int(node.args[0])
                if fid not in seen_folds and fid in folds:
                    seen_folds.add(fid)
                    fd = folds[fid]
                    walk(fd.coll)
                    walk(fd.init_leaves)
                    walk(fd.body_leaves)
            for a in node.args:
                walk(a)
        elif isinstance(node, Plan):
            for st in node.steps:
                walk(st[1])
            for _, rhs in node.assigns:
                walk(rhs)
        elif isinstance(node, Domain):
            walk(node.xs)
            if node.ys is not None:
                walk(node.ys)
        elif isinstance(node, (tuple, list)):
            for a in node:
                walk(a)

    walk(x)
    return out


def analyze_tree_usage(
    tree: ActionTree,
    folds: dict[int, Any],
    helpers: dict[int, Any],
) -> tuple[list[bool], list[bool], list[bool], list[bool]]:
    """Compute per-node (uses_rng, uses_picks_in, leaf_uses_picks, tree_uses_state) bottom-up."""
    n_nodes = len(tree.nodes)
    uses_rng = [False] * n_nodes
    picks_free: list[set[int]] = [set() for _ in range(n_nodes)]
    leaf_uses_picks = [
        bool(collect_pick_indices(p, folds, helpers)) for p in tree.plans
    ]

    # Nodes are constructed bottom-up (children added before parents), but compute with DFS memo to be safe.
    done = [False] * n_nodes

    def visit(idx: int) -> None:
        if done[idx]:
            return
        done[idx] = True
        nd = tree.nodes[idx]
        k = nd.kind
        if k == "leaf":
            for pid in nd.payload:
                picks_free[idx].update(collect_pick_indices(tree.plans[pid], folds, helpers))
        elif k == "any":
            children = nd.payload
            if len(children) >= 2:
                uses_rng[idx] = True
            for c in children:
                visit(c)
                if uses_rng[c]:
                    uses_rng[idx] = True
                picks_free[idx].update(picks_free[c])
        elif k == "guard":
            checks, c = nd.payload
            visit(c)
            uses_rng[idx] = uses_rng[c]
            picks_free[idx].update(picks_free[c])
            for _, ce in checks:
                picks_free[idx].update(collect_pick_indices(ce, folds, helpers))
        elif k == "branch":
            cond, left, right = nd.payload
            visit(left)
            visit(right)
            uses_rng[idx] = uses_rng[left] or uses_rng[right]
            picks_free[idx].update(picks_free[left])
            picks_free[idx].update(picks_free[right])
            picks_free[idx].update(collect_pick_indices(cond, folds, helpers))
        elif k == "pick":
            pidx, dom, c = nd.payload
            visit(c)
            uses_rng[idx] = True
            picks_free[idx].update(picks_free[c])
            picks_free[idx].discard(pidx)
            picks_free[idx].update(collect_pick_indices(dom, folds, helpers))

    if n_nodes > 0:
        visit(tree.root)

    # A node needs incoming `picks` param if its own free picks are non-empty OR any descendant pick
    # needs a `picks` array passed down (specifically, if `N > 0`, any node whose subtree reads a
    # pick bound ABOVE it, OR passes `picks` into a child pick that copies `var next_picks = picks`).
    # Simpler & warning-free: `node_takes_picks[idx]` is True iff `picks_free[idx]` is non-empty!
    # Wait: if a child `pick` does `var next_picks = picks`, it reads `picks` only if `picks_free[child] - {pidx}` is non-empty!
    # If `picks_free[idx]` is empty, `pick` creates fresh `var next_picks: [N]i64 = [N]i64.filled(0)`!
    uses_picks_in = [bool(s) for s in picks_free]

    # Track whether each node reads `s` (for warning-free `(_: State)` in match/enabled/dir).
    uses_state = [False] * n_nodes
    done_s = [False] * n_nodes

    def expr_has_slot(x: Any) -> bool:
        if isinstance(x, Expr):
            return x.has_slot
        if isinstance(x, Plan):
            return any(st[1].has_slot for st in x.steps) or any(rhs.has_slot for _, rhs in x.assigns)
        if isinstance(x, Domain):
            return x.xs.has_slot or (x.ys is not None and x.ys.has_slot)
        if isinstance(x, (tuple, list)):
            return any(expr_has_slot(a) for a in x)
        return False

    def visit_s(idx: int) -> None:
        if done_s[idx]:
            return
        done_s[idx] = True
        nd = tree.nodes[idx]
        k = nd.kind
        if k == "leaf":
            uses_state[idx] = any(expr_has_slot(tree.plans[pid]) for pid in nd.payload)
        elif k == "any":
            for c in nd.payload:
                visit_s(c)
                if uses_state[c]:
                    uses_state[idx] = True
        elif k == "guard":
            checks, c = nd.payload
            visit_s(c)
            uses_state[idx] = uses_state[c] or any(expr_has_slot(ce) for _, ce in checks)
        elif k == "branch":
            cond, left, right = nd.payload
            visit_s(left)
            visit_s(right)
            uses_state[idx] = uses_state[left] or uses_state[right] or expr_has_slot(cond)
        elif k == "pick":
            _, dom, c = nd.payload
            visit_s(c)
            uses_state[idx] = uses_state[c] or expr_has_slot(dom)

    if n_nodes > 0:
        visit_s(tree.root)

    return uses_rng, uses_picks_in, leaf_uses_picks, uses_state


def tree_has_set_of_maps(tree: ActionTree) -> bool:
    return any(nd.kind == "pick" and nd.payload[1].kind == "setOfMaps" for nd in tree.nodes)


def tree_has_pick1(tree: ActionTree) -> bool:
    return any(nd.kind == "pick" and nd.payload[1].kind in ("set", "powerset") for nd in tree.nodes)
