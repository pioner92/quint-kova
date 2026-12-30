// Synthetic fixture: lazy powerset, setOfMaps, hierarchical actionAny, and independent lexical nondet cursors.
module powerset_maps {
  pure val NODES = Set("n1", "n2")
  pure val ROLES = Set("r", "w")

  var selected: Set[str]
  var grants: str -> str

  action init = all {
    selected' = Set(),
    grants' = NODES.mapBy(_ => "r"),
  }

  action selectSubset(sub: Set[str]): bool = all {
    sub.subseteq(NODES),
    sub.size() >= 1,
    selected' = sub,
    grants' = grants,
  }

  action setAllGrants(g: str -> str): bool = all {
    g.keys() == NODES,
    selected' = selected,
    grants' = g,
  }

  action promoteNode(n: str, role: str): bool = all {
    NODES.contains(n),
    ROLES.contains(role),
    grants.get(n) != role,
    selected' = selected,
    grants' = grants.put(n, role),
  }

  action step = any {
    { nondet sub = NODES.powerset().exclude(Set(Set())).oneOf(); selectSubset(sub) },
    { nondet g = NODES.setOfMaps(ROLES).oneOf(); setAllGrants(g) },
    { nondet n = NODES.oneOf(); nondet role = ROLES.oneOf(); promoteNode(n, role) },
  }

  val inv_selected_subset = selected.subseteq(NODES)
  val inv_grants_domain = grants.keys() == NODES
  val inv_all = inv_selected_subset and inv_grants_domain

  val allWriters = NODES.forall(n => grants.get(n) == "w")

  run test_powerset_and_maps =
    init
      .then(selectSubset(Set("n1")))
      .expect(selected == Set("n1"))
      .then(setAllGrants(Map("n1" -> "w", "n2" -> "r")))
      .expect(grants.get("n1") == "w" and grants.get("n2") == "r")
}
