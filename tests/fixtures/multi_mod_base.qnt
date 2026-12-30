// Synthetic fixture: parameterized base module imported by multi_mod_app.qnt.
module multi_mod_base {
  const MAX_ITEMS: int

  var items: Set[int]
  var totalAdded: int

  action init = all {
    items' = Set(),
    totalAdded' = 0,
  }

  action addOne(x: int): bool = all {
    x >= 1 and x <= MAX_ITEMS,
    not(items.contains(x)),
    items' = items.union(Set(x)),
    totalAdded' = totalAdded + 1,
  }

  action removeOne(x: int): bool = all {
    items.contains(x),
    items' = items.exclude(Set(x)),
    totalAdded' = totalAdded,
  }

  action step = any {
    { nondet x = 1.to(MAX_ITEMS).oneOf(); addOne(x) },
    { nondet x = items.oneOf(); removeOne(x) },
  }

  val inv_size = items.size() <= MAX_ITEMS
  val inv_monotonic = totalAdded >= items.size()
  val inv_all = inv_size and inv_monotonic

  val reachedFull = items.size() == MAX_ITEMS

  run test_base_add_remove =
    init
      .then(addOne(1))
      .expect(items == Set(1) and totalAdded == 1)
      .then(removeOne(1))
      .expect(items == Set() and totalAdded == 1)
}
