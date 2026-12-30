// Synthetic fixture: parameterized module instantiation, exports, and imported run retention.
module multi_mod_app {
  import multi_mod_base(MAX_ITEMS = 3).* from "./multi_mod_base"

  run test_app_capacity =
    init
      .then(addOne(1))
      .then(addOne(2))
      .then(addOne(3))
      .expect(items.size() == 3 and inv_all)
}
