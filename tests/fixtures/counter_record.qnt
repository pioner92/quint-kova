// Synthetic fixture: scalar/record state machine with invariants, observations, and directed runs.
module counter_record {
  type State = {
    count: int,
    limit: int,
    mode: str,
    locked: bool,
  }

  var st: State

  action init = {
    st' = { count: 0, limit: 5, mode: "idle", locked: false }
  }

  action start = all {
    st.mode == "idle",
    not(st.locked),
    st' = { ...st, mode: "active" },
  }

  action increment = all {
    st.mode == "active",
    st.count < st.limit,
    st' = { ...st, count: st.count + 1 },
  }

  action decrement = all {
    st.mode == "active",
    st.count > 0,
    st' = { ...st, count: st.count - 1 },
  }

  action lockAndReset = all {
    st.count == st.limit,
    st' = { ...st, count: 0, mode: "idle", locked: true },
  }

  action unlock = all {
    st.locked,
    st' = { ...st, locked: false },
  }

  action step = any {
    start,
    increment,
    decrement,
    lockAndReset,
    unlock,
  }

  val inv_bounds = st.count >= 0 and st.count <= st.limit
  val inv_mode = st.mode == "idle" or st.mode == "active"
  val inv_locked_idle = st.locked implies (st.mode == "idle" and st.count == 0)
  val inv_all = inv_bounds and inv_mode and inv_locked_idle

  val reachedLimit = st.count == st.limit
  val wasLocked = st.locked

  run test_full_cycle =
    init
      .then(start)
      .then(5.reps(_ => increment))
      .expect(st.count == 5)
      .then(lockAndReset)
      .expect(st.locked and st.count == 0)
      .then(unlock)
      .expect(not(st.locked))

  run test_cannot_start_while_locked =
    init
      .then(start)
      .then(5.reps(_ => increment))
      .then(lockAndReset)
      .then(start.fail())
}
