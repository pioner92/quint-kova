// Synthetic fixture: nested Set, List, and Map collections with pure helpers and order-independent folds.
module bounded_collections {
  type Bucket = {
    tags: Set[str],
    scores: List[int],
  }

  pure val KEYS = Set("alpha", "beta", "gamma")
  pure val TAGS = Set("fast", "safe", "tiny")

  var buckets: str -> Bucket
  var active: Set[str]

  pure def totalScore(xs: List[int]): int =
    xs.foldl(0, (acc, v) => acc + v)

  pure def sumAllScores(m: str -> Bucket): int =
    m.keys().fold(0, (acc, k) => acc + totalScore(m.get(k).scores))

  action init = all {
    buckets' = KEYS.mapBy(_ => { tags: Set(), scores: [] }),
    active' = Set(),
  }

  action addTag = {
    nondet k = KEYS.oneOf()
    nondet t = TAGS.oneOf()
    val cur = buckets.get(k)
    all {
      not(cur.tags.contains(t)),
      buckets' = buckets.put(k, { ...cur, tags: cur.tags.union(Set(t)) }),
      active' = active.union(Set(k)),
    }
  }

  action pushScore = {
    nondet k = KEYS.oneOf()
    nondet v = 1.to(4).oneOf()
    val cur = buckets.get(k)
    all {
      cur.scores.length() < 4,
      buckets' = buckets.put(k, { ...cur, scores: cur.scores.append(v) }),
      active' = active.union(Set(k)),
    }
  }

  action clearBucket = {
    nondet k = active.oneOf()
    all {
      buckets' = buckets.put(k, { tags: Set(), scores: [] }),
      active' = active.exclude(Set(k)),
    }
  }

  action step = any {
    addTag,
    pushScore,
    clearBucket,
  }

  val inv_keys_stable = buckets.keys() == KEYS
  val inv_active_subset = active.subseteq(KEYS)
  val inv_scores_bounded = sumAllScores(buckets) >= 0 and sumAllScores(buckets) <= 48
  val inv_all = inv_keys_stable and inv_active_subset and inv_scores_bounded

  run test_bucket_updates =
    init
      .then(all {
        buckets' = buckets.put("alpha", { tags: Set("safe"), scores: [2, 3] }),
        active' = Set("alpha"),
      })
      .expect(sumAllScores(buckets) == 5 and active == Set("alpha"))
}
