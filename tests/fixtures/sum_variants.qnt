// Synthetic fixture: algebraic Sum types (variant / matchVariant), tuples, and unit payloads.
module sum_variants {
  type JobState =
    | Idle
    | Queued(int)
    | Running((int, str))
    | Failed(str)

  var job: JobState
  var completed: int

  pure def jobPriority(j: JobState): int =
    match j {
      | Idle => 0
      | Queued(p) => p
      | Running(pair) => pair._1
      | Failed(_) => -1
    }

  pure def isQueued(j: JobState): bool =
    match j {
      | Queued(_) => true
      | _ => false
    }

  pure def isRunning(j: JobState): bool =
    match j {
      | Running(_) => true
      | _ => false
    }

  pure def isFailed(j: JobState): bool =
    match j {
      | Failed(_) => true
      | _ => false
    }

  pure def failWorker(j: JobState): JobState =
    match j {
      | Running(pair) => Failed(pair._2)
      | _ => j
    }

  action init = all {
    job' = Idle,
    completed' = 0,
  }

  action enqueue(prio: int): bool = all {
    job == Idle,
    job' = Queued(prio),
    completed' = completed,
  }

  action begin(worker: str): bool = all {
    isQueued(job),
    job' = Running((jobPriority(job), worker)),
    completed' = completed,
  }

  action finish = all {
    isRunning(job),
    completed < 10,
    job' = Idle,
    completed' = completed + 1,
  }

  action failJob = all {
    isRunning(job),
    job' = failWorker(job),
    completed' = completed,
  }

  action recover = all {
    isFailed(job),
    job' = Idle,
    completed' = completed,
  }

  action step = any {
    { nondet prio = 1.to(3).oneOf(); enqueue(prio) },
    { nondet worker = Set("w1", "w2").oneOf(); begin(worker) },
    finish,
    failJob,
    recover,
  }

  val inv_priority_range = jobPriority(job) >= -1 and jobPriority(job) <= 3
  val inv_completed_bounds = completed >= 0 and completed <= 10
  val inv_all = inv_priority_range and inv_completed_bounds

  run test_variant_lifecycle =
    init
      .then(enqueue(2))
      .then(begin("w1"))
      .expect(jobPriority(job) == 2 and isRunning(job))
      .then(finish)
      .expect(job == Idle and completed == 1)
}
