# 13_central_sparse_scale

**Question:** Does the central policy with attention learn to catch in a 3v1 pool run, when a pursuer gets no reward for closing on the evader? And does it catch more when each update has 8 times more data?
**Setup:** `chase`, preset `3v1`, as a pool run: one central policy that flies three pursuers and one evader both learn, each side against the older versions of the other.
**Test:** The data of one update, two values. Seeds 0 and 1 at the base size, and seeds 0 to 7 at 8 times the size.
**Runs:** RCI, `tools/rci/sweeps/13_central_sparse_scale.sh`, 10 jobs, after the test runs below.

- Both configs are `no_layernorm` of `11_central_attention_no_layernorm` with `reward.progress=0`. That run gives the rows to compare with.
- `reward.progress=0`: a pursuer gets no reward for closing on the evader. The reward for a catch stays, and so do the costs of a contact, of a failure and of the rate command. The reward of the evader does not change.
- `sparse` has no other change.
- `sparse_x8` has 8 times more data in one update: 16384 environments × 256 steps for each side, in place of 4096 × 128. It has 1.12e10 steps in place of 1.4e9. So the number of updates stays the same, 95 for each side in each phase.
- `sparse_x8` runs with `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`. With it, JAX takes 95 % of the memory of the GPU, in place of 75 %. The test `16384x256` below filled the 75 %.
- The runs have no score. The score takes `num_envs` and `num_steps` from the run and keeps its 5e8 steps. So the new evaders of `sparse_x8` get 8 times fewer updates, and `W` comes out too high.

The time limit of a job is its expected time plus one tenth, rounded up to 15 minutes.

- The expected time is 1330 updates × the seconds of one update, plus 22 minutes.
- The 22 minutes are from the base run. Training spends 12 minutes outside the updates, at the start and at the 13 phase changes. The eval and the matrix take 10 minutes.
- `sparse`: one update takes 1.7 s in the base run. So the expected time is 60 minutes, and the limit is 1:15:00.
- `sparse_x8`: one update takes 9.58 s in the test `16384x256`. So the expected time is 234 minutes, and the limit is 4:30:00.
- A pool run that hits the time limit resumes.

## Test runs

Three short jobs run before the 10 jobs. They show if the batch fits into the memory of the GPU, how much memory a batch needs, and how long one update takes.

```bash
test_run() {
    XLA_PYTHON_CLIENT_PREALLOCATE=false python3 tools/rci/submit.py --walltime $4 -- \
        --task chase --preset 3v1 --steps $3 \
        --set generations=1 \
        --set central_policy=pursuer --set central_layernorm=false \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=0.001 \
        --set gamma=0.995 --set clip_eps=0.1 \
        --set num_envs=$1 --set num_steps=$2 \
        --set-env reward.progress=0 \
        --out runs/13_central_sparse_scale/test/$1x$2
}

test_run 4096 128 4.2e7 0:15:00
test_run 8192 256 1.68e8 0:20:00
test_run 16384 256 3.36e8 0:30:00
```

- Each test is a run of the batch script with two changes: `generations=1`, and so few steps that each side gets 40 updates, 20 in each of the two phases.
- The expected times are 9, 12 and 17 minutes, if a step is as fast as in the base run: 6 minutes for the start, 2 minutes for the eval and the matrix, and the 40 updates.
- A job on RCI gets a whole A100 with 40 GB. JAX takes 75 % of it when it starts, so `gpumem` reads 30.8 GB for every job, whatever it needs.
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` makes JAX take memory only when it needs it. Then `gpumem` shows what the job took. It can read higher than the true need, because JAX takes memory in pieces and does not give it back.
- The 10 jobs run without the variable.

After the jobs end, on `login3`:

```bash
sacct -j <job ids> -n -P -o JobID,State,Elapsed,TRESUsageInMax | grep batch
```

- `gres/gpumem` in that line is the memory of the GPU that the job took.
- A job that ran out of memory has `RESOURCE_EXHAUSTED` in `logs/<job id>.out`.
- The seconds of one update come from the column `seconds` of `metrics.csv`, for the rows of one side: the seconds between update 5 and update 20, divided by 15. The first updates hold the compile time, so they stay out.
- The steps per second are 2 × `num_envs` × `num_steps`, divided by the seconds of one update.

| test | data of one update, against the base | out of memory | `gpumem` | seconds of one update | steps per second |
|---|---|---|---|---|---|
| `4096x128` | 1 | no | 5.2 GB | 1.67 | 6.3e5 |
| `8192x256` | 4 | no | 18.0 GB | 5.44 | 7.7e5 |
| `16384x256` | 8 | no | 30.8 GB | 9.58 | 8.8e5 |

- `16384x256` fits, so `sparse_x8` keeps its batch.
- The 30.8 GB of `16384x256` is the 75 % of the GPU again. So JAX stops there with the variable too. The test shows that the batch fits, and not how much memory is left.
- The tests `4096x128` and `8192x256` hit their time limit in the matrix, after the training and the eval. Their numbers in the table are complete. The start and the matrix took longer than the 8 minutes that the time limits allowed for.
