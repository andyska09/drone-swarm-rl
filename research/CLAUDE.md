# research/ — notes, papers and the reference code

- `notes/` — working notes. `tasks/` holds the task specs: `defaults.md` for what
  every task shares, and `task_<name>.md` for one task. `experiment_logs/` holds the
  experiments, one file each. `literature/` holds the literature reviews,
  and `literature/specs/` the paper specs, which `tools/specs/index.html` shows beside
  our task specs. `learning/` holds explainers of the theory. `reports/` holds the
  reports, one file each, with the date in its name.
- `code_sources/` (GITIGNORED) — reference code, **not ours**:
  `mrs_multirotor_simulator/` (the C++ we reimplement), `PPO_example/` (the
  supervisor's JAX PPO), `quad-swarm-rl/` (PyTorch swarm, upstream clone),
  `rl_tracking_eagle-cleaned-up-logic/` (Němeček's pursuit-evasion code). The
  rules that a file in these trees states are its owner's, not ours.
- `quad-swarm-rl` is a **live clone with its own `.git` and an `origin` pointing at
  the upstream GitHub repo**. Never commit or push from inside it. Treat every
  `code_sources/` tree as a read-only reference unless the user says otherwise.
- **Papers: grep the transcript, don't open the PDF.** Every PDF in `papers/` has a
  `pdftotext -layout` transcript as a sibling `.md`; open the PDF only for
  figures. [bibliography_index.md](papers/bibliography_index.md) is the
  entry point — a tracked table of paper → files → one-line summary. Add a row
  whenever a PDF of a published paper is added, and generate its transcript with
  `pdftotext -layout <file>.pdf <file>.md`.
- The PDFs and their transcripts are gitignored. Of `papers/`, only
  `bibliography_index.md` is tracked. `.git/info/exclude`, which is itself untracked,
  excludes the unpublished papers, so no tracked file names them.

## Run the reference code

Run each command from the folder of its own repo in `code_sources/`.

### PPO_example — JAX learner (the baseline we build on)

PureJaxRL-style PPO where the entire training loop is a single XLA program, ~1,000 lines.
`ppo/train.py` (ActorCritic + `make_train`), `ppo/wrappers.py`, `ppo/config.py`
(every hyperparameter), `envs/interceptor2d.py` (env + reward + `PRESETS`),
`run/{train,eval,plot}.py` (CLI → `runs/<preset>_s<seed>/`), `cluster/` (RCI SLURM).
`README_AGENT.md` lists the traps that its owner hit.

Its files name a conda env, `agiflight`, that does not exist here. Use `drone-swarm`.

```bash
python tests/test_smoke.py     # ~15 s: env checks + a learning gate
python run/train.py --steps 3e6 --num-envs 256 --num-steps 64 --num-minibatches 8   # CPU
python run/train.py            # GPU defaults: 4096 envs, 50M steps
python run/eval.py runs/straight_s0
python run/plot.py runs/straight_s0
```

### quad-swarm-rl — PyTorch swarm reference (attention)

Separate stack, separate env: Python ≥3.11, `pip install -e .` (numpy 1.26,
torch 2.5, sample-factory, numba, gym/gymnasium). Two halves:

- `gym_art/quadrotor_multi/` — the simulator: `quadrotor_dynamics.py`,
  `quadrotor_multi.py` (the multi-agent env), `collisions/`, `obstacles/`,
  `aerodynamics/` (downwash), and `scenarios/` — one file per task
  (`static_same_goal`, `swarm_vs_swarm`, `mix`, …), each subclassing
  `scenarios/base.py`. Numba-accelerated hot paths (`--quads_use_numba`).
- `swarm_rl/` — the training glue on top of Sample Factory APPO:
  `models/quad_multi_model.py` + `models/attention_layer.py` (the neighbor
  encoder — this is the "swarming with attention" piece we want),
  `env_wrappers/reward_shaping.py`, `runs/` (Sample Factory launcher scripts
  = experiment configs), `sim2real/` (PyTorch → C for Crazyflie firmware).

```bash
bash train.sh                                    # baseline multi-drone APPO run
python -m sample_factory.launcher.run --run=swarm_rl.runs.single_quad.single_quad \
    --max_parallel=4 --pause_between=1 --experiments_per_gpu=1 --num_gpus=4
python -m swarm_rl.enjoy --algo=APPO --env=quadrotor_multi --quads_render=True \
    --train_dir=... --experiment=... --quads_view_mode topdown
./run_tests.sh                                   # = python -m unittest (all tests)
python -m unittest gym_art.quadrotor_multi.tests.test_multi_env   # single test module
tensorboard --logdir=./                          # from the experiment folder
```

Key training flags to recognise: `--quads_mode` (scenario), `--quads_obs_repr`,
`--quads_neighbor_encoder_type=attention`, `--quads_neighbor_visible_num`,
`--quads_use_obstacles`, `--quads_use_downwash`, `--replay_buffer_sample_prob`.
