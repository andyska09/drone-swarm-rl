# Experiment logs

One file for each experiment, in a folder for its line of work: `<line>/<name>.md`. An
experiment is one question and the runs that answer it. `run/sweep.py` and
`tools/rci/sweeps/` call the same thing a sweep.

The name is a number and some words, `02_lr_ent`. The same name marks the runs,
`runs/<name>/`, and the batch script, `tools/rci/sweeps/<name>.sh`.

A file holds the design and one table of results. What we do next goes into the question
of the next experiment.

Write every file in the
[simple-english](../../../.claude/output-styles/simple-english.md) output style.

## The design

The top of the file. Before the run, the agent writes a draft and lists its picks. The
user edits it:

```markdown
# 02_lr_ent

**Question:** Which `lr` and `ent_coef` give the highest catch in `paths_3v1`?
**Setup:** `chase`, preset `paths_3v1`: three pursuers learn to catch one evader, and the evader flies along fixed paths.
**Test:** `lr` and `ent_coef`, four values each. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/02_lr_ent.sh`, 32 jobs.
```

- The **Setup** line is one sentence in plain words. It names the task and the preset, and
  it says what the game is: who flies against whom, and who learns, in a pool run or
  against a pilot. It holds no table of values, and it names no other experiment.
- The **Test** line names what changes between the runs, and how many values each thing
  takes. It does not list the values, because the rows of the results table show them.
- The exact configs live in the batch script. The file points to it.
- An experiment that one command can run, and that is not a sweep of values, has no batch
  script. Its **Runs** line lists the command in a code block, as in
  `chase_3v1_pool/00_pool_1v1.md`.
- Each config trains into `--out runs/<name>/<label>`, one run per seed. The label names
  the values that differ from the base.
- A batch script on RCI holds 40 jobs at most.

The design is done when the user pushes the file, and the batch script if it has one. The
push is the approval.

## The results

Under `## Results`, after the run: one table, with no text around it.

- The table answers the question of the experiment.
- Before the run, the user and the agent agree in the chat what the table holds. No
  script fixes the table, and no file holds its plan.
- After the run, the agent builds the table.

## The old logs

`avoidance_log.md` and `circle_swap_log.md` are from before 2026-11-16, in the old shape.
`chase_1v1/` and `chase_3v1_before/` hold the chase runs from before that date, in the
shape above. Such a file names the commit of its runs in place of a batch script, and its
runs keep their old folder names in `runs/`. Many of these runs are on older code, so
read the **Differs from** line of a file before you use its numbers.
