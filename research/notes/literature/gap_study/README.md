# Gap study: a question worth a paper

## The goal

A paper at an A* machine-learning venue. This study finds the research question that is worth
the work. It runs no experiment and changes no code.

The top question of the user: **does a learned swarm solve something that one drone cannot
solve?** Our field is pursuit-evasion with learned teams of drones, on real drone dynamics, in
our own fast simulator.

## How to work

- **Start from the field, not from our runs.** Our runs answered a narrow question.
- **Read the raw material.** That is the papers themselves, the public reviews of the nearest
  papers, our code and our run files. Our notes and reports are leads, not facts.
- **Search by the citation graph too.** Read who cites the anchor papers, not only what a key
  word finds.
- **Let something else judge.** Each claim about a paper has its link and one short quote. A
  new agent attacks the candidates. The real reviews set the bar. The user and the supervisor
  pick.

## The parts

Do them in order. Each part can run in its own chat, and it reads the results of the parts
before it. Write the result under `## Result` in the file of the part, on one screen.

| part | its question |
|---|---|
| [1_question.md](1_question.md) | What exactly do we ask? |
| [2_field.md](2_field.md) | Who has answered it, or a part of it? |
| [3_bar.md](3_bar.md) | What does the venue accept? |
| [4_candidates.md](4_candidates.md) | Which questions can we chase? |
| [5_red_team.md](5_red_team.md) | Why does a reviewer reject each one? |
| [6_pick.md](6_pick.md) | What do we do? |

## What we have

- A simulator and a trainer in JAX: `swarm/`, with its map in `swarm/CLAUDE.md`. A run of 1e9
  steps takes 16 to 28 minutes on one A100.
- Dynamics that copy the MRS simulator, with tests against its C++ (`tests/golden/`).
- The task `chase`: pursuers with a net against one evader. Both sides can learn, or a pilot
  flies one side (`research/notes/tasks/task_chase_1v1.md`, `task_chase_3v1.md`).
- 26 experiment logs (`research/notes/experiment_logs/`), and the state of the last line of
  work (`handoff.md`).
- The papers: `research/papers/bibliography_index.md`. Each PDF has a text copy beside it.
- One real drone, the Eagle. We have no real swarm, so the proof is in simulation.

## Leads to test first

- [report_2026-11-25.md](../report_2026-11-25.md) is our own field report. Its searches were
  thin, and some of its claims failed a later check (`scratch/apf_claim/s1_claims_check.md`).
- Its main lead: no paper compares a learned team with one learned pursuer on the same task
  with real drone dynamics, and none scores a team against a best-response evader.
- Li et al. 2026 is the nearest paper that we hold: one learned pursuer fails against a faster
  evader, and a team wins. Its evader is a scripted APF.
- In our runs, a plan of one pursuer beats the scripted APF evader in 0.93 to 0.99 of the
  starts (`scratch/apf_claim/proofs.md`, "The plans"). So "one pursuer cannot" was a result of
  the learning there.

## Rules

- Read `CLAUDE.local.md` first. It names unpublished prior art and its rules. Nothing of it
  goes into this folder.
- Mark a claim with no source as "not checked".
- Put each new PDF into `research/papers/`, with its text copy and its row in the index.
- Ask the user when the choice is the user's: the venue and the pick.
