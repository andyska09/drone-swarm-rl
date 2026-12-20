import argparse
import json
import math
import pathlib
import statistics

from scipy.stats import t

SCORE = "caught_e"
CONTEXT = ("coll_pp", "time_to_catch")


def mean(values):
    return sum(values) / len(values)


def t_interval(values):
    if len(values) < 2:
        return math.nan, math.nan
    half = t.ppf(0.975, len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))
    return mean(values) - half, mean(values) + half


def own_eval(run):
    config = json.loads((run / "config.json").read_text())
    seats = {role: "checkpoint" for role in config["env"]["roles"]}
    seats.update([config["env"]["piloted"]] if config["env"]["piloted"] else [])
    own = (seats, config["train"]["preset"], "latest", {})
    for file in sorted(run.glob("evals/*/eval.json")):
        found = json.loads(file.read_text())
        if (found["seats"], found["preset"], found["checkpoint"], found.get("set_env", {})) == own:
            return found["summary"]
    return None


def worst_case(runs):
    found = [json.loads(f.read_text())["W"] for f in (run / "score.json" for run in runs) if f.exists()]
    return f"{mean(found):.3f}" if found else ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweep", type=pathlib.Path)
    sweep = p.parse_args().sweep

    rows = []
    for config in sorted(d for d in sweep.iterdir() if d.is_dir()):
        runs = [d for d in config.iterdir() if d.is_dir()]
        evals = [found for found in map(own_eval, runs) if found]
        if evals:
            score = [e[SCORE] for e in evals]
            context = [mean([e[k] for e in evals]) for k in CONTEXT]
            rows.append(
                (
                    mean(score),
                    *t_interval(score),
                    min(score),
                    max(score),
                    *context,
                    worst_case(runs),
                    config.name,
                    len(evals),
                    len(runs),
                )
            )

    print(f"| config | seeds | {SCORE} | 95 % t interval | min | max | " + " | ".join(CONTEXT) + " | W |")
    print("|---" * (7 + len(CONTEXT)) + "|")
    for score, low, high, *numbers, w, name, done, total in sorted(rows, reverse=True):
        cells = [f"{score:.3f}", f"{low:.3f} to {high:.3f}", *(f"{v:.3f}" for v in numbers), w]
        print(f"| {name} | {done}/{total} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
