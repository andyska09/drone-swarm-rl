import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from swarm.learn import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--checkpoint", default="latest", help="'latest', an update number, or a path")
    p.add_argument(
        "--seat",
        action="append",
        nargs=2,
        default=[],
        metavar=("ROLE", "WHO"),
        help="who flies one role: a name from the task's PILOTS, another run "
        "directory, or a .pkl. Without it, the preset's pilot flies its role",
    )
    p.add_argument("--name", help="subdirectory under evals/")
    p.add_argument("--preset", help="fly another preset of the run's task, for example a bigger arena")
    p.add_argument(
        "--set-env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="change one EnvParams field of the run, for example apf_r_wall=5 or reward.coll_pp=0",
    )
    args = p.parse_args()

    path, summary = evaluate.evaluate(
        args.run, args.episodes, args.checkpoint, args.seat, args.name, args.preset, args.set_env
    )
    for key in sorted(summary):
        print(f"{key:>24}  {summary[key]:10.4f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
