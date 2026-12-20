import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from swarm.learn import score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=pathlib.Path, help="a finished pool run")
    run = p.parse_args().run

    record = score.measure(run)
    names = [name for name in record["evaders"][0] if name != "seed"]
    print("seed  " + "  ".join(f"{name:>10}" for name in names))
    for evader in record["evaders"]:
        print(f"{evader['seed']:>4}  " + "  ".join(f"{evader[name]:10.4f}" for name in names))
    print(f"W = {record['W']:.4f}, from the evader with seed {record['worst_seed']}")
    print(f"wrote {run / 'score.json'}")


if __name__ == "__main__":
    main()
