"""Independent paired tasks. No training generator imports or shares these templates."""

import json
import random
from pathlib import Path


def questions():
    rng = random.Random(62209)
    for family in ("interval", "exception", "handoff", "alias", "route", "reserve"):
        for i in range(20):
            n = rng.randrange(60, 91)
            a, b, c = rng.sample(
                "Nessa Orin Dax Uma Pia Tovi Yuki Zed Bex Ivo Jori Fen Suri Voss".split(), 3
            )
            item = rng.choice(["sextant", "astrolabe", "chalice", "signet", "writ"])
            prefix = f"Expedition {i + 1}. "
            pair = []
            for swap in (False, True):
                if family == "interval":
                    q = (
                        f"Readings from {n - 5} through {n} are safe, endpoints included. "
                        f"The gauge reads {n + int(swap)}. Choose safe or unsafe."
                    )
                    ans = "unsafe" if swap else "safe"
                elif family == "exception":
                    q = (
                        f"Everyone is admitted except {a if swap else b}. "
                        f"Can {a} enter? Reply yes or no."
                    )
                    ans = "no" if swap else "yes"
                elif family == "handoff":
                    q = (
                        f"{a} gives the {item} to {b}. {b} passes it to {c if swap else a}. "
                        "Name the final holder only."
                    )
                    ans = c if swap else a
                elif family == "alias":
                    q = (
                        f"Cipher book: {a} means east, {b} means west. "
                        f"Decode {b if swap else a} into one direction."
                    )
                    ans = "west" if swap else "east"
                elif family == "route":
                    q = (
                        f"From {a} the red trail ends at {b} and the blue trail ends at {c}. "
                        f"Follow the {'blue' if swap else 'red'} trail. Destination only."
                    )
                    ans = c if swap else b
                else:
                    q = (
                        f"Of {n} seats, {i + 2 + int(swap)} must stay vacant. "
                        "What is the passenger limit? Digits only."
                    )
                    ans = str(n - i - 2 - int(swap))
                pair.append(
                    dict(
                        instruction=prefix + q,
                        response=ans,
                        category=family,
                        task=family,
                        system="independent",
                        pair=f"{family}/{i}",
                    )
                )
            rng.shuffle(pair)
            yield from pair


if __name__ == "__main__":
    path = Path("data/fresh/instructions/transfer-v1.jsonl")
    with path.open("x") as f:
        for row in questions():
            print(json.dumps(row), file=f)
