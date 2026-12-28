"""Build a separate, reproducible 5,120-row Correction 4 adapter."""

import random
from collections import Counter
from pathlib import Path

from train import OUT, ROOT, AutoTokenizer, _record_to_turns, fingerprint, fit, messages, read

from keith_llm.evaluation import CASES
from keith_llm.sft.balanced import BANNED

DEST = OUT.parent / "adapter-v2"
SOURCE = Path("data/fresh/instructions/balanced-v3/train.jsonl")


def build():
    if fingerprint(SOURCE) != "34700ba2b73a5c8232a32f4006aafadf99304a47ac6bfbfc91035bf065151805":
        raise ValueError("unexpected source")
    tok = AutoTokenizer.from_pretrained(ROOT, local_files_only=True)
    rng = random.Random(4404)
    root = SOURCE.parent
    held = (
        read(root / "dev.jsonl")
        + read(root / "benchmark.jsonl")
        + read(root.parent / "transfer-v1.jsonl")
        + read(Path("data/correction3/lookup.jsonl"))
    )
    blocked = {r["source_group"] for r in held if "source_group" in r}
    seen = {case[1].casefold() for case in CASES}
    seen.update(r.get("instruction", "").casefold() for r in held)
    pool = list(enumerate(read(SOURCE)))
    rng.shuffle(pool)
    data = []
    counts = Counter()

    def add(i, turns, category, creative=False):
        q, a = turns[-1]
        key = str(turns[:-1]) + q.casefold() if len(turns) > 1 else q.casefold()
        if key in seen or BANNED.search(q + " " + a):
            return False
        chat = messages(q, turns[:-1], creative)
        prefix = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
        full = tok.apply_chat_template(chat + [dict(role="assistant", content=a)], tokenize=True)
        if len(full) > 176 or full[: len(prefix)] != prefix or full[-1] != tok.eos_token_id:
            return False
        seen.add(key)
        data.append((i, full, [-100] * len(prefix) + full[len(prefix) :]))
        counts[category] += 1
        return True

    for cat, count in dict(
        reading=1280,
        dice=768,
        rules=768,
        conversation=512,
        equipment=640,
        general=512,
        creative=256,
    ).items():
        for i, r in pool:
            if r["source_group"] in blocked:
                continue
            kind = {"reading-v1": "reading", "scene-v2": "creative"}.get(
                r["generator"], r["category"]
            )
            if kind != cat or r["generator"].startswith("bestiary"):
                continue
            add(i, _record_to_turns(r), cat, cat == "creative")
            if counts[cat] == count:
                break
        if counts[cat] != count:
            raise ValueError((cat, counts))
    for i in range(384):
        goal = rng.randint(10, 91)
        value = rng.choice([goal, goal - 1, goal + 1, rng.randint(1, 100)])
        if (goal, value) == (40, 37):
            value = 36
        inclusive = bool(i % 2)
        rule = "at or below" if inclusive else "strictly below"
        ok = value <= goal if inclusive else value < goal
        q = (
            f"Trial {i + 1}. In a percentile check, a roll {rule} {goal} succeeds. "
            f"The roll is {value}. Reply success or failure."
        )
        add(f"percentile-{i}", [(q, "success" if ok else "failure")], "percentile")
    if len(data) != 5120:
        raise ValueError(counts)
    rng.shuffle(data)
    print(counts, flush=True)
    return data


if __name__ == "__main__":
    fit(build(), DEST, lr=3e-5, micro=2)
