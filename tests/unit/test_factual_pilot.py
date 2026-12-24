import json
import random
from collections import Counter

import pytest

from keith_llm.artifacts import fingerprint
from keith_llm.sft.loader import tokenize_example
from keith_llm.sft.pilot import TASKS, blocks, candidates, question, select
from keith_llm.tokenizer.wrapper import KeithTokenizer


def creature(name, hp="16 (3d8 + 3)", attack="Dagger"):
    return (
        f"{name}\n\nM humanoid, N\nArmor Class 14\nHit Points {hp}\nSpeed walk 30 ft."
        f"\n\n{attack}\n\nMelee Weapon Attack: +3 to hit, reach 5 ft."
    )


def test_extract_bounded_facts_and_no_benchmark_subjects():
    sample = "\n\n".join(
        [
            creature("Scout"),
            creature("Invalid", "39 (7d8 + 7)", "Bite"),
            creature("Kobold"),
            creature("Sentinel"),
            creature("Wolf", "7 (2d6)", "Bite"),
        ]
    )
    scout, wolf = blocks(sample)
    assert scout["weapons"] == scout["attacks"] == ["Dagger"]
    assert wolf["attacks"] == ["Bite"] and not wolf["weapons"]
    assert question(wolf, "weapons", random.Random(42)) is None


@pytest.mark.parametrize(
    ("hp", "formula"), [("7 (2d6)", "2d6"), ("5 (2d6 - 2)", "2d6-2"), ("16 (3d8 + 3)", "3d8+3")]
)
def test_dice_formula(hp, formula):
    fact = next(blocks(creature("Scout", hp)))
    assert question(fact, "dice", random.Random(2))[1] == formula


def test_math_and_boundary():
    fact = next(blocks(creature("Scout")))

    class Fixed:
        def __init__(self, delta):
            self.delta = delta

        def choice(self, options):
            return self.delta

        def randint(self, *args):
            return 7

    for delta, expected in [(-1, "Miss"), (0, "Hit"), (1, "Hit")]:
        assert question(fact, "threshold", Fixed(delta), True)[1] == expected
    assert question(fact, "remaining_hp", Fixed(0), True)[1] == "9"


def test_frozen_pool_rejects_tampering(tmp_path):
    path = tmp_path / "doc.jsonl"
    doc = dict(id="a", source_group="g", system="dnd5e", doc_type="bestiary", text=creature("Wolf"))
    path.write_text(json.dumps(doc))
    manifest = {"groups": {"g": "train"}, "files": {"train": fingerprint(path)}}
    assert len(list(candidates(path, manifest, "train"))) == 1
    with pytest.raises(ValueError, match="assigned"):
        list(candidates(path, manifest, "dev"))
    path.write_text(json.dumps(doc) + "\n")
    with pytest.raises(ValueError, match="fingerprint"):
        list(candidates(path, manifest, "train"))


def test_select_deterministic_bounded_supervision(tiny_tokenizer_path):
    tok = KeithTokenizer.load(tiny_tokenizer_path)
    pool = [(str(i), str(i % 10), next(blocks(creature(f"Scout {i}")))) for i in range(100)]
    manifest = {"seed": 42, "context": 256}
    rows = select(pool, "train", manifest, tok, 10)
    assert rows == select(pool, "train", manifest, tok, 10)
    assert {r["task"] for r in rows} == set(TASKS)
    assert len(rows) == len({r["subject"] for r in rows})
    assert max(Counter(r["source_group"] for r in rows).values()) <= 10
    for row in rows:
        _, targets = tokenize_example(tok, row["instruction"], row["response"], 256)
        assert sum(t != -1 for t in targets) == row["supervised_tokens"]
        assert targets[-1] == tok.eos_id
    assert select(pool, "train", dict(manifest, context=1), tok, 10) == []


def test_weapons_with_embedded_commas_and_single_die():
    fact = next(blocks(creature("Scout", "4 (1d8)")))
    fact["attacks"] = ["Maul, +1", "Heavy Crossbow, +1"]
    prompt, answer = question(fact, "attacks", random.Random(2))
    assert "one per line" in prompt
    assert answer.splitlines() == fact["attacks"]
    prompt, answer = question(fact, "dice", random.Random(2), True)
    assert "1 die" in prompt and answer == "1d8"
