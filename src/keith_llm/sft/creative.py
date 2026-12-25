"""Produce local, system-neutral fiction for the instruction candidate."""

import argparse
import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path

VERSION = "scene-v2"
MODEL = "mistral:latest"
ROOT = Path("data/fresh/instructions/candidate")
SEED = 1349
# Reserve locations, not just wordings, for development.
PLACES = {
    "train": (
        "a salt mine|a river crossing|a border fort|a village "
        "bathhouse|a canal lock|a mountain pass|a market on barges|a "
        "glassworks|a quarry|a flooded orchard|a printing house|a seaside inn|"
        "a hilltop observatory|a snowbound monastery|a water mill|a dye works|"
        "a miners' camp|a caravan stop|an abandoned courthouse|a coastal "
        "lighthouse|a town built on stilts|a ruined garden|a university "
        "library|a shipyard|a theater|a ferry terminal|a festival camp|a "
        "desert oasis|a bell foundry|a grain store|a vineyard|a fishing "
        "village|a cliffside cemetery|a silent city|a winter palace|a prison "
        "island|a traveling circus|a roadside shrine|a forest watchtower|a tea "
        "house|a network of tunnels|a port under quarantine|a ghost town|a "
        "cliffside railway|an island auction|a watchmaker's shop|a drifting "
        "space station|a submarine|a salvage yard|a lunar outpost|a desert "
        "research station|a floating laboratory|a midnight train|a radio "
        "station|a polar expedition|a city under a dome|a factory district|a "
        "museum after closing|a storm shelter|a crowded spaceport"
    ).split("|"),
    "dev": (
        "a tidal power plant|a marsh settlement|a derelict planetarium|"
        "a hilltop clinic|a ruined viaduct|an icebound harbor|a mountain cable "
        "car|a mushroom farm"
    ).split("|"),
}
OBJECTS = (
    "compass|drum|portrait|ledger|ring|mask|map|seal|coin|vial|flag|diary|"
    "medal|crystal|bracelet|knife|box|watch|mirror|flute|scroll|basket|"
    "letter|locket|glove|statue|puzzle|bottle|chain|candle|pendant|bone|"
    "feather|stamp|chessboard|cloak|boot|rope|whistle|tapestry|necklace|"
    "contract|shovel|flower|apple|hammer|tile|crown|book|ticket|brooch|"
    "sketch|amulet|saddle|ribbon|shield|flask|badge|needle|skull|brush|"
    "journal|glass|painting|token|barrel|hook|note|pin|hat|doll|pipe|scarf|"
    "cage|bell|anchor|ladder|bag|quill|fossil|bundle|statue|coin purse|"
    "package|poem|banner|cradle|screw|pot|bandage"
).split("|")
TWISTS = (
    "a debt comes due|a trusted witness lies|two rivals need each other|an "
    "heir has vanished|a ceremony goes wrong|the weather turns|an ally "
    "wants revenge|someone has switched sides|a deadline approaches|the "
    "law protects the culprit|a rescue would expose a secret|a stranger "
    "knows too much|the reward is stolen|a crowd panics|the trail goes "
    "cold|a rival makes a better offer|there is a shortage of food|two "
    "groups claim ownership|the wrong person is accused|a wager goes badly|"
    "the road is blocked|a worker goes missing|a promise is broken|the "
    "evidence contradicts a confession|someone is impersonating a relative|"
    "a feud threatens a truce|a courier refuses to leave|a warning arrives "
    "too late|the guide has a second job|an old friend returns"
).split("|")
ROLES = (
    "guide|courier|cook|medic|thief|singer|scout|smuggler|guard|refugee|"
    "judge|merchant|teacher|apprentice|captain|spy|healer|artist|hunter|"
    "historian|investigator|porter|scribe|tailor|surveyor|miner|poet|"
    "deserter|translator|diplomat|tax collector|bodyguard|ranger|dealer|"
    "lost traveler|shopkeeper|inventor|prisoner"
).split("|")
REQUESTS = {
    "adventure": [
        "Give me a short quest with a goal, a clue and a hard choice.",
        "Create an encounter with a nonviolent solution and a consequence for failure.",
        "Write a scene for the GM with two ways forward and a cost for each.",
        "Outline a three-beat adventure. Make the final decision matter.",
        "Pitch a mystery. Give the culprit, motive and one clue players can follow.",
        "Invent a rescue mission with a complication and a ticking clock.",
        "Design a tense negotiation. What does each side want and what can the party offer?",
        "Give a hook, an obstacle and a twist for a one-shot.",
        "Write a short GM briefing. Include what happens if the heroes do nothing.",
        "Plan a heist with a target, a security flaw and an unexpected witness.",
        "Set up a dilemma with two possible endings.",
        "Write a playable opening. End with a question for the players.",
    ],
    "world": [
        "Create an NPC with a motive, a secret and a line of dialogue.",
        "Describe a local custom and explain why an outsider might break it.",
        "Invent a faction. Give its goal, its rival and one reason to help it.",
        "Sketch an NPC. What would make them betray a friend?",
        "Describe a rumor and the truth behind it.",
        "Write a short location description with a sound, a smell and a hidden danger.",
        "Invent a local law, the event behind it and a loophole.",
        "Give an NPC a name, a contradiction and a favor to ask the party.",
        "Describe a meeting place, its regulars and one strange rule.",
        "Give a warning and a GM note about the danger.",
    ],
}
SYSTEM = (
    "Write original, playable tabletop RPG material. Be concrete and economical. "
    "Use the requested elements naturally. No preamble, no title, no rule statistics, "
    "no existing fictional franchises or real people. Aim for 45 to 65 words. End cleanly."
)


def request(split, category, index):
    rng = random.Random(f"{VERSION}/{SEED}/{split}/{category}/{index}")
    place = rng.choice(PLACES[split])
    role = rng.choice(ROLES)
    obj = rng.choice(OBJECTS)
    twist = rng.choice(TWISTS)
    task = rng.choice(REQUESTS[category])
    intro = rng.choice(
        [
            f"Set it at {place}. Include a {role} and a {obj}.",
            f"Location: {place}. Use a {role} and a {obj}.",
            f"Bring together a {role} and a {obj} at {place}.",
        ]
    )
    intro = re.sub(r"\ba ([aeiou])", r"an \1", intro)
    if category == "adventure":
        intro += " " + twist.capitalize() + "."
    prompt = rng.choice([task + " " + intro, intro + " " + task])
    return prompt, place, role, obj, task, rng.randrange(2**31)


def local_answer(prompt, seed):
    payload = dict(
        model=MODEL,
        stream=False,
        keep_alive="5m",
        messages=[dict(role="system", content=SYSTEM), dict(role="user", content=prompt)],
        options=dict(temperature=0.85, top_p=0.92, seed=seed, num_ctx=1024, num_predict=212),
    )
    with urllib.request.urlopen(
        "http://127.0.0.1:11434/api/chat", json.dumps(payload).encode(), timeout=150
    ) as response:
        result = json.load(response)
    return result["message"]["content"].strip() if result.get("done_reason") == "stop" else ""


def acceptable(answer, role, obj):
    words = re.findall(r"[a-z]+", answer.lower())
    if not 24 <= len(words) <= 118 or answer.rstrip('*"’” )')[-1:] not in ".!?":
        return False
    if re.search(
        r"<\||###|\b(?:as an ai|here's|here is|sure!|dungeon master:|"
        r"word count|glass finch|kobold|mira)\b",
        answer,
        re.I,
    ):
        return False
    if any(
        not re.search(r"\b" + re.escape(term) + r"(?:s|es)?\b", answer, re.I)
        for term in (role, obj)
    ):
        return False
    return len({tuple(words[i : i + 5]) for i in range(len(words) - 4)}) == len(words) - 4


def generate(path, train, dev):
    path.parent.mkdir(exist_ok=True, parents=True)
    seen = set()
    counts = Counter()
    positions = Counter()
    if path.exists():
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                key = row["split"], row["category"]
                counts[key] += 1
                positions[key] = max(positions[key], row["index"] + 1)
                seen.update((row["instruction"].casefold(), row["response"].casefold()))
    with path.open("a") as f:
        for split, n in (("dev", dev), ("train", train)):
            for category, goal in (("world", n), ("adventure", 2 * n)):
                key = split, category
                while counts[key] < goal:
                    i = positions[key]
                    if i > goal * 8 + 100:
                        raise ValueError(f"Too many rejects for {key}")
                    positions[key] += 1
                    prompt, place, role, obj, task, seed = request(split, category, i)
                    if prompt.casefold() in seen:
                        continue
                    answer = local_answer(prompt, seed)
                    if "End with a question" in task and not answer.endswith("?"):
                        continue
                    if "line of dialogue" in task and not re.search(r"[“\"]", answer):
                        continue
                    if "GM note" in task and "gm" not in answer.lower():
                        continue
                    if re.match(r"In the heart of", answer, re.I):
                        continue
                    if not acceptable(answer, role, obj) or answer.casefold() in seen:
                        continue
                    seen.update((prompt.casefold(), answer.casefold()))
                    row = dict(
                        split=split,
                        category=category,
                        task=task,
                        instruction=prompt,
                        response=answer,
                        system="system-neutral",
                        generator=VERSION,
                        source=MODEL,
                        source_group="scene/" + place,
                        seed=seed,
                        index=i,
                    )
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    counts[key] += 1
                    if counts[key] % 100 == 0 or counts[key] == goal:
                        print(key, counts[key], i + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, default=ROOT / "v2.jsonl")
    parser.add_argument("--train", type=int, default=12)
    parser.add_argument("--dev", type=int, default=3)
    generate(**vars(parser.parse_args()))
