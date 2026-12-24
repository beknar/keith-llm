"""Original, deterministic instruction exercises with explicit premises."""

import random
import re

from keith_llm.sft.creative import OBJECTS, ROLES

FIRST = (
    "Amber Ash Black Blue Bronze Cloud Copper Dawn Deep East Ember Fern "
    "Frost Gold Gray Green High Iron Jade June Lake Last Lost Moon North "
    "Oak Old Pale Red Rose Salt Sea South Star Stone Sun West White Winter"
).split()
LAST = (
    "Arch Banner Bark Bay Bear Bell Bend Bird Blade Bloom Brook Castle "
    "Crest Crown Dawn Deer Dove Drum Falcon Field Flame Flower Ford Fox "
    "Gate Hall Hand Hawk Hill Horn House Isle Lake Leaf Light Lion Moon "
    "Oak Peak Rain Raven Reed Ridge Road Rock Rose Shell Shore Sky Snow "
    "Song Spring Stone Thorn Tree Vale Watch Wind Wolf Wood"
).split()
GEAR = (
    "spear sword dagger sling hammer crossbow staff scimitar axe bow mace "
    "club lance pike whip trident flail rapier"
).split()
ACTIONS = (
    "Climb Dodge Sprint Listen Search Read Rest Signal Swim Parry Brace "
    "Scout Track Disengage Grapple Leap Aim Withdraw Retreat Sneak"
).split()


def exercise(category, i, split):
    rng = random.Random(f"exercise-v1/{split}/{category}/{i}")
    pick = rng.choice
    names = [a + " " + b for a, b in zip(rng.sample(FIRST, 4), rng.sample(LAST, 4), strict=True)]
    # Disjoint campaign identifiers for independent synthetic scenarios.
    name = (
        pick(
            {
                "train": ["Fort", "Town", "Camp", "Station", "Port", "Guild"],
                "dev": ["Abbey", "Village"],
                "benchmark": ["Lodge", "Citadel"],
            }[split]
        )
        + " "
        + names[0]
    )
    a, b, c = rng.sample(GEAR, 3)
    u, v, w = rng.sample(ACTIONS, 3)
    x, y, z = rng.sample(range(2, 49), 3)
    item, other, third = rng.sample(list(dict.fromkeys(OBJECTS)), 3)
    role = pick(ROLES)
    history = []
    if category == "equipment":
        tasks = [
            (
                (
                    f"The {role} carries a {a}, a {b} and a {item}. Which two weapons are "
                    "listed? Use inventory order."
                ),
                f"{a}, {b}",
            ),
            (
                (
                    f"{name} allows {u}, {v} and {w}. {v} is on cooldown. List the "
                    "available actions in order."
                ),
                f"{u}, {w}",
            ),
            (
                f"A {a} costs {x} coins and a {b} costs {y}. Name the cheaper weapon.",
                a if x < y else b,
            ),
            (
                (
                    f"Loadout at {name}: {a} ({x} damage), {b} ({y}), {c} ({z}). Which "
                    "deals the most damage?"
                ),
                max(zip((x, y, z), (a, b, c), strict=True))[1],
            ),
            (
                f"At {name}, {role} gear: {item}, {other}, {third}. Return the second item only.",
                other,
            ),
            (
                (
                    f"At {name} trade the {a} for a {c}. You also have a {b}. List your "
                    "current weapons alphabetically."
                ),
                ", ".join(sorted((b, c))),
            ),
            (f"The {role} can {u} or {v} with a {a}. Which action comes first in this list?", u),
            (
                (
                    f"{name} sells a {a} for {x} coins. You have {x + y}. How much is left "
                    "if you buy it?"
                ),
                f"{y} coins",
            ),
            (
                (
                    f"The {role} has {x} HP and a {a}. Is a {b} mentioned in their "
                    "inventory? Explain briefly."
                ),
                f"No. The listed weapon is a {a}.",
            ),
            (
                f"At {name}, the {a} has range {x} m. Can it reach {y} m?",
                f"Yes, {y} m is within {x} m." if y < x else f"No, {y} m exceeds {x} m.",
            ),
        ]
    elif category == "rules":
        low = pick([True, False])
        tie = pick([True, False])
        n = pick([x, y])
        cond = ("below" if low else "above") + (" or equal to" if tie else "")
        passed = tie if n == x else (n < x if low else n > x)
        tasks = [
            (
                (
                    f"{name} check: roll {cond} {x} to succeed. The result is {n}. Reply "
                    "success or failure."
                ),
                "success" if passed else "failure",
            ),
            (
                (
                    f"In {name}, damage is halved, rounded down. A blow deals {x}. How much "
                    "gets through?"
                ),
                f"{x // 2} damage",
            ),
            (
                (
                    f"Every {x} points earns one token. At {name} I scored {x * y + 1}. How "
                    "many tokens?"
                ),
                str(y),
            ),
            (
                (
                    f"At {name}, only {u} and {v} are legal while blinded. Can I use {w}? "
                    "Give the legal options."
                ),
                f"No. You can use {u} or {v}.",
            ),
            (
                (
                    f"{name} uses a stress limit of {x}. At or above it you flee. Stress is "
                    f"{n}. Answer flee or stay."
                ),
                "flee" if n >= x else "stay",
            ),
            (
                f"In {name}, spend {x} energy to {u}. I have {y}. How much more energy do I need?",
                str(max(0, x - y)),
            ),
            (
                (
                    f"House rule at {name}: shields absorb up to {x} damage per round. A "
                    f"single hit deals {y} this round. Give unabsorbed damage."
                ),
                str(max(0, y - x)),
            ),
            (
                (
                    f"In {name}, higher initiative acts first. {u} has {x}, {v} has {y}. "
                    "Which goes first?"
                ),
                u if x > y else v,
            ),
        ]
    elif category == "dice":
        sides = pick([4, 6, 8, 10, 12, 20, 100])
        count = rng.randint(2, 12)
        expr = f"{count}d{sides}+{x}"
        tasks = [
            (
                f"Give dice notation only: roll {count} dice with {sides} sides each and add {x}.",
                expr,
            ),
            (
                f"What is the maximum for {expr}? Show the multiplication.",
                f"{count} × {sides} + {x} = {count * sides + x}",
            ),
            (f"How low can {expr} roll? Dice start at one.", f"{count} + {x} = {count + x}"),
            (
                f"Rolls: {x}, {y}, {z} on percentile dice. Keep the lowest. Number only.",
                str(min(x, y, z)),
            ),
            (f"After losing {y} HP from {x + y}, how many HP does the {role} have?", f"{x} HP"),
            (
                f"Divide {x * y} coins evenly among {x} players. Show the calculation.",
                f"{x * y} ÷ {x} = {y}",
            ),
            (f"Total these three d100 results: {x}, {y}, {z}.", str(x + y + z)),
            (
                f"Explain {expr} in words.",
                f"Roll {count} {sides}-sided dice and add {x} to the total.",
            ),
        ]
    elif category == "general":
        tasks = [
            (
                f"Sort alphabetically, separated by commas: {item}, {other}, {third}.",
                ", ".join(sorted((item, other, third))),
            ),
            (f"Reverse the order of these words: {a} {b} {c}.", f"{c} {b} {a}"),
            (f"Uppercase this place name: {name}", name.upper()),
            (
                f"Write one item per line, preserving order: {item}, {other}, {third}.",
                f"{item}\n{other}\n{third}",
            ),
            (f"Extract just the location: The {role} left a {item} at {name}.", name),
            (
                (
                    f"Remove duplicates, keeping first appearances: {item}, {other}, "
                    f"{item}, {third}, {other}."
                ),
                f"{item}, {other}, {third}",
            ),
            (
                f"Return these numbers from smallest to largest, space separated: {x} {y} {z}",
                " ".join(map(str, sorted((x, y, z)))),
            ),
            (f"Make a hyphenated lowercase slug for {name}.", name.lower().replace(" ", "-")),
        ]
    elif category == "conversation":
        history = [
            (
                f"Remember our base is {name}. Our contact is {names[1]}.",
                f"Base: {name}. Contact: {names[1]}.",
            )
        ]
        tasks = [
            ("What is the base called? Give just the name.", name),
            ("Who is our contact?", names[1]),
            ("Which base did I mention?", name),
            ("Summarize both details in one sentence.", f"Our contact at {name} is {names[1]}."),
        ]
        if i % 4 == 2:
            history.append(
                (f"Correction: move our base to {names[2]}.", f"The base is now {names[2]}.")
            )
            tasks[2] = ("Where are we based now? Just the name.", names[2])
        if i % 4 == 1:
            history.append((f"We found a {item} at the base.", f"Found at {name}: {item}."))
        if i % 4 == 3:
            history = [
                (f"My {role} at {name} has {x} coins.", f"Starting balance: {x} coins."),
                (f"Add {y} coins.", f"The new balance is {x + y} coins."),
            ]
            tasks[3] = ("How many did we have before that?", f"{x} coins")
    else:
        raise ValueError(category)
    j = i % len(tasks)
    prompt, answer = tasks[j]
    turns = history + [(prompt, answer)]

    messages = [
        dict(role=actor, content=re.sub(r"\ba ([aeiou])", r"an \1", value))
        for turn in turns
        for actor, value in zip(("user", "assistant"), turn, strict=True)
    ]
    return dict(
        variant=expr if category == "dice" and j in (0, 1, 2, 7) else None,
        messages=messages,
        task=f"{category}-{j}",
        category=category,
        source=f"{split}/{category}/{i}",
        source_group=f"original/{split}/{name}",
        system="system-neutral",
        generator="exercise-v1",
    )
