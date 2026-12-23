from keith_llm.data.clean import clean_pages, clean_text, is_quality


def test_clean_pages_strips_repeated_headers():
    bodies = [
        "The goblin waits.",
        "A wyvern circles.",
        "The door is trapped.",
        "Rain floods the crypt.",
        "An idol glimmers.",
        "The bridge collapses.",
    ]
    pages = [f"DUNGEON DELVER'S GUIDE\nPage {i}\n{body}" for i, body in enumerate(bodies, 1)]
    joined = clean_pages(pages)
    assert "DUNGEON DELVER'S GUIDE" not in joined
    assert "Page 3" not in joined  # digit-normalized page numbers count as repeats
    assert "The door is trapped." in joined


def test_clean_pages_leaves_short_docs_alone():
    pages = ["Header\nBody one.", "Header\nBody two."]
    joined = clean_pages(pages)
    assert joined.count("Header") == 2


def test_clean_text_dehyphenates_line_wraps():
    assert "fireball" in clean_text("the wizard casts fire-\nball at the horde")


def test_clean_text_fixes_mojibake_and_ligatures():
    cleaned = clean_text("the ﬁghter said â€œhaltâ€")
    assert "fighter" in cleaned  # NFKC folds the ﬁ ligature
    assert "“halt”" in cleaned or '"halt"' in cleaned  # ftfy repairs the mojibake


def test_clean_text_collapses_blank_runs():
    assert clean_text("a\n\n\n\n\nb") == "a\n\nb"


def test_is_quality_rejects_short_text():
    assert not is_quality("Too short.")


def test_is_quality_accepts_prose():
    prose = (
        "The party descends into the barrow, torchlight flickering over runes "
        "older than the kingdom itself. Something stirs in the dark below, and "
        "the air grows cold as the first skeleton claws free of its cairn."
    ) * 2
    assert is_quality(prose)


def test_is_quality_rejects_digit_soup():
    table = " ".join(str(n) for n in range(150))
    assert not is_quality(table)


def test_margin_titles_and_pagination_do_not_erase_stats_or_tables():
    bodies = [
        f"Armor Class {12 + i}\nSTR DEX CON\n{8 + i} 10 14\nField Guide\nHit Points {20 + i}"
        for i in range(4)
    ]
    pages = [f"\nField Guide\n{body}\nPage {n} of 12\n" for n, body in enumerate(bodies, 9)]
    assert clean_pages(pages) == "\n".join(f"\n{body}" for body in bodies)


def test_stats_at_both_edges_survive_even_when_identical():
    pages = [f"Armor Class 15\nAttack {i}\nHit Points {30 + i}" for i in range(4)]
    assert clean_pages(pages) == "\n".join(pages)


def test_short_pages_keep_isolated_numbers_and_body_lines():
    pages = ["11", "12", "13", "14"]
    assert clean_pages(pages) == "\n".join(pages)
    pages = [f"Armor Class {i}\nHit Points 20" for i in range(4)]
    assert clean_pages(pages) == "\n".join(pages)


def test_sequential_folios_at_consistent_margin():
    pages = [f"Bestiary\nArmor Class {i}\n{i}" for i in range(10, 14)]
    assert clean_pages(pages) == "\n".join(f"Armor Class {i}" for i in range(10, 14))
