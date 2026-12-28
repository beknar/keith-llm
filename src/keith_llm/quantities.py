"""System-scoped search over training sentences containing literal quantities."""

import re
from pathlib import Path

from keith_llm.retrieval import build
from keith_llm.sft.excerpts import VALUE

INDEX = Path("data/correction4/quantities-v2.sqlite")
BOUNDARY = re.compile(r"(?<=[.!?])\s+")
DIGIT = re.compile(r"\d")


def sentences(text):
    start = 0
    for match in BOUNDARY.finditer(text):
        if 20 <= match.start() - start <= 600 and DIGIT.search(text, start, match.start()):
            body = text[start : match.start()]
            if VALUE.search(body):
                yield start, body
        start = match.end()
    if 20 <= len(text) - start <= 600 and VALUE.search(text[start:]):
        yield start, text[start:]


def stems(texts):
    """Apply exactly the tokenizer used by the search index."""
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE VIRTUAL TABLE tokens USING fts5(body, tokenize='porter unicode61');
            CREATE VIRTUAL TABLE words USING fts5vocab(tokens,'instance');
        """)
        db.executemany("INSERT INTO tokens VALUES(?)", ((t,) for t in texts))
        result = [[] for _ in texts]
        for word, doc in db.execute("SELECT term, doc FROM words ORDER BY doc,offset"):
            result[doc - 1].append(word)
        return result


PHB = "6f4bde61a6fe3be609278c98bd9df72e5f98bf98"


def handbook_words(body):
    """Repair narrow OCR errors in prose, never the returned quote or number."""
    body = re.sub(r"(?<=[a-z])I(?=[a-z])", "l", body)
    body = re.sub(r"\bspe(?:11|ll)(?=ends?\b)", "spell ", body, flags=re.I)
    body = re.sub(r"\b(any|a|the)ereature\b", r"\1 creature", body, flags=re.I)
    body = re.sub(
        r"\b(is|of|by|if|it|a)(?=\d|another\b|this\b|itexceeds\b|exceeds\b)",
        r"\1 ",
        body,
        flags=re.I,
    )
    body = re.sub(r"\bali out toa range\b", "all out to a range", body, flags=re.I)
    body = re.sub(r"\bdim [Ii]ight\b", "dim light", body)
    body = re.sub(r"\bbright 1ight\.and\b", "bright light, and", body)
    # Limit repairs to known OCR tokens. Numeric spans always use the raw text.
    repairs = {
        "vou": "you",
        "lheir": "their",
        "polency": "potency",
        "casling": "casting",
        "wilhin": "within",
        "iflheyhave": "if they have",
        "nolbeen": "not been",
        "oflhe": "of the",
        "oflhis": "of this",
        "iryou": "if you",
        "iilusion": "illusion",
        "iteach": "it each",
        "itisdispelled": "it is dispelled",
        "kipoints": "ki points",
        "regainyour": "regain your",
        "iffresh": "if fresh",
        "isvery": "is very",
        "inuensely": "in densely",
        "afighter": "a fighter",
        "aspeed": "a speed",
        "slol": "slot",
        "leveior": "level or",
        "levelbeyond": "level beyond",
        "foreach": "for each",
        "criticai": "critical",
        "acriticai": "a critical",
        "hitwith": "hit with",
        "lighl": "light",
        "ifitwere": "if it were",
        "indim": "in dim",
    }
    body = re.sub(r"\b[a-z]+\b", lambda m: repairs.get(m[0].lower(), m[0]), body, flags=re.I)
    body = re.sub(r"\bVou(?=can|cause|are)", "You ", body)
    body = re.sub(r"\brollfor(?=each\b)", "roll for ", body, flags=re.I)
    body = re.sub(r"\beverydayfor\b", "every day for", body, flags=re.I)
    body = re.sub(r"\bIcvelofali(?=[a-z])", "level of all ", body)
    body = re.sub(r"\bAIight\b", "A light", body)
    body = re.sub(r"\beosts\b", "costs", body)
    body = re.sub(r"(\d)gpper\b", r"\1 gp per", body)
    body = re.sub(r",(?=[a-z])", ", ", body)
    body = re.sub(r"\bDC(\d+)(?=[A-Z])", r"DC \1 ", body)
    body = re.sub(r"(\d)(?=feet\b|minutes?\b|hours?\b)", r"\1 ", body)
    body = re.sub(r"\b(up|you|on)(?=to\b|within\b|your\b)", r"\1 ", body, flags=re.I)
    body = re.sub(r"\bIhat\b", "that", body)
    body = re.sub(
        r"\b(lhe|objecl|levei)\b",
        lambda m: {"lhe": "the", "objecl": "object", "levei": "level"}[m[0]],
        body,
    )
    body = re.sub(
        r"\b(fire|cold|acid|psychic|radiant|necrotic|force|thunder|lightning)damage\b",
        r"\1 damage",
        body,
        flags=re.I,
    )
    body = re.sub(r"\b(holy|arcane)symbol\b", r"\1 symbol", body, flags=re.I)
    body = re.sub(r"\bloademiplane\b", "to a demiplane", body)
    body = re.sub(r"\b(?:01' |OI'(?=[a-z]))", "or ", body)
    body = re.sub(r"\bisaplace\b", "is a place", body, flags=re.I)
    return re.sub(r"\bsaving thraw\b", "saving throw", body, flags=re.I)


def ocr_terms(body, tokens):
    """Recover joined function words only when the query attests the suffix."""
    body = handbook_words(body)
    return re.sub(
        r"\b(any|an|a|by|for|if|in|is|of|on|the|to|you)([a-z]{3,})\b",
        lambda m: (
            m[1] + " " + m[2]
            if m[2].lower() in tokens or m[2].lower().removesuffix("ed") in tokens
            else m[0]
        ),
        body,
        flags=re.I,
    )


def candidates(db, system, question, source=None, *, minimum=None):
    import math

    from keith_llm.constants import SYSTEMS
    from keith_llm.retrieval import IGNORE

    if system not in SYSTEMS:
        raise ValueError("invalid scope")
    stop = IGNORE | set(
        "die dice damage time amount must before after long each per its has take".split()
    )
    # Unit and comparison wording is checked against the answer, not a rare topic.
    query = re.sub(r"\b(?:maximum distance allowed|gold pieces?)\b", " ", question.lower())
    # Rank the subject independently of the requested comparison.
    query = re.sub(r"\bshortest (\w+) duration eligible for\b", r"\1 duration", query)
    query = re.sub(
        r"\bdistance must (.+?) exceed for at least\b", r"\1 more than away for at least", query
    )
    query = re.sub(r"\bweight example where .+? gained\b", "weighs", query)
    query = re.sub(r"\b(fourth|fifth)\b", lambda m: "4th" if m[0] == "fourth" else "5th", query)
    query = re.sub(r"\bupper end of the suggested spacing between\b", "", query)
    query = re.sub(r"\bup to (\w+) chosen\b", r"up to \1 choose", query)
    query = re.sub(r"\b(?:first|second|third) diagonal square\b", r"\g<0> counts", query)

    # Separate the requested duration unit from the subject of a listed example.
    if re.search(r"\bdice expression\b.*\bduration measured in \w+\b", query):
        query = re.sub(r"\b(?:expression|gives|example|duration|measured)\b", " ", query)
    query = re.sub(r"\bdarkness also looks like\b", "darkness as if it were", query)
    # Rank the stated end conditions, keeping both in the evidence check below.
    query = re.sub(r"\bstays alive and isn['’]t incapacitated\b", "is incapacitated or dies", query)
    # Only strip distance wording as part of a paraphrased save trigger.
    # Other range questions use these terms to rank competing passages.
    if re.search(r"\b(?:be to risk becoming|still need to make)\b", query):
        query = re.sub(r"\bhow (?:near|far away) (?:can|must)\b", "how", query)
    query = re.sub(r"\b(?:be to risk becoming|on a failed|still need to make)\b", " ", query)
    tokens = [w for w in re.findall("[a-z0-9]{3,}", query) if w not in stop][:48]
    tokens.extend(w.lower() for w in re.findall(r"\b[A-Z]{2}\b", question)[:8])
    words = stems([" ".join(tokens)])[0]
    weights = {}
    for token, word in zip(tokens, words, strict=True):
        row = db.execute("SELECT doc FROM terms WHERE term=?", (word,)).fetchone()
        if not row and len(token) >= 6:
            return []
        weights[word] = max(1, math.log(1000000 / (row[0] if row else 1)))
    if len(weights) < 3:
        return []
    if minimum is None or (source and PHB in source):
        query_tokens = dict.fromkeys(tokens)
        suffix = "ORDER BY rank LIMIT 80" if minimum is None else "LIMIT 4001"
    else:
        # A sentence missing every selected stem cannot reach the coverage floor.
        # This second search must not silently truncate at the ranking cutoff.
        selected = set()
        total = sum(weights.values())
        for word in sorted(weights, key=weights.get, reverse=True):
            selected.add(word)
            if sum(w for t, w in weights.items() if t not in selected) / total < minimum - 1e-9:
                break
        query_tokens = dict.fromkeys(t for t, w in zip(tokens, words, strict=True) if w in selected)
        suffix = "LIMIT 4001"
    phrase = " OR ".join(f'body:"{t}"' for t in query_tokens)
    sql = "SELECT body,doc,offset FROM passages WHERE passages MATCH ? AND system=? "
    args = [f'system:"{system}" AND ({phrase})', system]
    if source is not None:
        ids = (source,) if isinstance(source, str) else tuple(source)
        if not ids:
            return []
        sql += "AND doc IN (" + ",".join("?" for _ in ids) + ") "
        args.extend(ids)
    rows = db.execute(sql + suffix, args).fetchall()
    if minimum is not None and len(rows) > 4000:
        return None
    matches = []
    # Keep raw bodies for all offsets, agreement checks and displayed evidence.
    condition = re.search(
        r"\b(turned|frightened|charmed|stunned|poisoned|restrained|blinded|prone) creature\b",
        question,
        re.I,
    )
    spacing = re.search(r"\bbetween (?:a|an) ([a-z-]+) and another \1\b", question, re.I)
    actor = re.search(r"\bdoes (?:a|an|the) ([a-z-]{3,}) (?:deal|inflict|cause)\b", question, re.I)
    ending = re.search(r"\bend the spell\b", question, re.I)
    texts = [ocr_terms(body, tokens) if doc == PHB and source else body for body, doc, _ in rows]
    if source and system == "dnd5e":
        texts = [
            re.sub(
                r"\bitselffrom\b",
                "itself from",
                re.sub(r"\bofferrous\b", "of ferrous", t, flags=re.I),
                flags=re.I,
            )
            for t in texts
        ]
    # Score common visibility paraphrases without changing the cited passage.
    if "visible unoccupied space" in query:
        texts = [
            re.sub(
                r"\bunoccupied\s+space\s+(?:that\s+)?you\s+can\s+see\b",
                "visible unoccupied space",
                text,
                flags=re.I,
            )
            for text in texts
        ]
    for (body, doc, start), terms in zip(rows, stems(texts), strict=True):
        # Keep explicit conditions separate even if both rules share a unit.
        prose = handbook_words(body) if doc == PHB else body
        if spacing and len(re.findall(rf"\b{spacing[1]}\b", prose, re.I)) < 2:
            continue
        if actor and not re.search(r"\b" + re.escape(actor[1]) + r"\b", prose, re.I):
            continue
        if condition and not re.search(
            rf"\b(?:a|the|any)?\s*{condition[1]}\s+creature\b", prose, re.I
        ):
            continue
        if ending and (
            re.search(r"\bRange:\s*\d", prose, re.I)
            or not re.search(r"\b(?:spell ends?|ends? the spell)\b", prose, re.I)
        ):
            continue
        shared = weights.keys() & set(terms)
        if len(shared) < 3:
            continue
        coverage = sum(weights[w] for w in sorted(shared)) / sum(weights.values())
        matches.append(
            (coverage, body, doc, start, len(shared), max(weights, key=weights.get) in shared)
        )
    return sorted(matches, key=lambda r: -r[0])


def phrases(text):
    from itertools import pairwise

    from keith_llm.retrieval import IGNORE

    return {
        (a, b)
        for a, b in pairwise(re.findall(r"[a-z]+", text.lower()))
        if min(len(a), len(b)) >= 3 and a not in IGNORE and b not in IGNORE
    }


def independent_phrases(query_phrases, body):
    """Overlapping pairs in one short expression count only once."""
    from itertools import combinations

    return any(set(a).isdisjoint(b) for a, b in combinations(query_phrases & phrases(body), 2))


def supports_request(question, body):
    """Require evidence for explicit exceptions and distinguish rolls from damage."""
    from keith_llm.retrieval import IGNORE

    # A choice between damage types must be supported by the same clause.
    choice = re.search(r"\bchoose (\w+) or (\w+) damage\b", question, re.I)
    if choice and not re.search(rf"\b{choice[1]},?\s+or\s+{choice[2]}\s+damage\b", body, re.I):
        return False
    damage = re.search(
        r"\b(acid|fire|cold|force|lightning|necrotic|poison|psychic|radiant|thunder) damage dice\b",
        question,
        re.I,
    )
    if damage and not re.search(rf"\b{damage[1]}\s+damage\b", body, re.I):
        return False
    order = re.search(r"\b(first|second|third) diagonal square\b", question, re.I)
    if order and not re.search(rf"\b{order[1]}\s+diagonal\s+square\b", body, re.I):
        return False
    if "upper end" in question.lower() and not re.search(r"\b\d+\s*to\s+\d+", body, re.I):
        return False
    # Explicit actions and timing distinguish nearby rules sharing a distance.
    for trigger, evidence in (
        (r"\bprevent\w* .*?taking reactions\b", r"\b(?:can't|cannot)\s+take\s+reactions\b"),
        (r"\bdash\b", r"\bdash\b"),
        (r"\bteleport\b", r"\bteleport(?:s|ed|ing)?\b"),
        (r"\bon the same turn\b", r"\bon\s+the\s+same\s+turn\b"),
    ):
        if re.search(trigger, question, re.I) and not re.search(evidence, body, re.I):
            return False
    active = re.search(r"\b([a-z-]+) stays alive and isn['’]t incapacitated\b", question, re.I)
    if active and not re.search(
        rf"\buntil\s+(?:the\s+)?{active[1]}\s+is\s+incapacitated\s+or\s+dies\b", body, re.I
    ):
        return False
    # A generic damage die cannot establish a named creature's HP formula.
    formula = re.search(
        r"\bhit point (?:dice expression|formula) for (?:an? |the )?([a-z -]+)\??$", question, re.I
    )
    if formula and not (
        re.search(rf"\b{formula[1]}\b", body, re.I)
        and re.search(r"\b(?:hit points|hp)\s+\d+\s*\(\d+d\d+", body, re.I)
    ):
        return False
    if re.search(r"\bhow far away\b.*\bfor me to\b", question, re.I) and re.search(
        r"\bwithin\s+\d+\s+feet\s+of (?:the|a|an)\b", body, re.I
    ):
        return False
    regen = re.search(
        r"\bhit points does (?:a|an|the) ([a-z-]+(?: [a-z-]+){0,2}) regain\b", question, re.I
    )
    if regen and not re.search(rf"\b(?:the |a |an ){regen[1]}\s+regains?\b", body, re.I):
        return False
    feature = re.search(r"\bimmune to (?:the )?([a-z-]+)['’]s ([a-z-]+)", question, re.I)
    if feature and not re.search(rf"\b{feature[1]}['’]s\s+{feature[2]}\b", body, re.I):
        return False
    # Both triggers are material when an immunity can start in two ways.
    alternate = re.search(r"\bor after (?:the )?([a-z-]+) ends\b", question, re.I)
    alternate = alternate or re.search(r"\bor the end of (?:the )?([a-z-]+)\b", question, re.I)
    if alternate and not re.search(
        rf"\b(?:{alternate[1]}\s+ends|end of (?:the )?{alternate[1]})\b", body, re.I
    ):
        return False
    # Bind a commodity's weight and material to the item before the price.
    trade = re.search(r"\b(\w+)-pound (bar|ingot) of ([a-z]+)\b", question, re.I)
    if trade:
        weight = NUMBER_WORDS.get(trade[1].lower(), trade[1])
        if not re.search(
            rf"\b{weight}-pound (?:{trade[3]} {trade[2]}|{trade[2]} of {trade[3]})"
            r"\s+(?:is )?worth\b",
            body,
            re.I,
        ):
            return False
    # A dimension of a named object cannot be inferred from its generic noun.
    subject = re.search(
        r"\bhow (?:deep|wide|tall|high) is (?:a |an |the )?"
        r"(?:(?:typical|average|standard) )?([a-z-]+) ([a-z-]+)\s*\??$",
        question,
        re.I,
    )
    if subject and not re.search(
        rf"\b{re.escape(subject[1])}\s+{re.escape(subject[2])}\b", body, re.I
    ):
        return False
    # A generic sense or vision rule cannot establish a specific creature's ability.
    subject = re.search(
        r"\b(?:a|an|the) ([a-z]+(?:-[a-z]+)*) (?:senses|detects|perceives|sees|hears)\b",
        question,
        re.I,
    )
    mover = re.search(
        r"\bdoes (?:the|a|an) ([a-z-]+) (?:move|travel|fly|teleport)\b", question, re.I
    )
    if mover and not re.search(r"\b" + re.escape(mover[1]) + r"\b", body, re.I):
        return False
    if subject and not re.search(r"\b" + re.escape(subject[1]) + r"\b", body, re.I):
        return False
    exception = re.search(r"\bunless\b([^,?.!]+)", question, re.I)
    if exception:
        terms = (
            set(re.findall(r"[a-z]{3,}", exception[1].lower()))
            - IGNORE
            - {"another", "other", "some", "ends", "end", "ended", "effect", "its", "they"}
        )
        if terms and terms.isdisjoint(re.findall(r"[a-z]+", body.lower())):
            return False
    if re.search(r"\b(?:die|dice)\b.*\broll\b", question, re.I) and not re.search(
        r"\broll(?:s|ed|ing)?\b[^.!?;]{0,60}\b\d+d\d+\b", body, re.I
    ):
        if re.search(r"\b\d+d\d+\s+roll\b", body, re.I) and re.search(
            r"\bdice did\b", question, re.I
        ):
            return True
        weapon = re.search(
            r"\b(slashing|piercing|bludgeoning) damage (?:die|dice)\b", question, re.I
        )
        if weapon and re.search(rf"\bdeals?\s+\d+d\d+\s+{weapon[1]}\s+damage\b", body, re.I):
            return True
        change = re.search(r"\broll to (reduce|increase|decrease)\b", question, re.I)
        factor = re.search(r"\broll before multiplying by (\d+)\b", question, re.I)
        if factor:
            return bool(re.search(rf"\b\d+d\d+\s*(?:×|x|times)\s*{factor[1]}\b", body, re.I))
        if not change or not re.search(
            rf"\b{change[1]}\b[^.;!?]{{1,80}}\bby \d+d\d+\b", body, re.I
        ):
            return False
    return True


def matches_unit(question, value):
    """Reject a literal value when the question specifies another dimension."""
    requested_unit = re.search(
        r"\b(?:maximum|minimum) number of (hours|minutes|rounds|days|miles)\b", question, re.I
    )
    if requested_unit:
        unit = requested_unit[1].lower()
        return value.lower().endswith((" " + unit, " " + unit[:-1]))
    if re.search(r"\bhow far\b.*\bin dice\b", question, re.I):
        return bool(re.fullmatch(r"\d+d\d+(?:\s*[+-]\s*\d+)?", value, re.I))
    if re.search(
        r"\b(?:how (?:far|close|near|deep|tall|high|wide)|"
        r"(?:what|which|additional|maximum|minimum) distance|how much movement)\b",
        question,
        re.I,
    ):
        return bool(re.search(r"\b(?:feet|miles?|yards?|met(?:er|re)s?)$", value, re.I))
    if re.search(r"\bhow many hit points\b", question, re.I):
        return bool(re.search(r"\bhit points?$", value, re.I))
    if re.search(r"\bhow (?:soon|often|recently)\b", question, re.I):
        return bool(re.search(r"\b(?:hours?|minutes?|seconds?|days?|rounds?|turns?)$", value, re.I))
    if re.search(r"\bcasting time\b", question, re.I):
        # Spell fields are handled by the structured reader. A spell description
        # can contain unrelated distances and durations.
        return bool(re.search(r"\b(?:actions?|minutes?|hours?|rounds?)$", value, re.I))
    return True


NUMBER_WORDS = {
    word: str(n)
    for n, word in enumerate("zero one two three four five six seven eight nine ten".split())
}


def number_terms(text):
    return {
        NUMBER_WORDS.get(w, w)
        for w in re.findall(r"\b\w+\b", text.lower())
        if w in NUMBER_WORDS or w.isdecimal()
    }


def linked_spans(body, question, spans):
    """Keep offsets in raw text. Never choose by position when labels are ambiguous."""
    q = question.lower()
    # Explicit comparisons can govern a sub-activity within a longer interval.
    if re.search(r"\b(?:at most|no more than)\b", q):
        return [
            m
            for m in spans
            if re.search(r"\b(?:no more than|at most|up to)\s*$", body[: m.start()], re.I)
        ]
    order = re.search(r"\b((?:first|second|third) diagonal square)\b", q)
    if order:
        label = r"\s+".join(order[1].split())
        return [
            m
            for m in spans
            if re.search(rf"\b{label}\s+(?:counts as|costs)\s+$", body[: m.start()], re.I)
        ]
    for trigger, suffix in (
        (r"\bhow deep\b", r"deep"),
        (r"\bhow tall\b", r"tall"),
        (r"\bhow wide\b", r"wide"),
        (r"\bhours\b.*\bper day\b", r"per\s+day"),
        (r"\bend of (?:the target's|its) next turn\b", r"\w+\s+damage\s+(?:at the|aithe)\s+end"),
    ):
        if re.search(trigger, q):
            return [m for m in spans if re.match(rf"\s+{suffix}\b", body[m.end() :], re.I)]
    return spans


def dice_spans(body, question, spans):
    """Match dice to damage types, counted nouns, or alternative uses in the rule."""
    rolls = [m for m in spans if re.match(r"\d+d\d+", m[0], re.I)]
    if len(rolls) < 2:
        return rolls
    damage = re.search(r"\b(\w+) damage (?:die|dice)\b", question, re.I)
    if damage:
        typed = [m for m in rolls if re.match(rf"\s+{damage[1]}\s+damage\b", body[m.end() :], re.I)]
        if typed:
            rolls = typed
    if len(rolls) < 2:
        return rolls
    # Look for a distinguishing noun in the phrase following each roll.
    # Shared units and phrases occurring more than once cannot break a tie.
    ignored = {
        "the",
        "for",
        "and",
        "from",
        "with",
        "that",
        "which",
        "then",
        "damage",
        "dice",
        "roll",
        "each",
        "are",
        "has",
        "can",
        "this",
        "how",
        "you",
        "its",
    }

    def terms(text):
        return set(re.findall(r"[a-z]{3,}", text.lower())) - ignored

    asked = terms(question)
    links = []
    for i, span in enumerate(rolls):
        end = rolls[i + 1].start() if i + 1 < len(rolls) else len(body)
        phrase = re.split(
            r"[,;.!?)]|\b(?:then|instead|rather)\b", body[span.end() : end], maxsplit=1
        )[0]
        links.append(terms(" ".join(phrase.split()[:9])) & asked)
    return [m for i, m in enumerate(rolls) if links[i] - set().union(*links[:i], *links[i + 1 :])]


def labeled_spans(body, question, spans):
    """Bind a value to its local label or recipient, retaining source positions."""
    label = re.search(
        r"\b((?:walking|flying|swimming|climbing) speed|(?:short|long) rest|"
        r"(?:normal|long) range)\b",
        question,
        re.I,
    )
    if label:
        name = r"\s+".join(label[1].split())
        return [
            m
            for m in spans
            if re.search(rf"\b{name}\s+(?:(?:of|is)\s+)?$", body[: m.start()], re.I)
        ]
    if re.search(r"\bshortest\b.*\bduration\b", question, re.I):
        return [m for m in spans if re.match(r"\s+or longer\b", body[m.end() :], re.I)]
    recipient = re.search(r"\bdamage dice apply to (?:the )?([a-z-]+)\b", question, re.I)
    if recipient and recipient[1].lower() not in {"each", "every", "all"}:
        return [
            m
            for m in spans
            if re.match(
                rf"\s+\w+\s+damage\s+to\s+(?:the\s+)?{recipient[1]}\b", body[m.end() :], re.I
            )
        ]
    if re.search(r"\bin (?:ordinary )?trade\b", question, re.I):
        return [m for m in spans if re.match(r"\s+in trade\b", body[m.end() :], re.I)]
    if re.search(r"\bbefore making the first attack\b", question, re.I):
        return [
            m
            for m in spans
            if re.search(r"\bmove\s+$", body[: m.start()], re.I)
            and re.match(r",\s*make an attack\b", body[m.end() :], re.I)
        ]
    # Disambiguate adjacent clauses only when a condition is explicit.
    condition = re.search(r"\bin (?:a |the )?(confined area|rain|fog)\b", question, re.I)
    if condition:
        return [
            m
            for m in spans
            if re.search(
                rf"\b{condition[1]}\b",
                re.split(r",\s+(?:and|or)\b", body[: m.start()], flags=re.I)[-1]
                + m[0]
                + re.split(r",\s+(?:and|or)\b", body[m.end() :], flags=re.I)[0],
                re.I,
            )
        ]
    return spans


def requested_spans(body, question):
    """Identify a unique requested output, keeping literal source offsets."""
    spans = list(VALUE.finditer(body))
    if len(spans) > 1 or re.search(r"\b(?:at most|no more than)\b", question, re.I):
        spans = linked_spans(body, question, spans)
    duration = re.search(r"\bduration measured in (rounds|minutes|hours|days)\b", question, re.I)
    if duration:
        spans = [m for m in spans if re.match(rf"\s+{duration[1]}\b", body[m.end() :], re.I)]
    if re.search(r"\bhow much movement\b", question, re.I):
        # Only exclude a speed explicitly supplied in the question.
        speed = re.search(r"\bspeed is (\d+ feet)\b", question, re.I)
        if speed:
            spans = [
                m
                for m in spans
                if not (
                    m[0].lower() == speed[1].lower()
                    and re.search(r"\bspeed is $", body[: m.start()], re.I)
                )
            ]
    unit = re.search(r"\bhow many (days|hours|minutes|rounds|miles|feet)\b", question, re.I)
    if unit and not re.search(r"\b(?:die|dice)\b", question, re.I):
        spans = [
            m for m in spans if m[0].lower().split()[-1].rstrip("s") == unit[1].lower().rstrip("s")
        ]
    if re.search(r"\bhow far\b.*\bin dice\b", question, re.I):
        spans = [
            m for m in spans if re.match(r"\s+(?:feet|miles?|yards?)\b", body[m.end() :], re.I)
        ]
    if re.search(r"\bradius of bright light\b", question, re.I):
        # Do not cite the additional dim-light distance even if numerically equal.
        spans = (
            list(re.finditer(r"\d+-foot(?=\s+radius)", body, re.I))
            if re.search(r"bright light in a \d+-foot radius", body, re.I)
            else [
                m
                for m in spans
                if re.search(r"bright light in a radius of $", body[: m.start()], re.I)
            ]
        )
    if len(spans) > 1 and re.search(r"\bhow (?:near|far|close)\b", question, re.I):
        spans = [m for m in spans if matches_unit(question, m[0])]
        movement = re.search(r"\bmove the ([a-z-]+)\b", question, re.I)
        if movement and len(spans) > 1:
            spans = [
                m
                for m in spans
                if re.search(
                    rf"\bmove\s+the\s+{movement[1]}\s+(?:up\s+to\s+)?$", body[: m.start()], re.I
                )
            ]
    if len(spans) > 1:
        if re.search(r"\bwhat distance\b", question, re.I):
            spans = [m for m in spans if matches_unit(question, m[0])]
        spans = labeled_spans(body, question, spans)
    if len(spans) > 1 and re.search(r"\b(?:die|dice)\b", question, re.I):
        spans = dice_spans(body, question, spans)
    return spans


def eligible(matches, question):
    numbers = number_terms(question)
    directions = set(re.findall(r"\b(?:north|south|east|west)\b", question.lower()))
    options = []
    query_phrases = phrases(question)
    multiplier = bool(re.search(r"\bmultiply\b", question, re.I))
    owner = re.search(r"\b([a-z-]{4,})['’]s\b", question, re.I)
    for coverage, body, doc, start, count, rare in matches:
        if coverage < 0.45:
            break
        named = (
            rare
            and count >= 6
            and coverage >= 0.55
            and owner
            and re.search(r"\b" + re.escape(owner[1]) + r"\b", body, re.I)
        )
        if (
            not named
            and coverage < 0.58
            and (count < 5 or not independent_phrases(query_phrases, body))
        ):
            continue
        prose = handbook_words(body) if doc == PHB else body
        price = re.search(r"\b(\w+) gold pieces? per ([a-z]+)\b", question, re.I)
        if price:
            amount = NUMBER_WORDS.get(price[1].lower(), price[1])
            if not re.search(rf"\b{amount} gp per {price[2]}\b", prose, re.I):
                continue
        if not supports_request(question, prose):
            continue
        spans = requested_spans(body, question)
        if len(spans) != 1 or len(body) > 260 or not matches_unit(question, spans[0][0]):
            continue
        if re.search(r"\bcasting time\b", question, re.I) and not re.search(
            r"\bcasting time:\s*$", body[: spans[0].start()], re.I
        ):
            continue
        if re.search(r"\b(?:dice|die)\b", question, re.I) and not re.search(
            r"\d+d\d+", spans[0][0], re.I
        ):
            continue
        if re.search(r"\bdamage\b", question, re.I) and not re.search(r"\bdamage\b", prose, re.I):
            continue
        if re.search(r"\brange of\b", question, re.I) and re.match(
            r"\s+(?:targets?|creatures?|objects?)\b", body[spans[0].end() :], re.I
        ):
            continue
        if multiplier and not re.search(r"(?:\bx|×|times)\s*$", body[: spans[0].start()], re.I):
            continue
        if re.search(r"\bhit points does .*? regain\b", question, re.I):
            # Repair only the singular HP prerequisite, never the amount returned.
            prose = re.sub(r"\bat least [lI] hit point\b", "at least 1 hit point", prose)
        if re.search(r"\bone hour\b", question, re.I):
            prose = re.sub(r"\beach hour\b", "one hour", prose, flags=re.I)
        if not numbers.issubset(number_terms(prose)) or not directions.issubset(
            re.findall(r"\w+", body.lower())
        ):
            continue
        if "per round" in question.lower() and not re.search(r"\brounds?\b", body, re.I):
            continue
        options.append((coverage, body, doc, start, spans[0], count, rare))
    return options


def rule_text(body):
    """Preserve conditions, negations, units and numbers across typographic variants."""
    return " ".join(body.casefold().replace("’", "'").replace("‑", "-").split())


# Restrict normalization to deterministic effects immediately preceding
# a quantity. Preserve modals such as may/must, conditions and negations.
_EFFECT = re.compile(
    r"\b(?:will (deal|inflict|take|gain|lose|cost|last|add)|"
    r"(deal|inflict|take|gain|lose|cost|last|add)s) (?=[1-9])"
)
_DEFINITION = re.compile(
    r"the (?P<topic>[a-z -]+?) (?:represents|means|is defined as) how [a-z ,'-]+; "
    r"(?=the (?P<next_topic>[a-z -]+?) (?:represents|means|is defined as) )"
)
_QUALIFIER = re.compile(
    r"\b(?:if|unless|only|except|when|while|before|after|until|without|instead|"
    r"not|never|no|cannot|must|may|can|each|per|otherwise|but|however)\b|n't"
)


def rule_key(body):
    """Compare simple clauses without discarding quantities or rule restrictions."""
    text = rule_text(body).removeprefix("• ")
    text = re.sub(r"\bitselffrom\b", "itself from", text)
    text = re.sub(r"\bofferrous\b", "of ferrous", text)
    text = re.sub(r"\bofthe\b", "of the", text)
    text = re.sub(r" \(see chapter \d+\)(?=\.$)", "", text)
    text = re.sub(
        r"\bwithin (\d+ feet) of (?:her|him)(?=, using a limited telepathy\.)",
        r"within \1 of it",
        text,
    )
    text = re.sub(r"(?<=\d)·(?=foot\b)", "-", text)
    text = re.sub(r"(?<=[a-z])(?:·|-\u00ad?‐+)(?=aligned\b)", "-", text)
    text = re.sub(r"(?<=\d)to (?=\d)", " to ", text)
    # A soft hyphen may accompany multiple nonbreaking hyphens in PDF text.
    text = re.sub(r"(?<=\d)-\u00ad?‐+(?=[a-z])", "-", text)
    # Singular pronouns following an unambiguous breathing trait refer to
    # the same creature. Keep the subject and every restriction intact.
    text = re.sub(
        r"^(the [a-z-]+ can breathe (?:air|water)(?: and (?:air|water))?, but )"
        r"(?:she|he) (?=needs to )",
        r"\1it ",
        text,
    )
    prefix = _DEFINITION.match(text)
    if prefix and prefix["topic"] != prefix["next_topic"] and not _QUALIFIER.search(prefix[0]):
        # A preceding, unrelated glossary definition can share a sentence.
        text = text[prefix.end() :]
    return _EFFECT.sub(lambda m: (m[1] or m[2]) + " ", text)


def same_rules(passages):
    """Compare full rules. Only the selected OCR copy can omit word boundaries."""
    clean = {rule_key(body) for doc, body in passages if doc != PHB}
    if not clean:
        return len({rule_key(body) for _, body in passages}) == 1
    if len(clean) != 1:
        return False
    reference = clean.pop()
    prefixes = {
        "a",
        "an",
        "any",
        "as",
        "by",
        "for",
        "if",
        "in",
        "is",
        "it",
        "of",
        "on",
        "the",
        "to",
        "you",
    }
    words = reference.split()
    for doc, body in passages:
        if doc != PHB:
            continue
        observed = rule_key(handbook_words(body)).split()
        i = 0
        for token in observed:
            # Only join a run of short function words with the following
            # token. Never drop or substitute a character, quantity or unit.
            if i >= len(words):
                return False
            combined = words[i]
            while combined != token:
                if (
                    not token.startswith(combined)
                    or words[i] not in prefixes
                    or i + 1 >= len(words)
                ):
                    return False
                i += 1
                combined += words[i]
            i += 1
        if i != len(words):
            return False
    return True


def consensus(db, system, question, books, top, *, scope=None):
    import hashlib

    if len(books) > 6:
        return None
    floor = top - 0.02
    matches = candidates(db, system, question, scope, minimum=floor)
    if matches is None:
        return None
    rows = qualified_matches([row for row in matches if row[0] >= floor], question, system)
    # Joined handbook words can lower coverage despite identical rule text.
    # Include its own competitive matches as well. Every one must still pass
    # eligibility, full rule comparison, and the single-book offset check.
    if scope and PHB in books and rows and not any(r[2] == PHB for r in rows):
        local = candidates(db, system, question, PHB)
        if not local:
            return None
        cutoff = local[0][0] - 0.02
        complete = candidates(db, system, question, PHB, minimum=cutoff)
        if complete is None:
            return None
        rows.extend(qualified_matches([r for r in complete if r[0] >= cutoff], question, system))
    # Include every competitive passage, even another passage in the same book.
    options = eligible(rows, question)
    if not options or len(options) != len(rows) or {r[2] for r in options} != set(books):
        return None
    if len({r[4][0] for r in options}) != 1 or not same_rules([(r[2], r[1]) for r in options]):
        return None
    citations = []
    for doc in books:
        # Apply the same confidence checks as an explicit book selection.
        hit = quantity(db, system, question, doc)
        if hit.get("id") != doc:
            return None
        matched = next(
            (
                r
                for r in options
                if r[2] == doc and r[3] + r[4].start() == hit["offset"] and r[4][0] == hit["answer"]
            ),
            None,
        )
        if matched is None:
            return None
        body, start = matched[1], matched[3]
        citations.append(
            dict(
                id=doc,
                title=books[doc],
                offset=hit["offset"],
                text=hit["answer"],
                start=start,
                length=len(body),
                sha256=hashlib.sha256(body.encode()).hexdigest(),
            )
        )
    first = citations[0]
    return dict(
        answer=first["text"],
        id=first["id"],
        offset=first["offset"],
        system=system,
        citations=citations,
    )


def spell_range(db, question, hit):
    """Promote only an exact named spell header with an unambiguous range."""
    name = re.fullmatch(
        r"(?:what is (?:the )?)?range of ([a-z]+(?: [a-z]+){0,6})\??", question.strip(), re.I
    )
    if not name or hit.get("id") != PHB:
        return hit
    subject = name[1].lower()
    pattern = re.compile(
        re.escape(subject.upper()) + r"\s+(?:\d(?:st|nd|rd|th)-[Ll]eve[lI] \w+|\w+ cantrip)"
        r"\s+Casting Time: [^:]{1,70}?\s+Range: (\d+ feet)\s+Components:"
    )
    rows = db.execute(
        "SELECT body,offset FROM passages WHERE passages MATCH ? AND doc=? LIMIT 101",
        (f'body:"{subject}"', PHB),
    ).fetchall()
    if len(rows) > 100:
        return hit
    spans = [(m[1], start + m.start(1)) for text, start in rows if (m := pattern.match(text))]
    if spans != [(hit["answer"], hit["offset"])]:
        return hit
    return dict(
        hit,
        field="range",
        subject=subject,
        citations=[dict(text=hit["answer"], offset=hit["offset"])],
    )


def contextual_match(matches, question):
    """Require corroboration for weak matches in a single selected source."""
    from contextlib import closing

    from keith_llm.retrieval import connect, search

    if not matches or matches[0][0] < 0.38 or matches[0][4] < 4:
        return None
    score, body, doc, start, count, rare = matches[0]
    close = [m for m in matches if m[0] >= score - 0.02]
    if any(m[1] != body and m[0] == score for m in close):
        return None
    # Still apply all non-ranking filters, including units, exceptions and numbers.
    if not eligible([(1.0, body, doc, start, count, rare)], question):
        return None
    span = requested_spans(body, question)[0]
    if (
        score >= 0.5
        and rare
        and len(close) >= 2
        and all(m[1] == body for m in close)
        and re.search(r"\bhow long\b", question, re.I)
        and re.search(r"\b(?:hours?|days?|minutes?|seconds?|rounds?)\b", span[0], re.I)
        and phrases(question) & phrases(body)
    ):
        return start
    # Require a nearby heading or preceding sentence to supply a missing
    # query phrase. Look up the exact original sentence by document and offset.
    qwords, bwords = stems([question, body])
    pairs = {
        (a, b)
        for a, b in zip(qwords, qwords[1:], strict=False)
        if min(len(a), len(b)) >= 4 and (a in bwords) != (b in bwords)
    }
    if not pairs:
        return None
    with closing(connect()) as passages:
        for hit in search(passages, "dnd5e", question, doc, limit=20, relaxed=True):
            pos = start - hit["start"]
            if pos <= 0 or not hit["text"].startswith(body, pos):
                continue
            previous = hit["text"][:pos].rstrip().rsplit(". ", 1)[-1][-230:]
            words = stems([previous])[0]
            if pairs.intersection(zip(words, words[1:], strict=False)):
                return hit["start"] + hit["text"][:pos].rfind(previous)
    return None


def preceding_text(db, system, doc, body, start, *, window=240):
    """Locate the same sentence in overlapping original chunks, with its context."""
    words = re.findall(r"[a-zA-Z0-9]+", body)
    if not words:
        return ""
    term = " ".join(words[:10])
    rows = db.execute(
        "SELECT body, offset FROM passages WHERE passages MATCH ? AND system=? AND doc=? "
        "AND offset<=? AND offset+length(body)>=? ORDER BY offset",
        (f'body:"{term}"', system, doc, start, start + len(body)),
    )
    for text, offset in rows:
        pos = start - offset
        if text.startswith(body, pos):
            return text[max(0, pos - window) : pos].rstrip()
    return ""


def qualified_matches(matches, question, system):
    """An explicit feature or condition must be in the sentence or adjacent text."""
    from contextlib import closing

    from keith_llm.retrieval import connect

    heading = re.search(r"\b(?:with|using) ([A-Z][a-z]+(?: [A-Z][a-z]+){1,3})\??$", question)
    if not heading:
        heading = re.search(
            r"\b(?:with|using) ([a-z-]+ (?:sight|vision|sense))\??$", question, re.I
        )
    clause = re.search(r"\bwhile the ([a-z]+ [a-z]+) you\??$", question, re.I)
    # Look up the result of a specified damage threshold, not base HP.
    threshold = re.search(r"\btakes (\d+) damage that would (?:drop|reduce)\b", question, re.I)
    if threshold:
        matches = [
            m for m in matches if re.search(rf"\btakes\s+{threshold[1]}\s+damage\b", m[1], re.I)
        ]
    breath = re.fullmatch(
        r"how long can (?:a|an|the) (giant )?([a-z-]+) hold its breath(?: out of water)?\??",
        question,
        re.I,
    )
    if breath and system == "dnd5e" and matches:
        # An OCR period can separate GIANT from the creature name.
        with closing(connect()) as db:
            matches = [
                m
                for m in matches
                if bool(breath[1])
                == bool(
                    re.search(
                        rf"\bGIANT\.?\s+{breath[2]}\s+(?:Large|Huge|Gargantuan)\s+[^.]*Armor Class",
                        preceding_text(db, system, m[2], m[1], m[3], window=600),
                        re.I,
                    )
                )
            ]
    if not matches or not (heading or clause):
        return matches
    key = (heading or clause)[1].casefold()
    verified = []
    with closing(connect()) as db:
        for score, body, doc, start, count, rare in matches:
            if score < 0.45:
                break
            before = preceding_text(db, system, doc, body, start)
            if doc == PHB:
                before = before.replace("{j", "g")
            previous = re.split(r"(?<=[.!?])\s+", before)[-1]
            context = (previous + " " + body).casefold()
            if not re.search(r"\b" + re.escape(key) + r"\b", context):
                continue
            if heading and key not in body.casefold() and previous.casefold().rstrip(".:") != key:
                continue
            # Count only feature words supplied by the verified heading.
            if heading and key not in body.casefold():
                count += len(set(key.split()) - set(re.findall(r"[a-z]+", body.lower())))
            verified.append((score, body, doc, start, count, rare))
    return verified


def equipment_field(db, question, doc):
    """Extract named table cells from selected books, preserving original offsets."""
    from keith_llm.monster_stats import SRD

    if doc not in (PHB, SRD):
        return None
    price = re.fullmatch(
        r"what is the (?:price|cost) of (?:an? |the )?([a-z][a-z'’ -]{1,50}?)"
        r"(?: in gold pieces| in the [a-z'’ -]+ table)?\??",
        question.strip(),
        re.I,
    )
    if not price:
        price = re.fullmatch(
            r"how much does (?:an? |the )?([a-z -]{1,50}) cost\??", question.strip(), re.I
        )
    container = re.fullmatch(
        r"how much does (?:one|a|an) (vial|flask|bottle|bag) of ([a-z][a-z -]{1,36}) cost\??",
        question.strip(),
        re.I,
    )
    damage = re.fullmatch(
        r"what (?:is the )?(bludgeoning|slashing|piercing) damage (?:die for |does )"
        r"(?:an? |the )?([a-z][a-z -]{1,36}?)(?: deal)?\??",
        question.strip(),
        re.I,
    )
    if price and not container:
        container = re.fullmatch(r"(vial|flask|bottle|bag) of (.+)", price[1], re.I)
    if not damage:
        damage = re.fullmatch(
            r"what (bludgeoning|slashing|piercing) damage die does (?:an?|the) ([a-z -]+) use\??",
            question.strip(),
            re.I,
        )
    possessive = re.fullmatch(
        r"which die do i roll for (?:an?|the) ([a-z -]+)['’]s "
        r"(bludgeoning|slashing|piercing) damage\??",
        question.strip(),
        re.I,
    )
    if not possessive:
        possessive = re.fullmatch(
            r"what is the damage die for (?:an?|the) ([a-z -]+)['’]s "
            r"(bludgeoning|slashing|piercing) (?:attack|damage)\??",
            question.strip(),
            re.I,
        )
    if not possessive:
        possessive = re.fullmatch(
            r"which die determines (?:an?|the) ([a-z -]+)['’]s "
            r"(bludgeoning|slashing|piercing) damage\??",
            question.strip(),
            re.I,
        )
    length = re.fullmatch(
        r"what length of ([a-z -]+) does the equipment table list for (\d+) gp\??",
        question.strip(),
        re.I,
    )
    if possessive:
        damage = (None, possessive[2], possessive[1])
    if not price and not damage and not container and not length:
        return None
    subject = (
        (length[1] if length else container[2] if container else price[1] if price else damage[2])
        .strip()
        .casefold()
        .replace("’", "'")
    )
    if not re.fullmatch(r"[a-z]+(?:[' -][a-z]+)*", subject):
        return None
    # Some tables put the head noun first, e.g. "Sword, short".
    names = [subject]
    parts = subject.split()
    if len(parts) == 2:
        names.append(f"{parts[1]}, {parts[0]}")
    pattern_query = " OR ".join(f'body:"{name}"' for name in names)
    rows = db.execute(
        "SELECT body,offset FROM passages WHERE passages MATCH ? AND doc=? AND system=? LIMIT 101",
        (pattern_query, doc, "dnd5e"),
    ).fetchall()
    if len(rows) > 100:
        return None
    # Require a full item name at a line boundary or after a previous table cell.
    name = "(?:" + "|".join(re.escape(n).replace("'", "['’]") for n in names) + ")"
    if container:
        name += r" \(" + container[1] + r"\)"
        price = container
    if length:
        cell = rf"\((\d+ feet)\) {length[2]} *gp"
    else:
        cell = r"(\d+ [gsc]p)" if price else r"\d+ *[gsc]p (\d+d\d+) " + re.escape(damage[1])
    pattern = re.compile(
        r"(?:^|(?<=\dgp )|(?<=\) )|(?<=Finesse, light )|(?<=, loading )|(?<=Reach, special )"
        r"|(?<=Heavy, two-handed ))"
        + name
        + r" "
        + cell
        + r"(?= \d+[dl][\dOl]+ *(?:piercing|slashing|bludgeoning)\b| —|"
        r" \d+(?: ?lb|1b|Ib)\.| (?-i:[A-Z])[a-z]+(?:,? [a-z]+){0,3} "
        r"(?:\([^)]{1,30}\) )?\d+ ?[gsc]p\b)",
        re.I | re.M,
    )
    spans = []
    table = re.search(r" in the ([a-z'’ -]+) table\??$", question, re.I)
    for body, start in rows:
        for match in pattern.finditer(body):
            if table and table[1].casefold() not in body[: match.start()].casefold():
                continue
            if price and "in gold pieces" in question.casefold() and not match[1].endswith(" gp"):
                continue
            spans.append((match[1], start + match.start(1)))
    if len(spans) != 1:
        return None
    value, offset = spans[0]
    return dict(
        id=doc,
        system="dnd5e",
        answer=value,
        offset=offset,
        subject=subject,
        field="length" if length else "cost" if price else "damage_dice",
        citations=[dict(text=value, offset=offset)],
    )


def contextual_cost(db, system, question, doc):
    """Check per-unit currency statements against the immediately preceding explanation."""
    from keith_llm.retrieval import search

    hits = search(db, system, question, doc, limit=20, relaxed=True)
    found = {}
    for hit in hits:
        text = hit["text"]
        for m in re.finditer(r"[^.!?]*\b\d+ gp\b[^.!?]*[.!?]", text, re.I):
            body = m[0].strip()
            prev = re.split(r"(?<=[.!?])\s+", text[: m.start()].rstrip())[-1]
            prose = handbook_words(body) if doc == PHB else body
            if not re.search(r"\b(?:per|for each)\b", prose, re.I):
                continue
            spans = list(VALUE.finditer(body))
            if len(spans) != 1 or not spans[0][0].lower().endswith(" gp"):
                continue
            query, context = stems([question, prev + " " + prose])
            required = set(query) - {
                "what",
                "is",
                "the",
                "gold",
                "cost",
                "per",
                "when",
                "a",
                "in",
                "you",
                "your",
            }
            if (
                len(required) < 4
                or not required.issubset(context)
                or not supports_request(question, prose)
            ):
                continue
            start = hit["start"] + m.start() + len(m[0]) - len(m[0].lstrip())
            offset = start + spans[0].start()
            found[offset] = dict(
                answer=spans[0][0],
                id=doc,
                offset=offset,
                system=system,
                context_start=hit["start"] + text[: m.start()].rfind(prev),
            )
    return next(iter(found.values())) if len(found) == 1 else None


def quantity(db, system, question, source=None, *, ask_source=False):
    from contextlib import closing

    from keith_llm.retrieval import UNKNOWN, connect, ranked_sentence

    if source and system == "dnd5e" and re.search(r"\bgold cost per\b", question, re.I):
        with closing(connect()) as passages:
            return contextual_cost(passages, system, question, source) or dict(answer=UNKNOWN)
    matches = qualified_matches(candidates(db, system, question, source), question, system)
    options = eligible(matches, question)
    if not options and system == "dnd5e" and isinstance(source, str):
        context = contextual_match(matches, question)
        if context is not None:
            _, body, doc, start, *_ = matches[0]
            span = requested_spans(body, question)[0]
            return dict(
                answer=span[0],
                id=doc,
                offset=start + span.start(),
                system=system,
                context_start=context,
            )
    if options:
        top = options[0][0]
        if ask_source and source is None:
            from keith_llm.source_choice import clarify, title

            if len({r[2] for r in options if r[0] == top}) > 1:
                books = {}
                for score, _, doc, *_ in options:
                    if score < top - 0.02:
                        break
                    if doc not in books:
                        path = db.execute(
                            "SELECT source FROM docs WHERE system=? AND id=?", (system, doc)
                        ).fetchone()
                        if not path:
                            return dict(answer=UNKNOWN)
                        books[doc] = title(path[0])
                return consensus(db, system, question, books, top) or clarify(
                    system, list(books.items())
                )
        if len({row[4][0].lower() for row in options if row[0] == top}) > 1:
            return dict(answer=UNKNOWN)
        with closing(connect()) as passages:
            support = ranked_sentence(passages, system, question, source)
        for coverage, body, doc, start, span, _, _ in options:
            if coverage < options[0][0]:
                break
            if (
                len(body) <= 1.5 * len(options[0][1])
                and support
                and doc == support[0]["id"]
                and start == support[0]["start"]
            ):
                return dict(answer=span[0], id=doc, offset=start + span.start(), system=system)
        coverage, body, doc, start, span, count, rare = options[0]
        spacing = re.search(r"\bbetween (?:a|an) ([a-z-]+) and another \1\b", question, re.I)
        bounded_spacing = (
            len(options) == 1
            and coverage >= 0.6
            and count >= 4
            and spacing
            and re.search(r"\bwithin\s*$", body[: span.start()], re.I)
        )
        unique_interval = (
            len(options) == 1
            and count >= 5
            and coverage >= 0.65
            and re.search(r"\bhow often\b", question, re.I)
            and re.search(r"\bevery\s*$", body[: span.start()], re.I)
        )
        diameter = (
            coverage >= 0.6
            and rare
            and count >= 3
            and re.search(r"\bmaximum diameter\b", question, re.I)
            and re.search(r"\bno larger than\s+$", body[: span.start()], re.I)
            and re.match(r"\s+in diameter\b", body[span.end() :], re.I)
            and all(rule_text(o[1]) == rule_text(body) for o in options)
        )
        unique_time = (
            len(options) == 1
            and coverage >= 0.65
            and re.search(r"\bhow long\b", question, re.I)
            and re.search(r"\b(?:hours?|days?|minutes?|seconds?|rounds?)\b", span[0], re.I)
        )
        explicit_end = (
            len(options) == 1
            and count >= 5
            and coverage >= 0.65
            and re.search(r"\bend the spell\b", question, re.I)
            and re.search(r"\bif\s*you\b", body, re.I)
        )
        monetary = (
            len(options) == 1
            and coverage >= 0.7
            and rare
            and re.search(r"\bvalue of\b", question, re.I)
            and re.search(r"\bworth\s*$", body[: span.start()], re.I)
            and re.fullmatch(r"\d+ (?:gp|credits)", span[0], re.I)
        )
        scoring_body = handbook_words(body) if doc == PHB else body
        strong_phrases = count >= 5 and independent_phrases(phrases(question), scoring_body)
        if (
            unique_time
            or diameter
            or bounded_spacing
            or unique_interval
            or explicit_end
            or monetary
            or strong_phrases
            or coverage >= 0.9
            or (rare and (count >= 4 or coverage >= 0.8))
        ):
            return dict(answer=span[0], id=doc, offset=start + span.start(), system=system)
    return dict(answer=UNKNOWN)


if __name__ == "__main__":
    build(path=INDEX, splitter=sentences, stem=True)
