"""Local Keith assistant with scoped evidence lookup and a general chat backend."""

import argparse
import json
import re
import urllib.request
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from keith_llm.artifacts import fingerprint
from keith_llm.constants import SYSTEMS
from keith_llm.facts import lookup
from keith_llm.retrieval import UNKNOWN, cited_answer, connect, ranked_sentence, search
from keith_llm.short_answers import extract, percentile
from keith_llm.source_choice import CAMPAIGN_PROMPT, PROMPT, campaign_books, clarify, resolve

PREFIX = (
    "Follow the requested output format exactly. Give only the shortest complete "
    "answer. Omit explanations, introductions, Markdown and extra punctuation. "
    "Preserve required citations and exact fallback wording.\n\n"
)
MODEL = "mistral:latest"
DIGEST = "6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf"
URL = "http://127.0.0.1:11434/api/"
CREATIVE = re.compile(
    r"\b(?:invent|compose|imagine|brainstorm|paraphrase|rewrite|describe an original|"
    r"set (?:a|an|the) (?:quest|adventure|story|scene)|"
    r"create|design(?!\s+table\b)|outline|pitch|write (?:a|an|me|two|three)|tell me a story)\b",
    re.I,
)
QUANTITY = re.compile(
    r"\b(?:how (?:much|many|long|soon|often|recently|far|close|near|high|fast|wide)|dice|die|range|"
    r"damage|distance|time|diameter|visibility|upper end|maximum number of hours|"
    r"duration|speed|amount|cost|price|worth|value of|height|length|reward|radius|limit|onset)\b",
    re.I,
)
FACT = re.compile(
    r"\b(?:bestiary|stat block|monster manual|rules as written|hit dice|spell slots|"
    r"saving throw|rulebook)\b",
    re.I,
)
EDITION = re.compile(r"\b(?:dnd5e|5e|fifth[ -]edition|d&d 5e)\b", re.I)


def route(question, system=None):
    if system is not None and system not in SYSTEMS:
        raise ValueError("Unknown game system")
    if EDITION.search(question):
        if system and system != "dnd5e":
            raise ValueError("Conflicting game systems")
        system = "dnd5e"
    if extract(question):
        return "extract", system
    if percentile(question):
        return "percentile", system
    if (
        system
        and QUANTITY.search(question)
        and re.search(r"\b(?:what|which|how)\b.*\bmultiply\b", question, re.I)
        and not re.search(r"\d", question)
    ):
        return "lookup", system
    if CREATIVE.search(question):
        return "creative", system
    if re.search(
        r"\b(?:calculate|subtract|multiply|alphabetize|decode|remaining HP)\b", question, re.I
    ):
        return "general", system
    if len(re.findall(r"\b\d+\b", question)) >= 2 and re.search(
        r"\b(?:east|west|north|south|total|difference|left over|remain)\b", question, re.I
    ):
        return "general", system
    if system or FACT.search(question):
        return ("lookup" if system else "clarify"), system
    return "general", None


def creative_prompt(question, budget):
    if budget <= 128 and re.search(
        r"\b(?:adventure|scene|quest|encounter|story)\b", question, re.I
    ):
        return (
            "Write one complete brief paragraph. Start with the action and finish the "
            "requested events in sequence within 35 words. Omit titles and lists. " + question
        )
    return question


def general(q, history, budget, creative):
    with urllib.request.urlopen(URL + "tags", timeout=10) as f:
        if not any(m["name"] == MODEL and m["digest"] == DIGEST for m in json.load(f)["models"]):
            raise RuntimeError("Unexpected local model")
    messages = []
    for u, a in history:
        messages.extend([dict(role="user", content=u), dict(role="assistant", content=a)])
    messages.append(dict(role="user", content=q if creative else PREFIX + q))
    body = dict(
        model=MODEL,
        messages=messages,
        stream=False,
        options=dict(
            num_ctx=4096,
            num_predict=budget,
            temperature=0,
            top_p=0.95,
            repeat_penalty=1.1,
            seed=1337,
        ),
    )
    with urllib.request.urlopen(URL + "chat", json.dumps(body).encode(), timeout=150) as f:
        return json.load(f)["message"]["content"].strip()


class Keith:
    def __init__(self, backend=general, *, sentence_search=False):
        self.sentence_search = sentence_search
        self.backend = backend
        self.reader = None

    def _campaign(self, question, system, budget, selected):
        # Check sources independently so book order cannot hide a conflicting answer.
        hits = {}
        for doc in selected:
            hit = self.ask(question, system, budget=budget, source=doc)
            if hit.get("id") == doc:
                hits[doc] = hit
        if not hits:
            return dict(route="lookup", answer=UNKNOWN)
        if len(hits) == 1:
            return next(iter(hits.values()))
        books = {doc: selected[doc] for doc in hits}
        first = next(iter(hits.values()))
        if first.get("field") in {
            "speed",
            "hp",
            "ac",
            "dice",
            "range",
            "cost",
            "damage_dice",
            "length",
        } and all(
            (h.get("subject"), h.get("field"), h["answer"])
            == (first["subject"], first["field"], first["answer"])
            for h in hits.values()
        ):
            citations = [
                dict(c, id=doc, title=selected[doc])
                for doc, h in hits.items()
                for c in h["citations"]
            ]
            return dict(first, citations=citations)
        if (
            self.sentence_search
            and not any("field" in h for h in hits.values())
            and len({h["answer"] for h in hits.values()}) == 1
            and (QUANTITY.search(question) or re.search(r"\bhow (?:deep|tall)\b", question, re.I))
        ):
            from keith_llm.quantities import (
                INDEX,
                candidates,
                consensus,
                eligible,
                qualified_matches,
            )

            with closing(connect(INDEX)) as db:
                options = eligible(
                    qualified_matches(candidates(db, system, question, selected), question, system),
                    question,
                )
                if options:
                    agreed = consensus(db, system, question, books, options[0][0], scope=selected)
                    if agreed:
                        return dict(route="lookup", **agreed)
        return clarify(system, list(books.items()), campaign=True)

    def ask(self, question, system=None, history=(), budget=128, source=None, books=None):
        if not isinstance(question, str) or not question.strip() or len(question) > 3000:
            raise ValueError("Provide a question of at most 3000 characters")
        if (
            not isinstance(history, (tuple, list))
            or len(history) > 6
            or any(
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or not all(isinstance(t, str) for t in pair)
                for pair in history
            )
        ):
            raise ValueError("Expected up to six user and assistant pairs")
        if sum(len(t) for pair in history for t in pair) > 4000:
            raise ValueError("History too long")
        if type(budget) is not int or not 1 <= budget <= 512:
            raise ValueError("Invalid response limit")
        if history and history[-1][1].startswith((PROMPT, CAMPAIGN_PROMPT)) and source is None:
            original, previous = history[-1]
            campaign = previous.startswith(CAMPAIGN_PROMPT)
            if campaign != (books is not None):
                raise ValueError("Repeat the same scope for a source choice")
            prefix = CAMPAIGN_PROMPT if campaign else PROMPT
            scope = previous[len(prefix) :].partition("?")[0]
            if system is not None and system != scope:
                raise ValueError("Conflicting scope")
            # Recompute the choices instead of trusting client-supplied history.
            if route(original, scope)[0] != "lookup":
                raise ValueError("Expected lookup history")
            pending = self.ask(original, scope, budget=budget, books=books)
            if pending["answer"] != previous or not pending.get("choices"):
                return dict(route="lookup", answer=UNKNOWN)
            reply = question.strip().casefold()
            for i, book in enumerate(pending["choices"], 1):
                if reply in (str(i), book["id"], book["title"].casefold()):
                    if (
                        reply == book["title"].casefold()
                        and sum(b["title"].casefold() == reply for b in pending["choices"]) > 1
                    ):
                        return dict(route="lookup", answer=UNKNOWN)
                    return self.ask(original, scope, budget=budget, source=book["id"], books=books)
            return dict(route="lookup", answer=UNKNOWN)
        mode, system = route(question, system)
        if books is not None:
            if mode != "lookup":
                raise ValueError("Books require a scoped lookup")
            with closing(connect()) as db:
                selected = campaign_books(db, system, books)
            if not selected:
                return dict(route=mode, answer=UNKNOWN)
            if source is None:
                return self._campaign(question, system, budget, selected)
            if not isinstance(source, str) or not source.strip() or len(source) > 512:
                raise ValueError("Invalid source")
            key = source.strip().casefold()
            matches = [doc for doc, name in selected.items() if key in (doc, name.casefold())]
            if len(matches) != 1:
                return dict(route=mode, answer=UNKNOWN)
            source = matches[0]
        elif source is not None:
            if mode != "lookup":
                raise ValueError("Source requires a scoped lookup")
            with closing(connect()) as db:
                source = resolve(db, system, source)
            if isinstance(source, dict):
                return {"route": mode, **source}
        if mode == "extract":
            return dict(route=mode, **extract(question))
        if mode == "percentile":
            return dict(route=mode, **percentile(question))
        if mode == "clarify":
            return dict(route=mode, answer="Which game system and edition should I use?")
        if mode == "creative":
            question = creative_prompt(question, budget)
        if mode != "lookup":
            return dict(
                route=mode, answer=self.backend(question, history, budget, mode == "creative")
            )
        # A duration with an HP condition is not a request for a monster's HP.
        # Likewise an attack modified by creature size needs the contextual rule.
        contextual = self.sentence_search and re.search(
            r"\b(?:how long|encounter example|burrowing speed|how (?:often|recently)|"
            r"(?:walking|flying) speed in .*? form|extra attack example|"
            r"damage (?:die|dice) does .*? roll|hit points? .*?instead)\b",
            question,
            re.I,
        )
        if system == "dnd5e" and not contextual:
            from keith_llm.monster_stats import lookup_stat

            stat = lookup_stat(question, source)
            if stat is not None:
                return dict(route=mode, **stat)
            if (
                source
                and self.sentence_search
                and re.search(r"\b(?:cost|price|damage|length)\b", question, re.I)
            ):
                from keith_llm.quantities import INDEX, equipment_field

                with closing(connect(INDEX)) as db:
                    item = equipment_field(db, question, source)
                if item:
                    return dict(route=mode, **item)
            fact = lookup(question)
            if fact is not None and (source is None or fact.get("id") == source):
                return dict(route=mode, **fact)
            if source and fact and fact.get("field") in {"hp", "ac", "speed"}:
                # A generic dice hit cannot establish a named creature's stat.
                return dict(route=mode, answer=UNKNOWN)
        if self.sentence_search and (
            QUANTITY.search(question) or re.search(r"\bhow (?:deep|tall)\b", question, re.I)
        ):
            from keith_llm.quantities import INDEX, quantity, spell_range

            with closing(connect(INDEX)) as db:
                hit = quantity(db, system, question, source, ask_source=True)
                if source and system == "dnd5e":
                    hit = spell_range(db, question, hit)
                return {"route": mode, **hit}
        if self.reader is None:
            from keith_llm.cli import _inference
            from keith_llm.sft.balanced import TOKENIZER

            ckpt = Path("checkpoints/correction3/evidence/best.pt")
            if (
                fingerprint(ckpt)
                != "239438a5702543e15533b36972d38250ac01f8689e5f32db3263b72fd799945a"
            ):
                raise RuntimeError("Unexpected reader")
            self.reader = _inference(
                argparse.Namespace(
                    ckpt=ckpt, tokenizer=TOKENIZER, device="cuda", allow_unverified=False
                )
            )[:2]
        from keith_llm.sft.chat import chat_once

        db = connect()
        try:
            hits = (
                ranked_sentence(db, system, question, source)
                if QUANTITY.search(question)
                else search(db, system, question, source)
            )
        finally:
            db.close()
        got = cited_answer(
            hits,
            question,
            lambda prompt: chat_once(
                *self.reader, prompt, max_new_tokens=min(budget, 32), temperature=0
            ),
        )
        if "id" in got and QUANTITY.search(question):
            from keith_llm.sft.excerpts import VALUE

            hit = hits[0]
            start = got["offset"] - hit["start"]
            spans = [m for m in VALUE.finditer(hit["text"]) if m.start() <= start < m.end()]
            if len(spans) != 1 or start + len(got["answer"]) > spans[0].end():
                return dict(route=mode, answer=UNKNOWN)
            got.update(answer=spans[0][0], offset=hit["start"] + spans[0].start())
        got.pop("source", None)
        return dict(route=mode, **got)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/chat":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json" or self.headers.get("Origin"):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                raise ValueError
            data = json.loads(self.rfile.read(length))
            if (
                not isinstance(data, dict)
                or "question" not in data
                or ("books" in data and not isinstance(data["books"], list))
                or set(data) - {"question", "system", "history", "budget", "source", "books"}
            ):
                raise ValueError
            result = self.server.assistant.ask(**data)
            status = 200
        except (ValueError, TypeError):
            result, status = dict(error="Invalid chat request or conflicting game system"), 400
        except Exception:
            result, status = dict(error="Local model or index unavailable"), 503
        body = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 8765), Handler) as server:
        server.assistant = Keith()
        server.serve_forever()
