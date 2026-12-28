"""Local campaign API smoke tests, scored separately from factual qualification."""

import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

from keith_llm.hybrid import Handler, Keith
from keith_llm.retrieval import UNKNOWN

# Explicit fixture for the two structured sources, never a server default.
MM = "ec96971858b87353aee85eb27ad57a785e0b82a4"
SRD = "2600f7ff2dfd3c80efd43b0e3e1ca831787cd1bb"
BOOKS = [MM, "SRD_CC_v5.1"]
CASES = [
    ("What is the range of fireball?", "150 feet", SRD),
    ("How much does a longsword cost?", "15 gp", SRD),
    ("What is the speed of a goblin?", "walk 30 ft.", MM),
    ("What damage does a longsword deal?", "1d8 slashing", SRD),
    ("What is the range of magic missile?", "120 feet", SRD),
]


def run(server):
    results = []

    def check(q, books, answer=UNKNOWN, doc=None, *, source=None, status=200):
        data = dict(system="dnd5e", question=q, books=books)
        if source is not None:
            data["source"] = source
        req = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/chat",
            json.dumps(data).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            response = urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            result = json.load(response)
            if response.status != status or (
                status == 200 and (result.get("answer") != answer or result.get("id") != doc)
            ):
                raise ValueError((data, response.status, result))
        results.append(dict(request=data, response=result))

    for case in CASES:
        check(case[0], BOOKS, *case[1:])
    q = CASES[0][0]
    check(q, [MM])
    check(q, ["MM", "SRD_CC_v5.1"])
    check(q, [MM], source=SRD)
    check(q, ["SRD_CC_v5.1", "Deathwatch - The Outer Reach"])
    check(q, [], status=400)
    check(q, None, status=400)
    check(q, [SRD, "srd_cc_v5.1"], "150 feet", SRD)
    return results


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.assistant = Keith(sentence_search=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            results = run(server)
        finally:
            server.shutdown()
            thread.join()
    out = Path("checkpoints/hybrid/expanded-v2/campaign-audit.json")
    out.write_text(json.dumps(results, indent=2))
    print(len(results), "checks passed")
