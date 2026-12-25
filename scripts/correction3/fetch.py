"""Fetch bounded, revision-pinned additions using the repository's prose recipes."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path.home() / "keith-correction3"
SOURCES = [
    (
        "wikimedia/wikipedia",
        "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "20231101.en/train-",
        [5, 9, 14, 19, 24, 29, 34, 39],
    ),
    (
        "manu/project_gutenberg",
        "164853d214065df26a630ee1ab91a0c39e461caf",
        "data/en-",
        [1, 12, 26, 41],
    ),
]


def fetch():
    out = ROOT / "sources"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for repo, revision, prefix, indices in SOURCES:
        url = f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true"
        meta = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", url]))
        assert meta["sha"] == revision
        for i in indices:
            (entry,) = [
                r for r in meta["siblings"] if r["rfilename"].startswith(f"{prefix}{i:05d}-")
            ]
            file = entry["rfilename"]
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}"
            path = out / Path(file).name
            if not path.exists():
                tmp = path.with_suffix(".partial")
                subprocess.run(
                    ["curl", "-fsSL", "--retry", "3", "--max-time", "600", url, "-o", tmp],
                    check=True,
                )
                tmp.rename(path)
            with path.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            if sha != entry["lfs"]["sha256"]:
                raise ValueError(file)
            print(file, sha, flush=True)
            records.append(dict(url=url, sha256=sha, file=path.name))
    (ROOT / "sources.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    fetch()
