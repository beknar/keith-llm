"""Fetch the training foundation at a fixed revision, checking shard hashes."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path("checkpoints/hybrid/mistral")
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
REV = "c170c708c41dac9275d15a8fff4eca08d52bab71"


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    meta = json.loads(
        subprocess.check_output(
            [
                "curl",
                "-fsSL",
                f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true",
            ]
        )
    )
    if meta["sha"] != REV:
        raise ValueError("wrong model")
    for f in sorted(meta["siblings"], key=lambda x: x["size"]):
        name = f["rfilename"]
        if name == "consolidated.safetensors" or Path(name).name != name:
            continue
        dst = ROOT / name
        tmp = dst.with_suffix(dst.suffix + ".part")
        current = dst if dst.exists() else tmp
        if not dst.exists():
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "-C",
                    "-",
                    f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}",
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
        if "lfs" in f:
            with current.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            expected = f["lfs"]["sha256"]
        else:
            digest = hashlib.sha1(f"blob {f['size']}\0".encode() + current.read_bytes()).hexdigest()
            expected = f["blobId"]
        if digest != expected:
            raise ValueError(name)
        if current != dst:
            tmp.rename(dst)
        print(name, digest, flush=True)


if __name__ == "__main__":
    main()
