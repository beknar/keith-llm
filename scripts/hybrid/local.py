"""Local Mistral NF4 backend for the Keith API and paired pilot evaluation."""

import argparse
import json
from http.server import HTTPServer

import torch
from benchmark import run
from fetch import REV
from peft import PeftModel
from train import OUT, load, messages

from keith_llm.artifacts import fingerprint
from keith_llm.hybrid import Handler, Keith


class Backend:
    def __init__(self, adapter=OUT):
        meta = json.loads((adapter / "run.json").read_text())
        if meta["revision"] != REV or meta["adapter"] != fingerprint(
            adapter / "adapter_model.safetensors"
        ):
            raise ValueError("unexpected adapter")
        base, self.tok = load()
        self.model = PeftModel.from_pretrained(base, adapter).eval()

    def __call__(self, q, history, budget, creative):
        return self.batch([(q, history, creative)], budget)[0]

    @torch.inference_mode()
    def batch(self, requests, budget):
        prompts = [
            self.tok.apply_chat_template(
                messages(q, h, c), tokenize=False, add_generation_prompt=True
            )
            for q, h, c in requests
        ]
        inputs = self.tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(
            "cuda"
        )
        length = inputs.input_ids.shape[1]
        if length + budget > 4096:
            raise ValueError("prompt too long")
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=budget,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=self.tok.eos_token_id,
        )
        return [
            s.strip() for s in self.tok.batch_decode(outputs[:, length:], skip_special_tokens=True)
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--sentences", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    backend = Backend(OUT.parent / "adapter-v2" if args.expanded else OUT)
    bot = Keith(backend, sentence_search=args.sentences)
    if args.evaluate and args.expanded:
        from qualify import qualify

        qualify(bot)
    elif args.evaluate:
        with backend.model.disable_adapter():
            run(bot, OUT.parent / "nf4-base-v1")
        run(bot, OUT.parent / "nf4-tuned-v1")
    else:
        with HTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.assistant = bot
            server.serve_forever()
