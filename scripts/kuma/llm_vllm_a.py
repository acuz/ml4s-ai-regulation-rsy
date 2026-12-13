"""Score provisions with Llama (or any of the 3 LLMs) on Kuma, using Sara's shared LLM code and an offline vLLM engine.

Everything that defines the method is person A's shared code, imported from src/tier2 of this repository, not copied:
  prompt        tier2.llm_scoring.build_prompt (codebook v1.0 frozen, numbered sentences, few-shot + negatives)
  answer check  tier2.llm_scoring.check_answer (evidence = sentence number, up to 3 retries, same retry text)
  score rows    tier2.llm_scoring.assemble (law-level backstop, shared format)
  tries         tier2.llm_runs.run_try (tune / test split, prompt snapshot, V5, V10, validate.py)
Only the transport changes: her vLLM path calls an OpenAI-compatible server one request at a time; here one
vLLM engine (bf16 weights on the L40S) scores a whole chunk at once, temperature 0, seed 0, 512 new tokens,
JSON object output (= her response_format json_object). Cache and output files have her format, so her
format_check.py and validate.py read them unchanged.

--reasoning: variant for the comparison of methods. Same prompt + one instruction: write a short "reasoning"
(max 60 words) before the scores; the few-shot answers show the codebook's own "why". The rows keep method
"llama" (her format check), the try name says "reasoning", and the reasoning text is kept in `notes`.

    python scripts/kuma/llm_vllm_a.py --split $T2/split_v1 --side test --root $T2/llm_tries/llama \
        --try llama_bf16_try5_final --full-provisions $T2/provisions_v3/provisions.csv   (b_llama_final.sbatch)

Other modes: --try-reasoning <name> (the reasoning variant), --score-file <provisions.csv> --out <scores.csv>
(one file, no try folder and no validation).

Inputs:  --split (split_v1), --full-provisions or --score-file, docs/tier2/codebook.yaml, the bf16 weights in $HF_HOME
Outputs: <root>/<side>/<try>/ as written by src/tier2/llm_runs.run_try (scores, cache .jsonl, validation_report/,
         prompt_snapshot/ which also holds this file), or the --out file; the try comparison table on stdout
Seed:    0 (vLLM engine and sampling seed 0, temperature 0)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

import tier2.llm_runs as R
import tier2.llm_scoring as L
from tier2.instruments import load_codebook
from tier2.scoring_version import VERSIONS, set_version

ROOT = Path(__file__).resolve().parents[2]          # repository root (scripts/kuma/ -> ../..)

BF16 = {"llama": "meta-llama/Llama-3.1-8B-Instruct", "qwen": "Qwen/Qwen2.5-7B-Instruct",
        "mistral": "mistralai/Mistral-7B-Instruct-v0.3"}
REASONING = ('Before the scores, write in the field "reasoning" (at most 60 words) which words of the provision '
             'decide relevance, strength, breadth and enforcement, following the levels above. '
             'The JSON object starts with "reasoning".')
RETRY = (". Answer again with only the JSON; for every axis above 0 give the number of a sentence [n] "
         "of the provision.")  # same text as L.score_one

_answer_base = L.answer
STATE = {"engine": None, "reasoning": False}


def set_reasoning(on: bool) -> None:
    """Few-shot answers start with the codebook's 'why' when the reasoning variant is on."""
    STATE["reasoning"] = on
    L.answer = (lambda e: {"reasoning": " ".join(str(e.get("why", "")).split()), **_answer_base(e)}) if on \
        else _answer_base


class Engine:
    """Offline vLLM engine that answers a whole list of chat conversations in one call."""

    def __init__(self, repo: str, max_model_len: int = 8192, gpu_mem: float = 0.85):
        """Load the bf16 weights of `repo` and prepare the sampling parameters (JSON-object decoding if available)."""
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM, SamplingParams
        self.repo = repo
        self.llm = LLM(model=repo, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
                       seed=0, enforce_eager=True)
        kw = dict(temperature=0.0, seed=0, max_tokens=L.OPTIONS["num_predict"])
        try:
            from vllm.sampling_params import GuidedDecodingParams
            self.params = SamplingParams(**kw, guided_decoding=GuidedDecodingParams(json_object=True))
        except Exception as e:  # noqa: BLE001
            print(f"  no JSON-object decoding ({e}); plain decoding, answers still checked", flush=True)
            self.params = SamplingParams(**kw)
        self.plain = SamplingParams(**kw)

    def __call__(self, convs: list[list[dict]]):
        """Answer every conversation; return a list of (raw text, token counts), in the order of `convs`."""
        try:
            outs = self.llm.chat(convs, self.params, use_tqdm=False)
        except Exception as e:  # noqa: BLE001  (guided decoding not supported by this build)
            print(f"  JSON-object decoding failed ({str(e)[:120]}); plain decoding from now on", flush=True)
            self.params = self.plain
            outs = self.llm.chat(convs, self.params, use_tqdm=False)
        return [(o.outputs[0].text, {"prompt_tokens": len(o.prompt_token_ids or []),
                                     "output_tokens": len(o.outputs[0].token_ids)}) for o in outs]


def _reasoning_of(raw: str) -> str:
    """Return the "reasoning" field of a raw JSON answer, on one line and cut to 400 characters ("" if none)."""
    try:
        r = json.loads(raw).get("reasoning", "")
    except Exception:  # noqa: BLE001
        return ""
    return " ".join(str(r).split())[:400]


def score_file(provisions: Path, out: Path, method: str = "llama", host: str = "", text_col: str = "text_en",
               variant: str = "base", limit: int | None = None, only_languages: list[str] | None = None,
               log_every: int = 25, backend: str = "vllm-offline", workers: int = 1, chunk: int = 256):
    """Same contract as L.score_file (resumable cache next to the output, never overwrites), batched.

    Rows are sent to the engine in chunks of `chunk`; only the rows still invalid are sent again on a retry.
    host and workers are not used: they are kept so that run_try can call this function like L.score_file."""
    eng: Engine = STATE["engine"]
    if out.exists():
        print(f"{out} exists: already done")
        return pd.read_csv(out, keep_default_na=False)
    cb = load_codebook()
    general = {i["id"]: int(i["general_enforcement"]) for i in cb["instruments"]}
    prov = pd.read_csv(provisions, keep_default_na=False)
    if only_languages:
        prov = prov[prov.language.isin(only_languages)]
    if limit:
        prov = prov.head(limit)
    cache = out.with_suffix(".cache.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.open():
            r = json.loads(line)
            done[(r["provision_id"], r["dimension"])] = r
    todo = [r for r in prov.itertuples() if (r.provision_id, r.dimension) not in done]
    print(f"{method} (vllm offline {eng.repo}, {variant}, {text_col}, reasoning={STATE['reasoning']}): "
          f"{len(prov)} rows, {len(done)} cached, {len(todo)} to do", flush=True)
    t0 = time.time()
    with cache.open("a") as f:
        for c in range(0, len(todo), chunk):
            items = []
            for r in todo[c:c + chunk]:
                text = getattr(r, text_col)
                system, prompt = L.build_prompt(cb, r.dimension, r.instrument_id, r.jurisdiction, text, variant)
                if STATE["reasoning"]:
                    prompt = prompt + "\n\n" + REASONING
                items.append({"row": r, "text": text, "system": system, "p0": prompt, "prompt": prompt,
                              "tries": 0, "t0": time.time()})
            pending = items
            for _ in range(L.MAX_RETRIES + 1):  # first answer + up to 3 retries, as in L.score_one
                if not pending:
                    break
                answers = eng([[{"role": "system", "content": it["system"]}, {"role": "user", "content": it["prompt"]}]
                               for it in pending])
                nxt = []
                for it, (raw, usage) in zip(pending, answers):
                    it["tries"] += 1
                    it["raw"], it["usage"] = raw, usage
                    it["answer"], it["problems"] = L.check_answer(raw, it["text"])
                    if it["problems"] and it["tries"] <= L.MAX_RETRIES:
                        it["prompt"] = (it["p0"] + f"\n\nYour previous answer was: {raw}\nIt is not valid: "
                                        + "; ".join(it["problems"]) + RETRY)
                        nxt.append(it)
                pending = nxt
            for it in items:
                r = it["row"]
                rec = {"provision_id": r.provision_id, "dimension": r.dimension, "raw": it["raw"],
                       "answer": it["answer"], "problems": it["problems"], "tries": it["tries"],
                       "seconds": round(time.time() - it["t0"], 1), "backend": backend, "model": eng.repo,
                       **it["usage"]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[(r.provision_id, r.dimension)] = rec
            f.flush()
            n = min(c + chunk, len(todo))
            el = time.time() - t0
            print(f"  {n}/{len(todo)}  {el / n:.2f} s/row, about {el / n * (len(todo) - n) / 60:.0f} min left",
                  flush=True)
    df = L.assemble(prov, done, method, general, text_col)
    if STATE["reasoning"]:
        why = [_reasoning_of(done[(p, d)]["raw"]) for p, d in zip(prov.provision_id, prov.dimension)]
        df["notes"] = [n + (f"; reasoning: {w}" if w else "") for n, w in zip(df.notes, why)]
    df.to_csv(out, index=False)
    print(f"-> {out} ({len(df)} rows, {df.notes.str.contains('invalid').mean():.1%} still invalid after retries)",
          flush=True)
    return df


L.score_file = score_file                      # her run_try now calls the batched scorer
R.PROMPT_FILES.append(Path(__file__).resolve())  # this file is part of each try's prompt snapshot


def main():
    """Parse the arguments, load the engine, then score one file or run every requested try and compare them."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="llama", choices=sorted(BF16))
    ap.add_argument("--model", default=None, help="HF repo (default: bf16 weights of --method)")
    ap.add_argument("--split", type=Path, default=None, help="split_v1 folder (make_split.py)")
    ap.add_argument("--side", default="tune", choices=["tune", "test"])
    ap.add_argument("--root", type=Path, default=None, help="tries folder: <root>/<side>/<try>/")
    ap.add_argument("--try", dest="tries", action="append", default=[], help="try name, plain prompt")
    ap.add_argument("--try-reasoning", dest="tries_r", action="append", default=[], help="try name, reasoning")
    ap.add_argument("--steps", default="main,inputs,v5,validate")
    ap.add_argument("--full-provisions", type=Path, default=None, help="final run only (also needed by v10)")
    ap.add_argument("--score-file", type=Path, default=None,
                    help="score ONE provisions-format file (no try, no validation), e.g. provisions_v10.csv")
    ap.add_argument("--out", type=Path, default=None, help="output scores file for --score-file")
    ap.add_argument("--text-col", default="text_en", help="column scored with --score-file")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--version", choices=VERSIONS, help="scoring rules (tier2/scoring_version.py); default: "
                    "TIER2_VERSION, else v3 (final). Only the assembly from the cached answers differs, not the prompt")
    args = ap.parse_args()
    if args.score_file and not args.out:
        ap.error("--score-file needs --out (the output scores file)")
    print("scoring version:", set_version(args.version), flush=True)
    STATE["engine"] = Engine(args.model or BF16[args.method], args.max_model_len, args.gpu_mem)
    if args.score_file:  # one file, same prompt and checks, no try folder and no validation
        set_reasoning(False)
        score_file(args.score_file, args.out, method=args.method, text_col=args.text_col)
        sys.stdout.flush()
        os._exit(0)
    steps = tuple(s for s in args.steps.split(",") if s)
    for names, reasoning in ((args.tries, False), (args.tries_r, True)):
        for name in names:
            set_reasoning(reasoning)
            print(f"===== try {name} ({args.side}, reasoning={reasoning})", flush=True)
            R.run_try(args.split, args.side, name, args.root, method=args.method, steps=steps,
                      full_provisions=args.full_provisions, backend="vllm-offline")
    set_reasoning(False)
    pd.set_option("display.width", 250)
    print(R.compare(args.root, args.side).to_string(), flush=True)
    sys.stdout.flush()
    os._exit(0)  # vLLM can hang at interpreter exit


if __name__ == "__main__":
    main()
