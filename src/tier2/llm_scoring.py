"""M4: score provisions with an LLM, following the `llm_prompt` section of codebook.yaml.

The model is served by Ollama (local Mac or Colab) or by vLLM (Colab GPU, OpenAI-compatible server, requests sent
in parallel). Same code for qwen, llama and mistral. Temperature 0, seed 0, JSON output, up to 3 retries when the
JSON is invalid or an evidence span is not a substring of the provision. Resumable: every answer is appended to a
cache (.jsonl) next to the output, and items already in the cache are skipped.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

from tier2.format_check import SCORE_COLUMNS, normalise
from tier2.scoring_version import law_level_per_provision
from tier2.instruments import CODEBOOK, load_codebook
from tier2.m1_rules import SENT

MODELS = {"qwen": "qwen2.5:7b", "llama": "llama3.1:8b", "mistral": "mistral:7b"}  # Ollama (GGUF Q4)
# vLLM on a T4 (16 GB, fp16 only): 4-bit AWQ weights. One backend per method for every try and the final run.
VLLM_MODELS = {"qwen": "Qwen/Qwen2.5-7B-Instruct-AWQ",
               "llama": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
               "mistral": "solidrust/Mistral-7B-Instruct-v0.3-AWQ"}  # llama / mistral ids: to check by their owners
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 512}
MAX_RETRIES = 3       # codebook: invalid JSON or evidence not in the text
SERVER_RETRIES = 5    # Ollama server errors (not counted as codebook retries)
PARAPHRASE = CODEBOOK.parent / "llm_prompt_paraphrase.yaml"  # V5 only


# ---------------------------------------------------------------- prompt
def sentences(text: str) -> list[str]:
    """Sentences of a provision, as numbered in the prompt (codebook 2026-12-04: evidence by sentence number)."""
    return [x for x in SENT.split(" ".join(str(text).split())) if x.strip()] or [str(text)]


def numbered(text: str) -> str:
    """Return the provision with each sentence prefixed by its number, as "[1] ... [2] ..."."""
    return " ".join(f"[{i}] {x}" for i, x in enumerate(sentences(text), 1))


def fewshot(cb: dict, reverse: bool = False) -> str:
    """codebook: the calibration examples, then the not-relevant examples, before the provision; same order for
    every model (reversed for V5)."""
    exs = cb["examples_calibration"] + cb.get("examples_fewshot_negative", [])
    exs = exs[::-1] if reverse else exs
    return "\n\n".join(f'EXAMPLE - dimension {e["dimension"]}\nPROVISION: """{numbered(e["text"])}"""\n'
                       f'ANSWER: {json.dumps(answer(e))}' for e in exs)


def duty_of(strength: int, relevant: bool = True) -> str:
    """codebook strength levels: 0 = no duty, 1 = soft, 2-3 = binding (try4 / try5, 2026-12-05)."""
    return "none" if not relevant or strength == 0 else "soft" if strength == 1 else "binding"


def answer(e: dict) -> dict:
    """Full JSON answer of a few-shot example, keys in the order of the prompt: topic, relevance, duty (from the
    gold strength), who (the breadth evidence span), gold scores, sentence numbers of the evidence spans."""
    ev, sents, g = e.get("evidence", {}), [normalise(x) for x in sentences(e["text"])], e["gold"]
    num = lambda span: next((i for i, x in enumerate(sents, 1) if span and normalise(span) in x), 0)  # noqa: E731
    who = ev.get("breadth") or ("only the authority" if g["relevant"] else "")
    return {"topic": e.get("topic", ""), "relevant": g["relevant"], "duty": duty_of(g["strength"], g["relevant"]),
            "who": who, **{ax: g[ax] for ax in ("strength", "breadth", "enforcement")},
            **{f"evidence_{ax}": num(ev.get(ax, "")) for ax in ("strength", "breadth", "enforcement")},
            "confidence": "high"}


def build_prompt(cb: dict, dim_id: str, instrument: str, jurisdiction: str, text: str,
                 variant: str = "base") -> tuple[str, str]:
    """Return the (system, user) prompt pair for one provision and one dimension.

    variant: "base", "paraphrase" (V5: the reworded prompt of llm_prompt_paraphrase.yaml) or "reverse_fewshot"
    (V5: the few-shot examples in reverse order)."""
    p = cb["llm_prompt"]
    if variant == "paraphrase":
        p = yaml.safe_load(PARAPHRASE.read_text())
    d = next(x for x in cb["dimensions"] if x["id"] == dim_id)
    user = (p["user_template"].replace("{dimension_id}", d["id"]).replace("{dimension_label}", d["label"])
            .replace("{dimension_definition}", d["definition"]).replace("{dimension_exclude}", "; ".join(d["exclude"]))
            .replace("{instrument}", instrument).replace("{jurisdiction}", jurisdiction)
            .replace("{provision_text}", numbered(text)))
    return p["system"], fewshot(cb, reverse=variant == "reverse_fewshot") + "\n\nNOW SCORE THIS PROVISION.\n" + user


# ---------------------------------------------------------------- answer
def check_answer(raw: str, text: str) -> tuple[dict | None, list[str]]:
    """Parsed answer and the list of problems (empty = valid)."""
    try:
        a = json.loads(raw)
    except json.JSONDecodeError:
        return None, ["the answer is not valid JSON"]
    if not isinstance(a, dict):
        return None, ["the answer is not a JSON object"]
    problems = []
    for axis in ("strength", "breadth", "enforcement"):
        try:
            a[axis] = int(a.get(axis))
            assert a[axis] in (0, 1, 2, 3)
        except (TypeError, ValueError, AssertionError):
            problems.append(f"{axis} must be an integer 0-3")
    rel = a.get("relevant")
    a["relevant"] = rel if isinstance(rel, bool) else str(rel).lower() == "true"
    if a.get("confidence") not in ("high", "medium", "low"):
        a["confidence"] = "low"
    if problems:
        return a, problems
    if not a["relevant"]:
        a.update(strength=0, breadth=0, enforcement=0)
    else:  # try4 (codebook 2026-12-05): strength must agree with the duty the model named (strength levels)
        duty = str(a.get("duty", "")).strip().lower()
        if duty == "none":
            a["strength"] = 0
        elif duty == "soft":
            a["strength"] = 1
        elif duty == "binding" and a["strength"] < 2:
            a["strength"] = 2
    t, sents = normalise(text), sentences(text)
    for axis in ("strength", "breadth", "enforcement"):
        raw_ev = a.get(f"evidence_{axis}")
        ev = "" if raw_ev is None or isinstance(raw_ev, bool) else str(raw_ev).strip()
        ev = ev[1:-1].strip() if ev[:1] == "[" and ev[-1:] == "]" else ev  # "[2]" = sentence 2
        a[f"evidence_{axis}"] = ""
        if a[axis] == 0:
            continue
        if ev.isdigit():  # codebook 2026-12-04: number of the sentence; the code copies the sentence
            k = int(ev)
            if 1 <= k <= len(sents):
                a[f"evidence_{axis}"] = " ".join(sents[k - 1].split()[:40])
            else:
                problems.append(f"evidence_{axis} must be the number of a sentence, 1 to {len(sents)}")
        elif not ev:
            problems.append(f"evidence_{axis} is empty but {axis} > 0")
        elif "..." in ev or normalise(ev) not in t:
            problems.append(f"evidence_{axis} is not the number of a sentence of the provision")
        else:  # an exact span is still accepted; a valid span that is too long is cut to its first 40 words
            a[f"evidence_{axis}"] = " ".join(ev.split()[:40])
    return a, problems


def ollama(host: str, model: str, system: str, prompt: str) -> tuple[str, dict]:
    """Send one prompt to the Ollama /api/generate endpoint; return the raw answer and the token counts.

    Server errors are retried up to SERVER_RETRIES times with a growing wait."""
    body = {"model": model, "system": system, "prompt": prompt, "stream": False, "format": "json", "options": OPTIONS}
    req = urllib.request.Request(f"{host}/api/generate", json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(SERVER_RETRIES):  # Ollama can fail transiently (HTTP 500, model reload, timeout)
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=600).read())
            break
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")
            if "repeat limit" in msg:  # the model loops on this input: an invalid answer, not a server failure
                return "", {"prompt_tokens": 0, "output_tokens": 0, "error": "token repeat limit"}
            if attempt == SERVER_RETRIES - 1:
                raise
            print(f"  server error ({e.code} {msg[:80]}); retry in {15 * (attempt + 1)} s", flush=True)
            time.sleep(15 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == SERVER_RETRIES - 1:
                raise
            wait = 15 * (attempt + 1)
            print(f"  server error ({e}); retry in {wait} s", flush=True)
            time.sleep(wait)
    return r["response"], {"prompt_tokens": r.get("prompt_eval_count", 0), "output_tokens": r.get("eval_count", 0)}


def vllm(host: str, model: str, system: str, prompt: str) -> tuple[str, dict]:
    """OpenAI-compatible chat endpoint (vLLM; Ollama also serves it, used to test this path on the Mac)."""
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0, "seed": 0, "max_tokens": OPTIONS["num_predict"],
            "response_format": {"type": "json_object"}}
    req = urllib.request.Request(f"{host}/v1/chat/completions", json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(SERVER_RETRIES):
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=600).read())
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == SERVER_RETRIES - 1:
                raise
            print(f"  server error ({e}); retry in {15 * (attempt + 1)} s", flush=True)
            time.sleep(15 * (attempt + 1))
    u = r.get("usage") or {}
    return r["choices"][0]["message"]["content"] or "", {"prompt_tokens": u.get("prompt_tokens", 0),
                                                         "output_tokens": u.get("completion_tokens", 0)}


BACKENDS = {"ollama": ollama, "vllm": vllm}


def model_name(method: str, backend: str) -> str:
    """Return the model id of `method` (qwen, llama, mistral) for the given backend."""
    return (VLLM_MODELS if backend == "vllm" else MODELS)[method]


def score_one(cb, host, model, row, text, variant, backend: str = "ollama") -> dict:
    """Score one provision x dimension row; return the cache record (raw answer, parsed answer, problems, tries).

    When the answer is invalid, the model is asked again with the list of problems, up to MAX_RETRIES times."""
    system, prompt = build_prompt(cb, row.dimension, row.instrument_id, row.jurisdiction, text, variant)
    p0, t0, tries = prompt, time.time(), 0
    call = BACKENDS[backend]
    for tries in range(1, MAX_RETRIES + 2):  # first answer + up to 3 retries
        raw, usage = call(host, model, system, prompt)
        ans, problems = check_answer(raw, text)
        if not problems:
            break
        prompt = (p0 + f"\n\nYour previous answer was: {raw}\nIt is not valid: " + "; ".join(problems)
                  + ". Answer again with only the JSON; for every axis above 0 give the number of a sentence [n] of the provision.")
    return {"provision_id": row.provision_id, "dimension": row.dimension, "raw": raw, "answer": ans,
            "problems": problems, "tries": tries, "seconds": round(time.time() - t0, 1), "backend": backend,
            "model": model, **usage}


# ---------------------------------------------------------------- file
def to_row(rec: dict, method: str, general: int) -> dict:
    """Turn one cache record into one row of the shared scores format.

    general: the law-level enforcement of the instrument (codebook `general_enforcement`). An answer that is still
    not valid JSON after the retries is scored as not relevant (all zeros)."""
    a, problems = rec["answer"], rec["problems"]
    notes = f"tries={rec['tries']}"
    if a is None or any("integer" in p or "JSON" in p for p in problems):
        return {"provision_id": rec["provision_id"], "dimension": rec["dimension"], "method": method,
                "relevant": False, "strength": 0, "breadth": 0, "enforcement": 0, "enforcement_text": 0,
                "enforcement_source": "text", "evidence_strength": "", "evidence_breadth": "",
                "evidence_enforcement": "", "confidence": "low", "notes": notes + "; invalid JSON after retries"}
    if problems:
        notes += "; invalid evidence after retries"
    e_text = a["enforcement"]
    e, source = e_text, "text"
    # codebook: penalties written in another article. v2: given to the provision; v3: at aggregation only
    if law_level_per_provision() and a["strength"] >= 2 and e_text < general:
        e, source = general, "law"
    return {"provision_id": rec["provision_id"], "dimension": rec["dimension"], "method": method,
            "relevant": a["relevant"], "strength": a["strength"], "breadth": a["breadth"], "enforcement": e,
            "enforcement_text": e_text, "enforcement_source": source,
            "evidence_strength": a["evidence_strength"], "evidence_breadth": a["evidence_breadth"],
            "evidence_enforcement": a["evidence_enforcement"], "confidence": a["confidence"], "notes": notes}


def assemble(prov: pd.DataFrame, done: dict, method: str, general: dict, text_col: str = "text_en") -> pd.DataFrame:
    """Scores file from the cached answers. The last raw answer of each row is re-checked with the current
    rules (check_answer), so a change of the evidence rule needs no new LLM call."""
    rows = []
    for r in prov.itertuples():
        rec = dict(done[(r.provision_id, r.dimension)])
        rec["answer"], rec["problems"] = check_answer(rec["raw"], getattr(r, text_col))
        rows.append(to_row(rec, method, general.get(r.instrument_id, 0)))
    return pd.DataFrame(rows)[SCORE_COLUMNS]


def rebuild(provisions: Path, cache: Path, out: Path, method: str = "qwen", text_col: str = "text_en",
            limit: int | None = None, only_languages: list[str] | None = None) -> pd.DataFrame:
    """Write `out` from an existing cache only (no LLM call). Refuses to overwrite."""
    if out.exists():
        raise FileExistsError(out)
    cb = load_codebook()
    general = {i["id"]: int(i["general_enforcement"]) for i in cb["instruments"]}
    prov = pd.read_csv(provisions, keep_default_na=False)
    if only_languages:
        prov = prov[prov.language.isin(only_languages)]
    if limit:
        prov = prov.head(limit)
    done = {(r["provision_id"], r["dimension"]): r for r in map(json.loads, cache.open())}
    missing = [k for k in zip(prov.provision_id, prov.dimension) if k not in done]
    if missing:
        raise ValueError(f"{len(missing)} rows not in {cache}: run score_file first")
    df = assemble(prov, done, method, general, text_col)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"-> {out} ({len(df)} rows, {df.notes.str.contains('invalid').mean():.1%} still invalid)")
    return df


def score_file(provisions: Path, out: Path, method: str = "qwen", host: str = "http://localhost:11434",
               text_col: str = "text_en", variant: str = "base", limit: int | None = None,
               only_languages: list[str] | None = None, log_every: int = 25, backend: str = "ollama",
               workers: int = 1) -> pd.DataFrame:
    """Score every provision x dimension row of `provisions` -> `out` (shared scores format).
    Resumes from `out`.cache.jsonl. Does nothing if `out` already exists.
    workers > 1: that many requests at once (vLLM batches them; Ollama would queue them)."""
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
    model = model_name(method, backend)
    print(f"{method} ({backend} {model}, {variant}, {text_col}): {len(prov)} rows, {len(done)} cached, "
          f"{len(todo)} to do", flush=True)
    t0, lock, i = time.time(), threading.Lock(), 0
    with cache.open("a") as f, ThreadPoolExecutor(max(1, workers)) as pool:
        futures = [pool.submit(score_one, cb, host, model, r, getattr(r, text_col), variant, backend) for r in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done[(rec["provision_id"], rec["dimension"])] = rec
                i += 1
            if i % log_every == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {el / i:.1f} s/row, about {el / i * (len(todo) - i) / 60:.0f} min left",
                      flush=True)
    df = assemble(prov, done, method, general, text_col)
    df.to_csv(out, index=False)
    bad = df.notes.str.contains("invalid").mean()
    print(f"-> {out} ({len(df)} rows, {bad:.1%} still invalid after retries)")
    return df
