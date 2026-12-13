"""Check the Kuma environment before any job is submitted (run by setup_kuma.sh at its end and by run_all.sh first).

Each line is one requirement of the jobs, with the reason; the script exits with 1 if any fails, so that nothing is
submitted on a broken environment.

    python scripts/kuma/check_env.py
    python scripts/kuma/check_env.py --skip hf_token     # setup_kuma.sh: the token is added after the setup

Inputs:  the installed Python packages, the project code in src/ and the Hugging Face token (no data file)
Outputs: none (one line per check on stdout; exit code 0 if all pass, 1 otherwise)
Seed:    not random
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys


def version(mod: str) -> str:
    """Import module `mod` and return its __version__ ("?" if it has none)."""
    return getattr(importlib.import_module(mod), "__version__", "?")


def check_versions() -> str:
    """vLLM 0.8.5 can only load the models with transformers 4.51.3 (setup_kuma.sh)."""
    v = {m: version(m) for m in ("torch", "transformers", "vllm", "sentence_transformers")}
    assert v["transformers"] == "4.51.3", f"transformers {v['transformers']}, needs 4.51.3"
    assert v["vllm"].startswith("0.8.5"), f"vllm {v['vllm']}, needs 0.8.5"
    assert v["sentence_transformers"].startswith("4."), f"sentence-transformers {v['sentence_transformers']}, needs 4.x"
    return ", ".join(f"{k} {x}" for k, x in v.items())


def check_project_code() -> str:
    """src/ importable (pip install -e . or PYTHONPATH from env.sh)."""
    for mod in ("data", "tier1", "tier2.validate"):
        importlib.import_module(mod)
    return "tier1, tier2, data"


def check_snorkel() -> str:
    """M3 label model (without Snorkel m3_ws.py would fall back to a majority vote: other scores)."""
    from snorkel.labeling.model import LabelModel
    LabelModel(cardinality=4, verbose=False)
    return f"snorkel {version('snorkel')}"


def check_sentencepiece() -> str:
    """The Mistral tokenizer reads sentencepiece's protobuf file: sentencepiece 0.2.0 with protobuf < 5."""
    import google.protobuf
    importlib.import_module("sentencepiece.sentencepiece_model_pb2")
    return f"sentencepiece {version('sentencepiece')}, protobuf {google.protobuf.__version__}"


def check_pip() -> str:
    """No broken requirement (12 Dec: snorkel's tensorboard upgraded protobuf and broke vLLM's opentelemetry-proto)."""
    out = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout.strip() or out.stderr.strip()
    return "no broken requirements"


def check_hf_token() -> str:
    """Llama 3.1 is gated on Hugging Face: a token is needed to download it (hf auth login)."""
    from huggingface_hub import get_token
    assert get_token(), "no Hugging Face token: run `hf auth login` (READ token, Llama licence accepted)"
    return "token found"


CHECKS = [check_versions, check_project_code, check_snorkel, check_sentencepiece, check_pip, check_hf_token]


def main() -> int:
    """Run every check not skipped, print one line each and return the exit code (1 if any check failed).

    The docstring of each check_* function is printed when it fails, as the reason for the requirement."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip", nargs="*", default=[], help="checks to skip, e.g. hf_token")
    skip = set(ap.parse_args().skip)
    failed = 0
    for check in CHECKS:
        name = check.__name__.removeprefix("check_")
        if name in skip:
            print(f"skip  {name}")
            continue
        try:
            print(f"ok    {name:15} {check()}")
        except Exception as e:  # noqa: BLE001  (report every failure, then stop)
            failed += 1
            print(f"FAIL  {name:15} {type(e).__name__}: {e}\n      ({check.__doc__.strip()})")
    print("environment ready" if not failed else f"{failed} check(s) failed: nothing should be submitted")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
