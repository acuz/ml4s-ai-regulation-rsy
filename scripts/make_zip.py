"""Build a zip of the repository (committed files only) to upload to Colab.

The zip holds exactly the files of a git commit (default HEAD), through `git archive`. The law texts whose licence
forbids redistribution are not in git (.gitignore, data/README.md), so they are never in the zip; the script
checks it. The 17 texts of data/policy/ whose licence allows it are in git, and so in the zip. Uncommitted changes
are not included: commit first. Upload the zip to Google Drive (MyDrive/) or to /content, then open a notebook
of notebooks/gpu/: its first cell unzips it.

    python scripts/make_zip.py [--commit HEAD] [--out ml4s-ai-regulation-rsy.zip]

Inputs:  the git repository (the given commit)
Outputs: --out (default ml4s-ai-regulation-rsy.zip in the repository root; *.zip is gitignored); never overwritten
Seed:    not random
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "ml4s-ai-regulation-rsy"
# local folders of the law texts that may not be redistributed (.gitignore); none may be in the zip
LAW_FOLDERS = ("data/national_laws/", "data/eu_ai_act/", "data/local/")


def build(commit: str, out: Path) -> None:
    """Write the files of `commit` into the zip `out`, all under the folder NAME/."""
    subprocess.run(["git", "-C", str(ROOT), "archive", "--format=zip", f"--prefix={NAME}/", "-o", str(out), commit],
                   check=True)


def check(out: Path) -> int:
    """Stop if a non-redistributable law text is in the zip; return the number of files."""
    names = zipfile.ZipFile(out).namelist()
    laws = [n for n in names if n.removeprefix(f"{NAME}/").startswith(LAW_FOLDERS) and not n.endswith("/")]
    if laws:
        out.unlink()
        sys.exit(f"law texts found in the zip (deleted): {laws[:5]}")
    return len(names)


def main() -> None:
    """Build and check the zip."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--out", type=Path, default=ROOT / f"{NAME}.zip")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: not overwritten (delete it or choose another --out)")
    build(a.commit, a.out)
    n = check(a.out)
    print(f"-> {a.out} ({n} entries, {a.out.stat().st_size / 1e6:.0f} MB, commit {a.commit}, no non-redistributable law texts)")


if __name__ == "__main__":
    main()
