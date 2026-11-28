"""Publish the demo as a free, permanent Hugging Face Space.

Packs the app, the tapid package and a trained model into one folder and
uploads it. The Space runs on a free CPU, which is fast enough for one
document at a time.

Usage (from the repo root, e.g. in Colab after training):
  python scripts/deploy_space.py --model outputs/quick --token hf_xxx
  python scripts/deploy_space.py --model outputs/quick --dry-run      # only build space_build/

The token needs "write" access: huggingface.co -> Settings -> Access Tokens.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MODEL_FILES = ["config.json", "detector.json", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "spm.model", "added_tokens.json"]

APP = '''import sys
sys.path.insert(0, "src")
from tapid.app import build_app

build_app("model").launch()
'''

REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch
transformers>=4.40
sentencepiece
protobuf
tiktoken
numpy
"""

README = """---
title: Prompt Injection Guard
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: {gradio_version}
app_file: app.py
pinned: false
license: mit
short_description: Finds instructions hidden inside documents before an AI reads them
---

# Prompt Injection Guard

A small DeBERTa model that reads the user's question and a retrieved document together and decides
whether the document hides an instruction for the AI (an indirect prompt injection). It then passes,
cleans or blocks the document.

Code, data pipeline and evaluation: {github}
"""


def build(model_dir: Path, out: Path):
    import torch
    import gradio
    from tapid.app import GITHUB

    if out.exists():
        shutil.rmtree(out)
    (out / "model").mkdir(parents=True)
    shutil.copytree(ROOT / "src" / "tapid", out / "src" / "tapid",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in MODEL_FILES:
        if (model_dir / name).exists():
            shutil.copy(model_dir / name, out / "model" / name)
    # half-precision copy: half the upload size; the app converts it back to fp32 when loading
    state = torch.load(model_dir / "detector.pt", map_location="cpu")
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in state.items()}, out / "model" / "detector.pt")
    (out / "app.py").write_text(APP)
    (out / "requirements.txt").write_text(REQUIREMENTS)
    (out / "README.md").write_text(README.format(gradio_version=gradio.__version__, github=GITHUB), encoding="utf-8")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"built {out} ({size:.0f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="outputs/quick", help="trained model folder")
    ap.add_argument("--name", default="prompt-injection-guard", help="Space name")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--out", default="space_build")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    build(Path(args.model), out)
    if args.dry_run:
        return
    if not args.token:
        raise SystemExit("give --token hf_... (a Hugging Face token with write access)")

    from huggingface_hub import HfApi

    api = HfApi(token=args.token)
    repo_id = f"{api.whoami()['name']}/{args.name}"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=str(out),
                      commit_message="Update demo")
    print(f"\nDone. Your permanent link (ready in 3-5 minutes, while the Space builds):\n"
          f"  https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
