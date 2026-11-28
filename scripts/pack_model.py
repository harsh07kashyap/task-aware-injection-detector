"""Pack a trained model into tapid_model.zip for the website (webapp/streamlit_app.py).

The weights are stored in half precision (about 290 MB instead of 570 MB);
the app turns them back into full precision when it loads them.
Attach the zip to a GitHub Release with the tag  model-v1  (see README).

Usage:
  python scripts/pack_model.py --model outputs/quick
"""

import argparse
import io
import zipfile
from pathlib import Path

import torch

FILES = ["config.json", "detector.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "spm.model", "added_tokens.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/quick")
    ap.add_argument("--out", default="tapid_model.zip")
    args = ap.parse_args()
    model = Path(args.model)
    state = torch.load(model / "detector.pt", map_location="cpu")
    buf = io.BytesIO()
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in state.items()}, buf)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("detector.pt", buf.getvalue())
        for name in FILES:
            if (model / name).exists():
                z.write(model / name, name)
    print(f"saved {args.out} ({Path(args.out).stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
