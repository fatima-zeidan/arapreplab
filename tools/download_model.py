"""Download a BERT model for the BERT check, and keep trying on a slow or unstable connection.

    python tools/download_model.py                  # CAMeLBERT-Mix
    python tools/download_model.py arabert marbert  # others

A download that stops is continued from where it stopped, not started again. Once it finishes, the
app finds the model on its own and works offline.
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from arapreplab.core.transformer import TRANSFORMERS, model_name  # noqa: E402
from arapreplab.io.console import utf8_output  # noqa: E402

# weights for other frameworks are not needed
SKIP = ["*.h5", "*.msgpack", "*.ot", "tf_model*", "flax_model*", "rust_model*", "*.onnx"]


def download(name: str, tries: int = 8) -> bool:
    from huggingface_hub import snapshot_download

    for attempt in range(1, tries + 1):
        try:
            path = snapshot_download(name, ignore_patterns=SKIP)
            print(f"Done: {name}\n  saved in {path}")
            return True
        except Exception as exc:  # noqa: BLE001 - network errors come in many types
            if attempt == tries:
                print(f"Try {attempt} of {tries} stopped ({type(exc).__name__}).")
                break
            wait = min(60, 5 * attempt)
            print(f"Try {attempt} of {tries} stopped ({type(exc).__name__}). Trying again in {wait} s...")
            time.sleep(wait)
    print(f"Could not download {name}. Check the internet connection and run this again; it continues "
          "from where it stopped.")
    return False


def main() -> None:
    utf8_output()
    keys = sys.argv[1:] or ["camelbert_mix"]
    for key in keys:
        if key not in TRANSFORMERS and "/" not in key:
            print(f"Unknown model {key!r}. Choose from {', '.join(TRANSFORMERS)} or give a Hugging Face name.")
            sys.exit(1)
    ok = all([download(model_name(k)) for k in keys])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
