"""Build a stand-alone AraPrepLab app with PyInstaller, for users who do not have Python.

    pip install pyinstaller
    python packaging/build_exe.py

The result is in dist/AraPrepLab/ (AraPrepLab.exe on Windows). Zip that folder to share it.

torch and transformers are left out, which keeps the app under 300 MB; the BERT tab then says they are
missing. Add --with-bert to include them (the folder grows by about 2 GB).
"""
from __future__ import annotations

import sys
from pathlib import Path

import PyInstaller.__main__

HERE = Path(__file__).parent
ROOT = HERE.parent


def main() -> None:
    args = [
        str(HERE / "launcher.py"),
        "--name", "AraPrepLab",
        "--noconfirm",
        "--windowed",
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(ROOT / "build"),
        "--specpath", str(ROOT / "build"),
        # CustomTkinter themes and our sample data are not Python files, so list them
        "--collect-data", "customtkinter",
        "--collect-data", "arapreplab",
        "--hidden-import", "sklearn.utils._typedefs",
    ]
    extra = sys.argv[1:]
    if "--with-bert" in extra:
        extra.remove("--with-bert")
    else:
        args += ["--exclude-module", "torch", "--exclude-module", "transformers", "--exclude-module", "tokenizers"]
    args += extra
    PyInstaller.__main__.run(args)


if __name__ == "__main__":
    main()
