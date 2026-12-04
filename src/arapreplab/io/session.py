"""Save and reopen a working session (data file, columns, cleaning, experiment settings, seed)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from .. import __version__
from ..core.experiment import ExperimentSettings
from ..core.pipeline import PreprocessConfig
from ..core.seed import DEFAULT_SEED

PathLike = Union[str, Path]


@dataclass
class Session:
    data_path: str = ""
    text_column: str = ""
    label_column: str = ""
    config: PreprocessConfig = field(default_factory=PreprocessConfig)
    settings: Optional[ExperimentSettings] = None
    seed: int = DEFAULT_SEED
    drop_duplicates: bool = False

    def to_dict(self) -> dict:
        """Plain dict ready for JSON."""
        return {
            "tool": "AraPrepLab",
            "version": __version__,
            "data": {"path": self.data_path, "text_column": self.text_column, "label_column": self.label_column,
                     "drop_duplicates": self.drop_duplicates},
            "cleaning": self.config.to_dict(),
            "experiment": self.settings.to_dict() if self.settings else None,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Session":
        """Rebuild a Session from a dict, checking that it really is an AraPrepLab session."""
        if d.get("tool") != "AraPrepLab":
            raise ValueError("This file is not an AraPrepLab session.")
        exp = d.get("experiment")
        settings = None
        if exp:
            exp = dict(exp)
            exp["factors"] = tuple(exp.get("factors", ()))
            exp["stemmers"] = tuple(exp.get("stemmers", ("none",)))
            settings = ExperimentSettings(**exp)
        data = d.get("data", {})
        return cls(
            data_path=data.get("path", ""),
            text_column=data.get("text_column", ""),
            label_column=data.get("label_column", ""),
            drop_duplicates=bool(data.get("drop_duplicates", False)),
            config=PreprocessConfig.from_dict(d.get("cleaning", {})),
            settings=settings,
            seed=int(d.get("seed", DEFAULT_SEED)),
        )


def save_session(session: Session, path: PathLike) -> Path:
    """Write the session to a JSON file."""
    path = Path(path)
    path.write_text(json.dumps(session.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_session(path: PathLike) -> Session:
    """Read a session JSON file written by save_session."""
    return Session.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
