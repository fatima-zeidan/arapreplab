"""One shared application state that every tab reads and writes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import pandas as pd

from ..core.audit import AuditReport
from ..core.experiment import ExperimentResult, ExperimentSettings
from ..core.final_model import FinalModel
from ..core.pipeline import PreprocessConfig
from ..core.seed import DEFAULT_SEED
from ..core.topics import TopicResult
from ..io.action_log import ActionLog


@dataclass
class AppState:
    df: Optional[pd.DataFrame] = None
    data_path: str = ""
    text_column: str = ""
    label_column: str = ""
    drop_duplicates: bool = False
    audit: Optional[AuditReport] = None
    config: PreprocessConfig = field(default_factory=PreprocessConfig)
    settings: Optional[ExperimentSettings] = None
    result: Optional[ExperimentResult] = None
    topics: Optional[TopicResult] = None
    final_model: Optional[FinalModel] = None
    transformer: Optional[object] = None
    check: Optional[object] = None
    seed: int = DEFAULT_SEED
    generation: int = 0  # goes up whenever the data changes
    log: ActionLog = field(default_factory=ActionLog)
    _listeners: Dict[str, List[Callable[[], None]]] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        """True once data is loaded and both columns are chosen."""
        return self.df is not None and bool(self.text_column) and bool(self.label_column)

    def texts(self) -> List[str]:
        """Texts of the rows that have both a text and a label."""
        if self.df is None or not self.text_column:
            return []
        return self.clean_frame()[self.text_column].astype(str).tolist()

    def labels(self) -> List[str]:
        """Labels of the rows that have both a text and a label."""
        if not self.ready:
            return []
        return self.clean_frame()[self.label_column].astype(str).tolist()

    def clean_frame(self) -> pd.DataFrame:
        """The data without rows missing the text or the label, and without repeated texts if asked."""
        cols = [c for c in (self.text_column, self.label_column) if c]
        df = self.df.dropna(subset=cols)
        if self.drop_duplicates and self.text_column:
            df = df.drop_duplicates(subset=[self.text_column])
        return df

    def forget_results(self) -> None:
        """Drop everything computed from the old data, so nothing stale can be used by mistake."""
        self.generation += 1
        self.result = None
        self.topics = None
        self.final_model = None
        self.transformer = None
        self.check = None

    def is_current(self, generation: int) -> bool:
        """True if the data has not changed since a background job started with this generation."""
        return generation == self.generation

    # Tabs subscribe to events so they refresh when another tab changes something.
    def subscribe(self, event: str, fn: Callable[[], None]) -> None:
        """Call fn whenever event is emitted."""
        self._listeners.setdefault(event, []).append(fn)

    def emit(self, event: str) -> None:
        """Notify every listener of event."""
        for fn in self._listeners.get(event, []):
            fn()
