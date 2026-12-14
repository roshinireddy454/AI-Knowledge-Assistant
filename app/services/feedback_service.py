import json
from pathlib import Path

from app.models.domain import Feedback


class FeedbackStore:
    """Append-only JSONL file — deliberately persistent, unlike conversation
    memory. Feedback is only useful if it survives to be reviewed later, so
    it doesn't belong in the same in-memory, restart-loses-everything store.
    """

    def __init__(self, file_path: str) -> None:
        self._path = Path(file_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, feedback: Feedback) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            f.write(feedback.model_dump_json() + "\n")

    def list_all(self) -> list[Feedback]:
        if not self._path.exists():
            return []
        records: list[Feedback] = []
        with self._path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(Feedback.model_validate_json(line))
        return records
