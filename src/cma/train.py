"""Entry point: python -m cma.train"""
import json

from .config import REPORTS
from .data import build_db
from .stats import experiment_report
from .uplift import train

if __name__ == "__main__":
    build_db()
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "experiment.json").write_text(json.dumps(experiment_report(), indent=2))
    r = train()
    for g in ("mens", "womens"):
        r[g].pop("curve")
    print(json.dumps(r, indent=2))
