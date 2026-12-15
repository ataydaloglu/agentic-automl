"""Load and validate project settings (budget, seeds, paths, LLM options) from configs/*.yaml.

For now this only holds the project paths.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"
RESULTS_TABLES = RESULTS / "tables"
