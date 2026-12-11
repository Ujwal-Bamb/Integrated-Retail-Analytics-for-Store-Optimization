"""Central configuration and path resolution for the retail analytics project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_CANDIDATES = [
    PROJECT_ROOT / "data",
    PROJECT_ROOT / "data" / "raw",
    PROJECT_ROOT / "Retail Datsets",
    PROJECT_ROOT / "Retail Datasets",
]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VIZ_DIR = PROJECT_ROOT / "visualizations"

SALES_FILENAME = "sales data-set.csv"
FEATURES_FILENAME = "Features data set.csv"
STORES_FILENAME = "stores data-set.csv"

MARKDOWN_COLS = ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]
ECONOMIC_COLS = ["Temperature", "Fuel_Price", "CPI", "Unemployment"]

# Major US retail holiday weeks present in the dataset
HOLIDAY_MAP = {
    "2010-02-12": "Super Bowl",
    "2011-02-11": "Super Bowl",
    "2012-02-10": "Super Bowl",
    "2010-09-10": "Labor Day",
    "2011-09-09": "Labor Day",
    "2012-09-07": "Labor Day",
    "2010-11-26": "Thanksgiving",
    "2011-11-25": "Thanksgiving",
    "2012-11-23": "Thanksgiving",
    "2010-12-31": "Christmas",
    "2011-12-30": "Christmas",
    "2012-12-28": "Christmas",
}

RANDOM_STATE = 42


def resolve_raw_data_dir() -> Path:
    """Return the first existing raw data directory containing the sales CSV."""
    for candidate in DATA_RAW_CANDIDATES:
        if (candidate / SALES_FILENAME).exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {SALES_FILENAME} in any of: "
        + ", ".join(str(p) for p in DATA_RAW_CANDIDATES)
    )


def ensure_project_dirs() -> None:
    """Create output directories if they do not exist."""
    for d in [PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, VIZ_DIR]:
        d.mkdir(parents=True, exist_ok=True)
