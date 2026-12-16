"""Run the macro scenario pipeline on the cached FRED series.

Usage:
    python main.py [--cache-dir cache] [--img-dir img] [--horizon 72] [--scale 0.1]

Reads the csv files in the cache directory, puts them on a common month-end
grid starting at START_DATE, and writes diagnostic plots to the image
directory. Log output goes to the logs directory.
"""
from __future__ import annotations

import argparse
import datetime
import logging
from pathlib import Path

import pandas as pd

from src import sarima_forecast as sf

START_DATE: pd.Timestamp = pd.Timestamp("2000-01-31")
CSV_FILES: tuple[str, ...] = ("CPIAUCSL.csv", "GDPC1.csv",
                              "T10Y3M.csv", "UNRATE.csv")
DEFAULT_CACHE_DIR: Path = Path("cache")
DEFAULT_IMG_DIR: Path = Path("img")
LOG_DIR: Path = Path("logs")


def configure_logging(log_dir: Path) -> Path:
    """Log INFO and above to a timestamped file in `log_dir`. Returns the path."""
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%Hh%Mm%Ss")
    path = log_dir / f"scenario_generation_{stamp}.log"
    logging.basicConfig(filename=path, level=logging.INFO, encoding="utf-8",
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--img-dir", type=Path, default=DEFAULT_IMG_DIR)
    parser.add_argument("--horizon", type=int, default=72,
                        help="forecast length in months (default: 72)")
    parser.add_argument("--scale", type=float, default=0.1,
                        help="min-max upper bound before Yeo-Johnson "
                             "(default: 0.1)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log_path = configure_logging(LOG_DIR)
    logging.getLogger(__name__).info("Logging to %s", log_path)

    frames = {Path(f).stem.upper(): sf.import_file(args.cache_dir / f)
              for f in CSV_FILES}
    end = pd.Timestamp.today().normalize() + pd.offsets.MonthEnd(0)
    panel = sf.build_panel(frames, start=START_DATE, end=end)
    print(f"\npanel:\n{panel.describe()}\n")

    sf.get_scenarios(panel, macrovars=list(frames), img_dir=args.img_dir,
                     horizon=args.horizon, scale=args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
