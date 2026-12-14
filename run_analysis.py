"""Download public samples, evaluate complete sessions and optionally audit the legacy filter."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

from execution_sim.core import (
    Assumptions, LEGACY_MIN_BARS, REGULAR_MINUTES, SOURCE, TICKERS, run_one_ticker,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
METHOD_COLUMNS = ["ticker", "method", "order_fraction", "participation_limit", "cost_scenario"]


def sample_paths(data: Path) -> dict[str, Path]:
    data.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ticker in TICKERS:
        path = data / f"{ticker}_1min_firstratedata.csv"
        if not path.exists():
            archive = data / f"{ticker}.zip"
            urlretrieve(SOURCE.format(TICKER=ticker), archive)
            with ZipFile(archive) as zf:
                path.write_bytes(zf.read(path.name))
            archive.unlink()
        paths[ticker] = path
    return paths


def evaluate(paths: dict[str, Path], min_bars: int) -> tuple[pd.DataFrame, list[dict]]:
    frames, metadata = [], []
    for ticker, path in paths.items():
        trials, details = run_one_ticker(path, ticker, Assumptions(min_bars_per_day=min_bars))
        details["sample_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        frames.append(trials)
        metadata.append(details)
    return pd.concat(frames, ignore_index=True), metadata


def write_results(raw: pd.DataFrame, metadata: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    raw.to_csv(output / "trials.csv", index=False)
    summary = raw.groupby(METHOD_COLUMNS, as_index=False).agg(
        sessions=("date", "nunique"),
        mean_completion=("completion_rate", "mean"),
        mean_shortfall_bps=("implementation_shortfall_bps", "mean"),
        mean_vwap_slippage_bps=("vwap_slippage_bps", "mean"),
    )
    summary.to_csv(output / "summary.csv", index=False)
    (output / "sample_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def base_method_summary(raw: pd.DataFrame) -> pd.DataFrame:
    return raw.loc[raw["cost_scenario"].eq("base")].groupby("method").agg(
        evaluations=("completion_rate", "size"),
        completion=("completion_rate", "mean"),
        shortfall_bps=("implementation_shortfall_bps", "mean"),
        vwap_slippage_bps=("vwap_slippage_bps", "mean"),
    )


def compare_filters(complete: pd.DataFrame, legacy: pd.DataFrame) -> pd.DataFrame:
    """Compare base costs across all ticker/session/size/cap combinations, lower cost first."""
    a, b = base_method_summary(complete), base_method_summary(legacy)
    for metric in ("shortfall_bps", "vwap_slippage_bps"):
        a[f"{metric}_rank"] = a[metric].rank(method="min")
        b[f"{metric}_rank"] = b[metric].rank(method="min")
    return a.add_prefix("complete_").join(b.add_prefix("legacy_")).rename_axis("method")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--compare-coverage", action="store_true", help="also rerun the prior 300-bar filter")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    paths = sample_paths(args.data_dir)
    complete, metadata = evaluate(paths, REGULAR_MINUTES)
    write_results(complete, metadata, args.output_dir)
    print(f"Complete sessions: {len(complete)} evaluations across {len(metadata)} equities")
    print(base_method_summary(complete).to_string(float_format=lambda x: f"{x:.4f}"))
    if args.compare_coverage:
        legacy, legacy_metadata = evaluate(paths, LEGACY_MIN_BARS)
        write_results(legacy, legacy_metadata, args.output_dir / "legacy_300")
        comparison = compare_filters(complete, legacy)
        comparison.to_csv(args.output_dir / "coverage_comparison.csv")
        print("\nComplete vs legacy session filters (base costs)")
        print(comparison.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
