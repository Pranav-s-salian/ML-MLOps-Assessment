import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import csv

def parse_args():
    parser = argparse.ArgumentParser(description="MLOps Signal Pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to write metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to write log file")
    return parser.parse_args()

def setup_logging(log_file: str) -> logging.Logger:
    
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # --- file handler ---
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)

    # --- console handler ---
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ─────────────────────────────────────────────
# STEP 3: Write metrics JSON (success OR error)
# ─────────────────────────────────────────────
def write_metrics(output_path: str, payload: dict):
    """Always writes metrics – even on failure."""
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


# ─────────────────────────────────────────────
# STEP 4: Load and validate YAML config
# ─────────────────────────────────────────────
def load_config(config_path: str, logger: logging.Logger) -> dict:
    
    logger.info(f"Loading config from: {config_path}")

    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping.")

    required_keys = ["seed", "window", "version"]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    # Type-check important fields
    if not isinstance(config["seed"], int):
        raise ValueError("'seed' must be an integer.")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError("'window' must be a positive integer.")

    logger.info(
        f"Config loaded — seed={config['seed']}, "
        f"window={config['window']}, version={config['version']}"
    )
    return config


# ─────────────────────────────────────────────
# STEP 5: Load and validate CSV dataset
# ─────────────────────────────────────────────
def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    
    logger.info(f"Loading dataset from: {input_path}")

    if not Path(input_path).exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        # First attempt — handles normally quoted CSVs
        df = pd.read_csv(input_path, quotechar='"', skipinitialspace=True)

        # If entire row got read as one column, the file uses QUOTE_ALL style
        # Strip the outer quotes from every cell and re-parse
        if len(df.columns) == 1:
            logger.debug("Single-column parse detected — stripping outer quotes and re-parsing.")
            from io import StringIO
            with open(input_path, "r", encoding="utf-8") as f:
                raw = f.read()
            cleaned = raw.replace('"', '')   # remove all wrapping quotes
            df = pd.read_csv(StringIO(cleaned))

    except Exception as e:
        raise ValueError(f"Could not parse CSV: {e}")

    if df.empty:
        raise ValueError("Input CSV is empty (zero rows).")

    # Normalise column names — so 'Close' / 'CLOSE' / 'close' all work
    df.columns = [c.strip().lower() for c in df.columns]

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Drop rows where 'close' is NaN and warn
    before = len(df)
    df = df.dropna(subset=["close"])
    dropped = before - len(df)
    if dropped:
        logger.warning(f"Dropped {dropped} rows with NaN in 'close'.")

    logger.info(f"Dataset loaded — {len(df)} rows, {len(df.columns)} columns.")
    return df

# ─────────────────────────────────────────────
# STEP 6: Compute rolling mean
# ─────────────────────────────────────────────
def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    
    logger.info(f"Computing rolling mean with window={window} ...")
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window).mean()

    nan_count = df["rolling_mean"].isna().sum()
    logger.debug(f"Rolling mean computed. NaN rows (warm-up): {nan_count}")
    return df


# ─────────────────────────────────────────────
# STEP 7: Generate binary signal
# ─────────────────────────────────────────────
def generate_signal(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    
    logger.info("Generating binary signals ...")
    df = df.copy()

    # Only assign signal where rolling_mean is not NaN
    valid_mask = df["rolling_mean"].notna()
    df.loc[valid_mask, "signal"] = (
        df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]
    ).astype(int)

    # Rows without a rolling mean get NaN signal (excluded from rate calc)
    signal_count  = valid_mask.sum()
    ones           = int(df.loc[valid_mask, "signal"].sum())
    logger.info(
        f"Signals generated — valid rows: {signal_count}, "
        f"signal=1: {ones}, signal=0: {signal_count - ones}"
    )
    return df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    args   = parse_args()
    logger = setup_logging(args.log_file)

    logger.info("=" * 60)
    logger.info(f"JOB START — {datetime.utcnow().isoformat()}Z")
    logger.info("=" * 60)

    # Start the clock AFTER logging setup (measures pure processing time)
    start_time = time.time()

    # Partial error payload – version filled in once config loads
    error_payload = {"version": "unknown", "status": "error", "error_message": ""}

    try:
        # ── 1. Config ──────────────────────────────────────────────
        config = load_config(args.config, logger)
        error_payload["version"] = config["version"]

        # ── 2. Seed (determinism) ─────────────────────────────────
        np.random.seed(config["seed"])
        logger.info(f"Random seed set to {config['seed']} (deterministic run)")

        # ── 3. Dataset ────────────────────────────────────────────
        df = load_dataset(args.input, logger)

        # ── 4. Rolling mean ───────────────────────────────────────
        df = compute_rolling_mean(df, config["window"], logger)

        # ── 5. Signal ─────────────────────────────────────────────
        df = generate_signal(df, logger)

        # ── 6. Metrics ────────────────────────────────────────────
        valid_rows   = df["rolling_mean"].notna().sum()
        signal_rate  = float(df.loc[df["rolling_mean"].notna(), "signal"].mean())
        latency_ms   = int((time.time() - start_time) * 1000)

        metrics = {
            "version":        config["version"],
            "rows_processed": int(valid_rows),
            "metric":         "signal_rate",
            "value":          round(signal_rate, 4),
            "latency_ms":     latency_ms,
            "seed":           config["seed"],
            "status":         "success",
        }

        write_metrics(args.output, metrics)
        logger.info(f"Metrics written to {args.output}")
        logger.info(f"rows_processed={metrics['rows_processed']}, "
                    f"signal_rate={metrics['value']}, "
                    f"latency_ms={metrics['latency_ms']}ms")

        logger.info("=" * 60)
        logger.info("JOB END — status=success")
        logger.info("=" * 60)

        # Print final JSON to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        logger.error(f"Pipeline failed: {exc}", exc_info=True)

        error_payload["error_message"] = str(exc)
        write_metrics(args.output, error_payload)
        logger.info(f"Error metrics written to {args.output}")

        logger.info("=" * 60)
        logger.info("JOB END — status=error")
        logger.info("=" * 60)

        print(json.dumps(error_payload, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()