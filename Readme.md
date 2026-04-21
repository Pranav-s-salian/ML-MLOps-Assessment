# MLOps Signal Pipeline — T0 Assessment

A minimal MLOps-style batch job that reads OHLCV stock data, computes a rolling-mean signal, and writes structured metrics.

---

## Local Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pipeline
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

---

## Docker Build & Run

```bash
# Build the image
docker build -t mlops-task .

# Run the container (prints metrics JSON to stdout)
docker run --rm mlops-task
```

---

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.499,
  "latency_ms": 85,
  "seed": 42,
  "status": "success"
}
```

---

## Project Structure

```
.
├── run.py            # Main pipeline script
├── config.yaml       # Config (seed, window, version)
├── data.csv          # Input OHLCV dataset
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── README.md         # This file
├── metrics.json      # Sample success output
└── run.log           # Sample log output
```

---

## Config fields

| Key     | Type   | Description                    |
|---------|--------|--------------------------------|
| seed    | int    | NumPy random seed (reproducibility) |
| window  | int    | Rolling mean window size       |
| version | string | Pipeline version label         |