# RR Final Run

Extract R-R intervals from ECG parquet data using BioSPPy, and plot R-peak visualizations per strip.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Input

Provide a parquet file with columns:

- `episodeid`
- `stripnumber`
- `ecgstrip_timestamps`
- `ecgstrip_voltages`

Place it next to the script as `episode_analysis_output.parquet`, or pass `--input`.

## Run

```bash
python rr_final_run.py \
  --input episode_analysis_output.parquet \
  --output-dir ecg_visualizations \
  --output-parquet output-data/bsx_stj_episodes_biosppy_output.parquet
```

Plots are written under `ecg_visualizations/<episodeid>/stripN.png`.
