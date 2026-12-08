"""Regenerate data/sample_sales.csv and data/planted_truth.csv (seeded, identical every time)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from demand_forecasting import simulate_panel  # noqa: E402

if __name__ == "__main__":
    panel, truth = simulate_panel()
    panel.to_csv(os.path.join(ROOT, "data", "sample_sales.csv"), index=False)
    truth.to_csv(os.path.join(ROOT, "data", "planted_truth.csv"), index=False)
    print(f"wrote {len(panel)} rows for {panel['series_id'].nunique()} series")
