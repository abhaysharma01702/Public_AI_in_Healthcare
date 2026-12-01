"""Real check photos: AUROC per real defect type (and "any") for the five quality models, for the report.
Positives = the 30 real defective val / test photos (labels/real_check_set.csv); negatives = clean val / test photos.
Score = max of the outputs that match the type (qm.metrics.REAL_MAP); 1,000 bootstrap resamples, seed 14.
Reads runs/quality/<run>/predictions_real_check.csv; writes results/report_tables/real_check_per_type.csv.
Usage (from the project root): python quality/report_real_check.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "quality"))
from qm import metrics as QX  # noqa: E402

VALUES = ["defocus_blur", "motion_blur", "overexposure", "underexposure", "uneven_illumination", "haze", "glare",
          "occlusion", "noise"]
MODELS = {"v1": "kaggle_v1/densenet121_seed14", "v2": "ada_v2/densenet121_v2_ada", "D1": "ada_v3/densenet121_v3_ada",
          "D2": "mcf_densenet121_ada", "D3": "swin_t_ada"}


def main():
    rows = []
    for name, run in MODELS.items():
        df = pd.read_csv(os.path.join(ROOT, "runs", "quality", run, "predictions_real_check.csv"))
        r = QX.real_check_metrics(df, VALUES, bootstrap=1000, seed=14)
        r.insert(0, "model", name)
        rows.append(r)
    out = pd.concat(rows)
    os.makedirs(os.path.join(ROOT, "results", "report_tables"), exist_ok=True)
    out.to_csv(os.path.join(ROOT, "results", "report_tables", "real_check_per_type.csv"), index=False,
               float_format="%.3f")
    print(out.to_string())


if __name__ == "__main__":
    main()
