"""Per-defect and per-strength QWK (fresh code, mean of 3 seeds) of the A / B / C / C_oracle graders, plus the
degraded-without-occlusion subset and the clean C_shuffled score, for the report's per-defect grading table.
Reads runs/grading/<run>/metrics.csv (written by evaluate_grading.py); writes results/report_tables/grading_per_defect.csv.
Usage (from the project root): python grading/report_defect_tables.py
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {"NC DenseNet121": "nuclear_cataract_grade",
        "SUSTech DenseNet121 concat": "sustech_sysu_category",
        "SUSTech DenseNet121 token": "sustech_sysu_category_token",
        "NC VisionFM-ft": "nuclear_cataract_grade_visionfm_ft",
        "SUSTech VisionFM-ft": "sustech_sysu_category_visionfm_ft",
        "NC VisionFM frozen": "nuclear_cataract_grade_visionfm",
        "SUSTech VisionFM frozen": "sustech_sysu_category_visionfm"}
D = ["defocus_blur", "motion_blur", "overexposure", "underexposure", "uneven_illumination", "haze", "glare",
     "occlusion", "noise"]
SUBSETS = (["clean", "clean_screened", "clean_flagged", "degraded", "degraded_no_occlusion"] + [f"defect={d}" for d in D]
           + [f"strength={s}" for s in ["0.2", "0.4", "0.6", "0.8", "1"]])


def main():
    rows = []
    for name, run in RUNS.items():
        m = pd.read_csv(os.path.join(ROOT, "runs", "grading", run, "metrics.csv"))
        m = m[(m.metric == "qwk") & m.subset.isin(SUBSETS)]
        t = m.pivot(index="subset", columns="condition", values="mean").reindex(SUBSETS)
        t.insert(0, "grader", name)
        rows.append(t.reset_index())
    out = pd.concat(rows)
    os.makedirs(os.path.join(ROOT, "results", "report_tables"), exist_ok=True)
    out.to_csv(os.path.join(ROOT, "results", "report_tables", "grading_per_defect.csv"), index=False,
               float_format="%.3f")
    print(out.to_string())


if __name__ == "__main__":
    main()
