"""Plot 2.3: monthly new projects against the Epoch Capabilities Index (ECI) frontier (Epoch AI data).

Frontier of a month = best ECI of models released on or before its end.
The figure shows one point per frontier value (months sharing a value are averaged, error bar = +-1 SD across those
months), without the lowest frontier value, and a log-linear fit per series. The monthly data, the per-value means
and the fit statistics are written to results/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

import common  # noqa: E402

TEXT = {
    "zh": {
        "new": "新建项目",
        "star": "至少 1 颗 Star 的项目",
        "x": "Epoch 能力指数（ECI）前沿值",
        "y": "每月项目数（对数坐标）",
        "time": "时间（年）",
        "sd": "均值 ± 1 标准差",
        "fit": "拟合",
    },
    "en": {
        "new": "New projects",
        "star": "Projects with at least 1 star",
        "x": "Epoch Capabilities Index (ECI) frontier",
        "y": "Projects per month (log scale)",
        "time": "Time (year)",
        "sd": "Mean ± 1 SD",
        "fit": "fit",
    },
}


def main() -> None:
    counts = common.load_counts()
    _swe, eci = common.load_epoch_scores()
    labels = list(counts["month"])
    frontier = common.monthly_frontier(eci, labels)
    data = pd.DataFrame(
        {
            "month": labels,
            "frontier_eci": frontier.to_numpy(),
            "new_projects": counts["total"].to_numpy(),
            "projects_with_star": (counts["total"] - counts["stars_0"]).to_numpy(),
        }
    ).dropna(subset=["frontier_eci"])
    data.to_csv(common.RESULTS / "plot_2_3_data.csv", index=False)
    for lang in ("zh", "en"):
        means, fits = common.scatter_vs_index(data, "frontier_eci", TEXT[lang], "plot_2_3", lang)
    means.to_csv(common.RESULTS / "plot_2_3_means.csv", index=False)
    fits.to_csv(common.RESULTS / "plot_2_3_fit.csv", index=False)


if __name__ == "__main__":
    main()
