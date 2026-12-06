"""Plot 4: time for repositories to reach 100 stars within six months of creation (age-matched design).

Data: data/plot_4_age_repos.csv, collected by plot_4_age.py (run that first). The collection samples, for each creation
quarter 2018Q1..2025Q3, repositories that hold at least 100 stars and were created on sampled days, and reads each one's
stargazer history. Every quarter is observed over the same window of WINDOW_DAYS after creation, so younger cohorts are
not disadvantaged by having less time to gain stars.

Figure: median days to 100 stars per creation quarter, band = +-1 standard deviation (variance = SD squared), over the
repositories that reach 100 stars within the window. The table results/plot_4_age_data.csv also gives the share that
reaches the threshold, the mean, the variance and the sample sizes per quarter.

Selection, stated in REPORT.md: the population is conditioned on holding at least 100 stars at collection time. The
unconditional share of each cohort with at least 100 stars is in data/plot_4_cohort_shares.csv.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common  # noqa: E402
import plot_4_age as age  # noqa: E402

TEXT = {
    "zh": {
        "median": "中位数",
        "band": "±1 标准差",
        "y": "达到 100 星所需天数",
        "x": "仓库创建季度",
    },
    "en": {
        "median": "Median",
        "band": "±1 SD",
        "y": "Days to reach 100 stars",
        "x": "Repository creation quarter",
    },
}


def draw(table: pd.DataFrame) -> None:
    x = pd.PeriodIndex(table["quarter"], freq="Q").to_timestamp()
    median = table["median_days"].to_numpy(dtype=float)
    sd = table["sd_days"].to_numpy(dtype=float)
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = TEXT[lang]
        fig, ax = plt.subplots(figsize=(15, 9))
        ax.fill_between(
            x, np.maximum(median - sd, 0.0), median + sd,
            color=common.BAND_COLOR, alpha=0.6, lw=0, label=text["band"],
        )
        ax.plot(x, median, lw=3, color=common.LINE_COLOR, marker="o", ms=8, label=text["median"])
        ax.set_ylabel(text["y"])
        ax.set_xlabel(text["x"])
        common.finish_time_axis(ax, x, log_y=False, names_position="above")
        ax.set_ylim(bottom=0)
        common.legend_above(ax, extra=(common.event_handle(lang),))
        common.save(fig, "plot_4", lang)


def main() -> None:
    repos = pd.read_csv(age.REPOS_FILE, dtype={"quarter": str, "full_name": str, "status": str})
    table = age.summarize(repos)
    print(table.round(1).to_string(index=False), flush=True)
    draw(table)


if __name__ == "__main__":
    main()
