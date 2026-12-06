"""Plot 2.1: new public GitHub projects and projects with at least one star, per month.

Counts come from the GitHub Search API for all non-fork repositories created in each month. They are
exact totals with no sampling error, so the figure has no uncertainty band. Axes: time (deci) against
projects per month (deci), both linear.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import common  # noqa: E402

TEXT = {
    "zh": {"new": "新建项目", "star": "至少 1 颗 Star 的项目", "y": "每月项目数", "x": "时间"},
    "en": {
        "new": "New projects",
        "star": "Projects with at least 1 star",
        "y": "Projects per month",
        "x": "Time",
    },
}


def main() -> None:
    counts = common.load_counts()
    data = pd.DataFrame(
        {
            "month": counts["month"],
            "new_projects": counts["total"],
            "projects_with_star": counts["total"] - counts["stars_0"],
        }
    )
    data.to_csv(common.RESULTS / "plot_2_1_data.csv", index=False)
    x = common.month_starts(list(data["month"]))
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = TEXT[lang]
        fig, ax = plt.subplots(figsize=(15, 8))
        ax.plot(x, data["new_projects"], lw=3, color=common.LINE_COLOR, label=text["new"])
        ax.plot(x, data["projects_with_star"], lw=3, color=common.SECOND_COLOR, label=text["star"])
        ax.set_xlabel(text["x"])
        ax.set_ylabel(text["y"])
        ax.phase_box = True  # translucent white under the model-release names, so they stay legible over the curves
        common.finish_time_axis(ax, x, log_y=False)
        ax.set_ylim(bottom=0)
        common.legend_above(ax, extra=(common.event_handle(lang),))
        common.save(fig, "plot_2_1", lang)


if __name__ == "__main__":
    main()
