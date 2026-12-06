"""Plot 3: new projects with more than 100 stars and more than 1,000 stars, per month.

Top: monthly counts of the two groups. Bottom: their share of the month's new projects in percent. Both
panels are linear (deci-deci). The month totals are shown in plot 2.1. Counts come from the GitHub Search
API: exact totals, so the figure has no uncertainty band. The window ends with 2026-10 (common.LAST_MONTH).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import common  # noqa: E402

TEXT = {
    "zh": {
        "gt100": "Star > 100 的项目",
        "gt1000": "Star > 1000 的项目",
        "count_y": "每月项目数",
        "share_y": "占当月新建项目比例（%）",
        "x": "时间",
    },
    "en": {
        "gt100": "Projects with > 100 stars",
        "gt1000": "Projects with > 1,000 stars",
        "count_y": "Projects per month",
        "share_y": "Share of the month's new projects (%)",
        "x": "Time",
    },
}


def main() -> None:
    counts = common.load_counts()
    total = counts["total"]
    gt100 = counts["stars_101_1000"] + counts["stars_gt_1000"]
    gt1000 = counts["stars_gt_1000"]
    data = pd.DataFrame(
        {
            "month": counts["month"],
            "new_projects": total,
            "projects_gt100": gt100,
            "projects_gt1000": gt1000,
            "share_gt100_pct": gt100 / total * 100,
            "share_gt1000_pct": gt1000 / total * 100,
        }
    )
    data.to_csv(common.RESULTS / "plot_3_data.csv", index=False)
    x = common.month_starts(list(data["month"]))
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = TEXT[lang]
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(15, 15), sharex=True)
        top.plot(x, data["projects_gt100"], lw=3, color=common.SECOND_COLOR, label=text["gt100"])
        top.plot(x, data["projects_gt1000"], lw=3, color=common.THIRD_COLOR, label=text["gt1000"])
        bottom.plot(x, data["share_gt100_pct"], lw=3, color=common.SECOND_COLOR, label=text["gt100"])
        bottom.plot(x, data["share_gt1000_pct"], lw=3, color=common.THIRD_COLOR, label=text["gt1000"])
        top.set_ylabel(text["count_y"])
        bottom.set_ylabel(text["share_y"])
        bottom.set_xlabel(text["x"])
        for ax in (top, bottom):
            common.finish_time_axis(ax, x, log_y=False, names=ax is top, names_position="above")
            ax.set_ylim(bottom=0)
        common.legend_above(top, extra=(common.event_handle(lang),))
        common.save(fig, "plot_3", lang)


if __name__ == "__main__":
    main()
