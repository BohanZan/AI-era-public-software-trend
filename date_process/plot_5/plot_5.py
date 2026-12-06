"""Plot 5: layers of new projects by star count: 0, 1-10, 11-100, 101-1000 and >1000 stars.

One line per layer: number of new non-fork repositories created in each month (log scale). Counts come
from the GitHub Search API: exact totals, so the figure has no uncertainty band.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402

import common  # noqa: E402

LAYERS = [
    ("stars_0", "#7f7f7f"),
    ("stars_1_10", "#9ecae1"),
    ("stars_11_100", "#4292c6"),
    ("stars_101_1000", "#2171b5"),
    ("stars_gt_1000", "#08306b"),
]
TEXT = {
    "zh": {
        "names": ["0 Star", "1–10 Star", "11–100 Star", "101–1000 Star", ">1000 Star"],
        "y": "每月项目数（对数坐标）",
        "x": "时间",
    },
    "en": {
        "names": ["0 stars", "1–10 stars", "11–100 stars", "101–1000 stars", ">1000 stars"],
        "y": "Projects per month (log scale)",
        "x": "Time",
    },
}


def main() -> None:
    counts = common.load_counts()
    data = counts[["month", *[column for column, _ in LAYERS]]].copy()
    data.to_csv(common.RESULTS / "plot_5_data.csv", index=False)
    x = common.month_starts(list(data["month"]))
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = TEXT[lang]
        fig, ax = plt.subplots(figsize=(15, 8))
        for (column, color), name in zip(LAYERS, text["names"]):
            ax.plot(x, data[column], lw=3, color=color, label=name)
        ax.set_xlabel(text["x"])
        ax.set_ylabel(text["y"])
        common.finish_time_axis(ax, x, log_y=True, names_position="above")
        common.legend_above(ax, extra=(common.event_handle(lang),))
        common.save(fig, "plot_5", lang)


if __name__ == "__main__":
    main()
