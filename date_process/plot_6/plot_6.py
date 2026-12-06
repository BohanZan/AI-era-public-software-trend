"""Plot 6: star distribution of new repositories, by creation month: level, poverty and inequality together.

Why not the Gini coefficient alone: the Gini is scale-free. A cohort in which every project has 3 stars and a
cohort in which every project has 3,000 stars have the same Gini (0). A low Gini therefore means fairness only
when the level is high; at a low level it means common poverty. The figure shows three quantities per cohort:
- level: median (P50) and P90 stars per project, with the P25-P75 range (log scale);
- poverty: share of projects with at most 10 stars (the bucket boundary used in plot 5);
- inequality: Gini coefficient with a 95% interval (linear), read only together with the two rows above.
Reading: common prosperity = median and P90 rise while the low-star share falls; common poverty = median
stays low and the low-star share stays high, even if the Gini is low; concentration = P90 rises while the
median stays low and the Gini rises.

Population: repositories of github-repos-metadata-40M with a creation time and at least one star (watchers_count
>= 1). The dataset has no star value for the others, so zero-star projects are not in this population; plots 2.1
and 5 include them. Its coverage comes mainly from GH Archive pull-request events (window ends 2025-07-23), so
repositories without any pull request are generally missing. The final complete month of the window (2025-06) is
cut: its cohort is the youngest at the snapshot. Cohorts younger than about a year at the snapshot have had little
time to accumulate stars, so every series also carries an age effect.

Gini of ascending stars x_1..x_n: G = 2 * sum(i * x_i) / (n * sum(x)) - (n + 1) / n.
Uncertainty: 95% percentile bootstrap interval per cohort (500 resamples with replacement). The quantiles and the
low-star share are exact values of the cohort; at these sample sizes their sampling error is below 0.5 points.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import common  # noqa: E402

SHARDS = [f"full-{i:05d}-of-00006.parquet" for i in range(6)]
PAIRS_FILE = common.CACHE / "plot_6_pairs.parquet"
REPS = 500
LOW_STARS = 10  # "at most 10 stars": the bucket boundary of plot 5
LAST_COHORT = (pd.Period(common.DATA_LAST_MONTH, freq="M") - 1).strftime("%Y-%m")  # 2025-05
TEXT = {
    "zh": {
        "median": "中位数（P50）",
        "iqr": "P25–P75 范围",
        "p90": "P90",
        "stars_y": "每个项目的 Star 数（对数坐标）",
        "share": "至多 10 颗 Star 的项目占比",
        "share_y": "低星项目占比（%）",
        "gini": "Gini 系数",
        "band": "95% 置信区间",
        "gini_y": "Gini 系数（越高越不平等）",
        "x": "仓库创建时间",
    },
    "en": {
        "median": "Median (P50)",
        "iqr": "P25–P75 range",
        "p90": "P90",
        "stars_y": "Stars per project (log scale)",
        "share": "Projects with at most 10 stars",
        "share_y": "Share of low-star projects (%)",
        "gini": "Gini coefficient",
        "band": "95% confidence interval",
        "gini_y": "Gini coefficient (higher = more unequal)",
        "x": "Repository creation time",
    },
}


def star_pairs() -> pd.DataFrame:
    """Cohort (year * 12 + month) and stars of every repository with a creation time and at least one star."""
    if PAIRS_FILE.exists():
        return pd.read_parquet(PAIRS_FILE)
    frames = []
    for shard in SHARDS:
        parquet = pq.ParquetFile(common.hf_parquet(shard))
        for batch in parquet.iter_batches(batch_size=1_000_000, columns=["created_at", "watchers_count"]):
            frame = batch.to_pandas()
            created = pd.to_datetime(frame["created_at"], format="%Y-%m-%dT%H:%M:%SZ", errors="coerce")
            keep = created.notna() & frame["watchers_count"].ge(1)
            frames.append(
                pd.DataFrame(
                    {
                        "cohort": (created[keep].dt.year * 12 + created[keep].dt.month).to_numpy(),
                        "stars": frame.loc[keep, "watchers_count"].to_numpy(dtype="float64"),
                    }
                )
            )
        print(f"read {shard}", flush=True)
    pairs = pd.concat(frames, ignore_index=True)
    PAIRS_FILE.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(PAIRS_FILE, index=False)
    return pairs


def gini_sorted(x: np.ndarray) -> float:
    """Gini coefficient of values sorted in ascending order."""
    n = x.size
    return 2.0 * np.sum(np.arange(1, n + 1) * x) / (n * np.sum(x)) - (n + 1) / n


def bootstrap_gini(x: np.ndarray, rng: np.random.Generator, reps: int) -> np.ndarray:
    """Gini of bootstrap resamples. Repeating each sorted value by its resample count keeps the array sorted."""
    n = x.size
    draws = np.empty(reps)
    for r in range(reps):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        draws[r] = gini_sorted(np.repeat(x, counts))
    return draws


def cohort_table(pairs: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(common.BOOT_SEED)
    pairs = pairs.sort_values(["cohort", "stars"], kind="stable")
    rows = []
    for cohort, group in pairs.groupby("cohort", sort=True):
        month = f"{(cohort - 1) // 12}-{(cohort - 1) % 12 + 1:02d}"
        if not common.FIRST_MONTH <= month <= LAST_COHORT:
            continue
        x = group["stars"].to_numpy(dtype="float64")
        p25, p50, p75, p90 = np.percentile(x, [25, 50, 75, 90])
        low, high = np.percentile(bootstrap_gini(x, rng, REPS), [2.5, 97.5])
        rows.append(
            {
                "month": month,
                "n_repos": x.size,
                "p25_stars": p25,
                "median_stars": p50,
                "p75_stars": p75,
                "p90_stars": p90,
                "low_star_share_pct": 100.0 * np.mean(x <= LOW_STARS),
                "gini": gini_sorted(x),
                "gini_low": low,
                "gini_high": high,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    table = cohort_table(star_pairs())
    table.to_csv(common.RESULTS / "plot_6_data.csv", index=False)
    x = common.month_starts(list(table["month"]))
    lower = np.floor(table["gini_low"].min() * 100 - 0.5) / 100
    upper = min(np.ceil(table["gini_high"].max() * 100 + 0.5) / 100, 1.0)
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = TEXT[lang]
        fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(15, 22), sharex=True)
        top.fill_between(
            x, table["p25_stars"], table["p75_stars"], color=common.BAND_COLOR, alpha=0.6, lw=0, label=text["iqr"]
        )
        top.plot(x, table["median_stars"], lw=3, color=common.LINE_COLOR, label=text["median"])
        top.plot(x, table["p90_stars"], lw=2.5, ls="--", color=common.SECOND_COLOR, label=text["p90"])
        top.set_ylabel(text["stars_y"])
        middle.plot(x, table["low_star_share_pct"], lw=3, color=common.THIRD_COLOR, label=text["share"])
        middle.set_ylabel(text["share_y"])
        bottom.fill_between(
            x, table["gini_low"], table["gini_high"], color=common.BAND_COLOR, alpha=0.6, lw=0, label=text["band"]
        )
        bottom.plot(x, table["gini"], lw=3, color=common.LINE_COLOR, label=text["gini"])
        bottom.set_ylabel(text["gini_y"])
        bottom.set_xlabel(text["x"])
        common.finish_time_axis(top, x, log_y=True, names_position="above")
        common.finish_time_axis(middle, x, log_y=False, names=False)
        common.finish_time_axis(bottom, x, log_y=False, names=False)
        share = table["low_star_share_pct"]
        middle.set_ylim(np.floor(share.min() / 5) * 5 - 5, np.ceil(share.max() / 5) * 5)  # zoomed to the data
        bottom.set_ylim(lower, upper)
        common.legend_above(top, extra=(common.event_handle(lang),))
        common.legend_above(middle)
        common.legend_above(bottom)
        common.save(fig, "plot_6", lang)


if __name__ == "__main__":
    main()
