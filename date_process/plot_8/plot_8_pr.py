"""Plot 8: monthly pull requests on GitHub against time.

Two series, both exact Search API totals (total_count, no sampling):
- PRs created: is:pr created:<month>, all public pull requests opened in the calendar month (UTC).
- PRs merged:  is:pr is:merged merged:<month>, pull requests merged in the calendar month (UTC).

A third series, created minus merged, is computed from the two totals (prs_diff in results/plot_8_data.csv). It is not
the number of open PRs: created counts by creation date and merged by merge date, so the difference mixes two cohorts
and is a monthly flow, not a stock. All 106 months are positive, so it shares the log axis.

Window: 2018-01 to 2026-10 (README time range; the last complete month of the study, as in the other plots).
Scale: time (deci) against PRs per month (log), like the other count plots.
Data: data/plot_8_pr_counts.csv (one row per month, resumable), results/plot_8_data.csv, results/plot_8_zh.png and
results/plot_8_en.png. Model releases are marked as in the other time plots.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

import common  # noqa: E402

SEARCH_URL = "https://api.github.com/search/issues"  # the issues endpoint covers pull requests with is:pr
COUNTS = common.DATA / "plot_8_pr_counts.csv"
COLUMNS = ["month", "prs_created", "prs_merged"]
TEXT = {
    "zh": {"created": "新建 PR", "merged": "已合并 PR", "diff": "新建减已合并", "y": "每月 PR 数", "x": "时间"},
    "en": {"created": "PRs created", "merged": "PRs merged", "diff": "Created minus merged", "y": "PRs per month", "x": "Time"},
}


def _headers() -> dict:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "github-trend-study"}
    token = common.github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def pr_total(query: str) -> int:
    """Exact total of a pull request search. Rate limits (30 search requests per minute) are waited out."""
    for attempt in range(8):
        response = requests.get(SEARCH_URL, headers=_headers(), params={"q": query, "per_page": 1}, timeout=60)
        if response.status_code == 200:
            time.sleep(2.2)
            body = response.json()
            if body.get("incomplete_results"):
                raise RuntimeError(f"incomplete results: {query}")
            return int(body["total_count"])
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"search failed: {query}")


def month_range(label: str) -> str:
    period = pd.Period(label, freq="M")
    return f"{period.start_time:%Y-%m-%d}..{period.end_time:%Y-%m-%d}"


def collect() -> pd.DataFrame:
    done = set(pd.read_csv(COUNTS, dtype={"month": str})["month"]) if COUNTS.exists() else set()
    for label in common.months(common.FIRST_MONTH, common.LAST_MONTH):
        if label in done:
            continue
        span = month_range(label)
        created = pr_total(f"is:pr created:{span}")
        merged = pr_total(f"is:pr is:merged merged:{span}")
        common.append_row(COUNTS, {"month": label, "prs_created": created, "prs_merged": merged}, COLUMNS)
        print(f"{label}: created {created:,}, merged {merged:,}", flush=True)
    return pd.read_csv(COUNTS, dtype={"month": str})


def draw(table: pd.DataFrame) -> None:
    x = common.month_starts(list(table["month"]))
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = TEXT[lang]
        fig, ax = plt.subplots(figsize=(15, 9))
        ax.plot(x, table["prs_created"].where(table["prs_created"] > 0), lw=3, color=common.LINE_COLOR, label=text["created"])
        ax.plot(x, table["prs_merged"].where(table["prs_merged"] > 0), lw=3, color=common.SECOND_COLOR, label=text["merged"])
        ax.plot(x, table["prs_diff"].where(table["prs_diff"] > 0), lw=3, ls="--", color=common.THIRD_COLOR, label=text["diff"])
        ax.set_ylabel(text["y"])
        ax.set_xlabel(text["x"])
        common.finish_time_axis(ax, x, log_y=True, names_position="above")
        common.legend_above(ax, extra=(common.event_handle(lang),))
        common.save(fig, "plot_8", lang)


def main() -> None:
    common.DATA.mkdir(parents=True, exist_ok=True)
    common.RESULTS.mkdir(parents=True, exist_ok=True)
    counts = collect()
    table = counts.sort_values("month").reset_index(drop=True)
    table["prs_diff"] = table["prs_created"] - table["prs_merged"]
    table.to_csv(common.RESULTS / "plot_8_data.csv", index=False)
    draw(table)
    print(table.tail(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
