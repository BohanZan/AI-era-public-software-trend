"""Plot 4: time for celebrity repositories to reach 10,000 stars, among those that do so within six months.

Celebrity repository: not a fork, at least 10,000 stars when collected (2026-12-05). The list comes from the GitHub
Search API, one query per creation month (the search cap is 1,000 results).

Fast repository: reaches 10,000 stars within WINDOW_DAYS (183, six months) of its creation. Time to 10,000 stars
comes from GET /repos/{owner}/{repo}/stargazers/history: weekly counts of the stars still held, newest page first,
with Sunday-first daily counts inside each week. The pages are walked from the oldest (creation) page forward; the
arrival day is the day inside the week where the cumulative count reaches 10,000. Resolution is one day. The walk
stops at the end of the window, so a repository that reaches 10,000 later is recorded as not reached (NaN).

Cut-off: OBSERVED_UNTIL = 2026-06-05, six months before collection. Creation quarters are complete up to 2025Q3, so
every repository in the population has its full six-month window before the cut-off. 2025Q4 is excluded (partial).

Statistic per creation quarter, over the fast repositories only: median and sample variance (ddof = 1, days^2) of the
time to 10,000 stars. The figure shows the median with a band of +-1 standard deviation (variance = SD^2).
Selection: the list holds only repositories with at least 10,000 stars at collection, so a repository that reached
the threshold but has since fallen below it, or was deleted, is absent. Fast share and population counts are in the
data table so the selection can be read beside the statistics.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from git_miner.api.client import GitHubAPIClient  # noqa: E402

import common  # noqa: E402

THRESHOLD = 10_000
WINDOW_DAYS = 183  # six months
OBSERVED_UNTIL = pd.Timestamp("2026-06-05")  # collection date (2026-12-05 UTC) minus six months
LAST_QUARTER = "2025Q3"  # last complete creation quarter whose six-month window ends before the cut-off
LIST_FILE = common.DATA / "plot_4_celebrities.csv"
HISTORY_FILE = common.DATA / "plot_4_history.csv"
HISTORY_COLUMNS = ["full_name", "created_at", "quarter", "stars_now", "reached_utc", "days_to_10k"]
HISTORY_URL = "https://api.github.com/repos/{name}/stargazers/history"
TEXT = {
    "zh": {
        "median": "中位数（6 个月内达到者）",
        "band": "± 1 标准差（方差 = 标准差的平方）",
        "y": "达到 1 万星所需天数",
        "x": "仓库创建时间（季度）",
    },
    "en": {
        "median": "Median (repositories reaching it within 6 months)",
        "band": "± 1 standard deviation (variance = SD²)",
        "y": "Days to reach 10,000 stars",
        "x": "Repository creation quarter",
    },
}


async def _list_celebrities() -> pd.DataFrame:
    rows = []
    async with GitHubAPIClient(token=common.github_token()) as client:
        for label in common.months():
            query = f"fork:false stars:>={THRESHOLD} {common.created_range(label)}"
            first = await common.search_page(client, query, page=1)
            total = first["total_count"]
            if total > 1000:
                raise RuntimeError(f"{label}: {total} results exceed the 1000-result search cap")
            items = list(first["items"])
            for number in range(2, (total + 99) // 100 + 1):
                items.extend((await common.search_page(client, query, page=number))["items"])
            rows.extend(
                {"full_name": item["full_name"], "created_at": item["created_at"], "stars": item["stargazers_count"]}
                for item in items
            )
            print(f"{label}: {total} celebrity repositories", flush=True)
    return pd.DataFrame(rows)


def celebrities() -> pd.DataFrame:
    if not LIST_FILE.exists():
        common.DATA.mkdir(parents=True, exist_ok=True)
        asyncio.run(_list_celebrities()).to_csv(LIST_FILE, index=False)
    return pd.read_csv(LIST_FILE, dtype={"full_name": str})


def population(table: pd.DataFrame) -> pd.DataFrame:
    """Celebrity repositories created in complete quarters up to LAST_QUARTER (all six-month windows end before the cut-off)."""
    created = pd.to_datetime(table["created_at"], utc=True).dt.tz_localize(None)
    table = table.assign(created=created, quarter=created.dt.to_period("Q").astype(str))
    table = table[table["quarter"] <= LAST_QUARTER]
    assert (table["created"] + pd.Timedelta(days=WINDOW_DAYS) <= OBSERVED_UNTIL).all()
    return table.reset_index(drop=True)


def time_to_threshold(name: str, created: pd.Timestamp) -> float | None:
    """Days from creation to THRESHOLD stars, if reached within WINDOW_DAYS; None otherwise (or if unavailable)."""
    url = HISTORY_URL.format(name=name)
    deadline = created + pd.Timedelta(days=WINDOW_DAYS)
    first = common.rest_get(url, params={"per_page": 30, "page": 1})
    if first.status_code != 200:
        return None
    held = 0
    for number in range(common.last_page(first.headers.get("Link", "")), 0, -1):  # creation week first
        response = first if number == 1 else common.rest_get(url, params={"per_page": 30, "page": number})
        if response.status_code != 200:
            return None
        for week in reversed(response.json()):  # weeks are newest first inside a page
            week_start = pd.Timestamp(week["week"], unit="s")
            if week_start > deadline:
                return None  # the window is over; the threshold was not reached inside it
            if held + week["total"] >= THRESHOLD:
                needed = THRESHOLD - held
                counted = 0
                for offset, day_count in enumerate(week["days"]):  # Sunday first
                    counted += day_count
                    if counted >= needed:
                        reached = week_start + pd.Timedelta(days=offset)
                        if reached > deadline:
                            return None
                        return max((reached - created).total_seconds() / 86400, 0.0)  # day resolution may precede creation
                return None  # daily counts do not add up to the weekly total
            held += week["total"]
    return None


def collect(pop: pd.DataFrame) -> pd.DataFrame:
    done = set(pd.read_csv(HISTORY_FILE, dtype={"full_name": str})["full_name"]) if HISTORY_FILE.exists() else set()
    for row in pop.itertuples(index=False):
        if row.full_name in done:
            continue
        days = time_to_threshold(row.full_name, row.created)
        record = {
            "full_name": row.full_name,
            "created_at": row.created_at,
            "quarter": row.quarter,
            "stars_now": row.stars,
            "reached_utc": (row.created + pd.Timedelta(days=days)).date().isoformat() if days is not None else "",
            "days_to_10k": days,
        }
        common.append_row(HISTORY_FILE, record, HISTORY_COLUMNS)
        print(f"{row.full_name} {row.quarter} days={days}", flush=True)
    return pd.read_csv(HISTORY_FILE, dtype={"full_name": str, "quarter": str})


def summarize(pop: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    days = history.drop_duplicates("full_name", keep="last").set_index("full_name")["days_to_10k"]
    rows = []
    for quarter in sorted(pop["quarter"].unique()):
        names = pop.loc[pop["quarter"] == quarter, "full_name"]
        values = days.reindex(names).to_numpy(dtype=float)
        fast = values[(~np.isnan(values)) & (values <= WINDOW_DAYS)]
        rows.append(
            {
                "quarter": quarter,
                "n_population": len(names),
                "n_fast": int(fast.size),
                "fast_share_pct": 100.0 * fast.size / len(names),
                "median_days": float(np.median(fast)) if fast.size else np.nan,
                "variance_days2": float(np.var(fast, ddof=1)) if fast.size > 1 else np.nan,
                "sd_days": float(np.std(fast, ddof=1)) if fast.size > 1 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    pop = population(celebrities())
    history = collect(pop)
    table = summarize(pop, history)
    table.to_csv(common.RESULTS / "plot_4_data.csv", index=False)
    x = pd.PeriodIndex(table["quarter"], freq="Q").to_timestamp()
    median = table["median_days"].to_numpy(dtype=float)
    sd = table["sd_days"].to_numpy(dtype=float)
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = TEXT[lang]
        fig, ax = plt.subplots(figsize=(15, 8))
        ax.fill_between(x, np.maximum(median - sd, 0.0), median + sd, color=common.BAND_COLOR, alpha=0.6, lw=0, label=text["band"])
        ax.plot(x, median, lw=3, color=common.LINE_COLOR, marker="o", ms=8, label=text["median"])
        ax.set_ylabel(text["y"])
        ax.set_xlabel(text["x"])
        common.finish_time_axis(ax, x, log_y=False, names_position="above")
        ax.set_ylim(bottom=0)
        common.legend_above(ax, extra=(common.event_handle(lang),))
        common.save(fig, "plot_4", lang)


if __name__ == "__main__":
    main()
