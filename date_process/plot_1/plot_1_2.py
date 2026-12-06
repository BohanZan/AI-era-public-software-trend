"""Plot 1.2: commits and changed lines of famous public repositories, per calendar month (UTC).

Repositories (default branch): torvalds/linux, python/cpython, golang/go, kubernetes/kubernetes, facebook/react.
Window: 2018-01 to 2026-10 (README time range; the last month is cut as in the other plots).

- commits: every commit of the default branch, merge commits included (what `git rev-list --count` counts).
  Exact for all five repositories: the monthly totalCount of the history window.
- lines: additions + deletions of the non-merge commits (what `git log --numstat` counts: git shows no diff for a
  merge commit by default). GitHub reports a merge commit against its first parent, so its lines repeat the changes
  of the merged branch. Counting merges would count that work twice: in 2024-05 merge commits carried 49.6% of the
  lines of Kubernetes, and on 2024-05-28 99.6% of the lines of Linux.

Source: GitHub GraphQL API, history of the default branch, 100 commits per request (one rate-limit point each).
The REST statistics endpoints are not used: code_frequency answers 422 above 10,000 commits, and for React
stats/contributors reported zero added and zero deleted lines.

- Exhaustive repositories (CPython, Go, Kubernetes, React): every commit is read once and counted in the month of its
  committed date. React's commit total equals its REST count (21,831). On React, six month windows and six day
  windows matched the exhaustive walk exactly (commit counts, and the line totals of the day windows).
- Linux (about 1.4 million commits, too many to read in reasonable time):
  - commits per month: exact (monthly totalCount);
  - lines per month: estimated from DAYS_PER_MONTH random days per month (fixed seed). Every commit of the sampled
    days is read: the month's lines = days in month x mean non-merge lines of the sampled days. The 95% interval is
    the t-interval of the sampled days. Where its lower bound falls below 1% of the estimate, the drawn band stops at
    1% (log axis); the data table keeps the unclipped bound.
  - A check on October 2026 found the 31 day windows 27 commits short of the month window (0.25%). The cause is not
    determined; the same check on React showed no difference.

GitHub may report a commit's additions or deletions as unavailable (SERVICE_UNAVAILABLE). Such a value is never
treated as zero: the commit is counted as unknown, and a month or day with unknown lines is left empty.

Scale: log (deci-log). Uncertainty bands only where values are estimated (Linux lines).
"""

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import common  # noqa: E402

REPOS = [
    # (owner/name, label, method, colour)
    ("torvalds/linux", "Linux", "sampled", common.LINE_COLOR),
    ("python/cpython", "CPython", "exhaustive", common.SECOND_COLOR),
    ("golang/go", "Go", "exhaustive", common.THIRD_COLOR),
    ("kubernetes/kubernetes", "Kubernetes", "exhaustive", "#7030a0"),
    ("facebook/react", "React", "exhaustive", "#bf9000"),
]
DAYS_PER_MONTH = 5
DAY_WORKERS = 6  # concurrent Linux requests; each one walks the history back from HEAD
T_CRITICAL = {5: 2.7764451051977987}  # two-sided 95% for 4 degrees of freedom
SEED = 20261205
MONTHS = common.months(common.FIRST_MONTH, common.LAST_MONTH)
CACHE = common.CACHE / "plot_1_2"
TOTAL_COLUMNS = ["month", "days", "commits"]
COMMIT_COLUMNS = ["oid", "committedDate", "additions", "deletions", "parents"]
DAY_COLUMNS = ["month", "day", "commits", "merges", "additions", "deletions", "unknown", "pages"]
HISTORY_QUERY = """
query($owner: String!, $name: String!, $since: GitTimestamp, $until: GitTimestamp, $first: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef { target { ... on Commit {
      history(since: $since, until: $until, first: $first, after: $after) {
        totalCount
        pageInfo { hasNextPage endCursor }
        nodes { oid committedDate additions deletions parents(first: 1) { totalCount } }
      }
    } } }
  }
}
"""
TEXT = {
    "zh": {
        "commits": "每月提交数（含合并提交，对数坐标）",
        "lines": "每月增删行数（不含合并，对数）",
        "band": "Linux 增删行估计值的 95% 置信区间",
        "x": "时间",
    },
    "en": {
        "commits": "Commits per month, merges included (log scale)",
        "lines": "Lines per month, merges excluded (log)",
        "band": "Linux lines: 95% confidence interval (sampled days)",
        "x": "Time",
    },
}


def history(owner: str, name: str, since: str | None = None, until: str | None = None, after: str | None = None, first: int = 100) -> dict:
    data = common.github_graphql(
        HISTORY_QUERY,
        {"owner": owner, "name": name, "since": since, "until": until, "first": first, "after": after},
    )
    return data["repository"]["defaultBranchRef"]["target"]["history"]


def month_bounds(label: str) -> tuple[str, str]:
    period = pd.Period(label, freq="M")
    return f"{period.start_time:%Y-%m-%dT%H:%M:%SZ}", f"{period.end_time:%Y-%m-%dT%H:%M:%SZ}"


# --------------------------------------------------------------------------- exhaustive repositories
def commit_row(node: dict) -> dict:
    return {
        "oid": node["oid"],
        "committedDate": node["committedDate"],
        "additions": node["additions"],
        "deletions": node["deletions"],
        "parents": node["parents"]["totalCount"],
    }


def collect_all_commits(owner: str, name: str, label: str) -> None:
    """Read every commit of the default branch into CACHE/<label>_commits.csv, one page at a time.

    A cursor is saved after each page. If the run stops, the next run resumes after the last saved cursor;
    a page appended just before a stop is fetched again and removed by oid when the table is read.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    rows_path = CACHE / f"{label}_commits.csv"
    cursor_path = CACHE / f"{label}_cursor.txt"
    done_path = CACHE / f"{label}_done.txt"
    if done_path.exists():
        return
    after = cursor_path.read_text(encoding="utf-8").strip() if cursor_path.exists() else ""
    if not after:
        rows_path.unlink(missing_ok=True)  # no cursor saved yet: start again from the newest commit
    pages = 0
    while True:
        page = history(owner, name, after=after or None)
        if page["nodes"]:
            rows = [commit_row(node) for node in page["nodes"]]
            pd.DataFrame(rows, columns=COMMIT_COLUMNS).to_csv(rows_path, mode="a", header=not rows_path.exists(), index=False)
        pages += 1
        if pages % 100 == 0:
            print(f"{label}: {pages} pages read", flush=True)
        if not page["pageInfo"]["hasNextPage"]:
            done_path.write_text("done", encoding="utf-8")
            print(f"{label}: complete after {pages} pages", flush=True)
            return
        after = page["pageInfo"]["endCursor"]
        cursor_path.write_text(after, encoding="utf-8")


def summarize_all_commits(label: str) -> pd.DataFrame:
    commits = pd.read_csv(CACHE / f"{label}_commits.csv").drop_duplicates("oid")
    commits["month"] = commits["committedDate"].str[:7]
    merge = commits["parents"].to_numpy() > 1
    known = commits["additions"].notna().to_numpy() & commits["deletions"].notna().to_numpy()
    changed = np.where(known, (commits["additions"] + commits["deletions"]).to_numpy(), 0.0)
    commits["lines"] = np.where(merge, 0.0, changed)
    commits["unknown"] = (~merge & ~known).astype(int)
    grouped = commits.groupby("month").agg(commits=("oid", "size"), lines=("lines", "sum"), unknown=("unknown", "sum"))
    grouped = grouped.reindex(MONTHS, fill_value=0)
    lines = grouped["lines"].where(grouped["unknown"] == 0)  # a month with unknown lines stays empty
    return pd.DataFrame(
        {
            "month": MONTHS,
            "commits": grouped["commits"].to_numpy(dtype=float),
            "lines": lines.to_numpy(dtype=float),
            "lines_low": np.nan,
            "lines_high": np.nan,
            "method": "exact",
        }
    )


# --------------------------------------------------------------------------- Linux (sampled days)
def day_totals(owner: str, name: str, day: str) -> dict:
    """Commits, merge commits, additions and deletions of non-merge commits, and unknown values, of one UTC day."""
    since, until = f"{day}T00:00:00Z", f"{day}T23:59:59Z"
    after, commits, merges, additions, deletions, unknown, pages = None, 0, 0, 0, 0, 0, 0
    while True:
        page = history(owner, name, since=since, until=until, after=after)
        for node in page["nodes"]:
            commits += 1
            if node["parents"]["totalCount"] > 1:
                merges += 1
            elif node["additions"] is None or node["deletions"] is None:
                unknown += 1
            else:
                additions += node["additions"]
                deletions += node["deletions"]
        pages += 1
        if not page["pageInfo"]["hasNextPage"]:
            return {
                "commits": commits,
                "merges": merges,
                "additions": additions,
                "deletions": deletions,
                "unknown": unknown,
                "pages": pages,
            }
        after = page["pageInfo"]["endCursor"]


def collect_sampled_linux(owner: str, name: str, months: list[str]) -> None:
    """Monthly commit totals (exact) and the exact totals of DAYS_PER_MONTH random days per month.

    Requests run DAY_WORKERS at a time. Rows are written by this thread only, as each request completes, so a
    stop loses at most the requests in flight; finished rows are kept and the next run requests only the rest.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    totals_path = CACHE / "linux_month_totals.csv"
    days_path = CACHE / "linux_sampled_days.csv"
    done_totals = set(pd.read_csv(totals_path, dtype={"month": str})["month"]) if totals_path.exists() else set()
    done_days: set[tuple[str, int]] = set()
    if days_path.exists():
        saved = pd.read_csv(days_path, dtype={"month": str})
        done_days = {(month, int(day)) for month, day in zip(saved["month"], saved["day"])}
    tasks = []
    for index, label in enumerate(months):
        period = pd.Period(label, freq="M")
        if label not in done_totals:
            tasks.append(("total", label, 0))
        rng = np.random.default_rng(SEED + index)  # the same days are drawn on every run
        chosen = sorted(
            int(day) for day in rng.choice(np.arange(1, period.days_in_month + 1), size=DAYS_PER_MONTH, replace=False)
        )
        for day in chosen:
            if (label, day) not in done_days:
                tasks.append(("day", label, day))
    with ThreadPoolExecutor(max_workers=DAY_WORKERS) as pool:
        futures = {}
        for kind, label, day in tasks:
            if kind == "total":
                since, until = month_bounds(label)
                futures[pool.submit(history, owner, name, since, until, None, 1)] = (kind, label, day)
            else:
                futures[pool.submit(day_totals, owner, name, f"{label}-{day:02d}")] = (kind, label, day)
        for future in as_completed(futures):
            kind, label, day = futures[future]
            if kind == "total":
                total = future.result()["totalCount"]
                days_in_month = pd.Period(label, freq="M").days_in_month
                common.append_row(totals_path, {"month": label, "days": days_in_month, "commits": total}, TOTAL_COLUMNS)
            else:
                result = future.result()
                common.append_row(days_path, {"month": label, "day": day, **result}, DAY_COLUMNS)
                print(f"Linux {label}-{day:02d}: {result['commits']} commits, {result['merges']} merges", flush=True)


def summarize_sampled_linux() -> pd.DataFrame:
    totals = pd.read_csv(CACHE / "linux_month_totals.csv", dtype={"month": str}).set_index("month")
    days = pd.read_csv(CACHE / "linux_sampled_days.csv", dtype={"month": str})
    days["lines"] = (days["additions"] + days["deletions"]).where(days["unknown"] == 0)
    rows = []
    for label in MONTHS:
        sample = days.loc[days["month"] == label, "lines"].to_numpy(dtype=float)
        if sample.size != DAYS_PER_MONTH:
            raise RuntimeError(f"Linux {label}: {sample.size} sampled days, expected {DAYS_PER_MONTH}")
        size = int(totals.loc[label, "days"])
        if np.isnan(sample).any():
            estimate = low = high = np.nan  # a sampled day has unknown lines: the month stays empty
        else:
            estimate = size * sample.mean()
            half = T_CRITICAL[DAYS_PER_MONTH] * size * sample.std(ddof=1) / np.sqrt(DAYS_PER_MONTH)
            low, high = estimate - half, estimate + half
        rows.append(
            {
                "month": label,
                "commits": float(totals.loc[label, "commits"]),
                "lines": estimate,
                "lines_low": low,
                "lines_high": high,
                "method": "sampled days",
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- output
def build_table() -> pd.DataFrame:
    frames = []
    for _owner_name, label, method, _colour in REPOS:
        part = summarize_sampled_linux() if method == "sampled" else summarize_all_commits(label)
        frames.append(part.assign(repo=label))
    columns = ["repo", "month", "commits", "lines", "lines_low", "lines_high", "method"]
    return pd.concat(frames, ignore_index=True)[columns]


def draw(table: pd.DataFrame) -> None:
    x = common.month_starts(MONTHS)
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = TEXT[lang]
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(15, 15), sharex=True)
        for _owner_name, label, method, colour in REPOS:
            part = table[table["repo"] == label].set_index("month").reindex(MONTHS)
            commits = part["commits"].astype(float).where(lambda s: s > 0)
            lines = part["lines"].astype(float).where(lambda s: s > 0)
            top.plot(x, commits, lw=3, color=colour, label=label)
            bottom.plot(x, lines, lw=3, color=colour, label=label)
            if method == "sampled":
                floor = 0.01 * part["lines"].astype(float)
                low = part["lines_low"].astype(float)
                low = low.where(low >= floor, floor)  # a bound below 1% of the estimate is drawn at 1%
                high = part["lines_high"].astype(float)
                bottom.fill_between(x, low, high, color=colour, alpha=0.2, lw=0, label=text["band"])
        top.set_ylabel(text["commits"])
        bottom.set_ylabel(text["lines"])
        bottom.set_xlabel(text["x"])
        for ax in (top, bottom):
            common.finish_time_axis(ax, x, log_y=True, names=ax is top)
        # one legend only, above the top panel: it names every series, the Linux band and the model releases
        band = Patch(facecolor=common.LINE_COLOR, alpha=0.2, edgecolor="none", label=text["band"])
        common.legend_above(top, extra=(band, common.event_handle(lang)))
        common.save(fig, "plot_1_2", lang)


def main() -> None:
    errors = []
    with ThreadPoolExecutor(max_workers=len(REPOS)) as pool:
        futures = {}
        for owner_name, label, method, _colour in REPOS:
            owner, name = owner_name.split("/")
            if method == "sampled":
                futures[pool.submit(collect_sampled_linux, owner, name, MONTHS)] = label
            else:
                futures[pool.submit(collect_all_commits, owner, name, label)] = label
        for future in as_completed(futures):  # every repository runs to its end; a failure is reported afterwards
            try:
                future.result()
            except Exception as err:  # noqa: BLE001
                errors.append(f"{futures[future]}: {err!r}")
    if errors:
        raise RuntimeError("; ".join(errors))
    table = build_table()
    table.to_csv(common.RESULTS / "plot_1_2_data.csv", index=False)
    draw(table)


if __name__ == "__main__":
    main()
