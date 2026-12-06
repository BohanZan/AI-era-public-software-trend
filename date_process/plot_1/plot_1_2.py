"""Plot 1.2: commits and changed lines of famous public repositories and AI-era projects, per calendar month (UTC).

Repositories (default branch):
- exhaustive: CPython, Kubernetes, React, Codex (openai/codex, created 2025-04-13), Claude Code
  (anthropics/claude-code, 2025-02-22), OpenCode (anomalyco/opencode, 2025-04-30). Every commit is read once.
- sampled: Linux (torvalds/linux) and OpenClaw (openclaw/openclaw, created 2025-11-24).
Window: 2018-01 to 2026-10 (README time range; the last month is cut as in the other plots).

- commits: every commit of the default branch, merge commits included (what `git rev-list --count` counts).
  Monthly commit totals are exact for every repository: the totalCount of the monthly history window.
- lines: additions + deletions of the non-merge commits (what `git log --numstat` counts: git shows no diff for a
  merge commit by default). GitHub reports a merge commit against its first parent, so its lines repeat the changes
  of the merged branch. Counting merges would count that work twice: in 2024-05 merge commits carried 49.6% of the
  lines of Kubernetes, and on 2024-05-28 99.6% of the lines of Linux.

Source: GitHub GraphQL API, history of the default branch, 100 commits per request (one rate-limit point each).
The REST statistics endpoints are not used: code_frequency answers 422 above 10,000 commits, and for React
stats/contributors reported zero added and zero deleted lines.

- Exhaustive repositories: every commit is read once and counted in the month of its committed date. React's commit
  total equals its REST count (21,831).
- Sampled repositories (Linux, OpenClaw): commits per month are exact (monthly totalCount). Lines per month are
  estimated from DAYS_PER_MONTH random days per month (fixed seed). Every commit of the sampled days is read: the
  month's lines = days in month x mean non-merge lines of the sampled days. The 95% interval is the t-interval of the
  sampled days. Where its lower bound falls below 1% of the estimate, the drawn band stops at 1% (log axis); the data
  table keeps the unclipped bound. A month with no commits has exactly zero lines, so it needs no sampling error.
  A check on October 2026 found the Linux day windows 27 commits short of the month window (0.25%); the cause is not
  determined. On OpenClaw, the day windows of 2025-12 and 2026-06 summed exactly to the month totals.
  Why OpenClaw is sampled: an exhaustive walk of its history needs about 137,000 commits (roughly 1,400 pages at about
  11 pages per minute); the monthly-total plus sampled-day method reads about 530 days, each a few pages.

GitHub may report a commit's additions or deletions as unavailable (SERVICE_UNAVAILABLE), or return a null commit.
Such a commit is never treated as zero: it is counted as unknown, and a month or day with unknown lines is left empty.

Scale: log (deci-log). Uncertainty bands only where values are estimated (sampled repositories).
"""

import sys
import uuid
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
    ("kubernetes/kubernetes", "Kubernetes", "exhaustive", "#7030a0"),
    ("facebook/react", "React", "exhaustive", "#bf9000"),
    ("openai/codex", "Codex", "exhaustive", "#17becf"),
    ("anthropics/claude-code", "Claude Code", "exhaustive", "#d62728"),
    ("anomalyco/opencode", "OpenCode", "exhaustive", "#2ca02c"),
    ("openclaw/openclaw", "OpenClaw", "sampled", "#e377c2"),
]
SAMPLED = {label for _owner_name, label, method, _colour in REPOS if method == "sampled"}
DAYS_PER_MONTH = 15  # sampled days per month for the sampled repositories
BASE_DAYS = 5  # the first 5 days are the original draw, so the cached rows of the earlier run stay valid
DAY_WORKERS = 6  # concurrent requests; each one walks the day's history back from HEAD


def t_critical(df: int) -> float:
    """Two-sided 95% critical value of Student's t."""
    from scipy import stats

    return float(stats.t.ppf(0.975, df))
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
        "commits": "每月提交数",
        "lines": "每月增删行数",
        "band": "95% 区间",
        "x": "时间",
    },
    "en": {
        "commits": "Commits per month",
        "lines": "Lines per month",
        "band": "95% CI",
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


def prefix(label: str) -> str:
    return label.lower().replace(" ", "_")


# --------------------------------------------------------------------------- exhaustive repositories
def commit_row(node: dict | None) -> dict:
    if node is None:
        # GitHub returned null for a commit it cannot read. It keeps a unique key, no date (so it is not placed in a
        # month, and is reported as unplaced) and unknown lines. It is never counted as a zero-line commit.
        return {
            "oid": f"unavailable-{uuid.uuid4().hex}",
            "committedDate": "",
            "additions": None,
            "deletions": None,
            "parents": None,
        }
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


# --------------------------------------------------------------------------- sampled repositories
def day_totals(owner: str, name: str, day: str) -> dict:
    """Commits, merge commits, additions and deletions of non-merge commits, and unknown values, of one UTC day."""
    since, until = f"{day}T00:00:00Z", f"{day}T23:59:59Z"
    after, commits, merges, additions, deletions, unknown, pages = None, 0, 0, 0, 0, 0, 0
    while True:
        page = history(owner, name, since=since, until=until, after=after)
        for node in page["nodes"]:
            commits += 1
            if node is None:  # unreadable commit: counted as unknown, not as a zero-line commit
                unknown += 1
            elif node["parents"]["totalCount"] > 1:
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


def collect_sampled(owner: str, name: str, label: str, months: list[str]) -> None:
    """Monthly commit totals (exact) and the exact totals of DAYS_PER_MONTH random days per month.

    Files: CACHE/<prefix>_month_totals.csv and CACHE/<prefix>_sampled_days.csv (prefix 'linux' for Linux, which keeps
    the earlier cache). Requests run DAY_WORKERS at a time. Rows are written by this thread only, as each request
    completes, so a stop loses at most the requests in flight; finished rows are kept and the next run requests the rest.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    key = prefix(label)
    totals_path = CACHE / f"{key}_month_totals.csv"
    days_path = CACHE / f"{key}_sampled_days.csv"
    done_totals = set(pd.read_csv(totals_path, dtype={"month": str})["month"]) if totals_path.exists() else set()
    done_days: set[tuple[str, int]] = set()
    if days_path.exists():
        saved = pd.read_csv(days_path, dtype={"month": str})
        done_days = {(month, int(day)) for month, day in zip(saved["month"], saved["day"])}
    tasks = []
    for index, month in enumerate(months):
        period = pd.Period(month, freq="M")
        if month not in done_totals:
            tasks.append(("total", month, 0))
        days_all = np.arange(1, period.days_in_month + 1)
        rng = np.random.default_rng(SEED + index)  # the same days are drawn on every run
        base = sorted(int(day) for day in rng.choice(days_all, size=BASE_DAYS, replace=False))
        rest = np.array([day for day in days_all if day not in base])
        extra_rng = np.random.default_rng(SEED + 500 + index)
        extra = sorted(int(day) for day in extra_rng.choice(rest, size=DAYS_PER_MONTH - BASE_DAYS, replace=False))
        chosen = sorted(base + extra)
        for day in chosen:
            if (month, day) not in done_days:
                tasks.append(("day", month, day))
    with ThreadPoolExecutor(max_workers=DAY_WORKERS) as pool:
        futures = {}
        for kind, month, day in tasks:
            if kind == "total":
                since, until = month_bounds(month)
                futures[pool.submit(history, owner, name, since, until, None, 1)] = (kind, month, day)
            else:
                futures[pool.submit(day_totals, owner, name, f"{month}-{day:02d}")] = (kind, month, day)
        for future in as_completed(futures):
            kind, month, day = futures[future]
            if kind == "total":
                total = future.result()["totalCount"]
                days_in_month = pd.Period(month, freq="M").days_in_month
                common.append_row(totals_path, {"month": month, "days": days_in_month, "commits": total}, TOTAL_COLUMNS)
            else:
                result = future.result()
                common.append_row(days_path, {"month": month, "day": day, **result}, DAY_COLUMNS)
                print(f"{label} {month}-{day:02d}: {result['commits']} commits, {result['merges']} merges", flush=True)


def summarize_sampled(label: str) -> pd.DataFrame:
    key = prefix(label)
    totals = pd.read_csv(CACHE / f"{key}_month_totals.csv", dtype={"month": str}).set_index("month")
    days = pd.read_csv(CACHE / f"{key}_sampled_days.csv", dtype={"month": str})
    days["lines"] = (days["additions"] + days["deletions"]).where(days["unknown"] == 0)
    rows = []
    for month in MONTHS:
        sample = days.loc[days["month"] == month, "lines"].to_numpy(dtype=float)
        if sample.size != DAYS_PER_MONTH:
            raise RuntimeError(f"{label} {month}: {sample.size} sampled days, expected {DAYS_PER_MONTH}")
        size = int(totals.loc[month, "days"])
        if np.isnan(sample).any():
            estimate = low = high = np.nan  # a sampled day has unknown lines: the month stays empty
        else:
            estimate = size * sample.mean()
            half = t_critical(DAYS_PER_MONTH - 1) * size * sample.std(ddof=1) / np.sqrt(DAYS_PER_MONTH)
            low, high = estimate - half, estimate + half
        rows.append(
            {
                "month": month,
                "commits": float(totals.loc[month, "commits"]),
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
        part = summarize_sampled(label) if method == "sampled" else summarize_all_commits(label)
        frames.append(part.assign(repo=label))
    columns = ["repo", "month", "commits", "lines", "lines_low", "lines_high", "method"]
    return pd.concat(frames, ignore_index=True)[columns]


def draw(table: pd.DataFrame) -> None:
    x = common.month_starts(MONTHS)
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = TEXT[lang]
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(15, 12), sharex=True)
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
        # model-release names sit above the top panel, horizontal and staggered, as in plot 3; the lower panel has the lines only
        common.finish_time_axis(top, x, log_y=True, names=True, names_position="above")
        common.finish_time_axis(bottom, x, log_y=True, names=False)
        # one legend only, above the top panel: it names every series, the sampled-day band and the model releases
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
                futures[pool.submit(collect_sampled, owner, name, label, MONTHS)] = label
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
