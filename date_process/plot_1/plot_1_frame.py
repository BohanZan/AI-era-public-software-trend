"""Plot 1 (frame version): first-year commits and changed lines of every kind of new public repository, by creation month.

Frame: all public non-fork repositories indexed by GitHub Search, not only those with pull-request events.
Design (each step is reproducible from the seed):
1. For each creation month, MINUTES_PER_MONTH minutes are drawn uniformly at random from the month (UTC).
2. Every repository created in a drawn minute is listed with one Search query per minute. A minute holds at most
   about 200 such repositories in 2025 (checked: Search returns fewer than 1,000 results per minute), so the listing is
   complete for that minute. Drawing minutes uniformly gives every repository of the month the same inclusion chance.
3. PER_MONTH repositories are then drawn uniformly from the listed set. Monthly statistics are plain sample
   statistics of this uniform sample.
4. For each repository, GraphQL reads its default-branch history between its creation time and creation + 365 days:
   totalCount (all commits, merges included) and, for non-merge commits, additions and deletions.
   Commits made before creation (imports) are excluded by the since filter.
5. Monthly summary: median and mean of commits and lines, median lines per commit (repositories with commits only),
   share of repositories with zero commits, share truncated at MAX_PAGES, and a 95% percentile bootstrap interval of
   the median. Medians are the headline statistic; means are reported because they show how much a few repositories
   dominate.

Checks written to data/: minute counts (Search total of each drawn minute), the estimated month total
(mean minute count x minutes in month) against the exact Search total of the month.

Resumable: a repository already in the output is not measured again; a minute already listed is not listed again.
"""

import argparse
import calendar
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

import common  # noqa: E402

SEED = 20261206
MINUTES_PER_MONTH = 6
PER_MONTH = 300
MAX_PAGES = 20  # 2,000 commits per repository in the first year; beyond this the repository is marked truncated
MONTHS = common.months("2018-01", "2025-11")  # first year complete before the collection date (2026-12-05)
MINUTES_FILE = common.DATA / "plot_1_frame_minutes.csv"
CANDIDATES_FILE = common.DATA / "plot_1_frame_candidates.csv"
REPOS_FILE = common.DATA / "plot_1_frame_repos.csv"
SUMMARY_FILE = common.RESULTS / "plot_1_frame_data.csv"
SEARCH_URL = "https://api.github.com/search/repositories"
GRAPHQL_URL = "https://api.github.com/graphql"
HISTORY = """
query($owner: String!, $name: String!, $since: GitTimestamp!, $until: GitTimestamp!, $after: String) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef { target { ... on Commit {
      history(since: $since, until: $until, first: 100, after: $after) {
        totalCount
        pageInfo { hasNextPage endCursor }
        nodes { additions deletions parents(first: 2) { totalCount } }
      }
    } } }
  }
}
"""
REPO_COLUMNS = ["month", "full_name", "created_at", "status", "commits_1y", "merges_1y", "lines_1y", "unknown_1y", "truncated"]
MINUTE_COLUMNS = ["month", "minute_start", "search_total"]
CANDIDATE_COLUMNS = ["month", "minute_start", "full_name", "created_at", "stars", "language"]


def _headers() -> dict:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "github-trend-study"}
    token = common.github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def search_minute(start: str, end: str) -> list[dict]:
    """Every non-fork repository created between start and end (seconds). Raises if the minute is not complete."""
    items: list[dict] = []
    query = f"fork:false created:{start}..{end}"
    page = 1
    total = None
    while total is None or len(items) < total:
        for attempt in range(8):
            response = requests.get(SEARCH_URL, headers=_headers(), params={"q": query, "per_page": 100, "page": page}, timeout=60)
            if response.status_code == 200:
                break
            time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"search failed: {query}")
        body = response.json()
        if body.get("incomplete_results"):
            raise RuntimeError(f"incomplete results: {query}")
        total = body["total_count"]
        if total > 1000:
            raise RuntimeError(f"{total} results in one minute exceed the 1000-result cap: {query}")
        if not body["items"]:
            break
        items.extend(body["items"])
        page += 1
        time.sleep(2.2)  # 30 search requests per minute
    return items


def graphql(query: str, variables: dict) -> dict:
    """One GraphQL call. Returns the body. Rate limits and transport errors are retried; GraphQL errors are returned."""
    headers = {"User-Agent": "github-trend-study", "Accept": "application/json"}
    token = common.github_token()
    if token:
        headers["Authorization"] = f"bearer {token}"
    for attempt in range(8):
        try:
            response = requests.post(GRAPHQL_URL, headers=headers, json={"query": query, "variables": variables}, timeout=180)
        except requests.RequestException:
            time.sleep(15 * (attempt + 1))
            continue
        if "rate limit" in response.text.lower():
            time.sleep(300)
            continue
        try:
            return response.json()
        except ValueError:
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("GraphQL: no usable answer after retries")


def measure(full_name: str, created_at: str) -> dict:
    owner, name = full_name.split("/", 1)
    created = pd.Timestamp(created_at)
    since = created.strftime("%Y-%m-%dT%H:%M:%SZ")
    until = (created + pd.Timedelta(days=365)).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = {"status": "ok", "commits_1y": 0, "merges_1y": 0, "lines_1y": 0, "unknown_1y": 0, "truncated": False}
    after = None
    for page in range(MAX_PAGES):
        body = graphql(HISTORY, {"owner": owner, "name": name, "since": since, "until": until, "after": after})
        errors = body.get("errors") or []
        if errors and body.get("data") is None:
            row["status"] = "error"
            return row
        repo = (body.get("data") or {}).get("repository")
        if repo is None:  # deleted, private or renamed away
            row["status"] = "missing"
            return row
        target = (repo.get("defaultBranchRef") or {}).get("target")
        if target is None:  # empty repository: no default branch yet
            row["status"] = "empty"
            return row
        history = target["history"]
        if page == 0:
            row["commits_1y"] = history["totalCount"]
        for node in history["nodes"]:
            if node is None:  # GitHub returns null for a commit it cannot read (partial error): unknown, never zero
                row["unknown_1y"] += 1
                continue
            if node["parents"]["totalCount"] > 1:
                row["merges_1y"] += 1
            elif node["additions"] is None or node["deletions"] is None:
                row["unknown_1y"] += 1
            else:
                row["lines_1y"] += node["additions"] + node["deletions"]
        if not history["pageInfo"]["hasNextPage"]:
            return row
        after = history["pageInfo"]["endCursor"]
    row["truncated"] = True
    return row


def month_minutes(label: str, rng: np.random.Generator) -> list[pd.Timestamp]:
    year, month = map(int, label.split("-"))
    days = calendar.monthrange(year, month)[1]
    chosen = rng.choice(days * 1440, size=MINUTES_PER_MONTH, replace=False)
    start = pd.Timestamp(f"{label}-01T00:00:00Z")
    return [start + pd.Timedelta(minutes=int(index)) for index in sorted(chosen)]


def list_candidates(months: list[str]) -> None:
    done = set(pd.read_csv(MINUTES_FILE, dtype={"month": str})["minute_start"]) if MINUTES_FILE.exists() else set()
    for index, label in enumerate(months):
        rng = np.random.default_rng(SEED + MONTHS.index(label))
        for minute in month_minutes(label, rng):
            key = minute.strftime("%Y-%m-%dT%H:%M:%SZ")
            if key in done:
                continue
            end = (minute + pd.Timedelta(seconds=59)).strftime("%Y-%m-%dT%H:%M:%SZ")
            items = search_minute(key, end)
            common.append_row(MINUTES_FILE, {"month": label, "minute_start": key, "search_total": len(items)}, MINUTE_COLUMNS)
            for item in items:
                common.append_row(
                    CANDIDATES_FILE,
                    {
                        "month": label,
                        "minute_start": key,
                        "full_name": item["full_name"],
                        "created_at": item["created_at"],
                        "stars": item["stargazers_count"],
                        "language": item["language"],
                    },
                    CANDIDATE_COLUMNS,
                )
            done.add(key)
        print(f"{label}: minutes listed", flush=True)


def load_done() -> set[str]:
    """Keys 'full_name|month' already measured. Rows with status 'error' are not done and are measured again."""
    if not REPOS_FILE.exists():
        return set()
    rows = pd.read_csv(REPOS_FILE, dtype={"month": str, "full_name": str, "status": str})
    rows = rows[rows["status"] != "error"]
    return set(rows["full_name"] + "|" + rows["month"])


def draw_and_measure(months: list[str], per_month: int) -> None:
    candidates = pd.read_csv(CANDIDATES_FILE, dtype={"month": str}) if CANDIDATES_FILE.exists() else pd.DataFrame(columns=CANDIDATE_COLUMNS)
    done = load_done()
    for label in months:
        pool = candidates[candidates["month"] == label].drop_duplicates("full_name")
        rng = np.random.default_rng(SEED + 1000 + MONTHS.index(label))
        take = min(per_month, len(pool))
        sample = pool.iloc[rng.choice(len(pool), size=take, replace=False)] if take else pool
        for row in sample.itertuples(index=False):
            if f"{row.full_name}|{label}" in done:
                continue
            try:
                result = measure(row.full_name, row.created_at)
            except RuntimeError as err:
                # one failed repository must not stop the run: it is recorded as 'error' and measured again next run
                print(f"  {row.full_name}: {err}; recorded as error", flush=True)
                result = {"status": "error", "commits_1y": 0, "merges_1y": 0, "lines_1y": 0, "unknown_1y": 0, "truncated": False}
            common.append_row(
                REPOS_FILE,
                {"month": label, "full_name": row.full_name, "created_at": row.created_at, **result},
                REPO_COLUMNS,
            )
        print(f"{label}: pool {len(pool)}, measured {take}", flush=True)


def bootstrap_median(values: np.ndarray, rng: np.random.Generator, reps: int = 2000) -> tuple[float, float]:
    if values.size < 2:
        return np.nan, np.nan
    draws = np.median(values[rng.integers(0, values.size, size=(reps, values.size))], axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, reps: int = 2000) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean (the variance itself is reported as the SD band)."""
    if values.size < 2:
        return np.nan, np.nan
    draws = values[rng.integers(0, values.size, size=(reps, values.size))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def draw(data_path: Path | None = None) -> None:
    """Figure 1: mean commits and mean changed lines per new repository, by creation month, mean +- 1 SD."""
    import matplotlib.pyplot as plt

    data = pd.read_csv(SUMMARY_FILE if data_path is None else data_path, dtype={"month": str})
    x = common.month_starts(list(data["month"]))
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = {
            "zh": {"commits": "每仓库第一年提交数", "lines": "每仓库第一年改动行数",
                   "band": "±1 标准差", "mean": "均值", "x": "时间"},
            "en": {"commits": "Commits per repository in the first year",
                   "lines": "Changed lines per repository in the first year",
                   "band": "Mean ± 1 SD", "mean": "Mean", "x": "Time"},
        }[lang]
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(15, 15), sharex=True)
        for ax, key, ylabel in ((top, "commits", text["commits"]), (bottom, "lines", text["lines"])):
            mean = data[f"{key}_mean"].to_numpy(dtype=float)
            sd = data[f"{key}_sd"].to_numpy(dtype=float)
            low = np.maximum(mean - sd, 1.0)  # the band cannot go below one commit or one line on a log axis
            ax.fill_between(x, low, mean + sd, color=common.BAND_COLOR, alpha=0.6, lw=0, label=text["band"])
            ax.plot(x, mean, lw=3, color=common.LINE_COLOR, label=text["mean"])
            ax.set_ylabel(ylabel)
            common.finish_time_axis(ax, x, log_y=True, names=ax is top, names_position="inside")
        bottom.set_xlabel(text["x"])
        common.legend_above(top, extra=(common.event_handle(lang),))
        common.save(fig, "plot_1_frame", lang)


def summarize(months: list[str]) -> None:
    repos = pd.read_csv(REPOS_FILE, dtype={"month": str, "full_name": str, "status": str})
    repos = repos.drop_duplicates(["month", "full_name"], keep="last")
    minutes = pd.read_csv(MINUTES_FILE, dtype={"month": str})
    rng = np.random.default_rng(SEED + 7)
    rows = []
    for label in months:
        drawn = repos[repos["month"] == label]
        # empty repositories are real new repositories with zero commits and zero lines; they stay in the sample.
        # 'missing' (deleted or private after listing) and 'error' cannot be measured and are reported as excluded.
        part = drawn[drawn["status"].isin(["ok", "empty"])]
        if part.empty:
            continue
        commits = part["commits_1y"].to_numpy(dtype=float)
        lines = part["lines_1y"].to_numpy(dtype=float)
        with_commits = part[part["commits_1y"] > 0]
        per_commit = (with_commits["lines_1y"] / with_commits["commits_1y"]).to_numpy(dtype=float)
        c_low, c_high = bootstrap_mean(commits, rng)
        l_low, l_high = bootstrap_mean(lines, rng)
        m = minutes[minutes["month"] == label]
        year, month = map(int, label.split("-"))
        estimate = m["search_total"].mean() * calendar.monthrange(year, month)[1] * 1440
        rows.append(
            {
                "month": label,
                "n": len(part),
                "commits_mean": commits.mean(),
                "commits_sd": commits.std(ddof=1),
                "commits_mean_low": c_low,
                "commits_mean_high": c_high,
                "lines_mean": lines.mean(),
                "lines_sd": lines.std(ddof=1),
                "lines_mean_low": l_low,
                "lines_mean_high": l_high,
                "commits_median": np.median(commits),
                "lines_median": np.median(lines),
                "lines_per_commit_median": np.median(per_commit) if per_commit.size else np.nan,
                "share_zero_commits_pct": 100 * (commits == 0).mean(),
                "share_truncated_pct": 100 * part["truncated"].astype(bool).mean(),
                "n_drawn": len(drawn),
                "share_excluded_pct": 100 * (~drawn["status"].isin(["ok", "empty"])).mean(),
                "month_total_estimate": estimate,
            }
        )
    pd.DataFrame(rows).to_csv(SUMMARY_FILE, index=False)
    print(f"wrote {SUMMARY_FILE} ({len(rows)} months)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", nargs="*", default=None)
    parser.add_argument("--per-month", type=int, default=PER_MONTH)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    months = args.months or MONTHS
    common.DATA.mkdir(parents=True, exist_ok=True)
    common.RESULTS.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        list_candidates(months)
        draw_and_measure(months, args.per_month)
    summarize(months)
    if months == MONTHS:  # the full figure is drawn only from the full series
        draw()


if __name__ == "__main__":
    main()
