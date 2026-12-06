"""Plot 4 (age-matched version): time to 100 stars within six months of creation, for repositories that reach 100 stars.

Why this design:
- Every creation quarter is observed over the same window: a repository is followed for WINDOW_DAYS (183) after
  its creation, and every quarter up to 2025Q3 has its full window before the cut-off 2026-06-05.
- Sampling: per quarter, DAYS_PER_QUARTER random UTC days are drawn (fixed seed). Every repository of those days that
  holds at least THRESHOLD stars (Search, fork:false) is listed; then up to PER_QUARTER are drawn uniformly. Each day
  holds its repositories exactly, so drawing days uniformly gives every repository of the quarter the same chance.
- The outcome is read from GET /repos/{owner}/{repo}/stargazers/history (weekly counts of stars still held).
  A repository is 'reached' when the cumulative count reaches THRESHOLD inside the window.

Conditioning, stated in the report: the population is repositories that hold at least THRESHOLD stars at collection
time (2026-12-05). The exact share of each cohort with at least THRESHOLD stars, which does not condition, is in
data/plot_4_cohort_shares.csv. The time statistics here apply only to repositories that eventually reach THRESHOLD.

Outputs: data/plot_4_age_repos.csv (one row per repository), results/plot_4_age_data.csv (one row per quarter:
n_sampled, n_reached, share_reached_pct, median_days, mean_days, variance_days2, sd_days).
Resumable: repositories already in the output are not read again.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

import common  # noqa: E402

THRESHOLD = 100
WINDOW_DAYS = 183
DAYS_PER_QUARTER = 40
PER_QUARTER = 200
SEED = 20261207
QUARTERS = pd.period_range("2018Q1", "2025Q3", freq="Q")
REPOS_FILE = common.DATA / "plot_4_age_repos.csv"
SUMMARY_FILE = common.RESULTS / "plot_4_age_data.csv"
REPO_COLUMNS = ["quarter", "full_name", "created_at", "stars_now", "status", "reached", "days"]
SEARCH_URL = "https://api.github.com/search/repositories"
HISTORY_URL = "https://api.github.com/repos/{name}/stargazers/history"


def _search_headers() -> dict:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "github-trend-study"}
    token = common.github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def list_day(day: pd.Timestamp) -> list[dict]:
    """Repositories created on one UTC day with at least THRESHOLD stars (fork:false)."""
    text = day.strftime("%Y-%m-%d")
    query = f"fork:false stars:>={THRESHOLD} created:{text}..{text}"
    items: list[dict] = []
    page, total = 1, None
    while total is None or len(items) < total:
        for attempt in range(8):
            response = requests.get(SEARCH_URL, headers=_search_headers(), params={"q": query, "per_page": 100, "page": page}, timeout=60)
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
            raise RuntimeError(f"{total} repositories on {text} exceed the 1000-result cap")
        if not body["items"]:
            break
        items.extend(body["items"])
        page += 1
        time.sleep(2.2)  # 30 search requests per minute
    time.sleep(2.2)
    return items


def sample_quarter(quarter: pd.Period) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + int(quarter.ordinal))
    days = pd.date_range(quarter.start_time, quarter.end_time.normalize(), freq="D")
    chosen = sorted(rng.choice(len(days), size=min(DAYS_PER_QUARTER, len(days)), replace=False))
    pool: list[dict] = []
    for index in chosen:
        pool.extend(list_day(days[index]))
    frame = pd.DataFrame(
        [
            {"full_name": item["full_name"], "created_at": item["created_at"], "stars_now": item["stargazers_count"]}
            for item in pool
        ]
    ).drop_duplicates("full_name")
    take = min(PER_QUARTER, len(frame))
    picked = frame.iloc[rng.choice(len(frame), size=take, replace=False)] if take else frame
    return picked.assign(quarter=str(quarter))


def reach_within_window(name: str, created: pd.Timestamp) -> tuple[str, bool, float | None]:
    """('ok', reached, days) from the stargazer history, or ('unavailable', False, None)."""
    url = HISTORY_URL.format(name=name)
    deadline = created + pd.Timedelta(days=WINDOW_DAYS)
    first = common.rest_get(url, params={"per_page": 30, "page": 1})
    if first.status_code != 200:
        return "unavailable", False, None
    held = 0
    for number in range(common.last_page(first.headers.get("Link", "")), 0, -1):  # oldest weeks first
        response = first if number == 1 else common.rest_get(url, params={"per_page": 30, "page": number})
        if response.status_code != 200:
            return "unavailable", False, None
        for week in reversed(response.json()):  # weeks are newest first inside a page
            week_start = pd.Timestamp(week["week"], unit="s")
            if week_start > deadline:
                return "ok", False, None
            if held + week["total"] >= THRESHOLD:
                needed, counted = THRESHOLD - held, 0
                for offset, day_count in enumerate(week["days"]):  # Sunday first
                    counted += day_count
                    if counted >= needed:
                        reached = week_start + pd.Timedelta(days=offset)
                        if reached > deadline:
                            return "ok", False, None
                        return "ok", True, max((reached - created).total_seconds() / 86400, 0.0)
                return "unavailable", False, None  # daily counts do not add up to the weekly total
            held += week["total"]
    return "ok", False, None


def collect() -> pd.DataFrame:
    done = set(pd.read_csv(REPOS_FILE, dtype={"full_name": str, "quarter": str})["full_name"]) if REPOS_FILE.exists() else set()
    for quarter in QUARTERS:
        sample = sample_quarter(quarter)
        print(f"{quarter}: sampled {len(sample)} repositories", flush=True)
        for row in sample.itertuples(index=False):
            if row.full_name in done:
                continue
            created = pd.Timestamp(row.created_at).tz_convert(None)
            status, reached, days = reach_within_window(row.full_name, created)
            common.append_row(
                REPOS_FILE,
                {
                    "quarter": str(quarter),
                    "full_name": row.full_name,
                    "created_at": row.created_at,
                    "stars_now": row.stars_now,
                    "status": status,
                    "reached": reached,
                    "days": days,
                },
                REPO_COLUMNS,
            )
            done.add(row.full_name)
    return pd.read_csv(REPOS_FILE, dtype={"full_name": str, "quarter": str})


def summarize(repos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for quarter in QUARTERS:
        part = repos[(repos["quarter"] == str(quarter)) & (repos["status"] == "ok")]
        days = part.loc[part["reached"].astype(bool), "days"].to_numpy(dtype=float)
        rows.append(
            {
                "quarter": str(quarter),
                "n_sampled": len(part),
                "n_reached": int(days.size),
                "share_reached_pct": 100.0 * days.size / len(part) if len(part) else np.nan,
                "median_days": float(np.median(days)) if days.size else np.nan,
                "mean_days": float(days.mean()) if days.size else np.nan,
                "variance_days2": float(np.var(days, ddof=1)) if days.size > 1 else np.nan,
                "sd_days": float(np.std(days, ddof=1)) if days.size > 1 else np.nan,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(SUMMARY_FILE, index=False)
    return table


def main() -> None:
    common.DATA.mkdir(parents=True, exist_ok=True)
    common.RESULTS.mkdir(parents=True, exist_ok=True)
    repos = collect()
    table = summarize(repos)
    print(table.round(1).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
