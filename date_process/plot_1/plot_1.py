"""Plot 1: commits and changed lines in the first year of new repositories, by creation month.

Population: repository names drawn from the 'sample' split (1,000,000 random repositories) of
github-repos-metadata-40M. The dataset covers GH Archive events up to 2025-07-23 (UTC), so the series
ends with 2025-06, and every sampled repository was created at least one year before collection.
Each month's names are shuffled with a fixed seed. Names are measured through the GitHub REST API twelve at a
time, because the statistics endpoint computes lazily and sequential waiting would dominate the run time.
The sample of a month is its first 20 successfully measured repositories in sampling order. A repository whose
statistics are not ready yet (or whose request failed transiently) is recorded as 'incomplete' or 'error'. After the
month pass, those repositories are measured again in repair rounds, so the sample is not biased toward repositories
whose statistics GitHub computes quickly. The last measurement of each repository counts. A measurement taken beyond
the 20th in its batch is recorded as 'surplus' and is used only if it ranks within the first 20.

Why the first year: totals measured at collection time grow with repository age, so older cohorts would
look more active by construction. Only activity dated in the first 365 days after creation is counted, which
makes the cohorts comparable.

Per repository (default branch), only activity dated inside [created, created + 365 days]:
- commits: count of commits?since=<created>&until=<created + 365 days>&per_page=1 (Link header). Commits
  dated before the repository was created are excluded: they come from history pushed into a new repository
  and would otherwise be counted as first-year activity. An empty repository counts 0 commits.
- changed lines: additions + deletions of the weeks of stats/code_frequency that start on or after the
  Sunday beginning the creation week and end before created + 365 days. Weekly resolution: the creation week
  is counted whole. A repository with 0 commits in its first year has 0 lines and needs no stats call.
  202 means GitHub is still computing and is retried; 204 (no content) or 422 (more than 10,000 commits, the
  endpoint limit) leaves the lines unmeasured and the repository is excluded.
- status: ok and surplus (used only when ranked within the first 20); fork, missing (404: deleted or private at
  collection time) and http_301 (renamed) are not used. incomplete and error are measured again in repair rounds.
Repository metadata (fork flag, creation time) is read with git-miner's GitHubAPIClient.
git-miner's ActivityExtractor is not used: its additions and deletions come from list-commits payloads,
which carry no stats, so they would always be 0.

Each value is a mean per repository, not a total and not cumulative over time. Uncertainty: 95% bootstrap
interval of the mean over the repositories created in the 3-month window centred on each month. The first
and last month of the series are cut as window warm-up. Scale: log (deci-log).
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from git_miner.api.client import GitHubAPIClient  # noqa: E402
from git_miner.api.exceptions import GitHubAPIError  # noqa: E402

import common  # noqa: E402

SAMPLE_PER_MONTH = 20
BATCH = 12  # repositories measured concurrently; the results are still taken in sampling order
STATS_WAITS = (0, 3, 6, 12)  # seconds before each try of a statistics request: about 20 seconds in total; repair rounds retry
REPAIR_ROUNDS = 4
REPAIR_PAUSE = 120  # seconds between repair rounds, so GitHub can finish computing the statistics
SEED = 20261205
WINDOW_DAYS = 365
WEEK_SECONDS = 7 * 86400
LAST_MONTH = common.DATA_LAST_MONTH
REPOS_FILE = common.DATA / "plot_1_repos.csv"
REPOS_COLUMNS = ["month", "repo_name", "status", "created_at", "commits_1y", "lines_1y_added", "lines_1y_deleted"]
TEXT = {
    "zh": {
        "mean": "3 个月窗口均值",
        "band": "95% 置信区间",
        "y_commits": "每仓库创建后前 1 年提交数（对数坐标）",
        "y_lines": "前 1 年改动行数（对数坐标）",
        "x": "仓库创建时间",
    },
    "en": {
        "mean": "3-month window mean",
        "band": "95% confidence interval",
        "y_commits": "Commits in first year per repository (log scale)",
        "y_lines": "Lines changed in first year (log scale)",
        "x": "Repository creation time",
    },
}


def sample_frame() -> pd.DataFrame:
    table = pd.read_parquet(common.hf_parquet("sample-00000-of-00001.parquet"), columns=["repo_name", "created_at"])
    created = pd.to_datetime(table["created_at"], format="%Y-%m-%dT%H:%M:%SZ", errors="coerce")
    table = table.assign(month=created.dt.strftime("%Y-%m")).dropna(subset=["month"]).drop_duplicates("repo_name")
    table = table[(table["month"] >= common.FIRST_MONTH) & (table["month"] <= LAST_MONTH)]
    return table[["repo_name", "month"]].reset_index(drop=True)


def week_start(created: pd.Timestamp) -> float:
    """Unix time of the Sunday 00:00 UTC that starts the week containing `created` (GitHub's week convention)."""
    days_since_sunday = (created.weekday() + 1) % 7
    return (created.normalize() - pd.Timedelta(days=days_since_sunday)).timestamp()


def commits_in_window(name: str, created: pd.Timestamp, end: pd.Timestamp) -> int | None:
    window = {"since": created.strftime("%Y-%m-%dT%H:%M:%SZ"), "until": end.strftime("%Y-%m-%dT%H:%M:%SZ")}
    response = common.rest_get(f"https://api.github.com/repos/{name}/commits", params={"per_page": 1, **window})
    if response.status_code == 409:  # "Git Repository is empty"
        return 0
    if response.status_code != 200:
        return None
    if "Link" in response.headers:
        return common.last_page(response.headers["Link"])
    return len(response.json())  # one page only: 0 or 1 commit


def lines_in_window(name: str, created: pd.Timestamp, end: pd.Timestamp) -> tuple[int, int] | None:
    first, cutoff = week_start(created), end.timestamp()
    for wait in STATS_WAITS:
        time.sleep(wait)
        response = common.rest_get(f"https://api.github.com/repos/{name}/stats/code_frequency")
        if response.status_code == 200:
            # rows are [week start, additions, deletions] with negative deletions; keep the weeks inside the window
            weeks = [row for row in response.json() if first <= row[0] and row[0] + WEEK_SECONDS <= cutoff]
            return sum(int(row[1]) for row in weeks), sum(-int(row[2]) for row in weeks)
        if response.status_code != 202:  # 204 without content, 422 above 10,000 commits
            return None
        # 202: GitHub is still computing the statistics; the next try follows after its wait
    return None


async def measure(client: GitHubAPIClient, name: str, label: str) -> dict:
    record = {"month": label, "repo_name": name, "status": "missing"}
    try:
        meta = await common.github_call(client.get, endpoint=f"/repos/{name}")
    except httpx.HTTPStatusError as err:  # e.g. 301 for a renamed repository: skipped, not retried
        return {**record, "status": f"http_{err.response.status_code}"}
    except (GitHubAPIError, httpx.HTTPError):
        return {**record, "status": "error"}
    if meta is None:
        return record
    if meta["fork"]:
        return {**record, "status": "fork"}
    created = pd.Timestamp(meta["created_at"])
    end = created + pd.Timedelta(days=WINDOW_DAYS)
    try:
        commits = await asyncio.to_thread(commits_in_window, name, created, end)
        if commits is None:
            return {**record, "status": "incomplete"}
        lines = (0, 0) if commits == 0 else await asyncio.to_thread(lines_in_window, name, created, end)
    except Exception:  # a network or JSON failure that survived the retries in common.rest_get: recorded, not fatal
        return {**record, "status": "error"}
    if lines is None:
        return {**record, "status": "incomplete"}
    return {
        **record,
        "status": "ok",
        "created_at": meta["created_at"],
        "commits_1y": commits,
        "lines_1y_added": lines[0],
        "lines_1y_deleted": lines[1],
    }


async def collect(frame: pd.DataFrame) -> None:
    if REPOS_FILE.exists():
        tried = pd.read_csv(REPOS_FILE, dtype={"month": str, "repo_name": str, "status": str})
    else:
        tried = pd.DataFrame(columns=REPOS_COLUMNS)
    async with GitHubAPIClient(token=common.github_token()) as client:
        for index, label in enumerate(common.months(common.FIRST_MONTH, LAST_MONTH)):
            pool = frame.loc[frame["month"] == label, "repo_name"].to_numpy()
            order = np.random.default_rng(SEED + index).permutation(pool)
            before = tried[tried["month"] == label]
            seen = set(before["repo_name"])
            accepted = int((before["status"] == "ok").sum())
            todo = [name for name in order if name not in seen]
            for start in range(0, len(todo), BATCH):
                if accepted >= SAMPLE_PER_MONTH:
                    break
                batch = todo[start : start + BATCH]
                records = await asyncio.gather(*(measure(client, name, label) for name in batch))
                for record in records:  # sampling order is kept inside the batch
                    if record["status"] == "ok":
                        if accepted >= SAMPLE_PER_MONTH:
                            record["status"] = "surplus"
                        else:
                            accepted += 1
                    common.append_row(REPOS_FILE, record, REPOS_COLUMNS)
            print(f"{label}: {accepted} repositories", flush=True)


def sampling_rank(frame: pd.DataFrame) -> dict[str, int]:
    """Position of every sampled repository in its month's sampling order (the permutation used by collect)."""
    rank: dict[str, int] = {}
    for index, label in enumerate(common.months(common.FIRST_MONTH, LAST_MONTH)):
        pool = frame.loc[frame["month"] == label, "repo_name"].to_numpy()
        order = np.random.default_rng(SEED + index).permutation(pool)
        rank.update({name: position for position, name in enumerate(order)})
    return rank


def last_measurements(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (month, repository): its last measurement, which replaces the earlier ones (repair rounds)."""
    return raw.drop_duplicates(["month", "repo_name"], keep="last")


def summarize(raw: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    latest = last_measurements(raw)
    rank = sampling_rank(frame)
    ok = latest[latest["status"].isin(["ok", "surplus"])].copy()
    ok["rank"] = ok["repo_name"].map(rank)
    # the sample of a month is its first SAMPLE_PER_MONTH successful measurements in sampling order
    ok = ok.sort_values(["month", "rank"]).groupby("month", sort=False).head(SAMPLE_PER_MONTH)
    ok["lines_1y"] = ok["lines_1y_added"] + ok["lines_1y_deleted"]
    labels = common.months(common.FIRST_MONTH, LAST_MONTH)
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(1, len(labels) - 1):  # first and last month are cut: window warm-up
        window = labels[i - 1 : i + 2]
        sub = ok[ok["month"].isin(window)]
        row = {"month": labels[i], "n_repos": len(sub)}
        for key, column in (("commits", "commits_1y"), ("lines", "lines_1y")):
            values = sub[column].to_numpy(dtype=float)
            low, high = common.bootstrap_ci(values, np.mean, rng)
            row[f"{key}_mean"] = float(values.mean()) if values.size else np.nan
            row[f"{key}_low"] = low
            row[f"{key}_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


async def repair() -> None:
    """Measure again the repositories whose last measurement is 'incomplete' or 'error', in rounds."""
    async with GitHubAPIClient(token=common.github_token()) as client:
        for number in range(1, REPAIR_ROUNDS + 1):
            latest = last_measurements(pd.read_csv(REPOS_FILE, dtype={"month": str, "repo_name": str, "status": str}))
            todo = latest[latest["status"].isin(["incomplete", "error"])]
            if todo.empty:
                break
            print(f"repair round {number}: {len(todo)} repositories", flush=True)
            pairs = list(zip(todo["repo_name"], todo["month"]))
            for start in range(0, len(pairs), BATCH):
                batch = pairs[start : start + BATCH]
                records = await asyncio.gather(*(measure(client, name, label) for name, label in batch))
                for record in records:
                    common.append_row(REPOS_FILE, record, REPOS_COLUMNS)
            if number < REPAIR_ROUNDS:
                await asyncio.sleep(REPAIR_PAUSE)
    latest = last_measurements(pd.read_csv(REPOS_FILE, dtype={"month": str, "repo_name": str, "status": str}))
    print("incomplete or error after repair:", int(latest["status"].isin(["incomplete", "error"]).sum()), flush=True)


def main() -> None:
    frame = sample_frame()
    if "--draw-only" not in sys.argv:  # --draw-only redraws the figure from the collected rows, with no API call
        asyncio.run(collect(frame))
        asyncio.run(repair())
    raw = pd.read_csv(REPOS_FILE, dtype={"month": str, "repo_name": str, "status": str})
    table = summarize(raw, frame)
    table.to_csv(common.RESULTS / "plot_1_data.csv", index=False)
    x = common.month_starts(list(table["month"]))
    for lang in ("zh", "en"):
        common.set_style(lang)
        text = TEXT[lang]
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(15, 15), sharex=True)
        for ax, key, ylabel in ((top, "commits", text["y_commits"]), (bottom, "lines", text["y_lines"])):
            ax.fill_between(
                x, table[f"{key}_low"], table[f"{key}_high"], color=common.BAND_COLOR, alpha=0.6, lw=0, label=text["band"]
            )
            ax.plot(x, table[f"{key}_mean"], lw=3, color=common.LINE_COLOR, label=text["mean"])
            ax.set_ylabel(ylabel)
            common.finish_time_axis(ax, x, log_y=True, names=ax is top)
        bottom.set_xlabel(text["x"])
        common.legend_above(top, extra=(common.event_handle(lang),))
        common.save(fig, "plot_1", lang)


if __name__ == "__main__":
    main()
