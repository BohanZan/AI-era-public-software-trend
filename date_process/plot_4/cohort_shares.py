"""Plot 4 (unconditional part): share of each creation month's new public repositories that hold at least N stars.

Exact, no sampling: for every creation month, Search totals of non-fork repositories created in that month with
stars >= N, divided by the exact total of non-fork repositories created in that month (data/github_monthly_counts.csv).
The denominator is the whole cohort, so this does not condition on the outcome. Stars are the counts on the collection
date (2026-12-05 UTC), so younger cohorts have had less time to gain stars; the age effect is stated in the report.

Output: data/plot_4_cohort_shares.csv (month, total, n_ge_10, n_ge_100, n_ge_1000, n_ge_10000, shares in percent).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

import common  # noqa: E402

THRESHOLDS = (10, 100, 1000, 10000)
OUT = common.DATA / "plot_4_cohort_shares.csv"
URL = "https://api.github.com/search/repositories"


def _headers() -> dict:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "github-trend-study"}
    token = common.github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def search_total(query: str) -> int:
    for attempt in range(8):
        response = requests.get(
            URL,
            headers=_headers(),
            params={"q": query, "per_page": 1},
            timeout=60,
        )
        if response.status_code == 200:
            time.sleep(2.2)  # 30 search requests per minute
            body = response.json()
            if body.get("incomplete_results"):
                raise RuntimeError(f"incomplete results for {query}")
            return int(body["total_count"])
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"search failed: {query}")


def main() -> None:
    counts = pd.read_csv(common.COUNTS_FILE, dtype={"month": str})
    rows = []
    for month in counts["month"]:
        total = int(counts.loc[counts["month"] == month, "total"].iloc[0])
        row = {"month": month, "total": total}
        for n in THRESHOLDS:
            row[f"n_ge_{n}"] = search_total(f"fork:false {common.created_range(month)} stars:>={n}")  # created_range adds "created:"
        rows.append(row)
        print(month, row, flush=True)
    table = pd.DataFrame(rows)
    for n in THRESHOLDS:
        table[f"share_ge_{n}_pct"] = 100.0 * table[f"n_ge_{n}"] / table["total"]
    table.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(table)} months)", flush=True)


if __name__ == "__main__":
    main()
