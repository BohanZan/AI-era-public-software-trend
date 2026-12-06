"""Plot 7, step 1: GitHub users with more than 12,000 followers and their public profile fields.

Population: GET /search/users?q=followers:>12000 type:user (one query, 275 results, below the 1,000-result search
limit, so no partitioning is needed). Each profile is read once with GET /users/{login}. Only fields the user chose to
publish are kept: login, name, location, company, blog, bio, followers, public_repos, created_at.

Output: date_process/cache/plot_7/users.csv (a cache: the population can be re-read from the API at any time).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

import common  # noqa: E402

QUERY = "followers:>12000 type:user"
OUT = common.CACHE / "plot_7" / "users.csv"
FIELDS = ["login", "name", "location", "company", "blog", "bio", "followers", "public_repos", "created_at"]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    logins = []
    page = 1
    while True:
        response = common.rest_get("https://api.github.com/search/users", {"q": QUERY, "per_page": 100, "page": page})
        response.raise_for_status()
        data = response.json()
        logins += [item["login"] for item in data["items"]]
        if len(logins) >= data["total_count"] or not data["items"]:
            break
        page += 1
    rows = []
    for login in logins:
        response = common.rest_get(f"https://api.github.com/users/{login}")
        response.raise_for_status()
        profile = response.json()
        rows.append({field: profile.get(field) for field in FIELDS})
    table = pd.DataFrame(rows, columns=FIELDS)
    table.to_csv(OUT, index=False)
    print(f"users: {len(table)}, unique logins: {table['login'].nunique()}, written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
