"""Plot 7, step 2: country of citizenship (P27) of the users, matched by GitHub username (P2037) on Wikidata.

Wikidata is the first source because it is structured and each value has a reference. A user is matched only when
Wikidata states that person's GitHub username equals the login exactly. Users without a match go to the web-search
step (plot 7 step 3). No attribute other than citizenship is read.

Output: date_process/cache/plot_7/wikidata_citizenship.csv (login, wikidata_item, citizenship_label, citizenship_qid).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

import common  # noqa: E402

USERS = common.CACHE / "plot_7" / "users.csv"
OUT = common.CACHE / "plot_7" / "wikidata_citizenship.csv"
ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {"Accept": "application/sparql-results+json", "User-Agent": "github-trend-study/1.0 (research)"}


def query(logins: list[str]) -> list[dict]:
    values = " ".join(f'"{login}"' for login in logins)
    sparql = f"""
    SELECT ?login ?item ?country ?countryLabel WHERE {{
      VALUES ?login {{ {values} }}
      ?item wdt:P2037 ?login .
      OPTIONAL {{ ?item wdt:P27 ?country . }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}"""
    response = requests.get(ENDPOINT, headers=HEADERS, params={"query": sparql}, timeout=120)
    response.raise_for_status()
    return response.json()["results"]["bindings"]


def main() -> None:
    logins = list(pd.read_csv(USERS)["login"].dropna())
    rows = []
    for start in range(0, len(logins), 50):
        for binding in query(logins[start : start + 50]):
            country = binding.get("country")
            rows.append(
                {
                    "login": binding["login"]["value"],
                    "wikidata_item": binding["item"]["value"].rsplit("/", 1)[-1],
                    "citizenship_qid": country["value"].rsplit("/", 1)[-1] if country else "",
                    "citizenship_label": binding["countryLabel"]["value"] if country else "",
                }
            )
    table = pd.DataFrame(rows, columns=["login", "wikidata_item", "citizenship_qid", "citizenship_label"])
    table.to_csv(OUT, index=False)
    matched = table["login"].nunique()
    with_citizenship = table.loc[table["citizenship_qid"] != "", "login"].nunique()
    print(f"matched users: {matched} of {len(logins)}; with a citizenship statement: {with_citizenship}", flush=True)


if __name__ == "__main__":
    main()
