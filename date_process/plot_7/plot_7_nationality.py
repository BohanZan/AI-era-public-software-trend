"""Plot 7: citizenship of GitHub users with more than 12,000 followers, grouped into geopolitical regions.

Population: 275 users from GET /search/users?q=followers:>12000 type:user (cache/plot_7/users.csv, collected by
collect_users.py). Only citizenship is used; no other personal attribute is read or plotted.

Sources, in order (structured, referenced; a user is kept only when one source gives an unambiguous answer):
1. Wikidata, GitHub username property P2037 equal to the login (plot_7/wikidata_citizenship.csv, earlier step).
2. Wikidata, English label of a human item equal to the GitHub profile name, exactly one such item, citizenship P27.
   Multi-citizenship people whose citizenships fall in different regions are excluded as ambiguous.
Users with no answer are removed from the sample, as specified (no web-search result, no entry).

Regions follow the geopolitical grouping in REGION_OF below; countries not listed are reported as 'Other'.
Output: data/plot_7_nationality.csv (login, source, country, region), results/plot_7_data.csv (region, users, share),
results/plot_7_zh.png and results/plot_7_en.png (horizontal bars, blue, region names in white inside each bar).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

import common  # noqa: E402

ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {"Accept": "application/sparql-results+json", "User-Agent": "github-trend-study/1.0 (research)"}
USERS = common.CACHE / "plot_7" / "users.csv"
BY_USERNAME = common.CACHE / "plot_7" / "wikidata_citizenship.csv"
BY_NAME = common.CACHE / "plot_7" / "wikidata_name.csv"
OUT = common.DATA / "plot_7_nationality.csv"
SUMMARY = common.RESULTS / "plot_7_data.csv"

REGION_OF = {
    "United States": "North America", "Canada": "North America",
    "Mexico": "Latin America", "Brazil": "Latin America", "Argentina": "Latin America", "Colombia": "Latin America",
    "Chile": "Latin America", "Peru": "Latin America", "Uruguay": "Latin America", "Venezuela": "Latin America",
    "United Kingdom": "Western Europe", "Ireland": "Western Europe", "France": "Western Europe",
    "Germany": "Western Europe", "Netherlands": "Western Europe", "Belgium": "Western Europe",
    "Switzerland": "Western Europe", "Austria": "Western Europe", "Spain": "Western Europe",
    "Portugal": "Western Europe", "Italy": "Western Europe", "Greece": "Western Europe", "Sweden": "Western Europe",
    "Norway": "Western Europe", "Denmark": "Western Europe", "Finland": "Western Europe", "Iceland": "Western Europe",
    "Luxembourg": "Western Europe",
    "Russia": "Eastern Europe and Russia", "Ukraine": "Eastern Europe and Russia", "Poland": "Eastern Europe and Russia",
    "Czech Republic": "Eastern Europe and Russia", "Romania": "Eastern Europe and Russia",
    "Hungary": "Eastern Europe and Russia", "Bulgaria": "Eastern Europe and Russia", "Serbia": "Eastern Europe and Russia",
    "Belarus": "Eastern Europe and Russia", "Slovakia": "Eastern Europe and Russia", "Croatia": "Eastern Europe and Russia",
    "Lithuania": "Eastern Europe and Russia", "Latvia": "Eastern Europe and Russia", "Estonia": "Eastern Europe and Russia",
    "China": "East Asia", "Japan": "East Asia", "South Korea": "East Asia", "Taiwan": "East Asia", "Hong Kong": "East Asia",
    "India": "South Asia", "Pakistan": "South Asia", "Bangladesh": "South Asia", "Sri Lanka": "South Asia", "Nepal": "South Asia",
    "Singapore": "Southeast Asia", "Vietnam": "Southeast Asia", "Indonesia": "Southeast Asia",
    "Philippines": "Southeast Asia", "Thailand": "Southeast Asia", "Malaysia": "Southeast Asia",
    "Iran": "Middle East", "Israel": "Middle East", "Turkey": "Middle East", "Saudi Arabia": "Middle East",
    "United Arab Emirates": "Middle East", "Iraq": "Middle East", "Jordan": "Middle East", "Lebanon": "Middle East",
    "Nigeria": "Africa", "South Africa": "Africa", "Egypt": "Africa", "Kenya": "Africa", "Morocco": "Africa",
    "Ethiopia": "Africa", "Ghana": "Africa", "Algeria": "Africa", "Tunisia": "Africa",
    "Australia": "Oceania", "New Zealand": "Oceania",
}
# Wikidata English labels that differ from the names above
REGION_OF.update({
    "United States of America": "North America", "Czechia": "Eastern Europe and Russia",
    "Türkiye": "Middle East", "Viet Nam": "Southeast Asia", "Republic of Korea": "East Asia",
    "Iran, Islamic Republic of": "Middle East",
})


def wikidata(query: str) -> list[dict]:
    for attempt in range(6):
        response = requests.get(ENDPOINT, headers=HEADERS, params={"query": query}, timeout=240)
        if response.status_code == 200:
            return response.json()["results"]["bindings"]
        time.sleep(20 * (attempt + 1))  # gateway timeouts are common on this endpoint
    raise RuntimeError(f"Wikidata query failed: HTTP {response.status_code}")


def match_by_name(names: list[str]) -> list[dict]:
    """Human items whose English label equals a profile name, with citizenship statements."""
    values = " ".join('"' + name.replace('"', "").replace("\\", "") + '"@en' for name in names)
    query = f"""
    SELECT ?name ?item ?country ?countryLabel WHERE {{
      VALUES ?label {{ {values} }}
      ?item rdfs:label ?label ; wdt:P31 wd:Q5 ; wdt:P27 ?country .
      BIND(STR(?label) AS ?name)
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}"""
    return wikidata(query)


def main() -> None:
    users = pd.read_csv(USERS, keep_default_na=False)
    by_username = pd.read_csv(BY_USERNAME, keep_default_na=False)
    answered = by_username[by_username["citizenship_qid"] != ""].groupby("login")["citizenship_label"].agg(lambda s: sorted(set(s)))
    unique_item = by_username.groupby("login")["wikidata_item"].nunique()
    accepted = {login: labels for login, labels in answered.items() if unique_item.get(login, 0) == 1 and len(labels) == 1}
    rows = [{"login": login, "source": "wikidata_username", "country": labels[0]} for login, labels in accepted.items()]

    rest = users[(users["name"].str.strip() != "") & (~users["login"].isin(accepted.keys()))]
    names = sorted(set(rest["name"].str.strip()))
    if BY_NAME.exists():
        found = pd.read_csv(BY_NAME, keep_default_na=False)
    else:
        bindings = []
        for start in range(0, len(names), 20):
            bindings += match_by_name(names[start : start + 20])
            time.sleep(3)
        found = pd.DataFrame(
            [{"name": b["name"]["value"], "item": b["item"]["value"], "country": b["countryLabel"]["value"]} for b in bindings],
            columns=["name", "item", "country"],
        )
        found.to_csv(BY_NAME, index=False)
    items_per_name = found.groupby("name")["item"].nunique()
    unique_names = items_per_name[items_per_name == 1].index
    for name in unique_names:
        countries = sorted(set(found.loc[found["name"] == name, "country"]))
        regions = {REGION_OF.get(c, "Other") for c in countries}
        if len(regions) != 1:
            continue  # citizenships in different regions: ambiguous for a regional count
        for login in rest.loc[rest["name"].str.strip() == name, "login"]:
            rows.append({"login": login, "source": "wikidata_name", "country": " / ".join(countries)})

    table = pd.DataFrame(rows, columns=["login", "source", "country"])
    table["region"] = table["country"].map(lambda c: REGION_OF.get(c.split(" / ")[0], "Other"))
    table.to_csv(OUT, index=False)
    dropped = len(users) - len(table)
    summary = (
        table.groupby("region").size().rename("users").reset_index().sort_values("users", ascending=False)
    )
    summary["share_pct"] = 100 * summary["users"] / summary["users"].sum()
    summary.to_csv(SUMMARY, index=False)
    print(f"users {len(users)}; kept {len(table)}; removed {dropped}", flush=True)
    print(table["source"].value_counts().to_string(), flush=True)
    print(summary.to_string(index=False), flush=True)
    draw(summary, dropped, len(users))


def draw(summary: pd.DataFrame, dropped: int, total: int) -> None:
    labels_zh = {
        "North America": "北美", "Latin America": "拉丁美洲", "Western Europe": "西欧", "Eastern Europe and Russia": "东欧与俄罗斯",
        "East Asia": "东亚", "South Asia": "南亚", "Southeast Asia": "东南亚", "Middle East": "中东", "Africa": "非洲",
        "Oceania": "大洋洲", "Other": "其他",
    }
    for lang in ("zh", "en"):
        common.set_style(lang)
        data = summary.sort_values("users", ascending=True)
        fig, ax = plt.subplots(figsize=(15, 9))
        names = [labels_zh.get(r, r) if lang == "zh" else r for r in data["region"]]
        bars = ax.barh(names, data["users"], color="#1f5fbf", height=0.78)
        for bar, count, share in zip(bars, data["users"], data["share_pct"]):
            ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2, f"{count}（{share:.1f}%）" if lang == "zh" else f"{count} ({share:.1f}%)",
                    va="center", ha="left", fontsize=20)
            ax.text(bar.get_width() * 0.02, bar.get_y() + bar.get_height() / 2, names[list(bars).index(bar)],
                    va="center", ha="left", fontsize=20, color="white", fontweight="bold")
        ax.set_xlabel("用户数" if lang == "zh" else "Number of users")
        ax.set_xlim(0, data["users"].max() * 1.25)
        ax.set_yticks([])
        ax.grid(True, axis="x", color="0.75", linewidth=1.0)
        ax.set_axisbelow(True)
        note = (f"去除 {dropped} 人（无可靠国籍来源）；共 {total} 人" if lang == "zh"
                else f"{dropped} users removed (no reliable citizenship source); {total} users in total")
        fig.text(0.01, -0.02, note, fontsize=20, ha="left")
        common.save(fig, "plot_7", lang)


if __name__ == "__main__":
    main()
