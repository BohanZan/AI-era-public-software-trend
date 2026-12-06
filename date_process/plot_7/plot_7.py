"""Plot 7: geopolitical regions of the citizenship of GitHub users with more than 10,000 followers.

Population: GET /search/users?q=followers:>10000 type:user (one query, below the 1,000-result search limit), then one
profile read per user (GET /users/{login}). Cache: date_process/cache/plot_7/users.csv.

Citizenship, from Wikidata (structured, referenced). A user is kept only when one source gives an unambiguous answer:
1. username: Wikidata property P2037 (GitHub username) equals the login, exactly one matching item, one citizenship;
2. name: exactly one human item whose English label equals the GitHub profile name, all citizenships in one region.
A user with no such answer is removed from the sample, as specified. Values that are not countries (for example a
historical dynasty) are excluded and counted in the figure note. Only citizenship is read; no other attribute of a person
is used.

Regions (geopolitical grouping, fixed here and stated in the figure note):
- East Asia: China (incl. Hong Kong, Macau, Taiwan), Japan, the two Koreas, Mongolia.
- Central Asia: Kazakhstan, Uzbekistan, Turkmenistan, Kyrgyzstan, Tajikistan.
- Southeast Asia: ASEAN states and Timor-Leste.
- South Asia: India, Pakistan, Bangladesh, Sri Lanka, Nepal, Bhutan, Maldives, Afghanistan.
- SWANA (Southwest Asia and North Africa): Turkey, Iran, the Arab states of Southwest Asia, Israel, Palestine, and
  Egypt, Libya, Tunisia, Algeria, Morocco, Sudan.
- Europe: EU, EFTA and the UK; the Balkans; Eastern Europe; Russia, Ukraine, Belarus, Moldova; and the South Caucasus
  (Georgia, Armenia, Azerbaijan) and Cyprus, which are grouped with Europe here.
- North America: United States, Canada, Mexico.
- South America: the South American states.
- Oceania: Australia, New Zealand and the Pacific states.
- Other: all remaining countries (Africa, Central America, the Caribbean, and any country not listed above).

Outputs: data/plot_7_match.csv (login, followers, created_at, source, country, region),
results/plot_7_data.csv (region, users, share_pct), results/plot_7_zh.png and plot_7_en.png (all users with more than
10,000 followers), and results/plot_7_pre_ai_data.csv, plot_7_pre_ai_zh.png, plot_7_pre_ai_en.png (accounts created
before 2020-07-01, the GPT-3 release).
Style: horizontal bars, blue, shaded by value (darker = more users). Every region name and its value are written to the
right of the bar, so no label is cut off by a short bar.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

import common  # noqa: E402

FOLLOWERS = 10_000
QUERY = f"followers:>{FOLLOWERS} type:user"
USERS = common.CACHE / "plot_7" / f"users_followers_gt{FOLLOWERS}.csv"  # threshold in the name: no stale population
MATCH = common.DATA / "plot_7_match.csv"
SUMMARY = common.RESULTS / "plot_7_data.csv"
PRE_AI_SUMMARY = common.RESULTS / "plot_7_pre_ai_data.csv"
PRE_AI_CUTOFF = pd.Timestamp("2020-07-01", tz="UTC")  # GPT-3 release (README timeline: Jul. 2020)
PROFILE_FIELDS = ["login", "name", "location", "company", "blog", "bio", "followers", "public_repos", "created_at"]
ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {"Accept": "application/sparql-results+json", "User-Agent": "github-trend-study/1.0 (research)"}
COLORMAP = "Blues"
SHADE_RANGE = (0.35, 0.9)

REGIONS = {
    "east_asia": ("东亚", "East Asia", {
        "People's Republic of China", "China", "Hong Kong", "Macau", "Taiwan", "Republic of China", "Japan",
        "South Korea", "Republic of Korea", "North Korea", "Democratic People's Republic of Korea", "Mongolia",
    }),
    "central_asia": ("中亚", "Central Asia", {
        "Kazakhstan", "Uzbekistan", "Turkmenistan", "Kyrgyzstan", "Tajikistan",
    }),
    "southeast_asia": ("东南亚", "Southeast Asia", {
        "Indonesia", "Vietnam", "Viet Nam", "Thailand", "Malaysia", "Singapore", "Philippines", "Myanmar", "Cambodia",
        "Laos", "Brunei", "East Timor", "Timor-Leste",
    }),
    "south_asia": ("南亚", "South Asia", {
        "India", "Pakistan", "Bangladesh", "Sri Lanka", "Nepal", "Bhutan", "Maldives", "Afghanistan",
    }),
    "swana": ("中东地区", "SWANA", {
        "Turkey", "Türkiye", "Iran", "Iraq", "Israel", "Jordan", "Lebanon", "Syria", "Saudi Arabia",
        "United Arab Emirates", "Kuwait", "Qatar", "Bahrain", "Oman", "Yemen", "Palestine", "State of Palestine",
        "Egypt", "Libya", "Tunisia", "Algeria", "Morocco", "Sudan",
    }),
    "europe": ("欧洲", "Europe", {
        "United Kingdom", "Ireland", "France", "Germany", "Netherlands", "Kingdom of the Netherlands", "Belgium",
        "Luxembourg", "Austria", "Switzerland", "Liechtenstein", "Norway", "Iceland", "Denmark", "Kingdom of Denmark",
        "Sweden", "Finland", "Estonia", "Latvia", "Lithuania", "Poland", "Czech Republic", "Czechia", "Slovakia",
        "Hungary", "Romania", "Bulgaria", "Greece", "Italy", "Spain", "Portugal", "Malta", "Cyprus", "Croatia",
        "Slovenia", "Bosnia and Herzegovina", "Serbia", "Montenegro", "Albania", "North Macedonia", "Kosovo",
        "Russia", "Russian Federation", "Ukraine", "Belarus", "Moldova", "Georgia", "Armenia", "Azerbaijan",
    }),
    "north_america": ("北美", "North America", {
        "United States", "United States of America", "Canada", "Mexico",
    }),
    "south_america": ("南美", "South America", {
        "Brazil", "Argentina", "Chile", "Colombia", "Peru", "Uruguay", "Paraguay", "Bolivia", "Ecuador", "Venezuela",
        "Guyana", "Suriname",
    }),
    "oceania": ("大洋洲", "Oceania", {
        "Australia", "New Zealand", "Papua New Guinea", "Fiji", "Samoa", "Tonga", "Vanuatu", "Solomon Islands",
    }),
    "other": ("其他", "Other", set()),
}
ORDER = list(REGIONS)
NOT_A_COUNTRY = {"Ming dynasty"}  # Wikidata values that are not countries: excluded and named in the figure note


def region_of(country: str) -> str:
    for key, (_zh, _en, members) in REGIONS.items():
        if country in members:
            return key
    return "other"


def collect_users() -> pd.DataFrame:
    """Logins from the search (all pages), then one profile read per login. Cached in USERS."""
    if USERS.exists():
        return pd.read_csv(USERS, keep_default_na=False)
    logins: list[str] = []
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
        rows.append({field: profile.get(field) for field in PROFILE_FIELDS})
    table = pd.DataFrame(rows, columns=PROFILE_FIELDS)
    USERS.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(USERS, index=False)
    print(f"collected {len(table)} users (search total {data['total_count']})", flush=True)
    return table


def wikidata(query: str) -> list[dict]:
    for attempt in range(6):
        response = requests.get(ENDPOINT, headers=HEADERS, params={"query": query}, timeout=240)
        if response.status_code == 200:
            return response.json()["results"]["bindings"]
        time.sleep(20 * (attempt + 1))  # gateway timeouts are common on this endpoint
    raise RuntimeError(f"Wikidata query failed: HTTP {response.status_code}")


def match_by_username(logins: list[str]) -> list[dict]:
    values = " ".join(f'"{login}"' for login in logins)
    query = f"""
    SELECT ?login ?item ?country ?countryLabel WHERE {{
      VALUES ?login {{ {values} }}
      ?item wdt:P2037 ?login .
      OPTIONAL {{ ?item wdt:P27 ?country . }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}"""
    return wikidata(query)


def match_by_name(names: list[str]) -> list[dict]:
    values = " ".join('"' + name.replace('"', "").replace("\\", "") + '"@en' for name in names)
    query = f"""
    SELECT ?name ?item ?country ?countryLabel WHERE {{
      VALUES ?label {{ {values} }}
      ?item rdfs:label ?label ; wdt:P31 wd:Q5 ; wdt:P27 ?country .
      BIND(STR(?label) AS ?name)
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}"""
    return wikidata(query)


def match_users(users: pd.DataFrame) -> pd.DataFrame:
    """One row per user with a source. Users without an unambiguous answer are not in the result."""
    rows: list[dict] = []
    logins = list(users["login"])
    by_username: dict[str, list[dict]] = {}
    for start in range(0, len(logins), 40):
        for binding in match_by_username(logins[start : start + 40]):
            by_username.setdefault(binding["login"]["value"], []).append(binding)
        time.sleep(3)
    accepted: set[str] = set()
    for login, bindings in by_username.items():
        items = {b["item"]["value"] for b in bindings}
        countries = {b["countryLabel"]["value"] for b in bindings if "countryLabel" in b}
        if len(items) != 1 or len(countries) != 1:
            continue  # several items or several citizenships: ambiguous, goes to the name step
        country = countries.pop()
        rows.append({"login": login, "source": "wikidata_username", "country": country})  # NOT_A_COUNTRY is excluded later
        accepted.add(login)

    names = users.loc[~users["login"].isin(accepted), ["login", "name"]]
    names = names[names["name"].fillna("").str.strip() != ""]
    unique_names = sorted(set(names["name"].str.strip()))
    by_name: dict[str, list[dict]] = {}
    for start in range(0, len(unique_names), 20):
        for binding in match_by_name(unique_names[start : start + 20]):
            by_name.setdefault(binding["name"]["value"], []).append(binding)
        time.sleep(3)
    for _, row in names.iterrows():
        bindings = by_name.get(row["name"].strip(), [])
        items = {b["item"]["value"] for b in bindings}
        countries = sorted({b["countryLabel"]["value"] for b in bindings})
        if len(items) != 1 or not countries:
            continue
        regions = {region_of(c) for c in countries if c not in NOT_A_COUNTRY}
        if len(regions) != 1:
            continue  # several citizenships in different regions: ambiguous
        rows.append({"login": row["login"], "source": "wikidata_name", "country": " / ".join(countries)})
    return pd.DataFrame(rows, columns=["login", "source", "country"])


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame.groupby("region").size().reindex(ORDER, fill_value=0).rename("users").reset_index()
    counts["share_pct"] = 100.0 * counts["users"] / max(counts["users"].sum(), 1)
    return counts.sort_values("users", ascending=False).reset_index(drop=True)


def shade(value: float, top: float) -> tuple:
    low, high = SHADE_RANGE
    return plt.get_cmap(COLORMAP)(low + (high - low) * (value / top))


def draw(summary: pd.DataFrame, note: dict, stem: str) -> None:
    data = summary.sort_values("users", ascending=True)  # largest bar at the top
    top = max(data["users"].max(), 1)
    for lang in ("zh", "en"):
        common.set_style(lang)
        fig, ax = plt.subplots(figsize=(15, 9))
        bars = ax.barh(range(len(data)), data["users"], color=[shade(v, top) for v in data["users"]], height=0.78)
        ax.set_yticks([])
        ax.set_xlim(0, top * 1.75)  # room on the right for the name and the value
        ax.grid(True, axis="x", color="0.85", linewidth=1.0)
        ax.set_axisbelow(True)
        ax.set_xlabel("用户数" if lang == "zh" else "Number of users")
        for bar, key, count, share in zip(bars, data["region"], data["users"], data["share_pct"]):
            zh, en, _members = REGIONS[key]
            name = zh if lang == "zh" else en
            value = f"{count}  {share:.1f}%"
            ax.text(
                bar.get_x() + bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
                f"{name}  {value}", va="center", ha="left", fontsize=20, color="black",
            )
        if lang == "zh":
            text = (f"{note['scope_zh']}：共 {note['total']} 人。有可靠国籍来源 {note['kept']} 人；"
                    f"无可靠来源 {note['unsourced']} 人已移出样本；"
                    f"非国家来源 {note['excluded_zh']} 共 {note['excluded']} 人已排除。")
        else:
            text = (f"{note['scope_en']}: {note['total']} users. {note['kept']} with a reliable citizenship source; "
                    f"{note['unsourced']} without a reliable source removed from the sample; "
                    f"{note['excluded']} excluded as non-country sources: {note['excluded_en']}.")
        fig.text(0.01, -0.06, text, fontsize=20, ha="left", va="top", wrap=True)
        common.save(fig, stem, lang)


def main() -> None:
    users = collect_users()
    matched = match_users(users)
    matched = matched.merge(users[["login", "followers", "created_at"]], on="login", how="left")
    matched["excluded"] = matched["country"].isin(NOT_A_COUNTRY)
    matched["region"] = matched["country"].map(lambda c: "" if c in NOT_A_COUNTRY else region_of(c.split(" / ")[0]))
    matched.to_csv(MATCH, index=False)
    kept = matched[~matched["excluded"]]
    excluded = matched[matched["excluded"]]

    created = pd.to_datetime(users["created_at"], utc=True, errors="coerce")
    early = set(users.loc[created < PRE_AI_CUTOFF, "login"])
    summary = summarize(kept)
    summary.to_csv(SUMMARY, index=False)
    draw(summary, {
        "scope_zh": f"范围：粉丝数 > {FOLLOWERS:,} 的全部用户",
        "scope_en": f"Scope: all users with more than {FOLLOWERS:,} followers",
        "total": len(users), "kept": len(kept), "unsourced": len(users) - len(matched), "excluded": len(excluded),
        "excluded_zh": "、".join(sorted(set(excluded["country"]))) or "无",
        "excluded_en": ", ".join(sorted(set(excluded["country"]))) or "none",
    }, "plot_7")

    early_kept = kept[kept["login"].isin(early)]
    early_summary = summarize(early_kept)
    early_summary.to_csv(PRE_AI_SUMMARY, index=False)
    draw(early_summary, {
        "scope_zh": "范围：GitHub 账号创建于 2020-07-01 之前的用户",
        "scope_en": "Scope: accounts created before 2020-07-01",
        "total": len(early), "kept": len(early_kept),
        "unsourced": len(early) - int(matched["login"].isin(early).sum()),
        "excluded": int(excluded["login"].isin(early).sum()),
        "excluded_zh": "、".join(sorted(set(excluded["country"]))) or "无",
        "excluded_en": ", ".join(sorted(set(excluded["country"]))) or "none",
    }, "plot_7_pre_ai")
    print(summary.to_string(index=False), flush=True)
    print(early_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
