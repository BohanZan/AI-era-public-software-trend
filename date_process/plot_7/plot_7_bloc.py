"""Plot 7: geopolitical blocs of the citizenship of GitHub users with more than 12,000 followers.

Input: data/plot_7_nationality.csv (one row per matched user, from plot_7_nationality.py, country as stated on
Wikidata). Only citizenship is used. Nothing else about a person is read or shown.

Blocs are assigned by country, with these rules (stated in the figure note and in REPORT.md):
- Western alliance: members of the EU, EFTA or NATO; the United Kingdom, Canada, the United States; US treaty allies
  in the Asia-Pacific (Japan, South Korea, Australia, New Zealand, the Philippines); Turkey (NATO).
- China: the People's Republic of China, including Hong Kong, Macau and Taiwan.
- Russia and the post-Soviet states: Russia, Ukraine, Belarus, Moldova, the South Caucasus and Central Asia.
- Global South: Latin America, Africa, the Middle East (excluding Turkey), South Asia and Southeast Asia
  (excluding the Philippines).
A country that cannot be assigned, or a Wikidata value that is not a country (for example a historical dynasty),
is excluded and counted in the figure note. It is never counted in a bloc.

Output: data/plot_7_bloc.csv (login, source, country, bloc), results/plot_7_data.csv (bloc, users, share_pct),
results/plot_7_zh.png and results/plot_7_en.png. Bars are blue, shaded by value (darker = more users). The bloc name
is written in white inside the bar when it fits; otherwise it is written in dark text beside the count, so no name
is cut off by a short bar.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import common  # noqa: E402

USERS = common.CACHE / "plot_7" / "users.csv"
MATCHED = common.DATA / "plot_7_nationality.csv"
OUT = common.DATA / "plot_7_bloc.csv"
SUMMARY = common.RESULTS / "plot_7_data.csv"
COLORMAP = "Blues"
SHADE_RANGE = (0.45, 0.9)  # colour map positions for the smallest and the largest bar: keeps white text readable
PAD_PX = 10  # clear space between a white name and the bar edges

BLOCS = {
    "western": {
        "en": "Western alliance", "zh": "西方联盟",
        "countries": {
            "United States", "Canada", "United Kingdom", "Ireland", "France", "Germany", "Netherlands",
            "Kingdom of the Netherlands", "Belgium", "Luxembourg", "Austria", "Switzerland", "Norway", "Iceland",
            "Denmark", "Kingdom of Denmark", "Sweden", "Finland", "Italy", "Spain", "Portugal", "Greece", "Poland",
            "Czech Republic", "Czechia", "Slovakia", "Hungary", "Romania", "Bulgaria", "Croatia", "Slovenia",
            "Lithuania", "Latvia", "Estonia", "Malta", "Cyprus", "Albania", "North Macedonia", "Montenegro",
            "Japan", "South Korea", "Republic of Korea", "Australia", "New Zealand", "Philippines", "Turkey", "Türkiye",
        },
    },
    "china": {
        "en": "China (incl. HK, Macau, Taiwan)", "zh": "中国（含香港、澳门、台湾）",
        "countries": {
            "People's Republic of China", "China", "Hong Kong", "Macau", "Taiwan", "Republic of China",
        },
    },
    "post_soviet": {
        "en": "Russia and post-Soviet states", "zh": "俄罗斯与后苏联国家",
        "countries": {
            "Russia", "Ukraine", "Belarus", "Moldova", "Georgia", "Armenia", "Azerbaijan",
            "Kazakhstan", "Uzbekistan", "Kyrgyzstan", "Tajikistan", "Turkmenistan",
        },
    },
    "global_south": {
        "en": "Global South", "zh": "全球南方",
        "countries": {
            # Latin America
            "Mexico", "Brazil", "Argentina", "Chile", "Colombia", "Peru", "Uruguay", "Venezuela", "Ecuador", "Bolivia",
            "Paraguay", "Costa Rica", "Panama", "Cuba", "Dominican Republic", "Guatemala", "Honduras", "El Salvador",
            "Nicaragua", "Jamaica", "Trinidad and Tobago",
            # Africa
            "Nigeria", "South Africa", "Egypt", "Kenya", "Morocco", "Ethiopia", "Ghana", "Algeria", "Tunisia",
            "Uganda", "Tanzania", "Rwanda", "Senegal", "Cameroon", "Côte d'Ivoire", "Zimbabwe", "Zambia", "Sudan",
            "Democratic Republic of the Congo", "Angola", "Mozambique", "Madagascar", "Mali", "Burkina Faso", "Niger",
            # Middle East (Turkey is in the Western alliance)
            "Israel", "Iran", "Saudi Arabia", "United Arab Emirates", "Iraq", "Jordan", "Lebanon", "Syria", "Kuwait",
            "Qatar", "Bahrain", "Oman", "Yemen", "Palestine",
            # South Asia
            "India", "Pakistan", "Bangladesh", "Sri Lanka", "Nepal", "Bhutan", "Maldives", "Afghanistan",
            # Southeast Asia (Philippines is in the Western alliance)
            "Indonesia", "Vietnam", "Viet Nam", "Thailand", "Malaysia", "Singapore", "Myanmar", "Cambodia", "Laos",
            "Brunei",
        },
    },
}
ORDER = ["western", "china", "post_soviet", "global_south"]
# Wikidata values that are not countries: excluded, and named (zh, en) in the figure note
NOT_A_COUNTRY = {"Ming dynasty": ("明朝（历史政权）", "Ming dynasty (historical regime)")}


# Pre-AI scope: accounts created before the GPT-3 release (README timeline: Jul. 2020). GitHub began in 2008; the
# earliest account in the sample was created in 2007, so the scope runs from the start of GitHub to the cut-off.
PRE_AI_CUTOFF = pd.Timestamp("2020-07-01", tz="UTC")
SCOPES = {
    "plot_7": {
        "zh": "范围：全部粉丝数 > 12,000 的用户。",
        "en": "Scope: all users with more than 12,000 followers.",
    },
    "plot_7_pre_ai": {
        "zh": "范围：GitHub 账号创建于 2020-07-01（GPT-3 发布）之前的用户。",
        "en": "Scope: users whose GitHub account was created before 2020-07-01 (GPT-3 release).",
    },
}


def bloc_of(country: str) -> str | None:
    for key, spec in BLOCS.items():
        if country in spec["countries"]:
            return key
    return None


def main() -> None:
    users = pd.read_csv(USERS, keep_default_na=False)
    matched = pd.read_csv(MATCHED, keep_default_na=False)
    matched["bloc"] = matched["country"].map(lambda c: bloc_of(c.split(" / ")[0]) or "")
    excluded = matched[matched["bloc"] == ""]
    kept = matched[matched["bloc"] != ""]
    matched.to_csv(OUT, index=False)

    summary = kept.groupby("bloc").size().reindex(ORDER, fill_value=0).rename("users").reset_index()
    summary["share_pct"] = 100 * summary["users"] / summary["users"].sum()
    summary = summary.sort_values("users", ascending=False)
    summary.to_csv(SUMMARY, index=False)

    counts = {
        "total": len(users),
        "sourced": len(matched),
        "unsourced": len(users) - len(matched),
        "excluded": len(excluded),
        "kept": len(kept),
        "excluded_names": sorted(set(excluded["country"])),
    }
    print(counts, flush=True)
    print(summary.to_string(index=False), flush=True)
    draw(summary, counts, "plot_7")
    run_pre_ai(users, matched)


def summarize_blocs(matched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bloc of every matched row, the rows that counted, and the per-bloc table (largest first)."""
    matched = matched.copy()
    matched["bloc"] = matched["country"].map(lambda c: bloc_of(c.split(" / ")[0]) or "")
    kept = matched[matched["bloc"] != ""]
    excluded = matched[matched["bloc"] == ""]
    summary = kept.groupby("bloc").size().reindex(ORDER, fill_value=0).rename("users").reset_index()
    summary["share_pct"] = 100 * summary["users"] / max(summary["users"].sum(), 1)
    return matched, excluded, summary.sort_values("users", ascending=False)


def run_pre_ai(users: pd.DataFrame, matched: pd.DataFrame) -> None:
    """Same blocs and style, restricted to accounts created before PRE_AI_CUTOFF."""
    created = pd.to_datetime(users["created_at"], utc=True, errors="coerce")
    early = set(users.loc[created < PRE_AI_CUTOFF, "login"])
    subset = matched[matched["login"].isin(early)]
    labelled, excluded, summary = summarize_blocs(subset)
    labelled.to_csv(common.DATA / "plot_7_pre_ai_bloc.csv", index=False)
    summary.to_csv(common.RESULTS / "plot_7_pre_ai_data.csv", index=False)
    counts = {
        "total": len(early),
        "sourced": len(subset),
        "unsourced": len(early) - len(subset),
        "excluded": len(excluded),
        "kept": int(summary["users"].sum()),
        "excluded_names": sorted(set(excluded["country"])),
    }
    print("pre-AI", counts, flush=True)
    print(summary.to_string(index=False), flush=True)
    draw(summary, counts, "plot_7_pre_ai")


def shade(value: float, top: float) -> tuple:
    cmap = plt.get_cmap(COLORMAP)
    low, high = SHADE_RANGE
    return cmap(low + (high - low) * (value / top))


def draw(summary: pd.DataFrame, counts: dict, stem: str) -> None:
    data = summary.sort_values("users", ascending=True)  # largest bar at the top
    top = data["users"].max()
    for lang in ("zh", "en"):
        common.set_style(lang)
        fig, ax = plt.subplots(figsize=(15, 8))
        bars = ax.barh(range(len(data)), data["users"], color=[shade(v, top) for v in data["users"]], height=0.78)
        ax.set_yticks([])
        ax.set_xlim(0, top * 1.3)
        ax.grid(True, axis="x", color="0.85", linewidth=1.0)
        ax.set_axisbelow(True)
        ax.set_xlabel("用户数" if lang == "zh" else "Number of users")
        renderer = fig.canvas.get_renderer()
        for bar, key, count, share in zip(bars, data["bloc"], data["users"], data["share_pct"]):
            name = BLOCS[key][lang]
            y = bar.get_y() + bar.get_height() / 2
            value = f"{count}（{share:.1f}%）" if lang == "zh" else f"{count} ({share:.1f}%)"
            probe = ax.text(0, 0, name, fontsize=20, fontweight="bold")
            name_px = probe.get_window_extent(renderer).width
            probe.remove()
            bar_px = bar.get_window_extent(renderer).width
            if name_px + 2 * PAD_PX <= bar_px:  # fits inside the bar: white, left-aligned, inside
                ax.text(bar.get_x() + 0.012 * top, y, name, va="center", ha="left", fontsize=20,
                        color="white", fontweight="bold")
                ax.text(bar.get_x() + bar.get_width() * 1.01, y, value, va="center", ha="left", fontsize=20)
            else:  # too short for the name: dark name after the value, nothing is cut off
                ax.text(bar.get_x() + bar.get_width() * 1.01, y, f"{value}  {name}", va="center", ha="left",
                        fontsize=20, color="black")
        excluded = ", ".join(NOT_A_COUNTRY.get(name, (name, name))[0 if lang == "zh" else 1] for name in counts["excluded_names"])
        if lang == "zh":
            note = (f"共 {counts['total']} 个用户（粉丝数 > 12,000）。有国籍来源 {counts['sourced']} 人；"
                    f"排除 {counts['excluded']} 人（来源为 {excluded}，不是国家），计入 {counts['kept']} 人。\n"
                    f"无可靠来源 {counts['unsourced']} 人，已移出样本。")
        else:
            note = (f"{counts['total']} users with more than 12,000 followers. {counts['sourced']} with a citizenship source; "
                    f"{counts['excluded']} excluded (source is {excluded}, not a country), {counts['kept']} counted.\n"
                    f"{counts['unsourced']} with no reliable source, removed from the sample.")
        fig.text(0.01, -0.12, SCOPES[stem][lang] + "\n" + note, fontsize=20, ha="left", va="top")
        common.save(fig, stem, lang)


if __name__ == "__main__":
    main()
