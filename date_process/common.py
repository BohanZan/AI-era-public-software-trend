"""Shared helpers for the date_process plot scripts.

Data snapshots collected from the APIs and the dataset are kept in data/ (tracked in git). Regenerable downloads and
API caches (benchmark archive, HF parquet extracts, Plot 1.2 commit histories, Plot 7 profiles) are kept in cache/
(git-ignored). Each plot script writes its processed table to results/<plot>_data.csv and draws
results/<plot>_zh.png and results/<plot>_en.png.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import httpx  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from git_miner.api.client import GitHubAPIClient  # noqa: E402
from git_miner.api.exceptions import GitHubAPIError, RateLimitError, ResourceNotFoundError  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
from matplotlib.transforms import blended_transform_factory, offset_copy  # noqa: E402

DATE_PROCESS = Path(__file__).resolve().parent
PROJECT = DATE_PROCESS.parent
RESULTS = DATE_PROCESS / "results"
DATA = DATE_PROCESS / "data"  # collected snapshots (tracked)
CACHE = DATE_PROCESS / "cache"  # regenerable downloads and API caches (git-ignored)

FIRST_MONTH = "2018-01"  # README: starting time 2018
LAST_MONTH = "2026-10"  # README end: Dec 2026 is partial and Nov 2026 is cut too (its star counts are right-censored)
DATASET_END = pd.Timestamp("2025-07-23")  # GH Archive window end (UTC) of github-repos-metadata-40M
DATA_LAST_MONTH = (DATASET_END.to_period("M") - 1).strftime("%Y-%m")  # last complete month of that window
HF_REPO = "ibragim-bad/github-repos-metadata-40M"
EPOCH_ZIP_URL = "https://epoch.ai/data/benchmark_data.zip"
FONT = {"zh": "Microsoft YaHei", "en": "Times New Roman"}
LINE_COLOR = "#1f4e79"
SECOND_COLOR = "#c55a11"
THIRD_COLOR = "#548235"
BAND_COLOR = "#9dc3e6"
BOOT_SEED = 20261205
BOOT_REPS = 2000
EVENT_LABEL = {"zh": "模型发布", "en": "Model release"}
# Model releases that changed the model or code market. On each time axis they get a vertical line and a name; the
# other README releases keep only their triangle. Each name must equal a model name in the README timeline table.
PHASE_TRANSITIONS = ("GPT-4", "GitHub Copilot", "DeepSeek V4 Pro", "Claude Code", "GPT-6 Astra")
NAME_BOX = {"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85}


def months(first: str = FIRST_MONTH, last: str = LAST_MONTH) -> list[str]:
    return [str(p) for p in pd.period_range(first, last, freq="M")]


def month_starts(labels: list[str]) -> pd.DatetimeIndex:
    return pd.PeriodIndex(labels, freq="M").to_timestamp()


def append_row(path: Path, record: dict, columns: list[str]) -> None:
    """Append one record in a fixed column order, so every row lines up with the header."""
    pd.DataFrame([record], columns=columns).to_csv(path, mode="a", header=not path.exists(), index=False)


def bootstrap_ci(values: np.ndarray, statistic, rng: np.random.Generator, reps: int = BOOT_REPS) -> tuple[float, float]:
    """95% percentile bootstrap interval of statistic(values), resampling with replacement."""
    if values.size < 2:
        return np.nan, np.nan
    draws = rng.choice(values, size=(reps, values.size), replace=True)
    low, high = np.percentile(statistic(draws, axis=1), [2.5, 97.5])
    return float(low), float(high)


# --------------------------------------------------------------------------- GitHub
def github_token() -> str | None:
    return os.environ.get("GITHUB_TOKEN") or None


async def github_call(method, **kwargs):
    """Run one GitHubAPIClient method; wait out rate limits and retry API or network errors.

    Returns None when GitHub answers 404 (resource not found).
    """
    failures = 0
    while True:
        try:
            return await method(**kwargs)
        except RateLimitError as err:
            wait = max(err.reset_at - time.time(), 0) + 5
            print(f"  rate limit reached, sleeping {wait:.0f}s", flush=True)
            await asyncio.sleep(wait)
        except ResourceNotFoundError:
            return None
        except httpx.HTTPStatusError:
            raise  # a status such as 301 after a rename is not transient: no retries
        except (GitHubAPIError, httpx.HTTPError) as err:
            failures += 1
            if failures > 5:
                raise
            print(f"  GitHub or network error, retry {failures}: {err!r}", flush=True)
            await asyncio.sleep(30)


async def search_page(client: GitHubAPIClient, query: str, page: int, per_page: int = 100) -> dict:
    """One Search API page. Incomplete (timed-out) results are retried and never cached."""
    for attempt in range(4):
        reply = await github_call(client.search_repositories, query=query, per_page=per_page, page=page)
        if not reply.get("incomplete_results"):
            return reply
        print(f"  incomplete search results, retry {attempt + 1}: {query}", flush=True)
        await asyncio.sleep(15)
    raise RuntimeError(f"incomplete search results persist: {query}")


def rest_get(url: str, params: dict | None = None) -> requests.Response:
    """GET one REST resource. Rate limits and network errors are waited out; other answers are returned.

    The caller interprets 200, 202 (statistics still being computed), 204, 404, 409 and 422 itself.
    """
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "github-trend-study",
    }
    token = github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    failures = 0
    while True:
        try:
            response = requests.get(url, headers=headers, params=params, timeout=60)
        except requests.RequestException as err:
            failures += 1
            if failures > 5:
                raise
            print(f"  network error, retry {failures}: {err}", flush=True)
            time.sleep(30)
            continue
        if response.status_code not in (403, 429) or "rate limit" not in response.text.lower():
            return response
        if "Retry-After" in response.headers:
            wait = int(response.headers["Retry-After"]) + 5
        elif response.headers.get("X-RateLimit-Remaining") == "0":
            wait = max(int(response.headers["X-RateLimit-Reset"]) - time.time(), 0) + 5
        else:
            wait = 60
        print(f"  rate limit reached, sleeping {wait:.0f}s", flush=True)
        time.sleep(wait)


GRAPHQL_URL = "https://api.github.com/graphql"


def github_graphql(query: str, variables: dict) -> dict:
    """Run one GraphQL query and return its `data`.

    Rate limits are waited out. HTML or network failures and answers with `errors` are retried. A field that GitHub
    still reports as SERVICE_UNAVAILABLE after three retries is returned as null, and the caller counts it as unknown.
    Any other error is retried eight times and then raised.
    """
    headers = {"Accept": "application/json", "User-Agent": "github-trend-study"}
    token = github_token()
    if token:
        headers["Authorization"] = f"bearer {token}"
    failures = 0
    while True:
        reason = ""
        try:
            response = requests.post(GRAPHQL_URL, headers=headers, json={"query": query, "variables": variables}, timeout=180)
        except requests.RequestException as err:
            reason = repr(err)
        else:
            if "rate limit" in response.text.lower() or "rate_limited" in response.text.lower():
                print("  GraphQL rate limit reached, sleeping 300s", flush=True)
                time.sleep(300)
                continue
            try:
                body = response.json()
            except ValueError:
                reason = f"HTTP {response.status_code} without JSON"
            else:
                data = body.get("data")
                errors = body.get("errors") or []
                if not errors and data is not None:
                    return data
                reason = str(errors)[:300]
                unavailable_only = data is not None and bool(errors) and all(e.get("type") == "SERVICE_UNAVAILABLE" for e in errors)
                if unavailable_only and failures >= 3:
                    print(f"  GraphQL: {len(errors)} unavailable field(s) kept as unknown", flush=True)
                    return data
        failures += 1
        if failures > 8:
            raise RuntimeError(f"GraphQL query failed: {reason}")
        print(f"  GraphQL retry {failures}: {reason}", flush=True)
        time.sleep(min(120, 15 * failures))


def last_page(link_header: str) -> int:
    """Page number of rel="last" in a GitHub Link header (1 when the response is not paginated)."""
    from urllib.parse import parse_qs, urlparse

    for part in link_header.split(","):
        if 'rel="last"' in part:
            url = part[part.index("<") + 1 : part.index(">")]
            return int(parse_qs(urlparse(url).query)["page"][0])
    return 1


# Star buckets used by plots 2.1, 3 and 5. The buckets partition all non-fork repositories.
COUNT_COLUMNS = {
    "total": None,
    "stars_0": "stars:0",
    "stars_1_10": "stars:1..10",
    "stars_11_100": "stars:11..100",
    "stars_101_1000": "stars:101..1000",
    "stars_gt_1000": "stars:>1000",
}
COUNTS_FILE = DATA / "github_monthly_counts.csv"
COUNT_HEADER = ["month", *COUNT_COLUMNS, "partition_ok"]


def created_range(label: str) -> str:
    period = pd.Period(label, freq="M")
    return f"created:{period.start_time:%Y-%m-%d}..{period.end_time:%Y-%m-%d}"


async def _fetch_missing_counts(labels: list[str]) -> None:
    done = set(pd.read_csv(COUNTS_FILE, dtype={"month": str})["month"]) if COUNTS_FILE.exists() else set()
    todo = [label for label in labels if label not in done]
    if not todo:
        return
    DATA.mkdir(parents=True, exist_ok=True)
    async with GitHubAPIClient(token=github_token()) as client:
        for label in todo:
            row = {"month": label}
            for column, star_filter in COUNT_COLUMNS.items():
                query = " ".join(part for part in ["fork:false", created_range(label), star_filter] if part)
                row[column] = (await search_page(client, query, page=1, per_page=1))["total_count"]
            buckets = sum(row[column] for column in COUNT_COLUMNS if column != "total")
            row["partition_ok"] = buckets == row["total"]
            append_row(COUNTS_FILE, row, COUNT_HEADER)
            print(f"{label} total={row['total']} partition_ok={row['partition_ok']}", flush=True)


def load_counts() -> pd.DataFrame:
    """Monthly counts of new non-fork repositories by star bucket (GitHub Search API, cached).

    The six queries of a month run one after another while stars keep arriving, so the five star buckets
    can differ from the total by a few repositories. Gaps up to 0.01% of the total are accepted.
    """
    labels = months()
    asyncio.run(_fetch_missing_counts(labels))
    table = pd.read_csv(COUNTS_FILE, dtype={"month": str}).drop_duplicates("month", keep="last")
    table = table.set_index("month").loc[labels].reset_index()
    buckets = table[[column for column in COUNT_COLUMNS if column != "total"]].sum(axis=1)
    broken = table.loc[(table["total"] - buckets).abs() > 1e-4 * table["total"], "month"].tolist()
    if broken:
        raise RuntimeError(f"star buckets differ from the total by more than 0.01% for: {broken}")
    return table


# --------------------------------------------------------------------------- benchmarks
def load_epoch_scores() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model scores with release dates from Epoch AI (CC BY 4.0): SWE-bench Verified and ECI."""
    folder = CACHE / "epoch_benchmark_data"
    if not folder.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        archive = CACHE / "epoch_benchmark_data.zip"
        urllib.request.urlretrieve(EPOCH_ZIP_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(folder)
    swe = pd.read_csv(folder / "swe_bench_verified.csv")
    eci = pd.read_csv(folder / "epoch_capabilities_index" / "eci_scores.csv")
    swe = pd.DataFrame({"model": swe["Model version"], "date": swe["Release date"], "score": swe["mean_score"]})
    eci = pd.DataFrame({"model": eci["Display name"], "date": eci["date"], "score": eci["eci"]})
    return swe, eci


def monthly_frontier(scores: pd.DataFrame, labels: list[str]) -> pd.Series:
    """Best score among models released on or before the end of each month."""
    released = scores.assign(date=pd.to_datetime(scores["date"], errors="coerce")).dropna(subset=["date", "score"])
    values = {}
    for label in labels:
        end = pd.Period(label, freq="M").end_time
        upto = released.loc[released["date"] <= end, "score"]
        values[label] = upto.max() if len(upto) else np.nan
    return pd.Series(values, name="frontier")


# --------------------------------------------------------------------------- dataset
def hf_parquet(name: str) -> Path:
    """Local path of one parquet file of github-repos-metadata-40M (downloaded once to the HF cache)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(HF_REPO, f"data/{name}", repo_type="dataset"))


# --------------------------------------------------------------------------- README events
EVENT_ROW = re.compile(r"^\|\s*([A-Za-z]{3})\.?\s+(?:(\d{1,2})\s+)?(\d{4})\s*\|\s*(.+?)\s*\|\s*$")


def load_events() -> list[tuple[pd.Timestamp, str]]:
    """Release events parsed from the timeline table in README.md."""
    events = []
    for line in (PROJECT / "README.md").read_text(encoding="utf-8").splitlines():
        match = EVENT_ROW.match(line)
        if match:
            month = datetime.strptime(match.group(1), "%b").month
            day = int(match.group(2) or 1)
            events.append((pd.Timestamp(int(match.group(3)), month, day), match.group(4)))
    return events


def decimal_year(when: pd.Timestamp) -> float:
    return when.year + (when - pd.Timestamp(when.year, 1, 1)).days / 365.25


# --------------------------------------------------------------------------- figures
def set_style(lang: str) -> None:
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": FONT[lang],
            "font.size": 20,
            "axes.labelsize": 24,
            "xtick.labelsize": 20,
            "ytick.labelsize": 20,
            "legend.fontsize": 20,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plain_number(value: float, _pos) -> str:
    """Tick label without scientific notation, e.g. 1,000,000 or 0.01."""
    return f"{value:,.0f}" if value >= 1 else f"{value:g}"


def style_axes(ax, log_y: bool) -> None:
    """Major grid on both axes. log_y gives a log y axis (deci-log) with plain labels and a light minor grid.

    Linear y axes (deci) use the same plain labels, so large counts are not written in scientific notation.
    Ranges under three decades get labels at 1, 2 and 5 times each power of ten, so they stay readable.
    """
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="0.75", linewidth=1.0)
    if log_y:
        ax.set_yscale("log")
        low, high = ax.get_ylim()
        subs = (1.0, 2.0, 5.0) if np.log10(high / low) < 3 else (1.0,)
        ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=subs))
        ax.yaxis.set_major_formatter(FuncFormatter(plain_number))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="minor", axis="y", color="0.9", linewidth=0.7)
    else:
        ax.yaxis.set_major_formatter(FuncFormatter(plain_number))


def phase_transitions() -> list[tuple[pd.Timestamp, str]]:
    """PHASE_TRANSITIONS with their README dates, in time order. A name missing from the README is an error."""
    dates: dict[str, pd.Timestamp] = {}
    for when, model in load_events():
        dates.setdefault(model, when)
    missing = [name for name in PHASE_TRANSITIONS if name not in dates]
    if missing:
        raise ValueError(f"PHASE_TRANSITIONS not found in the README timeline table: {missing}")
    return sorted((dates[name], name) for name in PHASE_TRANSITIONS)


def finish_time_axis(ax, x: pd.DatetimeIndex, log_y: bool, names: bool = True, names_position: str = "inside") -> None:
    """Padded time range, yearly ticks, README model-release triangles on the top edge, phase-transition lines and
    names, grids and y scale. names_position 'inside' writes the names inside the axes; 'above' writes them above the
    top edge. Use names=False on the lower panels of a stacked figure, so each name appears once."""
    start, end = x[0], x[-1]
    ax.set_xlim(start - pd.Timedelta(days=20), end + pd.Timedelta(days=20))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    events = [when for when, _model in load_events() if start <= when <= end]
    ax.plot(
        events,
        [1.0] * len(events),
        transform=ax.get_xaxis_transform(),
        ls="none",
        marker="v",
        ms=13,
        color="black",
        clip_on=False,
        zorder=5,
    )
    for when, model in phase_transitions():
        if not start <= when <= end:
            continue
        ax.axvline(when.to_pydatetime(), color="black", lw=2.2, ls=(0, (6, 3)), zorder=1.5)
        if names:  # written by place_phase_names when the figure is saved, after the limits and the data are final
            ax.phase_names = [*getattr(ax, "phase_names", []), (when.to_pydatetime(), model)]
            ax.phase_mode = names_position
    style_axes(ax, log_y)


# --------------------------------------------------------------------------- names in a strip between panels
def place_phase_strip(strip, panel, fig, font: int = 20, angle: int = 30) -> None:
    """Model-release names in a strip between two panels that share the time axis, tilted by angle degrees.

    The strip carries no vertical lines: the dashed lines of the panels mark each release, and every name starts at
    its release's x position. All names sit on one baseline. A name is raised only when its box would overlap a name
    already placed, and only by the distance that clears it. A name that would run past the right edge of the strip
    is shifted left so it stays inside. Names are written in white boxes, so a line crossing a name is hidden behind it.
    """
    renderer = fig.canvas.get_renderer()
    strip.set_axis_off()
    strip.set_ylim(0, 1)
    blended = blended_transform_factory(strip.transData, strip.transAxes)
    gap_pt, base_pt, clear_px = 4, 4, 6
    x_low, x_high = panel.get_xlim()
    items = []
    for when, model in phase_transitions():
        xnum = mdates.date2num(when.to_pydatetime())
        if not x_low <= xnum <= x_high:
            continue
        artist = strip.text(
            xnum, 0, model, rotation=angle, rotation_mode="anchor", ha="left", va="bottom", fontsize=font, zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
        items.append((artist, model))

    def put(artist, shift_pt: float, offset_pt: float):
        artist.set_transform(offset_copy(blended, fig=fig, x=shift_pt, y=offset_pt, units="points"))
        return artist.get_window_extent(renderer)

    placed = []
    top_px = strip.bbox.y1
    for artist, model in items:
        shift, offset = gap_pt, base_pt
        box = put(artist, shift, offset)
        overflow = box.x1 - strip.bbox.x1
        if overflow > 0:
            shift -= overflow * 72 / fig.dpi + gap_pt
            box = put(artist, shift, offset)
        for _ in range(30):
            hits = [other for other in placed if box.padded(4).overlaps(other)]
            if not hits:
                break
            needed_px = max(other.y1 for other in hits) - box.y0 + clear_px  # raise just enough to clear them
            offset += needed_px * 72 / fig.dpi
            box = put(artist, shift, offset)
        if box.y1 > top_px:
            print(f"    {model}: top at {box.y1:.0f}px is above the strip top {top_px:.0f}px; increase the strip height",
                  flush=True)
        placed.append(box)
        print(f"    {model}: raised {offset - base_pt:.0f} pt", flush=True)


def event_handle(lang: str) -> Line2D:
    """Legend entry for the README model-release markers."""
    return Line2D([], [], ls="none", marker="v", markersize=13, color="black", label=EVENT_LABEL[lang])


def legend_above(ax, extra=(), ncol: int | None = None) -> None:
    """Legend above the plot area, so no data is covered: labelled artists first, then the extra handles.
    ncol sets the number of columns; a narrower legend keeps the figure from widening to fit it."""
    handles, _labels = ax.get_legend_handles_labels()
    handles = [*handles, *extra]
    ncol = min(len(handles), 3) if ncol is None else ncol
    rows = -(-len(handles) // ncol)
    padded = handles + [Line2D([], [], color="none", label=" ")] * (rows * ncol - len(handles))
    # matplotlib fills legend columns first; reorder so that the entries are read row by row
    ordered = [padded[r * ncol + c] for c in range(ncol) for r in range(rows)]
    ax.legend(
        handles=ordered,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=ncol,
        frameon=False,
        borderaxespad=0.0,
        handletextpad=0.5,
        columnspacing=1.5,
    )


def scatter_vs_index(data: pd.DataFrame, x_col: str, text: dict, stem: str, lang: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly project counts against a benchmark frontier, one point per frontier value.

    Months that share a frontier value are averaged: the point is the mean count, and the error bar is +-1 standard
    deviation across those months (zero where a value has one month). The lowest frontier value is left out, because a
    single early point stretches the axis over an empty range. Colour gives the mean year of the months. For each series
    a straight line is fitted to log10(count) against the frontier, once on the plotted means and once on every month.
    Returns (means, fits).
    """
    from scipy import stats

    set_style(lang)
    frame = data.assign(x=data[x_col].round(2), year=[decimal_year(t) for t in month_starts(list(data["month"]))])
    frame = frame[frame["x"] > frame["x"].min()]
    grouped = (
        frame.groupby("x")
        .agg(
            n_months=("month", "size"),
            year=("year", "mean"),
            new_mean=("new_projects", "mean"),
            new_sd=("new_projects", "std"),
            star_mean=("projects_with_star", "mean"),
            star_sd=("projects_with_star", "std"),
        )
        .reset_index()
    )
    grouped[["new_sd", "star_sd"]] = grouped[["new_sd", "star_sd"]].fillna(0.0)
    series = [
        ("new", "new_projects", "new_mean", "new_sd", "o", text["new"]),
        ("star", "projects_with_star", "star_mean", "star_sd", "^", text["star"]),
    ]
    fit_rows = []
    for name, column, mean_col, _sd_col, _marker, _label in series:
        for level, xs, ys in (("index means", grouped["x"], grouped[mean_col]), ("months", frame["x"], frame[column])):
            fit = stats.linregress(xs.to_numpy(dtype=float), np.log10(ys.to_numpy(dtype=float)))
            fit_rows.append(
                {
                    "series": name,
                    "level": level,
                    "n": len(xs),
                    "slope_log10_per_unit": fit.slope,
                    "intercept_log10": fit.intercept,
                    "r": fit.rvalue,
                    "r_squared": fit.rvalue**2,
                    "p_value": fit.pvalue,
                }
            )
    fits = pd.DataFrame(fit_rows)

    time_value = grouped["year"].to_numpy(dtype=float)
    norm = plt.Normalize(frame["year"].min(), frame["year"].max())
    fig, ax = plt.subplots(figsize=(15, 9))
    xs = np.linspace(grouped["x"].min(), grouped["x"].max(), 200)
    mappable = None
    fit_handles = []
    for (name, _column, mean_col, sd_col, marker, label), line_style in zip(series, ("--", "-.")):
        means = grouped[mean_col].to_numpy(dtype=float)
        sd = grouped[sd_col].to_numpy(dtype=float)
        ax.errorbar(
            grouped["x"],
            means,
            yerr=[np.minimum(sd, 0.9 * means), sd],  # the lower bar stays above zero on the log axis
            fmt="none",
            ecolor="0.25",
            elinewidth=1.8,
            capsize=6,
            zorder=2,
        )
        scatter = ax.scatter(
            grouped["x"],
            means,
            c=time_value,
            cmap="viridis",
            norm=norm,
            marker=marker,
            s=170,
            edgecolors="black",
            linewidths=0.6,
            zorder=3,
        )
        mappable = mappable or scatter
        fit = fits[(fits["series"] == name) & (fits["level"] == "index means")].iloc[0]
        ax.plot(xs, 10 ** (fit["intercept_log10"] + fit["slope_log10_per_unit"] * xs), ls=line_style, lw=2.5, color="0.2", zorder=1)
        fit_handles.append(
            Line2D(
                [],
                [],
                ls=line_style,
                lw=2.5,
                color="0.2",
                label=f"{label}: {text['fit']} (r = {fit['r']:.2f}, p = {fit['p_value']:.1e})",
            )
        )
    ax.set_xlabel(text["x"])
    ax.set_ylabel(text["y"])
    style_axes(ax, log_y=True)
    cbar = fig.colorbar(mappable, ax=ax, pad=0.02)
    cbar.set_label(text["time"], fontsize=24, labelpad=14)  # at the side, so the legend above the axes stays clear of it
    # ticks only inside the colour range; outside ticks would extend the bar with empty margins
    cbar.set_ticks(list(range(int(np.ceil(frame["year"].min())), int(np.floor(frame["year"].max())) + 1)))
    for event_time, _model in load_events():  # model release lines on the colour bar, without names
        year = decimal_year(event_time)
        if frame["year"].min() <= year <= frame["year"].max():
            cbar.ax.axhline(year, color="black", lw=3)
    markers = [
        Line2D([], [], ls="none", marker="o", color="0.35", markeredgecolor="black", markersize=14, label=text["new"]),
        Line2D([], [], ls="none", marker="^", color="0.35", markeredgecolor="black", markersize=14, label=text["star"]),
        Line2D([], [], color="0.25", lw=1.8, label=text["sd"]),
        *fit_handles,
        Line2D([], [], color="black", lw=3, label=EVENT_LABEL[lang]),
    ]
    legend_above(ax, extra=markers, ncol=2)  # two columns: the figure stops widening to fit a three-column legend
    save(fig, stem, lang)
    return grouped, fits


# --------------------------------------------------------------------------- names beside vertical lines
NAME_FONT = 20
NAME_GAP_PT = 4  # points between a name and its vertical line
NAME_CLEAR_PX = 6  # minimum clear space between two names, in pixels
TRIANGLE_CLEAR_PT = 9  # the model-release triangles sit on the top edge; a name above them starts this high
NAME_TOPS = tuple(round(0.97 - 0.03 * k, 2) for k in range(25))  # inside mode: heights of the right end, highest first
INSIDE_ANGLE = 45  # inside mode: names read up and to the right, with their right end at the line


def _px_to_pt(fig, px: float) -> float:
    return px * 72.0 / fig.dpi


def _overlapping(box, boxes) -> list:
    """Boxes already placed that come closer than NAME_CLEAR_PX to box."""
    return [other for other in boxes if box.padded(NAME_CLEAR_PX).overlaps(other)]


def _inside_name(ax, fig, blended, when, text: str, height: float):
    """A 45-degree name whose right end sits just left of its line, at the given height of the axes."""
    box = {"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none", "alpha": 0.8} if getattr(ax, "phase_box", False) else None
    return ax.text(
        mdates.date2num(when),
        height,
        text,
        transform=offset_copy(blended, fig=fig, x=-NAME_GAP_PT, units="points"),
        rotation=INSIDE_ANGLE,
        rotation_mode="anchor",
        ha="right",
        va="bottom",
        fontsize=NAME_FONT,
        zorder=6,
        bbox=box,
    )


def _inside_layout(ax, fig, renderer, blended, pending) -> None:
    """Each name at the highest height where it lies inside the axes and clears the names placed before it."""
    boxes = []
    for when, text in pending:
        chosen = None
        for height in NAME_TOPS:
            artist = _inside_name(ax, fig, blended, when, text, height)
            box = artist.get_window_extent(renderer)
            inside = box.x0 >= ax.bbox.x0 and box.x1 <= ax.bbox.x1 and box.y0 >= ax.bbox.y0 and box.y1 <= ax.bbox.y1
            if inside and not _overlapping(box, boxes):
                chosen = box
                break
            artist.remove()
        if chosen is None:
            chosen = _inside_name(ax, fig, blended, when, text, NAME_TOPS[-1]).get_window_extent(renderer)
            print(f"    {text}: no free place inside, put at the lowest height", flush=True)
        boxes.append(chosen)


def _set_horizontal(artist, fig, blended, ha: str, lift_pt: float) -> None:
    """Anchor a horizontal name on its line: starts just right of it (ha left) or ends just left of it (ha right)."""
    artist.set_ha(ha)
    x_pt = NAME_GAP_PT if ha == "left" else -NAME_GAP_PT
    artist.set_transform(offset_copy(blended, fig=fig, x=x_pt, y=lift_pt, units="points"))


def _horizontal_layout(ax, fig, renderer, blended, pending) -> float:
    """Horizontal names above the top edge of the axes, each starting just right of its line.

    A name starts left of its line only when it would run past the right edge of the axes. A name that overlaps one
    already placed is lifted by the least amount that clears it (about one line of text, not a large move).
    Returns the top of the highest name, in display pixels.
    """
    boxes = []
    for when, text in pending:
        artist = ax.text(mdates.date2num(when), 1.0, text, rotation=0, va="bottom", fontsize=NAME_FONT, zorder=6)
        ha, lift = "left", TRIANGLE_CLEAR_PT
        _set_horizontal(artist, fig, blended, ha, lift)
        box = artist.get_window_extent(renderer)
        if box.x1 > ax.bbox.x1:
            ha = "right"
            _set_horizontal(artist, fig, blended, ha, lift)
            box = artist.get_window_extent(renderer)
        hits = _overlapping(box, boxes)
        while hits:
            # two clear spaces, not one: padded boxes touching exactly would still count as overlapping
            needed_px = max(other.y1 for other in hits) - box.y0 + 2 * NAME_CLEAR_PX
            lift += _px_to_pt(fig, needed_px)
            _set_horizontal(artist, fig, blended, ha, lift)
            box = artist.get_window_extent(renderer)
            hits = _overlapping(box, boxes)
        boxes.append(box)
    return max((box.y1 for box in boxes), default=ax.bbox.y1)


def place_phase_names(fig) -> None:
    """Write the names of the vertical lines on every axes that has them.

    Mode 'inside' (default): 45-degree names inside the axes, beside their lines. Mode 'above': horizontal names above
    the top edge; the legend moves above them. Called by save, after the limits and the data are final.
    """
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        pending = getattr(ax, "phase_names", None)
        if not pending:
            continue
        blended = blended_transform_factory(ax.transData, ax.transAxes)
        if getattr(ax, "phase_mode", "inside") == "above":
            top = _horizontal_layout(ax, fig, renderer, blended, pending)
            legend = ax.get_legend()
            if legend is not None:
                gap_px = 2 * NAME_CLEAR_PX
                legend.set_bbox_to_anchor((0.0, (top + gap_px - ax.bbox.y0) / ax.bbox.height), transform=ax.transAxes)
            print("    names above axes (horizontal)", flush=True)
        else:
            _inside_layout(ax, fig, renderer, blended, pending)


def save(fig, stem: str, lang: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    place_phase_names(fig)
    out = RESULTS / f"{stem}_{lang}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out
