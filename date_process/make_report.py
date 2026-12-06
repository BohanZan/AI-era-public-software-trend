"""Writes date_process/results/REPORT.md: run parameters, collection counts and the plotted data. No analysis text."""

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"D:\Projects\Writings\independent_studies\github_trend\date_process")
sys.path.insert(0, str(BASE))
import common  # noqa: E402

RESULTS = common.RESULTS
DATA = common.DATA
OUT = RESULTS / "REPORT.md"
BUCKETS = ["stars_0", "stars_1_10", "stars_11_100", "stars_101_1000", "stars_gt_1000"]

PLOTS = [
    (
        "图 1：创建后前 1 年的提交数与增删行数（每仓库均值，3 个月窗口，95% 置信区间）",
        "plot_1_data.csv",
        {
            "n_repos": "{:,.0f}",
            "commits_mean": "{:,.2f}",
            "commits_low": "{:,.2f}",
            "commits_high": "{:,.2f}",
            "lines_mean": "{:,.1f}",
            "lines_low": "{:,.1f}",
            "lines_high": "{:,.1f}",
        },
    ),
    (
        "图 1.2：著名仓库的月度提交数（含合并提交）与增删行数（不含合并提交）",
        "plot_1_2_data.csv",
        {"commits": "{:,.0f}", "lines": "{:,.0f}", "lines_low": "{:,.0f}", "lines_high": "{:,.0f}"},
    ),
    (
        "图 2.1：月度新建仓库数与至少 1 颗 Star 的仓库数",
        "plot_2_1_data.csv",
        {"new_projects": "{:,.0f}", "projects_with_star": "{:,.0f}"},
    ),
    (
        "图 2.2：SWE-bench Verified 前沿分数与月度计数",
        "plot_2_2_data.csv",
        {"frontier_pct": "{:.2f}", "new_projects": "{:,.0f}", "projects_with_star": "{:,.0f}"},
    ),
    (
        "图 2.3：ECI 前沿值与月度计数",
        "plot_2_3_data.csv",
        {"frontier_eci": "{:.2f}", "new_projects": "{:,.0f}", "projects_with_star": "{:,.0f}"},
    ),
    (
        "图 2.2 每个前沿值的均值（月份平均；误差棒为 ±1 标准差）",
        "plot_2_2_means.csv",
        {"x": "{:.2f}", "n_months": "{:,.0f}", "year": "{:.2f}", "new_mean": "{:,.1f}", "new_sd": "{:,.1f}",
         "star_mean": "{:,.1f}", "star_sd": "{:,.1f}"},
    ),
    (
        "图 2.2 对数线性拟合（log10 计数 对 前沿值）",
        "plot_2_2_fit.csv",
        {"n": "{:,.0f}", "slope_log10_per_unit": "{:.4f}", "intercept_log10": "{:.4f}", "r": "{:.3f}",
         "r_squared": "{:.3f}", "p_value": "{:.2e}"},
    ),
    (
        "图 2.3 每个前沿值的均值（月份平均；误差棒为 ±1 标准差）",
        "plot_2_3_means.csv",
        {"x": "{:.2f}", "n_months": "{:,.0f}", "year": "{:.2f}", "new_mean": "{:,.1f}", "new_sd": "{:,.1f}",
         "star_mean": "{:,.1f}", "star_sd": "{:,.1f}"},
    ),
    (
        "图 2.3 对数线性拟合（log10 计数 对 前沿值）",
        "plot_2_3_fit.csv",
        {"n": "{:,.0f}", "slope_log10_per_unit": "{:.4f}", "intercept_log10": "{:.4f}", "r": "{:.3f}",
         "r_squared": "{:.3f}", "p_value": "{:.2e}"},
    ),
    (
        "图 3：Star > 100 与 Star > 1000 的月度项目数与占比",
        "plot_3_data.csv",
        {
            "new_projects": "{:,.0f}",
            "projects_gt100": "{:,.0f}",
            "projects_gt1000": "{:,.0f}",
            "share_gt100_pct": "{:.4f}",
            "share_gt1000_pct": "{:.4f}",
        },
    ),
    (
        "图 4：6 个月内达到 1 万星的仓库的中位天数与方差（按创建季度，±1 标准差）",
        "plot_4_data.csv",
        {
            "n_population": "{:,.0f}",
            "n_fast": "{:,.0f}",
            "fast_share_pct": "{:,.1f}",
            "median_days": "{:,.1f}",
            "variance_days2": "{:,.1f}",
            "sd_days": "{:,.1f}",
        },
    ),
    (
        "图 5：按星级分层的月度项目数",
        "plot_5_data.csv",
        {
            "stars_0": "{:,.0f}",
            "stars_1_10": "{:,.0f}",
            "stars_11_100": "{:,.0f}",
            "stars_101_1000": "{:,.0f}",
            "stars_gt_1000": "{:,.0f}",
        },
    ),
    (
        "图 6：按创建月份的星数水平、低星占比与 Gini 系数（95% 置信区间）",
        "plot_6_data.csv",
        {
            "n_repos": "{:,.0f}",
            "p25_stars": "{:,.0f}",
            "median_stars": "{:,.0f}",
            "p75_stars": "{:,.0f}",
            "p90_stars": "{:,.0f}",
            "low_star_share_pct": "{:.2f}",
            "gini": "{:.4f}",
            "gini_low": "{:.4f}",
            "gini_high": "{:.4f}",
        },
    ),
]


def table(df: pd.DataFrame, formats: dict) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---:|" * len(df.columns)]
    for row in df.itertuples(index=False):
        cells = []
        for column, value in zip(df.columns, row):
            if pd.isna(value):
                cells.append("")
            elif column in formats:
                cells.append(formats[column].format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_parameters(p1: pd.DataFrame, p4: pd.DataFrame, p6: pd.DataFrame) -> str:
    rows = [
        ("月度窗口（图 2.1、2.2、2.3、3、5）", f"{common.FIRST_MONTH} 至 {common.LAST_MONTH}"),
        ("季度窗口（图 4）", f"{p4['quarter'].iloc[0]} 至 {p4['quarter'].iloc[-1]}"),
        ("绘图月份（图 1，首末月截去）", f"{p1['month'].iloc[0]} 至 {p1['month'].iloc[-1]}"),
        ("绘图月份（图 6，末月截去）", f"{p6['month'].iloc[0]} 至 {p6['month'].iloc[-1]}"),
        (
            "数据集 github-repos-metadata-40M",
            f"窗口 {common.FIRST_MONTH} 至 {common.DATA_LAST_MONTH}（GH Archive 截止 {common.DATASET_END:%Y-%m-%d} UTC）",
        ),
        ("图 1 抽样", "每月 20 个非 fork 仓库，随机种子 20261205，抽样池为 sample 切分，按抽样顺序取前 20 个有效仓库"),
        (
            "图 1 指标",
            "每仓库只计 [创建时间, 创建时间 + 365 天] 内的活动：提交数为 commits?since=创建时间&until=创建时间+365 天 的总数；"
            "增删行为 stats/code_frequency 中起始于创建周周日 00:00 UTC 及以后、结束于截止时间之前的周的增加与删除之和（周精度）；"
            "取值为每仓库均值，不是合计，也不随时间累计",
        ),
        ("图 1 置信区间", "以该月为中心的 3 个月窗口内的均值，百分位 bootstrap，2000 次重抽样，95%"),
        ("图 4 人群", "celebrity 名单中创建季度不晚于 2025Q3 的仓库（2025Q4 窗口未完整，不计入）"),
        ("图 4 快速仓库", "创建后 183 天（6 个月）内达到 10,000 星（stargazers/history 逐周累加，日精度）；截止日 2026-06-05 UTC"),
        ("图 4 统计量", "快速仓库的中位数与样本方差（ddof = 1）；图中为中位数 ±1 标准差（方差 = 标准差²）"),
        ("图 6 数据", "watchers_count ≥ 1 的仓库，按创建月份分组，截止 2025-05"),
        ("图 6 置信区间", "按月份的百分位 bootstrap，500 次重抽样，95%"),
        ("搜索计数", "GitHub Search API：fork:false created:<月份> stars:<分桶>，每月 6 次查询"),
        ("星数分桶", "stars:0；stars:1..10；stars:11..100；stars:101..1000；stars:>1000"),
        ("前沿分数", "Epoch AI benchmark_data.zip：各月末前已发布模型的最高分（SWE-bench Verified mean_score；ECI eci）"),
    ]
    return table(pd.DataFrame(rows, columns=["参数", "取值"]), {})


def search_counts() -> str:
    counts = pd.read_csv(DATA / "github_monthly_counts.csv", dtype={"month": str})
    bucket_sum = counts[BUCKETS].sum(axis=1)
    gap = counts["total"] - bucket_sum
    mismatch = pd.DataFrame(
        {"month": counts["month"], "total": counts["total"], "bucket_sum": bucket_sum, "difference": gap}
    )[gap != 0]
    text = [
        f"- 月份数：{len(counts)}（{counts['month'].iloc[0]} 至 {counts['month'].iloc[-1]}）",
        f"- 星数分桶之和与总数不一致的月份数：{len(mismatch)}",
    ]
    if len(mismatch):
        text.append(table(mismatch, {"total": "{:,.0f}", "bucket_sum": "{:,.0f}", "difference": "{:,.0f}"}))
    return "\n".join(text)


def plot1_sample() -> str:
    repos = pd.read_csv(DATA / "plot_1_repos.csv", dtype={"month": str, "repo_name": str, "status": str})
    latest = repos.drop_duplicates(["month", "repo_name"], keep="last")
    counts = repos.groupby(["month", "repo_name"]).size()
    first = repos.drop_duplicates(["month", "repo_name"], keep="first").set_index(["month", "repo_name"])["status"]
    last = latest.set_index(["month", "repo_name"])["status"]
    repeated = counts[counts > 1].index
    repaired = int(((first[repeated] != "ok") & (last[repeated] == "ok")).sum())
    unresolved = last[last.isin(["incomplete", "error"])].reset_index()
    status = latest["status"].value_counts().rename_axis("status").reset_index(name="repositories")
    per_month = (
        latest.groupby("month")
        .agg(
            measured_pairs=("repo_name", "size"),
            ok_measurements=("status", lambda s: int((s == "ok").sum())),
        )
        .reset_index()
    )

    legend = (
        "- 状态含义（每个仓库取最后一次测量）：ok 为有效测量；surplus 为批次中超过 20 个有效测量的记录，仅当其在抽样顺序中进入前 20 名时计入样本；"
        "missing 为 404（采集时已删除或已转为私有）；http_301 为已改名的仓库；fork 为 fork 仓库；"
        "incomplete 为提交数或增删行数不可得（统计数据未就绪）；error 为请求在重试后仍失败（如 GitHub 以 TOS 原因封锁仓库）"
    )
    parts = [
        f"- 原始记录行数（含修复轮的重复测量）：{len(repos):,}；仓库-月份对数：{len(latest):,}",
        f"- 被重复测量的仓库-月份对数：{len(repeated):,}；其中修复为 ok 的：{repaired:,}",
        f"- 修复轮结束后仍为 incomplete 或 error 的仓库：{len(unresolved):,}",
    ]
    if len(unresolved):
        parts.append(table(unresolved, {}))
    parts += [
        legend,
        table(status, {"repositories": "{:,.0f}"}),
        "每月：measured_pairs 为该月测量过的仓库数；ok_measurements 为有效测量数。图 1 每月取抽样顺序中前 20 个有效测量，"
        "故 n_repos 为 60（3 个月 x 20）；有效测量数超过 20 的月份，超出部分不计入样本。",
        table(per_month, {"measured_pairs": "{:,.0f}", "ok_measurements": "{:,.0f}"}),
    ]
    return "\n\n".join(parts)


def plot12_stats() -> str:
    cache = common.CACHE / "plot_1_2"
    rows = []
    for name in ["CPython", "Go", "Kubernetes", "React"]:
        commits = pd.read_csv(cache / f"{name}_commits.csv").drop_duplicates("oid")
        rows.append(
            {
                "repository": name,
                "commits": len(commits),
                "merge_commits": int((commits["parents"] > 1).sum()),
                "commits_with_unknown_lines": int((commits["additions"].isna() | commits["deletions"].isna()).sum()),
                "method": "exhaustive",
            }
        )
    days = pd.read_csv(cache / "linux_sampled_days.csv", dtype={"month": str})
    totals = pd.read_csv(cache / "linux_month_totals.csv", dtype={"month": str})
    rows.append(
        {
            "repository": "Linux",
            "commits": int(totals["commits"].sum()),
            "merge_commits": np.nan,
            "commits_with_unknown_lines": np.nan,
            "method": "monthly totals exact; lines from sampled days (merge and unknown counts only for sampled days, see below)",
        }
    )
    stats = pd.DataFrame(rows)
    sampled = (
        f"- Linux 抽样日：{len(days)} 天（{days['month'].nunique()} 个月 x 5 天，唯一日期 "
        f"{len(days[['month', 'day']].drop_duplicates())}）；其中合并提交 {int(days['merges'].sum()):,}，"
        f"行数不可得的提交 {int(days['unknown'].sum()):,}；Linux 月度提交总数：{len(totals)} 个月"
    )
    return "\n\n".join(
        [
            "- 合并提交计入提交数，不计入增删行数（见图 1.2 说明）。Linux 的提交数为精确月度总数，行数由抽样日估计。",
            table(stats, {"commits": "{:,.0f}", "merge_commits": "{:,.0f}", "commits_with_unknown_lines": "{:,.0f}"}),
            sampled,
        ]
    )


def cohort_label(cohort: int) -> str:
    return f"{(cohort - 1) // 12}-{(cohort - 1) % 12 + 1:02d}"


def plot6_population() -> str:
    pairs = pd.read_parquet(common.CACHE / "plot_6_pairs.parquet")
    first, last = common.FIRST_MONTH, "2025-05"
    in_window = pairs["cohort"].map(cohort_label).between(first, last)
    return "\n".join(
        [
            f"- 缓存人口（watchers_count ≥ 1 且创建时间合法）：{len(pairs):,} 个仓库，创建月份 "
            f"{cohort_label(pairs['cohort'].min())} 至 {cohort_label(pairs['cohort'].max())}",
            f"- 图 6 使用的人口（创建月份 {first} 至 {last}）：{int(in_window.sum()):,} 个仓库",
        ]
    )


def epoch_stats() -> str:
    folder = common.CACHE / "epoch_benchmark_data"
    swe = pd.read_csv(folder / "swe_bench_verified.csv")
    eci = pd.read_csv(folder / "epoch_capabilities_index" / "eci_scores.csv")
    stats = pd.DataFrame(
        [
            {
                "benchmark": "SWE-bench Verified (swe_bench_verified.csv)",
                "rows": len(swe),
                "first_date": swe["Release date"].min(),
                "last_date": swe["Release date"].max(),
            },
            {
                "benchmark": "Epoch Capabilities Index (eci_scores.csv)",
                "rows": len(eci),
                "first_date": eci["date"].min(),
                "last_date": eci["date"].max(),
            },
        ]
    )
    return table(stats, {"rows": "{:,.0f}"})


def plot4_sample(p4: pd.DataFrame) -> str:
    """Counts behind Plot 4: list, population (created up to 2025Q3), histories collected, fast repositories."""
    celebrities = pd.read_csv(DATA / "plot_4_celebrities.csv", dtype={"full_name": str})
    history = pd.read_csv(DATA / "plot_4_history.csv", dtype={"full_name": str, "quarter": str})
    history = history.drop_duplicates("full_name", keep="last")
    quarters = pd.to_datetime(celebrities["created_at"], utc=True).dt.tz_localize(None).dt.to_period("Q").astype(str)
    population = set(celebrities.loc[quarters <= "2025Q3", "full_name"])
    collected = history[history["full_name"].isin(population)]
    fast = int(collected["days_to_10k"].notna().sum())
    return "\n".join(
        [
            f"- 名单记录数（Search API，创建月份 2018-01 至 2026-11，fork:false，stars:>=10000）：{len(celebrities):,}",
            f"- 人群（创建季度 2018Q1 至 2025Q3）：{len(population):,}",
            f"- 已采集历史（人群内）：{len(collected):,}；未采集：{len(population) - len(collected):,}",
            f"- 6 个月（183 天）内达到 10,000 星（快速仓库）：{fast:,}，占人群 {100 * fast / len(population):.1f}%",
            f"- 图中季度 {p4['quarter'].iloc[0]} 至 {p4['quarter'].iloc[-1]}，各季度快速仓库数见图 4 数据表 n_fast 列",
        ]
    )


def main() -> None:
    p1 = pd.read_csv(RESULTS / "plot_1_data.csv", dtype={"month": str})
    p4 = pd.read_csv(RESULTS / "plot_4_data.csv", dtype={"quarter": str})
    p6 = pd.read_csv(RESULTS / "plot_6_data.csv", dtype={"month": str})
    parts = [
        "# 数据汇报",
        f"生成时间（UTC）：{datetime.now(timezone.utc):%Y-%m-%d %H:%M}",
        "## 1. 运行参数",
        run_parameters(p1, p4, p6),
        "## 2. 采集统计",
        "### 2.1 搜索计数（data/github_monthly_counts.csv）",
        search_counts(),
        "### 2.2 图 1 样本状态（data/plot_1_repos.csv）",
        plot1_sample(),
        "### 2.3 图 4 名单与历史（data/plot_4_celebrities.csv、data/plot_4_history.csv）",
        plot4_sample(p4),
        "### 2.4 图 1.2 采集（cache/plot_1_2/）",
        plot12_stats(),
        "### 2.5 图 6 人口（cache/plot_6_pairs.parquet）",
        plot6_population(),
        "### 2.6 基准数据（cache/epoch_benchmark_data/，Epoch AI，CC BY 4.0）",
        epoch_stats(),
        "## 3. 绘图数据",
    ]
    for title, csv_name, formats in PLOTS:
        data = pd.read_csv(RESULTS / csv_name, dtype={"month": str, "quarter": str})
        parts += [f"### {title}", f"来源：results/{csv_name}", table(data, formats)]
    names = sorted(p.name for p in RESULTS.iterdir() if p.is_file() and p.name != "REPORT.md")
    parts += ["## 4. 输出文件（results/）", "\n".join(f"- {name}" for name in names)]
    OUT.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
