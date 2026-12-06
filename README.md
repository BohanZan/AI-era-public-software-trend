# AI era public software trend

**AI-era-public-software-trend** is a source-code-available public repo to study the trend of public software in this fast-developing AI era, and to determine whether AI is a blessing or a cruse for public software. The data might be fluctuating, the celebrities sometimes are over-propagating, but the they can be extracted to valid effiecient trend.  

> Author: bhzan. Date: Nov. 2026

> *Copyright*: This is a **SOURCE-CODE-AVAILABLE** project BUT **NOT A OPENSOURCE** project! DO NOT USE, DISTRIBUTE, OR REPRODUCE this project without the permissions from the author! ANY USE OF AI training, AI related research, or usages might be of AI usages (i.e. AI website search) of this project is **NOT ALLOWED**! ALL RIGHTS RESERVED *by bhzan*. 

## Methodology

### Data availability

The data is gathered via `GitHub Search API`, `github-repos-metadata-40M` (opensource database, https://github.com/ibragim-bad/github-repos-metadata-40M.git), and `git-miner`. Thanks to them.

### Data processing

Datasets are used to produce the mean values, the values within a certain condition, the variances, and the grouping analysis. All analysis are plotted against time, AI indices, and events.

- **Plot 1.1**: New GitHub git commit lines and git commit numbers against the time. (Per month or week) 

- **Plot 1.2**: Several very famous GitHub opensource projecets (such as Linux core) git commit lines and git commit numbers against the time. (Per month or week) 

- **Plot 2.1**: New GitHub projects and GitHub projects had at least one star against the time. (Per month or week) 
Axis: deci-deci.

- **Plot 2.2**: New GitHub projects and GitHub projects had at least one star against the code benchmark (SWE-bench) indices. (Per month or week) The data vacuum area is removed.
Axis: deci-log.

- **Plot 2.3**: New GitHub projects and GitHub projects had at least one star against the benchmark (ECI) indices. (Per month or week) The data vacuum area is removed.
Axis: deci-log.

- **Plot 3**: GitHub projects have star more than 100, and more than 1k in the month, and their portions within all the projects, . (Per month or week)
Axis: deci-deci.

- **Plot 4**: For celebrity repos reaches 10,000 stars within 6 months, the median time and variance for it to get 10000 stars.
Axis: deci-deci.

- **Plot 5**: Backet / layer analysis. The repo number of 0 Star，1–10，11–100，101–1000，>1000.
Axis: deci-log. 

- **Plot 6**: Star Gini Coefficient against time.

- **Plot 7**: Devs in GitHub With followers more than 12,000, against their current nationality.

- **Plot 8**: Monthly PRs against time.

This uses multiple strategies. Firstly, they are been searched online to grep their nationality. Sencond, if it returns nothing, then this developer will be removed from our sample.

> Deci, deci-log, log-log, log-deci is used at times when it's needed to better illustrate. The former is X and later is Y. Deci means linear and decimal.

### Time range

Since this Study must use many average values, sliding windows, etc., there should be a warm up time for these statistic tools. All strange values in the very begin of the time and the very end of the time are cutted.

Starting time: 2018. Since the release of the GPT-1. End time: Now, which is, December 2026.

### Time line / events

The timeline is focusing on the public-reachable powerful model's scores. Events will be punctuated at the time axes.

| Release Date | Model |
| :--- | :--- |
| Jun. 11 2018 | GPT-1 |
| Nov. 02 2018 | BERT |
| Feb. 14 2019 | GPT-2 |
| Jul. 2020 | GPT-3 |
| Jun. 29 2021 | GitHub Copilot |
| Nov. 30 2022 | ChatGPT |
| Feb. 24 2023 | LLaMA-65B |
| Mar. 2023 | Cursor |
| Mar. 14 2023 | GPT-4 |
| Jul. 11 2023 | Claude 2 |
| Jan. 25 2024 | GLM-4 |
| Mar. 12 2024 | Devin |
| Apr. 18 2024 | Llama 3 |
| May. 06 2024 | DeepSeek-V2 |
| Jul. 23 2024 | Llama 3.1 405B |
| Sep. 12 2024 | OpenAI o1 |
| Dec. 26 2024 | DeepSeek-V3 |
| Jan. 20 2025 | DeepSeek-R1 |
| Feb. 24 2025 | Claude Code |
| Aug. 07 2025 | GPT-5 |
| Sep. 29 2025 | Claude Sonnet 4.5 |
| Nov. 18 2025 | Gemini 3 |
| Feb. 19 2026 | Gemini 3.1 Pro |
| Apr. 16 2026 | Claude Opus 4.7 |
| Apr. 23 2026 | GPT-5.5 |
| Apr. 24 2026 | DeepSeek V4 Pro |
| Jul. 16 2026 | Kimi K3 |
| Jul. 24 2026 | Claude Opus 5 |
| Sep. 03 2026 | GPT-6 Astra |
| Sep. 30 2026 | Gemini 4 Argon |
| Nov. 05 2026 | Kimi K3.1 Pro |
| Nov. 09 2026 | Claude Fable 5.2 |
| Nov. 11 2026 | Gemini 4 Carbon |
| Nov. 17 2026 | GPT-6.2 Astra / Sol |
| Dec. 02 2026 | Amazon Ergo / GPT-6.2 Cyber |

## Results

**Plot 1.1**: New GitHub git commit lines and git commit numbers against the time. (Per month or week)

![Plot 1.1](figures/plot_1_frame_en.png)

**Plot 1.2**: Several very famous GitHub opensource projecets (such as Linux core) git commit lines and git commit numbers against the time. (Per month or week)

![Plot 1.2](figures/plot_1_2_en.png)

**Plot 2.1**: New GitHub projects and GitHub projects had at least one star against the time. (Per month or week)

![Plot 2.1](figures/plot_2_1_en.png)

**Plot 2.2**: New GitHub projects and GitHub projects had at least one star against the code benchmark (SWE-bench) indices. (Per month or week) The data vacuum area is removed.

![Plot 2.2](figures/plot_2_2_en.png)

**Plot 2.3**: New GitHub projects and GitHub projects had at least one star against the benchmark (ECI) indices. (Per month or week) The data vacuum area is removed.

![Plot 2.3](figures/plot_2_3_en.png)

**Plot 3**: GitHub projects have star more than 100, and more than 1k in the month, and their portions within all the projects, . (Per month or week)

![Plot 3](figures/plot_3_en.png)

**Plot 4**: For celebrity repos reaches 10,000 stars within 6 months, the median time and variance for it to get 10000 stars.

![Plot 4](figures/plot_4_en.png)

**Plot 5**: Backet / layer analysis. The repo number of 0 Star，1–10，11–100，101–1000，>1000.

![Plot 5](figures/plot_5_en.png)

**Plot 6**: Star Gini Coefficient against time.

![Plot 6](figures/plot_6_en.png)

**Plot 7**: Devs in GitHub With followers more than 12,000, against their current nationality.

![Plot 7](figures/plot_7_en.png)

![Plot 7](figures/plot_7_pre_ai_en.png)

**Plot 8**: Monthly PRs against time.

![Plot 8](figures/plot_8_en.png)

## References

- GitHub REST API, repository search: https://docs.github.com/en/rest/search/search
- GitHub REST API, commits: https://docs.github.com/en/rest/commits/commits
- GitHub GraphQL API, commit history with additions and deletions (Plot 1.2): https://docs.github.com/en/graphql/reference/objects#commit
- GitHub REST API, repository statistics (`stats/code_frequency`): https://docs.github.com/en/rest/metrics/statistics
- GitHub REST API, starring (`stargazers/history`): https://docs.github.com/en/rest/activity/starring
- github-repos-metadata-40M (Hugging Face dataset, MIT): https://huggingface.co/datasets/ibragim-bad/github-repos-metadata-40M
- git-miner 0.2.6 (PyPI): https://pypi.org/project/git-miner/
- GH Archive, the event source of the dataset window: https://www.gharchive.org/
- Epoch AI benchmarking data (SWE-bench Verified and Epoch Capabilities Index), CC BY 4.0: https://epoch.ai/benchmarks, data file https://epoch.ai/data/benchmark_data.zip

## Reproduction

Environment: `comm_python_env` (Python 3.13.7). Install the pinned packages with `python -m pip install -r date_process/requirements.txt`.
Set a read-only GitHub token in the user environment variable `GITHUB_TOKEN`.

Run from the project root:

```
python date_process/plot_2/plot_2_1.py
python date_process/plot_2/plot_2_2.py
python date_process/plot_2/plot_2_3.py
python date_process/plot_3/plot_3.py
python date_process/plot_4/plot_4_age.py
python date_process/plot_4/plot_4.py
python date_process/plot_5/plot_5.py
python date_process/plot_6/plot_6.py
python date_process/plot_1/plot_1.py
python date_process/plot_1/plot_1_2.py
```

Figures (`_zh.png`, `_en.png`) and processed tables (`*_data.csv`) are written to `date_process/results/`. Collected data snapshots are written to `date_process/data/`, and regenerable downloads and API caches (benchmark archive, Plot 1.2 commit histories, Plot 6 extract) to `date_process/cache/`, which is git-ignored.