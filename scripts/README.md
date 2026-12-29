# Catalog maintenance and paper search

Run these commands from the repository root. The [contribution guide](../CONTRIBUTION.md) describes the catalog and review process.

## Reusable package

[PaperKit](paperkit/README.md) installs independently with `python3.12 -m pip install ./scripts`. It includes the metadata parsers, HTTP client, search, comparison, citation snapshots and field evidence. The library accepts other disciplines without this repository. Run the offline [astronomy example](examples/astronomy.json) with [sample results](examples/results.json) to test a different subject. The scripts below provide the catalog-specific paths and defaults.

## `check_catalog.py`

Install `jsonschema` in your Python environment. The validator checks paper and resource schemas, foreign keys, citation references, implementation URLs, duplicate identifiers, landmark annotations and complete yearly lists in both languages. It runs offline. Pass a local Git ref to see changes to the set of published IDs.

```sh
python3 scripts/check_catalog.py
python3 scripts/check_catalog.py --compare origin/main --quality /tmp/quality.json
```

## `yearly_hotspots.py`

Each paper contributes its title once per stable ID. The site calls `python3 scripts/yearly_hotspots.py --json-stdout` for every build. This mode uses only the standard library. The separate monthly word cloud uses candidate papers. The optional legacy Markdown reader deduplicates normalized titles within a year.

```sh
python3 -m pip install matplotlib
MPLBACKEND=Agg python3 scripts/yearly_hotspots.py --out-dir updates/hotspots --skip-unchanged
```

The [catalog refresh workflow](../.github/workflows/catalog-refresh.yml) runs after catalog or generator updates on `main`. It saves both README files and yearly charts in the `catalog-outputs` artifact, then opens or updates a review PR for changes. The repository must allow Actions to create pull requests. The chart cache covers year/title pairs, renderer code and options. Omit `--skip-unchanged` to force regeneration.

## `paper_search.py`

Searches recent papers from free sources and outputs markdown list items usable in README sections.

- Sources: OpenAlex + arXiv
- Extended sources: Semantic Scholar + Crossref
- Dependency: `python3` only (standard library)
- Supports two modes:
  - Legacy CLI parameters
  - Domain config v2 (`--config`)

### Example

```bash
python3 scripts/paper_search.py \
  "traffic flow forecasting graph neural network" \
  --extra-queries "traffic speed prediction;spatio-temporal traffic forecasting;incident traffic forecasting" \
  --year-from 2024 \
  --year-to 2026 \
  --limit 20 \
  --out /tmp/traffic_papers.md
```

### Config-driven example (recommended)

```bash
python3 scripts/paper_search.py \
  --config scripts/configs/traffic-monthly.json \
  --catalog data/papers --decisions updates/reviews/decisions.json \
  --candidates /tmp/pending.json --out /tmp/traffic_papers.md \
  --report-json /tmp/traffic_papers_report.json
```

### Notes

- Output is candidate-only; manual curation is still required.
- The HTTP layer is polite by default:
  - request pacing per source
  - retry + backoff for `429`/`5xx`
  - request budget cap (`runtime.max_requests`)
  - local response cache (`runtime.cache_*`)
- Supported `search.sources` values:
  - `openalex`
  - `arxiv`
  - `semantic_scholar`
  - `crossref`
- `post.rules[]` in config is extensible:
  - `required=true`: mandatory match rule
  - `exclude=true`: hard rejection rule
  - `weight`: contributes to ranking score when matched
- `post.min_score` is the final score threshold after rule match + ranking components.
- `rank` controls ranking only:
  - `recency_weight`: favors recent years
  - `source_weights`: source-level preference
  - `tie_breakers`: deterministic ordering when scores tie
- Optional runtime knobs:
  - in config: `runtime` object
  - in CLI override: `--max-requests`, `--min-interval-seconds`, `--max-retries`, `--retry-base-seconds`, `--cache-dir`, `--cache-ttl-hours`

## Domain Config Files

- Schema reference: `scripts/configs/domain-config-v2.schema.json`
- Logic guide: `scripts/configs/README.md`
- Traffic discovery workflow config: `scripts/configs/traffic-monthly.json`

## `validate_domain_config.py`

Validates domain config v2 before runtime.

### Example

```bash
python3 scripts/validate_domain_config.py scripts/configs/traffic-monthly.json
```

## `dedupe_readme_papers.py`

Legacy import utility for external Markdown lists. The discovery workflow checks structured catalog records directly.

Deduplicates candidate paper lists against existing README entries using dual keys:

- Key 1: normalized title
- Key 2: DOI

A candidate is removed if either key already exists in README entries.

### Example

```bash
python3 scripts/dedupe_readme_papers.py \
  --input /tmp/monthly_papers.md \
  --readme README.md README.zh.md \
  --out /tmp/monthly_papers_dedup.md \
  --report-json /tmp/monthly_papers_dedup_report.json
```

## `paper_wordcloud.py`

Generates a keyword word cloud from markdown paper titles with stopword/noise filtering.
It also outputs a Top-K term bar chart for easier trend reading.

### Example

```bash
python3 scripts/paper_wordcloud.py \
  --input updates/monthly-paper-candidates.md \
  --out-dir updates/wordcloud \
  --prefix monthly-paper-wordcloud \
  --extra-noise "paper,traffic,forecasting,prediction"
```

## `check_readme_sync.py`

Checks structural consistency between `README.md` and `README.zh.md`:

- Yearly counts in the full paper catalog
- Curated digest table row counts
- Benchmark matrix row counts

### Example

```bash
python3 scripts/check_readme_sync.py --en README.md --zh README.zh.md
```

## `render_curated_recent.py`

The renderer reads `data/papers/*.json` and `data/venues.json`. Its default output includes every year and section. It also writes the topic index, a digest of landmark and notable papers, and up to three annotated papers per year from the newest two years. `render_resources.py` builds shared datasets, toolkits, research groups and benchmark sections from `data/*.json`.

```sh
python3 scripts/render_curated_recent.py
python3 scripts/render_curated_recent.py --check
```

Both commands default to `--recent-window-years 0 --per-year 0`. Positive limits are useful only for previewing temporary copies via `--readme-en` and `--readme-zh`. A limited annual list will fail the site build.

### Offline regression tests

```sh
python3 -m unittest discover -s scripts/tests -p 'test_*.py'
```

These tests use temporary inputs for migration dates, field validation, annual coverage, metadata checks and counting. They leave the catalog untouched.

## Automated discovery and review

[Discovery](../.github/workflows/monthly-paper-search.yml) runs on Monday at 02:00 UTC and on demand. It reads [subject rules](configs/traffic-monthly.json), queries OpenAlex, arXiv and Crossref and looks up papers citing catalog landmarks. The file names for the candidate digest and monthly word cloud stay compatible with the site.

1. Compare search results with all catalog years, including DOI and arXiv identifiers embedded in primary links. Flag conflicting bylines and publisher versions for review before limiting the number of new candidates.
2. Read the job artifact for source failures and duplicate decisions. The queue PR has a short human-readable list and structured matches in `updates/candidates/pending.json`. Only new titles feed the candidate word cloud. An empty run leaves the previous files in place.
3. Check each work against the original byline, complete citation and implementation links. Store the chosen outcome in [decisions.json](../updates/reviews/decisions.json). Use one row per candidate ID, a reason and an ISO review date. The [schema](../data/schema/decisions.schema.json) supports `accept`, `reject`, `defer`, `merge`, `upgrade` and `related`. The last three require the existing paper ID. A rejection suppresses that identity in later searches. Changed identity evidence can yield a new candidate ID.
4. Edit the formal JSON records in a reviewed catalog PR. An acceptance alone never inserts a paper. Retain the published ID when correcting publication years and file journal articles under their formal issue year. Rerun the catalog and site checks.

## 元数据与审核

通用命令和接口见 [PaperKit 使用说明](paperkit/README.md)。交通领域的检索策略放在 [检索配置](configs/traffic-monthly.json)。换领域时可复制 [天文学样例](examples/astronomy.json)，替换主题词和规则。工具包可在任意目录安装运行。

每周一检索论文，候选和版本冲突通过独立 PR 审核。每周二、论文或快照变化时，[补全任务](../.github/workflows/metadata-enrichment.yml) 检查空字段，生成带证据的 PR。审核记录不会自动写入正式论文库。更新正式数据并合并后，原有工作流会重建双语目录、引用快照、年度图表、静态站点和搜索索引。

查看 Actions 的 `catalog-quality` 获取字段覆盖率和缺失清单，`metadata-review` 包含补全建议、冲突和来源错误，`discovery-report` 列出候选、排重结果和失败的查询。未匹配、查询失败和已确认无数据应分别核查。

## README Sync GitHub Action

- Workflow file: `.github/workflows/readme-sync-check.yml`
- Trigger: pull requests (and pushes to `main`) that touch README sync-related files.
- Check command: `python3 scripts/check_readme_sync.py --en README.md --zh README.zh.md`

## Curated Render Check Action

- Workflow file: `.github/workflows/curated-render-check.yml`
- Trigger: pull requests (and pushes to `main`) that touch curated JSON, renderer script, or README files.
- When the submitted change edits either README, CI checks the generated sections as submitted. Otherwise it regenerates both files in the checkout before running `python3 scripts/render_curated_recent.py --check`.

## `migrate_readme_to_json.py`

This legacy importer handles manually numbered lists in older README files. It skips all generated blocks. A current README can have zero manual entries. Use `check_catalog.py` and the renderer for coverage checks.

```sh
python3 scripts/migrate_readme_to_json.py --readme /tmp/legacy.md --all --dry-run
python3 scripts/migrate_readme_to_json.py --readme /tmp/legacy.md --all --check
```

Review the proposed changes and the `URL_FIXES` mapping before writing any records.

## `enrich_openalex.py`

A thin wrapper for PaperKit with the local paper directory and citation snapshot. Identifiers from URLs can guide a lookup. A compatible OpenAlex snapshot supplies its dated work ID, never an incomplete list of affiliated authors. A pinned arXiv record uses that exact version for attribution. For a title-only lookup, require the same normalized title, DOI and ordered byline from both Crossref and OpenAlex.

```sh
python3 scripts/enrich_openalex.py --report
python3 scripts/enrich_openalex.py --offline --report-json /tmp/snapshot-suggestions.json
python3 scripts/enrich_openalex.py --limit 40 --report-json /tmp/suggestions.json
python3 scripts/enrich_openalex.py --apply --report-json /tmp/changes.json
python3 scripts/enrich_openalex.py --refresh --year 2020 --report-json /tmp/recheck.json
```

The writer only fills blank identifiers and author lists. Existing field evidence protects a value from automated changes. A link check keeps its own date. Review version, venue and date corrections separately. Use `field_evidence` for a source URL, observation date, verification status and optional page or section. Keep the entire author order. Do not derive a byline from affiliation lists or use automatically assigned topics as author keywords.

## `check_venue_consistency.py`

Catches venue labels that contradict the link they point at. A venue tag is an
inference; when the primary link is a DOI, the DOI slug usually names the real
venue, so a mismatch means either the label or the link is wrong.

This exists because of a real bug: a paper labelled `WWW` had the DOI
`10.1109/iwcmc55113.2022.9825059` (an IWCMC proceedings paper). The rule that
produced the label matched the substring "www" inside "iwcmc".

```bash
python3 scripts/check_venue_consistency.py           # report
python3 scripts/check_venue_consistency.py --strict  # CI: non-zero on findings
```

## `audit_openalex.py`

The catalog refresh workflow stores this report as the `openalex-audit` artifact on catalog changes, monthly and on manual runs. External API availability is independent of Pages deployment.

Check the catalog against the public [OpenAlex API](https://help.openalex.org/api/) without editing the site snapshot. Python 3.12 batches up to 25 identifiers per request. A network error stops the run.

```sh
mkdir -p .cache
python3 scripts/audit_openalex.py > .cache/openalex-audit.json
```

Each record uses its first available identifier in priority order (OpenAlex work ID, DOI, then a DOI derived from arXiv). A unique result must also match the normalized title. Review unresolved IDs separately. Zero citations count as a known value. The report keeps each [authorship](https://help.openalex.org/data/authorships/) with its institutions on that work, including multiple or missing affiliations. Author IDs may be missing. These associations do not establish current employment. Treat the report as a review aid and keep it out of the static build.

## `snapshot_citations.py`

Builds `data/citations.json` from uniquely matched catalog works. Each observation links a paper ID to an OpenAlex work ID, citation count and available byline affiliations. The institution dictionary preserves OpenAlex IDs, names and types. A missed lookup or incomplete response retains a compatible previous record with its original retrieval date. The generator rejects empty or outdated reports, mismatched catalog IDs and conflicting work identities.

```sh
python3 scripts/snapshot_citations.py --report .cache/openalex-audit.json
python3 scripts/check_catalog.py
```

Omit `--report` to query OpenAlex directly. Use `--dry-run` to see coverage without writing. The refresh workflow proposes the snapshot in a separate PR on catalog changes, monthly and on manual runs. Review the unmatched works and institution assignments before merging. Changes limited to the snapshot trigger a Pages rebuild and skip another lookup.
