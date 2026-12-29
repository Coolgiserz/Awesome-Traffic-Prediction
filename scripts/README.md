# Catalog maintenance and paper search

Run these commands from the repository root. The [contribution guide](../CONTRIBUTION.md) describes the catalog and review process.

## `check_catalog.py`

Install `jsonschema` in your Python environment. The validator checks paper and resource schemas, foreign keys, citation references, implementation URLs, duplicate identifiers, landmark annotations and complete yearly lists in both languages. It runs offline. Pass a local Git ref to see changes to the set of published IDs.

```sh
python3 scripts/check_catalog.py
python3 scripts/check_catalog.py --compare origin/main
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
  --out /tmp/traffic_papers.md \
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
- Traffic monthly workflow config: `scripts/configs/traffic-monthly.json`

## `validate_domain_config.py`

Validates domain config v2 before runtime.

### Example

```bash
python3 scripts/validate_domain_config.py scripts/configs/traffic-monthly.json
```

## `dedupe_readme_papers.py`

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

## Monthly GitHub Action

- Workflow file: `.github/workflows/monthly-paper-search.yml`
- Schedule: monthly at `02:00 UTC` on day 1 (`cron: 0 2 1 * *`)
- Pipeline:
  1. Validate domain config (`scripts/validate_domain_config.py`)
  2. Search candidate papers (`scripts/paper_search.py --config scripts/configs/traffic-monthly.json`)
  3. Deduplicate against README (`scripts/dedupe_readme_papers.py`, title + DOI)
  4. Write `updates/monthly-paper-candidates.md`
  5. Generate candidate word clouds and term charts
- Word cloud outputs: `updates/wordcloud/monthly-paper-wordcloud-latest.png` and monthly archive png.
- Top-K terms chart: `updates/wordcloud/monthly-paper-wordcloud-topk-latest.png`
- The workflow opens a pull request when outputs change.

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

Fills metadata the README never carried: DOI, OpenAlex work id, author list, venue type,
and verification stamps. OpenAlex is queried first; Crossref is the fallback when
OpenAlex rate-limits (HTTP 429), which happens often on shared CI IPs.

- Only metadata fields are written. Notes, tags, layers and featured flags are untouched.
- `verification.metadata_source` records which provider answered, so a later run can
  skip already-verified records.
- Existing primary links are preserved. A new DOI may fill an empty URL. A metadata match updates `checked_at`. Only a separate paper URL check should set `link_ok` and `link_checked_at`.

```bash
# coverage report, no network
python3 scripts/enrich_openalex.py --report

# enrich (dry run first, then --apply)
python3 scripts/enrich_openalex.py --limit 40
python3 scripts/enrich_openalex.py --apply

# re-verify records that were already stamped
python3 scripts/enrich_openalex.py --apply --refresh --year 2026
```

The importer and metadata enrichment scripts use the Python standard library.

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
