# Domain Config v2 (for `paper_search.py`)

This directory contains extensible search configs used by `scripts/paper_search.py --config ...`.

## Files

- `domain-config-v2.schema.json`: schema reference
- `traffic-monthly.json`: traffic search policy for weekly discovery

## Core Logic

`paper_search.py` applies 3 steps:

1. Collect candidates from `search.queries` and `search.sources`.
2. Apply `post.rules[]`:
   - `required=true`: paper must match this rule.
   - `exclude=true`: if matched, paper is removed.
   - `weight`: score bonus for matched positive rules.
3. Rank eligible works, compare identifiers and bylines with the catalog and the current batch, then limit new works to `search.output_limit`. Potential versions and conflicts remain in the review queue.

`field` accepts `title`, `abstract`, `text` (title and abstract), `source` or `venue`. An optional `search.seed_filter` matches exact values at dotted paths in catalog records. Set `search.citation_seeds` from 1 to 50 to query papers citing the first matching OpenAlex IDs, or 0 to disable this query. Citation matches still pass through the subject rules.

Score formula:

```text
score = sum(matched rule weights)
      + rank.recency_weight * normalized_recency
      + rank.source_weights[source]
      + rank.citation_weight if a seed citation was confirmed
```

Threshold:

- `post.min_score` is a hard threshold on final score.
- The score includes the ranking weights when testing the minimum.

## Why this is more extensible than a flat `filters` field

- Each rule has its own `id`, `field`, `op`, `required`, `exclude`, and `weight`.
- New domain behavior can be added by appending rules instead of changing script code.
- One config can express:
  - hard include constraints,
  - hard exclude constraints,
  - soft relevance boosts.

## Run

```bash
python3 scripts/validate_domain_config.py scripts/configs/traffic-monthly.json
python3 scripts/paper_search.py --config scripts/configs/traffic-monthly.json --out /tmp/papers.md
```

Supported `search.sources`:

- `openalex`
- `arxiv`
- `semantic_scholar`
- `crossref`

Polite runtime controls (`runtime` object):

- `max_requests`: hard budget for one run
- `min_interval_seconds`: global pacing floor
- `source_min_interval_seconds`: source-specific pacing overrides
- `max_retries` + `retry_base_seconds`: backoff policy for rate-limit/transient failures
- `cache_dir` + `cache_ttl_hours`: local response cache to reduce repeated requests

## 中文说明

- `post.min_score`：最终得分阈值，低于该值直接丢弃。
- 排序权重计入阈值判断，引用命中仍需通过领域筛选。
- `rules[]`：可扩展规则单元，后续新增子领域时通常只需改配置，不用改脚本。
