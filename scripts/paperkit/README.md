# PaperKit for research catalogs

PaperKit is a standalone Python 3.12+ library and CLI with no runtime dependencies. The source distribution lives under `scripts/`. Install it from a checkout with `python3.12 -m pip install ./scripts`. Only the `paperkit` package is included. Copy the examples or supply your own files. No site, Git checkout, API key or running service is needed for offline use.

## Start with another subject

These commands use synthetic examples. The second record does not match the astronomy config. Supply your own config with a new set of queries and rules to change fields.

```sh
paperkit discover --config scripts/examples/astronomy.json --input scripts/examples/results.json \
  --candidates queue.json --report-json audit.json --out queue.md
```

Omit `--input` for network searches. Replay processes the supplied records, without applying the network date window. The date window still affects the recency score. Add `--catalog PATH` to compare with a published collection before the output limit. Supply `--decisions PATH` to suppress previously rejected candidate IDs. A decision never publishes a work.

## Parse and inspect data

```sh
paperkit parse arxiv response.xml --out results.json
paperkit parse crossref page1.json page2.json --out results.json
paperkit quality my-papers.json --fields doi authors keywords --out coverage.json
paperkit enrich --data-dir my-papers.json --report-json proposals.json
```

The parsers accept arXiv Atom feeds and single-work or search JSON responses from OpenAlex, Crossref and Semantic Scholar. They do not parse PDF pages. Parsed results include title, year, venue, URL, source, identifiers, authors and available abstracts. They can be passed directly to `discover --input`. Keep raw responses and abstracts local. The structured review queue omits abstracts.

A **catalog** is a JSON array or a directory of arrays. Existing records need a unique string `id` and a `title`. Optional `year`, `doi`, `arxiv_id`, `openalex_id`, `paper_url`, `authors`, `abstract` and `short_name` provide matching evidence. Unrelated fields are retained.

```python
from paperkit import identifiers
from paperkit.search import parse_response
from paperkit.matching import Index
from paperkit.metadata import quality
from dataclasses import asdict
from pathlib import Path

records = [{"id": "paper-a", "title": "A study", "arxiv_id": "2301.12345v2"}]
index = Index(records)
for paper in parse_response("arxiv", Path("response.xml").read_text()):
    print(identifiers(asdict(paper)), index.match(asdict(paper)))
print(quality(records))
```

## Review policy

- DOI, unversioned arXiv IDs and OpenAlex work IDs form lookup keys. Preserve versioned arXiv links for byline checks. Matching IDs with conflicting titles or bylines require review.
- Similarity uses title, author overlap, abstract token overlap, year proximity and model name where provided. Scores renormalize over available signals and are only for ordering potential matches. Missing fields reduce the available evidence. Look at the recorded signals when reviewing a pair.
- Enrichment defaults to a dry run. Pass `--apply` only on a review branch. It fills empty fields with evidence, preserves existing values and never moves records between files. A preprint's publisher DOI is a publication suggestion. Use `--offline --snapshot PATH` to reuse dated OpenAlex work identities. Affiliation-only bylines are incomplete and never fill the author field.
- Requests use a local cache with source-specific pacing, retries and a total request budget. Review source errors before accepting any changes. Do not commit cached API responses.

## Reuse citation and institution processing

The same library exposes OpenAlex work matching and dated institution observations. The following example performs network requests and produces a snapshot in memory. The third parameter of `snapshot` accepts a previous snapshot when one exists.

```python
from pathlib import Path
from paperkit import read_records
from paperkit.citations import audit, fetch_works, lookup_key, snapshot

works = read_records(Path("my-papers.json"))
matches = fetch_works({lookup_key(p) for p in works} - {None})
report = audit(works, matches)
if report["matched"]:
    observations = snapshot(works, report, {})
```

## 使用方法

在仓库根目录运行 `python3.12 -m pip install ./scripts` 后，可以在任意项目中调用 `paperkit` 或通过 Python 导入。安装包只包含通用模块。可以用 `paperkit parse` 将保存的出版数据转成统一格式，用 `discover --input` 离线执行筛选和去重，或直接按配置联网检索。

现有目录使用 JSON 数组，每项至少包含唯一的 `id` 和 `title`。支持单文件和按年拆分的目录。使用 `quality` 检查字段覆盖，使用 `enrich` 查看补全建议。只有显式传入 `--apply` 才会写入缺失字段。检索结果和审核记录不会自动成为正式论文。

领域配置可使用 `search.queries`、`search.sources`、`post.rules` 和 `rank`。为引用发现设置 `search.citation_seeds`，还可以用 `search.seed_filter` 指定作为起点的论文。字段支持以点分隔的路径。未配置种子时仅按查询词检索。
