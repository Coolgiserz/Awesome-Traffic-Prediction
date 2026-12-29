# Contributing

This collection covers traffic prediction papers, datasets, tools and evaluation practices. Both README files and the static site share the same research catalog.

## Before opening a pull request

1. For major changes, open an issue to discuss the scope and organization.
2. Work on a separate branch. Check the existing catalog for the title, DOI, arXiv identifier and model aliases.
3. Verify the paper, year, venue and implementation against primary sources. Cite those sources in your pull request. State any checks that remained inconclusive.
4. Keep English and Chinese navigation and descriptions aligned. Preserve the numbered `0x00` sections and update both resource badges for significant revisions.

## Adding or correcting a paper

Edit `data/papers/YYYY.json` using the [paper schema](data/schema/paper.schema.json). Each publication has one stable ID. Preserve it across title and year corrections because the site uses it in both permanent detail URLs. Prefer the conference proceedings or journal issue year. For preprints use the first submission year and keep alternative years in `alt_years` when a formal version appears.

- Register new venues in [the venue directory](data/venues.json). Use the same short label, ID and venue type in the paper.
- Prefer a publisher, DOI or arXiv URL for `paper_url`. Use `code_url` for the main implementation and list implementations in `code_links`. Mark confirmed author code as `official` and reproductions as `reimplementation`. Leave unavailable links empty.
- Use `short_name` for the model name and `aliases` for common variants. Link confirmed datasets by ID. An empty dataset list means the information has not been annotated.
- For landmark papers, give a research track and a one-sentence contribution in both `impact.role` and `impact.role_zh`. Include the model name and confirmed datasets. Recent highlights use bilingual `note_en` and `note_zh`.
- `verification.checked_at` dates a metadata check. Record the result of testing the primary paper URL under `link_ok` and `link_checked_at`. Use `null` for inconclusive results such as publisher bot checks. A working URL alone cannot establish implementation ownership.

## Maintaining resources

Use [datasets](data/datasets.json), [toolkits](data/toolkits.json) and [research groups](data/research-groups.json) for shared listings. A dataset with `local_doc` also appears in the benchmark matrix. Include the source, version, time range, units, split boundaries, horizons and masking policy where known. Cite the processing code or paper and describe which choices vary by release. Keep local links relative to the guide in `datasets/`.

The site also reads `research-lineage.md` and `research-lineage.zh.md`. Update them together. Monthly candidates are suggestions for manual review. See [maintenance scripts](scripts/README.md) for metadata, citation snapshots and charts.

## Render and verify

Use a Python 3.12 virtual environment from the repository root. The renderer uses the standard library. Schema checks require `jsonschema`.

```sh
python3 -m pip install "jsonschema>=4.18,<5"
python3 scripts/render_curated_recent.py
python3 scripts/render_curated_recent.py --check
python3 scripts/check_catalog.py
python3 scripts/check_readme_sync.py
python3 scripts/check_venue_consistency.py --strict
python3 -m unittest discover -s scripts/tests -p 'test_*.py'
```

The renderer writes the complete bilingual annual lists, classic and recent selections, topic index and resource blocks. Keep manual edits outside `START AUTO` and `END AUTO`. Run `python3 scripts/check_catalog.py --compare origin/main` to review added and removed IDs. When adding papers or changing titles or years, refresh the [annual charts](scripts/README.md#yearly_hotspotspy).

For changes to the site or its inputs, run the [static site checks](site/README.md). Include the test results in the PR. Check both languages and test the affected route with the GitHub Pages prefix.

## Review and releases

Use pull requests to `main` with at least one reviewer for content changes. Follow Conventional Commits (`feat:`, `fix:`, `feat!:` or `BREAKING CHANGE`). [Release Please](.github/workflows/release-please.yml) maintains the semantic version, changelog, release manifest and site package version. Merging the release PR publishes the tag and GitHub release.
