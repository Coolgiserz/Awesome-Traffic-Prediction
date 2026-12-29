# AGENTS.md

## Project

Awesome Traffic Prediction is a documentation-first research catalog. Readers use the bilingual GitHub README files and a static Astro site. Keep the project usable without a running backend. The historical design notes in `docs/evolution/` describe earlier stages.

## Where to edit

- Maintain one record per work in `data/papers/YYYY.json`. Check for duplicate titles, DOI, arXiv and OpenAlex identifiers. Preserve published IDs when correcting a title or a year. File a journal article under its formal issue year and record earlier release years in `alt_years`.
- Register venue IDs and short labels in `data/venues.json`. Follow `data/schema/`. Prefer author implementations and distinguish third-party reproductions in `code_links[].kind`. A metadata lookup and a successful URL check have separate dates.
- Maintain datasets, toolkits and groups in `data/datasets.json`, `data/toolkits.json` and `data/research-groups.json`. Use stable dataset IDs in paper records. Keep dataset guides under `datasets/` with English and Chinese explanations, source links and evaluation details.
- Edit the two README files together. Preserve the `0x00` section numbering and GitHub-flavored Markdown. The generated annual format is `[Venue Year] Title [[paper]](URL) [[code]](URL)`. Change the data or renderer for sections between `START AUTO` and `END AUTO`.
- Keep the two `research-lineage*.md` guides aligned. The site imports both directly. Monthly search results under `updates/` are candidates for review.
- Keep Python maintenance utilities in `scripts/` and prefer the standard library. The existing static site lives in `site/`. Use shared bilingual components and the URL helpers in `site/src/lib/url.ts`. Avoid adding runtime services or committing generated site files.

## Checks

From the repository root, use Python 3.12 with `jsonschema` installed. After catalog edits run `python3 scripts/render_curated_recent.py` to refresh both README files. Then run the offline checks.

```sh
python3 scripts/check_catalog.py
python3 scripts/render_curated_recent.py --check
python3 scripts/check_readme_sync.py
python3 scripts/check_venue_consistency.py --strict
python3 -m unittest discover -s scripts/tests -p 'test_*.py'
```

After changing titles or years, regenerate the [yearly charts](scripts/README.md#yearly_hotspotspy). When site inputs change, follow the [site instructions](site/README.md) for Node, pnpm and Chromium. Run `pnpm check`, `pnpm build` and `pnpm test` from `site/`. The tests verify built URLs, search, navigation, mobile layouts and chart behavior.

## Contributions

Open an issue for major changes, use a separate branch, and follow [CONTRIBUTION.md](CONTRIBUTION.md). Verify external links and implementation ownership for changed citations. Describe the evidence and any inconclusive checks in the PR. Update the two README resource badges together for significant catalog revisions. Use Conventional Commits and leave semantic release versions to release-please.
