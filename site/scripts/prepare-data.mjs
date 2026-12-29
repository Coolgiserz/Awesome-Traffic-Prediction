#!/usr/bin/env node
// Build-time bridge. The catalog owns the records. A partial import must fail
// before publishing, even when a previous build is still present locally.
import { readFile, writeFile, mkdir, readdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';

// Fail before doing any work when the runtime cannot run Astro. Astro 7's
// engines field is an exact minimum ("node >=22.23.4"), and the failure mode
// without this check is the worst kind: prepare-data succeeds, writes files, and
// the build only dies later inside Astro — see the Node 20 CI failure.
const NODE_MIN = [22, 23, 4];
{
  const [maj, min, pat] = process.versions.node.split('.').map(Number);
  const tooOld =
    maj < NODE_MIN[0] ||
    (maj === NODE_MIN[0] && (min < NODE_MIN[1] || (min === NODE_MIN[1] && pat < NODE_MIN[2])));
  if (tooOld && !process.env.PREPARE_DATA_SKIP_NODE_CHECK) {
    console.error(
      `[prepare-data] FATAL node ${process.versions.node} is too old: Astro 7 needs ` +
        `>=${NODE_MIN.join('.')}. Set PREPARE_DATA_SKIP_NODE_CHECK=1 to bypass.`,
    );
    process.exit(1);
  }
}

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SITE_DIR = path.resolve(HERE, '..');
const REPO_DIR = path.resolve(SITE_DIR, '..');
const FORCE = process.argv.includes('--force');

const log = (...a) => console.log('[prepare-data]', ...a);

/* ------------------------------------------------------------------ utils */

async function readJson(file) {
  const text = await readFile(path.join(REPO_DIR, file), 'utf8');
  try {
    return JSON.parse(text);
  } catch (err) {
    throw new Error(`Invalid JSON in ${file}: ${err.message}`);
  }
}

function normalizePaper(item, file, venues, citations) {
  const title = item.title ?? item.name;
  if (!title || !item.id || !item.paper_url || file !== `${item.year}.json`) {
    throw new Error(`Invalid paper ${item.id} in ${file}`);
  }
  const year = Number(item.year ?? 0) || null;
  const tags = item.method_tags ?? item.methodTags ?? item.tags ?? [];
  const codeLinks = Array.isArray(item.code_links) ? item.code_links : [];
  const altUrls = item.alt_urls && typeof item.alt_urls === 'object' ? item.alt_urls : {};
  const observation = citations.get(item.id);

  return {
    id: item.id,
    aliases: item.aliases ?? [],
    lang: item.lang ?? null,
    year,
    altYears: Array.isArray(item.alt_years) ? item.alt_years : [],
    venue: venues.get(item.venue_id)?.short_name ?? item.venue,
    venueId: item.venue_id ?? null,
    venueType: item.venue_type ?? 'unknown',
    shortName: item.short_name ?? '',
    title,
    titleZh: item.title_zh ?? null,
    paperUrl: item.paper_url ?? item.paperUrl ?? null,
    altUrls,
    codeUrl: item.code_url ?? item.codeUrl ?? null,
    codeLinks,
    dataUrl: item.data_url ?? item.dataUrl ?? null,
    // Legacy records used `review` / `sota` as extra links, not always `review`.
    reviewUrl: item.review_url ?? item.reviewUrl ?? altUrls.review ?? null,
    projectUrl: item.project_url ?? null,
    doi: item.doi ?? null,
    arxivId: item.arxiv_id ?? null,
    openalexId: observation?.openalex_id ?? item.openalex_id ?? null,
    authors: Array.isArray(item.authors) ? item.authors : [],
    keywords: item.keywords ?? [],
    datasets: Array.isArray(item.datasets) ? item.datasets : [],
    layers: Array.isArray(item.layers) ? item.layers : [],
    directionTags: Array.isArray(item.direction_tags) ? item.direction_tags : [],
    badges: [],
    section: item.section ?? 'deep_learning',
    track: item.track ?? item.section ?? 'deep_learning',
    task: item.task_en ?? 'Traffic forecasting',
    taskZh: item.task_zh ?? null,
    methodTags: Array.isArray(tags) ? tags : [],
    note: item.note_en ?? item.note ?? null,
    noteZh: item.note_zh ?? null,
    featured: Boolean(item.featured ?? item.in_digest),
    status: item.status ?? 'active',
    impact: item.impact ?? null,
    venueTier: venues.get(item.venue_id)?.tier ?? null,
    citations: observation?.cited_by_count ?? null,
    observedOn: observation?.observedOn ?? null,
    institutions: observation?.institutions ?? [],
    verification: item.verification ?? null,
    provenance: item.provenance ?? null,
    source: `data/papers/${file}`,
  };
}

async function loadCatalog(venues, citations) {
  const dir = path.join(REPO_DIR, 'data/papers');
  const files = (await readdir(dir)).filter((file) => file.endsWith('.json')).sort();
  const papers = [];
  const ids = new Set();
  for (const file of files) {
    const items = await readJson(`data/papers/${file}`);
    if (!Array.isArray(items) || !items.length) throw new Error(`Invalid catalog file: ${file}`);
    for (const item of items) {
      if (ids.has(item.id)) throw new Error(`Duplicate paper ID: ${item.id}`);
      ids.add(item.id);
      papers.push(normalizePaper(item, file, venues, citations));
    }
  }
  if (!papers.length) throw new Error('Empty paper catalog');

  // Compare the complete generated lists, including papers from specialty
  // sections. A different title or URL at the same count is still drift.
  for (const file of ['README.md', 'README.zh.md']) {
    const text = await readFile(path.join(REPO_DIR, file), 'utf8');
    const block = text.match(/<!-- START AUTO RECENT PAPERS -->([\s\S]*?)<!-- END AUTO RECENT PAPERS -->/);
    const entries = (block?.[1] ?? '').split(/\r?\n/).filter((line) => /^\d+\. /.test(line));
    const keys = new Set(entries.map(line =>
      line.replace(/^\d+\. /, '').replace(/(\[\[paper\]\]\(\S+\)).*$/, '$1')
    ));
    if (entries.length !== papers.length || keys.size !== papers.length ||
        papers.some(p => !keys.has(`[${p.venue} ${p.year}] ${p.title} [[paper]](${p.paperUrl})`))) {
      throw new Error(`${file}: ${entries.length} annual entries do not match ${papers.length} papers. Check missing years and regenerate both full lists.`);
    }
  }
  return { papers, provenance: { source: 'data/papers', files, readmeCount: papers.length } };
}

async function buildChartData(papers) {
  // The reviewed README images can trail the catalog. Calculate the live
  // site's terms directly from the same checkout with the shared tokenizer.
  const yearly = JSON.parse(execFileSync('python3', ['scripts/yearly_hotspots.py', '--json-stdout'], {
    cwd: REPO_DIR, encoding: 'utf8',
  }));
  const file = 'monthly-paper-wordcloud-latest.json';
  const wordcloud = { ...await readJson(`updates/wordcloud/${file}`), file };

  const byYear = new Map();
  const byVenue = new Map();
  const byTask = new Map();
  const byTier = new Map();
  const byImpact = new Map();
  const byLayer = new Map();
  const byDirection = new Map();
  for (const p of papers) {
    if (p.year) byYear.set(p.year, (byYear.get(p.year) ?? 0) + 1);
    if (p.venue) byVenue.set(p.venue, (byVenue.get(p.venue) ?? 0) + 1);
    if (p.task) byTask.set(p.task, (byTask.get(p.task) ?? 0) + 1);
    if (p.venueTier) byTier.set(p.venueTier, (byTier.get(p.venueTier) ?? 0) + 1);
    if (p.impact?.tier) byImpact.set(p.impact.tier, (byImpact.get(p.impact.tier) ?? 0) + 1);
    for (const l of p.layers ?? []) byLayer.set(l, (byLayer.get(l) ?? 0) + 1);
    for (const d of p.directionTags ?? []) byDirection.set(d, (byDirection.get(d) ?? 0) + 1);
  }
  const top = (m, n = 15) =>
    [...m.entries()].sort((a, b) => b[1] - a[1]).slice(0, n);

  return {
    generatedUtc: new Date().toISOString(),
    papersByYear: [...byYear.entries()].sort((a, b) => a[0] - b[0]),
    topVenues: top(byVenue),
    taskCounts: [...byTask.entries()].sort((a, b) => b[1] - a[1]),
    venueTiers: [...byTier.entries()],
    impactTiers: [...byImpact.entries()],
    layerCounts: top(byLayer),
    directionCounts: top(byDirection, 20),
    hotspots: yearly
      ? { generatedUtc: yearly.generated_utc, topk: yearly.topk, years: yearly.years }
      : null,
    wordcloud: wordcloud
      ? {
          generatedUtc: wordcloud.generated_utc,
          file: wordcloud.file,
          topWords: wordcloud.top_words ?? [],
        }
      : null,
  };
}

function observations(snapshot) {
  return new Map(snapshot.entries.map(entry => {
    // Use the byline attached to each affiliation. Catalog names and order
    // can differ from OpenAlex, so joining on positions would invent links.
    const groups = new Map();
    for (const row of entry.authorships ?? []) {
      for (const id of row.institutions) {
        const org = snapshot.institutions[id];
        if (!org) throw new Error(`Unknown institution ${id} on ${entry.id}`);
        if (!groups.has(id)) groups.set(id, { id, ...org, authors: [] });
        groups.get(id).authors.push(row.name);
      }
    }
    return [entry.id, {
      ...entry, observedOn: entry.retrieved_on ?? snapshot.retrieved_on,
      institutions: [...groups.values()].sort((a, b) => b.authors.length - a.authors.length),
    }];
  }));
}

function assignStages(papers, stages) {
  const latest = Math.max(...papers.map(p => p.year));
  for (const p of papers) {
    p.stages = stages.filter(stage => {
      if (stage.recentYears && p.year <= latest - stage.recentYears) return false;
      return stage.sections?.includes(p.section) || stage.tracks?.includes(p.impact?.track)
        || p.directionTags.some(tag => stage.directions?.includes(tag))
        || p.methodTags.some(tag => stage.methods.includes(tag));
    }).map(stage => stage.id);
  }
}

/* ---------------------------------------------------------------- main */

async function main() {
  const venues = new Map((await readJson('data/venues.json')).map(v => [v.id, v]));
  const snapshot = await readJson('data/citations.json');
  const { papers, provenance } = await loadCatalog(venues, observations(snapshot));
  const stages = await readJson('data/lineage.json');
  assignStages(papers, stages);
  const payload = {
    provenance,
    citationsRetrievedOn: snapshot.retrieved_on,
    count: papers.length,
    papers,
    stages,
    datasets: await readJson('data/datasets.json'),
    toolkits: await readJson('data/toolkits.json'),
    groups: await readJson('data/research-groups.json'),
  };
  const outJson = path.join(SITE_DIR, 'src/data/papers.generated.json');
  await mkdir(path.dirname(outJson), { recursive: true });
  const json = JSON.stringify(payload, null, 2) + '\n';
  const prev = await readFile(outJson, 'utf8').catch(err => {
    if (err.code !== 'ENOENT') throw err;
    return null;
  });
  if (FORCE || prev !== json) await writeFile(outJson, json);

  const charts = await buildChartData(papers);
  const outCharts = path.join(SITE_DIR, 'public/_data.json');
  await mkdir(path.dirname(outCharts), { recursive: true });
  await writeFile(outCharts, JSON.stringify(charts), 'utf8');
  log(`wrote ${path.relative(REPO_DIR, outCharts)}`);

  // Quick sanity report so CI logs show what the site will render.
  const years = papers.map((p) => p.year).filter(Boolean);
  log(
    `${papers.length} papers | years ${Math.min(...years)}..${Math.max(...years)} | with code ${papers.filter((p) => p.codeUrl).length}` +
      ` | with data ${papers.filter((p) => p.dataUrl).length}` +
      ` | with doi ${papers.filter((p) => p.doi).length}` +
      ` | landmarks ${papers.filter((p) => p.impact?.tier === 'landmark').length}` +
      ` | top venues ${papers.filter((p) => p.venueTier === 'top').length}`,
  );
}

main().catch((err) => {
  console.error('[prepare-data] failed:', err);
  process.exit(1);
});
