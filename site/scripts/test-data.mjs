// Exercise the production preparation script with isolated copies of the inputs.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { cpSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { frequencies, repeatedPairs } from '../src/lib/insights.ts';

const bylines = [
  { authors: ['A', 'B', 'B', 'C'] },
  { authors: ['B', 'A'] },
  { authors: [] },
];
assert.deepEqual(frequencies(bylines, 'authors'), [['A', 2], ['B', 2], ['C', 1]]);
assert.deepEqual(repeatedPairs(bylines, 'authors'), [{ left: 'A', right: 'B', count: 2 }]);

const root = mkdtempSync(join(tmpdir(), 'traffic-catalog-'));
const file = name => join(root, name);
const read = name => readFileSync(file(name), 'utf8');
function prepare(error) {
  const { status, stderr } = spawnSync(process.execPath, [file('site/scripts/prepare-data.mjs')], { encoding: 'utf8' });
  if (error) {
    assert.notEqual(status, 0, 'Incomplete input unexpectedly accepted');
    assert.match(stderr, error);
  } else assert.equal(status, 0, stderr);
}

try {
  for (const input of [
    'site/scripts/prepare-data.mjs', 'README.md', 'README.zh.md', 'data',
    'scripts/yearly_hotspots.py', 'scripts/render_curated_recent.py', 'scripts/render_resources.py',
    'updates/wordcloud/monthly-paper-wordcloud-latest.json',
  ]) cpSync(join('..', input), file(input), { recursive: true });

  prepare();
  // Simulate a data-only commit. No checked-in chart or pre-edited README
  // is available for the new year, and a previous build is still on disk.
  const catalog = () => JSON.parse(read('site/src/data/papers.generated.json'));
  const charts = () => JSON.parse(read('site/public/_data.json'));
  const initial = catalog();
  const year = Math.max(...initial.papers.map(p => p.year)) + 1;
  const recent = initial.stages.find(stage => stage.recentYears);
  const sample = {
    id: `catalog-test-${year}`, year, title: 'Fixtureword traffic forecasting',
    venue_id: initial.papers[0].venueId, paper_url: 'https://example.org/test',
    method_tags: ['New tag', recent.methods[0]], authors: ['New name'], keywords: ['New phrase'],
  };
  const render = () => {
    const result = spawnSync('python3', ['scripts/render_curated_recent.py'], { cwd: root, encoding: 'utf8' });
    assert.equal(result.status, 0, result.stderr);
  };
  const added = file(`data/papers/${year}.json`);
  writeFileSync(added, JSON.stringify([sample]));
  render();
  prepare();
  const updated = catalog();
  assert.equal(updated.count, initial.count + 1);
  assert(updated.papers.find(p => p.id === sample.id).stages.includes(recent.id));
  assert(updated.papers.filter(p => p.stages.includes(recent.id)).every(p => p.year > year - recent.recentYears));
  assert.deepEqual(charts().papersByYear.at(-1), [year, 1]);
  assert.deepEqual(charts().hotspots.years[year], [{ term: 'fixtureword', count: 1 }]);
  for (const [field, value] of [['methodTags', 'New tag'], ['authors', 'New name'], ['keywords', 'New phrase']]) {
    assert.equal(new Map(frequencies(updated.papers, field)).get(value), 1);
  }
  rmSync(added);
  render();
  prepare();
  assert.deepEqual(catalog(), initial);
  assert(!Object.hasOwn(charts().hotspots.years, year));
  const snapshot = JSON.parse(read('data/citations.json'));
  snapshot.retrieved_on = '2000-01-01';
  const newer = snapshot.entries.find(e => e.authorships?.length && !e.retrieved_on);
  newer.cited_by_count = 0;
  const orgId = newer.authorships[0].institutions[0];
  snapshot.institutions[orgId].type = 'company';
  writeFileSync(file('data/citations.json'), JSON.stringify(snapshot));
  prepare();
  assert.equal(JSON.parse(read('site/src/data/papers.generated.json')).citationsRetrievedOn, snapshot.retrieved_on);
  const observed = catalog().papers.find(p => p.id === newer.id);
  assert.equal(observed.observedOn, snapshot.retrieved_on);
  assert.equal(observed.citations, 0);
  assert.equal(observed.institutions.find(i => i.id === orgId).type, 'company');
  delete snapshot.institutions[orgId];
  writeFileSync(file('data/citations.json'), JSON.stringify(snapshot));
  prepare(/Unknown institution/);
  cpSync('../data/citations.json', file('data/citations.json'));

  const original = read('README.zh.md');
  const fixture = initial.provenance.files[0];
  const fixturePath = 'data/papers/' + fixture;
  const rows = JSON.parse(read(fixturePath));
  writeFileSync(file('README.zh.md'), original.replaceAll(rows[0].title, 'Changed title'));
  prepare(/README.zh.md:.*do not match/);
  writeFileSync(file('README.zh.md'), original);
  writeFileSync(file(fixturePath), JSON.stringify([...rows, rows[0]]));
  prepare(/Duplicate paper ID/);
  writeFileSync(file(fixturePath), JSON.stringify(rows));

  for (const name of readdirSync(file('data/papers'))) {
    if (name !== fixture) rmSync(file('data/papers/' + name));
  }
  prepare(/do not match/);
  writeFileSync(file(fixturePath), '{');
  prepare(/Invalid JSON/);
  rmSync(file(fixturePath));
  prepare(/Empty paper catalog/);
  console.log('Catalog completeness and citation-date checks passed.');
} finally {
  rmSync(root, { recursive: true, force: true });
}
