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
    'updates/hotspots/yearly-hotspots.json', 'updates/wordcloud/monthly-paper-wordcloud-latest.json',
  ]) cpSync(join('..', input), file(input), { recursive: true });

  prepare();
  const snapshot = JSON.parse(read('data/citations.json'));
  snapshot.retrieved_on = '2000-01-01';
  writeFileSync(file('data/citations.json'), JSON.stringify(snapshot));
  prepare();
  assert.equal(JSON.parse(read('site/src/data/papers.generated.json')).citationsRetrievedOn, snapshot.retrieved_on);

  const original = read('README.zh.md');
  const rows = JSON.parse(read('data/papers/2018.json'));
  writeFileSync(file('README.zh.md'), original.replaceAll(rows[0].title, 'Changed title'));
  prepare(/README.zh.md:.*do not match/);
  writeFileSync(file('README.zh.md'), original);
  writeFileSync(file('data/papers/2018.json'), JSON.stringify([...rows, rows[0]]));
  prepare(/Duplicate paper ID/);
  writeFileSync(file('data/papers/2018.json'), JSON.stringify(rows));

  for (const name of readdirSync(file('data/papers'))) {
    if (name !== '2018.json') rmSync(file('data/papers/' + name));
  }
  prepare(/do not match/);
  writeFileSync(file('data/papers/2018.json'), '{');
  prepare(/Invalid JSON/);
  rmSync(file('data/papers/2018.json'));
  prepare(/Empty paper catalog/);
  console.log('Catalog completeness and citation-date checks passed.');
} finally {
  rmSync(root, { recursive: true, force: true });
}
