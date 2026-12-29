// Verify the actual static output including Pagefind, without a server or network.
import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const dist = path.resolve('dist');
const read = file => readFileSync(file, 'utf8');
const base = new URL(process.env.SITE_BASE ?? '/Awesome-Traffic-Prediction/',
  process.env.SITE_URL ?? 'https://coolgiserz.github.io');
if (!base.pathname.endsWith('/')) base.pathname += '/';
const absolute = route => new URL(route, base).href;
const files = readdirSync(dist, { recursive: true });
const paths = files.filter(file => file.endsWith('index.html')).map(file => file.slice(0, -10));
const papers = readdirSync('../data/papers').filter(file => file.endsWith('.json'))
  .flatMap(file => JSON.parse(read(`../data/papers/${file}`)));
const snapshot = JSON.parse(read('../data/citations.json'));
const byPaper = new Map(snapshot.entries.map(entry => [entry.id, entry]));
const rules = JSON.parse(read('../data/lineage.json'));
const dcrnn = papers.find(p => p.short_name === 'DCRNN');
assert(dcrnn, 'Missing DCRNN fixture');
const detail = `papers/${dcrnn.id}/`;
const errors = [];

function local(url) {
  assert(url.pathname.startsWith(base.pathname), `Link outside deployment base: ${url}`);
  return decodeURIComponent(url.pathname.slice(base.pathname.length));
}

async function audit(page) {
  const pages = new Map();
  const links = [];
  // Parse the built HTML in a detached document. No scripts execute here.
  for (const route of paths) {
    const data = await page.evaluate(html => {
      const doc = new DOMParser().parseFromString(html, 'text/html');
      const href = selector => doc.querySelector(selector)?.getAttribute('href');
      const filter = key => doc.querySelector(`[data-pagefind-filter="${key}"]`)?.textContent;
      return {
        lang: doc.documentElement.lang,
        canonical: href('link[rel=canonical]'),
        en: href('link[hreflang=en]'),
        zh: href('link[hreflang=zh-CN]'),
        fallback: href('link[hreflang=x-default]'),
        search: href('[data-search-trigger]'),
        year: filter('year'),
        venue: filter('venue'),
        citations: doc.querySelector('.detail-head .citation')?.dataset.citations,
        observed: doc.querySelector('.detail-head .citation time')?.dateTime,
        observedLabel: doc.querySelector('.detail-head .citation small')?.textContent.trim(),
        affiliationDate: doc.querySelector('.institutions + small time')?.dateTime,
        institutions: Array.from(doc.querySelectorAll('.institutions li'), li => [
          li.dataset.org, li.querySelector('a').textContent, li.querySelector('a.chip').getAttribute('href'),
          li.querySelector('div').textContent,
        ]),
        ids: Array.from(doc.querySelectorAll('[id]'), node => node.id),
        links: Array.from(doc.querySelectorAll('[href],[src],[action]'), node =>
          node.getAttribute('href') ?? node.getAttribute('src') ?? node.getAttribute('action')),
      };
    }, read(path.join(dist, route, 'index.html')));
    const zh = route.startsWith('zh/');
    const en = zh ? route.slice(3) : route;
    assert.equal(data.lang, zh ? 'zh-CN' : 'en', route);
    assert.equal(data.canonical, absolute(route), route);
    assert.equal(data.en, absolute(en), route);
    assert.equal(data.fallback, data.en, route);
    assert.equal(data.zh, absolute(`zh/${en}`), route);
    assert.equal(data.search, base.pathname + (zh ? 'zh/' : '') + 'search/', route);
    assert.equal(data.ids.length, new Set(data.ids).size, `Duplicate HTML id in ${route}`);
    pages.set(route, data);
    for (const ref of data.links) {
      const url = new URL(ref, data.canonical);
      if (url.origin === base.origin) links.push({ route, url });
    }
  }

  for (const { route, url } of links) {
    const target = local(url);
    const file = path.join(dist, target, url.pathname.endsWith('/') ? 'index.html' : '');
    assert(existsSync(file), `${route} → ${url}: missing target`);
    if (url.hash && pages.has(target)) {
      assert(pages.get(target).ids.includes(decodeURIComponent(url.hash.slice(1))), `${route} → ${url}: missing id`);
    }
  }
  for (const prefix of ['', 'zh/']) {
    const expected = papers.map(p => `${prefix}papers/${p.id}/`);
    const actual = paths.filter(p => p.startsWith(prefix + 'papers/') && p !== prefix + 'papers/');
    assert.deepEqual(actual.sort(), expected.sort(), 'Published paper IDs differ from data/papers');
    for (const p of papers) {
      const page = pages.get(`${prefix}papers/${p.id}/`);
      assert.equal(page.year, String(p.year), p.id);
      assert.equal(page.venue, p.venue, p.id);
      const entry = byPaper.get(p.id);
      assert.equal(page.citations, entry?.cited_by_count?.toString(), p.id);
      const retrieved = entry?.retrieved_on ?? snapshot.retrieved_on;
      if (entry?.cited_by_count != null) {
        assert.equal(page.observed, retrieved, p.id);
        assert.equal(page.observedLabel, `${prefix ? '引用量查询于' : 'Count retrieved on'} ${retrieved}`, p.id);
      }
      if (page.institutions.length) assert.equal(page.affiliationDate, retrieved, p.id);
      const authors = entry?.authorships ?? [];
      assert.equal(page.institutions.length, new Set(authors.flatMap(a => a.institutions)).size, p.id);
      for (const [id, name, href, names] of page.institutions) {
        assert.equal(name, snapshot.institutions[id].name);
        assert.equal(new URL(href, base).searchParams.get('type'), snapshot.institutions[id].type);
        assert.equal(names, authors.filter(a => a.institutions.includes(id)).map(a => a.name).join(' · '));
      }
    }
  }
  const sitemap = await page.evaluate(xml => {
    const doc = new DOMParser().parseFromString(xml, 'application/xml');
    return Array.from(doc.getElementsByTagName('loc'), node => node.textContent);
  }, read('dist/sitemap.xml'));
  assert.deepEqual(sitemap.sort(), paths.map(absolute).sort(), 'Sitemap coverage');
  assert(read('dist/robots.txt').includes(absolute('sitemap.xml')));
  console.log(`Verified ${pages.size} pages, ${papers.length * 2} paper routes and ${links.length} internal references at ${base.pathname}`);
}

async function checkInsights(page, prefix) {
  const go = route => page.goto(absolute(prefix + route));
  const visibleIds = () => page.locator('.paper:not([hidden]) .title a')
    .evaluateAll(links => links.map(link => link.pathname.split('/').at(-2)).sort());
  const expectPapers = async expected => {
    await page.waitForFunction(n => document.querySelectorAll('.paper:not([hidden])').length === n, expected.length);
    assert.deepEqual(await visibleIds(), expected.map(p => p.id).sort());
  };
  await go('trends/');
  const timeline = page.locator('#method-timeline');
  const years = [...new Set(papers.map(p => p.year))].sort((a, b) => a - b);
  const coverage = await page.locator('#paper-insights .coverage tbody tr')
    .evaluateAll(rows => rows.map(row => Array.from(row.cells, cell => Number(cell.textContent))));
  assert.deepEqual(coverage, years.map(year => {
    const group = papers.filter(p => p.year === year);
    return [year, group.length, ...['method_tags', 'authors', 'keywords'].map(field =>
      group.filter(p => p[field]?.length).length)];
  }));
  const allMethods = new Set(papers.flatMap(p => p.method_tags ?? []));
  const visibleRows = timeline.locator('tbody tr:visible');
  const expand = timeline.locator('#method-all');
  if (await expand.count()) await expand.check();
  assert.equal(await visibleRows.count(), allMethods.size);
  const cells = await timeline.locator('td a').evaluateAll(links => links.map(a => [
    a.href, a.querySelector('.count').textContent, a.querySelector('.share').textContent,
  ]));
  const combinations = new Set(papers.flatMap(p => (p.method_tags ?? []).map(tag => JSON.stringify([p.year, tag]))));
  for (const [href, count, share] of cells) {
    const params = new URL(href).searchParams;
    const year = Number(params.get('y'));
    const tag = params.get('m');
    assert(combinations.delete(JSON.stringify([year, tag])), href);
    const group = papers.filter(p => p.year === year);
    const n = group.filter(p => p.method_tags?.includes(tag)).length;
    assert.equal(Number(count), n);
    assert.equal(share, Math.round(1000 * n / group.length) / 10 + '%');
  }
  assert.equal(combinations.size, 0);
  await timeline.locator('#method-share').check();
  if (cells.length) {
    const cell = timeline.locator('td a').first();
    const params = new URL(cells[0][0]).searchParams;
    assert(await cell.locator('.share').isVisible());
    await cell.click();
    await expectPapers(papers.filter(p => p.year === Number(params.get('y')) && p.method_tags?.includes(params.get('m'))));
  }
  for (const [field, key] of [['method_tags', 'm'], ['authors', 'a']]) {
    await go('trends/');
    const panel = page.locator(key === 'm' ? '[data-insight="methodTags"]' : '[data-insight="authors"]');
    const links = await panel.locator('.joint').evaluateAll(nodes => nodes.map(a => [a.href, Number(a.textContent)]));
    if (!links.length) {
      assert(!papers.some((p, i) => papers.slice(i + 1).some(q =>
        new Set(p[field]?.filter(v => q[field]?.includes(v))).size >= 2)));
      continue;
    }
    for (const [url, count] of links) {
      const values = new URL(url).searchParams.getAll(key);
      assert.equal(new Set(values).size, 2);
      assert.equal(count, papers.filter(p => values.every(v => p[field]?.includes(v))).length);
    }
    await panel.locator('.joint').first().click();
    const values = new URL(page.url()).searchParams.getAll(key);
    await expectPapers(papers.filter(p => values.every(v => p[field]?.includes(v))));
    if (key === 'a') {
      await page.locator('#exact-filters button').first().click();
      await expectPapers(papers.filter(p => p.authors?.includes(values[1])));
      await page.reload();
      await expectPapers(papers.filter(p => p.authors?.includes(values[1])));
    }
    await page.click('#paper-reset');
    await expectPapers(papers);
    assert.equal(new URL(page.url()).search, '');
  }
  await go('trends/');
  const words = page.locator('[data-insight="keywords"] a');
  if (!papers.some(p => p.keywords?.length)) {
    assert.equal(await words.count(), 0);
    return;
  }
  const href = await words.first().getAttribute('href');
  const keyword = new URL(href, base).searchParams.get('k');
  assert(keyword);
  await words.first().click();
  const expected = papers.filter(p => p.keywords?.includes(keyword));
  await expectPapers(expected);
  await page.locator('.paper:not([hidden]) .title a').first().click();
  await page.locator(`.tag-block a[href="${href}"]`).click();
  await expectPapers(expected);
}

async function institutionActivity(page, go, checkResults) {
  const ids = paper => new Set(byPaper.get(paper.id)?.authorships?.flatMap(a => a.institutions));
  const works = id => papers.filter(p => ids(p).has(id));
  const param = key => new URL(page.url()).searchParams.get(key);
  const picker = page.locator('#org-picker');
  const query = picker.locator('input[type=search]');
  const options = picker.locator('.org-results button');
  const activity = page.locator('#org-activity');
  await go('trends/');
  await page.locator('#publication-stats .activity').first().click();
  await activity.waitFor();
  const leader = param('org');
  await checkResults(works(leader));
  assert.equal(await activity.locator('h2').textContent(), snapshot.institutions[leader].name);

  await go('trends/');
  await page.locator('#publication-stats .range a').click();
  await query.waitFor();
  assert.equal(await options.count(), 5);
  assert.equal(await options.first().getAttribute('data-id'), leader);
  await picker.locator('[data-next]').click();
  assert.notEqual(await options.first().getAttribute('data-id'), leader);
  await picker.locator('[data-prev]').click();
  await query.fill('no such institution xyz');
  assert.equal(await options.count(), 0);
  const id = 'I139660479'; // Central South University spans several years and shared papers.
  for (const text of ['中南大学', 'central south', id, 'csu']) {
    await query.fill(text);
    assert.equal(await options.first().getAttribute('data-id'), id);
  }
  await query.press('Enter');
  await page.waitForURL(url => url.searchParams.get('org') === id);
  const expected = works(id);
  await checkResults(expected);
  const years = await activity.locator('.org-years a[href]').evaluateAll(nodes =>
    nodes.map(a => [Number(a.dataset.year), Number(a.querySelector('b').textContent)]));
  assert.deepEqual(years, [...new Set(expected.map(p => p.year))].sort().map(year =>
    [year, expected.filter(p => p.year === year).length]));
  await activity.locator('.org-years a[href]').first().click();
  await checkResults(expected.filter(p => p.year === years[0][0]));
  await activity.locator('[data-methods] a').first().click();
  assert(param('m'));
  await checkResults(expected.filter(p => p.method_tags?.includes(param('m'))));
  const partners = new Set(expected.flatMap(p => [...ids(p)]));
  partners.delete(id);
  assert.equal(await activity.locator('[data-partners] a').count(), partners.size);
  await activity.locator('[data-more-partners] summary').click();
  await activity.locator('[data-partners] a').last().click();
  const co = param('co');
  assert(partners.has(co));
  await page.reload();
  await checkResults(expected.filter(p => ids(p).has(co)));
  await activity.locator('[data-co-clear]').click();
  await page.waitForURL(url => !url.searchParams.has('co'));
  await checkResults(expected);
  await page.selectOption('[data-field=type]', Object.values(snapshot.institutions)
    .find(org => org.type !== snapshot.institutions[id].type).type);
  await page.waitForURL(url => !url.searchParams.has('org'));
  assert(await activity.isHidden());

  const single = Object.keys(snapshot.institutions).find(id => works(id).length === 1);
  await go(`papers/?org=${single}&co=invalid`);
  await checkResults(works(single));
  assert.equal(param('co'), null);
  assert(await activity.locator('.org-years').isHidden());
  assert((await activity.locator('.org-single').getAttribute('href')).endsWith(`/${works(single)[0].id}/`));
  await page.click('#paper-reset');
  await page.waitForURL(url => !url.search);
  assert(await activity.isHidden());
  await checkResults(papers);
  await go('papers/?q=中南大学');
  await checkResults(expected);
}

async function research(page, prefix) {
  const go = route => page.goto(absolute(prefix + route));
  const cards = page.locator('.paper:not([hidden])');
  async function checkResults(expected) {
    await page.locator('#paper-list[data-ready]').waitFor();
    const ids = await cards.locator('.title a').evaluateAll(nodes => nodes.map(a => a.pathname.split('/').at(-2)));
    assert.deepEqual(ids.sort(), expected.map(p => p.id).sort());
  }

  await go('trends/');
  const snapshotLabel = `${prefix ? '数据快照日期' : 'data snapshot from'} ${snapshot.retrieved_on}`;
  assert((await page.locator('#publication-stats > p').textContent()).includes(snapshotLabel));
  assert.equal(await page.locator(`#publication-stats .citation time[datetime="${snapshot.retrieved_on}"]`).count(), 0);
  await page.locator('#publication-stats .more').click();
  await checkResults(papers);
  assert((await page.locator('.section-lead').textContent()).includes(snapshotLabel));
  const dates = await cards.evaluateAll(nodes => nodes.map(card => [
    card.querySelector('.title a').pathname.split('/').at(-2),
    card.querySelector('.pill.year').textContent,
    card.querySelector('.citation time')?.dateTime,
  ]));
  const publicationYears = new Map(papers.map(p => [p.id, String(p.year)]));
  for (const [id, year, observed] of dates) {
    const entry = byPaper.get(id);
    assert.equal(year, publicationYears.get(id), id);
    const retrieved = entry?.cited_by_count != null ? entry.retrieved_on : undefined;
    assert.equal(observed, retrieved === snapshot.retrieved_on ? undefined : retrieved, id);
  }
  const sorted = await cards.evaluateAll(nodes => nodes.map(card => Number(card.dataset.citations ?? -1)));
  assert.deepEqual(sorted, papers.map(p => byPaper.get(p.id)?.cited_by_count ?? -1).sort((a, b) => b - a));
  assert.equal(await cards.locator('.citation').count(), snapshot.entries.filter(e => e.cited_by_count != null).length);
  const orgLink = page.locator('.org a').first();
  if (await orgLink.count()) {
    const id = new URL(await orgLink.getAttribute('href'), base).searchParams.get('org');
    await orgLink.click();
    const hasOrg = test => papers.filter(p => byPaper.get(p.id)?.authorships.some(a => a.institutions.some(test)));
    await checkResults(hasOrg(value => value === id));
    await cards.locator('.title a').first().click();
    await page.locator('.detail-head a[href="#institutions"]').click();
    assert.equal(new URL(page.url()).hash, '#institutions');
    await page.locator(`.institutions li[data-org="${id}"] a.chip`).click();
    await checkResults(hasOrg(value => snapshot.institutions[value].type === snapshot.institutions[id].type));
  }

  await institutionActivity(page, go, checkResults);

  await go('lineage/');
  const current = page.locator('[data-stage-panel]:visible');
  const latest = Math.max(...papers.map(p => p.year));
  for (const rule of rules) {
    await page.locator(`[data-stage-link="${rule.id}"]`).click();
    assert.equal(await current.getAttribute('id'), rule.id);
    const expected = papers.filter(p =>
      (!rule.recentYears || p.year > latest - rule.recentYears) &&
      (rule.sections?.includes(p.section) || rule.tracks?.includes(p.impact?.track)
        || p.method_tags?.some(t => rule.methods.includes(t)) || p.direction_tags?.some(t => rule.directions?.includes(t))));
    assert.equal(Number(await page.locator('[aria-current=step] small').textContent()), expected.length);
    const picks = await current.locator('.pick a').evaluateAll(links => links.map(a => a.pathname.split('/').at(-2)));
    assert.equal(picks.length, Math.min(3, expected.length));
    for (const id of picks) assert(expected.some(p => p.id === id));
    if (!expected.length) continue;
    const tags = current.locator('.tags a');
    if (await tags.count()) {
      const tag = new URL(await tags.first().getAttribute('href'), base).searchParams.get('m');
      await tags.first().click();
      await checkResults(expected.filter(p => p.method_tags?.includes(tag)));
      assert.equal(await page.locator('#paper-filters').getAttribute('open'), null);
      await go('lineage/#' + rule.id);
      await page.locator('#explorer.ready').waitFor();
      assert.equal(await current.getAttribute('id'), rule.id);
    }
    await current.locator('[data-stage-all]').click();
    await checkResults(expected);
    await go('lineage/');
  }
}

async function interactions(page, prefix) {
  const go = route => page.goto(absolute(prefix + route));
  const search = page.locator('#site-search');
  const result = page.locator('#search-results a');
  const waitCount = n => page.waitForFunction(total =>
    document.querySelector('#search-count')?.textContent.startsWith(total + ' '), n);
  const total = paths.length / 2 - 1; // search pages deliberately exclude themselves
  await go('search/');
  assert.equal(await search.locator('input').count(), 1);
  await waitCount(total);
  await page.click('#load-more');
  await result.nth(12).waitFor();
  const year = papers.filter(p => p.year === dcrnn.year);
  await search.locator('[name=year]').selectOption(String(dcrnn.year));
  await waitCount(year.length);
  await search.locator('[name=venue]').selectOption(dcrnn.venue);
  await waitCount(year.filter(p => p.venue === dcrnn.venue).length);
  const match = result.filter({ hasText: 'DCRNN' });
  assert.equal(await match.getAttribute('href'), base.pathname + prefix + detail);
  assert.match(await page.locator('#search-results').innerText(), /METR-LA, PEMS-BAY/);
  await search.locator('[type=reset]').click();
  await waitCount(total);
  await search.locator('input').fill('DCRNN');
  await page.waitForFunction(() => location.search === '?q=DCRNN');
  await match.waitFor();
  await match.click();
  assert.equal(page.url(), absolute(prefix + detail));
  await page.locator('.contribution').waitFor();
  for (const kind of ['official', 'reimplementation']) {
    const link = dcrnn.code_links.find(c => c.kind === kind);
    assert.equal(await page.locator(`.link-list a[href="${link.url}"]`).count(), 1);
  }
  await page.locator('.datasets a[href$="datasets/#metr-la"]').click();
  await page.locator('#metr-la a[href$="benchmark/#metr-la"]').click();
  await page.locator('tr#metr-la a[href$="datasets/#metr-la"]').click();
  await page.locator(`#metr-la a[href$="${detail}"]`).click();
  await page.locator('.related a').first().click();
  assert(new URL(page.url()).pathname.startsWith(base.pathname + prefix + 'papers/'));

  await go('papers/');
  for (const q of ['DCRNN', 'AGCRN', 'ASTGCN', 'ST-ResNet', '图卷积', 'METR-LA', dcrnn.doi]) {
    await page.fill('#paper-search', q);
    await page.waitForFunction(term => new URLSearchParams(location.search).get('q') === term, q.toLowerCase());
    const cards = page.locator('.paper:not([hidden])');
    assert(await cards.count() > 0, `No library results for ${q}`);
    assert.equal(Number(await page.locator('[data-count]').textContent()), await cards.count());
    if (q === 'DCRNN' || q === dcrnn.doi) assert.match(await cards.first().innerText(), /DCRNN/);
  }
  const filters = 'papers/?' + new URLSearchParams({ y: String(dcrnn.year), v: dcrnn.venue });
  await go(filters);
  await page.locator(`[data-value="${dcrnn.year}"][aria-pressed=true]`).waitFor({ state: 'attached' });
  await page.click('[data-language-switch]');
  const other = prefix ? '' : 'zh/';
  assert.equal(page.url(), absolute(other + filters));
  await page.locator(`[data-value="${dcrnn.venue}"][aria-pressed=true]`).waitFor({ state: 'attached' });
  await go('');
  await page.fill('.hero input', 'DCRNN');
  await page.click('.hero button');
  await match.waitFor();
  assert.equal(page.url(), absolute(prefix + 'search/?q=DCRNN'));

  await go('trends/');
  const heat = page.locator('[data-chart="trend-hotspots"]');
  await heat.locator('canvas').first().waitFor();
  const spec = JSON.parse(await heat.getAttribute('data-chart-spec'));
  assert.equal(spec.yAxis.inverse, true);
  const { hotspots: source, wordcloud } = JSON.parse(read('dist/_data.json'));
  const years = [...new Set(papers.map(p => String(p.year)))].sort();
  const hint = id => page.locator(`figure:has([data-chart="${id}"]) .hint`).textContent();
  assert((await hint('trend-hotspots')).includes(`${years[0]}–${years.at(-1)}`));
  assert((await hint('trend-wordcloud')).includes(
    `${prefix ? '统计生成于' : 'Counts generated on'} ${wordcloud.generatedUtc.slice(0, 10)}`));
  assert.deepEqual(Object.keys(source.years), years);
  assert.deepEqual(spec.xAxis.data, years);
  assert.deepEqual(spec.series[0].data, years.flatMap((y, x) =>
    source.years[y].map(({ count, term }, rank) => [x, rank, count, term, y])));
  const sampleYear = years.find(y => source.years[y].length);
  if (!sampleYear) return;
  const terms = source.years[sampleYear];
  const rank = Math.floor(terms.length / 2);
  const { term, count } = terms[rank];
  assert.equal(spec.yAxis.data[rank], `#${rank + 1}`);
  const row = page.locator('[data-chart="trend-hotspots"] + details tbody tr').nth(years.indexOf(sampleYear));
  assert.equal(await row.locator('td').count(), source.topk + 1);
  assert.equal(await row.locator('td').nth(rank + 1).textContent(), `${term} (${count})`);
  await heat.scrollIntoViewIfNeeded();
  const box = await heat.boundingBox();
  const { left, right, top, bottom } = spec.grid;
  await heat.hover({ position: {
    x: left + (box.width - left - right) * (spec.xAxis.data.indexOf(sampleYear) + 0.5) / spec.xAxis.data.length,
    y: top + (box.height - top - bottom) * (rank + 0.5) / source.topk,
  } });
  await heat.getByText(`${sampleYear} · #${rank + 1} · ${term} · ${count}`).first().waitFor();
}

async function mobile(page, prefix) {
  for (const width of [320, 360, 390]) {
    await page.setViewportSize({ width, height: 800 });
    for (const route of ['', 'search/', 'papers/', detail, 'datasets/', 'benchmark/', 'landmarks/', 'trends/', 'lineage/', 'toolkits/']) {
      await page.goto(absolute(prefix + route));
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        `Overflow at ${width}px on ${prefix}${route}`);
    }
    await page.goto(absolute(prefix + 'lineage/'));
    await page.selectOption('#stage-menu', rules.at(-1).id);
    assert.equal(await page.locator('[data-stage-panel]:visible').getAttribute('id'), rules.at(-1).id);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.click('.mobile-menu summary');
    await page.click('.mobile-menu a[href$="/papers/"]');
    await page.click('#org-picker summary');
    await page.locator('#org-query').press('Escape');
    assert(await page.locator('#org-query').isHidden());
    await page.click('#org-picker summary');
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.locator('.org-results button').first().click();
    await page.locator('#org-activity').waitFor();
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert(await page.locator('.org-years span').evaluateAll(labels => labels.every(label =>
      getComputedStyle(label).visibility === 'visible' && label.clientHeight <= parseFloat(getComputedStyle(label).lineHeight) + 1)));
    await page.click('#org-clear');
    await page.click('#paper-filters summary');
    const last = page.locator('[data-facet=tag]').last();
    await last.click();
    await page.locator('[data-facet=tag][aria-pressed=true]').waitFor();
    const trigger = page.locator('[data-search-trigger]');
    assert((await trigger.boundingBox()).width >= 40);
    await trigger.click();
    assert.equal(page.url(), absolute(prefix + 'search/'));
  }
}

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined });
try {
  const page = await browser.newPage({ reducedMotion: 'reduce' });
  page.setDefaultTimeout(10000);
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', async route => {
    const url = new URL(route.request().url());
    if (url.origin !== base.origin) return route.abort();
    const file = path.join(dist, local(url), url.pathname.endsWith('/') ? 'index.html' : '');
    if (!existsSync(file)) {
      errors.push(`Missing request: ${url}`);
      return route.fulfill({ status: 404, body: '' });
    }
    await route.fulfill({ path: file });
  });
  await audit(page);
  for (const prefix of ['', 'zh/']) await interactions(page, prefix);
  for (const prefix of ['', 'zh/']) await checkInsights(page, prefix);
  for (const prefix of ['', 'zh/']) await research(page, prefix);
  for (const prefix of ['', 'zh/']) await mobile(page, prefix);
  assert.deepEqual(errors, []);
  console.log('Search, filters, institution activity, datasets, related papers, insights, heatmap and mobile navigation passed in both languages.');
} finally {
  await browser.close();
}
