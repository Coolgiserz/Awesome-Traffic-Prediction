import type { Paper } from './papers';

type Field = 'authors' | 'methodTags' | 'keywords';

export function frequencies(papers: Paper[], field: Field) {
  return ranked(papers.map(paper => paper[field]));
}

/** Count a value at most once per paper, then break ties by label. */
export function ranked(rows: string[][]) {
  const counts = new Map<string, number>();
  for (const row of rows) {
    for (const item of new Set(row.filter(Boolean))) {
      counts.set(item, (counts.get(item) ?? 0) + 1);
    }
  }
  return [...counts].sort(([a, x], [b, y]) => y - x || a.localeCompare(b, 'en'));
}

/** Count each unordered pair once per work, independent of byline order. */
export function repeatedPairs(papers: Paper[], field: Exclude<Field, 'keywords'>) {
  const pairs = new Map<string, { left: string; right: string; count: number }>();
  for (const paper of papers) {
    const items = [...new Set(paper[field].filter(Boolean))].sort();
    for (const [i, left] of items.entries()) {
      for (const right of items.slice(i + 1)) {
        const key = JSON.stringify([left, right]);
        const pair = pairs.get(key) ?? { left, right, count: 0 };
        pair.count++;
        pairs.set(key, pair);
      }
    }
  }
  return [...pairs.values()].filter(pair => pair.count >= 2).sort((a, b) =>
    b.count - a.count || a.left.localeCompare(b.left, 'en') || a.right.localeCompare(b.right, 'en'));
}
