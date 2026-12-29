import { papers, stats, type Institution, type Paper } from './papers';
import { frequencies, ranked } from './insights';
import { institutionAliases } from './institution-aliases';

// Keep gaps on the time axis even if a year has no catalog entries.
export const calendar = Array.from({ length: stats.maxYear - stats.minYear + 1 }, (_, i) => stats.minYear + i);

function profiles() {
  const groups = new Map<string, { org: Institution; works: Paper[]; bylines: string[][] }>();
  for (const paper of papers) {
    // prepare-data groups the authorships on each work by institution ID.
    for (const org of paper.institutions) {
      if (!groups.has(org.id)) groups.set(org.id, { org, works: [], bylines: [] });
      const group = groups.get(org.id)!;
      group.works.push(paper);
      group.bylines.push(org.authors);
    }
  }
  return [...groups.values()].map(({ org: { id, name, type }, works, bylines }) => ({
    id, name, type, aliases: institutionAliases[id] ?? '',
    count: works.length,
    yearly: calendar.map(year => works.filter(p => p.year === year).length),
    methods: frequencies(works, 'methodTags').slice(0, 4),
    authors: ranked(bylines).slice(0, 4),
    partners: ranked(works.map(p => p.institutions.map(o => o.id).filter(other => other !== id))),
    single: works.length === 1 ? works[0].id : null,
  })).sort((a, b) => b.count - a.count || a.name.localeCompare(b.name, 'en'));
}

export const institutions = profiles();
export type Profile = typeof institutions[number];
export const institutionTypes = [...new Set(institutions.map(org => org.type))].sort();
