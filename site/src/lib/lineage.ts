import english from '../../../research-lineage.md?raw';
import chinese from '../../../research-lineage.zh.md?raw';
import { papers, stages, type Paper } from './papers';
import type { Lang } from './i18n';

// Stable Markdown markers keep both translations paired with the same rules.
function readGuide(markdown: string) {
  const sections = markdown.split(/^## /m).slice(1).filter(s => /^\d+\. /.test(s));
  const guide = new Map<string, { title: string; points: string[] }>();
  for (const section of sections) {
    const [heading, ...body] = section.trim().split(/\r?\n/);
    const id = body.find(line => line.startsWith('<!-- stage:'))?.match(/^<!-- stage: ([a-z-]+) -->$/)?.[1];
    const points = body.filter(line => line.startsWith('- ')).map(line => line.slice(2));
    if (!id || guide.has(id) || !points.length) throw new Error(`Invalid lineage section: ${heading}`);
    guide.set(id, { title: heading.replace(/^\d+\. /, ''), points });
  }
  if ([...guide.keys()].join() !== stages.map(stage => stage.id).join()) {
    throw new Error('Align research-lineage*.md with data/lineage.json');
  }
  return guide;
}

const guides = { en: readGuide(english), zh: readGuide(chinese) };

export function stageTitle(id: string, lang: Lang) {
  return guides[lang].get(id)!.title;
}

function priority(p: Paper) {
  return p.impact?.tier === 'landmark' ? 2 : p.impact?.tier === 'notable' ? 1 : 0;
}

export function researchStages(lang: Lang) {
  return stages.map(stage => {
    const works = papers.filter(p => p.stages.includes(stage.id));
    const methods = [...new Set(works.flatMap(p => p.methodTags))].map(tag => ({
      tag, count: works.filter(p => p.methodTags.includes(tag)).length,
    })).sort((a, b) => Number(stage.methods.includes(b.tag)) - Number(stage.methods.includes(a.tag))
      || b.count - a.count || a.tag.localeCompare(b.tag));
    const focus = (p: Paper) => Number(!!stage.tracks?.length && p.impact?.track === stage.tracks[0]);
    const highlights = works.sort((a, b) => priority(b) - priority(a) || focus(b) - focus(a)
      || (b.citations ?? -1) - (a.citations ?? -1)).slice(0, 3);
    return { ...stage, ...guides[lang].get(stage.id)!, methods, highlights, count: works.length };
  });
}
