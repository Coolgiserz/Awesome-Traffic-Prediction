import { institutionType, localizeMethodTag, type Lang } from './i18n';
import { libraryPath } from './url';
import type { Profile } from './institutions';

const pageSize = 5;

function normalize(value: string) {
  return value.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase().trim();
}

export function setupInstitutionExplorer() {
  const lang: Lang = document.documentElement.lang.startsWith('zh') ? 'zh' : 'en';
  const zh = lang === 'zh';
  const picker = document.querySelector<HTMLElement>('#org-picker')!;
  const profiles: Profile[] = JSON.parse(picker.dataset.profiles!);
  const byId = new Map(profiles.map(org => [org.id, org]));
  const type = document.querySelector<HTMLSelectElement>('[data-field=type]')!;
  const org = picker.querySelector<HTMLInputElement>('[data-field=org]')!;
  const co = picker.querySelector<HTMLInputElement>('[data-field=co]')!;
  const details = picker.querySelector('details')!;
  const summary = picker.querySelector('summary')!;
  const choice = summary.querySelector('span')!;
  const prompt = choice.textContent!;
  const query = picker.querySelector<HTMLInputElement>('#org-query')!;
  const clear = picker.querySelector<HTMLButtonElement>('#org-clear')!;
  const results = picker.querySelector<HTMLElement>('.org-results')!;
  const prev = picker.querySelector<HTMLButtonElement>('[data-prev]')!;
  const next = picker.querySelector<HTMLButtonElement>('[data-next]')!;
  const panel = document.querySelector<HTMLElement>('#org-activity')!;
  const clearPartner = panel.querySelector<HTMLButtonElement>('[data-co-clear]')!;
  const count = (n: number) => zh ? `${n} 篇` : `${n} ${n === 1 ? 'paper' : 'papers'}`;

  function select(id: string) {
    org.value = id;
    co.value = '';
    details.open = false;
    org.dispatchEvent(new Event('change'));
    summary.focus({ preventScroll: true });
  }

  let offset = 0;
  function showPage(start: number) {
    const term = normalize(query.value);
    const words = term.split(/\s+/);
    const matches = profiles.filter(item => {
      if (type.value && item.type !== type.value) return false;
      const text = normalize(`${item.name} ${item.aliases} ${item.id}`);
      return words.every(word => text.includes(word));
    });
    if (term) {
      const exact = (item: Profile) => [item.name, item.id, ...item.aliases.split(' ')].some(s => normalize(s) === term);
      matches.sort((a, b) => Number(exact(b)) - Number(exact(a)));
    }
    offset = start;
    const items = matches.slice(start, start + pageSize);
    results.replaceChildren();
    for (const item of items) {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.id = item.id;
      button.setAttribute('aria-pressed', String(item.id === org.value));
      const name = document.createElement('span');
      name.textContent = item.name;
      const hint = document.createElement('small');
      hint.textContent = [institutionType(item.type, lang), item.aliases].filter(Boolean).join(' · ');
      name.append(hint);
      const quantity = document.createElement('b');
      quantity.textContent = count(item.count);
      button.append(name, quantity);
      button.onclick = () => select(item.id);
      results.append(button);
    }
    results.scrollTop = 0;
    prev.disabled = start === 0;
    next.disabled = start + pageSize >= matches.length;
    picker.querySelector('[role=status]')!.textContent = items.length
      ? `${start + 1}–${start + items.length} / ${matches.length}`
      : (zh ? '无匹配机构' : 'No matches');
  }

  query.oninput = () => showPage(0);
  prev.onclick = () => showPage(offset - pageSize);
  next.onclick = () => showPage(offset + pageSize);
  clear.onclick = () => select('');
  clearPartner.onclick = () => select(org.value);
  details.ontoggle = () => {
    if (!details.open) return;
    query.value = '';
    showPage(0);
    query.focus({ preventScroll: true });
  };
  details.addEventListener('keydown', event => {
    if (!details.open || event.isComposing) return;
    const buttons = Array.from(results.querySelectorAll('button'));
    const index = buttons.indexOf(event.target as HTMLButtonElement);
    if (event.key === 'Escape') {
      event.preventDefault();
      details.open = false;
      summary.focus();
    } else if (event.target === query && event.key === 'Enter') {
      event.preventDefault();
      buttons[0]?.click();
    } else if (event.target === query || index >= 0) {
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        const pos = index + (event.key === 'ArrowDown' ? 1 : -1);
        (pos < 0 ? query : buttons[pos])?.focus();
      }
    }
  });
  document.addEventListener('pointerdown', event => {
    if (!picker.contains(event.target as Node)) details.open = false;
  });
  picker.addEventListener('focusout', event => {
    if (event.relatedTarget && !picker.contains(event.relatedTarget as Node)) details.open = false;
  });
  if (location.hash === '#org-picker') details.open = true;

  function activity(item: Profile) {
    const url = libraryPath(lang, 'org', item.id);
    const overview = panel.querySelector<HTMLAnchorElement>('[data-overview]')!;
    overview.href = `${url}#paper-count`;
    overview.textContent = zh ? `全部 ${item.count} 篇 →` : `All ${count(item.count)} →`;
    panel.querySelector('h2')!.textContent = item.name;
    panel.querySelector('[data-local-name]')!.textContent = zh && item.aliases ? ` · ${item.aliases.split(' ')[0]}` : '';

    const history = panel.querySelector<HTMLElement>('.org-years')!;
    const single = panel.querySelector<HTMLAnchorElement>('.org-single')!;
    panel.querySelector<HTMLElement>('[data-yearly]')!.hidden = history.hidden = !!item.single;
    panel.querySelector<HTMLElement>('[data-only]')!.hidden = single.hidden = !item.single;
    if (item.single) {
      const paper = document.querySelector<HTMLAnchorElement>(`.paper .title a[href$="/${item.single}/"]`)!;
      single.href = paper.href;
      single.textContent = `${paper.closest('article')!.dataset.year} · ${paper.textContent}`;
    } else {
      const max = Math.max(...item.yearly);
      history.querySelectorAll('a').forEach((bar, index) => {
        const n = item.yearly[index];
        const year = bar.dataset.year!;
        if (n) bar.href = `${url}&y=${year}#paper-count`;
        else bar.removeAttribute('href');
        bar.title = `${year} · ${count(n)}`;
        bar.setAttribute('aria-label', bar.title);
        bar.querySelector('b')!.textContent = n ? String(n) : '';
        bar.querySelector('i')!.style.height = n ? `${52 * n / max}px` : '2px';
      });
    }
    const methods = panel.querySelector('[data-methods]')!;
    methods.replaceChildren();
    for (const [tag, n] of item.methods) {
      const link = document.createElement('a');
      link.href = `${url}&m=${encodeURIComponent(tag)}#paper-count`;
      link.textContent = `${localizeMethodTag(tag, lang)} · ${n}`;
      methods.append(link);
    }
    if (!item.methods.length) methods.textContent = zh ? '未标注' : 'No tags recorded';
    panel.querySelector('[data-authors]')!.textContent = item.authors
      .map(([name, n]) => n > 1 ? `${name} (${n})` : name).join(' · ');
    const [partners, rest] = panel.querySelectorAll('[data-partners]');
    const more = panel.querySelector<HTMLDetailsElement>('[data-more-partners]')!;
    partners.replaceChildren();
    rest.replaceChildren();
    more.open = false;
    more.hidden = item.partners.length <= 4;
    if (!more.hidden) {
      const n = item.partners.length - 4;
      more.querySelector('summary')!.textContent = zh ? `其余 ${n} 家机构` : `Other institutions (${n})`;
    }
    for (const [index, [id, n]] of item.partners.entries()) {
      const link = document.createElement('a');
      link.href = `${url}&co=${id}#paper-count`;
      link.textContent = byId.get(id)!.name;
      const joint = document.createElement('b');
      joint.textContent = String(n);
      link.append(joint);
      (index < 4 ? partners : rest).append(link);
    }
    if (!item.partners.length) partners.textContent = zh ? '暂无共同署名记录' : 'No shared affiliations recorded';
  }

  // Called on URL restoration, reset and changes to either institution field.
  return function syncInstitutions() {
    const item = byId.get(org.value);
    if (!item || (type.value && item.type !== type.value)) {
      org.value = co.value = '';
      choice.textContent = prompt;
      summary.setAttribute('aria-label', prompt);
      clear.hidden = panel.hidden = true;
      return;
    }
    choice.textContent = item.name;
    summary.setAttribute('aria-label', `${prompt} · ${item.name}`);
    clear.hidden = panel.hidden = false;
    if (!item.partners.some(([id]) => id === co.value)) co.value = '';
    clearPartner.hidden = !co.value;
    if (co.value) clearPartner.textContent = `${zh ? '共同署名' : 'With'} · ${byId.get(co.value)!.name} ×`;
    activity(item);
  };
}
