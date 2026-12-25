import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { App } from './App';
import { AppNav } from './components/layout/AppNav';
import { SubpageDeck } from './components/layout/SubpageDeck';
import type { SubpageDefinition } from './components/layout/SubpageDeck';
import { ACTIVE_MODULES } from './modules/registry';
import { formatLocationHash, parseLocationHash } from './state/hashRouting';
import { useLabStore } from './state/useLabStore';

describe('Uncertainty Quantification Lab SSR & routing', () => {
  it('renders Home Hub cleanly with published modules, in-progress note, and references', () => {
    const html = renderToStaticMarkup(<App forcedTab="home" />);
    expect(html).toContain('Uncertainty Quantification Lab');
    expect(html).toContain('Interactive Teaching Lab');
    expect(html).toContain('Future modules in progress');
    expect(html).toContain('Open Module 1');
    expect(html).toContain('Open Module 2');
    expect(html).not.toContain('Open Module 3');
    for (const mod of ACTIVE_MODULES) {
      expect(html).toContain(mod.title.replace(/&/g, '&amp;'));
      expect(html).toContain(`href="${formatLocationHash(mod.id, 0)}"`);
    }
  });

  it('renders every active module, right-edge rail, Guide modal, and subpage synchronously via SSR', () => {
    for (const mod of ACTIVE_MODULES) {
      for (const sec of mod.subpages) {
        useLabStore.getState().setModuleSubpage(mod.id, sec.index);
        const html = renderToStaticMarkup(
          <App forcedTab={mod.id} forcedSubpage={sec.index} forcedGuideOpen={sec.index === 1} />,
        );
        expect(html.length).toBeGreaterThan(500);
        expect(html).toContain('Uncertainty Quantification Lab');
        expect(html).toContain('Back to top');
        if (sec.badge) {
          expect(html).toContain(sec.badge);
        }
        if (sec.index === 1) {
          expect(html).toContain('Quick Guide');
          expect(html).toContain('Things to Try');
        }
      }
    }
  });

  it('renders Part group headers in AppNav section dropdown and compact rail styling for >8 subpages', () => {
    const navHtml = renderToStaticMarkup(
      <AppNav
        activeTab="module-2"
        activeSubpage={1}
        onSelectTab={() => {}}
        onSelectSubpage={() => {}}
        forcedSectionMenuOpen
      />,
    );
    expect(navHtml).toContain('Part 1 · Local Analytical UQ');
    expect(navHtml).toContain('Part 2 · Profile Likelihood');
    expect(navHtml).toContain('Part 3 · Bootstrapping &amp; Resampling');
    expect(navHtml).toContain('1A');
    expect(navHtml).toContain('1B');
    expect(navHtml).toContain('1C');
    expect(navHtml).toContain('2A');
    expect(navHtml).toContain('2B');
    expect(navHtml).toContain('3A');
    expect(navHtml).toContain('3B');

    const manySubpages: SubpageDefinition<number>[] = Array.from({ length: 10 }, (_, i) => ({
      index: i,
      id: `s-${i}`,
      label: i === 0 ? 'Overview' : `${i} · Sec ${i}`,
      badge: i === 0 ? 'i' : `${Math.ceil(i / 2)}A`,
      part: i === 0 ? undefined : `Part ${Math.ceil(i / 2)}`,
    }));
    const deckHtml = renderToStaticMarkup(
      <SubpageDeck subpages={manySubpages} activeSubpage={1} onSelect={() => {}}>
        <div>body</div>
      </SubpageDeck>,
    );
    expect(deckHtml).toContain('subpage-dots is-compact');
    expect(deckHtml).toContain('subpage-part-gap');
  });

  it('round-trips canonical hash routes cleanly and redirects unpublished slugs to home', () => {
    expect(parseLocationHash('')).toEqual({ tab: 'home', subpage: 0 });
    expect(parseLocationHash('#local-uq')).toEqual({ tab: 'home', subpage: 0 });
    expect(parseLocationHash('#profile-likelihood')).toEqual({ tab: 'home', subpage: 0 });
    expect(parseLocationHash('#parametric/fim-curvature')).toEqual({ tab: 'module-2', subpage: 1 });
    expect(parseLocationHash('#parametric/delta-method')).toEqual({ tab: 'module-2', subpage: 2 });
    expect(parseLocationHash('#parametric/laplace-approximation')).toEqual({ tab: 'module-2', subpage: 3 });
    expect(parseLocationHash('#parametric/parameter-profile')).toEqual({ tab: 'module-2', subpage: 4 });
    expect(parseLocationHash('#parametric/prediction-profile')).toEqual({ tab: 'module-2', subpage: 5 });
    expect(parseLocationHash('#parametric/bootstrap-ensembles')).toEqual({ tab: 'module-2', subpage: 6 });
    expect(parseLocationHash('#parametric/bootstrap-stress-testing')).toEqual({ tab: 'module-2', subpage: 7 });
    for (const mod of ACTIVE_MODULES) {
      for (const sec of mod.subpages) {
        const hash = formatLocationHash(mod.id, sec.index);
        expect(parseLocationHash(hash)).toEqual({ tab: mod.id, subpage: sec.index });
      }
    }
  });
});
