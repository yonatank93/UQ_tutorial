import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { App } from './App';
import { ACTIVE_MODULES } from './modules/registry';
import { formatLocationHash, parseLocationHash } from './state/hashRouting';
import { useLabStore } from './state/useLabStore';

describe('Uncertainty Quantification Lab SSR & routing', () => {
  it('renders Home Hub cleanly with published modules, in-progress note, and references', () => {
    const html = renderToStaticMarkup(<App forcedTab="home" />);
    expect(html).toContain('Uncertainty Quantification Lab');
    expect(html).toContain('Interactive Teaching Lab');
    expect(html).toContain('Future modules in progress');
    expect(html).not.toContain('Open Module 2');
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
        if (sec.index === 1) {
          expect(html).toContain('Quick Guide');
          expect(html).toContain('Things to Try');
        }
      }
    }
  });

  it('round-trips canonical hash routes cleanly and redirects unpublished slugs to home', () => {
    expect(parseLocationHash('')).toEqual({ tab: 'home', subpage: 0 });
    expect(parseLocationHash('#local-uq')).toEqual({ tab: 'home', subpage: 0 });
    for (const mod of ACTIVE_MODULES) {
      for (const sec of mod.subpages) {
        const hash = formatLocationHash(mod.id, sec.index);
        expect(parseLocationHash(hash)).toEqual({ tab: mod.id, subpage: sec.index });
      }
    }
  });
});
