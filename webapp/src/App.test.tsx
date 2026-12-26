import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { App } from './App';
import { AppNav } from './components/layout/AppNav';
import { SubpageDeck } from './components/layout/SubpageDeck';
import type { SubpageDefinition } from './components/layout/SubpageDeck';
import { applyStoredThemeValue } from './components/layout/ThemeToggle';
import { detectWebGLSupport } from './components/views/Manifold3DView';
import { getDefaultParameterBounds, reparameterizeModel } from './math';
import { linearModel, rationalModel, twoExponentialModel } from './models/catalog';
import { SubpageComparison } from './modules/parametric/SubpageComparison';
import { SubpageMcmcEnsemble } from './modules/parametric/SubpageMcmcEnsemble';
import { SubpageMcmcHmc } from './modules/parametric/SubpageMcmcHmc';
import { SubpageMcmcMh } from './modules/parametric/SubpageMcmcMh';
import { SubpageMcmcTempering } from './modules/parametric/SubpageMcmcTempering';
import { ACTIVE_MODULES } from './modules/registry';
import { formatLocationHash, parseLocationHash } from './state/hashRouting';
import { useLabStore } from './state/useLabStore';

describe('Uncertainty Quantification Lab SSR & routing', () => {
  it('renders Home Hub cleanly with published modules, cross-links, accurate in-progress note, and references', () => {
    const html = renderToStaticMarkup(<App forcedTab="home" />);
    expect(html).toContain('Uncertainty Quantification Lab');
    expect(html).toContain('Interactive Teaching Lab');
    expect(html).toContain('https://yonatank93.github.io/model-manifold-lab/');
    expect(html).toContain('https://github.com/yonatank93/UQ_tutorial');
    expect(html).toContain('Future modules in progress');
    expect(html).toContain('Gaussian Processes');
    expect(html).not.toContain('covering parametric, resampling, Bayesian');
    expect(html).toContain('Open Module 1');
    expect(html).toContain('Open Module 2');
    expect(html).not.toContain('Open Module 3');
    for (const mod of ACTIVE_MODULES) {
      expect(html).toContain(mod.title.replace(/&/g, '&amp;'));
      expect(html).toContain(`href="${formatLocationHash(mod.id, 0)}"`);
    }
  });

  it('handles Node/SSR theme-sync and WebGL-detection helpers safely', () => {
    expect(detectWebGLSupport()).toBe(false);
    expect(applyStoredThemeValue('dark')).toBe('light');
    expect(applyStoredThemeValue(null)).toBe('light');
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
    expect(navHtml).toContain('Part 4 · Bayesian Sampling');
    expect(navHtml).toContain('Part 5 · Synthesis &amp; Comparison');
    expect(navHtml).toContain('1A');
    expect(navHtml).toContain('1B');
    expect(navHtml).toContain('1C');
    expect(navHtml).toContain('2A');
    expect(navHtml).toContain('2B');
    expect(navHtml).toContain('3A');
    expect(navHtml).toContain('3B');
    expect(navHtml).toContain('4A');
    expect(navHtml).toContain('4B');
    expect(navHtml).toContain('4C');
    expect(navHtml).toContain('4D');

    const groupedSubpages: SubpageDefinition<number>[] = [
      { index: 0, id: 's-0', label: 'Overview', badge: 'i' },
      { index: 1, id: 's-1', label: '1A · Alpha', badge: '1A', part: 'Part 1 · First' },
      { index: 2, id: 's-2', label: '1B · Beta', badge: '1B', part: 'Part 1 · First' },
      { index: 3, id: 's-3', label: '2A · Gamma', badge: '2A', part: 'Part 2 · Second' },
      { index: 4, id: 's-4', label: '2B · Delta', badge: '2B', part: 'Part 2 · Second' },
    ];
    const groupedDeckHtml = renderToStaticMarkup(
      <SubpageDeck subpages={groupedSubpages} activeSubpage={2} onSelect={() => {}}>
        <div>body</div>
      </SubpageDeck>,
    );
    expect(groupedDeckHtml).not.toContain('subpage-dots is-compact');
    expect(groupedDeckHtml).toContain('subpage-part-flyout');
    expect(groupedDeckHtml).toContain('Part 1 · First');
    expect(groupedDeckHtml).toContain('>1B<');
    expect(groupedDeckHtml).toContain('>2<');

    const flatManySubpages: SubpageDefinition<number>[] = Array.from({ length: 10 }, (_, i) => ({
      index: i,
      id: `f-${i}`,
      label: i === 0 ? 'Overview' : `${i} · Sec ${i}`,
      badge: i === 0 ? 'i' : String(i),
    }));
    const flatDeckHtml = renderToStaticMarkup(
      <SubpageDeck subpages={flatManySubpages} activeSubpage={1} onSelect={() => {}}>
        <div>body</div>
      </SubpageDeck>,
    );
    expect(flatDeckHtml).toContain('subpage-dots is-compact');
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
    expect(parseLocationHash('#parametric/mcmc-mh')).toEqual({ tab: 'module-2', subpage: 8 });
    expect(parseLocationHash('#parametric/mcmc-ensemble')).toEqual({ tab: 'module-2', subpage: 9 });
    expect(parseLocationHash('#parametric/mcmc-hmc')).toEqual({ tab: 'module-2', subpage: 10 });
    expect(parseLocationHash('#parametric/mcmc-tempering')).toEqual({ tab: 'module-2', subpage: 11 });
    expect(parseLocationHash('#parametric/comparison')).toEqual({ tab: 'module-2', subpage: 12 });
    for (const mod of ACTIVE_MODULES) {
      for (const sec of mod.subpages) {
        const hash = formatLocationHash(mod.id, sec.index);
        expect(parseLocationHash(hash)).toEqual({ tab: mod.id, subpage: sec.index });
      }
    }
  });

  it('renders Part 4 Bayesian Sampling subpages (4A–4D) directly via SSR without NaN SVG paths', () => {
    const noop = () => {};
    const makeProps = (base: typeof rationalModel) => {
      const mdl = reparameterizeModel(base, 'raw');
      return {
        baseModel: base,
        model: mdl,
        paramMode: 'raw' as const,
        bounds: getDefaultParameterBounds(mdl),
        sigmaScale: 1.0,
        confidence: 0.95,
        onSelectModel: noop,
        onSetParameterization: noop,
        onSetParameterBound: noop,
        onResetParameterBounds: noop,
        onSetSigmaScale: noop,
        onSetConfidence: noop,
        onResetAll: noop,
      };
    };

    const mhHtml = renderToStaticMarkup(<SubpageMcmcMh {...makeProps(rationalModel)} />);
    expect(mhHtml).toContain('4A · Metropolis');
    expect(mhHtml).toContain('▶ Animate');
    expect(mhHtml).not.toContain('NaN');

    const ensHtml = renderToStaticMarkup(<SubpageMcmcEnsemble {...makeProps(rationalModel)} />);
    expect(ensHtml).toContain('4B · Affine-Invariant');
    expect(ensHtml).toContain('▶ Animate');
    expect(ensHtml).not.toContain('NaN');

    const hmcHtml = renderToStaticMarkup(<SubpageMcmcHmc {...makeProps(rationalModel)} />);
    expect(hmcHtml).toContain('4C · Hamiltonian Monte Carlo');
    expect(hmcHtml).toContain('▶ Animate');
    expect(hmcHtml).not.toContain('NaN');

    const ptHtml = renderToStaticMarkup(<SubpageMcmcTempering {...makeProps(twoExponentialModel)} />);
    expect(ptHtml).toContain('4D · Parallel Tempering');
    expect(ptHtml).toContain('▶ Animate');
    expect(ptHtml).not.toContain('NaN');

    for (const mdl of [linearModel, rationalModel, twoExponentialModel]) {
      const cmpHtml = renderToStaticMarkup(<SubpageComparison {...makeProps(mdl)} />);
      expect(cmpHtml).toContain('5 · Head-to-Head Parametric UQ Comparison');
      expect(cmpHtml).toContain('FIM / Delta');
      expect(cmpHtml).toContain('Profile');
      expect(cmpHtml).toContain('stroke="#0f766e"');
      expect(cmpHtml).not.toContain('NaN');
    }
  });
});
