import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { App } from './App';
import { AppNav } from './components/layout/AppNav';
import { ModelSelectorSidebar } from './components/common/ModelSelector';
import { SubpageDeck } from './components/layout/SubpageDeck';
import type { SubpageDefinition } from './components/layout/SubpageDeck';
import { applyStoredThemeValue } from './components/layout/ThemeToggle';
import { detectWebGLSupport } from './components/views/Manifold3DView';
import { getDefaultParameterBounds, reparameterizeModel } from './math';
import { linearModel, rationalModel, twoExponentialModel } from './models/catalog';
import { ModuleFoundations } from './modules/foundations/ModuleFoundations';
import { SubpageBootstrapEnsembles } from './modules/parametric/SubpageBootstrapEnsembles';
import { SubpageComparison } from './modules/parametric/SubpageComparison';
import { SubpageDeltaMethod } from './modules/parametric/SubpageDeltaMethod';
import { SubpageFimCurvature } from './modules/parametric/SubpageFimCurvature';
import { SubpageLaplaceApprox } from './modules/parametric/SubpageLaplaceApprox';
import { SubpageMcmcEnsemble } from './modules/parametric/SubpageMcmcEnsemble';
import { SubpageMcmcHmc } from './modules/parametric/SubpageMcmcHmc';
import { SubpageMcmcMh } from './modules/parametric/SubpageMcmcMh';
import { SubpageMcmcTempering } from './modules/parametric/SubpageMcmcTempering';
import { SubpageParamProfile } from './modules/parametric/SubpageParamProfile';
import { SubpagePredProfile } from './modules/parametric/SubpagePredProfile';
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
    expect(mhHtml).toContain('Drag to move Gaussian prior mean');
    expect(mhHtml).not.toContain('NaN');

    const ensHtml = renderToStaticMarkup(<SubpageMcmcEnsemble {...makeProps(rationalModel)} />);
    expect(ensHtml).toContain('4B · Affine-Invariant');
    expect(ensHtml).toContain('▶ Animate');
    expect(ensHtml).toContain('Drag to move Gaussian prior mean');
    expect(ensHtml).not.toContain('NaN');

    const hmcHtml = renderToStaticMarkup(<SubpageMcmcHmc {...makeProps(rationalModel)} />);
    expect(hmcHtml).toContain('4C · Hamiltonian Monte Carlo');
    expect(hmcHtml).toContain('▶ Animate');
    expect(hmcHtml).toContain('Drag to move Gaussian prior mean');
    expect(hmcHtml).not.toContain('NaN');

    const ptHtml = renderToStaticMarkup(<SubpageMcmcTempering {...makeProps(twoExponentialModel)} />);
    expect(ptHtml).toContain('4D · Parallel Tempering');
    expect(ptHtml).toContain('▶ Animate');
    expect(ptHtml).toContain('Drag to move Gaussian prior mean');
    expect(ptHtml).not.toContain('NaN');

    for (const [Comp, expectedLabel] of [
      [SubpageFimCurvature, 'Marginals'],
      [SubpageDeltaMethod, 'Marginals'],
      [SubpageLaplaceApprox, 'Marginals'],
      [SubpageParamProfile, 'Rel. Profile'],
      [SubpagePredProfile, 'Rel. Profile'],
      [SubpageBootstrapEnsembles, '▶ Draw'],
    ] as const) {
      const partHtml = renderToStaticMarkup(<Comp {...makeProps(rationalModel)} />);
      expect(partHtml).toContain(expectedLabel);
      expect(partHtml).toContain('m1-top-row is-m2');
      expect(partHtml).toContain('m1-bottom-row is-tall');
      expect(partHtml).toContain('viewBox="0 0 540 420"');
      expect(partHtml).not.toContain('NaN');
    }
    const bootHtml = renderToStaticMarkup(<SubpageBootstrapEnsembles {...makeProps(rationalModel)} />);
    expect(bootHtml).toContain('is-fixed-play');
    expect(bootHtml).toContain('Next b →');
    expect(bootHtml).toContain('+50');
    expect(bootHtml).toContain('+100');
    expect(bootHtml).toContain('↺ Reset');

    for (const mdl of [linearModel, rationalModel, twoExponentialModel]) {
      const cmpHtml = renderToStaticMarkup(<SubpageComparison {...makeProps(mdl)} />);
      expect(cmpHtml).toContain('5 · Head-to-Head Parametric UQ Comparison');
      expect(cmpHtml).toContain('m1-top-row is-m2');
      expect(cmpHtml).toContain('m1-bottom-row is-tall');
      expect(cmpHtml).toContain('FIM / Delta');
      expect(cmpHtml).toContain('Profile');
      expect(cmpHtml).toContain('Drag to move Gaussian prior mean');
      expect(cmpHtml).toContain('Marginals');
      expect(cmpHtml).toContain('peak = 1');
      expect(cmpHtml).toContain('stroke="#0f766e"');
      expect(cmpHtml).toContain('stroke="#db2777"');
      expect(cmpHtml).toContain('stroke="#7c3aed"');
      expect(cmpHtml).toContain('stroke="#d97706"');
      expect(cmpHtml).toContain('stroke="#2563eb"');
      expect(cmpHtml).not.toContain('NaN');
    }

    const lockedSidebarHtml = renderToStaticMarkup(
      <ModelSelectorSidebar
        model={reparameterizeModel(rationalModel, 'raw')}
        parameterization="raw"
        parameterBounds={getDefaultParameterBounds(rationalModel)}
        sigmaScale={1.0}
        disabled
        onSelectModel={noop}
        onSetParameterization={noop}
        onSetParameterBound={noop}
        onSetSigmaScale={noop}
      />,
    );
    expect(lockedSidebarHtml).toContain('sidebar-card is-locked');
    expect(lockedSidebarHtml).toContain('Locked');
  });

  it('keeps Module 1 Sections 1–4 aligned with shared top/bottom layout classes and 480×260 top-right SVGs', () => {
    for (const subpage of [1, 2, 3, 4] as const) {
      const html = renderToStaticMarkup(<ModuleFoundations forcedSubpage={subpage} />);
      expect(html).toContain('class="m1-top-row"');
      expect(html).toContain('class="viz-card-desc"');
      expect(html).toContain('viewBox="0 0 480 260"');
      expect(html).not.toContain('min-height:135px');
      expect(html).not.toContain('min-height:110px');
      if (subpage === 1) {
        expect(html).toContain('ws-grid-3 m1-bottom-row');
      } else {
        expect(html).toContain('ws-grid-2 m1-bottom-row');
      }
      expect(html).not.toContain('NaN');
    }
  });
});
