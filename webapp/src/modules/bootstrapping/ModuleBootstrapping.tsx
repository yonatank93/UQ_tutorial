import { useMemo, useState } from 'react';
import { ExplorableModelsSection } from '../../components/common/ExplorableModelsSection';
import { MathFormula } from '../../components/common/MathFormula';
import { SubpageDeck } from '../../components/layout/SubpageDeck';
import type { SubpageDefinition } from '../../components/layout/SubpageDeck';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  computeFimAnalysis,
  computeFimEllipse,
  extractContours,
  fimDeltaCostThreshold,
  findBestFit,
  makeBenchmarkDataset,
  runBootstrap,
  sampleCostGrid,
} from '../../math';
import type { BenchmarkScenario, BootstrapKind } from '../../math';
import { rationalModel } from '../../models/catalog';
import { useLabStore } from '../../state/useLabStore';

export const MODULE_FOUR_SUBPAGES: readonly SubpageDefinition<number>[] = [
  { index: 0, id: 'm4-overview', label: 'Overview' },
  { index: 1, id: 'm4-ensembles', label: '1 · Bootstrap Ensembles' },
  { index: 2, id: 'm4-stress', label: '2 · Stress-Testing Assumptions' },
];

const BOUNDS = [
  [0, 4],
  [0, 4],
] as const;

export function ModuleBootstrapping() {
  const activeSubpage = useLabStore((s) => s.subpages['module-4']);
  const setModuleSubpage = useLabStore((s) => s.setModuleSubpage);

  const [kind, setKind] = useState<BootstrapKind>('pairs');
  const [nBoot, setNBoot] = useState(70);
  const [scenario, setScenario] = useState<BenchmarkScenario>('misspecified');
  const [seed, setSeed] = useState(17);

  const ensembleData = useMemo(() => {
    const ds = makeBenchmarkDataset('well-specified', 26, 20, 40, 0.055, seed);
    const opt = findBestFit(rationalModel, ds.tTrain, ds.yTrain, ds.sigmaTrain, BOUNDS);
    const zoomBounds = [
      [Math.max(0, opt.theta[0] - 0.9), Math.min(4, opt.theta[0] + 0.9)],
      [Math.max(0, opt.theta[1] - 0.7), Math.min(4, opt.theta[1] + 0.7)],
    ] as const;
    const grid = sampleCostGrid(rationalModel, zoomBounds, ds.tTrain, ds.yTrain, ds.sigmaTrain, 58);
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));
    const fim = computeFimAnalysis(rationalModel, opt.theta, ds.tTrain, ds.sigmaTrain);
    const fimEll = computeFimEllipse(opt.theta, fim.fim, fimDeltaCostThreshold(0.95, 2), 90);
    const boot = runBootstrap(
      rationalModel,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      BOUNDS,
      kind,
      nBoot,
      ds.tGrid,
      seed + 100,
    );
    return { ds, opt, zoomBounds, grid, contours, fim, fimEll, boot };
  }, [kind, nBoot, seed]);

  const stressData = useMemo(() => {
    const ds = makeBenchmarkDataset(scenario, 30, 20, 40, 0.035, 42);
    const opt = findBestFit(rationalModel, ds.tTrain, ds.yTrain, ds.sigmaTrain, BOUNDS);
    const fim = computeFimAnalysis(rationalModel, opt.theta, ds.tTrain, ds.sigmaTrain);
    const paramBoot = runBootstrap(
      rationalModel,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      BOUNDS,
      'parametric',
      65,
      ds.tGrid,
      10,
    );
    const residBoot = runBootstrap(
      rationalModel,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      BOUNDS,
      'residual',
      65,
      ds.tGrid,
      11,
    );
    const pairsBoot = runBootstrap(
      rationalModel,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      BOUNDS,
      'pairs',
      65,
      ds.tGrid,
      12,
    );
    return { ds, opt, fim, paramBoot, residBoot, pairsBoot };
  }, [scenario]);

  return (
    <SubpageDeck
      subpages={MODULE_FOUR_SUBPAGES}
      activeSubpage={activeSubpage}
      onSelect={(idx) => setModuleSubpage('module-4', idx)}
    >
      {activeSubpage === 0 ? (
        <section className="subpage-frame overview-frame">
          <div className="overview-hero">
            <p className="eyebrow">Module 4 · Resampling UQ</p>
            <h1>Bootstrapping &amp; Nonparametric Ensembles</h1>
            <p className="lead-text">
              Approximate the sampling distribution of <MathFormula tex="\hat\theta" /> and{' '}
              <MathFormula tex="f(\hat\theta; t)" /> by repeatedly resampling data and refitting—requiring
              no local quadratic approximation and no Bayesian prior.
            </p>
            <div className="cards-grid-3">
              <article className="info-card">
                <h3>Parametric Bootstrap</h3>
                <div className="eq-pill">
                  <MathFormula tex="y^{(b)} = f(\hat\theta; t) + \epsilon^{(b)},\;\epsilon^{(b)} \sim \mathcal{N}(0, \Sigma)" />
                </div>
                <p>Captures nonlinear parameter curvature, but still trusts both the model form and nominal Gaussian noise σ.</p>
              </article>
              <article className="info-card">
                <h3>Residual Bootstrap</h3>
                <div className="eq-pill">
                  <MathFormula tex="y^{(b)} = f(\hat\theta; t) + e^*_{\text{resampled}}" />
                </div>
                <p>Resamples DoF-scaled empirical residuals—relaxing Gaussianity while keeping design points fixed.</p>
              </article>
              <article className="info-card">
                <h3>Pairs (Case) Bootstrap</h3>
                <div className="eq-pill">
                  <MathFormula tex="\{(t_m^{(b)}, y_m^{(b)})\}_{m=1}^M \overset{\text{w/ repl.}}{\sim} \mathcal{D}" />
                </div>
                <p>Resamples whole data tuples; remains robust under heteroscedasticity, outliers, and model misspecification.</p>
              </article>
            </div>
            <ExplorableModelsSection description="Benchmark Parametric, Residual, and Pairs Bootstrap ensembles on nonlinear curved valleys and misspecified regression datasets." />
            <div className="overview-cta-row">
              <button type="button" className="primary-btn" onClick={() => setModuleSubpage('module-4', 1)}>
                Explore Bootstrap Ensembles →
              </button>
              <button type="button" className="secondary-btn" onClick={() => setModuleSubpage('module-4', 2)}>
                Stress-Test Assumptions
              </button>
            </div>
          </div>
        </section>
      ) : activeSubpage === 1 ? (
        <section className="subpage-frame">
          <div className="interactive-shell">
            <div className="interactive-main">
              <div className="ws-header">
                <div>
                  <h2>1 · Bootstrap Parameter Cloud &amp; Prediction Band</h2>
                  <p className="ws-subtitle">
                    Compare <MathFormula tex="B" /> bootstrap refits directly against the local 95% FIM ellipse on the Rational model.
                  </p>
                </div>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">Variant</span>
                  <span className="metric-value">{kind}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Bootstrap θ std</span>
                  <span className="metric-value">
                    ({ensembleData.boot.paramStd[0].toFixed(3)}, {ensembleData.boot.paramStd[1].toFixed(3)})
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">FIM std</span>
                  <span className="metric-value">
                    ({ensembleData.fim.marginalStd[0].toFixed(3)}, {ensembleData.fim.marginalStd[1].toFixed(3)})
                  </span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">95% CI θ₁</span>
                  <span className="metric-value">
                    [{ensembleData.boot.paramCiLower[0].toFixed(2)}, {ensembleData.boot.paramCiUpper[0].toFixed(2)}]
                  </span>
                </div>
              </div>

              <div className="ws-grid-2">
                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">Parameter Space: Bootstrap Ensemble vs. FIM Ellipse</span>
                  </div>
                  <div className="viz-plot-host">
                    <CostLandscapePlot
                      costGrid={ensembleData.grid}
                      contours={ensembleData.contours}
                      bounds={ensembleData.zoomBounds}
                      optimum={ensembleData.opt.theta}
                      scatterLayers={[
                        { points: ensembleData.boot.samples, color: '#0284c7', radius: 3.0, opacity: 0.65 },
                      ]}
                      polylines={
                        ensembleData.fimEll.length > 0
                          ? [{ points: ensembleData.fimEll, color: '#db2777', width: 2.0, dashed: true }]
                          : []
                      }
                    />
                  </div>
                  <div className="viz-legend">
                    <span className="viz-legend-item"><span className="swatch-dot" style={{ background: '#0284c7' }} />Bootstrap θ̂⁽ᵇ⁾</span>
                    <span className="viz-legend-item"><span className="swatch-line is-dashed" style={{ borderColor: '#db2777' }} />95% FIM ellipse</span>
                  </div>
                </figure>

                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">Propagated Bootstrap Prediction Curves &amp; 95% Band</span>
                  </div>
                  <div className="viz-plot-host">
                    <PredictionBandPlot
                      xDomain={[0, 3.2]}
                      bands={[
                        {
                          t: ensembleData.boot.tEval,
                          lower: ensembleData.boot.predCiLower,
                          upper: ensembleData.boot.predCiUpper,
                          color: '#0284c7',
                          opacity: 0.24,
                        },
                      ]}
                      curves={[
                        ...ensembleData.boot.sampleCurves.map((y) => ({
                          t: ensembleData.boot.tEval,
                          y,
                          color: '#0284c7',
                          width: 0.85,
                          opacity: 0.28,
                        })),
                        { t: ensembleData.ds.tGrid, y: ensembleData.ds.yTrueGrid, color: '#172b4d', width: 1.5, dashed: true },
                        { t: ensembleData.boot.tEval, y: ensembleData.boot.predMean, color: '#0f766e', width: 2.2 },
                      ]}
                      points={[{ t: ensembleData.ds.tTrain, y: ensembleData.ds.yTrain, color: '#c2410c', radius: 3.3 }]}
                    />
                  </div>
                  <div className="viz-legend">
                    <span className="viz-legend-item"><span className="swatch-band" style={{ background: '#0284c7' }} />95% Bootstrap band</span>
                    <span className="viz-legend-item"><span className="swatch-line is-dashed" style={{ borderColor: '#172b4d' }} />True curve</span>
                  </div>
                </figure>
              </div>
            </div>

            <aside className="interactive-sidebar">
              <div className="sidebar-card">
                <div className="sidebar-card-title">
                  <span>Bootstrap Settings</span>
                  <button type="button" className="chip-btn" onClick={() => setSeed((s) => s + 1)}>
                    New Seed
                  </button>
                </div>
                <div className="chip-group">
                  {(['parametric', 'residual', 'pairs'] as const).map((k) => (
                    <button
                      key={k}
                      type="button"
                      className={kind === k ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => setKind(k)}
                    >
                      {k[0]!.toUpperCase() + k.slice(1)}
                    </button>
                  ))}
                </div>
                <label className="slider-row">
                  <span>Replicates B</span>
                  <input
                    type="range"
                    min={20}
                    max={140}
                    step={10}
                    value={nBoot}
                    onChange={(e) => setNBoot(Number(e.target.value))}
                  />
                  <span className="slider-val">{nBoot}</span>
                </label>
                <div className="note-banner">
                  On well-specified Gaussian data, all three bootstrap methods agree closely with each
                  other and track the nonlinear valley curvature.
                </div>
              </div>
            </aside>
          </div>
        </section>
      ) : (
        <section className="subpage-frame">
          <div className="interactive-shell">
            <div className="interactive-main">
              <div className="ws-header">
                <div>
                  <h2>2 · Stress-Testing Assumptions: Parametric vs. Residual vs. Pairs</h2>
                  <p className="ws-subtitle">{stressData.ds.description}</p>
                </div>
              </div>

              <div className="ws-grid-2">
                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">Parametric Bootstrap (Trusts Nominal σ &amp; Model)</span>
                  </div>
                  <div className="viz-plot-host">
                    <PredictionBandPlot
                      xDomain={[0, 3.2]}
                      bands={[
                        {
                          t: stressData.paramBoot.tEval,
                          lower: stressData.paramBoot.predCiLower,
                          upper: stressData.paramBoot.predCiUpper,
                          color: '#db2777',
                          opacity: 0.32,
                        },
                      ]}
                      curves={[
                        { t: stressData.ds.tGrid, y: stressData.ds.yTrueGrid, color: '#172b4d', width: 1.5, dashed: true },
                        { t: stressData.paramBoot.tEval, y: stressData.paramBoot.predMean, color: '#0f766e', width: 2.1 },
                      ]}
                      points={[{ t: stressData.ds.tTrain, y: stressData.ds.yTrain, sigma: stressData.ds.sigmaTrain, color: '#c2410c', radius: 3.1 }]}
                    />
                  </div>
                </figure>

                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">Pairs Bootstrap (Adapts to Empirical Scatter)</span>
                  </div>
                  <div className="viz-plot-host">
                    <PredictionBandPlot
                      xDomain={[0, 3.2]}
                      bands={[
                        {
                          t: stressData.pairsBoot.tEval,
                          lower: stressData.pairsBoot.predCiLower,
                          upper: stressData.pairsBoot.predCiUpper,
                          color: '#0284c7',
                          opacity: 0.32,
                        },
                      ]}
                      curves={[
                        { t: stressData.ds.tGrid, y: stressData.ds.yTrueGrid, color: '#172b4d', width: 1.5, dashed: true },
                        { t: stressData.pairsBoot.tEval, y: stressData.pairsBoot.predMean, color: '#0f766e', width: 2.1 },
                      ]}
                      points={[{ t: stressData.ds.tTrain, y: stressData.ds.yTrain, sigma: stressData.ds.sigmaTrain, color: '#c2410c', radius: 3.1 }]}
                    />
                  </div>
                </figure>
              </div>

              <div className="sidebar-card">
                <table className="score-table">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th>std(θ₁)</th>
                      <th>std(θ₂)</th>
                      <th>95% CI θ₁</th>
                      <th>Avg Epistemic Band Width</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      { name: 'FIM (local)', sd: stressData.fim.marginalStd, ci: [stressData.opt.theta[0] - 1.96 * stressData.fim.marginalStd[0], stressData.opt.theta[0] + 1.96 * stressData.fim.marginalStd[0]] as const, w: '—' },
                      { name: 'Parametric Bootstrap', sd: stressData.paramBoot.paramStd, ci: [stressData.paramBoot.paramCiLower[0], stressData.paramBoot.paramCiUpper[0]] as const, w: (stressData.paramBoot.predCiUpper.reduce((a, u, i) => a + (u - stressData.paramBoot.predCiLower[i]!), 0) / stressData.paramBoot.tEval.length).toFixed(4) },
                      { name: 'Residual Bootstrap', sd: stressData.residBoot.paramStd, ci: [stressData.residBoot.paramCiLower[0], stressData.residBoot.paramCiUpper[0]] as const, w: (stressData.residBoot.predCiUpper.reduce((a, u, i) => a + (u - stressData.residBoot.predCiLower[i]!), 0) / stressData.residBoot.tEval.length).toFixed(4) },
                      { name: 'Pairs Bootstrap', sd: stressData.pairsBoot.paramStd, ci: [stressData.pairsBoot.paramCiLower[0], stressData.pairsBoot.paramCiUpper[0]] as const, w: (stressData.pairsBoot.predCiUpper.reduce((a, u, i) => a + (u - stressData.pairsBoot.predCiLower[i]!), 0) / stressData.pairsBoot.tEval.length).toFixed(4) },
                    ].map((row) => (
                      <tr key={row.name}>
                        <td>{row.name}</td>
                        <td>{row.sd[0].toFixed(4)}</td>
                        <td>{row.sd[1].toFixed(4)}</td>
                        <td>[{row.ci[0].toFixed(2)}, {row.ci[1].toFixed(2)}]</td>
                        <td>{row.w}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <aside className="interactive-sidebar">
              <div className="sidebar-card">
                <div className="sidebar-card-title"><span>Stress-Test Regime</span></div>
                <div className="chip-group">
                  {(['well-specified', 'misspecified', 'heteroscedastic', 'heavy-tailed'] as const).map(
                    (sc) => (
                      <button
                        key={sc}
                        type="button"
                        className={scenario === sc ? 'chip-btn is-accent' : 'chip-btn'}
                        onClick={() => setScenario(sc)}
                      >
                        {sc === 'well-specified'
                          ? 'Well-Specified'
                          : sc === 'misspecified'
                            ? 'Inadequacy'
                            : sc === 'heteroscedastic'
                              ? 'Heteroscedastic'
                              : 'Heavy-Tailed'}
                      </button>
                    ),
                  )}
                </div>
                <div className="note-banner">
                  Watch how <strong>Pairs Bootstrap</strong> automatically detects larger parameter
                  uncertainty under Model Inadequacy and Heavy-Tailed noise without needing a known σ!
                </div>
              </div>
            </aside>
          </div>
        </section>
      )}
    </SubpageDeck>
  );
}
