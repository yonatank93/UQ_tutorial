import { useMemo, useState } from 'react';
import { ExplorableModelsSection } from '../../components/common/ExplorableModelsSection';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { SubpageDeck } from '../../components/layout/SubpageDeck';
import type { SubpageDefinition } from '../../components/layout/SubpageDeck';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import { HistogramPlot } from '../../components/views/HistogramPlot';
import { LineChartPlot } from '../../components/views/LineChartPlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  estimateInadequacyTemperature,
  extractContours,
  findBestFit,
  getDefaultParameterBounds,
  makeBenchmarkDataset,
  predict,
  quantileSorted,
  reparameterizeModel,
  runMcmc,
  runParallelTempering,
  sampleCostGrid,
} from '../../math';
import type { McmcSamplerKind, ParameterizationMode } from '../../math';
import { getModelById, rationalModel } from '../../models/catalog';
import { useLabStore } from '../../state/useLabStore';

export const MODULE_FIVE_SUBPAGES: readonly SubpageDefinition<number>[] = [
  { index: 0, id: 'm5-overview', label: 'Overview' },
  { index: 1, id: 'm5-samplers', label: '1 · Samplers (MH, Ensemble, HMC) & Diagnostics' },
  { index: 2, id: 'm5-tempering', label: '2 · Parallel Tempering & Model Inadequacy' },
];

export function ModuleMcmc() {
  const activeSubpage = useLabStore((s) => s.subpages['module-5']);
  const setModuleSubpage = useLabStore((s) => s.setModuleSubpage);

  // Section 1 state
  const [modelId, setModelId] = useState('rational');
  const [paramMode, setParamMode] = useState<ParameterizationMode>('log');
  const [sigmaScale, setSigmaScale] = useState(1.0);
  const [sampler, setSampler] = useState<McmcSamplerKind>('hmc');
  const [stepScale, setStepScale] = useState(0.18);
  const [priorStd, setPriorStd] = useState(1.5);
  const [seed, setSeed] = useState(17);

  // Section 2 state (Tempered Posteriors & Model Inadequacy)
  const [temperature, setTemperature] = useState(2.2);

  const baseModel = getModelById(modelId);
  const model = useMemo(() => reparameterizeModel(baseModel, paramMode), [baseModel, paramMode]);
  const bounds = useMemo(() => getDefaultParameterBounds(model), [model]);
  const obsT = model.defaultObservationPoints;
  const obsData = model.defaultData;
  const sigma = useMemo(() => model.defaultSigma.map((s) => s * sigmaScale), [model, sigmaScale]);

  const mcmcData = useMemo(() => {
    const opt = findBestFit(model, obsT, obsData, sigma, bounds);
    const grid = sampleCostGrid(model, bounds, obsT, obsData, sigma, 62);
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));
    const priorMean: [number, number] =
      paramMode === 'log' ? [0, 0] : [0.5 * (bounds[0][0] + bounds[0][1]), 0.5 * (bounds[1][0] + bounds[1][1])];
    const run = runMcmc({
      model,
      observationPoints: obsT,
      data: obsData,
      sigma,
      bounds,
      startCenter: opt.theta,
      priorMean,
      priorStd,
      temperature: 1.0,
      sampler,
      nWalkers: 8,
      nSteps: 340,
      stepScale,
      seed,
    });
    const stepAxis = Array.from({ length: run.chains[0]?.length ?? 0 }, (_, i) => i);
    const lagAxis = Array.from({ length: run.acfCurve0.length }, (_, i) => i);
    return { opt, grid, contours, run, stepAxis, lagAxis };
  }, [model, obsT, obsData, sigma, bounds, paramMode, priorStd, sampler, stepScale, seed]);

  const tempData = useMemo(() => {
    const ds = makeBenchmarkDataset('misspecified', 28, 20, 40, 0.03, 42);
    const fullBounds = [
      [0, 4],
      [0, 4],
    ] as const;
    const opt = findBestFit(rationalModel, ds.tTrain, ds.yTrain, ds.sigmaTrain, fullBounds);
    const tStar = estimateInadequacyTemperature(rationalModel, opt.theta, ds.tTrain, ds.yTrain, ds.sigmaTrain, 'chi2-dof');
    const zoomBounds = [
      [Math.max(0, opt.theta[0] - 0.85), Math.min(4, opt.theta[0] + 0.85)],
      [Math.max(0, opt.theta[1] - 0.65), Math.min(4, opt.theta[1] + 0.65)],
    ] as const;
    const grid = sampleCostGrid(rationalModel, zoomBounds, ds.tTrain, ds.yTrain, ds.sigmaTrain, 58);
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));

    const ladder = [1.0, Math.max(1.2, temperature), Math.max(2.5, temperature * 2.4)];
    const pt = runParallelTempering(
      rationalModel,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      fullBounds,
      opt.theta,
      [1, 1],
      2.0,
      ladder,
      320,
      8,
      19,
    );

    const buildBand = (samples: readonly (readonly [number, number])[], temp: number) => {
      const sub = samples.slice(0, 120);
      const curves = sub.map((th) => predict(rationalModel, th, ds.tGrid));
      const lo: number[] = [];
      const hi: number[] = [];
      const mean: number[] = [];
      const extraNoise = Math.sqrt(temp) * 0.03 * 1.96;
      for (let i = 0; i < ds.tGrid.length; i += 1) {
        const col = curves.map((c) => c[i]!).sort((a, b) => a - b);
        const mu = col.reduce((a, v) => a + v, 0) / Math.max(col.length, 1);
        mean.push(mu);
        lo.push(quantileSorted(col, 0.025) - extraNoise);
        hi.push(quantileSorted(col, 0.975) + extraNoise);
      }
      return { mean, lo, hi };
    };

    return {
      ds,
      opt,
      tStar,
      zoomBounds,
      grid,
      contours,
      pt,
      coldBand: buildBand(pt.samplesByTemp[0]!, 1.0),
      tempBand: buildBand(pt.samplesByTemp[1]!, ladder[1]!),
    };
  }, [temperature]);

  const converged = mcmcData.run.rhatMulti < 1.1 && Math.max(...mcmcData.run.splitRhat) < 1.1;

  return (
    <SubpageDeck
      subpages={MODULE_FIVE_SUBPAGES}
      activeSubpage={activeSubpage}
      onSelect={(idx) => setModuleSubpage('module-5', idx)}
    >
      {activeSubpage === 0 ? (
        <section className="subpage-frame overview-frame">
          <div className="overview-hero">
            <p className="eyebrow">Module 5 · Full Bayesian Sampling</p>
            <h1>MCMC, Hamiltonian Monte Carlo &amp; Tempered Posteriors</h1>
            <p className="lead-text">
              Sample exact non-Gaussian posteriors <MathFormula tex="P(\theta\mid y) \propto \mathcal{L}(\theta\mid y)\,\pi(\theta)" />,
              verify stationarity rigorously, and leverage sampling temperature <MathFormula tex="T" /> for
              both multimodal mixing and systematic model inadequacy.
            </p>
            <div className="cards-grid-3">
              <article className="info-card">
                <h3>MH vs. Ensemble vs. HMC</h3>
                <div className="eq-pill">
                  <MathFormula tex="H(q, p) = -\ln P(q\mid y) + \tfrac{1}{2}\|p\|^2" />
                </div>
                <p>Compare isotropic random-walk MH, affine-invariant stretch moves (emcee), and gradient-guided HMC leapfrog dynamics.</p>
              </article>
              <article className="info-card">
                <h3>Convergence Diagnostics</h3>
                <div className="eq-pill">
                  <MathFormula tex="\text{MSER Burn-in} \;\to\; \hat\tau, \text{ESS} \;\to\; \hat{R}^p < 1.1" />
                </div>
                <p>Never trust raw chains: strip initial burn-in, measure autocorrelation decay, and confirm between-chain agreement.</p>
              </article>
              <article className="info-card">
                <h3>Parallel Tempering &amp; Inadequacy</h3>
                <div className="eq-pill">
                  <MathFormula tex="P_T(\theta\mid y) \propto \mathcal{L}(\theta\mid y)^{1/T}\,\pi(\theta)" />
                </div>
                <p>Exchange hot and cold walkers for mixing—and choose <MathFormula tex="T^* = \max(1, 2C(\hat\theta)/(M-N))" /> under model misspecification.</p>
              </article>
            </div>
            <ExplorableModelsSection description="Sample full posteriors with MH, Ensemble MCMC, and HMC across Raw (θ) and Log (ln θ) coordinates, then explore Parallel Tempering and Model Inadequacy." />
            <div className="overview-cta-row">
              <button type="button" className="primary-btn" onClick={() => setModuleSubpage('module-5', 1)}>
                Compare Samplers &amp; Diagnostics →
              </button>
              <button type="button" className="secondary-btn" onClick={() => setModuleSubpage('module-5', 2)}>
                Explore Tempering &amp; Inadequacy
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
                  <h2>1 · MCMC Samplers (MH / Ensemble / HMC) &amp; Live Diagnostics</h2>
                  <p className="ws-subtitle">
                    Switch samplers and step scale to observe acceptance fraction, MSER burn-in, ACF decay, ESS, and <MathFormula tex="\hat{R}^p" />.
                  </p>
                </div>
                <span className={`status-pill ${converged ? 'is-ok' : 'is-warn'}`}>
                  {converged ? 'Converged' : 'Needs more steps / tuning'} · R̂ᵖ = {mcmcData.run.rhatMulti.toFixed(3)}
                </span>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">Accept Rate</span>
                  <span className="metric-value">{(mcmcData.run.acceptanceRate * 100).toFixed(1)}%</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">MSER Burn-in</span>
                  <span className="metric-value">{mcmcData.run.burnin} steps</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Max Autocorr τ</span>
                  <span className="metric-value">{Math.max(...mcmcData.run.autocorrTime).toFixed(1)}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">Min ESS</span>
                  <span className="metric-value">{Math.min(...mcmcData.run.ess).toFixed(0)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Split-R̂</span>
                  <span className="metric-value">
                    ({mcmcData.run.splitRhat[0].toFixed(2)}, {mcmcData.run.splitRhat[1].toFixed(2)})
                  </span>
                </div>
              </div>

              <div className="ws-grid-2">
                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">Posterior Samples on Cost Surface</span>
                  </div>
                  <div className="viz-plot-host">
                    <CostLandscapePlot
                      costGrid={mcmcData.grid}
                      contours={mcmcData.contours}
                      bounds={bounds}
                      xLabel={model.parameters[0]?.symbol}
                      yLabel={model.parameters[1]?.symbol}
                      optimum={mcmcData.opt.theta}
                      showFold={Boolean(model.exchangeSymmetric)}
                      scatterLayers={[
                        { points: mcmcData.run.samplesFlat, color: '#7c3aed', radius: 2.3, opacity: 0.48 },
                      ]}
                      secondaryMarkers={[{ pt: mcmcData.run.mean, color: '#7c3aed', shape: 'square' }]}
                    />
                  </div>
                  <div className="viz-legend">
                    <span className="viz-legend-item"><span className="swatch-dot" style={{ background: '#7c3aed' }} />Posterior samples</span>
                    <span className="viz-legend-item"><span className="swatch-dot" style={{ background: '#f59e0b' }} />MLE θ̂</span>
                  </div>
                </figure>

                <div className="ws-stack">
                  <figure className="viz-card">
                    <div className="viz-card-head">
                      <span className="viz-caption">Walker Traces &amp; MSER Burn-in ({model.parameters[0]?.symbol})</span>
                    </div>
                    <div className="viz-plot-host" style={{ minHeight: 115 }}>
                      <LineChartPlot
                        height={155}
                        lines={mcmcData.run.chains.slice(0, 5).map((ch, idx) => ({
                          x: mcmcData.stepAxis,
                          y: ch.map((p) => p[0]),
                          color: ['#7c3aed', '#0284c7', '#0f766e', '#d97706', '#db2777'][idx]!,
                          width: 1.1,
                          opacity: 0.72,
                        }))}
                        vLines={[{ x: mcmcData.run.burnin, color: '#172b4d', dashed: true, label: 'MSER' }]}
                        xLabel="Iteration"
                        yLabel={model.parameters[0]?.symbol}
                      />
                    </div>
                  </figure>

                  <div className="ws-grid-2">
                    <figure className="viz-card">
                      <div className="viz-card-head">
                        <span className="viz-caption">Autocorrelation c(τ)</span>
                      </div>
                      <div className="viz-plot-host" style={{ minHeight: 115 }}>
                        <LineChartPlot
                          height={155}
                          lines={[{ x: mcmcData.lagAxis, y: mcmcData.run.acfCurve0, color: '#7c3aed', width: 2.2 }]}
                          yDomain={[-0.2, 1.05]}
                          hLines={[{ y: 0, color: '#64748b', dashed: true }]}
                          xLabel="Lag τ"
                          yLabel="ACF"
                        />
                      </div>
                    </figure>

                    <figure className="viz-card">
                      <div className="viz-card-head">
                        <span className="viz-caption">Marginal {model.parameters[0]?.symbol}</span>
                      </div>
                      <div className="viz-plot-host" style={{ minHeight: 115 }}>
                        <HistogramPlot
                          values={mcmcData.run.samplesFlat.map((p) => p[0])}
                          color="#7c3aed"
                          vLines={[{ x: mcmcData.opt.theta[0], color: '#d97706', dashed: true, label: 'MLE' }]}
                          xLabel={model.parameters[0]?.symbol}
                        />
                      </div>
                    </figure>
                  </div>
                </div>
              </div>
            </div>

            <aside className="interactive-sidebar">
              <ModelSelectorSidebar
                model={model}
                parameterization={paramMode}
                sigmaScale={sigmaScale}
                onSelectModel={(id) => {
                  setModelId(id);
                  if (id === 'linear') setParamMode('raw');
                }}
                onSetParameterization={setParamMode}
                onSetSigmaScale={setSigmaScale}
              />

              <div className="sidebar-card">
                <div className="sidebar-card-title">
                  <span>Sampler &amp; Prior</span>
                  <button type="button" className="chip-btn" onClick={() => setSeed((s) => s + 1)}>
                    Reseed
                  </button>
                </div>
                <div className="chip-group">
                  {([
                    ['mh', 'Random-Walk MH'],
                    ['ensemble', 'Ensemble (emcee)'],
                    ['hmc', 'HMC (Leapfrog)'],
                  ] as const).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      className={sampler === key ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => setSampler(key)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <label className="slider-row">
                  <span>Step scale</span>
                  <input
                    type="range"
                    min={0.03}
                    max={0.55}
                    step={0.01}
                    value={stepScale}
                    onChange={(e) => setStepScale(Number(e.target.value))}
                  />
                  <span className="slider-val">{stepScale.toFixed(2)}</span>
                </label>
                <label className="slider-row">
                  <span>Prior σ₀</span>
                  <input
                    type="range"
                    min={0.3}
                    max={3.5}
                    step={0.1}
                    value={priorStd}
                    onChange={(e) => setPriorStd(Number(e.target.value))}
                  />
                  <span className="slider-val">{priorStd.toFixed(1)}</span>
                </label>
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
                  <h2>2 · Parallel Tempering &amp; Tempered Posteriors for Model Inadequacy</h2>
                  <p className="ws-subtitle">
                    Under model misspecification, standard <MathFormula tex="T=1" /> MCMC is overconfident; tempering at <MathFormula tex="T^* \approx 2C(\hat\theta)/(M-N)" /> captures structural discrepancy.
                  </p>
                </div>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">Active Temp T</span>
                  <span className="metric-value">{temperature.toFixed(2)}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">Reduced χ² T*</span>
                  <span className="metric-value">{tempData.tStar.toFixed(2)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">PT Swap Rate (1↔2)</span>
                  <span className="metric-value">{((tempData.pt.swapRates[0] ?? 0) * 100).toFixed(0)}%</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">PT Swap Rate (2↔3)</span>
                  <span className="metric-value">{((tempData.pt.swapRates[1] ?? 0) * 100).toFixed(0)}%</span>
                </div>
              </div>

              <div className="ws-grid-2">
                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">Parallel Tempering Ladder in Parameter Space</span>
                  </div>
                  <div className="viz-plot-host">
                    <CostLandscapePlot
                      costGrid={tempData.grid}
                      contours={tempData.contours}
                      bounds={tempData.zoomBounds}
                      optimum={tempData.opt.theta}
                      scatterLayers={[
                        { points: tempData.pt.samplesByTemp[2]!, color: '#0284c7', radius: 2.2, opacity: 0.32 },
                        { points: tempData.pt.samplesByTemp[1]!, color: '#7c3aed', radius: 2.4, opacity: 0.48 },
                        { points: tempData.pt.samplesByTemp[0]!, color: '#db2777', radius: 2.5, opacity: 0.65 },
                      ]}
                    />
                  </div>
                  <div className="viz-legend">
                    <span className="viz-legend-item"><span className="swatch-dot" style={{ background: '#db2777' }} />T = 1.0 (cold)</span>
                    <span className="viz-legend-item"><span className="swatch-dot" style={{ background: '#7c3aed' }} />T = {temperature.toFixed(1)}</span>
                    <span className="viz-legend-item"><span className="swatch-dot" style={{ background: '#0284c7' }} />T = {tempData.pt.temperatures[2]!.toFixed(1)} (hot)</span>
                  </div>
                </figure>

                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">Misspecified Prediction Band: Standard T=1 vs. Tempered T</span>
                  </div>
                  <div className="viz-plot-host">
                    <PredictionBandPlot
                      xDomain={[0, 3.2]}
                      bands={[
                        {
                          t: tempData.ds.tGrid,
                          lower: tempData.tempBand.lo,
                          upper: tempData.tempBand.hi,
                          color: '#7c3aed',
                          opacity: 0.25,
                        },
                        {
                          t: tempData.ds.tGrid,
                          lower: tempData.coldBand.lo,
                          upper: tempData.coldBand.hi,
                          color: '#db2777',
                          opacity: 0.38,
                        },
                      ]}
                      curves={[
                        { t: tempData.ds.tGrid, y: tempData.ds.yTrueGrid, color: '#172b4d', width: 1.6, dashed: true },
                        { t: tempData.ds.tGrid, y: tempData.tempBand.mean, color: '#0f766e', width: 2.1 },
                      ]}
                      points={[{ t: tempData.ds.tTrain, y: tempData.ds.yTrain, sigma: tempData.ds.sigmaTrain, color: '#c2410c', radius: 3.1 }]}
                    />
                  </div>
                  <div className="viz-legend">
                    <span className="viz-legend-item"><span className="swatch-band" style={{ background: '#db2777' }} />Standard T=1 (overconfident)</span>
                    <span className="viz-legend-item"><span className="swatch-band" style={{ background: '#7c3aed' }} />Tempered T={temperature.toFixed(1)}</span>
                  </div>
                </figure>
              </div>
            </div>

            <aside className="interactive-sidebar">
              <div className="sidebar-card">
                <div className="sidebar-card-title"><span>Tempering Control</span></div>
                <label className="slider-row">
                  <span>Temp T</span>
                  <input
                    type="range"
                    min={1.0}
                    max={8.0}
                    step={0.1}
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                  />
                  <span className="slider-val">{temperature.toFixed(1)}</span>
                </label>
                <button
                  type="button"
                  className="primary-btn"
                  onClick={() => setTemperature(Number(tempData.tStar.toFixed(2)))}
                >
                  Set T = T* ({tempData.tStar.toFixed(2)})
                </button>
                <div className="note-banner">
                  Notice how the magenta <MathFormula tex="T=1" /> band misses the true oscillating
                  signal, whereas tempering at <MathFormula tex="T^*" /> inflates the posterior to
                  cover the model-form discrepancy!
                </div>
              </div>
            </aside>
          </div>
        </section>
      )}
    </SubpageDeck>
  );
}
