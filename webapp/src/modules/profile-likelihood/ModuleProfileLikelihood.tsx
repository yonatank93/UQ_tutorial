import { useMemo, useState } from 'react';
import { ExplorableModelsSection } from '../../components/common/ExplorableModelsSection';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { SubpageDeck } from '../../components/layout/SubpageDeck';
import type { SubpageDefinition } from '../../components/layout/SubpageDeck';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import { LineChartPlot } from '../../components/views/LineChartPlot';
import {
  buildDefaultContourLevels,
  computeDeltaMethodBand,
  computeFimAnalysis,
  computeParameterProfile,
  computePredictionProfile,
  extractContours,
  findBestFit,
  getDefaultParameterBounds,
  reparameterizeModel,
  sampleCostGrid,
} from '../../math';
import type { ParameterizationMode } from '../../math';
import { getModelById } from '../../models/catalog';
import { useLabStore } from '../../state/useLabStore';

export const MODULE_THREE_SUBPAGES: readonly SubpageDefinition<number>[] = [
  { index: 0, id: 'm3-overview', label: 'Overview' },
  { index: 1, id: 'm3-param-profile', label: '1 · Parameter Profile & Identifiability' },
  { index: 2, id: 'm3-pred-profile', label: '2 · Prediction Profile Likelihood' },
];

export function ModuleProfileLikelihood() {
  const activeSubpage = useLabStore((s) => s.subpages['module-3']);
  const setModuleSubpage = useLabStore((s) => s.setModuleSubpage);

  const [modelId, setModelId] = useState('rational');
  const [paramMode, setParamMode] = useState<ParameterizationMode>('raw');
  const [sigmaScale, setSigmaScale] = useState(1.2);
  const [paramIndex, setParamIndex] = useState<0 | 1>(0);
  const [confidence, setConfidence] = useState(0.95);
  const [cursorIdx, setCursorIdx] = useState(27);
  const [tStar, setTStar] = useState(1.4);

  const baseModel = getModelById(modelId);
  const model = useMemo(() => reparameterizeModel(baseModel, paramMode), [baseModel, paramMode]);
  const bounds = useMemo(() => getDefaultParameterBounds(model), [model]);
  const obsT = model.defaultObservationPoints;
  const obsData = model.defaultData;
  const sigma = useMemo(() => model.defaultSigma.map((s) => s * sigmaScale), [model, sigmaScale]);

  const profData = useMemo(() => {
    const opt = findBestFit(model, obsT, obsData, sigma, bounds);
    const grid = sampleCostGrid(model, bounds, obsT, obsData, sigma, 64);
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));
    const profile = computeParameterProfile(
      model,
      paramIndex,
      opt.theta,
      obsT,
      obsData,
      sigma,
      bounds,
      confidence,
      55,
    );
    const clampedTStar = Math.min(model.inputDomain[1], Math.max(model.inputDomain[0], tStar));
    const predProfile = computePredictionProfile(
      model,
      clampedTStar,
      opt.theta,
      obsT,
      obsData,
      sigma,
      bounds,
      confidence,
      33,
    );
    const fim = computeFimAnalysis(model, opt.theta, obsT, sigma);
    const deltaStar = computeDeltaMethodBand(model, opt.theta, fim.covariance, [clampedTStar], 0, confidence);
    return { opt, grid, contours, profile, predProfile, deltaStar, clampedTStar };
  }, [model, obsT, obsData, sigma, bounds, paramIndex, confidence, tStar]);

  const safeCursor = Math.min(profData.profile.grid.length - 1, Math.max(0, cursorIdx));
  const cursorPt = profData.profile.nuisancePath[safeCursor]!;
  const cursorVal = profData.profile.grid[safeCursor]!;
  const pSym = model.parameters[paramIndex]?.symbol ?? 'θ';

  return (
    <SubpageDeck
      subpages={MODULE_THREE_SUBPAGES}
      activeSubpage={activeSubpage}
      onSelect={(idx) => setModuleSubpage('module-3', idx)}
    >
      {activeSubpage === 0 ? (
        <section className="subpage-frame overview-frame">
          <div className="overview-hero">
            <p className="eyebrow">Module 3 · Non-Local Frequentist UQ</p>
            <h1>Profile Likelihood &amp; Identifiability</h1>
            <p className="lead-text">
              Fix one parameter (or prediction) and re-optimize all remaining nuisance parameters along
              the curved valley—capturing exact nonlinear confidence intervals without local quadratic approximations.
            </p>
            <div className="cards-grid-3">
              <article className="info-card">
                <h3>Parameter Profile</h3>
                <div className="eq-pill">
                  <MathFormula tex="C_{\text{PL}}(\theta_i) = \min_{\theta_{-i}} C(\theta_i, \theta_{-i})" />
                </div>
                <p>Traces the lowest-cost valley ridge instead of slicing rigidly through <MathFormula tex="\hat\theta" />.</p>
              </article>
              <article className="info-card">
                <h3>Wilks&apos; Confidence Threshold</h3>
                <div className="eq-pill">
                  <MathFormula tex="\Delta C_{\text{PL}} \le \tfrac{1}{2}\chi^2_{1,\,1-\alpha}" />
                </div>
                <p>Asymmetric crossings give exact nonlinear bounds; flat or one-sided profiles reveal unidentifiability.</p>
              </article>
              <article className="info-card">
                <h3>Prediction Profile</h3>
                <div className="eq-pill">
                  <MathFormula tex="C_{\text{PPL}}(q) = \min_{\theta:\, f(\theta; t^*)=q} C(\theta)" />
                </div>
                <p>Propagates uncertainty directly to predictions—remaining sharp even when bare parameters are sloppy.</p>
              </article>
            </div>
            <ExplorableModelsSection description="Compare exact parameter and prediction profile likelihood curves against local quadratic FIM parabolas across Linear, Rational, and Two-Exponential models." />
            <div className="overview-cta-row">
              <button type="button" className="primary-btn" onClick={() => setModuleSubpage('module-3', 1)}>
                Explore Parameter Profile →
              </button>
              <button type="button" className="secondary-btn" onClick={() => setModuleSubpage('module-3', 2)}>
                Explore Prediction Profile
              </button>
            </div>
          </div>
        </section>
      ) : (
        <section className="subpage-frame">
          <div className="interactive-shell">
            <div className="interactive-main">
              {activeSubpage === 1 ? (
                <>
                  <div className="ws-header">
                    <div>
                      <h2>1 · Parameter Profile Likelihood &amp; Nuisance Valley Path</h2>
                      <p className="ws-subtitle">
                        Scrub the cursor to see the nuisance optimizer trace the valley ridge in 2-D parameter space.
                      </p>
                    </div>
                    <span
                      className={`status-pill ${
                        profData.profile.identifiability === 'identifiable'
                          ? 'is-ok'
                          : profData.profile.identifiability === 'practically-unidentifiable'
                            ? 'is-warn'
                            : 'is-bad'
                      }`}
                    >
                      {profData.profile.identifiability.replace('-', ' ')}
                    </span>
                  </div>

                  <div className="metrics-strip">
                    <div className="metric-box">
                      <span className="metric-label">Profiled {pSym}</span>
                      <span className="metric-value">{cursorVal.toFixed(3)}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">ΔC_PL(cursor)</span>
                      <span className="metric-value">{profData.profile.deltaCost[safeCursor]!.toFixed(3)}</span>
                    </div>
                    <div className="metric-box is-accent">
                      <span className="metric-label">{Math.round(confidence * 100)}% Profile CI</span>
                      <span className="metric-value">
                        [{profData.profile.ciLower !== null ? profData.profile.ciLower.toFixed(2) : '−∞'},{' '}
                        {profData.profile.ciUpper !== null ? profData.profile.ciUpper.toFixed(2) : '+∞'}]
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Wilks ΔC thresh</span>
                      <span className="metric-value">{profData.profile.thresholdDeltaCost.toFixed(2)}</span>
                    </div>
                  </div>

                  <div className="ws-grid-2">
                    <figure className="viz-card">
                      <div className="viz-card-head">
                        <span className="viz-caption">2-D Cost Surface &amp; Nuisance Path</span>
                      </div>
                      <div className="viz-plot-host">
                        <CostLandscapePlot
                          costGrid={profData.grid}
                          contours={profData.contours}
                          bounds={bounds}
                          xLabel={model.parameters[0]?.symbol}
                          yLabel={model.parameters[1]?.symbol}
                          optimum={profData.opt.theta}
                          showFold={Boolean(model.exchangeSymmetric)}
                          polylines={[{ points: profData.profile.nuisancePath, color: '#4f46e5', width: 2.5 }]}
                          highlightPoint={cursorPt}
                        />
                      </div>
                      <div className="viz-legend">
                        <span className="viz-legend-item"><span className="swatch-line" style={{ background: '#4f46e5' }} />Valley ridge</span>
                        <span className="viz-legend-item"><span className="swatch-dot" style={{ background: '#4f46e5' }} />Active cursor</span>
                      </div>
                    </figure>

                    <figure className="viz-card">
                      <div className="viz-card-head">
                        <span className="viz-caption">1-D Profile ΔC_PL({pSym}) vs. Quadratic FIM</span>
                      </div>
                      <div className="viz-plot-host">
                        <LineChartPlot
                          lines={[
                            {
                              x: profData.profile.grid,
                              y: profData.profile.deltaCost,
                              color: '#4f46e5',
                              width: 2.5,
                            },
                            {
                              x: profData.profile.grid,
                              y: profData.profile.quadraticDeltaCost,
                              color: '#db2777',
                              width: 1.8,
                              dashed: true,
                            },
                          ]}
                          yDomain={[0, Math.max(5.0, profData.profile.thresholdDeltaCost * 2.5)]}
                          hLines={[
                            {
                              y: profData.profile.thresholdDeltaCost,
                              color: '#172b4d',
                              dashed: true,
                              label: `Wilks ${Math.round(confidence * 100)}% (ΔC=${profData.profile.thresholdDeltaCost.toFixed(2)})`,
                            },
                          ]}
                          vLines={[{ x: cursorVal, color: '#4f46e5', dashed: true }]}
                          xSpan={
                            profData.profile.ciLower !== null && profData.profile.ciUpper !== null
                              ? { start: profData.profile.ciLower, end: profData.profile.ciUpper, color: '#4f46e5' }
                              : null
                          }
                          xLabel={pSym}
                          yLabel="ΔC_PL"
                        />
                      </div>
                      <div className="viz-legend">
                        <span className="viz-legend-item"><span className="swatch-line" style={{ background: '#4f46e5' }} />Exact Profile</span>
                        <span className="viz-legend-item"><span className="swatch-line is-dashed" style={{ borderColor: '#db2777' }} />FIM parabola</span>
                      </div>
                    </figure>
                  </div>
                </>
              ) : (
                <>
                  <div className="ws-header">
                    <div>
                      <h2>2 · Prediction Profile Likelihood at Query t*</h2>
                      <p className="ws-subtitle">
                        Minimize cost subject to <MathFormula tex="f(\theta; t^*) = q" />: nonlinear predictions remain sharply constrained even when bare parameters are practically unidentifiable.
                      </p>
                    </div>
                  </div>

                  <div className="metrics-strip">
                    <div className="metric-box">
                      <span className="metric-label">Query t*</span>
                      <span className="metric-value">{profData.clampedTStar.toFixed(2)}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Best fit q̂</span>
                      <span className="metric-value">{profData.predProfile.qHat.toFixed(3)}</span>
                    </div>
                    <div className="metric-box is-accent">
                      <span className="metric-label">Exact Prediction Profile CI</span>
                      <span className="metric-value">
                        [{profData.predProfile.ciLower !== null ? profData.predProfile.ciLower.toFixed(3) : '−∞'},{' '}
                        {profData.predProfile.ciUpper !== null ? profData.predProfile.ciUpper.toFixed(3) : '+∞'}]
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Linear Delta Method CI</span>
                      <span className="metric-value">
                        [{profData.deltaStar.confLower[0]!.toFixed(3)}, {profData.deltaStar.confUpper[0]!.toFixed(3)}]
                      </span>
                    </div>
                  </div>

                  <figure className="viz-card">
                    <div className="viz-card-head">
                      <span className="viz-caption">Prediction Profile ΔC_PPL(q) vs. Delta Method Interval</span>
                    </div>
                    <div className="viz-plot-host">
                      <LineChartPlot
                        lines={[
                          {
                            x: profData.predProfile.qGrid,
                            y: profData.predProfile.deltaCost,
                            color: '#0f766e',
                            width: 2.5,
                          },
                        ]}
                        yDomain={[0, Math.max(4.5, profData.predProfile.thresholdDeltaCost * 2.4)]}
                        hLines={[
                          {
                            y: profData.predProfile.thresholdDeltaCost,
                            color: '#172b4d',
                            dashed: true,
                            label: `Wilks ${Math.round(confidence * 100)}%`,
                          },
                        ]}
                        vLines={[
                          { x: profData.predProfile.qHat, color: '#d97706', dashed: true, label: 'q̂' },
                          { x: profData.deltaStar.confLower[0]!, color: '#db2777', dashed: true },
                          { x: profData.deltaStar.confUpper[0]!, color: '#db2777', dashed: true, label: 'Delta CI' },
                        ]}
                        xSpan={
                          profData.predProfile.ciLower !== null && profData.predProfile.ciUpper !== null
                            ? { start: profData.predProfile.ciLower, end: profData.predProfile.ciUpper, color: '#0f766e' }
                            : null
                        }
                        xLabel={`Predicted output q = f(θ; t*=${profData.clampedTStar.toFixed(2)})`}
                        yLabel="ΔC_PPL"
                      />
                    </div>
                    <div className="note-banner">
                      Try raising Noise σ× to 2.5× on Rational: parameter θ₁ becomes practically unidentifiable, yet the prediction q = f(θ; t*) still yields a tight, bounded physical interval!
                    </div>
                  </figure>
                </>
              )}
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
                onReset={() => {
                  setModelId('rational');
                  setParamMode('raw');
                  setSigmaScale(1.2);
                  setConfidence(0.95);
                }}
              />

              <div className="sidebar-card">
                <div className="sidebar-card-title"><span>Profile Controls</span></div>
                <div className="toggle-row">
                  <span>Confidence</span>
                  <div className="chip-group">
                    {[0.68, 0.9, 0.95].map((lvl) => (
                      <button
                        key={lvl}
                        type="button"
                        className={confidence === lvl ? 'chip-btn is-accent' : 'chip-btn'}
                        onClick={() => setConfidence(lvl)}
                      >
                        {Math.round(lvl * 100)}%
                      </button>
                    ))}
                  </div>
                </div>

                {activeSubpage === 1 ? (
                  <>
                    <div className="toggle-row">
                      <span>Parameter</span>
                      <div className="chip-group">
                        <button
                          type="button"
                          className={paramIndex === 0 ? 'chip-btn is-accent' : 'chip-btn'}
                          onClick={() => setParamIndex(0)}
                        >
                          {model.parameters[0]?.symbol}
                        </button>
                        <button
                          type="button"
                          className={paramIndex === 1 ? 'chip-btn is-accent' : 'chip-btn'}
                          onClick={() => setParamIndex(1)}
                        >
                          {model.parameters[1]?.symbol}
                        </button>
                      </div>
                    </div>
                    <label className="slider-row">
                      <span>Profile cursor</span>
                      <input
                        type="range"
                        min={0}
                        max={profData.profile.grid.length - 1}
                        step={1}
                        value={safeCursor}
                        onChange={(e) => setCursorIdx(Number(e.target.value))}
                      />
                      <span className="slider-val">{cursorVal.toFixed(2)}</span>
                    </label>
                  </>
                ) : (
                  <label className="slider-row">
                    <span>Query t*</span>
                    <input
                      type="range"
                      min={model.inputDomain[0]}
                      max={model.inputDomain[1]}
                      step={0.05}
                      value={profData.clampedTStar}
                      onChange={(e) => setTStar(Number(e.target.value))}
                    />
                    <span className="slider-val">{profData.clampedTStar.toFixed(2)}</span>
                  </label>
                )}
              </div>
            </aside>
          </div>
        </section>
      )}
    </SubpageDeck>
  );
}
