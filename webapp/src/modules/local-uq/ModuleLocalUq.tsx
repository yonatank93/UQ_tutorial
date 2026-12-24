import { useMemo, useState } from 'react';
import { ExplorableModelsSection } from '../../components/common/ExplorableModelsSection';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { SubpageDeck } from '../../components/layout/SubpageDeck';
import type { SubpageDefinition } from '../../components/layout/SubpageDeck';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  computeDeltaMethodBand,
  computeFimAnalysis,
  computeFimEllipse,
  computeLaplaceApproximation,
  extractContours,
  fimDeltaCostThreshold,
  findBestFit,
  getDefaultParameterBounds,
  jacobian,
  reparameterizeModel,
  sampleCostGrid,
} from '../../math';
import type { ParameterizationMode } from '../../math';
import { getModelById } from '../../models/catalog';
import { useLabStore } from '../../state/useLabStore';

export const MODULE_TWO_SUBPAGES: readonly SubpageDefinition<number>[] = [
  { index: 0, id: 'm2-overview', label: 'Overview' },
  { index: 1, id: 'm2-fim', label: '1 · FIM & Ellipses' },
  { index: 2, id: 'm2-delta', label: '2 · Delta Method' },
  { index: 3, id: 'm2-laplace', label: '3 · Laplace Approximation' },
];

export function ModuleLocalUq() {
  const activeSubpage = useLabStore((s) => s.subpages['module-2']);
  const setModuleSubpage = useLabStore((s) => s.setModuleSubpage);

  const [modelId, setModelId] = useState('rational');
  const [paramMode, setParamMode] = useState<ParameterizationMode>('raw');
  const [sigmaScale, setSigmaScale] = useState(1.0);
  const [confidence, setConfidence] = useState(0.95);
  const [showExactLevel, setShowExactLevel] = useState(true);
  const [tStar, setTStar] = useState(1.6);
  const [priorMu0, setPriorMu0] = useState(1.6);
  const [priorMu1, setPriorMu1] = useState(1.6);
  const [priorStd, setPriorStd] = useState(0.65);

  const baseModel = getModelById(modelId);
  const model = useMemo(() => reparameterizeModel(baseModel, paramMode), [baseModel, paramMode]);
  const bounds = useMemo(() => getDefaultParameterBounds(model), [model]);
  const obsT = model.defaultObservationPoints;
  const obsData = model.defaultData;
  const sigma = useMemo(() => model.defaultSigma.map((s) => s * sigmaScale), [model, sigmaScale]);

  const localData = useMemo(() => {
    const opt = findBestFit(model, obsT, obsData, sigma, bounds);
    const grid = sampleCostGrid(model, bounds, obsT, obsData, sigma, 68);
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));
    const fim = computeFimAnalysis(model, opt.theta, obsT, sigma);
    const dc = fimDeltaCostThreshold(confidence, 2);
    const fimEllipse = computeFimEllipse(opt.theta, fim.fim, dc, 120);
    const exactLevelContour = extractContours(grid, [opt.cost + dc]);

    const tEval = Array.from(
      { length: 90 },
      (_, i) => model.inputDomain[0] + ((model.inputDomain[1] - model.inputDomain[0]) * i) / 89,
    );
    const avgSig = sigma.reduce((a, b) => a + b, 0) / sigma.length;
    const deltaBand = computeDeltaMethodBand(model, opt.theta, fim.covariance, tEval, avgSig, confidence);
    const clampedTStar = Math.min(model.inputDomain[1], Math.max(model.inputDomain[0], tStar));
    const starBand = computeDeltaMethodBand(model, opt.theta, fim.covariance, [clampedTStar], avgSig, confidence);
    const starJac = jacobian(model, opt.theta, [clampedTStar])[0]!;

    const laplace = computeLaplaceApproximation(
      model,
      obsT,
      obsData,
      sigma,
      bounds,
      [priorMu0, priorMu1],
      priorStd,
      opt.theta,
    );
    const laplaceEllipse = computeFimEllipse(laplace.thetaMap, laplace.posteriorPrecision, dc, 120);
    const laplaceBand = computeDeltaMethodBand(
      model,
      laplace.thetaMap,
      laplace.posteriorCov,
      tEval,
      avgSig,
      confidence,
    );

    const [l1, l2] = fim.eigen.eigenvalues;
    const [v1, v2] = fim.eigen.eigenvectors;
    const arrows =
      fim.status === 'singular'
        ? []
        : [
            {
              from: opt.theta,
              to: [
                opt.theta[0] + (v1[0] * Math.sqrt((2 * dc) / l1)),
                opt.theta[1] + (v1[1] * Math.sqrt((2 * dc) / l1)),
              ] as const,
              color: '#0f172a',
              width: 2.5,
            },
            {
              from: opt.theta,
              to: [
                opt.theta[0] + (v2[0] * Math.sqrt((2 * dc) / l2)),
                opt.theta[1] + (v2[1] * Math.sqrt((2 * dc) / l2)),
              ] as const,
              color: '#2563eb',
              width: 2.5,
            },
          ];

    return {
      opt,
      grid,
      contours,
      fim,
      dc,
      fimEllipse,
      exactLevelContour,
      deltaBand,
      clampedTStar,
      starBand,
      starJac,
      laplace,
      laplaceEllipse,
      laplaceBand,
      arrows,
    };
  }, [model, obsT, obsData, sigma, bounds, confidence, tStar, priorMu0, priorMu1, priorStd]);

  return (
    <SubpageDeck
      subpages={MODULE_TWO_SUBPAGES}
      activeSubpage={activeSubpage}
      onSelect={(idx) => setModuleSubpage('module-2', idx)}
    >
      {activeSubpage === 0 ? (
        <section className="subpage-frame overview-frame">
          <div className="overview-hero">
            <p className="eyebrow">Module 2 · Local Analytical Methods</p>
            <h1>Fisher Information, Delta Method &amp; Laplace Approximation</h1>
            <p className="lead-text">
              Approximate the cost landscape around <MathFormula tex="\hat\theta" /> with a local
              Gaussian bowl—fast and illuminating, yet vulnerable to nonlinear curvature and sloppy folds.
            </p>
            <div className="cards-grid-3">
              <article className="info-card">
                <h3>Fisher Information Matrix</h3>
                <div className="eq-pill">
                  <MathFormula tex="\mathcal{I}(\hat\theta) = J_r^T J_r,\;\operatorname{Cov}(\hat\theta) \approx \mathcal{I}^{-1}" />
                </div>
                <p>Defines principal (stiff vs. sloppy), conditional, and marginalized local parameter uncertainties.</p>
              </article>
              <article className="info-card">
                <h3>Delta Method (Forward UQ)</h3>
                <div className="eq-pill">
                  <MathFormula tex="\operatorname{Var}(y^*) \approx \mathbf{j}(t^*)^T \mathcal{I}^{-1}\mathbf{j}(t^*) + \sigma_{\text{obs}}^2" />
                </div>
                <p>Linearizes predictions at query <MathFormula tex="t^*" /> to separate epistemic confidence bands from total prediction bands.</p>
              </article>
              <article className="info-card">
                <h3>Laplace Approximation</h3>
                <div className="eq-pill">
                  <MathFormula tex="H_{\text{post}} = \mathcal{I}(\theta_{\text{MAP}}) + \Sigma_0^{-1}" />
                </div>
                <p>Bayesian local Gaussian around MAP: prior precision shifts the optimum and regularizes sloppy modes.</p>
              </article>
            </div>
            <ExplorableModelsSection description="Compare local quadratic FIM ellipses, Delta Method bands, and Laplace MAP approximations across flat, curved, and fold-singular models." />
            <div className="overview-cta-row">
              <button type="button" className="primary-btn" onClick={() => setModuleSubpage('module-2', 1)}>
                Start Section 1: FIM &amp; Ellipses →
              </button>
              <button type="button" className="secondary-btn" onClick={() => setModuleSubpage('module-2', 2)}>
                Delta Method
              </button>
              <button type="button" className="secondary-btn" onClick={() => setModuleSubpage('module-2', 3)}>
                Laplace Approximation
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
                      <h2>1 · Fisher Information Ellipses vs. Exact Nonlinear Contours</h2>
                      <p className="ws-subtitle">
                        Compare the local FIM ellipse <MathFormula tex="\tfrac{1}{2}\delta\theta^T \mathcal{I}\delta\theta = \Delta C" /> against the exact nonlinear iso-cost contour.
                      </p>
                    </div>
                    <span
                      className={`status-pill ${
                        localData.fim.status === 'well-conditioned'
                          ? 'is-ok'
                          : localData.fim.status === 'ill-conditioned'
                            ? 'is-warn'
                            : 'is-bad'
                      }`}
                    >
                      {localData.fim.status} · κ ={' '}
                      {Number.isFinite(localData.fim.conditionNumber)
                        ? localData.fim.conditionNumber.toFixed(1)
                        : '∞'}
                    </span>
                  </div>

                  <div className="metrics-strip">
                    <div className="metric-box">
                      <span className="metric-label">λ₁ (stiff) / λ₂ (sloppy)</span>
                      <span className="metric-value">
                        {localData.fim.eigen.eigenvalues[0].toFixed(1)} / {localData.fim.eigen.eigenvalues[1].toFixed(2)}
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Conditional std (1/√I_ii)</span>
                      <span className="metric-value">
                        ({localData.fim.conditionalStd[0].toFixed(3)}, {localData.fim.conditionalStd[1].toFixed(3)})
                      </span>
                    </div>
                    <div className="metric-box is-accent">
                      <span className="metric-label">Marginal std (√(I⁻¹)_ii)</span>
                      <span className="metric-value">
                        ({Number.isFinite(localData.fim.marginalStd[0]) ? localData.fim.marginalStd[0].toFixed(3) : '∞'},{' '}
                        {Number.isFinite(localData.fim.marginalStd[1]) ? localData.fim.marginalStd[1].toFixed(3) : '∞'})
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Threshold ΔC ({Math.round(confidence * 100)}%)</span>
                      <span className="metric-value">{localData.dc.toFixed(3)}</span>
                    </div>
                  </div>

                  <div className="ws-grid-2">
                    <figure className="viz-card">
                      <div className="viz-card-head">
                        <span className="viz-caption">Parameter Space: FIM Ellipse &amp; Eigenvectors</span>
                      </div>
                      <div className="viz-plot-host">
                        <CostLandscapePlot
                          costGrid={localData.grid}
                          contours={showExactLevel ? [...localData.contours, ...localData.exactLevelContour] : localData.contours}
                          bounds={bounds}
                          xLabel={model.parameters[0]?.symbol}
                          yLabel={model.parameters[1]?.symbol}
                          optimum={localData.opt.theta}
                          showFold={Boolean(model.exchangeSymmetric)}
                          polylines={
                            localData.fimEllipse.length > 0
                              ? [{ points: localData.fimEllipse, color: '#db2777', width: 2.3 }]
                              : []
                          }
                          arrows={localData.arrows}
                        />
                      </div>
                      <div className="viz-legend">
                        <span className="viz-legend-item"><span className="swatch-line" style={{ background: '#db2777' }} />FIM ellipse</span>
                        <span className="viz-legend-item"><span className="swatch-line" style={{ background: '#0f172a' }} />Stiff v₁</span>
                        <span className="viz-legend-item"><span className="swatch-line" style={{ background: '#2563eb' }} />Sloppy v₂</span>
                      </div>
                    </figure>

                    <figure className="viz-card">
                      <div className="viz-card-head">
                        <span className="viz-caption">Input–Output Fit &amp; Local Prediction Band</span>
                      </div>
                      <div className="viz-plot-host">
                        <PredictionBandPlot
                          xDomain={model.inputDomain}
                          bands={[
                            {
                              t: localData.deltaBand.tEval,
                              lower: localData.deltaBand.predLower,
                              upper: localData.deltaBand.predUpper,
                              color: '#356ba3',
                              opacity: 0.16,
                            },
                            {
                              t: localData.deltaBand.tEval,
                              lower: localData.deltaBand.confLower,
                              upper: localData.deltaBand.confUpper,
                              color: '#db2777',
                              opacity: 0.32,
                            },
                          ]}
                          curves={[{ t: localData.deltaBand.tEval, y: localData.deltaBand.mean, color: '#0f766e', width: 2.2 }]}
                          points={[{ t: obsT, y: obsData, sigma, color: '#c2410c', radius: 4.2 }]}
                        />
                      </div>
                      <div className="note-banner">
                        When parameters are correlated, marginalized std <MathFormula tex="\sqrt{(\mathcal{I}^{-1})_{ii}}" /> exceeds conditional std <MathFormula tex="1/\sqrt{\mathcal{I}_{ii}}" />. Raise Noise σ× on Rational to see the exact banana contour escape the FIM ellipse!
                      </div>
                    </figure>
                  </div>
                </>
              ) : activeSubpage === 2 ? (
                <>
                  <div className="ws-header">
                    <div>
                      <h2>2 · Delta Method: Propagating Parameter Covariance to Predictions</h2>
                      <p className="ws-subtitle">
                        Move query input <MathFormula tex="t^*" /> to inspect how local Jacobian sensitivity <MathFormula tex="\mathbf{j}(t^*)" /> converts <MathFormula tex="\mathcal{I}^{-1}" /> into epistemic vs. total predictive uncertainty.
                      </p>
                    </div>
                  </div>

                  <div className="metrics-strip">
                    <div className="metric-box">
                      <span className="metric-label">Query t*</span>
                      <span className="metric-value">{localData.clampedTStar.toFixed(2)}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Mean f(θ̂; t*)</span>
                      <span className="metric-value">{localData.starBand.mean[0]!.toFixed(3)}</span>
                    </div>
                    <div className="metric-box is-accent">
                      <span className="metric-label">Epistemic std</span>
                      <span className="metric-value">{localData.starBand.epistemicStd[0]!.toFixed(4)}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Total predictive std</span>
                      <span className="metric-value">{localData.starBand.totalStd[0]!.toFixed(4)}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Sensitivity j(t*)</span>
                      <span className="metric-value">
                        ({localData.starJac[0]!.toFixed(2)}, {localData.starJac[1]!.toFixed(2)})
                      </span>
                    </div>
                  </div>

                  <figure className="viz-card">
                    <div className="viz-card-head">
                      <span className="viz-caption">Confidence Band (Epistemic) vs. Prediction Band (Epistemic + Aleatoric)</span>
                    </div>
                    <div className="viz-plot-host">
                      <PredictionBandPlot
                        xDomain={model.inputDomain}
                        bands={[
                          {
                            t: localData.deltaBand.tEval,
                            lower: localData.deltaBand.predLower,
                            upper: localData.deltaBand.predUpper,
                            color: '#356ba3',
                            opacity: 0.18,
                          },
                          {
                            t: localData.deltaBand.tEval,
                            lower: localData.deltaBand.confLower,
                            upper: localData.deltaBand.confUpper,
                            color: '#db2777',
                            opacity: 0.35,
                          },
                        ]}
                        curves={[{ t: localData.deltaBand.tEval, y: localData.deltaBand.mean, color: '#0f766e', width: 2.3 }]}
                        points={[{ t: obsT, y: obsData, sigma, color: '#c2410c', radius: 4.3 }]}
                        verticalLine={{ x: localData.clampedTStar, color: '#4f46e5', label: `t*=${localData.clampedTStar.toFixed(2)}` }}
                      />
                    </div>
                    <div className="viz-legend">
                      <span className="viz-legend-item"><span className="swatch-band" style={{ background: '#db2777' }} />Confidence band (mean curve)</span>
                      <span className="viz-legend-item"><span className="swatch-band" style={{ background: '#356ba3' }} />Prediction band (new measurement)</span>
                      <span className="viz-legend-item"><span className="swatch-line is-dashed" style={{ borderColor: '#4f46e5' }} />Query probe t*</span>
                    </div>
                  </figure>
                </>
              ) : (
                <>
                  <div className="ws-header">
                    <div>
                      <h2>3 · Laplace Approximation: Frequentist FIM vs. Bayesian MAP</h2>
                      <p className="ws-subtitle">
                        Adding a Gaussian prior <MathFormula tex="\mathcal{N}(\mu_0, \sigma_0^2 I)" /> shifts <MathFormula tex="\hat\theta \to \theta_{\text{MAP}}" /> and adds prior precision <MathFormula tex="\sigma_0^{-2}I" /> to the FIM.
                      </p>
                    </div>
                  </div>

                  <div className="metrics-strip">
                    <div className="metric-box">
                      <span className="metric-label">MLE θ̂</span>
                      <span className="metric-value">
                        ({localData.opt.theta[0].toFixed(2)}, {localData.opt.theta[1].toFixed(2)})
                      </span>
                    </div>
                    <div className="metric-box is-accent">
                      <span className="metric-label">MAP θ_MAP</span>
                      <span className="metric-value">
                        ({localData.laplace.thetaMap[0].toFixed(2)}, {localData.laplace.thetaMap[1].toFixed(2)})
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">FIM std</span>
                      <span className="metric-value">
                        ({localData.fim.marginalStd[0].toFixed(3)}, {localData.fim.marginalStd[1].toFixed(3)})
                      </span>
                    </div>
                    <div className="metric-box is-accent">
                      <span className="metric-label">Laplace std</span>
                      <span className="metric-value">
                        ({localData.laplace.marginalStd[0].toFixed(3)}, {localData.laplace.marginalStd[1].toFixed(3)})
                      </span>
                    </div>
                  </div>

                  <div className="ws-grid-2">
                    <figure className="viz-card">
                      <div className="viz-card-head">
                        <span className="viz-caption">Parameter Space: FIM (MLE) vs. Laplace (MAP)</span>
                      </div>
                      <div className="viz-plot-host">
                        <CostLandscapePlot
                          costGrid={localData.grid}
                          contours={localData.contours}
                          bounds={bounds}
                          xLabel={model.parameters[0]?.symbol}
                          yLabel={model.parameters[1]?.symbol}
                          optimum={localData.opt.theta}
                          secondaryMarkers={[
                            { pt: localData.laplace.thetaMap, color: '#7c3aed', shape: 'square' },
                            { pt: [priorMu0, priorMu1], color: '#356ba3', shape: 'triangle' },
                          ]}
                          polylines={[
                            ...(localData.fimEllipse.length > 0
                              ? [{ points: localData.fimEllipse, color: '#db2777', width: 2.0, dashed: true }]
                              : []),
                            ...(localData.laplaceEllipse.length > 0
                              ? [{ points: localData.laplaceEllipse, color: '#7c3aed', width: 2.4 }]
                              : []),
                          ]}
                        />
                      </div>
                      <div className="viz-legend">
                        <span className="viz-legend-item"><span className="swatch-line is-dashed" style={{ borderColor: '#db2777' }} />FIM (MLE)</span>
                        <span className="viz-legend-item"><span className="swatch-line" style={{ background: '#7c3aed' }} />Laplace (MAP)</span>
                        <span className="viz-legend-item"><span className="swatch-dot" style={{ background: '#356ba3' }} />Prior μ₀</span>
                      </div>
                    </figure>

                    <figure className="viz-card">
                      <div className="viz-card-head">
                        <span className="viz-caption">Predictive Confidence Band: MLE vs. Laplace MAP</span>
                      </div>
                      <div className="viz-plot-host">
                        <PredictionBandPlot
                          xDomain={model.inputDomain}
                          bands={[
                            {
                              t: localData.deltaBand.tEval,
                              lower: localData.deltaBand.confLower,
                              upper: localData.deltaBand.confUpper,
                              color: '#db2777',
                              opacity: 0.22,
                            },
                            {
                              t: localData.laplaceBand.tEval,
                              lower: localData.laplaceBand.confLower,
                              upper: localData.laplaceBand.confUpper,
                              color: '#7c3aed',
                              opacity: 0.28,
                            },
                          ]}
                          curves={[
                            { t: localData.deltaBand.tEval, y: localData.deltaBand.mean, color: '#db2777', width: 1.7, dashed: true },
                            { t: localData.laplaceBand.tEval, y: localData.laplaceBand.mean, color: '#7c3aed', width: 2.2 },
                          ]}
                          points={[{ t: obsT, y: obsData, sigma, color: '#c2410c', radius: 4 }]}
                        />
                      </div>
                      <div className="note-banner">
                        Notice how tightening <MathFormula tex="\sigma_0" /> pulls MAP most strongly along the sloppy eigenvector while leaving the stiff direction almost anchored to the data!
                      </div>
                    </figure>
                  </div>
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
                  setSigmaScale(1.0);
                  setConfidence(0.95);
                  setPriorStd(0.65);
                }}
              />

              <div className="sidebar-card">
                <div className="sidebar-card-title"><span>Local UQ Controls</span></div>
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
                  <label className="toggle-row">
                    <span>Show exact ΔC contour</span>
                    <input
                      type="checkbox"
                      checked={showExactLevel}
                      onChange={(e) => setShowExactLevel(e.target.checked)}
                    />
                  </label>
                ) : null}

                {activeSubpage === 2 ? (
                  <label className="slider-row">
                    <span>Query t*</span>
                    <input
                      type="range"
                      min={model.inputDomain[0]}
                      max={model.inputDomain[1]}
                      step={0.05}
                      value={localData.clampedTStar}
                      onChange={(e) => setTStar(Number(e.target.value))}
                    />
                    <span className="slider-val">{localData.clampedTStar.toFixed(2)}</span>
                  </label>
                ) : null}

                {activeSubpage === 3 ? (
                  <>
                    <label className="slider-row">
                      <span>Prior μ₁</span>
                      <input
                        type="range"
                        min={bounds[0][0]}
                        max={bounds[0][1]}
                        step={0.05}
                        value={priorMu0}
                        onChange={(e) => setPriorMu0(Number(e.target.value))}
                      />
                      <span className="slider-val">{priorMu0.toFixed(2)}</span>
                    </label>
                    <label className="slider-row">
                      <span>Prior μ₂</span>
                      <input
                        type="range"
                        min={bounds[1][0]}
                        max={bounds[1][1]}
                        step={0.05}
                        value={priorMu1}
                        onChange={(e) => setPriorMu1(Number(e.target.value))}
                      />
                      <span className="slider-val">{priorMu1.toFixed(2)}</span>
                    </label>
                    <label className="slider-row">
                      <span>Prior std σ₀</span>
                      <input
                        type="range"
                        min={0.2}
                        max={3.0}
                        step={0.05}
                        value={priorStd}
                        onChange={(e) => setPriorStd(Number(e.target.value))}
                      />
                      <span className="slider-val">{priorStd.toFixed(2)}</span>
                    </label>
                  </>
                ) : null}
              </div>
            </aside>
          </div>
        </section>
      )}
    </SubpageDeck>
  );
}
