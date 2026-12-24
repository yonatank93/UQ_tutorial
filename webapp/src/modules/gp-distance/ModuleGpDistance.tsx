import { useMemo, useState } from 'react';
import { MathFormula } from '../../components/common/MathFormula';
import { SubpageDeck } from '../../components/layout/SubpageDeck';
import type { SubpageDefinition } from '../../components/layout/SubpageDeck';
import { LineChartPlot } from '../../components/views/LineChartPlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  computeFeatureDistances,
  fitCalibratedDistanceUq,
  fitGaussianProcess,
  makeBenchmarkDataset,
  predictDistanceUq,
  predictGaussianProcess,
  sampleGpPosterior,
} from '../../math';
import type { DistanceMetricKind, GpKernelKind } from '../../math';
import { useLabStore } from '../../state/useLabStore';

export const MODULE_SIX_SUBPAGES: readonly SubpageDefinition<number>[] = [
  { index: 0, id: 'm6-overview', label: 'Overview' },
  { index: 1, id: 'm6-gp', label: '1 · Gaussian Processes' },
  { index: 2, id: 'm6-distance', label: '2 · Feature-Space Distance & Calibration' },
];

/** Simple cubic polynomial fit via normal equations for illustrating deterministic surrogate + distance UQ */
function fitCubicPoly(x: readonly number[], y: readonly number[]): [number, number, number, number] {
  const n = x.length;
  const A: number[][] = Array.from({ length: 4 }, () => [0, 0, 0, 0]);
  const b = [0, 0, 0, 0];
  for (let i = 0; i < n; i += 1) {
    const xi = x[i]!;
    const p = [1, xi, xi * xi, xi * xi * xi];
    for (let r = 0; r < 4; r += 1) {
      b[r] = b[r]! + p[r]! * y[i]!;
      for (let c = 0; c < 4; c += 1) A[r]![c] = A[r]![c]! + p[r]! * p[c]!;
    }
  }
  for (let r = 0; r < 4; r += 1) A[r]![r] = A[r]![r]! + 1e-6;
  // Gaussian elimination with partial pivoting
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let col = 0; col < 4; col += 1) {
    let piv = col;
    for (let r = col + 1; r < 4; r += 1) {
      if (Math.abs(M[r]![col]!) > Math.abs(M[piv]![col]!)) piv = r;
    }
    const tmp = M[col]!;
    M[col] = M[piv]!;
    M[piv] = tmp;
    const div = M[col]![col]!;
    for (let j = col; j <= 4; j += 1) M[col]![j] = M[col]![j]! / div;
    for (let r = 0; r < 4; r += 1) {
      if (r === col) continue;
      const f = M[r]![col]!;
      for (let j = col; j <= 4; j += 1) M[r]![j] = M[r]![j]! - f * M[col]![j]!;
    }
  }
  return [M[0]![4]!, M[1]![4]!, M[2]![4]!, M[3]![4]!];
}

function evalPoly(coef: readonly [number, number, number, number], t: number): number {
  return coef[0] + coef[1] * t + coef[2] * t * t + coef[3] * t * t * t;
}

export function ModuleGpDistance() {
  const activeSubpage = useLabStore((s) => s.subpages['module-6']);
  const setModuleSubpage = useLabStore((s) => s.setModuleSubpage);

  // Section 1 (GP) state
  const [kernel, setKernel] = useState<GpKernelKind>('matern52');
  const [lengthScale, setLengthScale] = useState(0.85);
  const [outputScale, setOutputScale] = useState(0.42);
  const [noiseStd, setNoiseStd] = useState(0.05);
  const [addedPoints, setAddedPoints] = useState<{ t: number; y: number }[]>([]);

  // Section 2 (Feature-space distance) state
  const [metric, setMetric] = useState<DistanceMetricKind>('knn');
  const [kNeighbors, setKNeighbors] = useState(3);
  const [rbfScale, setRbfScale] = useState(0.55);

  const dsGap = useMemo(() => makeBenchmarkDataset('gap-extrapolation', 24, 50, 90, 0.05, 21), []);

  const gpData = useMemo(() => {
    const xAll = [...dsGap.tTrain, ...addedPoints.map((p) => p.t)];
    const yAll = [...dsGap.yTrain, ...addedPoints.map((p) => p.y)];
    const gp = fitGaussianProcess(xAll, yAll, kernel, lengthScale, outputScale, noiseStd);
    const pred = predictGaussianProcess(gp, dsGap.tGrid, 0.95);
    const draws = sampleGpPosterior(gp, dsGap.tGrid, 5, 11);
    return { xAll, yAll, gp, pred, draws };
  }, [dsGap, addedPoints, kernel, lengthScale, outputScale, noiseStd]);

  const distData = useMemo(() => {
    const coef = fitCubicPoly(dsGap.tTrain, dsGap.yTrain);
    const yCalPred = dsGap.tCal.map((t) => evalPoly(coef, t));
    const absResCal = dsGap.yCal.map((y, i) => Math.abs(y - yCalPred[i]!));
    const yGridPred = dsGap.tGrid.map((t) => evalPoly(coef, t));

    const calModel = fitCalibratedDistanceUq(
      dsGap.tTrain,
      dsGap.tCal,
      absResCal,
      metric,
      kNeighbors,
      rbfScale,
    );
    const pred = predictDistanceUq(calModel, dsGap.tTrain, dsGap.tGrid, yGridPred, 0.95);
    const calDist = computeFeatureDistances(dsGap.tTrain, dsGap.tCal, metric, kNeighbors, rbfScale).distances;

    const maxD = Math.max(0.5, ...calDist, ...pred.rawDistance);
    const dLine = Array.from({ length: 60 }, (_, i) => (maxD * i) / 59);
    const sdLine = dLine.map((d) => Math.sqrt(calModel.sigma0 ** 2 + (calModel.slope * d) ** 2));
    const sdLine95 = sdLine.map((s) => 1.96 * s);

    return { calModel, pred, calDist, absResCal, dLine, sdLine, sdLine95 };
  }, [dsGap, metric, kNeighbors, rbfScale]);

  return (
    <SubpageDeck
      subpages={MODULE_SIX_SUBPAGES}
      activeSubpage={activeSubpage}
      onSelect={(idx) => setModuleSubpage('module-6', idx)}
    >
      {activeSubpage === 0 ? (
        <section className="subpage-frame overview-frame">
          <div className="overview-hero">
            <p className="eyebrow">Module 6 · Prediction-Focused Nonparametric &amp; Distance UQ</p>
            <h1>Gaussian Processes &amp; Feature-Space Distance UQ</h1>
            <p className="lead-text">
              Move beyond rigid parametric families to uncertainty estimators that explicitly know
              where training data live—expanding smoothly across interior gaps and extrapolation zones.
            </p>
            <div className="cards-grid-3">
              <article className="info-card">
                <h3>Gaussian Process Posterior</h3>
                <div className="eq-pill">
                  <MathFormula tex="\sigma_{\text{ep}}^2(x^*) = k(x^*, x^*) - k_*^T(K+\sigma_n^2 I)^{-1}k_*" />
                </div>
                <p>Closed-form Bayesian nonparametric model separating epistemic data-gap variance from aleatoric noise.</p>
              </article>
              <article className="info-card">
                <h3>Feature-Space Distances</h3>
                <div className="eq-pill">
                  <MathFormula tex="d_{k\text{NN}}(x^*),\; d_{\text{Mahal}}(x^*),\; \sqrt{1 - \max_i k(x^*, x_i)}" />
                </div>
                <p>Fast geometric proxies in standardized input/feature space for deterministic surrogates and ML models.</p>
              </article>
              <article className="info-card">
                <h3>Distance-to-Error Calibration</h3>
                <div className="eq-pill">
                  <MathFormula tex="\hat\sigma(d) = \sqrt{\sigma_0^2 + (s \cdot d)^2}" />
                </div>
                <p>Raw distance alone is not an error bar! Calibrating via held-out NLL converts distance proxies into quantitative σ̂(x*).</p>
              </article>
            </div>
            <div className="overview-cta-row">
              <button type="button" className="primary-btn" onClick={() => setModuleSubpage('module-6', 1)}>
                Interactive Gaussian Process →
              </button>
              <button type="button" className="secondary-btn" onClick={() => setModuleSubpage('module-6', 2)}>
                Feature-Space Distance &amp; Calibration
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
                  <h2>1 · Interactive Gaussian Process Regression (Click Plot to Add Data!)</h2>
                  <p className="ws-subtitle">
                    Click inside the gray data gap <MathFormula tex="t \in [0.85, 1.85]" /> or amber extrapolation zone to observe epistemic variance collapse locally.
                  </p>
                </div>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">Kernel</span>
                  <span className="metric-value">{kernel}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">Log Marginal Like.</span>
                  <span className="metric-value">{gpData.gp.logMarginalLikelihood.toFixed(2)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Training Points</span>
                  <span className="metric-value">{gpData.xAll.length} (+{addedPoints.length})</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Gap σ_ep (t=1.35)</span>
                  <span className="metric-value">
                    {predictGaussianProcess(gpData.gp, [1.35]).epistemicStd[0]!.toFixed(3)}
                  </span>
                </div>
              </div>

              <figure className="viz-card">
                <div className="viz-card-head">
                  <span className="viz-caption">GP Posterior Mean, Function Draws, Epistemic &amp; Predictive Bands</span>
                </div>
                <div className="viz-plot-host">
                  <PredictionBandPlot
                    xDomain={[0, 3.7]}
                    yDomain={[-0.45, 1.45]}
                    shadedZones={[
                      { start: 0.85, end: 1.85, color: 'rgba(148, 163, 184, 0.16)' },
                      { start: 2.55, end: 3.7, color: 'rgba(245, 158, 11, 0.12)' },
                    ]}
                    bands={[
                      {
                        t: gpData.pred.xEval,
                        lower: gpData.pred.predLower,
                        upper: gpData.pred.predUpper,
                        color: '#059669',
                        opacity: 0.15,
                      },
                      {
                        t: gpData.pred.xEval,
                        lower: gpData.pred.confLower,
                        upper: gpData.pred.confUpper,
                        color: '#059669',
                        opacity: 0.32,
                      },
                    ]}
                    curves={[
                      ...gpData.draws.map((y) => ({
                        t: gpData.pred.xEval,
                        y,
                        color: '#059669',
                        width: 0.9,
                        opacity: 0.38,
                      })),
                      { t: dsGap.tGrid, y: dsGap.yTrueGrid, color: '#172b4d', width: 1.5, dashed: true },
                      { t: gpData.pred.xEval, y: gpData.pred.mean, color: '#059669', width: 2.4 },
                    ]}
                    points={[
                      { t: dsGap.tTrain, y: dsGap.yTrain, color: '#c2410c', radius: 3.6 },
                      ...(addedPoints.length > 0
                        ? [{ t: addedPoints.map((p) => p.t), y: addedPoints.map((p) => p.y), color: '#4f46e5', radius: 4.5 }]
                        : []),
                    ]}
                    onClickCanvas={(t, y) => setAddedPoints((prev) => [...prev.slice(-14), { t, y }])}
                  />
                </div>
                <div className="viz-legend">
                  <span className="viz-legend-item"><span className="swatch-band" style={{ background: '#059669' }} />Epistemic / Total 95% band</span>
                  <span className="viz-legend-item"><span className="swatch-dot" style={{ background: '#c2410c' }} />Training data</span>
                  <span className="viz-legend-item"><span className="swatch-dot" style={{ background: '#4f46e5' }} />Your added clicks</span>
                </div>
              </figure>
            </div>

            <aside className="interactive-sidebar">
              <div className="sidebar-card">
                <div className="sidebar-card-title">
                  <span>GP Hyperparameters</span>
                  <button type="button" className="chip-btn" onClick={() => setAddedPoints([])}>
                    Clear Clicks
                  </button>
                </div>
                <div className="chip-group">
                  {(['rbf', 'matern32', 'matern52'] as const).map((k) => (
                    <button
                      key={k}
                      type="button"
                      className={kernel === k ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => setKernel(k)}
                    >
                      {k === 'rbf' ? 'RBF' : k === 'matern32' ? 'Matérn 3/2' : 'Matérn 5/2'}
                    </button>
                  ))}
                </div>
                <label className="slider-row">
                  <span>Length ℓ</span>
                  <input
                    type="range"
                    min={0.15}
                    max={2.5}
                    step={0.05}
                    value={lengthScale}
                    onChange={(e) => setLengthScale(Number(e.target.value))}
                  />
                  <span className="slider-val">{lengthScale.toFixed(2)}</span>
                </label>
                <label className="slider-row">
                  <span>Output σ_f</span>
                  <input
                    type="range"
                    min={0.1}
                    max={1.2}
                    step={0.02}
                    value={outputScale}
                    onChange={(e) => setOutputScale(Number(e.target.value))}
                  />
                  <span className="slider-val">{outputScale.toFixed(2)}</span>
                </label>
                <label className="slider-row">
                  <span>Noise σ_n</span>
                  <input
                    type="range"
                    min={0.01}
                    max={0.25}
                    step={0.01}
                    value={noiseStd}
                    onChange={(e) => setNoiseStd(Number(e.target.value))}
                  />
                  <span className="slider-val">{noiseStd.toFixed(2)}</span>
                </label>
                <div className="note-banner">
                  Try clicking right in the middle of the gap around <code>t = 1.35</code> to watch
                  both the posterior draws and the epistemic band pinch down immediately!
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
                  <h2>2 · Feature-Space Distance UQ &amp; Distance-to-Error Calibration</h2>
                  <p className="ws-subtitle">
                    Measure standardized input-space distance <MathFormula tex="d(t^*)" /> to training points, calibrate <MathFormula tex="\hat\sigma(d)" /> via NLL, and form predictive bands.
                  </p>
                </div>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">Distance Metric</span>
                  <span className="metric-value">{metric}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">Calibrated σ₀</span>
                  <span className="metric-value">{distData.calModel.sigma0.toFixed(4)}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">Distance Slope s</span>
                  <span className="metric-value">{distData.calModel.slope.toFixed(4)}</span>
                </div>
              </div>

              <div className="ws-grid-3">
                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">1. Raw Feature-Space Distance d(t)</span>
                  </div>
                  <div className="viz-plot-host">
                    <LineChartPlot
                      lines={[{ x: dsGap.tGrid, y: distData.pred.rawDistance, color: '#b45309', width: 2.3 }]}
                      xSpan={{ start: 0.85, end: 1.85, color: '#94a3b8' }}
                      xLabel="t"
                      yLabel="d(t)"
                    />
                  </div>
                </figure>

                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">2. Distance → Error Calibration</span>
                  </div>
                  <div className="viz-plot-host">
                    <LineChartPlot
                      scatters={[{ x: distData.calDist, y: distData.absResCal, color: '#c2410c', radius: 3.0, opacity: 0.65 }]}
                      lines={[
                        { x: distData.dLine, y: distData.sdLine, color: '#b45309', width: 2.2 },
                        { x: distData.dLine, y: distData.sdLine95, color: '#b45309', width: 1.5, dashed: true },
                      ]}
                      xLabel="Raw distance d"
                      yLabel="Residual |y − ŷ|"
                    />
                  </div>
                </figure>

                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">3. Calibrated Distance 95% Band</span>
                  </div>
                  <div className="viz-plot-host">
                    <PredictionBandPlot
                      xDomain={[0, 3.7]}
                      yDomain={[-0.6, 1.4]}
                      shadedZones={[
                        { start: 0.85, end: 1.85, color: 'rgba(148, 163, 184, 0.16)' },
                        { start: 2.55, end: 3.7, color: 'rgba(245, 158, 11, 0.12)' },
                      ]}
                      bands={[
                        {
                          t: distData.pred.xEval,
                          lower: distData.pred.lower,
                          upper: distData.pred.upper,
                          color: '#b45309',
                          opacity: 0.26,
                        },
                      ]}
                      curves={[
                        { t: dsGap.tGrid, y: dsGap.yTrueGrid, color: '#172b4d', width: 1.5, dashed: true },
                        { t: distData.pred.xEval, y: distData.pred.mean, color: '#0f766e', width: 2.1 },
                      ]}
                      points={[{ t: dsGap.tTrain, y: dsGap.yTrain, color: '#c2410c', radius: 3.2 }]}
                    />
                  </div>
                </figure>
              </div>
            </div>

            <aside className="interactive-sidebar">
              <div className="sidebar-card">
                <div className="sidebar-card-title"><span>Feature Distance Metric</span></div>
                <div className="chip-group">
                  {([
                    ['knn', 'k-NN Euclidean'],
                    ['mahalanobis', 'Mahalanobis'],
                    ['rbf-kernel', 'RBF Kernel'],
                  ] as const).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      className={metric === key ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => setMetric(key)}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {metric === 'knn' ? (
                  <label className="slider-row">
                    <span>Neighbors k</span>
                    <input
                      type="range"
                      min={1}
                      max={10}
                      step={1}
                      value={kNeighbors}
                      onChange={(e) => setKNeighbors(Number(e.target.value))}
                    />
                    <span className="slider-val">{kNeighbors}</span>
                  </label>
                ) : null}

                {metric === 'rbf-kernel' ? (
                  <label className="slider-row">
                    <span>RBF scale</span>
                    <input
                      type="range"
                      min={0.15}
                      max={2.0}
                      step={0.05}
                      value={rbfScale}
                      onChange={(e) => setRbfScale(Number(e.target.value))}
                    />
                    <span className="slider-val">{rbfScale.toFixed(2)}</span>
                  </label>
                ) : null}

                <div className="note-banner">
                  Compare <strong>k-NN</strong> (detects the interior data gap around <code>t = 1.35</code>!)
                  vs. <strong>Mahalanobis</strong> (measures distance from the global mean, so it is
                  smallest right inside the empty middle gap!).
                </div>
              </div>
            </aside>
          </div>
        </section>
      )}
    </SubpageDeck>
  );
}
