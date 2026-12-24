import { useMemo, useState } from 'react';
import { MathFormula } from '../../components/common/MathFormula';
import { SubpageDeck } from '../../components/layout/SubpageDeck';
import type { SubpageDefinition } from '../../components/layout/SubpageDeck';
import { HistogramPlot } from '../../components/views/HistogramPlot';
import { LineChartPlot } from '../../components/views/LineChartPlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  computeDeltaMethodBand,
  computeEmpiricalCoverage,
  computeFimAnalysis,
  computeMeanIntervalWidth,
  estimateInadequacyTemperature,
  evaluateUqMethod,
  findBestFit,
  fitCalibratedDistanceUq,
  fitGaussianProcess,
  makeBenchmarkDataset,
  predict,
  predictDistanceUq,
  predictGaussianProcess,
  runAdaptiveConformal,
  runBootstrap,
  runConformalCoverageTrials,
  runMcmc,
  runSplitConformal,
} from '../../math';
import type { BenchmarkScenario, CalibrationScorecard, ConformalKind } from '../../math';
import { rationalModel } from '../../models/catalog';
import { useLabStore } from '../../state/useLabStore';

export const MODULE_SEVEN_SUBPAGES: readonly SubpageDefinition<number>[] = [
  { index: 0, id: 'm7-overview', label: 'Overview' },
  { index: 1, id: 'm7-conformal', label: '1 · Split & Adaptive Conformal' },
  { index: 2, id: 'm7-arena', label: '2 · Calibration & Head-to-Head Arena' },
];

const BOUNDS = [
  [0, 4],
  [0, 4],
] as const;

export function ModuleConformalCalibration() {
  const activeSubpage = useLabStore((s) => s.subpages['module-7']);
  const setModuleSubpage = useLabStore((s) => s.setModuleSubpage);

  // Section 1 (Conformal) state
  const [confKind, setConfKind] = useState<ConformalKind>('adaptive');
  const [confScenario, setConfScenario] = useState<BenchmarkScenario>('heteroscedastic');
  const [alpha, setAlpha] = useState(0.1);

  // Section 2 (Arena) state
  const [arenaScenario, setArenaScenario] = useState<BenchmarkScenario>('misspecified');

  const conformalData = useMemo(() => {
    const ds = makeBenchmarkDataset(confScenario, 34, 60, 140, 0.055, 31);
    const opt = findBestFit(rationalModel, ds.tTrain, ds.yTrain, ds.sigmaTrain, BOUNDS);
    const ypCal = predict(rationalModel, opt.theta, ds.tCal);
    const ypTest = predict(rationalModel, opt.theta, ds.tTest);
    const ypGrid = predict(rationalModel, opt.theta, ds.tGrid);

    // Build feature-space heuristic scale (calibrated on first third of cal set or Mahalanobis from left edge)
    const refAnchor = confScenario === 'heteroscedastic' ? ds.tTrain.slice(0, 8) : ds.tTrain;
    const metric = confScenario === 'heteroscedastic' ? 'mahalanobis' : 'knn';
    const splitPt = 20;
    const absResInit = ds.yCal.slice(0, splitPt).map((y, i) => Math.abs(y - ypCal[i]!));
    const duq = fitCalibratedDistanceUq(refAnchor, ds.tCal.slice(0, splitPt), absResInit, metric, 3);

    const tCalUse = ds.tCal.slice(splitPt);
    const yCalUse = ds.yCal.slice(splitPt);
    const ypCalUse = ypCal.slice(splitPt);
    const sigCalUse = predictDistanceUq(duq, refAnchor, tCalUse, ypCalUse).calibratedStd;
    const sigTest = predictDistanceUq(duq, refAnchor, ds.tTest, ypTest).calibratedStd;
    const sigGrid = predictDistanceUq(duq, refAnchor, ds.tGrid, ypGrid).calibratedStd;

    const resTest =
      confKind === 'split'
        ? runSplitConformal(yCalUse, ypCalUse, ypTest, alpha)
        : runAdaptiveConformal(yCalUse, ypCalUse, sigCalUse, ypTest, sigTest, alpha);
    const resGrid =
      confKind === 'split'
        ? runSplitConformal(yCalUse, ypCalUse, ypGrid, alpha)
        : runAdaptiveConformal(yCalUse, ypCalUse, sigCalUse, ypGrid, sigGrid, alpha);

    const testCov = computeEmpiricalCoverage(ds.yTest, resTest.lower, resTest.upper);
    const testWidth = computeMeanIntervalWidth(resTest.lower, resTest.upper);

    // Exchangeable repeated split trials on test pool
    const trials = runConformalCoverageTrials(
      ds.yTest,
      ypTest,
      confKind === 'adaptive' ? sigTest : null,
      alpha,
      100,
      0.5,
      9,
    );
    const trialMean = trials.reduce((a, b) => a + b, 0) / trials.length;
    return { ds, resTest, resGrid, testCov, testWidth, trials, trialMean };
  }, [confKind, confScenario, alpha]);

  const arenaData = useMemo(() => {
    const baseSig = arenaScenario === 'misspecified' ? 0.03 : 0.05;
    const ds = makeBenchmarkDataset(arenaScenario, 34, 60, 150, baseSig, 42);
    const opt = findBestFit(rationalModel, ds.tTrain, ds.yTrain, ds.sigmaTrain, BOUNDS);
    const ypCal = predict(rationalModel, opt.theta, ds.tCal);
    const ypTest = predict(rationalModel, opt.theta, ds.tTest);

    // 1. FIM + Delta
    const fim = computeFimAnalysis(rationalModel, opt.theta, ds.tTrain, ds.sigmaTrain);
    const delta = computeDeltaMethodBand(rationalModel, opt.theta, fim.covariance, ds.tTest, baseSig, 0.95);

    // 2. Pairs Bootstrap (+ empirical residual noise std)
    const boot = runBootstrap(rationalModel, ds.tTrain, ds.yTrain, ds.sigmaTrain, BOUNDS, 'pairs', 60, ds.tTest, 7);
    const trainPred = predict(rationalModel, opt.theta, ds.tTrain);
    const residVar =
      ds.yTrain.reduce((acc, y, i) => acc + (y - trainPred[i]!) ** 2, 0) / Math.max(ds.tTrain.length - 2, 1);
    const bootTotSd = boot.predStd.map((s) => Math.sqrt(s * s + residVar));

    // 3. MCMC (T=1) & 4. Tempered MCMC (T=T*)
    const tStar = estimateInadequacyTemperature(rationalModel, opt.theta, ds.tTrain, ds.yTrain, ds.sigmaTrain);
    const mcmcCold = runMcmc({
      model: rationalModel,
      observationPoints: ds.tTrain,
      data: ds.yTrain,
      sigma: ds.sigmaTrain,
      bounds: BOUNDS,
      startCenter: opt.theta,
      priorMean: [1, 1],
      priorStd: 2.0,
      temperature: 1.0,
      sampler: 'ensemble',
      nWalkers: 8,
      nSteps: 260,
      stepScale: 0.16,
      seed: 1,
    });
    const mcmcTemp = runMcmc({
      model: rationalModel,
      observationPoints: ds.tTrain,
      data: ds.yTrain,
      sigma: ds.sigmaTrain,
      bounds: BOUNDS,
      startCenter: opt.theta,
      priorMean: [1, 1],
      priorStd: 2.0,
      temperature: tStar,
      sampler: 'ensemble',
      nWalkers: 8,
      nSteps: 260,
      stepScale: 0.16,
      seed: 2,
    });

    const mcmcPredStats = (samples: readonly (readonly [number, number])[], temp: number) => {
      const sub = samples.slice(0, 80);
      const curves = sub.map((th) => predict(rationalModel, th, ds.tTest));
      const mean: number[] = [];
      const sd: number[] = [];
      for (let i = 0; i < ds.tTest.length; i += 1) {
        const col = curves.map((c) => c[i]!);
        const mu = col.reduce((a, v) => a + v, 0) / Math.max(col.length, 1);
        const epV = col.reduce((a, v) => a + (v - mu) ** 2, 0) / Math.max(col.length - 1, 1);
        mean.push(mu);
        sd.push(Math.sqrt(epV + temp * baseSig * baseSig));
      }
      return { mean, sd };
    };
    const coldStats = mcmcPredStats(mcmcCold.samplesFlat, 1.0);
    const tempStats = mcmcPredStats(mcmcTemp.samplesFlat, tStar);

    // 5. Gaussian Process
    const gp = fitGaussianProcess(ds.tTrain, ds.yTrain, 'matern52', 0.85, 0.42, baseSig);
    const gpTest = predictGaussianProcess(gp, ds.tTest, 0.95);

    // 6. Adaptive Conformal + Feature Distance
    const duq = fitCalibratedDistanceUq(
      ds.tTrain,
      ds.tCal.slice(0, 20),
      ds.yCal.slice(0, 20).map((y, i) => Math.abs(y - ypCal[i]!)),
      'knn',
      3,
    );
    const sigCal = predictDistanceUq(duq, ds.tTrain, ds.tCal.slice(20), ypCal.slice(20)).calibratedStd;
    const sigTest = predictDistanceUq(duq, ds.tTrain, ds.tTest, ypTest).calibratedStd;
    const ac = runAdaptiveConformal(ds.yCal.slice(20), ypCal.slice(20), sigCal, ypTest, sigTest, 0.05);

    const entries: { readonly name: string; readonly color: string; readonly sc: CalibrationScorecard }[] = [
      {
        name: 'FIM + Delta',
        color: '#db2777',
        sc: evaluateUqMethod(ds.yTest, delta.mean, delta.totalStd, null, null, 0.05),
      },
      {
        name: 'Pairs Bootstrap',
        color: '#0284c7',
        sc: evaluateUqMethod(ds.yTest, boot.predMean, bootTotSd, null, null, 0.05),
      },
      {
        name: 'MCMC (T=1)',
        color: '#7c3aed',
        sc: evaluateUqMethod(ds.yTest, coldStats.mean, coldStats.sd, null, null, 0.05),
      },
      {
        name: `Tempered MCMC (T*=${tStar.toFixed(1)})`,
        color: '#4f46e5',
        sc: evaluateUqMethod(ds.yTest, tempStats.mean, tempStats.sd, null, null, 0.05),
      },
      {
        name: 'Gaussian Process',
        color: '#059669',
        sc: evaluateUqMethod(ds.yTest, gpTest.mean, gpTest.totalStd, null, null, 0.05),
      },
      {
        name: 'Adaptive Conformal',
        color: '#0f172a',
        sc: evaluateUqMethod(ds.yTest, ac.mean, null, ac.lower, ac.upper, 0.05),
      },
    ];
    return { ds, tStar, entries };
  }, [arenaScenario]);

  return (
    <SubpageDeck
      subpages={MODULE_SEVEN_SUBPAGES}
      activeSubpage={activeSubpage}
      onSelect={(idx) => setModuleSubpage('module-7', idx)}
    >
      {activeSubpage === 0 ? (
        <section className="subpage-frame overview-frame">
          <div className="overview-hero">
            <p className="eyebrow">Module 7 · Distribution-Free UQ &amp; Capstone Evaluation</p>
            <h1>Conformal Prediction &amp; UQ Calibration Arena</h1>
            <p className="lead-text">
              Wrap any deterministic or heuristic uncertainty estimator in finite-sample coverage
              guarantees—and verify every UQ method quantitatively using reliability diagrams and proper scoring rules.
            </p>
            <div className="cards-grid-3">
              <article className="info-card">
                <h3>Split Conformal</h3>
                <div className="eq-pill">
                  <MathFormula tex="s_i = |y_i - \hat y_i|,\;\hat C(x) = \hat y(x) \pm \hat q_{1-\alpha}" />
                </div>
                <p>Zero distributional assumptions: exact marginal coverage ≥ 1 − α whenever calibration and test data are exchangeable.</p>
              </article>
              <article className="info-card">
                <h3>Adaptive Conformal</h3>
                <div className="eq-pill">
                  <MathFormula tex="s_i = \frac{|y_i - \hat y_i|}{\hat\sigma(x_i)},\;\hat C(x) = \hat y(x) \pm \hat q\,\hat\sigma(x)" />
                </div>
                <p>Pairs feature-space distance UQ (or GP/FIM) with conformal calibration for spatially adaptive, guaranteed bands.</p>
              </article>
              <article className="info-card">
                <h3>Calibration &amp; Proper Scores</h3>
                <div className="eq-pill">
                  <MathFormula tex="\text{Coverage},\;\text{Miscal. Area},\;\text{NLL},\;\text{CRPS}" />
                </div>
                <p>Reliability curves diagnose overconfidence vs. underconfidence, while NLL and CRPS jointly reward calibration and sharpness.</p>
              </article>
            </div>
            <div className="overview-cta-row">
              <button type="button" className="primary-btn" onClick={() => setModuleSubpage('module-7', 1)}>
                Explore Conformal Prediction →
              </button>
              <button type="button" className="secondary-btn" onClick={() => setModuleSubpage('module-7', 2)}>
                Launch Head-to-Head Calibration Arena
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
                  <h2>1 · Split vs. Adaptive Conformal Prediction</h2>
                  <p className="ws-subtitle">{conformalData.ds.description}</p>
                </div>
                <span
                  className={`status-pill ${
                    conformalData.testCov >= 1 - alpha - 0.04 ? 'is-ok' : 'is-bad'
                  }`}
                >
                  Test Cov: {(conformalData.testCov * 100).toFixed(1)}% (Target {((1 - alpha) * 100).toFixed(0)}%)
                </span>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">Quantile q̂</span>
                  <span className="metric-value">{conformalData.resTest.qHat.toFixed(3)}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">Test Coverage</span>
                  <span className="metric-value">{(conformalData.testCov * 100).toFixed(1)}%</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Avg Width</span>
                  <span className="metric-value">{conformalData.testWidth.toFixed(3)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">100-Split Mean Cov</span>
                  <span className="metric-value">{(conformalData.trialMean * 100).toFixed(1)}%</span>
                </div>
              </div>

              <div className="ws-grid-1-2">
                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">100 Exchangeable Splits: Empirical Coverage</span>
                  </div>
                  <div className="viz-plot-host">
                    <HistogramPlot
                      values={conformalData.trials}
                      color={confKind === 'adaptive' ? '#0284c7' : '#0f172a'}
                      xDomain={[0.65, 1.0]}
                      vLines={[
                        { x: 1 - alpha, color: '#db2777', dashed: true, label: `1−α=${((1 - alpha) * 100).toFixed(0)}%` },
                        { x: conformalData.trialMean, color: '#d97706', label: `Mean ${(conformalData.trialMean * 100).toFixed(0)}%` },
                      ]}
                      xLabel="Empirical coverage"
                    />
                  </div>
                </figure>

                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">
                      {confKind === 'split'
                        ? 'Split Conformal Band (Constant Width)'
                        : 'Adaptive Conformal Band (Distance-Weighted)'}
                    </span>
                  </div>
                  <div className="viz-plot-host">
                    <PredictionBandPlot
                      xDomain={[0, conformalData.ds.tGrid[conformalData.ds.tGrid.length - 1]!]}
                      shadedZones={
                        conformalData.ds.extrapStart !== null
                          ? [{ start: conformalData.ds.extrapStart, end: 3.6, color: 'rgba(220, 38, 38, 0.1)' }]
                          : undefined
                      }
                      bands={[
                        {
                          t: conformalData.ds.tGrid,
                          lower: conformalData.resGrid.lower,
                          upper: conformalData.resGrid.upper,
                          color: confKind === 'adaptive' ? '#0284c7' : '#0f172a',
                          opacity: 0.24,
                        },
                      ]}
                      curves={[
                        { t: conformalData.ds.tGrid, y: conformalData.resGrid.mean, color: '#0f766e', width: 2.2 },
                      ]}
                      points={[{ t: conformalData.ds.tTest, y: conformalData.ds.yTest, color: '#c2410c', radius: 2.6, opacity: 0.68 }]}
                    />
                  </div>
                </figure>
              </div>
            </div>

            <aside className="interactive-sidebar">
              <div className="sidebar-card">
                <div className="sidebar-card-title"><span>Conformal Settings</span></div>
                <div className="chip-group">
                  <button
                    type="button"
                    className={confKind === 'split' ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => setConfKind('split')}
                  >
                    Split Conformal
                  </button>
                  <button
                    type="button"
                    className={confKind === 'adaptive' ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => setConfKind('adaptive')}
                  >
                    Adaptive (Distance)
                  </button>
                </div>

                <label className="slider-row">
                  <span>Miscoverage α</span>
                  <input
                    type="range"
                    min={0.05}
                    max={0.25}
                    step={0.05}
                    value={alpha}
                    onChange={(e) => setAlpha(Number(e.target.value))}
                  />
                  <span className="slider-val">{alpha.toFixed(2)}</span>
                </label>

                <div className="sidebar-card-title" style={{ marginTop: '0.35rem' }}>
                  <span>Stress Regime</span>
                </div>
                <div className="chip-group">
                  {(['well-specified', 'heteroscedastic', 'heavy-tailed', 'covariate-shift'] as const).map(
                    (sc) => (
                      <button
                        key={sc}
                        type="button"
                        className={confScenario === sc ? 'chip-btn is-accent' : 'chip-btn'}
                        onClick={() => setConfScenario(sc)}
                      >
                        {sc === 'well-specified'
                          ? 'Well-Specified'
                          : sc === 'heteroscedastic'
                            ? 'Heteroscedastic'
                            : sc === 'heavy-tailed'
                              ? 'Heavy-Tailed'
                              : 'Covariate Shift'}
                      </button>
                    ),
                  )}
                </div>

                <div className="note-banner">
                  {confScenario === 'covariate-shift'
                    ? 'Calibration points live in t ∈ [0.05, 1.8] while test points shift to [1.6, 3.4]: exchangeability fails!'
                    : 'Toggle Split vs. Adaptive on Heteroscedastic data to see Adaptive Conformal allocate tighter intervals where noise is small and wider intervals where noise grows.'}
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
                  <h2>2 · Calibration &amp; Head-to-Head Comparison Arena</h2>
                  <p className="ws-subtitle">{arenaData.ds.description}</p>
                </div>
              </div>

              <div className="ws-grid-1-2">
                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">Reliability Diagram (Nominal vs. Observed Coverage)</span>
                  </div>
                  <div className="viz-plot-host">
                    <LineChartPlot
                      xDomain={[0, 1]}
                      yDomain={[0, 1]}
                      lines={[
                        { x: [0, 1], y: [0, 1], color: '#172b4d', width: 1.4, dashed: true },
                        ...arenaData.entries.map((e) => ({
                          x: [0, ...e.sc.nominalLevels, 1],
                          y: [0, ...e.sc.observedLevels, 1],
                          color: e.color,
                          width: 2.0,
                        })),
                      ]}
                      xLabel="Nominal confidence level"
                      yLabel="Empirical coverage"
                    />
                  </div>
                  <div className="viz-legend">
                    {arenaData.entries.map((e) => (
                      <span key={e.name} className="viz-legend-item">
                        <span className="swatch-line" style={{ background: e.color }} />
                        {e.name}
                      </span>
                    ))}
                  </div>
                </figure>

                <div className="ws-stack">
                  <div className="sidebar-card" style={{ flex: 1 }}>
                    <div className="sidebar-card-title">
                      <span>Quantitative UQ Scorecard (Held-Out Test Set, 95% Target)</span>
                    </div>
                    <table className="score-table">
                      <thead>
                        <tr>
                          <th>Method</th>
                          <th>Cov (95%)</th>
                          <th>Width</th>
                          <th>Miscal.</th>
                          <th>NLL ↓</th>
                          <th>CRPS ↓</th>
                          <th>RMSE</th>
                        </tr>
                      </thead>
                      <tbody>
                        {arenaData.entries.map((e) => (
                          <tr key={e.name}>
                            <td>
                              <span
                                className="swatch-dot"
                                style={{ background: e.color, marginRight: 6, verticalAlign: 'middle' }}
                              />
                              {e.name}
                            </td>
                            <td>{(e.sc.empiricalCoverage * 100).toFixed(1)}%</td>
                            <td>{e.sc.meanIntervalWidth.toFixed(3)}</td>
                            <td>{e.sc.miscalibrationArea.toFixed(3)}</td>
                            <td>{e.sc.nll.toFixed(2)}</td>
                            <td>{e.sc.crps.toFixed(4)}</td>
                            <td>{e.sc.rmse.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <div className="note-banner" style={{ marginTop: '0.5rem' }}>
                      <strong>How to read the diagram:</strong> Curves <em>below</em> the dashed
                      diagonal are <strong>overconfident</strong> (intervals too narrow); curves{' '}
                      <em>above</em> are conservative. Proper scoring rules (<strong>NLL</strong> &amp;{' '}
                      <strong>CRPS</strong>, lower is better) reward both calibration and sharpness.
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <aside className="interactive-sidebar">
              <div className="sidebar-card">
                <div className="sidebar-card-title"><span>Arena Stress Regime</span></div>
                <div className="chip-group">
                  {(
                    [
                      ['well-specified', 'Well-Specified'],
                      ['misspecified', 'Model Inadequacy'],
                      ['heteroscedastic', 'Heteroscedastic'],
                      ['heavy-tailed', 'Heavy-Tailed'],
                      ['gap-extrapolation', 'Gap & Extrap.'],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      className={arenaScenario === key ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => setArenaScenario(key)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div className="note-banner">
                  Notice that on <strong>Well-Specified</strong> data every method achieves ~95%
                  coverage. Switch to <strong>Model Inadequacy</strong> to watch FIM and T=1 MCMC
                  collapse below the diagonal while Tempered MCMC, Pairs Bootstrap, GP, and
                  Adaptive Conformal stay calibrated!
                </div>
              </div>
            </aside>
          </div>
        </section>
      )}
    </SubpageDeck>
  );
}
