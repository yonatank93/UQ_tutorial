import { useCallback, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import type {
  ArrowLayer,
  DraggableMarkerConfig,
  MarginalCurvesConfig,
  PolylineLayer,
} from '../../components/views/CostLandscapePlot';
import { LineChartPlot } from '../../components/views/LineChartPlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  chainContourSegments,
  computeDeltaMethodBand,
  computeFimAnalysis,
  computeFimEllipse,
  computeLaplaceApproximation,
  computeLaplacePriorSweep,
  computeSloppyShiftShare,
  cost,
  extractContours,
  fimDeltaCostThreshold,
  findBestFit,
  getDefaultParameterBounds,
  sampleCostGrid,
  samplePosteriorCostGrid,
  symmetric2x2Eigen,
} from '../../math';
import type { Bounds } from '../../math';
import { rationalModel } from '../../models/catalog';
import { buildGaussianMarginal } from './marginalUtils';
import type { ParametricSharedProps } from './SubpageFimCurvature';

type LaplaceStep = 1 | 2 | 3 | 4;

const STEP_META: Readonly<
  Record<LaplaceStep, { readonly tex: string; readonly copy: ReactNode }>
> = {
  1: {
    tex: 'p(\\boldsymbol{\\theta}\\mid\\mathbf{y}) \\propto e^{-U(\\boldsymbol{\\theta})}, \\qquad U(\\boldsymbol{\\theta}) = L(\\boldsymbol{\\theta}) + \\frac{\\|\\boldsymbol{\\theta} - \\boldsymbol{\\mu}_0\\|^2}{2\\sigma_0^2}',
    copy: (
      <>
        <strong>Goal:</strong> In Bayesian UQ, multiplying likelihood{' '}
        <MathFormula tex="e^{-L(\boldsymbol{\theta})}" /> by a Gaussian prior{' '}
        <MathFormula tex="\mathcal{N}(\boldsymbol{\mu}_0,\sigma_0^2 I)" /> yields a non-Gaussian
        posterior with no closed form. <strong>Laplace</strong> fits a single local Gaussian at the
        posterior peak <MathFormula tex="\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \arg\min U" />.
      </>
    ),
  },
  2: {
    tex: '\\mathcal{H}_{\\mathrm{MAP}} \\approx \\underbrace{\\mathcal{I}(\\hat{\\boldsymbol{\\theta}}_{\\mathrm{MAP}})}_{\\text{data FIM (1A)}} + \\underbrace{\\sigma_0^{-2} I}_{\\text{prior curvature}}, \\qquad p(\\boldsymbol{\\theta}\\mid\\mathbf{y}) \\approx \\mathcal{N}\\big(\\hat{\\boldsymbol{\\theta}}_{\\mathrm{MAP}},\\,\\mathcal{H}_{\\mathrm{MAP}}^{-1}\\big)',
    copy: (
      <>
        <strong>Link to FIM:</strong> Expanding <MathFormula tex="U(\boldsymbol{\theta})" />{' '}
        quadratically around <MathFormula tex="\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}" /> simply
        adds prior precision <MathFormula tex="\sigma_0^{-2}I" /> to Part 1A&apos;s FIM! Drag{' '}
        <MathFormula tex="\sigma_0 \to 3.0" /> to watch purple Laplace snap back onto pink FIM.
      </>
    ),
  },
  3: {
    tex: '\\lambda_k^{\\mathrm{post}} = \\lambda_k + \\sigma_0^{-2} \\implies \\text{sloppy } (\\lambda_2 \\ll \\sigma_0^{-2}) \\text{ stabilizes first}',
    copy: (
      <>
        <strong>Sloppy Regularization:</strong> Prior precision{' '}
        <MathFormula tex="\sigma_0^{-2}" /> barely alters the stiff data direction (
        <MathFormula tex="\lambda_1 \gg \sigma_0^{-2}" />) but caps the sloppy canyon (top-right),
        pulling <MathFormula tex="\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}" /> along the sloppy
        valley (purple arrow).
      </>
    ),
  },
  4: {
    tex: '\\sigma_{\\mathrm{epi,MAP}}^2(t^*) = \\mathbf{j}(t^*)^T \\mathcal{H}_{\\mathrm{MAP}}^{-1} \\mathbf{j}(t^*)',
    copy: (
      <>
        <strong>Predictions &amp; Limits:</strong> Feeding{' '}
        <MathFormula tex="\mathcal{H}_{\mathrm{MAP}}^{-1}" /> into Part 1B&apos;s Delta Method
        yields the purple band (bottom-right). Because Laplace is still one local Gaussian, compare
        it to the dashed teal exact posterior contour to see when Part 4 MCMC is needed.
      </>
    ),
  },
};

function defaultPriorMeanForBounds(bounds: readonly [Bounds, Bounds]): readonly [number, number] {
  const mx = bounds[0][0] + 0.62 * (bounds[0][1] - bounds[0][0]);
  const my = bounds[1][0] + 0.34 * (bounds[1][1] - bounds[1][0]);
  return [Number(mx.toFixed(2)), Number(my.toFixed(2))];
}

function buildCircle(
  center: readonly [number, number],
  radius: number,
  nPoints = 80,
): readonly (readonly [number, number])[] {
  const pts: [number, number][] = [];
  for (let i = 0; i <= nPoints; i += 1) {
    const a = (2 * Math.PI * i) / nPoints;
    pts.push([center[0] + radius * Math.cos(a), center[1] + radius * Math.sin(a)]);
  }
  return pts;
}

export function SubpageLaplaceApprox({
  model,
  paramMode,
  bounds,
  sigmaScale,
  confidence,
  onSelectModel,
  onSetParameterization,
  onSetParameterBound,
  onResetParameterBounds,
  onSetSigmaScale,
  onSetConfidence,
  onResetAll,
}: ParametricSharedProps) {
  const [step, setStep] = useState<LaplaceStep>(1);
  const [priorMu0, setPriorMu0] = useState<number>(() => defaultPriorMeanForBounds(bounds)[0]);
  const [priorMu1, setPriorMu1] = useState<number>(() => defaultPriorMeanForBounds(bounds)[1]);
  const [priorStd, setPriorStd] = useState(0.75);
  const [showExactPosterior, setShowExactPosterior] = useState(false);

  // Reset prior center only when switching model or parameterization scale (not on manual bound edits)
  useEffect(() => {
    const [d0, d1] = defaultPriorMeanForBounds(bounds);
    setPriorMu0(d0);
    setPriorMu1(d1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model.id, paramMode]);

  const obsT = model.defaultObservationPoints;
  const obsData = model.defaultData;
  const sigma = useMemo(() => model.defaultSigma.map((s) => s * sigmaScale), [model, sigmaScale]);

  const opt = useMemo(
    () => findBestFit(model, obsT, obsData, sigma, bounds),
    [model, obsT, obsData, sigma, bounds],
  );

  const clampedMu0 = Math.min(bounds[0][1], Math.max(bounds[0][0], priorMu0));
  const clampedMu1 = Math.min(bounds[1][1], Math.max(bounds[1][0], priorMu1));

  // Staged memoization so dragging μ₀ on Parameter Space never recomputes the 2-D loss heatmap or MLE
  const baseData = useMemo(() => {
    const grid = sampleCostGrid(model, bounds, obsT, obsData, sigma, 62);
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));
    const fim = computeFimAnalysis(model, opt.theta, obsT, sigma);
    const dc = fimDeltaCostThreshold(confidence, 2);
    const fimEllipse = computeFimEllipse(opt.theta, fim.fim, dc, 120);
    const sweep = computeLaplacePriorSweep(fim, 0.15, 3.0, 64);
    const tEval = Array.from(
      { length: 90 },
      (_, i) => model.inputDomain[0] + ((model.inputDomain[1] - model.inputDomain[0]) * i) / 89,
    );
    const avgSig = sigma.reduce((a, b) => a + b, 0) / sigma.length;
    const mleBand = computeDeltaMethodBand(model, opt.theta, fim.covariance, tEval, avgSig, confidence);
    return { grid, contours, fim, dc, fimEllipse, sweep, tEval, avgSig, mleBand };
  }, [model, opt, obsT, obsData, sigma, bounds, confidence]);

  const data = useMemo(() => {
    const { grid, contours, fim, dc, fimEllipse, sweep, tEval, avgSig, mleBand } = baseData;

    const laplace = computeLaplaceApproximation(
      model,
      obsT,
      obsData,
      sigma,
      bounds,
      [clampedMu0, clampedMu1],
      priorStd,
      opt.theta,
    );
    const laplaceEllipse = computeFimEllipse(laplace.thetaMap, laplace.posteriorPrecision, dc, 120);

    const postEig = symmetric2x2Eigen(laplace.posteriorPrecision);
    const mapCond =
      postEig.eigenvalues[1] > 1e-10
        ? postEig.eigenvalues[0] / postEig.eigenvalues[1]
        : Infinity;

    const shiftInfo = computeSloppyShiftShare(opt.theta, laplace.thetaMap, fim);

    // Exact nonlinear negative log-posterior contour at U(theta_MAP) + dc (shown in Step 4 or when toggled)
    const includeExactPost = showExactPosterior || step === 4;
    let exactPostPolylines: PolylineLayer[] = [];
    if (includeExactPost) {
      const postGrid = samplePosteriorCostGrid(
        model,
        bounds,
        obsT,
        obsData,
        sigma,
        [clampedMu0, clampedMu1],
        priorStd,
        62,
      );
      const d0 = laplace.thetaMap[0] - clampedMu0;
      const d1 = laplace.thetaMap[1] - clampedMu1;
      const p0 = 1 / (priorStd * priorStd);
      const uMapExact =
        cost(model, laplace.thetaMap, obsT, obsData, sigma) + 0.5 * p0 * (d0 * d0 + d1 * d1);
      const postLevel = extractContours(postGrid, [uMapExact + dc])[0];
      if (postLevel) {
        exactPostPolylines = chainContourSegments(postLevel.segments).map((pts) => ({
          points: pts,
          color: '#0f766e',
          width: 2.0,
          dashed: true,
        }));
      }
    }

    const priorCircle = buildCircle([clampedMu0, clampedMu1], priorStd, 84);
    const shiftArrows: ArrowLayer[] =
      shiftInfo.shiftNorm > 0.02
        ? [
            {
              from: opt.theta,
              to: laplace.thetaMap,
              color: '#7c3aed',
              width: 2.3,
              head: true,
            },
          ]
        : [];

    const sweepYMax = Math.min(
      3.1,
      Math.max(0.4, ...sweep.sloppyPosteriorStd, priorStd * 1.15) * 1.12,
    );

    const mapBand = computeDeltaMethodBand(
      model,
      laplace.thetaMap,
      laplace.posteriorCov,
      tEval,
      avgSig,
      confidence,
    );

    return {
      opt,
      grid,
      contours,
      fim,
      laplace,
      fimEllipse,
      laplaceEllipse,
      exactPostPolylines,
      priorCircle,
      shiftArrows,
      shiftInfo,
      mapCond,
      sweep,
      sweepYMax,
      mleBand,
      mapBand,
    };
  }, [baseData, model, opt, obsT, obsData, sigma, bounds, clampedMu0, clampedMu1, priorStd, confidence, showExactPosterior, step]);

  const handleDragPriorMean = useCallback((nextPt: readonly [number, number]) => {
    setPriorMu0(Number(nextPt[0].toFixed(2)));
    setPriorMu1(Number(nextPt[1].toFixed(2)));
  }, []);

  const draggablePriorMarker = useMemo<DraggableMarkerConfig>(
    () => ({
      pt: [clampedMu0, clampedMu1],
      color: '#356ba3',
      shape: 'triangle',
      allowCanvasDrag: true,
      ariaLabel: 'Drag to move Gaussian prior mean μ₀',
      onChange: handleDragPriorMean,
    }),
    [clampedMu0, clampedMu1, handleDragPriorMean],
  );

  const activeStep = STEP_META[step];
  const exactPostVisible = showExactPosterior || step === 4;
  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';
  const sloppySharePct = Math.round(data.shiftInfo.sloppyShare * 100);
  const priorPrec = 1 / (priorStd * priorStd);

  const paramPolylines: PolylineLayer[] = [
    { points: data.priorCircle, color: '#356ba3', width: 1.4, dashArray: '2 3', opacity: 0.78 },
    ...data.exactPostPolylines,
    ...(data.fimEllipse.length > 0
      ? [{ points: data.fimEllipse, color: '#db2777', width: 1.9, dashed: true }]
      : []),
    ...(data.laplaceEllipse.length > 0
      ? [{ points: data.laplaceEllipse, color: '#7c3aed', width: 2.4 }]
      : []),
  ];

  const marginalCurves = useMemo<MarginalCurvesConfig>(
    () => ({
      curvesX: [
        {
          id: 'prior',
          points: buildGaussianMarginal(clampedMu0, priorStd, bounds[0]),
          color: '#356ba3',
          width: 1.45,
          dashArray: '2 3',
          opacity: 0.85,
        },
        {
          id: 'fim',
          points: buildGaussianMarginal(data.opt.theta[0], data.fim.marginalStd[0], bounds[0]),
          color: '#db2777',
          width: 1.65,
          dashArray: '5 3',
        },
        {
          id: 'laplace',
          points: buildGaussianMarginal(
            data.laplace.thetaMap[0],
            data.laplace.marginalStd[0],
            bounds[0],
          ),
          color: '#7c3aed',
          width: 1.85,
          fillOpacity: 0.15,
        },
      ],
      curvesY: [
        {
          id: 'prior',
          points: buildGaussianMarginal(clampedMu1, priorStd, bounds[1]),
          color: '#356ba3',
          width: 1.45,
          dashArray: '2 3',
          opacity: 0.85,
        },
        {
          id: 'fim',
          points: buildGaussianMarginal(data.opt.theta[1], data.fim.marginalStd[1], bounds[1]),
          color: '#db2777',
          width: 1.65,
          dashArray: '5 3',
        },
        {
          id: 'laplace',
          points: buildGaussianMarginal(
            data.laplace.thetaMap[1],
            data.laplace.marginalStd[1],
            bounds[1],
          ),
          color: '#7c3aed',
          width: 1.85,
          fillOpacity: 0.15,
        },
      ],
      title: 'Marginals',
      subtitle: 'peak = 1',
    }),
    [
      clampedMu0,
      clampedMu1,
      priorStd,
      bounds,
      data.opt.theta,
      data.fim.marginalStd,
      data.laplace.thetaMap,
      data.laplace.marginalStd,
    ],
  );

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Guided Derivation + Metrics (left) & Prior Width Sweep (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <h2>1C · Laplace Approximation: Priors &amp; Local Bayesian Posterior</h2>

              <div className="m1-controls-bar">
                <div className="chip-group" role="group" aria-label="Laplace derivation steps">
                  {(
                    [
                      [1, '1. Why Laplace?'],
                      [2, '2. Link to FIM'],
                      [3, '3. Sloppy Prior'],
                      [4, '4. Band & Limits'],
                    ] as const
                  ).map(([s, label]) => (
                    <button
                      key={s}
                      type="button"
                      className={step === s ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => setStep(s)}
                    >
                      {label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => setStep((s) => (s === 4 ? 1 : ((s + 1) as LaplaceStep)))}
                    title="Advance derivation step"
                  >
                    Step →
                  </button>
                </div>
              </div>

              <div className="m1-step-body">
                <div className="m1-eq-box">
                  <MathFormula tex={activeStep.tex} />
                </div>
                <p className="ws-subtitle">{activeStep.copy}</p>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">
                    Shift <MathFormula tex="\|\Delta\boldsymbol{\theta}\|" />
                  </span>
                  <span className="metric-value">{data.shiftInfo.shiftNorm.toFixed(3)}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">Sloppy-Axis Share</span>
                  <span className="metric-value">
                    {data.shiftInfo.shiftNorm > 1e-3 ? `${sloppySharePct}%` : '—'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Prior Prec. <MathFormula tex="\sigma_0^{-2}" />
                  </span>
                  <span className="metric-value">{priorPrec.toFixed(2)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    MAP Cond. <MathFormula tex="\kappa_{\mathrm{MAP}}" />
                  </span>
                  <span className="metric-value">
                    {Number.isFinite(data.mapCond) ? data.mapCond.toFixed(1) : '∞'}
                  </span>
                </div>
              </div>
            </div>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Posterior Stiff vs. Sloppy <MathFormula tex="1\sigma" /> vs. Prior Width{' '}
                  <MathFormula tex="\sigma_0" />
                </span>
              </div>
              <p className="viz-card-desc">
                As <MathFormula tex="\sigma_0" /> shrinks, sloppy uncertainty{' '}
                <MathFormula tex="1/\sqrt{\lambda_2+\sigma_0^{-2}}" /> drops immediately while the
                stiff mode stays pinned to data until <MathFormula tex="\sigma_0" /> is very tight.
              </p>
              <div className="viz-plot-host">
                <LineChartPlot
                  height={220}
                  xDomain={[0.15, 3.0]}
                  yDomain={[0, data.sweepYMax]}
                  xLabel="Prior std σ₀"
                  yLabel="Posterior 1σ"
                  vLines={[
                    {
                      x: priorStd,
                      color: '#7c3aed',
                      dashed: true,
                      label: `σ₀=${priorStd.toFixed(2)}`,
                    },
                  ]}
                  lines={[
                    {
                      x: data.sweep.sigma0Grid,
                      y: data.sweep.sigma0Grid,
                      color: '#94a3b8',
                      width: 1.5,
                      dashed: true,
                    },
                    {
                      x: data.sweep.sigma0Grid,
                      y: data.sweep.sloppyPosteriorStd,
                      color: '#2563eb',
                      width: 2.35,
                    },
                    {
                      x: data.sweep.sigma0Grid,
                      y: data.sweep.stiffPosteriorStd,
                      color: '#0f172a',
                      width: 2.15,
                    },
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#2563eb" />
                  Sloppy post.
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f172a" />
                  Stiff post.
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#94a3b8" />
                  Prior ceiling <MathFormula tex="\sigma_0" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#7c3aed" />
                  Active <MathFormula tex="\sigma_0" />
                </span>
              </div>
            </figure>
          </div>

          {/* Bottom row: Parameter Space (left) & Predictive Comparison (right) */}
          <div className="ws-grid-2 m1-bottom-row is-tall">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Parameter Space: Frequentist FIM vs. Bayesian Laplace (MAP)
                </span>
              </div>
              <p className="viz-card-desc">
                Drag the blue prior triangle <MathFormula tex="\boldsymbol{\mu}_0" /> anywhere on
                the plot to watch the purple Laplace ellipse and top/right 1-D marginals shift
                between FIM and prior.
              </p>
              <div className="viz-plot-host">
                <CostLandscapePlot
                  costGrid={data.grid}
                  contours={data.contours}
                  bounds={bounds}
                  xLabel={p0Sym}
                  yLabel={p1Sym}
                  optimum={data.opt.theta}
                  showFold={Boolean(model.exchangeSymmetric)}
                  secondaryMarkers={[
                    { pt: data.laplace.thetaMap, color: '#7c3aed', shape: 'square' },
                  ]}
                  draggableMarker={draggablePriorMarker}
                  polylines={paramPolylines}
                  arrows={data.shiftArrows}
                  marginalCurves={marginalCurves}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#7c3aed" />
                  Laplace (MAP)
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#db2777" />
                  FIM (MLE)
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-triangle" style={{ borderBottomColor: '#356ba3' }} />
                  <LegendSwatch kind="dotted" color="#356ba3" width={16} />
                  Prior <MathFormula tex="\boldsymbol{\mu}_0\pm\sigma_0" />
                </span>
                {exactPostVisible ? (
                  <span className="viz-legend-item">
                    <LegendSwatch kind="dashed" color="#0f766e" />
                    Exact post.
                  </span>
                ) : null}
              </div>
            </figure>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Input–Output Space: MLE vs. Laplace MAP Epistemic Band
                </span>
              </div>
              <p className="viz-card-desc">
                Plugging <MathFormula tex="\mathcal{H}_{\mathrm{MAP}}^{-1}" /> into the Delta Method
                shrinks epistemic uncertainty most strongly in data-sparse regions while keeping the
                fit anchored near data.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={model.inputDomain}
                  height={374}
                  bands={[
                    {
                      t: data.mleBand.tEval,
                      lower: data.mleBand.confLower,
                      upper: data.mleBand.confUpper,
                      color: '#db2777',
                      opacity: 0.2,
                    },
                    {
                      t: data.mapBand.tEval,
                      lower: data.mapBand.confLower,
                      upper: data.mapBand.confUpper,
                      color: '#7c3aed',
                      opacity: 0.28,
                    },
                  ]}
                  curves={[
                    {
                      t: data.mleBand.tEval,
                      y: data.mleBand.mean,
                      color: '#db2777',
                      width: 1.75,
                      dashed: true,
                    },
                    {
                      t: data.mapBand.tEval,
                      y: data.mapBand.mean,
                      color: '#7c3aed',
                      width: 2.3,
                    },
                  ]}
                  points={[{ t: obsT, y: obsData, sigma, color: '#c2410c', radius: 4.1 }]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#db2777" />
                  MLE (FIM) band
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#7c3aed" />
                  Laplace (MAP) band
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#c2410c' }} />
                  Observed data
                </span>
              </div>
            </figure>
          </div>
        </div>

        <aside className="interactive-sidebar">
          <ModelSelectorSidebar
            model={model}
            parameterization={paramMode}
            parameterBounds={bounds}
            sigmaScale={sigmaScale}
            onSelectModel={onSelectModel}
            onSetParameterization={onSetParameterization}
            onSetParameterBound={onSetParameterBound}
            onResetParameterBounds={onResetParameterBounds}
            onSetSigmaScale={onSetSigmaScale}
            onReset={() => {
              onResetAll();
              const [d0, d1] = defaultPriorMeanForBounds(getDefaultParameterBounds(rationalModel));
              setPriorMu0(d0);
              setPriorMu1(d1);
              setStep(1);
              setPriorStd(0.75);
              setShowExactPosterior(false);
            }}
            selectId="m2-laplace-model"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>Gaussian Prior Controls</span>
              <button
                type="button"
                className="chip-btn"
                style={{ textTransform: 'none', whiteSpace: 'nowrap' }}
                onClick={() => {
                  setPriorMu0(Number(opt.theta[0].toFixed(2)));
                  setPriorMu1(Number(opt.theta[1].toFixed(2)));
                }}
                title="Move prior mean μ₀ to the current best-fit MLE θ̂"
              >
                Set <MathFormula tex="\boldsymbol{\mu}_0 = \hat{\boldsymbol{\theta}}" />
              </button>
            </div>

            <div className="toggle-row">
              <span>Confidence</span>
              <div className="chip-group">
                {[0.68, 0.9, 0.95].map((lvl) => (
                  <button
                    key={lvl}
                    type="button"
                    className={confidence === lvl ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => onSetConfidence(lvl)}
                  >
                    {Math.round(lvl * 100)}%
                  </button>
                ))}
              </div>
            </div>

            <label className="slider-row">
              <span>
                Prior <MathFormula tex="\sigma_0" />
              </span>
              <input
                type="range"
                min={0.15}
                max={3.0}
                step={0.05}
                value={priorStd}
                onChange={(e) => setPriorStd(Number(e.target.value))}
              />
              <span className="slider-val">{priorStd.toFixed(2)}</span>
            </label>

            <label className="slider-row">
              <span>
                Prior <MathFormula tex="\mu_1" />
              </span>
              <input
                type="range"
                min={bounds[0][0]}
                max={bounds[0][1]}
                step={0.05}
                value={clampedMu0}
                onChange={(e) => setPriorMu0(Number(e.target.value))}
              />
              <span className="slider-val">{clampedMu0.toFixed(2)}</span>
            </label>

            <label className="slider-row">
              <span>
                Prior <MathFormula tex="\mu_2" />
              </span>
              <input
                type="range"
                min={bounds[1][0]}
                max={bounds[1][1]}
                step={0.05}
                value={clampedMu1}
                onChange={(e) => setPriorMu1(Number(e.target.value))}
              />
              <span className="slider-val">{clampedMu1.toFixed(2)}</span>
            </label>

            <label className="toggle-row">
              <span>Exact nonlinear posterior contour</span>
              <input
                type="checkbox"
                checked={exactPostVisible}
                onChange={(e) => {
                  const checked = e.target.checked;
                  setShowExactPosterior(checked);
                  if (!checked && step === 4) setStep(3);
                }}
              />
            </label>
          </div>
        </aside>
      </div>
    </section>
  );
}
