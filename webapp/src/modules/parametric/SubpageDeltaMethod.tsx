import { useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import type { ArrowLayer, MarginalCurvesConfig, PolylineLayer } from '../../components/views/CostLandscapePlot';
import { LineChartPlot } from '../../components/views/LineChartPlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  computeDeltaEigenDecomposition,
  computeDeltaMethodBand,
  computeFimAnalysis,
  computeFimEllipse,
  extractContours,
  fimDeltaCostThreshold,
  findBestFit,
  jacobian,
  sampleCostGrid,
} from '../../math';
import { buildGaussianMarginal } from './marginalUtils';
import type { ParametricSharedProps } from './SubpageFimCurvature';

type DeltaStep = 1 | 2 | 3 | 4;

const STEP_META: Readonly<
  Record<DeltaStep, { readonly tex: string; readonly copy: ReactNode }>
> = {
  1: {
    tex: 'f(t^*; \\hat{\\boldsymbol{\\theta}} + \\delta\\boldsymbol{\\theta}) \\approx f(t^*; \\hat{\\boldsymbol{\\theta}}) + \\mathbf{j}(t^*)^T \\delta\\boldsymbol{\\theta}, \\qquad \\mathbf{j}(t^*) = \\nabla_{\\boldsymbol{\\theta}} f(t^*; \\hat{\\boldsymbol{\\theta}})',
    copy: (
      <>
        <strong>Goal:</strong> Part 1A gave parameter uncertainty (<MathFormula tex="\mathcal{I}^{-1}" />
        ), not prediction error bars. Because <MathFormula tex="f(t^*;\boldsymbol{\theta})" /> is
        nonlinear, the <strong>Delta Method</strong> replaces it locally with a tangent plane using
        sensitivity gradient <MathFormula tex="\mathbf{j}(t^*)" /> so Gaussian uncertainty
        propagates analytically.
      </>
    ),
  },
  2: {
    tex: '\\sigma_{\\mathrm{epi}}^2(t^*) = \\mathrm{Var}\\big(\\mathbf{j}(t^*)^T \\delta\\boldsymbol{\\theta}\\big) = \\mathbf{j}(t^*)^T \\underbrace{\\mathcal{I}(\\hat{\\boldsymbol{\\theta}})^{-1}}_{\\text{from 1A}} \\mathbf{j}(t^*)',
    copy: (
      <>
        <strong>Link to FIM:</strong> Taking the variance of{' '}
        <MathFormula tex="\mathbf{j}^T\delta\boldsymbol{\theta}" /> sandwiches Part 1A&apos;s
        inverse FIM. Geometrically (bottom-left), <MathFormula tex="\sigma_{\mathrm{epi}}(t^*)" />{' '}
        projects the pink FIM ellipse onto <MathFormula tex="\mathbf{j}(t^*)" /> between the two
        dashed tangent lines.
      </>
    ),
  },
  3: {
    tex: '\\sigma_{\\mathrm{epi}}^2(t^*) = \\|\\mathbf{j}(t^*)\\|^2 \\left(\\frac{\\cos^2\\phi}{\\lambda_1} + \\frac{\\sin^2\\phi}{\\lambda_2}\\right) = \\frac{(\\mathbf{j}\\cdot\\mathbf{v}_1)^2}{\\lambda_1} + \\frac{(\\mathbf{j}\\cdot\\mathbf{v}_2)^2}{\\lambda_2}',
    copy: (
      <>
        <strong>Magnitude &amp; Alignment:</strong> Epistemic variance depends on <em>both</em>{' '}
        gradient size <MathFormula tex="\|\mathbf{j}(t^*)\|" /> and angle{' '}
        <MathFormula tex="\phi" /> to stiff <MathFormula tex="\mathbf{v}_1" /> (so minimum{' '}
        <MathFormula tex="\sigma_{\mathrm{epi}}" /> need not align with{' '}
        <MathFormula tex="\mathbf{v}_1" />—e.g. <MathFormula tex="\mathbf{j}(0)=\mathbf{0}" /> on
        Rational!).
      </>
    ),
  },
  4: {
    tex: '\\hat{y}(t^*) \\pm z_{\\alpha/2}\\,\\sigma_{\\mathrm{epi}}(t^*) \\quad \\text{vs.} \\quad \\hat{y}(t^*) \\pm z_{\\alpha/2}\\sqrt{\\sigma_{\\mathrm{epi}}^2(t^*) + \\sigma^2}',
    copy: (
      <>
        <strong>Two Bands &amp; Limits:</strong> The pink <em>confidence band</em> bounds the
        noiseless curve; adding <MathFormula tex="\sigma^2" /> gives the blue{' '}
        <em>prediction band</em> for noisy new data. Because Delta linearizes both{' '}
        <MathFormula tex="L" /> and <MathFormula tex="f" />, large <MathFormula tex="\sigma" /> can
        produce overly symmetric bands.
      </>
    ),
  },
};

export function SubpageDeltaMethod({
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
  const [step, setStep] = useState<DeltaStep>(1);
  const [tStar, setTStar] = useState<number>(() => {
    const [a, b] = model.inputDomain;
    return a + 0.65 * (b - a);
  });
  const [showPredBand, setShowPredBand] = useState(true);

  useEffect(() => {
    const [a, b] = model.inputDomain;
    setTStar(a + 0.65 * (b - a));
  }, [model.id, model.inputDomain]);

  const obsT = model.defaultObservationPoints;
  const obsData = model.defaultData;
  const sigma = useMemo(() => model.defaultSigma.map((s) => s * sigmaScale), [model, sigmaScale]);

  const clampedTStar = Math.min(model.inputDomain[1], Math.max(model.inputDomain[0], tStar));

  const data = useMemo(() => {
    const opt = findBestFit(model, obsT, obsData, sigma, bounds);
    const grid = sampleCostGrid(model, bounds, obsT, obsData, sigma, 62);
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));
    const fim = computeFimAnalysis(model, opt.theta, obsT, sigma);
    const dc = fimDeltaCostThreshold(confidence, 2);
    const fimEllipse = computeFimEllipse(opt.theta, fim.fim, dc, 120);

    const tEval = Array.from(
      { length: 96 },
      (_, i) => model.inputDomain[0] + ((model.inputDomain[1] - model.inputDomain[0]) * i) / 95,
    );
    const avgSig = sigma.reduce((a, b) => a + b, 0) / sigma.length;
    const deltaBand = computeDeltaMethodBand(model, opt.theta, fim.covariance, tEval, avgSig, confidence);
    const decomp = computeDeltaEigenDecomposition(model, opt.theta, fim, tEval);

    const starBand = computeDeltaMethodBand(model, opt.theta, fim.covariance, [clampedTStar], avgSig, confidence);
    const starDecomp = computeDeltaEigenDecomposition(model, opt.theta, fim, [clampedTStar]);
    const starJac = jacobian(model, opt.theta, [clampedTStar])[0]!;

    // Scale sensitivity gradient arrow & perpendicular iso-prediction line cleanly to the plot span
    const spanX = bounds[0][1] - bounds[0][0];
    const spanY = bounds[1][1] - bounds[1][0];
    const arrowLen = 0.24 * Math.min(spanX, spanY);
    const jNorm = Math.hypot(starJac[0]!, starJac[1]!);
    const jUnit: readonly [number, number] =
      jNorm > 1e-12 ? [starJac[0]! / jNorm, starJac[1]! / jNorm] : [1, 0];
    const perpUnit: readonly [number, number] = [-jUnit[1], jUnit[0]];
    const lineHalf = 0.22 * Math.min(spanX, spanY);

    // Exact tangent lines & touch points on the FIM ellipse perpendicular to j(t*):
    // delta_theta_tan = +/- (sqrt(2*dc) / sigma_epi) * Cov * j(t*)
    const epSdStar = starBand.epistemicStd[0] ?? 0;
    const tangentPolylines: PolylineLayer[] = [];
    const tangentMarkers: { readonly pt: readonly [number, number]; readonly color: string; readonly shape: 'circle' }[] = [];
    if (fim.status !== 'singular' && jNorm > 1e-12 && epSdStar > 1e-12) {
      const cj0 = fim.covariance[0][0] * starJac[0]! + fim.covariance[0][1] * starJac[1]!;
      const cj1 = fim.covariance[1][0] * starJac[0]! + fim.covariance[1][1] * starJac[1]!;
      const scaleTan = Math.sqrt(2 * dc) / epSdStar;
      const dtx = scaleTan * cj0;
      const dty = scaleTan * cj1;
      for (const sign of [-1, 1] as const) {
        const cx = opt.theta[0] + sign * dtx;
        const cy = opt.theta[1] + sign * dty;
        tangentMarkers.push({ pt: [cx, cy], color: '#4f46e5', shape: 'circle' });
        tangentPolylines.push({
          points: [
            [cx - perpUnit[0] * lineHalf, cy - perpUnit[1] * lineHalf],
            [cx + perpUnit[0] * lineHalf, cy + perpUnit[1] * lineHalf],
          ],
          color: '#4f46e5',
          width: 1.5,
          dashed: true,
        });
      }
    }

    const [l1, l2] = fim.eigen.eigenvalues;
    const [v1, v2] = fim.eigen.eigenvectors;

    const arrows: ArrowLayer[] = [
      ...(fim.status === 'singular'
        ? []
        : [
            {
              from: opt.theta,
              to: [
                opt.theta[0] + v1[0] * Math.sqrt((2 * dc) / l1),
                opt.theta[1] + v1[1] * Math.sqrt((2 * dc) / l1),
              ] as const,
              color: '#0f172a',
              width: 1.7,
            },
            {
              from: opt.theta,
              to: [
                opt.theta[0] + v2[0] * Math.sqrt((2 * dc) / l2),
                opt.theta[1] + v2[1] * Math.sqrt((2 * dc) / l2),
              ] as const,
              color: '#2563eb',
              width: 1.7,
            },
          ]),
      ...(jNorm > 1e-12
        ? [
            {
              from: opt.theta,
              to: [
                opt.theta[0] + jUnit[0] * arrowLen,
                opt.theta[1] + jUnit[1] * arrowLen,
              ] as const,
              color: '#4f46e5',
              width: 2.6,
              head: true,
            },
          ]
        : []),
    ];

    const polylines: PolylineLayer[] = [
      ...tangentPolylines,
      ...(fimEllipse.length > 0 ? [{ points: fimEllipse, color: '#db2777', width: 2.2 }] : []),
    ];

    const decompYMax = Math.max(0.06, ...decomp.epistemicStd) * 1.18;

    return {
      opt,
      grid,
      contours,
      fim,
      deltaBand,
      decomp,
      starBand,
      starDecomp,
      starJac,
      jNorm,
      arrows,
      polylines,
      tangentMarkers,
      decompYMax,
    };
  }, [model, obsT, obsData, sigma, bounds, confidence, clampedTStar]);

  const activeStep = STEP_META[step];
  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';
  const sloppyPct = Math.round((data.starDecomp.sloppyVarianceShare[0] ?? 0) * 100);
  const [domLo, domHi] = model.inputDomain;

  const marginalCurves = useMemo<MarginalCurvesConfig>(
    () => ({
      curvesX: [
        {
          id: 'fim',
          points: buildGaussianMarginal(data.opt.theta[0], data.fim.marginalStd[0], bounds[0]),
          color: '#db2777',
          width: 1.75,
          fillOpacity: 0.14,
        },
      ],
      curvesY: [
        {
          id: 'fim',
          points: buildGaussianMarginal(data.opt.theta[1], data.fim.marginalStd[1], bounds[1]),
          color: '#db2777',
          width: 1.75,
          fillOpacity: 0.14,
        },
      ],
      title: 'Marginals',
      subtitle: 'peak = 1',
    }),
    [data.opt.theta, data.fim.marginalStd, bounds],
  );

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Guided Derivation + Metrics (left) & Stiff vs. Sloppy Variance Decomposition (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <h2>1B · Delta Method: Forward Uncertainty Propagation</h2>

              <div className="m1-controls-bar">
                <div className="chip-group" role="group" aria-label="Delta method derivation steps">
                  {(
                    [
                      [1, '1. Why Linearize?'],
                      [2, '2. Link to FIM'],
                      [3, '3. Stiff vs. Sloppy'],
                      [4, '4. Conf. vs. Pred.'],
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
                    onClick={() => setStep((s) => (s === 4 ? 1 : ((s + 1) as DeltaStep)))}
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
                    Grad. <MathFormula tex="\|\mathbf{j}(t^*)\|" />
                  </span>
                  <span className="metric-value">{data.jNorm.toFixed(2)}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">
                    Epistemic <MathFormula tex="\sigma_{\mathrm{epi}}" />
                  </span>
                  <span className="metric-value">{data.starBand.epistemicStd[0]!.toFixed(3)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Total <MathFormula tex="\sigma_{\mathrm{pred}}" />
                  </span>
                  <span className="metric-value">{data.starBand.totalStd[0]!.toFixed(3)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Sloppy Share</span>
                  <span className="metric-value">{sloppyPct}%</span>
                </div>
              </div>
            </div>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Epistemic Uncertainty Decomposition vs. <MathFormula tex="t" />
                </span>
              </div>
              <p className="viz-card-desc">
                Total <MathFormula tex="\sigma_{\mathrm{epi}}(t)" /> splits into sloppy (
                <MathFormula tex="\mathbf{v}_2" />) and stiff (<MathFormula tex="\mathbf{v}_1" />)
                contributions—pinching near data anchors (orange dots) and flaring in extrapolation.
              </p>
              <div className="viz-plot-host">
                <LineChartPlot
                  height={220}
                  xDomain={model.inputDomain}
                  yDomain={[0, data.decompYMax]}
                  xLabel="t"
                  yLabel="Epistemic std"
                  vLines={[
                    {
                      x: clampedTStar,
                      color: '#4f46e5',
                      dashed: true,
                      label: `t*=${clampedTStar.toFixed(2)}`,
                    },
                  ]}
                  scatters={[
                    {
                      x: obsT,
                      y: obsT.map(() => 0),
                      color: '#c2410c',
                      radius: 4.0,
                      opacity: 0.9,
                    },
                  ]}
                  lines={[
                    {
                      x: data.decomp.tEval,
                      y: data.decomp.epistemicStd,
                      color: '#db2777',
                      width: 2.35,
                    },
                    {
                      x: data.decomp.tEval,
                      y: data.decomp.sloppyStd,
                      color: '#2563eb',
                      width: 2.0,
                    },
                    {
                      x: data.decomp.tEval,
                      y: data.decomp.stiffStd,
                      color: '#0f172a',
                      width: 1.75,
                      dashed: true,
                    },
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#db2777" />
                  Total <MathFormula tex="\sigma_{\mathrm{epi}}" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#2563eb" />
                  Sloppy <MathFormula tex="\mathbf{v}_2" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#0f172a" />
                  Stiff <MathFormula tex="\mathbf{v}_1" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#4f46e5" />
                  Probe <MathFormula tex="t^*" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#c2410c' }} />
                  Data <MathFormula tex="t_m" />
                </span>
              </div>
            </figure>
          </div>

          {/* Bottom row: Parameter Space Sensitivity (left) & Input-Output Band (right) */}
          <div className="ws-grid-2 m1-bottom-row is-tall">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Parameter Space: FIM Ellipse &amp; Prediction Gradient{' '}
                  <MathFormula tex="\mathbf{j}(t^*)" />
                </span>
              </div>
              <p className="viz-card-desc">
                Scrub <MathFormula tex="t^*" /> to rotate <MathFormula tex="\mathbf{j}(t^*)" />{' '}
                (indigo arrow); dashed tangents bracket the FIM projection, while top &amp; right
                strips show 1-D FIM marginals.
              </p>
              <div className="viz-plot-host">
                <CostLandscapePlot
                  costGrid={data.grid}
                  contours={data.contours}
                  bounds={bounds}
                  xLabel={p0Sym}
                  yLabel={p1Sym}
                  optimum={data.opt.theta}
                  secondaryMarkers={data.tangentMarkers}
                  showFold={Boolean(model.exchangeSymmetric)}
                  polylines={data.polylines}
                  arrows={data.arrows}
                  marginalCurves={marginalCurves}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#db2777" />
                  FIM ellipse
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="arrow" color="#4f46e5" />
                  <MathFormula tex="\mathbf{j}(t^*)" /> dir.
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#4f46e5" />
                  ± Tangents <MathFormula tex="\perp\mathbf{j}" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f172a" />
                  <MathFormula tex="\mathbf{v}_1" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#2563eb" />
                  <MathFormula tex="\mathbf{v}_2" />
                </span>
              </div>
            </figure>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Input–Output Space: Epistemic Confidence vs. Total Prediction Band
                </span>
              </div>
              <p className="viz-card-desc">
                Inner pink band bounds the true noiseless curve <MathFormula tex="f(t;\theta^*)" />;
                outer blue band adds observation scatter <MathFormula tex="\sigma" /> for new data.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={model.inputDomain}
                  height={374}
                  bands={[
                    ...(showPredBand
                      ? [
                          {
                            t: data.deltaBand.tEval,
                            lower: data.deltaBand.predLower,
                            upper: data.deltaBand.predUpper,
                            color: '#356ba3',
                            opacity: 0.17,
                          },
                        ]
                      : []),
                    {
                      t: data.deltaBand.tEval,
                      lower: data.deltaBand.confLower,
                      upper: data.deltaBand.confUpper,
                      color: '#db2777',
                      opacity: 0.34,
                    },
                  ]}
                  curves={[
                    {
                      t: data.deltaBand.tEval,
                      y: data.deltaBand.mean,
                      color: '#0f766e',
                      width: 2.3,
                    },
                  ]}
                  points={[{ t: obsT, y: obsData, sigma, color: '#c2410c', radius: 4.1 }]}
                  verticalLine={{
                    x: clampedTStar,
                    color: '#4f46e5',
                    label: `t*=${clampedTStar.toFixed(2)}`,
                  }}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f766e" />
                  Best fit
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#db2777' }} />
                  Confidence (epi.)
                </span>
                {showPredBand ? (
                  <span className="viz-legend-item">
                    <span className="swatch-band" style={{ background: '#356ba3' }} />
                    Prediction (+<MathFormula tex="\sigma" />)
                  </span>
                ) : null}
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#4f46e5" />
                  Probe <MathFormula tex="t^*" />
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
              setStep(1);
              setShowPredBand(true);
            }}
            selectId="m2-delta-model"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>Delta Method Controls</span>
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
                Query <MathFormula tex="t^*" />
              </span>
              <input
                type="range"
                min={domLo}
                max={domHi}
                step={0.05}
                value={clampedTStar}
                onChange={(e) => setTStar(Number(e.target.value))}
              />
              <span className="slider-val">{clampedTStar.toFixed(2)}</span>
            </label>

            <div className="chip-group" role="group" aria-label="Query presets">
              <button
                type="button"
                className="chip-btn"
                onClick={() => setTStar(obsT[1]!)}
                title="Jump to middle observed anchor point"
              >
                Anchor <MathFormula tex="t_2" />
              </button>
              <button
                type="button"
                className="chip-btn"
                onClick={() => setTStar(0.5 * (obsT[1]! + obsT[2]!))}
                title="Jump between data points"
              >
                Interp.
              </button>
              <button
                type="button"
                className="chip-btn"
                onClick={() => setTStar(domHi - 0.05 * (domHi - domLo))}
                title="Jump into extrapolation zone"
              >
                Extrap.
              </button>
            </div>

            <label className="toggle-row">
              <span>
                Total prediction band (+<MathFormula tex="\sigma" />)
              </span>
              <input
                type="checkbox"
                checked={showPredBand}
                onChange={(e) => setShowPredBand(e.target.checked)}
              />
            </label>
          </div>
        </aside>
      </div>
    </section>
  );
}
