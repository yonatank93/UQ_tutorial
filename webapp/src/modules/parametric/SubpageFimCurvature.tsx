import { useCallback, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import type {
  ArrowLayer,
  CostPlotPanZoom,
  MarginalCurveSeries,
  MarginalCurvesConfig,
  PolylineLayer,
} from '../../components/views/CostLandscapePlot';
import { FimWidthComparePlot } from '../../components/views/FimWidthComparePlot';
import { LineChartPlot } from '../../components/views/LineChartPlot';
import {
  buildDefaultContourLevels,
  chainContourSegments,
  computeFimAnalysis,
  computeFimEllipse,
  computePrincipalAxisSlices,
  extractContours,
  fimDeltaCostThreshold,
  findBestFit,
  sampleCostGrid,
} from '../../math';
import type { Bounds, ModelDefinition, ParameterizationMode } from '../../math';
import { buildGaussianMarginal } from './marginalUtils';

export interface ParametricSharedProps {
  readonly baseModel: ModelDefinition;
  readonly model: ModelDefinition;
  readonly paramMode: ParameterizationMode;
  readonly bounds: readonly [Bounds, Bounds];
  readonly sigmaScale: number;
  readonly confidence: number;
  readonly onSelectModel: (id: string) => void;
  readonly onSetParameterization: (mode: ParameterizationMode) => void;
  readonly onSetParameterBound: (axis: 0 | 1, end: 'min' | 'max', value: number) => void;
  readonly onResetParameterBounds: () => void;
  readonly onSetSigmaScale: (scale: number) => void;
  readonly onSetConfidence: (conf: number) => void;
  readonly onResetAll: () => void;
}

type FimStep = 1 | 2 | 3 | 4;

const STEP_META: Readonly<
  Record<FimStep, { readonly tex: string; readonly copy: ReactNode }>
> = {
  1: {
    tex: 'L(\\boldsymbol{\\theta}) = \\tfrac{1}{2}\\sum_i r_i(\\boldsymbol{\\theta})^2 = -\\ln p(\\mathbf{y}\\mid\\boldsymbol{\\theta}) + \\text{const}, \\qquad \\Delta L(\\boldsymbol{\\theta}) = L(\\boldsymbol{\\theta}) - L(\\hat{\\boldsymbol{\\theta}})',
    copy: (
      <>
        Under Gaussian noise with whitened residuals{' '}
        <MathFormula tex="r_i = (f(t_i;\boldsymbol{\theta}) - y_i)/\sigma_i" />, the least-squares
        loss <MathFormula tex="L(\boldsymbol{\theta})" /> equals the negative log-likelihood. A
        joint <MathFormula tex="(1-\alpha)" /> ellipse corresponds to{' '}
        <MathFormula tex="\Delta L_{1-\alpha} = \tfrac{1}{2}\chi^2_{2,1-\alpha} = -\ln\alpha" />.
      </>
    ),
  },
  2: {
    tex: '\\Delta L(\\hat{\\boldsymbol{\\theta}} + \\delta\\boldsymbol{\\theta}) \\approx \\tfrac{1}{2}\\delta\\boldsymbol{\\theta}^T \\mathcal{I}(\\hat{\\boldsymbol{\\theta}})\\,\\delta\\boldsymbol{\\theta} \\le \\Delta L_{1-\\alpha}, \\qquad \\mathcal{I} = J_r^T J_r',
    copy: (
      <>
        Linearizing <MathFormula tex="\mathbf{r}(\boldsymbol{\theta})" /> around{' '}
        <MathFormula tex="\hat{\boldsymbol{\theta}}" /> approximates the loss bowl by a quadratic
        with Fisher Information <MathFormula tex="\mathcal{I}" />. Raise{' '}
        <MathFormula tex="\sigma\times" /> on <strong>Rational</strong> to watch the exact
        nonlinear banana peel away from the pink FIM ellipse.
      </>
    ),
  },
  3: {
    tex: '\\mathcal{I}\\,\\mathbf{v}_k = \\lambda_k \\mathbf{v}_k, \\qquad a_k = \\sqrt{\\frac{2\\Delta L}{\\lambda_k}}, \\qquad \\kappa = \\frac{\\lambda_1}{\\lambda_2}',
    copy: (
      <>
        Eigenvectors align the ellipse axes: large <MathFormula tex="\lambda_1" /> pins down the{' '}
        <strong>stiff</strong> direction <MathFormula tex="\mathbf{v}_1" />, while tiny{' '}
        <MathFormula tex="\lambda_2" /> stretches the <strong>sloppy</strong> axis{' '}
        <MathFormula tex="\mathbf{v}_2" /> (bottom-right compares exact loss slices{' '}
        <MathFormula tex="\Delta L(u)" /> against <MathFormula tex="\tfrac{1}{2}u^2" />).
      </>
    ),
  },
  4: {
    tex: '\\sigma_{\\mathrm{cond},i} = \\frac{1}{\\sqrt{\\mathcal{I}_{ii}}} \\le \\sigma_{\\mathrm{marg},i} = \\sqrt{(\\mathcal{I}^{-1})_{ii}} = \\frac{\\sigma_{\\mathrm{cond},i}}{\\sqrt{1-\\rho^2}}, \\quad \\rho = -\\frac{\\mathcal{I}_{12}}{\\sqrt{\\mathcal{I}_{11}\\mathcal{I}_{22}}}',
    copy: (
      <>
        Here <MathFormula tex="\rho" /> is the local correlation between{' '}
        <MathFormula tex="\hat{\theta}_1" /> and <MathFormula tex="\hat{\theta}_2" />. Fixing{' '}
        <MathFormula tex="\theta_2" /> gives the tight purple <strong>conditional</strong> chord;
        letting <MathFormula tex="\theta_2" /> trade off reaches the amber{' '}
        <strong>marginalized</strong> tangents, inflating uncertainty by{' '}
        <MathFormula tex="1/\sqrt{1-\rho^2}" />.
      </>
    ),
  },
};

function formatCompact(v: number): string {
  if (!Number.isFinite(v)) return '∞';
  if (v >= 1000) return v.toExponential(1);
  if (v >= 100) return v.toFixed(0);
  if (v >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

export function SubpageFimCurvature({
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
  const [step, setStep] = useState<FimStep>(1);
  const [showExactLevel, setShowExactLevel] = useState(true);
  const [showCondMargBox, setShowCondMargBox] = useState(false);
  const [viewBounds, setViewBounds] = useState<readonly [Bounds, Bounds] | null>(null);

  useEffect(() => {
    setViewBounds(null);
  }, [model.id, paramMode, bounds]);

  const obsT = model.defaultObservationPoints;
  const obsData = model.defaultData;
  const sigma = useMemo(() => model.defaultSigma.map((s) => s * sigmaScale), [model, sigmaScale]);

  const handleZoomAt = useCallback(
    (factor: number, anchor: readonly [number, number]) => {
      setViewBounds((prev) => {
        const cur = prev ?? bounds;
        const [bx, by] = cur;
        const fullW = bounds[0][1] - bounds[0][0];
        const fullH = bounds[1][1] - bounds[1][0];
        const nextW = Math.min(fullW, Math.max(fullW * 0.08, (bx[1] - bx[0]) * factor));
        const nextH = Math.min(fullH, Math.max(fullH * 0.08, (by[1] - by[0]) * factor));
        const fx = (anchor[0] - bx[0]) / Math.max(bx[1] - bx[0], 1e-9);
        const fy = (anchor[1] - by[0]) / Math.max(by[1] - by[0], 1e-9);
        let nx0 = anchor[0] - fx * nextW;
        let nx1 = nx0 + nextW;
        let ny0 = anchor[1] - fy * nextH;
        let ny1 = ny0 + nextH;
        if (nx0 < bounds[0][0]) {
          nx1 += bounds[0][0] - nx0;
          nx0 = bounds[0][0];
        }
        if (nx1 > bounds[0][1]) {
          nx0 -= nx1 - bounds[0][1];
          nx1 = bounds[0][1];
        }
        if (ny0 < bounds[1][0]) {
          ny1 += bounds[1][0] - ny0;
          ny0 = bounds[1][0];
        }
        if (ny1 > bounds[1][1]) {
          ny0 -= ny1 - bounds[1][1];
          ny1 = bounds[1][1];
        }
        return [
          [Math.max(bounds[0][0], nx0), Math.min(bounds[0][1], nx1)],
          [Math.max(bounds[1][0], ny0), Math.min(bounds[1][1], ny1)],
        ] as const;
      });
    },
    [bounds],
  );

  const handlePanBy = useCallback(
    (dx: number, dy: number) => {
      setViewBounds((prev) => {
        if (!prev) return prev;
        const [bx, by] = prev;
        const w = bx[1] - bx[0];
        const h = by[1] - by[0];
        let nx0 = bx[0] + dx;
        let ny0 = by[0] + dy;
        nx0 = Math.max(bounds[0][0], Math.min(bounds[0][1] - w, nx0));
        ny0 = Math.max(bounds[1][0], Math.min(bounds[1][1] - h, ny0));
        return [
          [nx0, nx0 + w],
          [ny0, ny0 + h],
        ] as const;
      });
    },
    [bounds],
  );

  const panZoom = useMemo<CostPlotPanZoom>(
    () => ({
      enabled: true,
      onZoomAt: handleZoomAt,
      onPanBy: handlePanBy,
      onReset: () => setViewBounds(null),
    }),
    [handleZoomAt, handlePanBy],
  );

  const activeBounds = viewBounds ?? bounds;

  const data = useMemo(() => {
    const opt = findBestFit(model, obsT, obsData, sigma, bounds);
    const domainGrid = sampleCostGrid(model, bounds, obsT, obsData, sigma, 64);
    const grid = viewBounds
      ? sampleCostGrid(model, viewBounds, obsT, obsData, sigma, 64)
      : domainGrid;
    const contours = extractContours(grid, buildDefaultContourLevels(domainGrid, 7));
    const fim = computeFimAnalysis(model, opt.theta, obsT, sigma);
    const dc = fimDeltaCostThreshold(confidence, 2);
    const fimEllipse = computeFimEllipse(opt.theta, fim.fim, dc, 140);
    const exactContour = extractContours(grid, [opt.cost + dc])[0];
    const exactPolylines = exactContour
      ? chainContourSegments(exactContour.segments).map((pts) => ({
          points: pts,
          color: '#0f766e',
          width: 2.2,
          dashed: true,
        }))
      : [];

    const [l1, l2] = fim.eigen.eigenvalues;
    const [v1, v2] = fim.eigen.eigenvectors;
    const principalStd: readonly [number, number] = [
      l1 > 1e-10 ? 1 / Math.sqrt(l1) : Infinity,
      l2 > 1e-10 ? 1 / Math.sqrt(l2) : Infinity,
    ];

    const arrows: ArrowLayer[] =
      fim.status === 'singular'
        ? []
        : [
            {
              from: opt.theta,
              to: [
                opt.theta[0] + v1[0] * Math.sqrt((2 * dc) / l1),
                opt.theta[1] + v1[1] * Math.sqrt((2 * dc) / l1),
              ],
              color: '#0f172a',
              width: 2.4,
            },
            {
              from: opt.theta,
              to: [
                opt.theta[0] + v2[0] * Math.sqrt((2 * dc) / l2),
                opt.theta[1] + v2[1] * Math.sqrt((2 * dc) / l2),
              ],
              color: '#2563eb',
              width: 2.4,
            },
          ];

    // Conditional cross-chords vs. Marginalized tangent box at the active Delta C level
    const scaleFactor = Math.sqrt(2 * dc);
    const condMargPolylines: PolylineLayer[] = [];
    if (fim.status !== 'singular') {
      const c0 = scaleFactor * fim.conditionalStd[0];
      const c1 = scaleFactor * fim.conditionalStd[1];
      const m0 = scaleFactor * fim.marginalStd[0];
      const m1 = scaleFactor * fim.marginalStd[1];
      const [ox, oy] = opt.theta;
      if (Number.isFinite(c0)) {
        condMargPolylines.push({
          points: [
            [ox - c0, oy],
            [ox + c0, oy],
          ],
          color: '#8b5cf6',
          width: 2.1,
        });
      }
      if (Number.isFinite(c1)) {
        condMargPolylines.push({
          points: [
            [ox, oy - c1],
            [ox, oy + c1],
          ],
          color: '#8b5cf6',
          width: 2.1,
        });
      }
      if (Number.isFinite(m0) && Number.isFinite(m1)) {
        condMargPolylines.push({
          points: [
            [ox - m0, oy - m1],
            [ox + m0, oy - m1],
            [ox + m0, oy + m1],
            [ox - m0, oy + m1],
            [ox - m0, oy - m1],
          ],
          color: '#d97706',
          width: 1.55,
          dashed: true,
        });
      }
    }

    const slices = computePrincipalAxisSlices(model, opt.theta, fim, obsT, obsData, sigma, 3.0, 91);
    const sliceYMax = Math.max(5.2, dc * 1.65);

    return {
      opt,
      domainGrid,
      grid,
      contours,
      fim,
      dc,
      fimEllipse,
      exactPolylines,
      principalStd,
      arrows,
      condMargPolylines,
      slices,
      sliceYMax,
    };
  }, [model, obsT, obsData, sigma, bounds, viewBounds, confidence]);

  const showGeometryOverlay = showCondMargBox || step === 4;
  const activeStep = STEP_META[step];
  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';

  const paramPolylines: PolylineLayer[] = [
    ...(showExactLevel ? data.exactPolylines : []),
    ...(showGeometryOverlay ? data.condMargPolylines : []),
    ...(data.fimEllipse.length > 0
      ? [{ points: data.fimEllipse, color: '#db2777', width: 2.35 }]
      : []),
  ];

  const marginalCurves = useMemo<MarginalCurvesConfig>(() => {
    const curvesX: MarginalCurveSeries[] = [
      {
        id: 'fim-marg',
        points: buildGaussianMarginal(data.opt.theta[0], data.fim.marginalStd[0], activeBounds[0]),
        color: '#db2777',
        width: 1.75,
        fillOpacity: 0.13,
      },
    ];
    const curvesY: MarginalCurveSeries[] = [
      {
        id: 'fim-marg',
        points: buildGaussianMarginal(data.opt.theta[1], data.fim.marginalStd[1], activeBounds[1]),
        color: '#db2777',
        width: 1.75,
        fillOpacity: 0.13,
      },
    ];
    if (showGeometryOverlay) {
      curvesX.push({
        id: 'fim-cond',
        points: buildGaussianMarginal(data.opt.theta[0], data.fim.conditionalStd[0], activeBounds[0]),
        color: '#8b5cf6',
        width: 1.6,
        dashArray: '4 3',
      });
      curvesY.push({
        id: 'fim-cond',
        points: buildGaussianMarginal(data.opt.theta[1], data.fim.conditionalStd[1], activeBounds[1]),
        color: '#8b5cf6',
        width: 1.6,
        dashArray: '4 3',
      });
    }
    return {
      curvesX,
      curvesY,
      title: 'Marginals',
      subtitle: 'peak = 1',
    };
  }, [data.opt.theta, data.fim.marginalStd, data.fim.conditionalStd, activeBounds, showGeometryOverlay]);

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Guided Derivation + Metrics (left) & Conditional vs. Marginalized Widths (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <div className="ws-header">
                <h2>1A · Fisher Information &amp; Local Curvature</h2>
                <span
                  className={`status-pill ${
                    data.fim.status === 'well-conditioned'
                      ? 'is-ok'
                      : data.fim.status === 'ill-conditioned'
                        ? 'is-warn'
                        : 'is-bad'
                  }`}
                >
                  {data.fim.status} · κ = {formatCompact(data.fim.conditionNumber)}
                </span>
              </div>

              <div className="m1-controls-bar">
                <div className="chip-group" role="group" aria-label="FIM derivation steps">
                  {(
                    [
                      [1, '1. Loss & ΔL'],
                      [2, '2. Quadratic Bowl'],
                      [3, '3. Stiff vs. Sloppy'],
                      [4, '4. Cond. vs. Marginal'],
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
                    onClick={() => setStep((s) => (s === 4 ? 1 : ((s + 1) as FimStep)))}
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
                    Stiff <MathFormula tex="\lambda_1" /> / Sloppy <MathFormula tex="\lambda_2" />
                  </span>
                  <span className="metric-value">
                    {formatCompact(data.fim.eigen.eigenvalues[0])} /{' '}
                    {formatCompact(data.fim.eigen.eigenvalues[1])}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Correlation <MathFormula tex="\rho_{12}" />
                  </span>
                  <span className="metric-value">{data.fim.correlation.toFixed(2)}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">
                    Inflation <MathFormula tex="1/\sqrt{1-\rho^2}" />
                  </span>
                  <span className="metric-value">
                    {Math.abs(data.fim.correlation) < 0.9999
                      ? `${(1 / Math.sqrt(1 - data.fim.correlation ** 2)).toFixed(2)}×`
                      : '∞'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Joint <MathFormula tex="\Delta L" /> ({Math.round(confidence * 100)}%)
                  </span>
                  <span className="metric-value">{data.dc.toFixed(3)}</span>
                </div>
              </div>
            </div>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Conditional vs. Marginalized &amp; Principal <MathFormula tex="1\sigma" /> Widths
                </span>
              </div>
              <p className="viz-card-desc">
                Parameter correlation inflates marginalized{' '}
                <MathFormula tex="\sqrt{(\mathcal{I}^{-1})_{ii}}" /> above conditional{' '}
                <MathFormula tex="1/\sqrt{\mathcal{I}_{ii}}" />; principal axes isolate stiff vs.
                sloppy scales.
              </p>
              <div className="viz-plot-host">
                <FimWidthComparePlot
                  paramLabels={[p0Sym, p1Sym]}
                  conditionalStd={data.fim.conditionalStd}
                  marginalStd={data.fim.marginalStd}
                  principalStd={data.principalStd}
                  isSingular={data.fim.status === 'singular'}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#8b5cf6', opacity: 0.85 }} />
                  Conditional
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#d97706', opacity: 0.85 }} />
                  Marginalized
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#0f172a', opacity: 0.85 }} />
                  Stiff <MathFormula tex="\mathbf{v}_1" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#2563eb', opacity: 0.85 }} />
                  Sloppy <MathFormula tex="\mathbf{v}_2" />
                </span>
              </div>
            </figure>
          </div>

          {/* Bottom row: Parameter Space (left) & 1-D Curvature Slice Test (right) */}
          <div className="ws-grid-2 m1-bottom-row is-tall">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Parameter Space: FIM Ellipse vs. Exact Nonlinear <MathFormula tex="\Delta L" />
                </span>
              </div>
              <p className="viz-card-desc">
                Pink FIM ellipse approximates dashed teal exact{' '}
                <MathFormula tex="\Delta L" /> near <MathFormula tex="\hat{\boldsymbol{\theta}}" />;
                margins show 1-D FIM densities. Scroll to zoom or drag to pan.
              </p>
              <div className="viz-plot-host">
                <CostLandscapePlot
                  costGrid={data.grid}
                  contours={data.contours}
                  bounds={activeBounds}
                  costRange={[data.domainGrid.minCost, data.domainGrid.maxCost]}
                  xLabel={p0Sym}
                  yLabel={p1Sym}
                  optimum={data.opt.theta}
                  showFold={Boolean(model.exchangeSymmetric)}
                  polylines={paramPolylines}
                  arrows={data.arrows}
                  marginalCurves={marginalCurves}
                  panZoom={panZoom}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#db2777" />
                  FIM ellipse
                </span>
                {showExactLevel ? (
                  <span className="viz-legend-item">
                    <LegendSwatch kind="dashed" color="#0f766e" />
                    Exact <MathFormula tex="\Delta L" />
                  </span>
                ) : null}
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f172a" />
                  Stiff <MathFormula tex="\mathbf{v}_1" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#2563eb" />
                  Sloppy <MathFormula tex="\mathbf{v}_2" />
                </span>
                {showGeometryOverlay ? (
                  <>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="solid" color="#8b5cf6" />
                      Cond.
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="dashed" color="#d97706" />
                      Marg. box
                    </span>
                  </>
                ) : null}
              </div>
            </figure>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  1-D Curvature Test Along Stiff (<MathFormula tex="\mathbf{v}_1" />) &amp; Sloppy
                  (<MathFormula tex="\mathbf{v}_2" />) Axes
                </span>
              </div>
              <p className="viz-card-desc">
                In standardized local units <MathFormula tex="u = s\sqrt{\lambda_k}" />, FIM
                predicts <MathFormula tex="\tfrac{1}{2}u^2" /> for both axes—deviations reveal
                nonlinear skewness and boundaries.
              </p>
              <div className="viz-plot-host">
                <LineChartPlot
                  height={374}
                  xDomain={[-3, 3]}
                  yDomain={[0, data.sliceYMax]}
                  xLabel="Local eigen-axis step u (FIM σ units)"
                  yLabel="ΔL(u)"
                  hLines={[
                    {
                      y: data.dc,
                      color: '#db2777',
                      dashed: true,
                      label: `${Math.round(confidence * 100)}% ΔL = ${data.dc.toFixed(2)}`,
                    },
                  ]}
                  vLines={[{ x: 0, color: '#94a3b8', dashed: true }]}
                  lines={[
                    {
                      x: data.slices.uGrid,
                      y: data.slices.quadraticDeltaCost,
                      color: '#64748b',
                      width: 1.8,
                      dashed: true,
                    },
                    {
                      x: data.slices.uGrid,
                      y: data.slices.stiffDeltaCost,
                      color: '#0f172a',
                      width: 2.3,
                    },
                    {
                      x: data.slices.uGrid,
                      y: data.slices.sloppyDeltaCost,
                      color: '#2563eb',
                      width: 2.3,
                    },
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#64748b" />
                  FIM <MathFormula tex="\tfrac{1}{2}u^2" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f172a" />
                  Exact along <MathFormula tex="\mathbf{v}_1" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#2563eb" />
                  Exact along <MathFormula tex="\mathbf{v}_2" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#db2777" />
                  <MathFormula tex="\Delta L" /> threshold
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
              setShowExactLevel(true);
              setShowCondMargBox(false);
              setViewBounds(null);
            }}
            selectId="m2-fim-model"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>Local Curvature Controls</span>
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

            <label className="toggle-row">
              <span>
                Exact nonlinear <MathFormula tex="\Delta L" /> contour
              </span>
              <input
                type="checkbox"
                checked={showExactLevel}
                onChange={(e) => setShowExactLevel(e.target.checked)}
              />
            </label>

            <label className="toggle-row">
              <span>Conditional / marginal box</span>
              <input
                type="checkbox"
                checked={showGeometryOverlay}
                onChange={(e) => {
                  const checked = e.target.checked;
                  setShowCondMargBox(checked);
                  if (!checked && step === 4) setStep(3);
                }}
              />
            </label>

            {viewBounds ? (
              <button
                type="button"
                className="secondary-btn"
                onClick={() => setViewBounds(null)}
              >
                Reset Parameter Zoom
              </button>
            ) : null}
          </div>
        </aside>
      </div>
    </section>
  );
}
