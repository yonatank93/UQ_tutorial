import { useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  computeDeltaMethodBand,
  computeFimAnalysis,
  findBestFit,
  makeBootstrapDataset,
  runBootstrap,
} from '../../math';
import type { BootstrapKind, BootstrapRegime, BootstrapResult } from '../../math';
import type { ParametricSharedProps } from './SubpageFimCurvature';

const REGIME_META: Readonly<
  Record<BootstrapRegime, { readonly label: string; readonly tex: string; readonly copy: ReactNode }>
> = {
  'well-specified': {
    label: '1. Well-Spec.',
    tex: 'y_m = f(t_m;\\boldsymbol{\\theta}^*) + \\epsilon_m, \\qquad \\epsilon_m \\overset{\\text{i.i.d.}}{\\sim} \\mathcal{N}(0,\\sigma^2)',
    copy: (
      <>
        <strong>Baseline:</strong> Model form and i.i.d. Gaussian noise hold. FIM/Delta,
        Parametric, Residual, and Pairs Bootstrap all agree closely and cover the true curve.
      </>
    ),
  },
  misspecified: {
    label: '2. Inadequacy',
    tex: 'y_m = f(t_m;\\boldsymbol{\\theta}^*) + \\delta(t_m) + \\epsilon_m, \\qquad f_{\\mathrm{true}} \\notin \\mathcal{M}',
    copy: (
      <>
        <strong>Structural Bias (Module 1 Sec. 3):</strong> Parametric &amp; FIM ignore residuals
        and stay dangerously narrow. Residual &amp; Pairs widen from unmodeled{' '}
        <MathFormula tex="\delta(t)" />—<strong>but cannot cure bias</strong>: raise{' '}
        <MathFormula tex="M" /> and even Pairs shrinks around the biased projection instead of
        covering <MathFormula tex="f_{\mathrm{true}}" />!
      </>
    ),
  },
  heteroscedastic: {
    label: '3. Heterosced.',
    tex: '\\epsilon_m \\sim \\mathcal{N}\\big(0,\\,\\sigma(t_m)^2\\big), \\qquad \\sigma(t) \\text{ grows with } t',
    copy: (
      <>
        <strong>Breaks Identically Distributed:</strong> Parametric assumes constant{' '}
        <MathFormula tex="\sigma" />, and <strong>Residual smears</strong> noisy right-side errors
        onto the quiet left (click <strong>Resid.</strong> below to see!). <strong>Pairs</strong>{' '}
        keeps each <MathFormula tex="(t_m, y_m)" /> locked to its local variance—tight left, wide
        right.
      </>
    ),
  },
  'heavy-tailed': {
    label: '4. Heavy-Tail',
    tex: '\\epsilon_m \\sim (1-p)\\,\\mathcal{N}(0,\\sigma^2) + p\\,\\mathcal{N}\\big(0,(4.4\\sigma)^2\\big)',
    copy: (
      <>
        <strong>Breaks Gaussianity (still i.i.d.):</strong> FIM &amp; Parametric assume light tails
        and miss outlier-driven fit volatility. <strong>Both Residual &amp; Pairs survive</strong>{' '}
        because they resample real empirical errors—including the actual outlier shocks!
      </>
    ),
  },
  correlated: {
    label: '5. Correlated',
    tex: '\\epsilon_m = \\rho\\,\\epsilon_{m-1} + \\sqrt{1-\\rho^2}\\,\\eta_m, \\qquad \\rho = 0.85,\\; M_{\\mathrm{eff}} \\ll M',
    copy: (
      <>
        <strong>Breaks Independence:</strong> Adjacent errors drift together, slashing{' '}
        <MathFormula tex="M_{\mathrm{eff}}" />. Pointwise resampling—<strong>Parametric, Residual,
        AND Pairs</strong>—destroys serial correlation, so <strong>all three turn overconfident</strong>!
        Correlated data may be mitigated by <em>block bootstrapping</em> (resampling contiguous
        chunks instead of single points).
      </>
    ),
  },
};

const REGIME_ORDER: readonly BootstrapRegime[] = [
  'well-specified',
  'misspecified',
  'heteroscedastic',
  'heavy-tailed',
  'correlated',
];

const METHOD_META: Readonly<
  Record<
    BootstrapKind,
    {
      readonly shortLabel: string;
      readonly fullTitle: string;
      readonly color: string;
      readonly desc: ReactNode;
    }
  >
> = {
  parametric: {
    shortLabel: 'Param.',
    fullTitle: 'Parametric Bootstrap',
    color: '#db2777',
    desc: (
      <>
        Adds fresh nominal Gaussian <MathFormula tex="\mathcal{N}(0,\sigma^2)" /> draws around{' '}
        <MathFormula tex="\hat{y}" />—ignoring actual residuals, so it stays blind to bias,
        fanning variance, outliers, and correlation.
      </>
    ),
  },
  residual: {
    shortLabel: 'Resid.',
    fullTitle: 'Residual Bootstrap',
    color: '#d97706',
    desc: (
      <>
        Draws single observed residuals <MathFormula tex="e^*_k" /> independently onto{' '}
        <MathFormula tex="\hat{y}" />—captures heavy tails, but smears heteroscedastic variance
        and destroys serial correlation.
      </>
    ),
  },
  pairs: {
    shortLabel: 'Pairs',
    fullTitle: 'Pairs (Case) Bootstrap',
    color: '#0f766e',
    desc: (
      <>
        Draws original <MathFormula tex="(t_m, y_m)" /> tuples independently with
        replacement—preserves local variance and outliers, yet still breaks serial correlation.
      </>
    ),
  },
};

const METHOD_ORDER: readonly BootstrapKind[] = ['parametric', 'residual', 'pairs'];

function computeCurveCoverage(
  yTrue: readonly number[],
  lower: readonly number[],
  upper: readonly number[],
): number {
  let hit = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    if (yTrue[i]! >= lower[i]! && yTrue[i]! <= upper[i]!) hit += 1;
  }
  return hit / Math.max(yTrue.length, 1);
}

function meanWidth(lower: readonly number[], upper: readonly number[]): number {
  let sum = 0;
  for (let i = 0; i < lower.length; i += 1) sum += upper[i]! - lower[i]!;
  return sum / Math.max(lower.length, 1);
}

export function SubpageBootstrapStress({
  baseModel,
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
  const [regime, setRegime] = useState<BootstrapRegime>('misspecified');
  const [leftKind, setLeftKind] = useState<BootstrapKind>('parametric');
  const [rightKind, setRightKind] = useState<BootstrapKind>('pairs');
  const [nTrain, setNTrain] = useState(28);
  const [nBoot, setNBoot] = useState(60);
  const [seed, setSeed] = useState(42);

  const alpha = 1 - confidence;

  const data = useMemo(() => {
    const ds = makeBootstrapDataset(baseModel, regime, nTrain, sigmaScale, seed);
    const opt = findBestFit(model, ds.tTrain, ds.yTrain, ds.sigmaTrain, bounds);
    const fim = computeFimAnalysis(model, opt.theta, ds.tTrain, ds.sigmaTrain);
    const avgSig = ds.sigmaTrain[0] ?? 0.05;
    const delta = computeDeltaMethodBand(model, opt.theta, fim.covariance, ds.tGrid, avgSig, confidence);

    const paramBoot = runBootstrap(
      model,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      bounds,
      'parametric',
      nBoot,
      ds.tGrid,
      seed + 11,
      alpha,
    );
    const residBoot = runBootstrap(
      model,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      bounds,
      'residual',
      nBoot,
      ds.tGrid,
      seed + 23,
      alpha,
    );
    const pairsBoot = runBootstrap(
      model,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      bounds,
      'pairs',
      nBoot,
      ds.tGrid,
      seed + 37,
      alpha,
    );

    const byKind: Readonly<Record<BootstrapKind, BootstrapResult>> = {
      parametric: paramBoot,
      residual: residBoot,
      pairs: pairsBoot,
    };

    const statsByKind: Readonly<
      Record<BootstrapKind, { readonly width: number; readonly cov: number }>
    > = {
      parametric: {
        width: meanWidth(paramBoot.predCiLower, paramBoot.predCiUpper),
        cov: computeCurveCoverage(ds.yTrueGrid, paramBoot.predCiLower, paramBoot.predCiUpper),
      },
      residual: {
        width: meanWidth(residBoot.predCiLower, residBoot.predCiUpper),
        cov: computeCurveCoverage(ds.yTrueGrid, residBoot.predCiLower, residBoot.predCiUpper),
      },
      pairs: {
        width: meanWidth(pairsBoot.predCiLower, pairsBoot.predCiUpper),
        cov: computeCurveCoverage(ds.yTrueGrid, pairsBoot.predCiLower, pairsBoot.predCiUpper),
      },
    };

    const rows: readonly {
      readonly kind: BootstrapKind | 'fim';
      readonly name: string;
      readonly sd0: number;
      readonly sd1: number;
      readonly width: number;
      readonly cov: number;
    }[] = [
      {
        kind: 'fim',
        name: '1A/1B FIM + Delta',
        sd0: fim.marginalStd[0],
        sd1: fim.marginalStd[1],
        width: meanWidth(delta.confLower, delta.confUpper),
        cov: computeCurveCoverage(ds.yTrueGrid, delta.confLower, delta.confUpper),
      },
      {
        kind: 'parametric',
        name: 'Parametric Boot.',
        sd0: paramBoot.paramStd[0],
        sd1: paramBoot.paramStd[1],
        width: statsByKind.parametric.width,
        cov: statsByKind.parametric.cov,
      },
      {
        kind: 'residual',
        name: 'Residual Boot.',
        sd0: residBoot.paramStd[0],
        sd1: residBoot.paramStd[1],
        width: statsByKind.residual.width,
        cov: statsByKind.residual.cov,
      },
      {
        kind: 'pairs',
        name: 'Pairs (Case) Boot.',
        sd0: pairsBoot.paramStd[0],
        sd1: pairsBoot.paramStd[1],
        width: statsByKind.pairs.width,
        cov: statsByKind.pairs.cov,
      },
    ];

    // Identical shared Y-axis across ALL three bootstrap methods so switching never shifts scales
    let yLo = Infinity;
    let yHi = -Infinity;
    const consider = (v: number) => {
      if (Number.isFinite(v)) {
        if (v < yLo) yLo = v;
        if (v > yHi) yHi = v;
      }
    };
    ds.yTrain.forEach(consider);
    ds.yTrueGrid.forEach(consider);
    METHOD_ORDER.forEach((k) => {
      byKind[k].predCiLower.forEach(consider);
      byKind[k].predCiUpper.forEach(consider);
    });
    const pad = Math.max(0.08 * (yHi - yLo), 0.05);
    const sharedYDomain: readonly [number, number] = [yLo - pad, yHi + pad];

    return { ds, byKind, statsByKind, rows, sharedYDomain };
  }, [baseModel, model, regime, nTrain, sigmaScale, seed, bounds, confidence, nBoot, alpha]);

  const activeMeta = REGIME_META[regime];
  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';

  const leftMeta = METHOD_META[leftKind];
  const rightMeta = METHOD_META[rightKind];
  const leftRes = data.byKind[leftKind];
  const rightRes = data.byKind[rightKind];
  const leftStat = data.statsByKind[leftKind];
  const rightStat = data.statsByKind[rightKind];
  const widthRatio = rightStat.width / Math.max(leftStat.width, 1e-6);

  const covTone = (cov: number) => {
    const target = confidence;
    if (cov >= target - 0.14) return 'is-ok';
    if (cov >= target - 0.35) return 'is-warn';
    return 'is-bad';
  };

  const renderPanel = (
    slot: 'left' | 'right',
    kind: BootstrapKind,
    onSelectKind: (k: BootstrapKind) => void,
    res: BootstrapResult,
    stat: { readonly width: number; readonly cov: number },
    meta: (typeof METHOD_META)[BootstrapKind],
  ) => (
    <figure className="viz-card">
      <div className="viz-card-head">
        <span className="viz-caption">{meta.fullTitle}</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <div className="chip-group" role="group" aria-label={`${slot} comparison method`}>
            {METHOD_ORDER.map((k) => (
              <button
                key={k}
                type="button"
                className={kind === k ? 'chip-btn is-accent' : 'chip-btn'}
                style={{ padding: '1px 6px', fontSize: 10.5 }}
                onClick={() => onSelectKind(k)}
              >
                {METHOD_META[k].shortLabel}
              </button>
            ))}
          </div>
          <span className={`status-pill ${covTone(stat.cov)}`}>
            Cov. {Math.round(stat.cov * 100)}%
          </span>
        </div>
      </div>
      <p className="viz-card-desc">{meta.desc}</p>
      <div className="viz-plot-host">
        <PredictionBandPlot
          xDomain={baseModel.inputDomain}
          yDomain={data.sharedYDomain}
          height={374}
          bands={[
            {
              t: res.tEval,
              lower: res.predCiLower,
              upper: res.predCiUpper,
              color: meta.color,
              opacity: 0.25,
            },
          ]}
          curves={[
            ...res.sampleCurves.slice(0, 18).map((yVals) => ({
              t: res.tEval,
              y: yVals,
              color: meta.color,
              width: 0.85,
              opacity: 0.2,
            })),
            {
              t: data.ds.tGrid,
              y: data.ds.yTrueGrid,
              color: '#172b4d',
              width: 1.9,
              dashed: true,
            },
            {
              t: res.tEval,
              y: res.predMean,
              color: meta.color,
              width: 2.1,
            },
          ]}
          points={[
            {
              t: data.ds.tTrain,
              y: data.ds.yTrain,
              color: '#c2410c',
              radius: 2.8,
              opacity: 0.85,
            },
          ]}
        />
      </div>
      <div className="viz-legend">
        <span className="viz-legend-item">
          <span className="swatch-band" style={{ background: meta.color }} />
          {meta.shortLabel} {Math.round(confidence * 100)}% band
        </span>
        <span className="viz-legend-item">
          <LegendSwatch kind="dashed" color="#172b4d" />
          True curve
        </span>
        <span className="viz-legend-item">
          <span className="swatch-dot" style={{ background: '#c2410c' }} />
          Observed data
        </span>
      </div>
    </figure>
  );

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Regime Selector & Diagnosis (left) & 5-Method Scorecard Table (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <h2>3B · Stress-Testing Bootstrap Assumptions</h2>

              <div className="m1-controls-bar">
                <div className="chip-group" role="group" aria-label="Stress-test regimes">
                  {REGIME_ORDER.map((r) => (
                    <button
                      key={r}
                      type="button"
                      className={regime === r ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => setRegime(r)}
                    >
                      {REGIME_META[r].label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="m1-step-body">
                <div className="m1-eq-box">
                  <MathFormula tex={activeMeta.tex} />
                </div>
                <p className="ws-subtitle">{activeMeta.copy}</p>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">Left ({leftMeta.shortLabel})</span>
                  <span className="metric-value">{leftStat.width.toFixed(3)}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">Right ({rightMeta.shortLabel})</span>
                  <span className="metric-value">{rightStat.width.toFixed(3)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    {rightMeta.shortLabel} / {leftMeta.shortLabel}
                  </span>
                  <span className="metric-value">{widthRatio.toFixed(2)}×</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Data Size M</span>
                  <span className="metric-value">{nTrain}</span>
                </div>
              </div>
            </div>

            {/* Top-Right: Compact 5-method comparison scorecard */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Method Scorecard ({Math.round(confidence * 100)}% Epistemic Band)
                </span>
              </div>
              <p className="viz-card-desc">
                All four frequentist methods on the exact same dataset; highlighted rows match the
                two plots below (shared vertical scale).
              </p>
              <div
                style={{
                  flex: 1,
                  display: 'flex',
                  alignItems: 'center',
                  overflowX: 'auto',
                }}
              >
                <table className="score-table" aria-label="Bootstrap stress-test comparison">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th>σ({p0Sym})</th>
                      <th>σ({p1Sym})</th>
                      <th>Avg Width</th>
                      <th>Curve Cov.</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.rows.map((r) => {
                      const isShown = r.kind === leftKind || r.kind === rightKind;
                      return (
                        <tr
                          key={r.name}
                          style={
                            isShown
                              ? { background: 'rgba(15, 118, 110, 0.06)', fontWeight: 600 }
                              : undefined
                          }
                        >
                          <td>{r.name}</td>
                          <td>{Number.isFinite(r.sd0) ? r.sd0.toFixed(3) : '∞'}</td>
                          <td>{Number.isFinite(r.sd1) ? r.sd1.toFixed(3) : '∞'}</td>
                          <td>{r.width.toFixed(3)}</td>
                          <td>
                            <span className={`status-pill ${covTone(r.cov)}`}>
                              {Math.round(r.cov * 100)}%
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </figure>
          </div>

          {/* Bottom row: Side-by-side comparison on IDENTICAL Y-axis (defaults to Parametric vs. Pairs) */}
          <div className="ws-grid-2 m1-bottom-row is-tall">
            {renderPanel('left', leftKind, setLeftKind, leftRes, leftStat, leftMeta)}
            {renderPanel('right', rightKind, setRightKind, rightRes, rightStat, rightMeta)}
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
              setRegime('misspecified');
              setLeftKind('parametric');
              setRightKind('pairs');
              setNTrain(28);
              setNBoot(60);
              setSeed(42);
            }}
            selectId="m2-boot-stress-model"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>Stress-Test Controls</span>
              <button
                type="button"
                className="chip-btn"
                style={{ textTransform: 'none', whiteSpace: 'nowrap' }}
                onClick={() => setSeed((s) => s + 17)}
                title="Draw a fresh dataset under the active stress regime"
              >
                Resample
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
                Data size <MathFormula tex="M" />
              </span>
              <input
                type="range"
                min={16}
                max={48}
                step={4}
                value={nTrain}
                onChange={(e) => setNTrain(Number(e.target.value))}
              />
              <span className="slider-val">{nTrain}</span>
            </label>

            <label className="slider-row">
              <span>
                Replicates <MathFormula tex="B" />
              </span>
              <input
                type="range"
                min={40}
                max={100}
                step={10}
                value={nBoot}
                onChange={(e) => setNBoot(Number(e.target.value))}
              />
              <span className="slider-val">{nBoot}</span>
            </label>
          </div>
        </aside>
      </div>
    </section>
  );
}
