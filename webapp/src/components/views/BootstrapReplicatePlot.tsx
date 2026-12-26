import { useId, useMemo } from 'react';
import type { BootstrapKind, BootstrapReplicate } from '../../math';

export interface BootstrapReplicatePlotProps {
  readonly kind: BootstrapKind;
  readonly xDomain: readonly [number, number];
  readonly yDomain: readonly [number, number];
  readonly tGrid: readonly number[];
  readonly yFitGrid: readonly number[];
  readonly tTrain: readonly number[];
  readonly yTrain: readonly number[];
  readonly yHatTrain: readonly number[];
  readonly sigmaNom: number;
  readonly replicate: BootstrapReplicate | null;
}

const W = 480;
const H = 220;
const PAD = { left: 48, right: 16, top: 14, bottom: 34 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

function makePolylinePath(
  xs: readonly number[],
  ys: readonly number[],
  toX: (x: number) => number,
  toY: (y: number) => number,
): string {
  let d = '';
  let started = false;
  for (let i = 0; i < xs.length; i += 1) {
    const xv = xs[i]!;
    const yv = ys[i]!;
    if (!Number.isFinite(xv) || !Number.isFinite(yv)) {
      started = false;
      continue;
    }
    d += `${started ? 'L' : 'M'} ${toX(xv).toFixed(1)} ${toY(yv).toFixed(1)} `;
    started = true;
  }
  return d;
}

/**
 * Pedagogical SVG illustrating HOW each bootstrap variant builds a single synthetic dataset D^(b):
 * - Parametric: generative Gaussian tube N(ŷ, σ²) + mini bell silhouettes + vertical draws from ŷ
 * - Residual: observed residual sticks vs. resampled sticks + color-coded donor→recipient transfer arcs
 * - Pairs: skipped (0×) gray points vs. multiplicity-scaled indigo points with concentric halos for 2×+
 */
export function BootstrapReplicatePlot({
  kind,
  xDomain,
  yDomain,
  tGrid,
  yFitGrid,
  tTrain,
  yTrain,
  yHatTrain,
  sigmaNom,
  replicate,
}: BootstrapReplicatePlotProps) {
  const clipId = useId();
  const xSpan = Math.max(xDomain[1] - xDomain[0], 1e-9);
  const ySpan = Math.max(yDomain[1] - yDomain[0], 1e-9);

  const toX = (x: number) => PAD.left + ((x - xDomain[0]) / xSpan) * PW;
  const toY = (y: number) => PAD.top + PH - ((y - yDomain[0]) / ySpan) * PH;

  const xTicks = Array.from({ length: 5 }, (_, i) => xDomain[0] + (xSpan * i) / 4);
  const yTicks = Array.from({ length: 5 }, (_, i) => yDomain[0] + (ySpan * i) / 4);

  // Interpolate yFitGrid at any t inside xDomain (for placing mini Gaussian bells on Parametric)
  const interpFit = (t: number): number => {
    const u = Math.max(0, Math.min(1, (t - xDomain[0]) / xSpan));
    const idx = u * (tGrid.length - 1);
    const lo = Math.floor(idx);
    const hi = Math.min(tGrid.length - 1, lo + 1);
    const frac = idx - lo;
    return yFitGrid[lo]! * (1 - frac) + yFitGrid[hi]! * frac;
  };

  // Parametric Gaussian tube polygon (ŷ ± 1.96σ) and 3 subtle sideways bell-curve silhouettes centered on ŷ
  const parametricOverlay = useMemo(() => {
    if (kind !== 'parametric') return null;
    const bandHalf = 1.96 * sigmaNom;
    const upperPts = tGrid.map((t, i) => `${toX(t).toFixed(1)},${toY(yFitGrid[i]! + bandHalf).toFixed(1)}`);
    const lowerPts = [...tGrid]
      .reverse()
      .map((t, revIdx) => {
        const i = tGrid.length - 1 - revIdx;
        return `${toX(t).toFixed(1)},${toY(yFitGrid[i]! - bandHalf).toFixed(1)}`;
      });
    const tubePolygon = [...upperPts, ...lowerPts].join(' ');
    const upperPath = makePolylinePath(
      tGrid,
      yFitGrid.map((y) => y + bandHalf),
      toX,
      toY,
    );
    const lowerPath = makePolylinePath(
      tGrid,
      yFitGrid.map((y) => y - bandHalf),
      toX,
      toY,
    );

    // 3 vertical mini Gaussian bells centered directly on ŷ(t) at 20%, 50%, 80% of domain
    const bellFracs = [0.2, 0.5, 0.8];
    const bells = bellFracs.map((f) => {
      const t0 = xDomain[0] + f * xSpan;
      const y0 = interpFit(t0);
      const xBase = toX(t0);
      const bellWidthPx = 22;
      const pts: string[] = [];
      const steps = 28;
      for (let s = 0; s <= steps; s += 1) {
        const z = -2.4 + (4.8 * s) / steps;
        const pdf = Math.exp(-0.5 * z * z);
        const px = xBase + pdf * bellWidthPx;
        const py = toY(y0 + z * sigmaNom);
        pts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
      }
      const closeBot = `${xBase.toFixed(1)},${toY(y0 - 2.4 * sigmaNom).toFixed(1)}`;
      const closeTop = `${xBase.toFixed(1)},${toY(y0 + 2.4 * sigmaNom).toFixed(1)}`;
      return {
        xBase,
        yCenter: toY(y0),
        yTop: toY(y0 + 2.4 * sigmaNom),
        yBot: toY(y0 - 2.4 * sigmaNom),
        polygon: `${closeBot} ${pts.join(' ')} ${closeTop}`,
        outline: `M ${pts.join(' L ')}`,
      };
    });

    return { tubePolygon, upperPath, lowerPath, bells };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind, tGrid, yFitGrid, sigmaNom, xDomain, yDomain]);

  // Residual Bootstrap: pick 2 clearest donor -> recipient transfers (1 positive in amber, 1 negative in rose)
  const residualTransfers = useMemo(() => {
    if (!replicate || kind !== 'residual' || replicate.donorIndices.length !== tTrain.length) {
      return [];
    }
    const candidates: {
      donorIdx: number;
      recipIdx: number;
      rawRes: number;
      spanPx: number;
      score: number;
    }[] = [];

    for (let m = 0; m < tTrain.length; m += 1) {
      const dIdx = replicate.donorIndices[m]!;
      if (dIdx === m) continue;
      const rawRes = yTrain[dIdx]! - yHatTrain[dIdx]!;
      const spanPx = Math.abs(toX(tTrain[m]!) - toX(tTrain[dIdx]!));
      if (spanPx < 42) continue;
      // Favor visually large residuals jumping a readable distance across t
      const score = Math.abs(rawRes) * Math.min(1.5, spanPx / 120);
      candidates.push({ donorIdx: dIdx, recipIdx: m, rawRes, spanPx, score });
    }

    const pos = candidates
      .filter((c) => c.rawRes > 0)
      .sort((a, b) => b.score - a.score)[0];
    const neg = candidates
      .filter(
        (c) =>
          c.rawRes < 0 &&
          (!pos ||
            (c.donorIdx !== pos.donorIdx &&
              c.recipIdx !== pos.recipIdx &&
              c.donorIdx !== pos.recipIdx &&
              c.recipIdx !== pos.donorIdx)),
      )
      .sort((a, b) => b.score - a.score)[0];

    const picked: {
      readonly donorIdx: number;
      readonly recipIdx: number;
      readonly color: string;
      readonly isPos: boolean;
    }[] = [];
    if (pos) picked.push({ donorIdx: pos.donorIdx, recipIdx: pos.recipIdx, color: '#d97706', isPos: true });
    if (neg) picked.push({ donorIdx: neg.donorIdx, recipIdx: neg.recipIdx, color: '#e11d48', isPos: false });
    return picked;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind, replicate, tTrain, yTrain, yHatTrain, xDomain]);

  const highlightedRecipMap = useMemo(() => {
    const map = new Map<number, string>();
    residualTransfers.forEach((tr) => map.set(tr.recipIdx, tr.color));
    return map;
  }, [residualTransfers]);

  const fitPath = makePolylinePath(tGrid, yFitGrid, toX, toY);
  const refitPath = replicate ? makePolylinePath(tGrid, replicate.curve, toX, toY) : '';

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="viz-svg">
      <defs>
        <clipPath id={clipId}>
          <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
        </clipPath>
      </defs>

      <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="#ffffff" />

      {/* Light grid */}
      <g stroke="#e2e8f0" strokeWidth={0.8}>
        {xTicks.map((x, i) => (
          <line key={`gx-${i}`} x1={toX(x)} y1={PAD.top} x2={toX(x)} y2={PAD.top + PH} />
        ))}
        {yTicks.map((y, i) => (
          <line key={`gy-${i}`} x1={PAD.left} y1={toY(y)} x2={PAD.left + PW} y2={toY(y)} />
        ))}
      </g>

      <g clipPath={`url(#${clipId})`}>
        {/* PARAMETRIC MODE: Gaussian generative tube + sideways bell curves on ŷ + vertical stems */}
        {kind === 'parametric' && parametricOverlay ? (
          <>
            <polygon points={parametricOverlay.tubePolygon} fill="#2563eb" fillOpacity={0.1} />
            <path
              d={parametricOverlay.upperPath}
              fill="none"
              stroke="#2563eb"
              strokeWidth={1}
              strokeOpacity={0.35}
              strokeDasharray="3 3"
            />
            <path
              d={parametricOverlay.lowerPath}
              fill="none"
              stroke="#2563eb"
              strokeWidth={1}
              strokeOpacity={0.35}
              strokeDasharray="3 3"
            />
            {parametricOverlay.bells.map((b, bi) => (
              <g key={`bell-${bi}`}>
                <line
                  x1={b.xBase}
                  y1={b.yTop}
                  x2={b.xBase}
                  y2={b.yBot}
                  stroke="#2563eb"
                  strokeWidth={0.8}
                  strokeOpacity={0.35}
                />
                <polygon points={b.polygon} fill="#2563eb" fillOpacity={0.14} />
                <path
                  d={b.outline}
                  fill="none"
                  stroke="#2563eb"
                  strokeWidth={1.15}
                  strokeOpacity={0.55}
                />
                <circle cx={b.xBase} cy={b.yCenter} r={2} fill="#0f766e" />
              </g>
            ))}

            {/* Faint original data (ghosted so focus stays on spawning from ŷ) */}
            {tTrain.map((t, i) => (
              <circle
                key={`orig-p-${i}`}
                cx={toX(t)}
                cy={toY(yTrain[i]!)}
                r={2.2}
                fill="#94a3b8"
                fillOpacity={0.32}
              />
            ))}

            {/* Vertical stems from fitted curve ŷ(t_m) to synthetic Gaussian draws y_m^(b) */}
            {replicate
              ? tTrain.map((t, i) => {
                  const cx = toX(t);
                  const yAnchor = toY(yHatTrain[i]!);
                  const yDraw = toY(replicate.yBoot[i]!);
                  return (
                    <g key={`stem-p-${i}`}>
                      <line
                        x1={cx}
                        y1={yAnchor}
                        x2={cx}
                        y2={yDraw}
                        stroke="#2563eb"
                        strokeWidth={1.35}
                        strokeOpacity={0.6}
                      />
                      <circle cx={cx} cy={yAnchor} r={1.8} fill="#0f766e" fillOpacity={0.75} />
                      <circle
                        cx={cx}
                        cy={yDraw}
                        r={3.2}
                        fill="#2563eb"
                        stroke="#ffffff"
                        strokeWidth={0.8}
                      />
                    </g>
                  );
                })
              : null}
          </>
        ) : null}

        {/* RESIDUAL MODE: Gray observed residual sticks + blue resampled sticks + donor->recipient transfer arcs */}
        {kind === 'residual' ? (
          <>
            {/* Original observed residual sticks (gray pool, nudged -1.1px left so both sticks read cleanly) */}
            {tTrain.map((t, i) => {
              const cx = toX(t) - 1.1;
              const yA = toY(yHatTrain[i]!);
              const yO = toY(yTrain[i]!);
              return (
                <g key={`orig-r-${i}`}>
                  <line
                    x1={cx}
                    y1={yA}
                    x2={cx}
                    y2={yO}
                    stroke="#94a3b8"
                    strokeWidth={1.15}
                    strokeOpacity={0.55}
                  />
                  <circle cx={cx} cy={yO} r={2.3} fill="#94a3b8" fillOpacity={0.6} />
                </g>
              );
            })}

            {/* Resampled residual sticks pasted onto ŷ (blue, nudged +1.1px right for side-by-side clarity) */}
            {replicate
              ? tTrain.map((t, i) => {
                  const hlColor = highlightedRecipMap.get(i);
                  if (hlColor) return null; // rendered boldly in transfer layer below
                  const cx = toX(t) + 1.1;
                  const yA = toY(yHatTrain[i]!);
                  const yB = toY(replicate.yBoot[i]!);
                  return (
                    <g key={`boot-r-${i}`}>
                      <line
                        x1={cx}
                        y1={yA}
                        x2={cx}
                        y2={yB}
                        stroke="#2563eb"
                        strokeWidth={1.35}
                        strokeOpacity={0.62}
                      />
                      <circle
                        cx={cx}
                        cy={yB}
                        r={3.1}
                        fill="#2563eb"
                        stroke="#ffffff"
                        strokeWidth={0.75}
                      />
                    </g>
                  );
                })
              : null}

            {/* Featured donor -> recipient copied residual highlights + curved transfer arcs */}
            {replicate
              ? residualTransfers.map((tr, ti) => {
              const dx = toX(tTrain[tr.donorIdx]!) - 1.1;
              const dBase = toY(yHatTrain[tr.donorIdx]!);
              const dTip = toY(yTrain[tr.donorIdx]!);
              const rx = toX(tTrain[tr.recipIdx]!) + 1.1;
              const rBase = toY(yHatTrain[tr.recipIdx]!);
              const rTip = toY(replicate.yBoot[tr.recipIdx]!);

              // Graceful curved arc from donor tip to recipient tip bowing outward
              const mx = 0.5 * (dx + rx);
              const bow = tr.isPos ? -22 : 22;
              const cyCtrl = Math.max(
                PAD.top + 8,
                Math.min(PAD.top + PH - 8, 0.5 * (dTip + rTip) + bow),
              );

              // Small arrowhead tangent at end of quadratic Bezier (from control point -> recipient tip)
              const vx = rx - mx;
              const vy = rTip - cyCtrl;
              const vLen = Math.max(Math.hypot(vx, vy), 1e-6);
              const ux = vx / vLen;
              const uy = vy / vLen;
              const tipX = rx - ux * 4.5;
              const tipY = rTip - uy * 4.5;
              const bx = tipX - ux * 6.5;
              const by = tipY - uy * 6.5;
              const lx = bx - uy * 3.1;
              const ly = by + ux * 3.1;
              const rx2 = bx + uy * 3.1;
              const ry2 = by - ux * 3.1;

              return (
                <g key={`tr-${ti}`}>
                  {/* Donor observed residual stick (dashed) */}
                  <line
                    x1={dx}
                    y1={dBase}
                    x2={dx}
                    y2={dTip}
                    stroke={tr.color}
                    strokeWidth={2.2}
                    strokeDasharray="3 2"
                  />
                  <circle
                    cx={dx}
                    cy={dTip}
                    r={3.8}
                    fill="#ffffff"
                    stroke={tr.color}
                    strokeWidth={1.8}
                  />

                  {/* Curved transfer arc from donor -> recipient */}
                  <path
                    d={`M ${dx.toFixed(1)} ${dTip.toFixed(1)} Q ${mx.toFixed(1)} ${cyCtrl.toFixed(1)} ${tipX.toFixed(1)} ${tipY.toFixed(1)}`}
                    fill="none"
                    stroke={tr.color}
                    strokeWidth={1.35}
                    strokeDasharray="4 3"
                    strokeOpacity={0.85}
                  />
                  <polygon
                    points={`${tipX.toFixed(1)},${tipY.toFixed(1)} ${lx.toFixed(1)},${ly.toFixed(1)} ${rx2.toFixed(1)},${ry2.toFixed(1)}`}
                    fill={tr.color}
                  />

                  {/* Recipient pasted residual stick (solid) */}
                  <line
                    x1={rx}
                    y1={rBase}
                    x2={rx}
                    y2={rTip}
                    stroke={tr.color}
                    strokeWidth={2.4}
                  />
                  <circle
                    cx={rx}
                    cy={rTip}
                    r={4.2}
                    fill={tr.color}
                    stroke="#ffffff"
                    strokeWidth={1.1}
                  />
                </g>
              );
            })
              : null}
          </>
        ) : null}

        {/* PAIRS MODE: Skipped (0x) gray dots vs. multiplicity-scaled indigo dots with halos for 2x+ */}
        {kind === 'pairs' ? (
          <>
            {tTrain.map((t, i) => {
              const cx = toX(t);
              const cy = toY(yTrain[i]!);
              if (!replicate) {
                return (
                  <circle
                    key={`pair-orig-${i}`}
                    cx={cx}
                    cy={cy}
                    r={3.1}
                    fill="#94a3b8"
                    fillOpacity={0.65}
                    stroke="#ffffff"
                    strokeWidth={0.75}
                  />
                );
              }
              const c = replicate.drawCounts[i] ?? 0;
              if (c === 0) {
                return (
                  <circle
                    key={`pair-skip-${i}`}
                    cx={cx}
                    cy={cy}
                    r={2.8}
                    fill="#ffffff"
                    stroke="#94a3b8"
                    strokeWidth={1.25}
                    strokeOpacity={0.75}
                  />
                );
              }
              const r = Math.min(6.4, 2.8 + c * 1.15);
              return (
                <g key={`pair-hit-${i}`}>
                  {c >= 2 ? (
                    <circle
                      cx={cx}
                      cy={cy}
                      r={r + 2.8}
                      fill="#2563eb"
                      fillOpacity={0.14}
                      stroke="#2563eb"
                      strokeWidth={1.1}
                      strokeOpacity={0.65}
                    />
                  ) : null}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r}
                    fill="#2563eb"
                    fillOpacity={0.92}
                    stroke="#ffffff"
                    strokeWidth={0.9}
                  />
                </g>
              );
            })}
          </>
        ) : null}

        {/* Initial fit curve ŷ (dashed teal) and this replicate's refit curve (solid indigo) */}
        <path
          d={fitPath}
          fill="none"
          stroke="#0f766e"
          strokeWidth={1.85}
          strokeDasharray="5 4"
        />
        {refitPath ? (
          <path
            d={refitPath}
            fill="none"
            stroke="#4f46e5"
            strokeWidth={2.25}
          />
        ) : (
          <g>
            <rect
              x={PAD.left + PW / 2 - 148}
              y={PAD.top + PH / 2 - 14}
              width={296}
              height={28}
              rx={6}
              fill="#ffffff"
              fillOpacity={0.9}
              stroke="#cbd5e1"
              strokeWidth={1}
            />
            <text
              x={PAD.left + PW / 2}
              y={PAD.top + PH / 2 + 4}
              textAnchor="middle"
              fontSize={10.5}
              fill="#475569"
              fontWeight={600}
            >
              Press ▶ Draw, Next b →, or +50 / +100 to sample replicates
            </text>
          </g>
        )}
      </g>

      {/* Frame, ticks, and KaTeX serif axis labels */}
      <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="#94a3b8" strokeWidth={1} />
      {xTicks.map((v, i) => (
        <text key={`xt-${i}`} x={toX(v)} y={PAD.top + PH + 14} textAnchor="middle" fontSize={9.5} fill="#334155">
          {v.toFixed(1)}
        </text>
      ))}
      {yTicks.map((v, i) => (
        <text key={`yt-${i}`} x={PAD.left - 6} y={toY(v) + 3.5} textAnchor="end" fontSize={9.5} fill="#334155">
          {v.toFixed(2)}
        </text>
      ))}
      <text
        x={PAD.left + PW / 2}
        y={H - 4}
        textAnchor="middle"
        fontSize={12}
        fontWeight={600}
        fill="#172b4d"
        fontFamily='"KaTeX_Math", "Times New Roman", Georgia, serif'
        fontStyle="italic"
      >
        t
      </text>
      <text
        x={14}
        y={PAD.top + PH / 2}
        textAnchor="middle"
        fontSize={11.5}
        fontWeight={600}
        fill="#172b4d"
        transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
      >
        <tspan fontFamily='"KaTeX_Math", "Times New Roman", Georgia, serif' fontStyle="italic">
          y
        </tspan>
        <tspan fontFamily='"KaTeX_Main", "Times New Roman", Georgia, serif'>(</tspan>
        <tspan fontFamily='"KaTeX_Math", "Times New Roman", Georgia, serif' fontStyle="italic">
          t
        </tspan>
        <tspan fontFamily='"KaTeX_Main", "Times New Roman", Georgia, serif'>)</tspan>
      </text>
    </svg>
  );
}
