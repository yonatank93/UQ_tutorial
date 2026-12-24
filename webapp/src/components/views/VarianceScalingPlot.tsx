import type { ScalingPoint } from '../../math';

export interface VarianceScalingPlotProps {
  readonly scalingCurve: readonly ScalingPoint[];
  readonly currentM: number;
  /** When true (Section 3), also displays Model Inadequacy bias floor and Naive vs. True Total RMSE */
  readonly showInadequacy?: boolean;
}

const W = 480;
const H = 260;
const PAD = { left: 52, right: 16, top: 14, bottom: 36 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function VarianceScalingPlot({
  scalingCurve,
  currentM,
  showInadequacy = false,
}: VarianceScalingPlotProps) {
  const mMin = scalingCurve[0]?.m ?? 8;
  const mMax = scalingCurve[scalingCurve.length - 1]?.m ?? 120;

  let yMax = 0.05;
  for (const pt of scalingCurve) {
    if (showInadequacy) {
      const trueCurveErr = Math.hypot(pt.biasRms, pt.epistemicRms);
      yMax = Math.max(yMax, trueCurveErr, pt.epistemicRms, pt.biasRms);
    } else {
      yMax = Math.max(yMax, pt.trueTotalRms, pt.epistemicRms, pt.aleatoricSigma);
    }
  }
  yMax *= 1.15;

  const toX = (m: number) => PAD.left + ((m - mMin) / Math.max(mMax - mMin, 1)) * PW;
  const toY = (v: number) => PAD.top + PH - (v / Math.max(yMax, 1e-6)) * PH;

  const makePath = (getter: (p: ScalingPoint) => number) =>
    scalingCurve
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(p.m).toFixed(1)} ${toY(getter(p)).toFixed(1)}`)
      .join(' ');

  // Interpolate values at currentM for the live vertical marker dots
  const interpAtM = (getter: (p: ScalingPoint) => number): number => {
    if (scalingCurve.length === 0) return 0;
    if (currentM <= scalingCurve[0]!.m) return getter(scalingCurve[0]!);
    const last = scalingCurve[scalingCurve.length - 1]!;
    if (currentM >= last.m) return getter(last);
    for (let i = 0; i < scalingCurve.length - 1; i += 1) {
      const a = scalingCurve[i]!;
      const b = scalingCurve[i + 1]!;
      if (currentM >= a.m && currentM <= b.m) {
        const f = (currentM - a.m) / Math.max(b.m - a.m, 1e-9);
        return getter(a) + f * (getter(b) - getter(a));
      }
    }
    return getter(last);
  };

  // In Section 3 (showInadequacy): focus cleanly on True Curve Error = sqrt(bias^2 + epi^2)
  // vs. Naive Curve Uncertainty = epi (pink) and Bias Floor = bias (orange), shading the unaccounted gap.
  const trueCurveErrOf = (p: ScalingPoint) => Math.hypot(p.biasRms, p.epistemicRms);

  const gapPolygon = showInadequacy
    ? [
        ...scalingCurve.map((p) => `${toX(p.m).toFixed(1)},${toY(trueCurveErrOf(p)).toFixed(1)}`),
        ...[...scalingCurve]
          .reverse()
          .map((p) => `${toX(p.m).toFixed(1)},${toY(p.epistemicRms).toFixed(1)}`),
      ].join(' ')
    : '';

  const xTicks = [10, 30, 60, 90, 120];
  const yTicks = Array.from({ length: 4 }, (_, i) => (yMax * i) / 3);
  const curX = toX(currentM);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="viz-svg">
      <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="#ffffff" />

      {yTicks.map((v, i) => (
        <line
          key={`yg-${i}`}
          x1={PAD.left}
          y1={toY(v)}
          x2={PAD.left + PW}
          y2={toY(v)}
          stroke="#e2e8f0"
          strokeWidth={0.8}
        />
      ))}

      {/* Shaded unaccounted bias gap between Naive curve uncertainty and True curve error */}
      {showInadequacy && gapPolygon ? (
        <polygon points={gapPolygon} fill="#c2410c" fillOpacity={0.14} />
      ) : null}

      {/* Section 2: Aleatoric floor sigma (flat blue dashed) */}
      {!showInadequacy ? (
        <path
          d={makePath((p) => p.aleatoricSigma)}
          fill="none"
          stroke="#356ba3"
          strokeWidth={2}
          strokeDasharray="6 4"
        />
      ) : null}

      {/* Section 3: Model inadequacy bias floor (flat burnt-orange dashed) */}
      {showInadequacy ? (
        <path
          d={makePath((p) => p.biasRms)}
          fill="none"
          stroke="#c2410c"
          strokeWidth={2.1}
          strokeDasharray="6 4"
        />
      ) : null}

      {/* Epistemic RMS ~ 1/sqrt(M) (magenta) */}
      <path
        d={makePath((p) => p.epistemicRms)}
        fill="none"
        stroke="#db2777"
        strokeWidth={2.3}
      />

      {/* Total Curve Error (Section 3) or Total Predictive Error (Section 2) */}
      <path
        d={makePath(showInadequacy ? trueCurveErrOf : (p) => p.trueTotalRms)}
        fill="none"
        stroke="#172b4d"
        strokeWidth={2.2}
      />

      {/* Vertical marker at current M */}
      <line
        x1={curX}
        y1={PAD.top}
        x2={curX}
        y2={PAD.top + PH}
        stroke="#0f766e"
        strokeWidth={1.4}
        strokeDasharray="3 3"
      />
      <circle
        cx={curX}
        cy={toY(interpAtM((p) => p.epistemicRms))}
        r={3.8}
        fill="#db2777"
        stroke="#ffffff"
        strokeWidth={1}
      />
      <circle
        cx={curX}
        cy={toY(interpAtM(showInadequacy ? trueCurveErrOf : (p) => p.trueTotalRms))}
        r={3.8}
        fill="#172b4d"
        stroke="#ffffff"
        strokeWidth={1}
      />
      {showInadequacy ? (
        <circle
          cx={curX}
          cy={toY(interpAtM((p) => p.biasRms))}
          r={3.6}
          fill="#c2410c"
          stroke="#ffffff"
          strokeWidth={1}
        />
      ) : null}

      {/* Frame & ticks */}
      <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="#94a3b8" strokeWidth={1} />
      {xTicks.map((m) => (
        <text key={`xt-${m}`} x={toX(m)} y={PAD.top + PH + 15} textAnchor="middle" fontSize={10} fill="#334155">
          {m}
        </text>
      ))}
      {yTicks.map((v, i) => (
        <text key={`yt-${i}`} x={PAD.left - 7} y={toY(v) + 3.5} textAnchor="end" fontSize={10} fill="#334155">
          {yMax >= 0.4 ? v.toFixed(2) : v.toFixed(3)}
        </text>
      ))}
      <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize={12.5} fontWeight={600} fill="#172b4d">
        <tspan fontFamily='"KaTeX_Main", "Times New Roman", Georgia, serif'>Data size </tspan>
        <tspan fontFamily='"KaTeX_Math", "Times New Roman", Georgia, serif' fontStyle="italic">
          M
        </tspan>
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
        RMS Uncertainty
      </text>
    </svg>
  );
}
