import { useId, useMemo } from 'react';
import type { MouseEvent } from 'react';

export interface BandLayer {
  readonly t: readonly number[];
  readonly lower: readonly number[];
  readonly upper: readonly number[];
  readonly color: string;
  readonly opacity?: number;
}

export interface CurveLayer {
  readonly t: readonly number[];
  readonly y: readonly number[];
  readonly color: string;
  readonly width?: number;
  readonly dashed?: boolean;
  readonly opacity?: number;
}

export interface PointSeries {
  readonly t: readonly number[];
  readonly y: readonly number[];
  readonly sigma?: readonly number[];
  readonly color: string;
  readonly radius?: number;
  /** Optional per-point radii (e.g. Pairs Bootstrap draw multiplicity) */
  readonly radii?: readonly number[];
  readonly opacity?: number;
}

export interface IntervalMarker {
  readonly x: number;
  readonly lower: number;
  readonly upper: number;
  readonly color: string;
  readonly width?: number;
}

export interface PredictionBandPlotProps {
  readonly xDomain: readonly [number, number];
  readonly yDomain?: readonly [number, number];
  readonly bands?: readonly BandLayer[];
  readonly curves?: readonly CurveLayer[];
  readonly points?: readonly PointSeries[];
  readonly intervalMarkers?: readonly IntervalMarker[];
  readonly shadedZones?: readonly { readonly start: number; readonly end: number; readonly color: string }[];
  readonly verticalLine?: { readonly x: number; readonly color: string; readonly label?: string } | null;
  readonly xLabel?: string;
  readonly yLabel?: string;
  readonly height?: number;
  readonly onClickCanvas?: (t: number, y: number) => void;
}

const W = 480;
const PAD = { left: 48, right: 16, top: 14, bottom: 36 };
const PW = W - PAD.left - PAD.right;

export function PredictionBandPlot({
  xDomain,
  yDomain,
  bands,
  curves,
  points,
  intervalMarkers,
  shadedZones,
  verticalLine,
  xLabel = 't',
  yLabel = 'y(t)',
  height = 280,
  onClickCanvas,
}: PredictionBandPlotProps) {
  const H = height;
  const PH = H - PAD.top - PAD.bottom;
  const clipId = useId();
  const computedYDomain = useMemo((): readonly [number, number] => {
    if (yDomain) return yDomain;
    let lo = Infinity;
    let hi = -Infinity;
    const consider = (v: number) => {
      if (Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    };
    curves?.forEach((c) => c.y.forEach(consider));
    points?.forEach((p) => {
      p.y.forEach((v, i) => {
        const s = p.sigma?.[i] ?? 0;
        consider(v - s);
        consider(v + s);
      });
    });
    bands?.forEach((b) => {
      b.lower.forEach(consider);
      b.upper.forEach(consider);
    });
    intervalMarkers?.forEach((im) => {
      consider(im.lower);
      consider(im.upper);
    });
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi - lo < 1e-4) {
      return [-0.5, 1.5];
    }
    const pad = 0.08 * (hi - lo);
    return [lo - pad, hi + pad];
  }, [yDomain, bands, curves, points, intervalMarkers]);

  const toX = (x: number) =>
    PAD.left + ((x - xDomain[0]) / Math.max(xDomain[1] - xDomain[0], 1e-9)) * PW;
  const toY = (y: number) =>
    PAD.top + PH - ((y - computedYDomain[0]) / Math.max(computedYDomain[1] - computedYDomain[0], 1e-9)) * PH;

  const handleClick = (e: MouseEvent<SVGSVGElement>) => {
    if (!onClickCanvas) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = ((e.clientX - rect.left) / rect.width) * W;
    const sy = ((e.clientY - rect.top) / rect.height) * H;
    if (sx < PAD.left || sx > PAD.left + PW || sy < PAD.top || sy > PAD.top + PH) return;
    const tVal = xDomain[0] + ((sx - PAD.left) / PW) * (xDomain[1] - xDomain[0]);
    const yVal = computedYDomain[0] + ((PAD.top + PH - sy) / PH) * (computedYDomain[1] - computedYDomain[0]);
    onClickCanvas(tVal, yVal);
  };

  const xTicks = Array.from({ length: 5 }, (_, i) => xDomain[0] + ((xDomain[1] - xDomain[0]) * i) / 4);
  const yTicks = Array.from(
    { length: 5 },
    (_, i) => computedYDomain[0] + ((computedYDomain[1] - computedYDomain[0]) * i) / 4,
  );

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="viz-svg"
      onClick={handleClick}
      style={{ cursor: onClickCanvas ? 'crosshair' : 'default' }}
    >
      <defs>
        <clipPath id={clipId}>
          <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
        </clipPath>
      </defs>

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
        {shadedZones?.map((z, zi) => (
          <rect
            key={zi}
            x={toX(z.start)}
            y={PAD.top}
            width={Math.max(0, toX(z.end) - toX(z.start))}
            height={PH}
            fill={z.color}
          />
        ))}

        {bands?.map((band, bi) => {
          if (band.t.length < 2) return null;
          const topPts = band.t.map((t, i) => `${toX(t).toFixed(1)},${toY(band.upper[i]!).toFixed(1)}`);
          const botPts = [...band.t]
            .reverse()
            .map((t, idx) => {
              const origIdx = band.t.length - 1 - idx;
              return `${toX(t).toFixed(1)},${toY(band.lower[origIdx]!).toFixed(1)}`;
            });
          return (
            <polygon
              key={bi}
              points={[...topPts, ...botPts].join(' ')}
              fill={band.color}
              fillOpacity={band.opacity ?? 0.24}
            />
          );
        })}

        {curves?.map((c, ci) => {
          const d = c.t
            .map((t, i) => `${i === 0 ? 'M' : 'L'} ${toX(t).toFixed(1)} ${toY(c.y[i]!).toFixed(1)}`)
            .join(' ');
          return (
            <path
              key={ci}
              d={d}
              fill="none"
              stroke={c.color}
              strokeWidth={c.width ?? 2}
              strokeOpacity={c.opacity ?? 1}
              strokeDasharray={c.dashed ? '5 4' : undefined}
            />
          );
        })}

        {verticalLine ? (
          <g>
            <line
              x1={toX(verticalLine.x)}
              y1={PAD.top}
              x2={toX(verticalLine.x)}
              y2={PAD.top + PH}
              stroke={verticalLine.color}
              strokeWidth={1.6}
              strokeDasharray="4 3"
            />
            {verticalLine.label ? (
              <text
                x={toX(verticalLine.x) + 4}
                y={PAD.top + 14}
                fontSize={10}
                fontWeight={700}
                fill={verticalLine.color}
              >
                {verticalLine.label}
              </text>
            ) : null}
          </g>
        ) : null}

        {intervalMarkers?.map((im, ii) => {
          const cx = toX(im.x);
          const yLo = toY(im.lower);
          const yHi = toY(im.upper);
          const w = im.width ?? 3.0;
          return (
            <g key={`im-${ii}`}>
              <line x1={cx} y1={yLo} x2={cx} y2={yHi} stroke={im.color} strokeWidth={w} strokeLinecap="round" />
              <line x1={cx - 5.5} y1={yLo} x2={cx + 5.5} y2={yLo} stroke={im.color} strokeWidth={w * 0.85} strokeLinecap="round" />
              <line x1={cx - 5.5} y1={yHi} x2={cx + 5.5} y2={yHi} stroke={im.color} strokeWidth={w * 0.85} strokeLinecap="round" />
            </g>
          );
        })}

        {points?.map((ps, pi) => (
          <g key={pi}>
            {ps.t.map((t, i) => {
              const cx = toX(t);
              const cy = toY(ps.y[i]!);
              const sig = ps.sigma?.[i];
              return (
                <g key={i}>
                  {sig ? (
                    <>
                      <line
                        x1={cx}
                        y1={toY(ps.y[i]! - sig)}
                        x2={cx}
                        y2={toY(ps.y[i]! + sig)}
                        stroke={ps.color}
                        strokeWidth={1.2}
                        strokeOpacity={0.8}
                      />
                      <line
                        x1={cx - 3}
                        y1={toY(ps.y[i]! - sig)}
                        x2={cx + 3}
                        y2={toY(ps.y[i]! - sig)}
                        stroke={ps.color}
                        strokeWidth={1.1}
                      />
                      <line
                        x1={cx - 3}
                        y1={toY(ps.y[i]! + sig)}
                        x2={cx + 3}
                        y2={toY(ps.y[i]! + sig)}
                        stroke={ps.color}
                        strokeWidth={1.1}
                      />
                    </>
                  ) : null}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={ps.radii?.[i] ?? ps.radius ?? 3.6}
                    fill={ps.color}
                    fillOpacity={ps.opacity ?? 0.92}
                    stroke="#ffffff"
                    strokeWidth={0.8}
                  />
                </g>
              );
            })}
          </g>
        ))}
      </g>

      <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="#94a3b8" strokeWidth={1} />
      {xTicks.map((v, i) => (
        <text key={i} x={toX(v)} y={PAD.top + PH + 15} textAnchor="middle" fontSize={10} fill="#334155">
          {v.toFixed(1)}
        </text>
      ))}
      {yTicks.map((v, i) => (
        <text key={i} x={PAD.left - 7} y={toY(v) + 3.5} textAnchor="end" fontSize={10} fill="#334155">
          {v.toFixed(2)}
        </text>
      ))}
      <text
        x={PAD.left + PW / 2}
        y={H - 4}
        textAnchor="middle"
        fontSize={13}
        fontWeight={600}
        fill="#172b4d"
        fontFamily={xLabel.length <= 3 ? '"KaTeX_Math", "Times New Roman", Georgia, serif' : undefined}
        fontStyle={xLabel.length <= 3 ? 'italic' : undefined}
      >
        {xLabel}
      </text>
      <text
        x={14}
        y={PAD.top + PH / 2}
        textAnchor="middle"
        fontSize={yLabel === 'y(t)' ? 13 : 11.5}
        fontWeight={600}
        fill="#172b4d"
        transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
      >
        {yLabel === 'y(t)' ? (
          <>
            <tspan fontFamily='"KaTeX_Math", "Times New Roman", Georgia, serif' fontStyle="italic">
              y
            </tspan>
            <tspan fontFamily='"KaTeX_Main", "Times New Roman", Georgia, serif'>(</tspan>
            <tspan fontFamily='"KaTeX_Math", "Times New Roman", Georgia, serif' fontStyle="italic">
              t
            </tspan>
            <tspan fontFamily='"KaTeX_Main", "Times New Roman", Georgia, serif'>)</tspan>
          </>
        ) : (
          yLabel
        )}
      </text>
    </svg>
  );
}
