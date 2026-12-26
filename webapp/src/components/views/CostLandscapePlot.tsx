import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent } from 'react';
import type { Bounds, ContourLevel, CostGrid } from '../../math';

export interface ScatterLayer {
  readonly points: readonly (readonly [number, number])[];
  readonly color: string;
  readonly radius?: number;
  readonly opacity?: number;
  readonly label?: string;
}

export interface PolylineLayer {
  readonly points: readonly (readonly [number, number])[];
  readonly color: string;
  readonly width?: number;
  readonly dashed?: boolean;
  /** Optional custom SVG stroke-dasharray (e.g. '2 3' for dotted) */
  readonly dashArray?: string;
  readonly opacity?: number;
}

export interface ArrowLayer {
  readonly from: readonly [number, number];
  readonly to: readonly [number, number];
  readonly color: string;
  readonly width?: number;
  readonly opacity?: number;
  /** Draw a directional arrowhead triangle at `to` */
  readonly head?: boolean;
}

export interface RingMarker {
  readonly pt: readonly [number, number];
  readonly radiusPx: number;
  readonly color: string;
  readonly opacity?: number;
  readonly width?: number;
  readonly dashed?: boolean;
}

export interface MarginalHistogramConfig {
  readonly binsX: readonly number[];
  readonly binsY: readonly number[];
  /** Optional reference Gaussian [mean, std] (e.g. 1C Laplace marginal) drawn as dashed pink curve */
  readonly refGaussianX?: readonly [number, number];
  readonly refGaussianY?: readonly [number, number];
  readonly color?: string;
  readonly refColor?: string;
}

export interface MarginalCurveSeries {
  readonly id?: string;
  /** Pairs of [paramValue, normalizedHeight] with normalizedHeight in [0, 1] */
  readonly points: readonly (readonly [number, number])[];
  readonly color: string;
  readonly width?: number;
  readonly dashed?: boolean;
  readonly dashArray?: string;
  readonly opacity?: number;
  /** Optional translucent fill under the curve (0 = stroke only) */
  readonly fillOpacity?: number;
}

export interface MarginalCurvesConfig {
  readonly curvesX: readonly MarginalCurveSeries[];
  readonly curvesY: readonly MarginalCurveSeries[];
  /** Optional corner label lines in the top-right box between both strips */
  readonly title?: string;
  readonly subtitle?: string;
}

export interface ColoredScatterPoint {
  readonly pt: readonly [number, number];
  readonly color: string;
}

export interface CostPlotPanZoom {
  readonly enabled: boolean;
  readonly onZoomAt: (factor: number, anchor: readonly [number, number]) => void;
  readonly onPanBy: (dx: number, dy: number) => void;
  readonly onReset?: () => void;
}

export interface DraggableMarkerConfig {
  readonly pt: readonly [number, number];
  readonly color: string;
  readonly shape?: 'circle' | 'square' | 'triangle';
  /** When true (and panZoom is not active), pointer-down anywhere in the plot starts dragging */
  readonly allowCanvasDrag?: boolean;
  /** When true, marker stays visible as a reference but cannot be dragged (e.g. during MCMC playback) */
  readonly disabled?: boolean;
  readonly ariaLabel?: string;
  readonly onChange: (nextPt: readonly [number, number]) => void;
}

export interface CostLandscapePlotProps {
  readonly costGrid: CostGrid;
  readonly contours: readonly ContourLevel[];
  readonly bounds: readonly [Bounds, Bounds];
  /** Optional fixed [minCost, maxCost] so heatmap colors stay steady while zooming/panning */
  readonly costRange?: readonly [number, number];
  readonly xLabel?: string;
  readonly yLabel?: string;
  readonly optimum?: readonly [number, number];
  readonly secondaryMarkers?: readonly {
    readonly pt: readonly [number, number];
    readonly color: string;
    readonly shape?: 'circle' | 'square' | 'triangle';
    readonly opacity?: number;
    readonly label?: string;
  }[];
  readonly showFold?: boolean;
  readonly scatterLayers?: readonly ScatterLayer[];
  readonly coloredPoints?: readonly ColoredScatterPoint[];
  readonly polylines?: readonly PolylineLayer[];
  readonly arrows?: readonly ArrowLayer[];
  readonly ringMarkers?: readonly RingMarker[];
  readonly marginals?: MarginalHistogramConfig;
  readonly marginalCurves?: MarginalCurvesConfig;
  readonly highlightPoint?: readonly [number, number] | null;
  /** Optional scroll-to-zoom & drag-to-pan controller */
  readonly panZoom?: CostPlotPanZoom;
  /** Optional interactive draggable point marker (e.g. Laplace prior mean μ₀) */
  readonly draggableMarker?: DraggableMarkerConfig;
}

function perceptualColor(t: number): [number, number, number] {
  // Perceptual light-to-deep viridis-inspired palette matching scientific heatmaps
  const u = Math.max(0, Math.min(1, t));
  const stops: readonly [number, number, number, number][] = [
    [0.0, 252, 250, 212],
    [0.25, 168, 221, 181],
    [0.5, 65, 182, 196],
    [0.75, 44, 127, 184],
    [1.0, 37, 52, 148],
  ];
  for (let i = 0; i < stops.length - 1; i += 1) {
    const a = stops[i]!;
    const b = stops[i + 1]!;
    if (u <= b[0]) {
      const f = (u - a[0]) / Math.max(b[0] - a[0], 1e-9);
      return [
        Math.round(a[1] + f * (b[1] - a[1])),
        Math.round(a[2] + f * (b[2] - a[2])),
        Math.round(a[3] + f * (b[3] - a[3])),
      ];
    }
  }
  return [37, 52, 148];
}

function formatTick(val: number, span: number): string {
  const cleaned = Math.abs(val) < 1e-10 ? 0 : val;
  if (span >= 1.2) return cleaned.toFixed(1);
  if (span >= 0.12) return cleaned.toFixed(2);
  return cleaned.toFixed(3);
}

const SUBSCRIPT_MAP: Readonly<Record<string, string>> = {
  '₀': '0',
  '₁': '1',
  '₂': '2',
  '₃': '3',
  '₄': '4',
  '₅': '5',
};

function renderTexAxisLabel(label: string) {
  const mathSerif = '"KaTeX_Math", "Times New Roman", Georgia, serif';
  const mainSerif = '"KaTeX_Main", "Times New Roman", Georgia, serif';
  const match = /^(ln\s+)?([A-Za-zθφσμ]+)([₀₁₂₃₄₅])$/.exec(label.trim());
  if (!match) {
    return (
      <tspan fontFamily={mathSerif} fontStyle="italic">
        {label}
      </tspan>
    );
  }
  const [, prefix, sym, subChar] = match;
  const sub = SUBSCRIPT_MAP[subChar!] ?? subChar!;
  return (
    <>
      {prefix ? (
        <tspan fontFamily={mainSerif} fontStyle="normal">
          ln{' '}
        </tspan>
      ) : null}
      <tspan fontFamily={mathSerif} fontStyle="italic">
        {sym}
      </tspan>
      <tspan fontFamily={mainSerif} fontStyle="normal" fontSize={9.5} dy={3}>
        {sub}
      </tspan>
    </>
  );
}

const BASE_W = 420;
const BASE_H = 340;
const MARGINAL_W = 540;
const MARGINAL_H = 420;
const BASE_PAD = { left: 48, right: 16, top: 14, bottom: 38 };

export function CostLandscapePlot({
  costGrid,
  contours,
  bounds,
  costRange,
  xLabel = 'θ₁',
  yLabel = 'θ₂',
  optimum,
  secondaryMarkers,
  showFold = false,
  scatterLayers,
  coloredPoints,
  polylines,
  arrows,
  ringMarkers,
  marginals,
  marginalCurves,
  highlightPoint,
  panZoom,
  draggableMarker,
}: CostLandscapePlotProps) {
  const clipId = useId();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const panLastRef = useRef<{ x: number; y: number } | null>(null);
  const markerDraggingRef = useRef(false);
  const [isDragging, setIsDragging] = useState(false);
  const [isMarkerDragging, setIsMarkerDragging] = useState(false);

  const hasMarginals = Boolean(marginals || marginalCurves);
  const W = hasMarginals ? MARGINAL_W : BASE_W;
  const H = hasMarginals ? MARGINAL_H : BASE_H;
  const PAD = hasMarginals
    ? { left: BASE_PAD.left, right: 86, top: 76, bottom: BASE_PAD.bottom }
    : BASE_PAD;
  const PW = W - PAD.left - PAD.right;
  const PH = H - PAD.top - PAD.bottom;

  const [bx, by] = bounds;
  const spanX = Math.max(bx[1] - bx[0], 1e-9);
  const spanY = Math.max(by[1] - by[0], 1e-9);

  const toX = (x: number) => PAD.left + ((x - bx[0]) / spanX) * PW;
  const toY = (y: number) => PAD.top + PH - ((y - by[0]) / spanY) * PH;

  const clientToParam = useCallback(
    (clientX: number, clientY: number): [number, number] | null => {
      const svg = svgRef.current;
      if (!svg) return null;
      const rect = svg.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const svgX = ((clientX - rect.left) / rect.width) * W;
      const svgY = ((clientY - rect.top) / rect.height) * H;
      const u = Math.min(1, Math.max(0, (svgX - PAD.left) / PW));
      const v = Math.min(1, Math.max(0, 1 - (svgY - PAD.top) / PH));
      return [bx[0] + u * spanX, by[0] + v * spanY];
    },
    [bx, by, spanX, spanY, W, H, PAD.left, PAD.top, PW, PH],
  );

  // Non-passive wheel listener for smooth cursor-anchored zoom
  useEffect(() => {
    if (!panZoom?.enabled) return undefined;
    const svg = svgRef.current;
    if (!svg) return undefined;

    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      event.stopPropagation();
      const anchor = clientToParam(event.clientX, event.clientY);
      if (!anchor) return;
      const factor = Math.exp(-event.deltaY * 0.0018);
      panZoom.onZoomAt(factor, anchor);
    };

    svg.addEventListener('wheel', onWheel, { passive: false });
    return () => svg.removeEventListener('wheel', onWheel);
  }, [panZoom, clientToParam]);

  const handlePointerDown = (event: ReactPointerEvent<SVGRectElement>) => {
    if (!panZoom?.enabled) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    panLastRef.current = { x: event.clientX, y: event.clientY };
    setIsDragging(true);
  };

  const handlePointerMove = (event: ReactPointerEvent<SVGRectElement>) => {
    if (!panZoom?.enabled || !panLastRef.current) return;
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const plotPxW = (PW / W) * rect.width;
    const plotPxH = (PH / H) * rect.height;
    if (plotPxW <= 0 || plotPxH <= 0) return;

    const dpx = event.clientX - panLastRef.current.x;
    const dpy = event.clientY - panLastRef.current.y;
    panLastRef.current = { x: event.clientX, y: event.clientY };

    const dx = -(dpx / plotPxW) * spanX;
    const dy = (dpy / plotPxH) * spanY;
    panZoom.onPanBy(dx, dy);
  };

  const handlePointerEnd = (event: ReactPointerEvent<SVGRectElement>) => {
    if (!panLastRef.current) return;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    panLastRef.current = null;
    setIsDragging(false);
  };

  const handleMarkerPointerDown = (event: ReactPointerEvent<SVGElement>) => {
    if (!draggableMarker || draggableMarker.disabled) return;
    event.stopPropagation();
    event.currentTarget.setPointerCapture(event.pointerId);
    markerDraggingRef.current = true;
    setIsMarkerDragging(true);
    const next = clientToParam(event.clientX, event.clientY);
    if (next) draggableMarker.onChange(next);
  };

  const handleMarkerPointerMove = (event: ReactPointerEvent<SVGElement>) => {
    if (!draggableMarker || draggableMarker.disabled || !markerDraggingRef.current) return;
    event.stopPropagation();
    const next = clientToParam(event.clientX, event.clientY);
    if (next) draggableMarker.onChange(next);
  };

  const handleMarkerPointerEnd = (event: ReactPointerEvent<SVGElement>) => {
    if (!markerDraggingRef.current) return;
    event.stopPropagation();
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    markerDraggingRef.current = false;
    setIsMarkerDragging(false);
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const n = costGrid.resolution;
    const img = ctx.createImageData(n, n);
    const minC = costRange ? costRange[0] : costGrid.minCost;
    const maxC = costRange ? costRange[1] : costGrid.maxCost;
    const span = Math.max(maxC - minC, 1e-4);
    const scale = span * 0.04;
    const maxLog = Math.log1p(span / scale);

    for (let row = 0; row < n; row += 1) {
      const py = n - 1 - row;
      for (let col = 0; col < n; col += 1) {
        const val = costGrid.values[row * n + col]!;
        const normVal = Number.isFinite(val)
          ? Math.log1p(Math.max(0, val - minC) / scale) / Math.max(maxLog, 1e-6)
          : 1;
        const [r, g, b] = perceptualColor(normVal);
        const idx = (py * n + col) * 4;
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = b;
        img.data[idx + 3] = 235;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [costGrid, costRange]);

  const xTicks = useMemo(
    () => Array.from({ length: 5 }, (_, i) => bx[0] + (spanX * i) / 4),
    [bx, spanX],
  );
  const yTicks = useMemo(
    () => Array.from({ length: 5 }, (_, i) => by[0] + (spanY * i) / 4),
    [by, spanY],
  );

  // Pack each contour level into a single memoized SVG path so 60 FPS animation stays featherlight
  const contourPaths = useMemo(
    () =>
      contours.map((lvl) => {
        let d = '';
        for (let si = 0; si < lvl.segments.length; si += 1) {
          const seg = lvl.segments[si]!;
          const x1 = PAD.left + ((seg[0][0] - bx[0]) / spanX) * PW;
          const y1 = PAD.top + PH - ((seg[0][1] - by[0]) / spanY) * PH;
          const x2 = PAD.left + ((seg[1][0] - bx[0]) / spanX) * PW;
          const y2 = PAD.top + PH - ((seg[1][1] - by[0]) / spanY) * PH;
          d += `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} `;
        }
        return d;
      }),
    [contours, bx, by, spanX, spanY, PAD.left, PAD.top, PW, PH],
  );

  return (
    <div
      style={{
        position: 'relative',
        width: '100%',
        height: '100%',
        containerType: 'size',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
      }}
    >
      <div
        style={{
          position: 'relative',
          aspectRatio: `${W} / ${H}`,
          width: `min(100cqw, calc(100cqh * ${W} / ${H}))`,
          maxWidth: '100%',
          maxHeight: '100%',
        }}
      >
        <canvas
          ref={canvasRef}
          width={costGrid.resolution}
          height={costGrid.resolution}
          style={{
            position: 'absolute',
            left: `${(PAD.left / W) * 100}%`,
            top: `${(PAD.top / H) * 100}%`,
            width: `${(PW / W) * 100}%`,
            height: `${(PH / H) * 100}%`,
            imageRendering: 'auto',
            pointerEvents: 'none',
          }}
        />
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="viz-svg"
          style={{
            position: 'relative',
            zIndex: 1,
            touchAction:
              panZoom?.enabled || (draggableMarker && !draggableMarker.disabled) ? 'none' : undefined,
          }}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
            {marginalCurves ? (
              <>
                <clipPath id={`${clipId}-mx`}>
                  <rect x={PAD.left} y={6} width={PW} height={PAD.top - 11} />
                </clipPath>
                <clipPath id={`${clipId}-my`}>
                  <rect
                    x={PAD.left + PW + 5}
                    y={PAD.top}
                    width={W - (PAD.left + PW + 5) - 6}
                    height={PH}
                  />
                </clipPath>
              </>
            ) : null}
          </defs>

          <g clipPath={`url(#${clipId})`}>
            {contourPaths.map((d, li) =>
              d ? (
                <path
                  key={li}
                  d={d}
                  stroke="#172b4d"
                  strokeOpacity={0.34}
                  strokeWidth={0.85}
                  fill="none"
                />
              ) : null,
            )}

            {showFold ? (
              <line
                x1={toX(Math.max(bx[0], by[0]))}
                y1={toY(Math.max(bx[0], by[0]))}
                x2={toX(Math.min(bx[1], by[1]))}
                y2={toY(Math.min(bx[1], by[1]))}
                stroke="#b45309"
                strokeWidth={1.3}
                strokeDasharray="5 4"
              />
            ) : null}

            {scatterLayers?.map((layer, li) => (
              <g key={li} fill={layer.color} fillOpacity={layer.opacity ?? 0.55}>
                {layer.points.map((pt, pi) => (
                  <circle key={pi} cx={toX(pt[0])} cy={toY(pt[1])} r={layer.radius ?? 2.3} />
                ))}
              </g>
            ))}

            {coloredPoints?.map((item, pi) => (
              <circle
                key={`cp-${pi}`}
                cx={toX(item.pt[0])}
                cy={toY(item.pt[1])}
                r={1.85}
                fill={item.color}
                fillOpacity={0.56}
                stroke="#ffffff"
                strokeOpacity={0.45}
                strokeWidth={0.35}
              />
            ))}

            {polylines?.map((line, li) => {
              const d = line.points
                .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(pt[0]).toFixed(1)} ${toY(pt[1]).toFixed(1)}`)
                .join(' ');
              const dash = line.dashArray ?? (line.dashed ? '6 4' : undefined);
              return (
                <path
                  key={li}
                  d={d}
                  fill="none"
                  stroke={line.color}
                  strokeWidth={line.width ?? 2.1}
                  strokeOpacity={line.opacity ?? 1}
                  strokeDasharray={dash}
                />
              );
            })}

            {arrows?.map((arr, ai) => {
              const x1 = toX(arr.from[0]);
              const y1 = toY(arr.from[1]);
              const x2 = toX(arr.to[0]);
              const y2 = toY(arr.to[1]);
              const dx = x2 - x1;
              const dy = y2 - y1;
              const len = Math.hypot(dx, dy);
              if (!arr.head || len < 6) {
                return (
                  <line
                    key={ai}
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    stroke={arr.color}
                    strokeWidth={arr.width ?? 2.4}
                    strokeOpacity={arr.opacity ?? 1}
                    strokeLinecap="round"
                  />
                );
              }
              const ux = dx / len;
              const uy = dy / len;
              const headLen = 8.5;
              const headHalfW = 4.2;
              const bx = x2 - ux * headLen;
              const by = y2 - uy * headLen;
              const lx = bx - uy * headHalfW;
              const ly = by + ux * headHalfW;
              const rx = bx + uy * headHalfW;
              const ry = by - ux * headHalfW;
              return (
                <g key={ai} opacity={arr.opacity ?? 1}>
                  <line
                    x1={x1}
                    y1={y1}
                    x2={bx}
                    y2={by}
                    stroke={arr.color}
                    strokeWidth={arr.width ?? 2.4}
                    strokeLinecap="round"
                  />
                  <polygon
                    points={`${x2.toFixed(1)},${y2.toFixed(1)} ${lx.toFixed(1)},${ly.toFixed(1)} ${rx.toFixed(1)},${ry.toFixed(1)}`}
                    fill={arr.color}
                  />
                </g>
              );
            })}

            {ringMarkers?.map((rm, ri) => (
              <circle
                key={`rm-${ri}`}
                cx={toX(rm.pt[0])}
                cy={toY(rm.pt[1])}
                r={Math.max(1, rm.radiusPx)}
                fill="none"
                stroke={rm.color}
                strokeWidth={rm.width ?? 1.8}
                strokeOpacity={rm.opacity ?? 0.75}
                strokeDasharray={rm.dashed ? '4 3' : undefined}
              />
            ))}

            {optimum ? (
              <circle
                cx={toX(optimum[0])}
                cy={toY(optimum[1])}
                r={5.0}
                fill="#f59e0b"
                stroke="#172b4d"
                strokeWidth={1.5}
              />
            ) : null}

            {secondaryMarkers?.map((m, mi) => {
              const cx = toX(m.pt[0]);
              const cy = toY(m.pt[1]);
              const op = m.opacity ?? 1;
              if (m.shape === 'square') {
                return (
                  <rect
                    key={mi}
                    x={cx - 4.5}
                    y={cy - 4.5}
                    width={9}
                    height={9}
                    fill={m.color}
                    fillOpacity={op}
                    stroke="#ffffff"
                    strokeOpacity={op}
                    strokeWidth={1.3}
                  />
                );
              }
              if (m.shape === 'triangle') {
                return (
                  <polygon
                    key={mi}
                    points={`${cx},${cy - 5.5} ${cx - 5},${cy + 4.5} ${cx + 5},${cy + 4.5}`}
                    fill={m.color}
                    fillOpacity={op}
                    stroke="#ffffff"
                    strokeOpacity={op}
                    strokeWidth={1.2}
                  />
                );
              }
              return (
                <circle
                  key={mi}
                  cx={cx}
                  cy={cy}
                  r={4.5}
                  fill={m.color}
                  fillOpacity={op}
                  stroke="#ffffff"
                  strokeOpacity={op}
                  strokeWidth={1.3}
                />
              );
            })}

            {highlightPoint ? (
              <circle
                cx={toX(highlightPoint[0])}
                cy={toY(highlightPoint[1])}
                r={6}
                fill="#4f46e5"
                stroke="#ffffff"
                strokeWidth={1.8}
              />
            ) : null}
          </g>

          {/* Transparent pan/zoom interaction hit-layer over the plot interior */}
          {panZoom?.enabled ? (
            <rect
              x={PAD.left}
              y={PAD.top}
              width={PW}
              height={PH}
              fill="transparent"
              style={{ cursor: isDragging ? 'grabbing' : 'grab' }}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerEnd}
              onPointerCancel={handlePointerEnd}
              onDoubleClick={() => panZoom.onReset?.()}
            />
          ) : draggableMarker?.allowCanvasDrag && !draggableMarker.disabled ? (
            <rect
              x={PAD.left}
              y={PAD.top}
              width={PW}
              height={PH}
              fill="transparent"
              style={{ cursor: isMarkerDragging ? 'grabbing' : 'crosshair' }}
              onPointerDown={handleMarkerPointerDown}
              onPointerMove={handleMarkerPointerMove}
              onPointerUp={handleMarkerPointerEnd}
              onPointerCancel={handleMarkerPointerEnd}
            />
          ) : null}

          {/* Interactive draggable marker rendered above interaction layer */}
          {draggableMarker ? (() => {
            const cx = toX(draggableMarker.pt[0]);
            const cy = toY(draggableMarker.pt[1]);
            const shape = draggableMarker.shape ?? 'circle';
            const isLocked = Boolean(draggableMarker.disabled);
            return (
              <g
                clipPath={`url(#${clipId})`}
                role="slider"
                aria-label={draggableMarker.ariaLabel ?? 'Draggable parameter marker'}
                aria-disabled={isLocked || undefined}
                style={{ cursor: isLocked ? 'not-allowed' : isMarkerDragging ? 'grabbing' : 'grab' }}
                onPointerDown={isLocked ? undefined : handleMarkerPointerDown}
                onPointerMove={isLocked ? undefined : handleMarkerPointerMove}
                onPointerUp={isLocked ? undefined : handleMarkerPointerEnd}
                onPointerCancel={isLocked ? undefined : handleMarkerPointerEnd}
              >
                {isLocked ? <title>Pause animation to move prior mean μ₀</title> : null}
                {/* Soft interactive halo + generous invisible grab target */}
                <circle
                  cx={cx}
                  cy={cy}
                  r={isLocked ? 9.5 : isMarkerDragging ? 13.5 : 10.5}
                  fill={draggableMarker.color}
                  fillOpacity={isLocked ? 0.06 : isMarkerDragging ? 0.22 : 0.13}
                  stroke={draggableMarker.color}
                  strokeOpacity={isLocked ? 0.35 : isMarkerDragging ? 0.75 : 0.45}
                  strokeDasharray={isLocked ? '2.5 2' : undefined}
                  strokeWidth={1.1}
                />
                {!isLocked ? <circle cx={cx} cy={cy} r={17} fill="transparent" /> : null}
                {shape === 'triangle' ? (
                  <polygon
                    points={`${cx},${cy - 6.5} ${cx - 5.8},${cy + 5} ${cx + 5.8},${cy + 5}`}
                    fill={draggableMarker.color}
                    stroke="#ffffff"
                    strokeWidth={1.4}
                  />
                ) : shape === 'square' ? (
                  <rect
                    x={cx - 5}
                    y={cy - 5}
                    width={10}
                    height={10}
                    fill={draggableMarker.color}
                    stroke="#ffffff"
                    strokeWidth={1.4}
                  />
                ) : (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={5.5}
                    fill={draggableMarker.color}
                    stroke="#ffffff"
                    strokeWidth={1.5}
                  />
                )}
              </g>
            );
          })() : null}

          {/* Axes & ticks */}
          <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="#94a3b8" strokeWidth={1} />

          {/* Optional Chi-Feng style top & right live marginal distribution strips */}
          {marginals ? (() => {
            const barColor = marginals.color ?? '#0f766e';
            const refColor = marginals.refColor ?? '#db2777';
            const stripGap = 5;
            const topBaseY = PAD.top - stripGap;
            const topH = PAD.top - stripGap - 6;
            const rightBaseX = PAD.left + PW + stripGap;
            const rightW = W - rightBaseX - 6;

            // Top marginal (X / θ₁)
            const nX = Math.max(1, marginals.binsX.length);
            const sumX = marginals.binsX.reduce((a, v) => a + v, 0);
            const binWX = spanX / nX;
            const densX = marginals.binsX.map((c) => (sumX > 0 ? c / (sumX * binWX) : 0));
            const maxBarX = Math.max(0, ...densX);
            const refX = marginals.refGaussianX;
            const refPeakX =
              refX && Number.isFinite(refX[1]) && refX[1] > 1e-6
                ? 1 / (refX[1] * Math.sqrt(2 * Math.PI))
                : 0;
            const scaleX = Math.max(maxBarX, refPeakX, 1e-9);
            const barPxW = PW / nX;

            let refPathX = '';
            if (refX && refPeakX > 0) {
              const pts: string[] = [];
              for (let i = 0; i <= 60; i += 1) {
                const xv = bx[0] + (spanX * i) / 60;
                const z = (xv - refX[0]) / refX[1];
                const pdf = Math.exp(-0.5 * z * z) * refPeakX;
                const px = toX(xv);
                const py = topBaseY - Math.min(1, pdf / scaleX) * topH * 0.94;
                pts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
              }
              refPathX = `M ${pts.join(' L ')}`;
            }

            // Right marginal (Y / θ₂)
            const nY = Math.max(1, marginals.binsY.length);
            const sumY = marginals.binsY.reduce((a, v) => a + v, 0);
            const binWY = spanY / nY;
            const densY = marginals.binsY.map((c) => (sumY > 0 ? c / (sumY * binWY) : 0));
            const maxBarY = Math.max(0, ...densY);
            const refY = marginals.refGaussianY;
            const refPeakY =
              refY && Number.isFinite(refY[1]) && refY[1] > 1e-6
                ? 1 / (refY[1] * Math.sqrt(2 * Math.PI))
                : 0;
            const scaleY = Math.max(maxBarY, refPeakY, 1e-9);
            const barPxH = PH / nY;

            let refPathY = '';
            if (refY && refPeakY > 0) {
              const pts: string[] = [];
              for (let i = 0; i <= 60; i += 1) {
                const yv = by[0] + (spanY * i) / 60;
                const z = (yv - refY[0]) / refY[1];
                const pdf = Math.exp(-0.5 * z * z) * refPeakY;
                const px = rightBaseX + Math.min(1, pdf / scaleY) * rightW * 0.94;
                const py = toY(yv);
                pts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
              }
              refPathY = `M ${pts.join(' L ')}`;
            }

            return (
              <g>
                {/* Top marginal background & baseline */}
                <rect
                  x={PAD.left}
                  y={6}
                  width={PW}
                  height={topH}
                  fill="#f8fafc"
                  fillOpacity={0.7}
                  stroke="#e2e8f0"
                  strokeWidth={0.75}
                />
                {densX.map((d, i) => {
                  const bh = (d / scaleX) * topH * 0.94;
                  if (bh <= 0.3) return null;
                  return (
                    <rect
                      key={`mx-${i}`}
                      x={PAD.left + i * barPxW + 0.4}
                      y={topBaseY - bh}
                      width={Math.max(1, barPxW - 0.8)}
                      height={bh}
                      fill={barColor}
                      fillOpacity={0.48}
                      stroke={barColor}
                      strokeOpacity={0.65}
                      strokeWidth={0.5}
                    />
                  );
                })}
                {refPathX ? (
                  <path
                    d={refPathX}
                    fill="none"
                    stroke={refColor}
                    strokeWidth={1.35}
                    strokeDasharray="3 2.5"
                    strokeOpacity={0.85}
                  />
                ) : null}
                <line
                  x1={PAD.left}
                  y1={topBaseY}
                  x2={PAD.left + PW}
                  y2={topBaseY}
                  stroke="#94a3b8"
                  strokeWidth={0.8}
                />

                {/* Right marginal background & baseline */}
                <rect
                  x={rightBaseX}
                  y={PAD.top}
                  width={rightW}
                  height={PH}
                  fill="#f8fafc"
                  fillOpacity={0.7}
                  stroke="#e2e8f0"
                  strokeWidth={0.75}
                />
                {densY.map((d, i) => {
                  const bw = (d / scaleY) * rightW * 0.94;
                  if (bw <= 0.3) return null;
                  const yTop = PAD.top + PH - (i + 1) * barPxH + 0.4;
                  return (
                    <rect
                      key={`my-${i}`}
                      x={rightBaseX}
                      y={yTop}
                      width={bw}
                      height={Math.max(1, barPxH - 0.8)}
                      fill={barColor}
                      fillOpacity={0.48}
                      stroke={barColor}
                      strokeOpacity={0.65}
                      strokeWidth={0.5}
                    />
                  );
                })}
                {refPathY ? (
                  <path
                    d={refPathY}
                    fill="none"
                    stroke={refColor}
                    strokeWidth={1.35}
                    strokeDasharray="3 2.5"
                    strokeOpacity={0.85}
                  />
                ) : null}
                <line
                  x1={rightBaseX}
                  y1={PAD.top}
                  x2={rightBaseX}
                  y2={PAD.top + PH}
                  stroke="#94a3b8"
                  strokeWidth={0.8}
                />
              </g>
            );
          })() : null}

          {/* Optional multi-method peak-normalized top & right marginal curve strips */}
          {!marginals && marginalCurves ? (() => {
            const stripGap = 5;
            const topBaseY = PAD.top - stripGap;
            const topH = PAD.top - stripGap - 6;
            const rightBaseX = PAD.left + PW + stripGap;
            const rightW = W - rightBaseX - 6;
            const peakScale = 0.91;

            const buildTopPaths = (series: MarginalCurveSeries) => {
              if (series.points.length < 2) return null;
              const coords: string[] = [];
              let firstX = 0;
              let lastX = 0;
              for (let i = 0; i < series.points.length; i += 1) {
                const pt = series.points[i]!;
                const px = toX(pt[0]);
                const h = Math.max(0, Math.min(1, Number.isFinite(pt[1]) ? pt[1] : 0));
                const py = topBaseY - h * topH * peakScale;
                if (i === 0) firstX = px;
                lastX = px;
                coords.push(`${px.toFixed(1)},${py.toFixed(1)}`);
              }
              const strokeD = `M ${coords.join(' L ')}`;
              const fillD = `${strokeD} L ${lastX.toFixed(1)},${topBaseY.toFixed(1)} L ${firstX.toFixed(1)},${topBaseY.toFixed(1)} Z`;
              return { strokeD, fillD };
            };

            const buildRightPaths = (series: MarginalCurveSeries) => {
              if (series.points.length < 2) return null;
              const coords: string[] = [];
              let firstY = 0;
              let lastY = 0;
              for (let i = 0; i < series.points.length; i += 1) {
                const pt = series.points[i]!;
                const h = Math.max(0, Math.min(1, Number.isFinite(pt[1]) ? pt[1] : 0));
                const px = rightBaseX + h * rightW * peakScale;
                const py = toY(pt[0]);
                if (i === 0) firstY = py;
                lastY = py;
                coords.push(`${px.toFixed(1)},${py.toFixed(1)}`);
              }
              const strokeD = `M ${coords.join(' L ')}`;
              const fillD = `${strokeD} L ${rightBaseX.toFixed(1)},${lastY.toFixed(1)} L ${rightBaseX.toFixed(1)},${firstY.toFixed(1)} Z`;
              return { strokeD, fillD };
            };

            const topItems = marginalCurves.curvesX
              .map((s) => ({ series: s, paths: buildTopPaths(s) }))
              .filter(
                (item): item is { series: MarginalCurveSeries; paths: { strokeD: string; fillD: string } } =>
                  item.paths !== null,
              );
            const rightItems = marginalCurves.curvesY
              .map((s) => ({ series: s, paths: buildRightPaths(s) }))
              .filter(
                (item): item is { series: MarginalCurveSeries; paths: { strokeD: string; fillD: string } } =>
                  item.paths !== null,
              );

            const topPeakY = topBaseY - topH * peakScale;
            const rightPeakX = rightBaseX + rightW * peakScale;

            return (
              <g>
                {/* Top marginal frame & peak=1 reference guide */}
                <rect
                  x={PAD.left}
                  y={6}
                  width={PW}
                  height={topH}
                  fill="#f8fafc"
                  fillOpacity={0.72}
                  stroke="#e2e8f0"
                  strokeWidth={0.75}
                />
                <line
                  x1={PAD.left}
                  y1={topPeakY}
                  x2={PAD.left + PW}
                  y2={topPeakY}
                  stroke="#cbd5e1"
                  strokeWidth={0.75}
                  strokeDasharray="2 3"
                />
                <g clipPath={`url(#${clipId}-mx)`}>
                  {topItems.map(({ series, paths }, idx) =>
                    (series.fillOpacity ?? 0) > 0 ? (
                      <path
                        key={`mxf-${series.id ?? idx}`}
                        d={paths.fillD}
                        fill={series.color}
                        fillOpacity={series.fillOpacity}
                        stroke="none"
                      />
                    ) : null,
                  )}
                  {topItems.map(({ series, paths }, idx) => (
                    <path
                      key={`mxs-${series.id ?? idx}`}
                      d={paths.strokeD}
                      fill="none"
                      stroke={series.color}
                      strokeWidth={series.width ?? 1.6}
                      strokeOpacity={series.opacity ?? 0.92}
                      strokeDasharray={series.dashArray ?? (series.dashed ? '5 3' : undefined)}
                      strokeLinejoin="round"
                      strokeLinecap="round"
                    />
                  ))}
                </g>
                <line
                  x1={PAD.left}
                  y1={topBaseY}
                  x2={PAD.left + PW}
                  y2={topBaseY}
                  stroke="#94a3b8"
                  strokeWidth={0.8}
                />

                {/* Right marginal frame & peak=1 reference guide */}
                <rect
                  x={rightBaseX}
                  y={PAD.top}
                  width={rightW}
                  height={PH}
                  fill="#f8fafc"
                  fillOpacity={0.72}
                  stroke="#e2e8f0"
                  strokeWidth={0.75}
                />
                <line
                  x1={rightPeakX}
                  y1={PAD.top}
                  x2={rightPeakX}
                  y2={PAD.top + PH}
                  stroke="#cbd5e1"
                  strokeWidth={0.75}
                  strokeDasharray="2 3"
                />
                <g clipPath={`url(#${clipId}-my)`}>
                  {rightItems.map(({ series, paths }, idx) =>
                    (series.fillOpacity ?? 0) > 0 ? (
                      <path
                        key={`myf-${series.id ?? idx}`}
                        d={paths.fillD}
                        fill={series.color}
                        fillOpacity={series.fillOpacity}
                        stroke="none"
                      />
                    ) : null,
                  )}
                  {rightItems.map(({ series, paths }, idx) => (
                    <path
                      key={`mys-${series.id ?? idx}`}
                      d={paths.strokeD}
                      fill="none"
                      stroke={series.color}
                      strokeWidth={series.width ?? 1.6}
                      strokeOpacity={series.opacity ?? 0.92}
                      strokeDasharray={series.dashArray ?? (series.dashed ? '5 3' : undefined)}
                      strokeLinejoin="round"
                      strokeLinecap="round"
                    />
                  ))}
                </g>
                <line
                  x1={rightBaseX}
                  y1={PAD.top}
                  x2={rightBaseX}
                  y2={PAD.top + PH}
                  stroke="#94a3b8"
                  strokeWidth={0.8}
                />

                {/* Subtle top-right corner caption */}
                {marginalCurves.title || marginalCurves.subtitle ? (
                  <g textAnchor="middle">
                    {marginalCurves.title ? (
                      <text
                        x={rightBaseX + rightW / 2}
                        y={6 + topH / 2 - (marginalCurves.subtitle ? 3 : -3)}
                        fontSize={9.5}
                        fontWeight={600}
                        fill="#475569"
                      >
                        {marginalCurves.title}
                      </text>
                    ) : null}
                    {marginalCurves.subtitle ? (
                      <text
                        x={rightBaseX + rightW / 2}
                        y={6 + topH / 2 + 10}
                        fontSize={8.5}
                        fill="#64748b"
                      >
                        {marginalCurves.subtitle}
                      </text>
                    ) : null}
                  </g>
                ) : null}
              </g>
            );
          })() : null}
          {xTicks.map((val, i) => {
            const x = toX(val);
            return (
              <g key={i}>
                <line x1={x} y1={PAD.top + PH} x2={x} y2={PAD.top + PH + 4} stroke="#64748b" />
                <text x={x} y={PAD.top + PH + 15} textAnchor="middle" fontSize={10} fill="#334155">
                  {formatTick(val, spanX)}
                </text>
              </g>
            );
          })}
          {yTicks.map((val, i) => {
            const y = toY(val);
            return (
              <g key={i}>
                <line x1={PAD.left - 4} y1={y} x2={PAD.left} y2={y} stroke="#64748b" />
                <text x={PAD.left - 7} y={y + 3.5} textAnchor="end" fontSize={10} fill="#334155">
                  {formatTick(val, spanY)}
                </text>
              </g>
            );
          })}
          <text x={PAD.left + PW / 2} y={H - 5} textAnchor="middle" fontSize={13} fontWeight={600} fill="#172b4d">
            {renderTexAxisLabel(xLabel)}
          </text>
          <text
            x={14}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize={13}
            fontWeight={600}
            fill="#172b4d"
            transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
          >
            {renderTexAxisLabel(yLabel)}
          </text>
        </svg>
      </div>
    </div>
  );
}
