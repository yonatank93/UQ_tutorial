export type LegendSwatchKind = 'solid' | 'dashed' | 'dotted' | 'arrow';

export interface LegendSwatchProps {
  readonly kind?: LegendSwatchKind;
  readonly color: string;
  readonly width?: number;
}

/**
 * Crisp SVG line swatch for figure legends (matching Model Manifold Lab).
 * Using true SVG strokeDasharray guarantees dashed and dotted lines never
 * collapse into solid bars across browsers or zoom levels.
 */
export function LegendSwatch({ kind = 'solid', color, width = 22 }: LegendSwatchProps) {
  const h = 10;
  const mid = 5;

  if (kind === 'arrow') {
    const tipX = width - 1;
    const shaftEnd = width - 6.5;
    return (
      <svg
        className="legend-svg-swatch"
        width={width}
        height={h}
        viewBox={`0 0 ${width} ${h}`}
        aria-hidden="true"
      >
        <line
          x1={1}
          y1={mid}
          x2={shaftEnd}
          y2={mid}
          stroke={color}
          strokeWidth={2.2}
          strokeLinecap="round"
        />
        <polygon
          points={`${tipX},${mid} ${shaftEnd - 0.5},${mid - 3.2} ${shaftEnd - 0.5},${mid + 3.2}`}
          fill={color}
        />
      </svg>
    );
  }

  const dashArray =
    kind === 'dashed' ? '5 3' : kind === 'dotted' ? '2 2.8' : undefined;

  return (
    <svg
      className="legend-svg-swatch"
      width={width}
      height={h}
      viewBox={`0 0 ${width} ${h}`}
      aria-hidden="true"
    >
      <line
        x1={1}
        y1={mid}
        x2={width - 1}
        y2={mid}
        stroke={color}
        strokeWidth={2.3}
        strokeLinecap={kind === 'solid' ? 'round' : 'butt'}
        strokeDasharray={dashArray}
      />
    </svg>
  );
}
