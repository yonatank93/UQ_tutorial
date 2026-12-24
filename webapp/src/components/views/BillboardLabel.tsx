import { useEffect, useMemo } from 'react';
import * as THREE from 'three';

export type BillboardLabelVariant = 'axis' | 'tick';

export interface MathAxisSpec {
  readonly base: string;
  readonly tilde?: boolean;
  readonly sub?: string;
  readonly sup?: string;
}

const LABEL_PALETTE: Record<
  BillboardLabelVariant,
  {
    bg: string | null;
    border: string | null;
    color: string;
    bold: boolean;
    fontSize: number;
  }
> = {
  axis: {
    bg: 'rgba(255, 255, 255, 0.96)',
    border: 'rgba(51, 65, 85, 0.68)',
    color: '#0f172a',
    bold: true,
    fontSize: 64,
  },
  tick: {
    bg: null,
    border: null,
    color: '#64748b',
    bold: false,
    fontSize: 42,
  },
};

export interface BillboardLabelProps {
  readonly position: readonly [number, number, number];
  readonly text: string;
  readonly variant: BillboardLabelVariant;
  /** Optional structured math symbol (base + optional tilde, subscript, superscript) */
  readonly mathAxis?: MathAxisSpec;
  readonly worldHeight: number;
}

/**
 * Pure WebGL billboard sprite label backed by a crisp high-DPI CanvasTexture.
 * Renders OS-independent math axis badges (ỹ₁, ỹ₂, ỹ₃ / y₁*, y₂*, y₃*) and scale ticks
 * with depthTest disabled so labels stay razor-sharp and readable from any camera angle.
 */
export function BillboardLabel({
  position,
  text,
  variant,
  mathAxis,
  worldHeight,
}: BillboardLabelProps) {
  const { texture, aspect } = useMemo(() => {
    if (typeof document === 'undefined') {
      return { texture: null, aspect: 1 };
    }
    const style = LABEL_PALETTE[variant];
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return { texture: null, aspect: 1 };
    }

    const mathSerif = '"KaTeX_Math", "Times New Roman", Georgia, serif';
    const mainSerif = '"KaTeX_Main", "Times New Roman", Georgia, serif';
    const fontFamily =
      variant === 'tick'
        ? 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'
        : mainSerif;
    const fontWeight = style.bold ? '700' : '600';
    const mainFont =
      mathAxis && variant === 'axis'
        ? `italic ${fontWeight} ${style.fontSize}px ${mathSerif}`
        : `${fontWeight} ${style.fontSize}px ${fontFamily}`;
    const subFont = `${fontWeight} ${Math.round(style.fontSize * 0.64)}px ${mainSerif}`;
    const supFont = `${fontWeight} ${Math.round(style.fontSize * 0.7)}px ${mainSerif}`;

    let contentWidth = 0;
    let baseW = 0;
    let subW = 0;
    let supW = 0;

    if (mathAxis) {
      ctx.font = mainFont;
      baseW = ctx.measureText(mathAxis.base).width;
      if (mathAxis.sub) {
        ctx.font = subFont;
        subW = ctx.measureText(mathAxis.sub).width;
      }
      if (mathAxis.sup) {
        ctx.font = supFont;
        supW = ctx.measureText(mathAxis.sup).width;
      }
      contentWidth = baseW + Math.max(subW, supW) + 8;
    } else {
      ctx.font = mainFont;
      contentWidth = ctx.measureText(text).width;
    }

    const padX = variant === 'axis' ? 30 : 16;
    const heightPx = 128;
    const bx = 6;
    const by = 10;
    const bh = heightPx - 20;
    const minWidth = variant === 'axis' ? 106 : 86;
    const widthPx = Math.max(minWidth, Math.ceil(contentWidth + padX * 2));
    canvas.width = widthPx;
    canvas.height = heightPx;

    // Rounded pill background (axis badges only; ticks render bare like Model Manifold Lab)
    if (style.bg) {
      const bw = widthPx - bx * 2;
      const r = Math.min(bw / 2, bh / 2, variant === 'axis' ? 22 : 16);
      ctx.beginPath();
      ctx.moveTo(bx + r, by);
      ctx.lineTo(bx + bw - r, by);
      ctx.arc(bx + bw - r, by + r, r, -Math.PI / 2, 0);
      ctx.lineTo(bx + bw, by + bh - r);
      ctx.arc(bx + bw - r, by + bh - r, r, 0, Math.PI / 2);
      ctx.lineTo(bx + r, by + bh);
      ctx.arc(bx + r, by + bh - r, r, Math.PI / 2, Math.PI);
      ctx.lineTo(bx, by + r);
      ctx.arc(bx + r, by + r, r, Math.PI, (3 * Math.PI) / 2);
      ctx.closePath();
      ctx.fillStyle = style.bg;
      ctx.fill();
      if (style.border) {
        ctx.strokeStyle = style.border;
        ctx.lineWidth = 4;
        ctx.stroke();
      }
    }

    ctx.fillStyle = style.color;
    ctx.textBaseline = 'middle';

    if (mathAxis) {
      const startX = (widthPx - contentWidth) / 2 + 1;
      const centerY = heightPx / 2 + (mathAxis.tilde ? 7 : 3);

      ctx.font = mainFont;
      ctx.textAlign = 'left';
      ctx.fillText(mathAxis.base, startX, centerY);

      if (mathAxis.tilde) {
        const tx = startX + baseW * 0.5;
        const ty = centerY - style.fontSize * 0.56;
        const tw = baseW * 0.44;
        ctx.beginPath();
        ctx.moveTo(tx - tw, ty + 4);
        ctx.bezierCurveTo(tx - tw * 0.35, ty - 9, tx + tw * 0.35, ty + 13, tx + tw, ty - 2);
        ctx.strokeStyle = style.color;
        ctx.lineWidth = 5;
        ctx.lineCap = 'round';
        ctx.stroke();
      }

      if (mathAxis.sub) {
        ctx.font = subFont;
        ctx.fillText(mathAxis.sub, startX + baseW + 3, centerY + style.fontSize * 0.26);
      }
      if (mathAxis.sup) {
        ctx.font = supFont;
        ctx.fillText(mathAxis.sup, startX + baseW + 3, centerY - style.fontSize * 0.28);
      }
    } else {
      ctx.font = mainFont;
      ctx.textAlign = 'center';
      ctx.fillText(text, widthPx / 2, heightPx / 2 + 2);
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;

    return { texture: tex, aspect: widthPx / heightPx };
  }, [text, variant, mathAxis?.base, mathAxis?.tilde, mathAxis?.sub, mathAxis?.sup]);

  useEffect(() => () => texture?.dispose(), [texture]);

  if (!texture) return null;

  return (
    <sprite
      position={[position[0], position[1], position[2]]}
      scale={[worldHeight * aspect, worldHeight, 1]}
      renderOrder={12}
    >
      <spriteMaterial map={texture} transparent depthTest={false} depthWrite={false} />
    </sprite>
  );
}
