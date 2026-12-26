import { useEffect, useRef } from 'react';

/**
 * Smooth frame-rate-independent requestAnimationFrame loop (SSR-safe).
 * Invokes `onFrame(dtSeconds)` with clamped dt <= 0.05s while `active` is true.
 */
export function useRafLoop(active: boolean, onFrame: (dtSeconds: number) => void): void {
  const cbRef = useRef(onFrame);
  cbRef.current = onFrame;

  useEffect(() => {
    if (!active || typeof window === 'undefined') return undefined;
    let rafId = 0;
    let lastTs: number | null = null;

    const tick = (now: number) => {
      if (lastTs !== null) {
        const dt = Math.min(0.05, Math.max(0, (now - lastTs) / 1000));
        if (dt > 0) cbRef.current(dt);
      }
      lastTs = now;
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [active]);
}

/** Smooth cubic ease-in-out for gliding particles */
export function easeInOutCubic(t: number): number {
  const u = Math.max(0, Math.min(1, t));
  return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
}

/** Linearly interpolate between two 2D points */
export function lerpPt(
  a: readonly [number, number],
  b: readonly [number, number],
  t: number,
): readonly [number, number] {
  const u = Math.max(0, Math.min(1, t));
  return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
}
