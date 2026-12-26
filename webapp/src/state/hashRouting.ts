import type { ActiveModuleId, ModuleTabId } from '../modules/types';

export interface HashRoute {
  readonly tab: ModuleTabId;
  readonly subpage: number;
}

export interface ModuleRouteConfig {
  readonly slug: string;
  readonly subpages: readonly string[];
}

export const MODULE_ROUTES: Readonly<Record<ActiveModuleId, ModuleRouteConfig>> = {
  'module-1': {
    slug: 'foundations',
    subpages: [
      'overview',
      'propagation-manifold',
      'aleatoric-epistemic',
      'model-inadequacy',
      'noise-assumptions',
    ],
  },
  'module-2': {
    slug: 'parametric',
    subpages: [
      'overview',
      'fim-curvature',
      'delta-method',
      'laplace-approximation',
      'parameter-profile',
      'prediction-profile',
      'bootstrap-ensembles',
      'bootstrap-stress-testing',
      'mcmc-mh',
      'mcmc-ensemble',
      'mcmc-hmc',
      'mcmc-tempering',
      'comparison',
    ],
  },
  'module-3': {
    slug: 'profile-likelihood',
    subpages: ['overview', 'parameter-profile', 'prediction-profile'],
  },
  'module-4': {
    slug: 'bootstrapping',
    subpages: ['overview', 'bootstrap-ensembles', 'stress-testing'],
  },
  'module-5': {
    slug: 'mcmc',
    subpages: ['overview', 'samplers-diagnostics', 'tempering-inadequacy'],
  },
  'module-6': {
    slug: 'gp-distance',
    subpages: ['overview', 'gaussian-processes', 'feature-distance-calibration'],
  },
  'module-7': {
    slug: 'conformal-calibration',
    subpages: ['overview', 'conformal-prediction', 'calibration-arena'],
  },
};

const PUBLISHED_MODULE_IDS: ReadonlySet<ActiveModuleId> = new Set(['module-1', 'module-2']);

const SLUG_TO_ID: Readonly<Record<string, ActiveModuleId>> = Object.fromEntries(
  (Object.keys(MODULE_ROUTES) as ActiveModuleId[])
    .filter((id) => PUBLISHED_MODULE_IDS.has(id))
    .flatMap((id) => [
      [MODULE_ROUTES[id].slug, id],
      [id, id],
    ]),
);

export function clampModuleSubpage(tab: ActiveModuleId, subpage: number): number {
  const max = MODULE_ROUTES[tab].subpages.length - 1;
  if (!Number.isFinite(subpage)) return 0;
  return Math.max(0, Math.min(max, Math.floor(subpage)));
}

export function parseLocationHash(rawHash: string): HashRoute {
  const cleaned = rawHash.trim().replace(/^#\/?/, '').replace(/\/+$/, '').toLowerCase();
  if (!cleaned || cleaned === 'home') return { tab: 'home', subpage: 0 };
  const [first = '', second] = cleaned.split('/');
  const moduleId = Object.prototype.hasOwnProperty.call(SLUG_TO_ID, first)
    ? SLUG_TO_ID[first] ?? null
    : null;
  if (!moduleId) return { tab: 'home', subpage: 0 };
  if (!second) return { tab: moduleId, subpage: 0 };
  const idx = MODULE_ROUTES[moduleId].subpages.indexOf(second);
  if (idx >= 0) return { tab: moduleId, subpage: idx };
  if (/^\d+$/.test(second)) {
    return { tab: moduleId, subpage: clampModuleSubpage(moduleId, Number.parseInt(second, 10)) };
  }
  return { tab: moduleId, subpage: 0 };
}

export function formatLocationHash(tab: ModuleTabId, subpage: number): string {
  if (tab === 'home') return '';
  const cfg = MODULE_ROUTES[tab];
  const clamped = clampModuleSubpage(tab, subpage);
  return clamped === 0 ? `#${cfg.slug}` : `#${cfg.slug}/${cfg.subpages[clamped]}`;
}

export function resolveHashSyncWindow(
  currentWin: Window | undefined = typeof window !== 'undefined' ? window : undefined,
): Window | null {
  if (!currentWin) return null;
  try {
    const topWin = currentWin.top;
    if (
      topWin &&
      topWin !== currentWin &&
      currentWin.location.origin !== 'null' &&
      topWin.location.origin === currentWin.location.origin
    ) {
      void topWin.location.hash;
      return topWin;
    }
  } catch {
    // Cross-origin or sandboxed parent
  }
  return currentWin;
}

export function readInitialLocationHash(): string {
  const win = resolveHashSyncWindow();
  if (!win) return '';
  return win.location.hash || (typeof window !== 'undefined' ? window.location.hash : '');
}

export function writeLocationHash(syncWin: Window, targetHash: string, mode: 'push' | 'replace'): void {
  if (syncWin.location.hash === targetHash) return;
  const nextUrl = `${syncWin.location.pathname}${syncWin.location.search}${targetHash}`;
  try {
    if (mode === 'replace') syncWin.history.replaceState(null, '', nextUrl);
    else syncWin.history.pushState(null, '', nextUrl);
  } catch {
    // Ignore restricted origins
  }
}
