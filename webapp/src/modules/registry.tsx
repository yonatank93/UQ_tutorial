import { MODULE_ONE_SUBPAGES, ModuleFoundations } from './foundations/ModuleFoundations';
import type { ActiveModuleDescriptor, ActiveModuleId } from './types';

export type { ActiveModuleDescriptor, ActiveModuleId, ModuleTabId } from './types';

/**
 * Single source of truth for currently published interactive teaching modules.
 * Future modules (2+) are retained in-repo under `src/modules/` and will be
 * registered here as they are reorganized and finalized.
 */
export const ACTIVE_MODULES: readonly ActiveModuleDescriptor[] = [
  {
    id: 'module-1',
    number: 1,
    navLabel: '1. Foundations & Propagation',
    badge: 'Module 1 · 4 Sections',
    title: 'Uncertainty Propagation & Sources of Uncertainty',
    description:
      'Trace data uncertainty geometrically across Data, Parameter, and Prediction spaces, then derive Aleatoric vs. Epistemic variance, Model Inadequacy bias, and broken noise assumptions.',
    ctaLabel: 'Open Module 1 →',
    subpages: MODULE_ONE_SUBPAGES,
    Component: ModuleFoundations,
  },
];

export function getActiveModule(id: ActiveModuleId): ActiveModuleDescriptor {
  return ACTIVE_MODULES.find((m) => m.id === id) ?? ACTIVE_MODULES[0]!;
}
