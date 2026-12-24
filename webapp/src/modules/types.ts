import type { ComponentType } from 'react';
import type { SubpageDefinition } from '../components/layout/SubpageDeck';

export type ActiveModuleId =
  | 'module-1'
  | 'module-2'
  | 'module-3'
  | 'module-4'
  | 'module-5'
  | 'module-6'
  | 'module-7';

export type ModuleTabId = 'home' | ActiveModuleId;

export interface ActiveModuleDescriptor {
  readonly id: ActiveModuleId;
  readonly number: number;
  readonly navLabel: string;
  readonly badge: string;
  readonly title: string;
  readonly description: string;
  readonly ctaLabel: string;
  readonly subpages: readonly SubpageDefinition<number>[];
  readonly Component: ComponentType;
}
