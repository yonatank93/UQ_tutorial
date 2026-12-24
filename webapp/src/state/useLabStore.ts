import { create } from 'zustand';
import type { ActiveModuleId, ModuleTabId } from '../modules/types';

export interface LabStoreState {
  readonly activeTab: ModuleTabId;
  readonly subpages: Readonly<Record<ActiveModuleId, number>>;
  readonly setActiveTab: (tab: ModuleTabId) => void;
  readonly setModuleSubpage: (moduleId: ActiveModuleId, subpage: number) => void;
}

const INITIAL_SUBPAGES: Record<ActiveModuleId, number> = {
  'module-1': 0,
  'module-2': 0,
  'module-3': 0,
  'module-4': 0,
  'module-5': 0,
  'module-6': 0,
  'module-7': 0,
};

export const useLabStore = create<LabStoreState>((set) => ({
  activeTab: 'home',
  subpages: INITIAL_SUBPAGES,
  setActiveTab: (tab) => set({ activeTab: tab }),
  setModuleSubpage: (moduleId, subpage) =>
    set((state) => ({
      subpages: {
        ...state.subpages,
        [moduleId]: subpage,
      },
    })),
}));
