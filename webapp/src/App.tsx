import { useCallback, useEffect, useRef, useState } from 'react';
import { AppNav } from './components/layout/AppNav';
import { ModuleGuideModal } from './components/layout/ModuleGuideModal';
import { HomeModule } from './modules/home/HomeModule';
import { getActiveModule } from './modules/registry';
import type { ActiveModuleId, ModuleTabId } from './modules/types';
import {
  clampModuleSubpage,
  formatLocationHash,
  parseLocationHash,
  resolveHashSyncWindow,
  writeLocationHash,
} from './state/hashRouting';
import type { HashRoute } from './state/hashRouting';
import { useLabStore } from './state/useLabStore';

export interface AppProps {
  readonly forcedTab?: ModuleTabId;
  readonly forcedSubpage?: number;
  readonly forcedGuideOpen?: boolean;
}

export function applyModuleRoute(route: HashRoute): void {
  const state = useLabStore.getState();
  state.setActiveTab(route.tab);
  if (route.tab !== 'home') {
    state.setModuleSubpage(route.tab, clampModuleSubpage(route.tab, route.subpage));
  }
}

const DEFAULT_DOCUMENT_TITLE = 'Uncertainty Quantification Lab — Interactive UQ Teaching Lab';

export function App({ forcedTab, forcedSubpage, forcedGuideOpen }: AppProps = {}) {
  const storeTab = useLabStore((s) => s.activeTab);
  const activeTab = forcedTab ?? storeTab;
  const setActiveTab = useLabStore((s) => s.setActiveTab);
  const setModuleSubpage = useLabStore((s) => s.setModuleSubpage);
  const storeSubpage = useLabStore((s) => (activeTab === 'home' ? 0 : s.subpages[activeTab]));
  const activeSubpage = forcedSubpage ?? storeSubpage;

  const isHashSyncEnabled = forcedTab === undefined && forcedSubpage === undefined;
  const syncFromUrlRef = useRef(false);

  useEffect(() => {
    if (!isHashSyncEnabled) return undefined;
    const syncWin = resolveHashSyncWindow();
    if (!syncWin) return undefined;

    const syncFromLocation = () => {
      const parsed = parseLocationHash(syncWin.location.hash);
      const state = useLabStore.getState();
      const curSub = state.activeTab === 'home' ? 0 : state.subpages[state.activeTab];
      if (state.activeTab !== parsed.tab || curSub !== parsed.subpage) {
        syncFromUrlRef.current = true;
        applyModuleRoute(parsed);
      }
    };

    syncWin.addEventListener('hashchange', syncFromLocation);
    syncWin.addEventListener('popstate', syncFromLocation);
    return () => {
      syncWin.removeEventListener('hashchange', syncFromLocation);
      syncWin.removeEventListener('popstate', syncFromLocation);
    };
  }, [isHashSyncEnabled]);

  useEffect(() => {
    if (!isHashSyncEnabled) return;
    const syncWin = resolveHashSyncWindow();
    if (!syncWin) return;
    const targetHash = formatLocationHash(activeTab, activeSubpage);
    writeLocationHash(syncWin, targetHash, syncFromUrlRef.current ? 'replace' : 'push');
    syncFromUrlRef.current = false;

    if (typeof document !== 'undefined') {
      document.title =
        activeTab === 'home'
          ? DEFAULT_DOCUMENT_TITLE
          : `${getActiveModule(activeTab).navLabel} — Uncertainty Quantification Lab`;
    }
  }, [isHashSyncEnabled, activeTab, activeSubpage]);

  const [guideOpenState, setGuideOpenState] = useState(false);
  const isGuideOpen = forcedGuideOpen ?? guideOpenState;

  useEffect(() => {
    setGuideOpenState(false);
  }, [activeTab]);

  useEffect(() => {
    if (activeTab === 'home') return undefined;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== '?' || e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName ?? '';
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      e.preventDefault();
      setGuideOpenState((v) => !v);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [activeTab]);

  const handleSelectSubpage = useCallback(
    (index: number) => {
      if (activeTab !== 'home') {
        setModuleSubpage(activeTab, clampModuleSubpage(activeTab, index));
      }
    },
    [activeTab, setModuleSubpage],
  );

  const handleOpenNextModule = useCallback((tab: ActiveModuleId) => {
    applyModuleRoute({ tab, subpage: 0 });
  }, []);

  if (activeTab === 'home') {
    return (
      <div className="app-root">
        <HomeModule onOpenModule={setActiveTab} />
      </div>
    );
  }

  const ActiveComponent = getActiveModule(activeTab).Component;

  return (
    <div className="app-root">
      <AppNav
        activeTab={activeTab}
        activeSubpage={activeSubpage}
        isGuideOpen={isGuideOpen}
        onSelectTab={setActiveTab}
        onSelectSubpage={handleSelectSubpage}
        onOpenNextModule={handleOpenNextModule}
        onOpenGuide={() => setGuideOpenState((v) => !v)}
      />
      <ActiveComponent />
      <ModuleGuideModal
        isOpen={isGuideOpen}
        moduleId={activeTab}
        subpage={activeSubpage}
        onClose={() => setGuideOpenState(false)}
      />
    </div>
  );
}
