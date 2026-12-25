import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  KeyboardEvent as ReactKeyboardEvent,
  MouseEvent as ReactMouseEvent,
} from 'react';
import { ACTIVE_MODULES, getActiveModule } from '../../modules/registry';
import type { ActiveModuleId, ModuleTabId } from '../../modules/types';
import { formatLocationHash } from '../../state/hashRouting';
import { ModuleGuideButton } from './ModuleGuideModal';
import { getSubpageBadge } from './SubpageDeck';
import { ThemeToggle } from './ThemeToggle';

export interface AppNavProps {
  readonly activeTab: ModuleTabId;
  readonly onSelectTab: (tab: ModuleTabId) => void;
  readonly activeSubpage?: number;
  readonly onSelectSubpage?: (index: number) => void;
  readonly onOpenNextModule?: (tab: ActiveModuleId) => void;
  readonly isGuideOpen?: boolean;
  readonly onOpenGuide?: () => void;
  readonly forcedMenuOpen?: boolean;
  readonly forcedSectionMenuOpen?: boolean;
}

function stripNumberPrefix(label: string): string {
  return label.replace(/^\d+\.\s*/, '');
}

function stripSectionPrefix(label: string): string {
  return label.replace(/^\d+[A-Za-z]?\s*[·.]\s*/, '');
}

export function AppNav({
  activeTab,
  onSelectTab,
  activeSubpage = 0,
  onSelectSubpage,
  onOpenNextModule,
  isGuideOpen = false,
  onOpenGuide,
  forcedMenuOpen,
  forcedSectionMenuOpen,
}: AppNavProps) {
  const [menuOpenState, setMenuOpenState] = useState(false);
  const [sectionMenuOpenState, setSectionMenuOpenState] = useState(false);

  const isMenuOpen = forcedMenuOpen ?? menuOpenState;
  const isSectionMenuOpen = forcedSectionMenuOpen ?? sectionMenuOpenState;

  const switcherRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const sectionSwitcherRef = useRef<HTMLDivElement | null>(null);
  const sectionTriggerRef = useRef<HTMLButtonElement | null>(null);
  const sectionMenuRef = useRef<HTMLDivElement | null>(null);

  const activeModule = activeTab === 'home' ? null : getActiveModule(activeTab);
  const activeModulePos = activeModule
    ? ACTIVE_MODULES.findIndex((mod) => mod.id === activeModule.id)
    : -1;
  const nextModule =
    activeModulePos >= 0 && activeModulePos < ACTIVE_MODULES.length - 1
      ? ACTIVE_MODULES[activeModulePos + 1]!
      : null;
  const subpages = activeModule?.subpages ?? [];
  const currentSubpagePos = Math.max(
    0,
    subpages.findIndex((sec) => sec.index === activeSubpage),
  );
  const currentSubpage = subpages[currentSubpagePos] ?? subpages[0] ?? null;
  const canGoPrev = currentSubpagePos > 0;
  const canGoNext = currentSubpagePos < subpages.length - 1;

  const closeMenus = useCallback(() => {
    setMenuOpenState(false);
    setSectionMenuOpenState(false);
  }, []);

  const handleSelectModule = useCallback(
    (tab: ModuleTabId) => {
      closeMenus();
      onSelectTab(tab);
    },
    [closeMenus, onSelectTab],
  );

  const handleNextModuleClick = useCallback(
    (event: ReactMouseEvent<HTMLAnchorElement>, targetId: ActiveModuleId) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) {
        return;
      }
      event.preventDefault();
      closeMenus();
      if (onOpenNextModule) {
        onOpenNextModule(targetId);
      } else {
        onSelectTab(targetId);
      }
    },
    [closeMenus, onOpenNextModule, onSelectTab],
  );

  const handleSelectSection = useCallback(
    (index: number) => {
      closeMenus();
      onSelectSubpage?.(index);
    },
    [closeMenus, onSelectSubpage],
  );

  const handlePrevSection = useCallback(() => {
    if (!canGoPrev) return;
    const prev = subpages[currentSubpagePos - 1];
    if (prev) {
      closeMenus();
      onSelectSubpage?.(prev.index);
    }
  }, [canGoPrev, closeMenus, currentSubpagePos, onSelectSubpage, subpages]);

  const handleNextSection = useCallback(() => {
    if (!canGoNext) return;
    const next = subpages[currentSubpagePos + 1];
    if (next) {
      closeMenus();
      onSelectSubpage?.(next.index);
    }
  }, [canGoNext, closeMenus, currentSubpagePos, onSelectSubpage, subpages]);

  useEffect(() => {
    closeMenus();
  }, [activeTab, activeSubpage, isGuideOpen, closeMenus]);

  useEffect(() => {
    if (!menuOpenState && !sectionMenuOpenState) return undefined;

    const handlePointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (!target) return;
      if (menuOpenState && switcherRef.current && !switcherRef.current.contains(target)) {
        setMenuOpenState(false);
      }
      if (
        sectionMenuOpenState &&
        sectionSwitcherRef.current &&
        !sectionSwitcherRef.current.contains(target)
      ) {
        setSectionMenuOpenState(false);
      }
    };

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        if (sectionMenuOpenState) {
          setSectionMenuOpenState(false);
          sectionTriggerRef.current?.focus();
        }
        if (menuOpenState) {
          setMenuOpenState(false);
          triggerRef.current?.focus();
        }
      }
    };

    document.addEventListener('pointerdown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [menuOpenState, sectionMenuOpenState]);

  const navigateMenuItems = useCallback(
    (menu: HTMLDivElement | null, event: ReactKeyboardEvent<HTMLDivElement>) => {
      if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
      if (!menu) return;
      const items = Array.from(menu.querySelectorAll<HTMLButtonElement>('[role="menuitemradio"]'));
      if (items.length === 0) return;
      event.preventDefault();
      const currentIdx = items.findIndex((el) => el === document.activeElement);
      const delta = event.key === 'ArrowDown' ? 1 : -1;
      const nextIdx =
        currentIdx < 0
          ? delta > 0
            ? 0
            : items.length - 1
          : (currentIdx + delta + items.length) % items.length;
      items[nextIdx]?.focus();
    },
    [],
  );

  return (
    <header className="top-nav">
      <div className="top-nav-inner">
        <nav className="top-nav-left" aria-label="Breadcrumb navigation">
          <button
            type="button"
            className="brand-button"
            onClick={() => handleSelectModule('home')}
            title="Return to Home hub"
          >
            <span className="brand-title">Uncertainty Quantification Lab</span>
          </button>

          <span className="nav-crumb-sep" aria-hidden="true">
            /
          </span>

          <div ref={switcherRef} className="module-switcher">
            <button
              ref={triggerRef}
              type="button"
              className={
                isMenuOpen ? 'module-switcher-trigger is-open' : 'module-switcher-trigger'
              }
              aria-haspopup="menu"
              aria-expanded={isMenuOpen}
              aria-controls={isMenuOpen ? 'module-switcher-menu' : undefined}
              onClick={() => {
                setSectionMenuOpenState(false);
                setMenuOpenState((prev) => !prev);
              }}
            >
              <span className="module-switcher-trigger-label">
                {activeModule ? activeModule.navLabel : 'Select module'}
              </span>
              <svg className="module-switcher-chevron" viewBox="0 0 14 14" aria-hidden="true">
                <polyline points="3.2,5.2 7,9 10.8,5.2" />
              </svg>
            </button>

            {isMenuOpen ? (
              <div
                ref={menuRef}
                id="module-switcher-menu"
                role="menu"
                aria-label="Teaching modules"
                className="module-switcher-menu"
                onKeyDown={(e) => navigateMenuItems(menuRef.current, e)}
              >
                <div className="module-switcher-head">
                  <span className="module-switcher-heading">Interactive Modules</span>
                  <button
                    type="button"
                    className="module-switcher-hub-link"
                    onClick={() => handleSelectModule('home')}
                  >
                    <svg viewBox="0 0 18 18" aria-hidden="true">
                      <path d="M2.8 8.3 9 3.2l6.2 5.1" />
                      <path d="M4.6 7.4v6.8h3.2v-3.8h2.4v3.8h3.2V7.4" />
                    </svg>
                    <span>Home</span>
                  </button>
                </div>

                <div className="module-switcher-list">
                  {ACTIVE_MODULES.map((mod) => {
                    const isActive = activeTab === mod.id;
                    return (
                      <button
                        key={mod.id}
                        type="button"
                        role="menuitemradio"
                        aria-checked={isActive}
                        className={
                          isActive ? 'module-switcher-item is-active' : 'module-switcher-item'
                        }
                        onClick={() => handleSelectModule(mod.id)}
                      >
                        <span className="module-switcher-num">{mod.number}</span>
                        <span className="module-switcher-copy">
                          <span className="module-switcher-name">
                            {stripNumberPrefix(mod.navLabel)}
                          </span>
                          <span className="module-switcher-desc">{mod.description}</span>
                        </span>
                        {isActive ? (
                          <svg
                            className="module-switcher-check"
                            viewBox="0 0 16 16"
                            aria-hidden="true"
                          >
                            <polyline points="3.5,8.5 6.6,11.6 12.8,4.8" />
                          </svg>
                        ) : null}
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : null}
          </div>

          {activeModule && currentSubpage ? (
            <>
              <span className="nav-crumb-sep" aria-hidden="true">
                /
              </span>

              <div className="section-nav-cluster">
                <div ref={sectionSwitcherRef} className="section-switcher">
                  <button
                    ref={sectionTriggerRef}
                    type="button"
                    className={
                      isSectionMenuOpen
                        ? 'module-switcher-trigger section-switcher-trigger is-open'
                        : 'module-switcher-trigger section-switcher-trigger'
                    }
                    aria-haspopup="menu"
                    aria-expanded={isSectionMenuOpen}
                    aria-controls={isSectionMenuOpen ? 'section-switcher-menu' : undefined}
                    onClick={() => {
                      setMenuOpenState(false);
                      setSectionMenuOpenState((prev) => !prev);
                    }}
                  >
                    <span className="module-switcher-trigger-label">{currentSubpage.label}</span>
                    <svg className="module-switcher-chevron" viewBox="0 0 14 14" aria-hidden="true">
                      <polyline points="3.2,5.2 7,9 10.8,5.2" />
                    </svg>
                  </button>

                  {isSectionMenuOpen ? (
                    <div
                      ref={sectionMenuRef}
                      id="section-switcher-menu"
                      role="menu"
                      aria-label="Module sections"
                      className="module-switcher-menu section-switcher-menu"
                      onKeyDown={(e) => navigateMenuItems(sectionMenuRef.current, e)}
                    >
                      <div className="module-switcher-head">
                        <span className="module-switcher-heading">Sections</span>
                        <span className="section-switcher-count">
                          {currentSubpagePos + 1} / {subpages.length}
                        </span>
                      </div>

                      <div className="module-switcher-list">
                        {subpages.map((sec, idx) => {
                          const isActive = sec.index === currentSubpage.index;
                          const prev = idx > 0 ? subpages[idx - 1] : undefined;
                          const showPartHeader = Boolean(sec.part && sec.part !== prev?.part);
                          return (
                            <div key={sec.id} className="section-switcher-entry">
                              {showPartHeader ? (
                                <div className="section-part-header">{sec.part}</div>
                              ) : null}
                              <button
                                type="button"
                                role="menuitemradio"
                                aria-checked={isActive}
                                className={
                                  isActive
                                    ? 'module-switcher-item section-switcher-item is-active'
                                    : 'module-switcher-item section-switcher-item'
                                }
                                onClick={() => handleSelectSection(sec.index)}
                              >
                                <span className="module-switcher-num">
                                  {getSubpageBadge(sec)}
                                </span>
                                <span className="module-switcher-copy">
                                  <span className="module-switcher-name">
                                    {stripSectionPrefix(sec.label)}
                                  </span>
                                </span>
                                {isActive ? (
                                  <svg
                                    className="module-switcher-check"
                                    viewBox="0 0 16 16"
                                    aria-hidden="true"
                                  >
                                    <polyline points="3.5,8.5 6.6,11.6 12.8,4.8" />
                                  </svg>
                                ) : null}
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  ) : null}
                </div>

                <div className="section-step-group" role="group" aria-label="Step between sections">
                  <button
                    type="button"
                    className="section-step-btn"
                    disabled={!canGoPrev}
                    onClick={handlePrevSection}
                    title="Previous section (↑)"
                    aria-label="Previous section"
                  >
                    <svg viewBox="0 0 14 14" aria-hidden="true">
                      <polyline points="8.8,3.2 5,7 8.8,10.8" />
                    </svg>
                  </button>
                  <button
                    type="button"
                    className="section-step-btn"
                    disabled={!canGoNext}
                    onClick={handleNextSection}
                    title="Next section (↓)"
                    aria-label="Next section"
                  >
                    <svg viewBox="0 0 14 14" aria-hidden="true">
                      <polyline points="5.2,3.2 9,7 5.2,10.8" />
                    </svg>
                  </button>
                </div>

                {!canGoNext && nextModule ? (
                  <a
                    href={formatLocationHash(nextModule.id, 0)}
                    className="next-module-pill"
                    onClick={(event) => handleNextModuleClick(event, nextModule.id)}
                    title={`Continue to Module ${nextModule.number}: ${stripNumberPrefix(nextModule.navLabel)}`}
                  >
                    <span className="next-module-pill-prefix">Next: </span>
                    <span>Module {nextModule.number}</span>
                    <span aria-hidden="true">→</span>
                  </a>
                ) : null}
              </div>
            </>
          ) : null}
        </nav>

        <div className="top-nav-right">
          {onOpenGuide ? <ModuleGuideButton isOpen={isGuideOpen} onClick={onOpenGuide} /> : null}
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}
