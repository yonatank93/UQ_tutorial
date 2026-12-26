import { useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';

export interface SubpageDefinition<TIndex extends number = number> {
  readonly index: TIndex;
  readonly id: string;
  readonly label: string;
  /** Optional short badge shown on the right rail & section switcher (e.g. '1A', '4C', '5') */
  readonly badge?: string;
  /** Optional Part group heading for multi-part modules (e.g. 'Part 1 · Local Analytical') */
  readonly part?: string;
}

export interface SubpageDeckProps<TIndex extends number = number> {
  readonly subpages: readonly SubpageDefinition<TIndex>[];
  readonly activeSubpage: TIndex;
  readonly onSelect: (index: TIndex) => void;
  readonly onPrev?: () => void;
  readonly onNext?: () => void;
  readonly children: ReactNode;
}

interface RailGroup<TIndex extends number = number> {
  readonly id: string;
  readonly partLabel?: string;
  readonly partBadge: string;
  readonly items: readonly SubpageDefinition<TIndex>[];
}

export function getSubpageBadge(
  subpage: number | Pick<SubpageDefinition<number>, 'index' | 'badge'>,
): string {
  if (typeof subpage === 'number') {
    return subpage === 0 ? 'i' : String(subpage);
  }
  if (subpage.badge) return subpage.badge;
  return subpage.index === 0 ? 'i' : String(subpage.index);
}

function stripSubpagePrefix(label: string): string {
  return label.replace(/^\d+[A-Za-z]?\s*[·.]\s*/, '');
}

function derivePartBadge<TIndex extends number>(
  partLabel: string | undefined,
  items: readonly SubpageDefinition<TIndex>[],
): string {
  const firstBadge = getSubpageBadge(items[0]!);
  if (items.length <= 1) return firstBadge;
  const numFromPart = partLabel?.match(/Part\s+(\d+)/i)?.[1];
  if (numFromPart) return numFromPart;
  const stripped = firstBadge.replace(/[A-Za-z]+$/, '');
  return stripped || firstBadge;
}

function buildRailGroups<TIndex extends number>(
  subpages: readonly SubpageDefinition<TIndex>[],
): readonly RailGroup<TIndex>[] {
  const hasParts = subpages.some((sec) => Boolean(sec.part));
  if (!hasParts) {
    return subpages.map((sec) => ({
      id: sec.id,
      partBadge: getSubpageBadge(sec),
      items: [sec],
    }));
  }

  const groups: RailGroup<TIndex>[] = [];
  for (const sec of subpages) {
    const last = groups[groups.length - 1];
    if (sec.part && last && last.partLabel === sec.part) {
      const nextItems = [...last.items, sec];
      groups[groups.length - 1] = {
        ...last,
        items: nextItems,
        partBadge: derivePartBadge(sec.part, nextItems),
      };
    } else {
      const items = [sec];
      groups.push({
        id: sec.part ? `part-${sec.id}` : sec.id,
        partLabel: sec.part,
        partBadge: derivePartBadge(sec.part, items),
        items,
      });
    }
  }
  return groups;
}

/**
 * Full-viewport discrete subpage deck aligned with Model Manifold Lab:
 * - Prominent right-edge vertical pill rail (Back to top, Previous, Part/Section pills, Next)
 * - Multi-part modules collapse to one Part pill per group (showing the active subpage badge,
 *   e.g. '4B') with a hover/focus/click flyout menu for 1-click access to every subpage
 * - Keyboard navigation (ArrowUp / ArrowDown / PageUp / PageDown)
 * - Zero mouse-wheel page hijacking: wheel scrolling stays scoped to content and interactive plots
 */
export function SubpageDeck<TIndex extends number>({
  subpages,
  activeSubpage,
  onSelect,
  onPrev,
  onNext,
  children,
}: SubpageDeckProps<TIndex>) {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const railRef = useRef<HTMLElement | null>(null);
  const [pinnedFlyoutId, setPinnedFlyoutId] = useState<string | null>(null);

  const firstIndex = subpages[0]!.index;
  const lastIndex = subpages[subpages.length - 1]!.index;
  const currentPos = Math.max(
    0,
    subpages.findIndex((sec) => sec.index === activeSubpage),
  );

  const railGroups = useMemo(() => buildRailGroups(subpages), [subpages]);

  const stepPrev = () => {
    setPinnedFlyoutId(null);
    if (onPrev) {
      onPrev();
      return;
    }
    const prev = subpages[currentPos - 1];
    if (prev) onSelect(prev.index);
  };

  const stepNext = () => {
    setPinnedFlyoutId(null);
    if (onNext) {
      onNext();
      return;
    }
    const next = subpages[currentPos + 1];
    if (next) onSelect(next.index);
  };

  useEffect(() => {
    setPinnedFlyoutId(null);
    if (viewportRef.current) {
      viewportRef.current.scrollTop = 0;
    }
    if (typeof window !== 'undefined' && typeof window.scrollTo === 'function') {
      window.scrollTo(0, 0);
    }
  }, [activeSubpage]);

  useEffect(() => {
    if (!pinnedFlyoutId) return undefined;
    const handlePointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (target && railRef.current && !railRef.current.contains(target)) {
        setPinnedFlyoutId(null);
      }
    };
    const handleEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setPinnedFlyoutId(null);
    };
    document.addEventListener('pointerdown', handlePointerDown);
    document.addEventListener('keydown', handleEscape);
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown);
      document.removeEventListener('keydown', handleEscape);
    };
  }, [pinnedFlyoutId]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (
        document.querySelector('.guide-modal-backdrop') ||
        document.querySelector('.module-switcher-menu') ||
        document.querySelector('.section-switcher-menu')
      ) {
        return;
      }
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName ?? '';
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON') {
        return;
      }
      if (event.key === 'PageDown' || event.key === 'ArrowDown') {
        event.preventDefault();
        stepNext();
      } else if (event.key === 'PageUp' || event.key === 'ArrowUp') {
        event.preventDefault();
        stepPrev();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  });

  const isCompactRail = railGroups.length > 8;

  return (
    <div className="module-deck">
      <aside
        ref={railRef}
        className={isCompactRail ? 'subpage-dots is-compact' : 'subpage-dots'}
        aria-label="Subpage navigation"
      >
        <button
          type="button"
          className="subpage-arrow-btn is-top-btn"
          disabled={activeSubpage === firstIndex}
          onClick={() => {
            setPinnedFlyoutId(null);
            onSelect(firstIndex);
          }}
          title="Back to top (Overview)"
          aria-label="Back to top"
        >
          <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <line
              x1="2.5"
              y1="2.5"
              x2="11.5"
              y2="2.5"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
            <polyline
              points="3.5,8.2 7,4.7 10.5,8.2"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <line
              x1="7"
              y1="5"
              x2="7"
              y2="12"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
          </svg>
          <span className="subpage-dot-tooltip">Back to top</span>
        </button>

        <button
          type="button"
          className="subpage-arrow-btn"
          disabled={activeSubpage === firstIndex}
          onClick={stepPrev}
          title="Previous subpage (↑)"
          aria-label="Previous subpage"
        >
          <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <polyline
              points="3,9 7,4.8 11,9"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.9"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <span className="subpage-dot-tooltip">Previous</span>
        </button>

        <span className="subpage-rail-divider" aria-hidden="true" />

        {railGroups.map((group) => {
          const activeItem = group.items.find((sec) => sec.index === activeSubpage) ?? null;
          const isActiveGroup = activeItem !== null;
          const isMulti = group.items.length > 1;
          const displayBadge = activeItem ? getSubpageBadge(activeItem) : group.partBadge;
          const isPinned = pinnedFlyoutId === group.id;

          if (!isMulti) {
            const sec = group.items[0]!;
            return (
              <div key={`dot-wrap-${group.id}`} className="subpage-dot-entry">
                <button
                  type="button"
                  className={isActiveGroup ? 'subpage-dot is-active' : 'subpage-dot'}
                  title={sec.part ? `${sec.part} — ${sec.label}` : sec.label}
                  aria-label={`Go to ${sec.label}`}
                  aria-current={isActiveGroup ? 'step' : undefined}
                  onClick={() => {
                    setPinnedFlyoutId(null);
                    onSelect(sec.index);
                  }}
                >
                  <span className="subpage-dot-label" aria-hidden="true">
                    {displayBadge}
                  </span>
                  <span className="subpage-dot-tooltip">{sec.label}</span>
                </button>
              </div>
            );
          }

          return (
            <div
              key={`dot-wrap-${group.id}`}
              className={
                isPinned
                  ? 'subpage-dot-entry has-flyout is-flyout-open'
                  : 'subpage-dot-entry has-flyout'
              }
            >
              <button
                type="button"
                className={
                  isActiveGroup
                    ? 'subpage-dot is-active has-subpages'
                    : 'subpage-dot has-subpages'
                }
                aria-label={
                  group.partLabel
                    ? `${group.partLabel} (${group.items.length} sections)`
                    : `Part ${group.partBadge}`
                }
                aria-haspopup="menu"
                aria-expanded={isPinned}
                aria-current={isActiveGroup ? 'step' : undefined}
                onClick={() => {
                  if (isActiveGroup) {
                    setPinnedFlyoutId((prev) => (prev === group.id ? null : group.id));
                  } else {
                    setPinnedFlyoutId(null);
                    onSelect(group.items[0]!.index);
                  }
                }}
              >
                <span className="subpage-dot-label" aria-hidden="true">
                  {displayBadge}
                </span>
              </button>

              <div
                className="subpage-part-flyout"
                role="menu"
                aria-label={group.partLabel ?? `Part ${group.partBadge}`}
              >
                <div className="subpage-part-flyout-card">
                  {group.partLabel ? (
                    <div className="subpage-part-flyout-header">{group.partLabel}</div>
                  ) : null}
                  {group.items.map((sec) => {
                    const isSecActive = sec.index === activeSubpage;
                    return (
                      <button
                        key={sec.id}
                        type="button"
                        role="menuitemradio"
                        aria-checked={isSecActive}
                        className={
                          isSecActive
                            ? 'subpage-part-flyout-item is-active'
                            : 'subpage-part-flyout-item'
                        }
                        onClick={() => {
                          setPinnedFlyoutId(null);
                          onSelect(sec.index);
                        }}
                      >
                        <span className="subpage-part-flyout-badge" aria-hidden="true">
                          {getSubpageBadge(sec)}
                        </span>
                        <span className="subpage-part-flyout-text">
                          {stripSubpagePrefix(sec.label)}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          );
        })}

        <span className="subpage-rail-divider" aria-hidden="true" />

        <button
          type="button"
          className="subpage-arrow-btn"
          disabled={activeSubpage === lastIndex}
          onClick={stepNext}
          title="Next subpage (↓)"
          aria-label="Next subpage"
        >
          <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <polyline
              points="3,5 7,9.2 11,5"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.9"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <span className="subpage-dot-tooltip">Next</span>
        </button>
      </aside>

      <div ref={viewportRef} className="subpage-viewport">
        {children}
      </div>
    </div>
  );
}
