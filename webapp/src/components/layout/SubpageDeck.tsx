import { useEffect, useRef } from 'react';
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

export function getSubpageBadge(
  subpage: number | Pick<SubpageDefinition<number>, 'index' | 'badge'>,
): string {
  if (typeof subpage === 'number') {
    return subpage === 0 ? 'i' : String(subpage);
  }
  if (subpage.badge) return subpage.badge;
  return subpage.index === 0 ? 'i' : String(subpage.index);
}

/**
 * Full-viewport discrete subpage deck aligned with Model Manifold Lab:
 * - Prominent right-edge vertical pill rail (Back to top, Previous, numbered pills with tooltips, Next)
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

  const firstIndex = subpages[0]!.index;
  const lastIndex = subpages[subpages.length - 1]!.index;
  const currentPos = Math.max(
    0,
    subpages.findIndex((sec) => sec.index === activeSubpage),
  );

  const stepPrev = () => {
    if (onPrev) {
      onPrev();
      return;
    }
    const prev = subpages[currentPos - 1];
    if (prev) onSelect(prev.index);
  };

  const stepNext = () => {
    if (onNext) {
      onNext();
      return;
    }
    const next = subpages[currentPos + 1];
    if (next) onSelect(next.index);
  };

  useEffect(() => {
    if (viewportRef.current) {
      viewportRef.current.scrollTop = 0;
    }
    if (typeof window !== 'undefined' && typeof window.scrollTo === 'function') {
      window.scrollTo(0, 0);
    }
  }, [activeSubpage]);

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

  const isCompactRail = subpages.length > 8;

  return (
    <div className="module-deck">
      <aside
        className={isCompactRail ? 'subpage-dots is-compact' : 'subpage-dots'}
        aria-label="Subpage navigation"
      >
        <button
          type="button"
          className="subpage-arrow-btn is-top-btn"
          disabled={activeSubpage === firstIndex}
          onClick={() => onSelect(firstIndex)}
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

        {subpages.map((sec, idx) => {
          const isActive = activeSubpage === sec.index;
          const prev = idx > 0 ? subpages[idx - 1] : undefined;
          const startsNewPart = Boolean(
            prev && sec.part && (prev.part ? prev.part !== sec.part : prev.index === 0),
          );
          return (
            <div key={`dot-wrap-${sec.id}`} className="subpage-dot-entry">
              {startsNewPart ? <span className="subpage-part-gap" aria-hidden="true" /> : null}
              <button
                type="button"
                className={isActive ? 'subpage-dot is-active' : 'subpage-dot'}
                title={sec.part ? `${sec.part} — ${sec.label}` : sec.label}
                aria-label={`Go to ${sec.label}`}
                aria-current={isActive ? 'step' : undefined}
                onClick={() => onSelect(sec.index)}
              >
                <span className="subpage-dot-label" aria-hidden="true">
                  {getSubpageBadge(sec)}
                </span>
                <span className="subpage-dot-tooltip">{sec.label}</span>
              </button>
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
