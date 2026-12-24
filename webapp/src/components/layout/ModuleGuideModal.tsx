import { useEffect, useRef } from 'react';
import type { MouseEvent as ReactMouseEvent, WheelEvent as ReactWheelEvent } from 'react';
import type { ActiveModuleId } from '../../modules/types';
import { getModuleSubpageGuide } from './moduleGuides';

export interface ModuleGuideButtonProps {
  readonly isOpen: boolean;
  readonly onClick: () => void;
}

export function ModuleGuideButton({ isOpen, onClick }: ModuleGuideButtonProps) {
  return (
    <button
      type="button"
      className={isOpen ? 'guide-trigger-btn is-open' : 'guide-trigger-btn'}
      aria-haspopup="dialog"
      aria-expanded={isOpen}
      aria-label="Open quick user guide and things to try"
      title="Quick user guide & things to try (?)"
      onClick={onClick}
    >
      <svg className="guide-trigger-icon" viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="12" cy="12" r="9.5" />
        <path d="M9.6 9.3a2.5 2.5 0 0 1 4.7.9c0 1.6-2.3 2.1-2.3 3.4" />
        <circle cx="12" cy="17.1" r="0.85" fill="currentColor" stroke="none" />
      </svg>
      <span>Guide</span>
    </button>
  );
}

export interface ModuleGuideModalProps {
  readonly isOpen: boolean;
  readonly moduleId: ActiveModuleId;
  readonly subpage: number;
  readonly onClose: () => void;
}

export function ModuleGuideModal({ isOpen, moduleId, subpage, onClose }: ModuleGuideModalProps) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!isOpen) return undefined;
    closeBtnRef.current?.focus();

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const guide = getModuleSubpageGuide(moduleId, subpage);

  const handleBackdropClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (event.target === event.currentTarget) onClose();
  };

  const handleWheel = (event: ReactWheelEvent<HTMLDivElement>) => {
    event.stopPropagation();
  };

  return (
    <div
      className="guide-modal-backdrop"
      role="presentation"
      onClick={handleBackdropClick}
      onWheel={handleWheel}
    >
      <div
        className="guide-modal-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="guide-modal-title"
      >
        <div className="guide-modal-header">
          <div className="guide-modal-title-group">
            <span className="guide-modal-badge">{guide.badge}</span>
            <h2 id="guide-modal-title" className="guide-modal-title">
              {guide.title}
            </h2>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="guide-modal-close"
            aria-label="Close guide"
            title="Close (Esc)"
            onClick={onClose}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M6 6l12 12M18 6L6 18" />
            </svg>
          </button>
        </div>

        <p className="guide-modal-summary">{guide.summary}</p>

        <div className="guide-modal-grid">
          <section className="guide-modal-col" aria-label="Quick guide">
            <h3 className="guide-modal-col-title">
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <circle cx="12" cy="12" r="9" />
                <polygon points="15.5 8.5 13.7 13.7 8.5 15.5 10.3 10.3 15.5 8.5" />
              </svg>
              Quick Guide
            </h3>
            <ul className="guide-modal-list">
              {guide.howToUse.map((item) => (
                <li key={item.lead}>
                  <strong>{item.lead}</strong> {item.text}
                </li>
              ))}
            </ul>
          </section>

          <section className="guide-modal-col is-try" aria-label="Things to try">
            <h3 className="guide-modal-col-title">
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M9 3h6m-5 0v5.2L5.3 16.5A2.5 2.5 0 0 0 7.4 20h9.2a2.5 2.5 0 0 0 2.1-3.5L14 8.2V3" />
                <path d="M7.8 14.5h8.4" />
              </svg>
              Things to Try
            </h3>
            <ul className="guide-modal-list">
              {guide.thingsToTry.map((item) => (
                <li key={item.lead}>
                  <strong>{item.lead}</strong> {item.text}
                </li>
              ))}
            </ul>
          </section>
        </div>

        <div className="guide-modal-footer">
          <span className="guide-modal-hint">
            Sections: top menu, right-edge rail, or <kbd>↑</kbd>/<kbd>↓</kbd> · Toggle guide:{' '}
            <kbd>?</kbd> / <kbd>Esc</kbd>
          </span>
          <button type="button" className="guide-modal-done-btn" onClick={onClose}>
            Got it
          </button>
        </div>
      </div>
    </div>
  );
}
