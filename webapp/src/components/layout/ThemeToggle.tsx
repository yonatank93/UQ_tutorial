import { useCallback, useEffect, useState } from 'react';

type ThemeMode = 'light' | 'dark';

const STORAGE_KEY = 'theme';

function readEffectiveTheme(): ThemeMode {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return 'light';
  }
  const explicit = document.documentElement.dataset.theme;
  if (explicit === 'dark' || explicit === 'light') {
    return explicit;
  }
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

export function applyStoredThemeValue(value: string | null): ThemeMode {
  if (typeof document !== 'undefined') {
    if (value === 'dark' || value === 'light') {
      document.documentElement.dataset.theme = value;
    } else {
      delete document.documentElement.dataset.theme;
    }
  }
  return readEffectiveTheme();
}

/**
 * Color theme toggle matching yonatank93.github.io and Model Manifold Lab:
 * shares localStorage["theme"] ("light" | "dark") and document.documentElement.dataset.theme,
 * and stays live-synced across same-origin tabs / parent iframes via the `storage` event.
 */
export function ThemeToggle() {
  const [theme, setTheme] = useState<ThemeMode>('light');

  useEffect(() => {
    setTheme(readEffectiveTheme());

    const mq = window.matchMedia?.('(prefers-color-scheme: dark)');
    const handleMediaChange = () => setTheme(readEffectiveTheme());
    if (mq?.addEventListener) {
      mq.addEventListener('change', handleMediaChange);
    }

    const handleStorage = (event: StorageEvent) => {
      if (event.key !== null && event.key !== STORAGE_KEY) return;
      setTheme(applyStoredThemeValue(event.newValue));
    };
    window.addEventListener('storage', handleStorage);

    return () => {
      if (mq?.removeEventListener) {
        mq.removeEventListener('change', handleMediaChange);
      }
      window.removeEventListener('storage', handleStorage);
    };
  }, []);

  const handleToggle = useCallback(() => {
    const current = readEffectiveTheme();
    const next: ThemeMode = current === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Theme still switches visibly even if storage is unavailable.
    }
    setTheme(next);
  }, []);

  const nextTheme: ThemeMode = theme === 'dark' ? 'light' : 'dark';
  const label = `Switch to ${nextTheme} mode`;

  return (
    <button
      type="button"
      id="theme-toggle"
      className="theme-toggle"
      aria-label={label}
      title={label}
      aria-pressed={theme === 'dark'}
      onClick={handleToggle}
    >
      <svg className="moon-icon" viewBox="0 0 24 24" aria-hidden="true">
        <path d="M20.5 14.3A8.5 8.5 0 0 1 9.7 3.5 8.5 8.5 0 1 0 20.5 14.3Z" />
      </svg>
      <svg className="sun-icon" viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="12" cy="12" r="4" />
        <path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
      </svg>
    </button>
  );
}
