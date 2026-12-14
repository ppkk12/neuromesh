/**
 * Light / Dark / System theme. The choice is stored in localStorage; `data-theme` on <html> always holds the resolved
 * value (light | dark), so CSS needs one selector. A tiny inline script in index.html applies it before first paint.
 */
export type ThemePref = 'light' | 'dark' | 'system';
export const THEME_KEY = 'nm.theme';

export function themePref(): ThemePref {
  try {
    const v = localStorage.getItem(THEME_KEY);
    if (v === 'light' || v === 'dark' || v === 'system') return v;
  } catch {
    /* private mode */
  }
  return 'system';
}

export const resolveTheme = (pref: ThemePref, systemDark: boolean): 'light' | 'dark' => (pref === 'system' ? (systemDark ? 'dark' : 'light') : pref);

const media = (): MediaQueryList | null => (typeof matchMedia === 'function' ? matchMedia('(prefers-color-scheme: dark)') : null);

export function applyTheme(pref: ThemePref = themePref()): 'light' | 'dark' {
  const r = resolveTheme(pref, media()?.matches ?? false);
  document.documentElement.dataset.theme = r;
  document.documentElement.dataset.themePref = pref;
  for (const m of document.querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]')) m.content = r === 'dark' ? '#1c1c1e' : '#f5f5f7';
  return r;
}

export function setThemePref(pref: ThemePref): void {
  try {
    localStorage.setItem(THEME_KEY, pref);
  } catch {
    /* private mode */
  }
  applyTheme(pref);
}

/** follow the OS while the preference is "system" */
export function watchSystemTheme(onChange: () => void): void {
  media()?.addEventListener('change', () => {
    if (themePref() === 'system') {
      applyTheme('system');
      onChange();
    }
  });
}
