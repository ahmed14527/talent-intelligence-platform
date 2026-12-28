import React, { Suspense, useEffect, useRef, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  Briefcase,
  Compass,
  FlaskConical,
  GitCompare,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  Moon,
  Settings,
  Sparkles,
  Sun,
  Trophy,
  Users,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useTheme } from '../context/ThemeContext';
import { useI18n } from '../i18n/I18nContext';
import type { MessageKey } from '../i18n/en';
import { ErrorBoundary } from './ErrorBoundary';
import { LanguageToggle } from './LanguageToggle';
import { LoadingSkeleton } from './StateViews';

interface NavItem {
  to: string;
  label: MessageKey;
  icon: typeof Users;
  permission?: string;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'nav.overview', icon: LayoutDashboard },
  { to: '/candidates', label: 'nav.candidates', icon: Users, permission: 'candidates:read' },
  { to: '/jobs', label: 'nav.jobs', icon: Briefcase, permission: 'jobs:read' },
  { to: '/matching', label: 'nav.matching', icon: GitCompare, permission: 'candidates:read' },
  { to: '/ranking', label: 'nav.ranking', icon: Trophy, permission: 'ranking:run' },
  { to: '/skill-gaps', label: 'nav.skillGaps', icon: Sparkles, permission: 'recommendations:run' },
  { to: '/career-paths', label: 'nav.careerPaths', icon: Compass, permission: 'recommendations:run' },
  { to: '/ml/monitoring', label: 'nav.monitoring', icon: Activity, permission: 'ml:read' },
  { to: '/ml/models', label: 'nav.models', icon: Layers, permission: 'ml:read' },
  { to: '/ml/experiments', label: 'nav.experiments', icon: FlaskConical, permission: 'ml:read' },
  { to: '/settings', label: 'nav.settings', icon: Settings },
];

export const Layout: React.FC = () => {
  const { user, logout, hasPermission } = useAuth();
  const { theme, toggleTheme } = useTheme();
  const { t } = useI18n();
  const { pathname } = useLocation();
  const [open, setOpen] = useState(false);
  const menuButton = useRef<HTMLButtonElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const current = NAV_ITEMS.find(({ to }) => (to === '/' ? pathname === '/' : pathname.startsWith(to)));

  useEffect(() => {
    document.title = current ? `${t(current.label)} · ${t('app.name')}` : t('app.name');
  }, [current, t]);

  useEffect(() => {
    if (!open) return undefined;
    const opener = menuButton.current;
    closeButton.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
      opener?.focus();
    };
  }, [open]);

  return (
    <div className="flex min-h-screen bg-slate-50 dark:bg-slate-950">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:start-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-white focus:px-4 focus:py-2 focus:text-slate-900"
      >
        {t('nav.skip')}
      </a>

      {open && (
        <div aria-hidden className="fixed inset-0 z-30 bg-black/40 lg:hidden" onClick={() => setOpen(false)} />
      )}

      {/* "invisible" also removes the closed drawer from the tab order on small screens */}
      <aside
        className={`fixed inset-y-0 start-0 z-40 w-64 transform overflow-y-auto border-e border-slate-200 bg-white transition-transform dark:border-slate-800 dark:bg-slate-900 lg:visible lg:static lg:translate-x-0 rtl:lg:translate-x-0 ${
          open ? 'translate-x-0' : 'invisible -translate-x-full rtl:translate-x-full'
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-slate-200 px-5 dark:border-slate-800">
          <div className="flex items-center gap-2.5">
            <BarChart3 aria-hidden className="h-6 w-6 text-brand-600 dark:text-brand-400" />
            <span className="text-sm font-bold tracking-tight">{t('app.shortName')}</span>
          </div>
          <button
            ref={closeButton}
            type="button"
            className="p-2 lg:hidden"
            onClick={() => setOpen(false)}
            aria-label={t('nav.closeMenu')}
          >
            <X aria-hidden className="h-5 w-5" />
          </button>
        </div>
        <nav aria-label={t('nav.main')} className="space-y-1 p-3">
          {NAV_ITEMS.filter(({ permission }) => !permission || hasPermission(permission)).map(
            ({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                onClick={() => setOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition ${
                    isActive
                      ? 'bg-brand-50 text-brand-700 dark:bg-brand-600/20 dark:text-brand-100'
                      : 'text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800'
                  }`
                }
              >
                <Icon aria-hidden className="h-4 w-4" />
                {t(label)}
              </NavLink>
            )
          )}
        </nav>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-2 border-b border-slate-200 bg-white/95 px-4 backdrop-blur dark:border-slate-800 dark:bg-slate-900/95 lg:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <button
              ref={menuButton}
              type="button"
              className="p-2 lg:hidden"
              onClick={() => setOpen(true)}
              aria-label={t('nav.openMenu')}
              aria-expanded={open}
            >
              <Menu aria-hidden className="h-5 w-5" />
            </button>
            <div className="flex min-w-0 items-center gap-2 text-sm">
              <span className="truncate font-semibold">{user?.organization_name}</span>
              {user && (
                <span className="hidden rounded-md bg-slate-100 px-2 py-0.5 text-xs text-slate-600 dark:bg-slate-800 dark:text-slate-300 sm:inline">
                  {t(`role.${user.role}` as MessageKey)}
                </span>
              )}
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2 sm:gap-3">
            <LanguageToggle />
            <button
              type="button"
              onClick={toggleTheme}
              className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              aria-label={t(theme === 'dark' ? 'nav.themeLight' : 'nav.themeDark')}
            >
              {theme === 'dark' ? <Sun aria-hidden className="h-4 w-4" /> : <Moon aria-hidden className="h-4 w-4" />}
            </button>
            <span className="text-muted hidden text-xs md:inline">{user?.email}</span>
            <button
              type="button"
              onClick={() => void logout()}
              aria-label={t('nav.signOut')}
              className="btn-secondary px-3 py-1.5 text-xs"
            >
              <LogOut aria-hidden className="h-3.5 w-3.5 rtl:-scale-x-100" />
              <span className="hidden sm:inline">{t('nav.signOut')}</span>
            </button>
          </div>
        </header>

        <main id="main" tabIndex={-1} className="flex-1 p-4 outline-none lg:p-8">
          <ErrorBoundary resetKey={pathname}>
            <Suspense fallback={<LoadingSkeleton rows={5} />}>
              <Outlet />
            </Suspense>
          </ErrorBoundary>
        </main>
      </div>
    </div>
  );
};
