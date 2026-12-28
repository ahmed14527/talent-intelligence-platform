import React, { lazy, Suspense } from 'react';
import { BrowserRouter, Link, Navigate, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { ApiError } from './api/client';
import { AuthProvider, useAuth } from './context/AuthContext';
import { ThemeProvider } from './context/ThemeContext';
import { I18nProvider, useI18n } from './i18n/I18nContext';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Layout } from './components/Layout';
import { EmptyState, ErrorAlert, LoadingSkeleton } from './components/StateViews';
import { LoginPage } from './pages/LoginPage';

// Pages load on demand; the charting library is only fetched by pages that draw charts
const InvitePage = lazy(() => import('./pages/InvitePage').then((m) => ({ default: m.InvitePage })));
const OverviewPage = lazy(() => import('./pages/OverviewPage').then((m) => ({ default: m.OverviewPage })));
const CandidatesPage = lazy(() => import('./pages/CandidatesPage').then((m) => ({ default: m.CandidatesPage })));
const CandidateProfilePage = lazy(() =>
  import('./pages/CandidateProfilePage').then((m) => ({ default: m.CandidateProfilePage }))
);
const JobsPage = lazy(() => import('./pages/JobsPage').then((m) => ({ default: m.JobsPage })));
const JobDetailsPage = lazy(() => import('./pages/JobDetailsPage').then((m) => ({ default: m.JobDetailsPage })));
const MatchingPage = lazy(() => import('./pages/MatchingPage').then((m) => ({ default: m.MatchingPage })));
const RankingPage = lazy(() => import('./pages/RankingPage').then((m) => ({ default: m.RankingPage })));
const SkillGapPage = lazy(() => import('./pages/SkillGapPage').then((m) => ({ default: m.SkillGapPage })));
const CareerPathPage = lazy(() => import('./pages/CareerPathPage').then((m) => ({ default: m.CareerPathPage })));
const MonitoringPage = lazy(() => import('./pages/MonitoringPage').then((m) => ({ default: m.MonitoringPage })));
const ModelVersionsPage = lazy(() =>
  import('./pages/ModelVersionsPage').then((m) => ({ default: m.ModelVersionsPage }))
);
const ExperimentsPage = lazy(() => import('./pages/ExperimentsPage').then((m) => ({ default: m.ExperimentsPage })));
const SettingsPage = lazy(() => import('./pages/SettingsPage').then((m) => ({ default: m.SettingsPage })));

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      // Client errors (403, 404, 422, 429) do not improve by asking again
      retry: (failures, error) =>
        failures < 1 && !(error instanceof ApiError && error.status >= 400 && error.status < 500),
      refetchOnWindowFocus: false,
    },
  },
});

const PageLoading: React.FC = () => (
  <div className="p-8">
    <LoadingSkeleton rows={5} />
  </div>
);

const ProtectedRoute: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { user, loading, loadError, reload } = useAuth();
  const { errorText } = useI18n();
  if (loading) return <PageLoading />;
  if (!user && loadError) {
    return (
      <div className="p-8">
        <ErrorAlert message={errorText(loadError)} onRetry={() => void reload()} />
      </div>
    );
  }
  if (!user) return <Navigate to="/login" replace />;
  return <>{children}</>;
};

/** Explains missing access instead of showing failing requests. The API enforces it regardless. */
const Require: React.FC<{ permission: string; children: React.ReactNode }> = ({ permission, children }) => {
  const { hasPermission } = useAuth();
  const { t } = useI18n();
  if (hasPermission(permission)) return <>{children}</>;
  return <EmptyState title={t('error.noAccessTitle')} description={t('error.noAccessBody')} />;
};

const NotFound: React.FC = () => {
  const { t } = useI18n();
  return (
    <EmptyState
      title={t('error.notFoundTitle')}
      description={t('error.notFound')}
      action={
        <Link to="/" className="btn-primary">
          {t('error.backHome')}
        </Link>
      }
    />
  );
};

const guard = (permission: string, page: React.ReactNode) => <Require permission={permission}>{page}</Require>;

export const AppRoutes: React.FC = () => (
  <Routes>
    <Route path="/login" element={<LoginPage />} />
    <Route
      path="/invite"
      element={
        <Suspense fallback={<PageLoading />}>
          <InvitePage />
        </Suspense>
      }
    />
    <Route
      element={
        <ProtectedRoute>
          <Layout />
        </ProtectedRoute>
      }
    >
      <Route path="/" element={<OverviewPage />} />
      <Route path="/candidates" element={guard('candidates:read', <CandidatesPage />)} />
      <Route path="/candidates/:id" element={guard('candidates:read', <CandidateProfilePage />)} />
      <Route path="/jobs" element={guard('jobs:read', <JobsPage />)} />
      <Route path="/jobs/:id" element={guard('jobs:read', <JobDetailsPage />)} />
      <Route path="/matching" element={guard('candidates:read', <MatchingPage />)} />
      <Route path="/ranking" element={guard('ranking:run', <RankingPage />)} />
      <Route path="/skill-gaps" element={guard('recommendations:run', <SkillGapPage />)} />
      <Route path="/career-paths" element={guard('recommendations:run', <CareerPathPage />)} />
      <Route path="/ml/monitoring" element={guard('ml:read', <MonitoringPage />)} />
      <Route path="/ml/models" element={guard('ml:read', <ModelVersionsPage />)} />
      <Route path="/ml/experiments" element={guard('ml:read', <ExperimentsPage />)} />
      <Route path="/settings" element={<SettingsPage />} />
      <Route path="*" element={<NotFound />} />
    </Route>
  </Routes>
);

export const App: React.FC = () => (
  <I18nProvider>
    <ThemeProvider>
      <ErrorBoundary>
        <QueryClientProvider client={queryClient}>
          <AuthProvider>
            <BrowserRouter>
              <AppRoutes />
            </BrowserRouter>
          </AuthProvider>
        </QueryClientProvider>
      </ErrorBoundary>
    </ThemeProvider>
  </I18nProvider>
);

export default App;
