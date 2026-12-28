import React from 'react';
import { useI18n } from '../i18n/I18nContext';

const Fallback: React.FC = () => {
  const { t } = useI18n();
  return (
    <div role="alert" className="card mx-auto mt-10 max-w-lg space-y-3 text-center">
      <h1 className="text-lg font-bold">{t('error.unexpectedTitle')}</h1>
      <p className="text-muted text-sm">{t('error.unexpectedBody')}</p>
      <button type="button" className="btn-primary" onClick={() => window.location.reload()}>
        {t('error.reload')}
      </button>
    </div>
  );
};

interface Props {
  /** Changing this (e.g. on navigation) clears a previous error. */
  resetKey?: string;
  children: React.ReactNode;
}

export class ErrorBoundary extends React.Component<Props, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }

  componentDidUpdate(previous: Props): void {
    if (this.state.failed && previous.resetKey !== this.props.resetKey) {
      this.setState({ failed: false });
    }
  }

  render(): React.ReactNode {
    return this.state.failed ? <Fallback /> : this.props.children;
  }
}
