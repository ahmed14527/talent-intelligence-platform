import React from 'react';
import { useI18n } from '../i18n/I18nContext';

const LABELS = {
  synthetic: 'common.synthetic',
  user: 'common.userData',
  imported: 'common.imported',
} as const;

export const OriginBadge: React.FC<{ origin: string }> = ({ origin }) => {
  const { t } = useI18n();
  return (
    <span
      className={`badge ${
        origin === 'synthetic'
          ? 'bg-amber-100 text-amber-900 dark:bg-amber-900/50 dark:text-amber-200'
          : 'bg-emerald-100 text-emerald-900 dark:bg-emerald-900/50 dark:text-emerald-200'
      }`}
    >
      {origin in LABELS ? t(LABELS[origin as keyof typeof LABELS]) : origin}
    </span>
  );
};
