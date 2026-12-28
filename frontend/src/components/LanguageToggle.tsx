import React from 'react';
import { Languages } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';

export const LanguageToggle: React.FC = () => {
  const { t, locale, setLocale } = useI18n();
  const next = locale === 'en' ? 'ar' : 'en';
  return (
    <button
      type="button"
      onClick={() => setLocale(next)}
      className="btn-secondary px-3 py-1.5 text-xs"
      title={t('nav.languageLabel')}
    >
      <Languages aria-hidden className="h-3.5 w-3.5" />
      <span lang={next}>{t('nav.language')}</span>
    </button>
  );
};
