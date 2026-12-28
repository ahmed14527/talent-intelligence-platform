import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { ApiError } from '../api/client';
import { ar } from './ar';
import { en, type MessageKey } from './en';

export type Locale = 'en' | 'ar';
type Params = Record<string, string | number>;

const STORAGE_KEY = 'tip_locale';
const MESSAGES = { en, ar };
// Latin digits in Arabic keep scores, versions, and dates comparable with exported data
const INTL_LOCALE: Record<Locale, string> = { en: 'en', ar: 'ar-u-nu-latn' };

interface I18nValue {
  locale: Locale;
  setLocale: (locale: Locale) => void;
  t: (key: MessageKey, params?: Params) => string;
  number: (value: number, digits?: number) => string;
  percent: (fraction: number) => string;
  date: (iso: string) => string;
  errorText: (error: unknown) => string;
}

function translate(locale: Locale, key: MessageKey, params?: Params): string {
  const message = MESSAGES[locale][key];
  if (!params) return message;
  return message.replace(/\{(\w+)\}/g, (match, name: string) => String(params[name] ?? match));
}

function errorKey(status: number): MessageKey {
  if (status === 0) return 'error.network';
  if (status === 401) return 'error.unauthorized';
  if (status === 403) return 'error.forbidden';
  if (status === 404) return 'error.notFound';
  if (status === 409) return 'error.conflict';
  if (status === 413) return 'error.tooLarge';
  if (status === 429) return 'error.rateLimited';
  if (status === 502 || status === 503 || status === 504) return 'error.unavailable';
  return status >= 500 ? 'error.server' : 'error.validation';
}

function createValue(locale: Locale, setLocale: (locale: Locale) => void): I18nValue {
  const intl = INTL_LOCALE[locale];
  return {
    locale,
    setLocale,
    t: (key, params) => translate(locale, key, params),
    number: (value, digits = 0) =>
      new Intl.NumberFormat(intl, {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
      }).format(value),
    percent: (fraction) =>
      new Intl.NumberFormat(intl, {
        style: 'percent',
        minimumFractionDigits: 1,
        maximumFractionDigits: 1,
      }).format(fraction),
    date: (iso) =>
      new Intl.DateTimeFormat(intl, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(iso)),
    errorText: (error) => {
      if (!(error instanceof ApiError)) return translate(locale, 'error.server');
      // The API explains client errors precisely, but only in English
      if (locale === 'en' && error.status >= 400 && error.status < 500 && error.detail) return error.detail;
      return translate(locale, errorKey(error.status));
    },
  };
}

const I18nContext = createContext<I18nValue>(createValue('en', () => undefined));

function initialLocale(): Locale {
  const stored = localStorage.getItem(STORAGE_KEY);
  if (stored === 'en' || stored === 'ar') return stored;
  return navigator.language?.toLowerCase().startsWith('ar') ? 'ar' : 'en';
}

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [locale, setLocaleState] = useState<Locale>(initialLocale);

  const setLocale = useCallback((next: Locale) => {
    localStorage.setItem(STORAGE_KEY, next);
    setLocaleState(next);
  }, []);

  useEffect(() => {
    document.documentElement.lang = locale;
    document.documentElement.dir = locale === 'ar' ? 'rtl' : 'ltr';
  }, [locale]);

  const value = useMemo(() => createValue(locale, setLocale), [locale, setLocale]);
  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
};

export const useI18n = (): I18nValue => useContext(I18nContext);
