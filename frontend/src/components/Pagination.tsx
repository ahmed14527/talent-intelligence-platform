import React from 'react';
import { useI18n } from '../i18n/I18nContext';

export const Pagination: React.FC<{
  total: number;
  offset: number;
  pageSize: number;
  onChange: (offset: number) => void;
}> = ({ total, offset, pageSize, onChange }) => {
  const { t, number } = useI18n();
  return (
    <div className="text-muted flex items-center justify-between border-t border-slate-200 px-4 py-3 text-xs dark:border-slate-800">
      <span aria-live="polite">
        {t('common.showing', {
          from: number(offset + 1),
          to: number(Math.min(offset + pageSize, total)),
          total: number(total),
        })}
      </span>
      <div className="flex gap-2">
        <button
          type="button"
          className="btn-secondary py-1 text-xs"
          disabled={offset === 0}
          onClick={() => onChange(Math.max(0, offset - pageSize))}
        >
          {t('common.previous')}
        </button>
        <button
          type="button"
          className="btn-secondary py-1 text-xs"
          disabled={offset + pageSize >= total}
          onClick={() => onChange(offset + pageSize)}
        >
          {t('common.next')}
        </button>
      </div>
    </div>
  );
};
