import React, { useId } from 'react';
import { useI18n } from '../i18n/I18nContext';

interface FieldChildProps {
  id: string;
  required?: boolean;
  'aria-describedby'?: string;
}

/** Visible label, hint, and required marker wired to a form control. */
export const Field: React.FC<{
  label: string;
  hint?: string;
  required?: boolean;
  className?: string;
  children: (props: FieldChildProps) => React.ReactNode;
}> = ({ label, hint, required, className, children }) => {
  const id = useId();
  const { t } = useI18n();
  return (
    <div className={className}>
      <label htmlFor={id} className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
        {label}
        {required && <span className="text-muted"> ({t('common.required')})</span>}
      </label>
      {children({ id, required, 'aria-describedby': hint ? `${id}-hint` : undefined })}
      {hint && (
        <p id={`${id}-hint`} className="text-muted mt-1 text-xs">
          {hint}
        </p>
      )}
    </div>
  );
};
