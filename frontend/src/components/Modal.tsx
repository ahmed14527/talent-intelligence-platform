import React, { useId, useLayoutEffect, useRef } from 'react';
import { useI18n } from '../i18n/I18nContext';
import { ErrorAlert } from './StateViews';

/**
 * Native modal dialog: the browser traps focus, makes the page behind inert, closes on Escape,
 * and returns focus to the element that opened it.
 */
export const Modal: React.FC<{ title: string; onClose: () => void; children: React.ReactNode }> = ({
  title,
  onClose,
  children,
}) => {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();

  // Layout effect: its cleanup runs while the dialog is still in the page, which close() needs
  // in order to return focus to the opener
  useLayoutEffect(() => {
    const dialog = ref.current;
    if (!dialog) return undefined;
    if (typeof dialog.showModal === 'function') {
      if (!dialog.open) dialog.showModal();
      return () => dialog.close();
    }
    dialog.setAttribute('open', ''); // Test DOMs without dialog support
    return undefined;
  }, []);

  return (
    <dialog
      ref={ref}
      aria-labelledby={titleId}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      className="card m-auto max-h-[90vh] w-[calc(100%-2rem)] max-w-lg overflow-y-auto text-start text-slate-900 backdrop:bg-black/50 dark:text-slate-100"
    >
      <h2 id={titleId} className="mb-4 text-lg font-bold">
        {title}
      </h2>
      {children}
    </dialog>
  );
};

export const ConfirmDialog: React.FC<{
  title: string;
  body: string;
  confirmLabel: string;
  pending: boolean;
  error?: unknown;
  onConfirm: () => void;
  onClose: () => void;
}> = ({ title, body, confirmLabel, pending, error, onConfirm, onClose }) => {
  const { t, errorText } = useI18n();
  return (
    <Modal title={title} onClose={onClose}>
      <div className="space-y-4">
        <p className="text-sm">{body}</p>
        {Boolean(error) && <ErrorAlert message={errorText(error)} />}
        <div className="flex justify-end gap-2">
          <button type="button" className="btn-secondary" onClick={onClose}>
            {t('common.cancel')}
          </button>
          <button
            type="button"
            className="btn-primary bg-rose-700 hover:bg-rose-800"
            disabled={pending}
            onClick={onConfirm}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </Modal>
  );
};
