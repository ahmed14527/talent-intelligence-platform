import React, { useState } from 'react';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { apiRequest } from '../api/client';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { useI18n } from '../i18n/I18nContext';
import type { MessageKey } from '../i18n/en';
import type { Candidate, Job, Paginated } from '../types/api';
import { Field } from './Field';
import { ErrorAlert } from './StateViews';

const PAGE = 50;

interface PickerProps<T> {
  path: string;
  value: string;
  onChange: (id: string) => void;
  label: MessageKey;
  placeholder: MessageKey;
  filterLabel: MessageKey;
  describe: (item: T) => string;
}

/** Server-filtered select, so every record is reachable however many the organization has. */
function EntityPicker<T extends { id: string }>(props: PickerProps<T>) {
  const { path, value, onChange, label, placeholder, filterLabel, describe } = props;
  const { t, errorText } = useI18n();
  const [filter, setFilter] = useState('');
  const search = useDebouncedValue(filter.trim());

  const listQ = useQuery({
    queryKey: ['picker', path, search],
    queryFn: () => {
      const params = new URLSearchParams({ limit: String(PAGE) });
      if (search) params.set('search', search);
      return apiRequest<Paginated<T>>(`${path}?${params.toString()}`);
    },
    placeholderData: keepPreviousData,
  });
  const items = listQ.data?.items ?? [];
  // Keep the chosen record visible when the filter (or a deep link) excludes it from the list
  const selectedQ = useQuery({
    queryKey: ['picker-item', path, value],
    queryFn: () => apiRequest<T>(`${path}/${value}`),
    enabled: Boolean(value) && listQ.isSuccess && !items.some((item) => item.id === value),
  });
  const options =
    value && selectedQ.data && !items.some((i) => i.id === value) ? [selectedQ.data, ...items] : items;
  const total = listQ.data?.total ?? 0;

  return (
    <div className="min-w-0 flex-1 space-y-2">
      <Field label={t(filterLabel)}>
        {(field) => (
          <input
            {...field}
            type="search"
            className="input-field"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
        )}
      </Field>
      <Field
        label={t(label)}
        hint={total > items.length ? t('picker.more', { shown: items.length, total }) : undefined}
      >
        {(field) => (
          <select {...field} className="input-field" value={value} onChange={(e) => onChange(e.target.value)}>
            <option value="">{listQ.isLoading ? t('common.loading') : t(placeholder)}</option>
            {options.map((item) => (
              <option key={item.id} value={item.id}>
                {describe(item)}
              </option>
            ))}
          </select>
        )}
      </Field>
      {listQ.error && <ErrorAlert message={errorText(listQ.error)} onRetry={() => void listQ.refetch()} />}
    </div>
  );
}

interface ValueProps {
  value: string;
  onChange: (id: string) => void;
}

export const CandidatePicker: React.FC<ValueProps> = (props) => (
  <EntityPicker<Candidate>
    {...props}
    path="/candidates"
    label="picker.candidate"
    placeholder="picker.selectCandidate"
    filterLabel="picker.filterCandidates"
    describe={(c) => (c.current_role ? `${c.full_name} (${c.current_role})` : c.full_name)}
  />
);

export const JobPicker: React.FC<ValueProps> = (props) => (
  <EntityPicker<Job>
    {...props}
    path="/jobs"
    label="picker.job"
    placeholder="picker.selectJob"
    filterLabel="picker.filterJobs"
    describe={(j) => j.title}
  />
);
