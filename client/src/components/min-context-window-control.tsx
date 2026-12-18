import { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { useI18n } from '@/i18n'
import { apiFetch } from '@/lib/api'
import { Tooltip } from '@/components/tooltip'

// Minimum context window floor (Phase 8, moved to the routing strategy page
// in the Phase 8 fixup): drop models whose advertised context window is below
// this from the ROUTING POOL. Independent of the routing-strategy snapshot —
// it lives in settings, so it owns its own query + mutation, like the
// reliability floor next to it.
//
// NOT the same thing as the context buckets in the catalog toolbar below:
// those only filter which rows this page shows, while this floor decides
// which models may serve a request at all. The visible label says "(routing
// pool)" so the two controls never read as duplicates of each other; the
// tooltip below only adds the detail.
export type MinContextWindowValue = 'off' | '32k' | '128k' | '200k' | '512k' | '1m'

const MIN_CONTEXT_WINDOW_VALUES: ReadonlyArray<MinContextWindowValue> = ['off', '32k', '128k', '200k', '512k', '1m']

async function fetchFloor(): Promise<string> {
  const data = await apiFetch<{ value: string }>('/api/settings/min-context-window')
  // A malformed payload must not fail the query (and with it the whole
  // strategy card): garbage reads as 'off', the same posture as the server's
  // minContextWindowFloor() parser.
  return typeof data?.value === 'string' ? data.value : 'off'
}

export function MinContextWindowControl() {
  const { t } = useI18n()
  const queryClient = useQueryClient()
  // No retries: a failing GET must degrade to 'off' at once, not hold the
  // strategy card in a retry loop (and not spam a down server three times).
  const { data } = useQuery({ queryKey: ['settings', 'min-context-window'], queryFn: fetchFloor, retry: false })
  const serverValue: MinContextWindowValue =
    data != null && (MIN_CONTEXT_WINDOW_VALUES as ReadonlyArray<string>).includes(data)
      ? (data as MinContextWindowValue)
      : 'off'

  // Optimistic override only: the displayed value is the server value unless
  // a PUT is in flight (or just failed and is being rolled back). No
  // useEffect sync — the query is the source of truth, so a poll or another
  // tab changing the floor shows up as soon as the query refetches.
  const [optimistic, setOptimistic] = useState<MinContextWindowValue | null>(null)
  const value = optimistic ?? serverValue

  const mutation = useMutation({
    mutationFn: (next: MinContextWindowValue) =>
      apiFetch('/api/settings/min-context-window', {
        method: 'PUT',
        body: JSON.stringify({ value: next }),
      }),
  })

  // Optimistic update with revert on error. A failed PUT must not leave the
  // page claiming a floor that is not in force: clearing the override falls
  // back to the server value. On success the override clears only once the
  // invalidation refetch has landed, so the select never flickers back to
  // the pre-PUT server value while the refetch is in flight.
  function update(next: MinContextWindowValue) {
    if (next === value) return
    setOptimistic(next)
    mutation.mutate(next, {
      onError: () => setOptimistic(null),
      onSuccess: () => {
        void queryClient
          .invalidateQueries({ queryKey: ['settings', 'min-context-window'] })
          .then(() => setOptimistic(null), () => setOptimistic(null))
      },
    })
  }

  return (
    <label className="inline-flex items-center gap-2 text-xs text-muted-foreground">
      <span>{t('strategies.minContextWindow')}</span>
      <select
        value={value}
        disabled={mutation.isPending}
        onChange={e => update(e.target.value as MinContextWindowValue)}
        aria-label={t('strategies.minContextWindow')}
        className="rounded-lg border bg-background px-2 py-1.5 text-xs text-foreground"
      >
        <option value="off">{t('strategies.minContextWindowOff')}</option>
        <option value="32k">32k</option>
        <option value="128k">128k</option>
        <option value="200k">200k</option>
        <option value="512k">512k</option>
        <option value="1m">1m</option>
      </select>
      <Tooltip text={t('strategies.minContextWindowHint')}>
        <span className="cursor-help underline decoration-dotted underline-offset-2">?</span>
      </Tooltip>
    </label>
  )
}
