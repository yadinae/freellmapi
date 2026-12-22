// @vitest-environment jsdom
//
// Regression tests for #2024: per-model "On" switches on Models > Chat models
// (FallbackPage) must persist immediately via PUT /api/fallback and survive a
// reload/remount, rather than only staging in local state with no network write.
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { I18nProvider } from '@/i18n'
import FallbackPage from './FallbackPage'
import type { FallbackEntry } from '@/lib/routing'

if (!globalThis.localStorage) {
  const store = new Map<string, string>()
  // @ts-expect-error minimal jsdom shim
  globalThis.localStorage = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
    removeItem: (k: string) => void store.delete(k),
  }
}

const apiFetchMock = vi.fn()
vi.mock('@/lib/api', () => ({
  apiFetch: (...args: unknown[]) => apiFetchMock(...args),
}))

// Stub secondary sections on FallbackPage so the test focuses on the table's
// per-model "On" switches and their PUT /api/fallback persistence.
vi.mock('@/components/getting-started', () => ({ GettingStarted: () => null }))
vi.mock('@/components/chain-manager', () => ({ ChainManager: () => null }))
vi.mock('@/components/penalty-inspector', () => ({ PenaltyInspector: () => null }))
vi.mock('@/components/reliability-floor-control', () => ({ ReliabilityFloorControl: () => null }))
vi.mock('@/components/provider-moment-control', () => ({ ProviderMomentControl: () => null }))

function makeEntry(overrides: Partial<FallbackEntry> & { modelDbId: number; modelId: string; displayName: string }): FallbackEntry {
  return {
    priority: overrides.modelDbId,
    effectivePriority: overrides.modelDbId,
    penalty: 0,
    rateLimitHits: 0,
    enabled: false,
    platform: 'google',
    intelligenceRank: 1,
    speedRank: 1,
    sizeLabel: 'Large',
    rpmLimit: null,
    rpdLimit: null,
    monthlyTokenBudget: '0',
    contextWindow: 128_000,
    supportsVision: false,
    supportsTools: true,
    keyCount: 1,
    ...overrides,
  }
}

let root: Root
let container: HTMLDivElement

beforeAll(() => {
  (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
})

beforeEach(() => {
  apiFetchMock.mockReset()
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root.unmount())
  container.remove()
})

async function flush(ticks = 6) {
  for (let i = 0; i < ticks; i++) {
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })
  }
}

async function mountPage() {
  const client = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  })
  act(() => {
    root.render(
      <QueryClientProvider client={client}>
        <I18nProvider initialLocale="en">
          <MemoryRouter initialEntries={['/models/chat']}>
            <FallbackPage />
          </MemoryRouter>
        </I18nProvider>
      </QueryClientProvider>,
    )
  })
  await vi.waitFor(() => {
    expect(getSwitches().length).toBeGreaterThan(0)
  })
  return client
}

function getSwitches(): HTMLButtonElement[] {
  return Array.from(container.querySelectorAll('[data-slot="switch"]')) as HTMLButtonElement[]
}

// Score mode shows enabled groups first (#318), so a switch's index is not
// its chain position: find a model's switch by the display name in its row.
function getSwitchByName(name: string): HTMLButtonElement {
  const found = getSwitches().find(s => s.closest('tr')?.textContent?.includes(name))
  if (!found) throw new Error(`no switch for ${name}`)
  return found
}

// Stage a reorder edit via jump-to-rank (#1317) — the staging path that
// remains after upstream #2498 made bulk enable/disable write immediately
// (confirm + undo) instead of staging behind the Save bar. Ranks are only
// editable in manual (priority) strategy.
async function stageReorder(fromRank: number, toRank: number) {
  const rankButton = [...container.querySelectorAll('button')]
    .find(b => b.getAttribute('aria-label') === 'Jump to rank' && b.textContent === String(fromRank))
  if (!rankButton) throw new Error(`no jump-to-rank button for rank ${fromRank}`)
  await act(async () => { rankButton.click() })
  const input = container.querySelector('input[type="number"]') as HTMLInputElement
  await act(async () => {
    const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!
    setValue.call(input, String(toRank))
    input.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await act(async () => { input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })) })
  await flush()
}

describe('FallbackPage per-model "On" switch persistence (#2024)', () => {
  it('sends PUT /api/fallback immediately when toggled and survives a reload', async () => {
    let serverEntries: FallbackEntry[] = [
      makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1, enabled: false }),
      makeEntry({ modelDbId: 102, modelId: 'gemini-2.5-flash', displayName: 'Gemini 2.5 Flash', priority: 2, enabled: true }),
    ]
    const putPayloads: Array<{ modelDbId: number; priority: number; enabled: boolean }[]> = []

    apiFetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/profiles/active') return { activeProfileId: 7 }
      if (url === '/api/fallback?profile=7' && (!init || !init.method || init.method === 'GET')) {
        return serverEntries.map(e => ({ ...e }))
      }
      if (url === '/api/fallback?profile=7' && init?.method === 'PUT') {
        const body = JSON.parse(String(init.body)) as { modelDbId: number; priority: number; enabled: boolean }[]
        putPayloads.push(body)
        const byId = new Map(body.map(item => [item.modelDbId, item]))
        serverEntries = serverEntries.map(e => {
          const updated = byId.get(e.modelDbId)
          return updated ? { ...e, priority: updated.priority, enabled: updated.enabled } : e
        })
        return { success: true }
      }
      if (url === '/api/fallback/routing') return { strategy: 'balanced', scores: [] }
      if (url === '/api/fallback/token-usage') return { totalBudget: 0, totalUsed: 0, models: [] }
      if (url === '/api/fallback/rate-limit-usage') return { rows: [] }
      return {}
    })

    await mountPage()
    const switchesBefore = getSwitches()
    expect(switchesBefore).toHaveLength(2)
    expect(getSwitchByName('Gemini 3.8 Flash').getAttribute('aria-checked')).toBe('false')
    expect(getSwitchByName('Gemini 2.5 Flash').getAttribute('aria-checked')).toBe('true')

    // Click the first model's "On" switch — no separate Save click required.
    act(() => { getSwitchByName('Gemini 3.8 Flash').click() })
    await flush()

    // Only the clicked row, at its saved priority, pinned to the shown chain.
    expect(putPayloads).toHaveLength(1)
    expect(putPayloads[0]).toEqual([{ modelDbId: 101, priority: 1, enabled: true }])
    expect(container.textContent).not.toContain('Save changes')

    // Simulate a full page reload / app restart with a fresh QueryClient.
    act(() => root.unmount())
    root = createRoot(container)
    await mountPage()

    expect(getSwitches()).toHaveLength(2)
    expect(getSwitchByName('Gemini 3.8 Flash').getAttribute('aria-checked')).toBe('true')
    expect(getSwitchByName('Gemini 2.5 Flash').getAttribute('aria-checked')).toBe('true')
  })

  it('preserves all toggles when two switches are clicked before the first PUT settles', async () => {
    let serverEntries: FallbackEntry[] = [
      makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1, enabled: false }),
      makeEntry({ modelDbId: 102, modelId: 'gemini-2.5-flash', displayName: 'Gemini 2.5 Flash', priority: 2, enabled: true }),
    ]
    const pendingPuts: Array<() => void> = []

    apiFetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/profiles/active') return { activeProfileId: 7 }
      if (url === '/api/fallback?profile=7' && (!init || !init.method || init.method === 'GET')) {
        return serverEntries.map(e => ({ ...e }))
      }
      if (url === '/api/fallback?profile=7' && init?.method === 'PUT') {
        const body = JSON.parse(String(init.body)) as { modelDbId: number; priority: number; enabled: boolean }[]
        await new Promise<void>(resolve => {
          pendingPuts.push(() => {
            const byId = new Map(body.map(item => [item.modelDbId, item]))
            serverEntries = serverEntries.map(e => {
              const updated = byId.get(e.modelDbId)
              return updated ? { ...e, priority: updated.priority, enabled: updated.enabled } : e
            })
            resolve()
          })
        })
        return { success: true }
      }
      if (url === '/api/fallback/routing') return { strategy: 'balanced', scores: [] }
      if (url === '/api/fallback/token-usage') return { totalBudget: 0, totalUsed: 0, models: [] }
      if (url === '/api/fallback/rate-limit-usage') return { rows: [] }
      return {}
    })

    await mountPage()

    // Click switch 1 (off -> on) and immediately click switch 2 (on -> off).
    act(() => { getSwitchByName('Gemini 3.8 Flash').click() })
    await flush(2)
    act(() => { getSwitchByName('Gemini 2.5 Flash').click() })
    await flush(2)

    // Resolve the queued PUTs in order.
    while (pendingPuts.length > 0) {
      const next = pendingPuts.shift()!
      act(() => next())
      await flush(3)
    }

    expect(serverEntries.find(e => e.modelDbId === 101)?.enabled).toBe(true)
    expect(serverEntries.find(e => e.modelDbId === 102)?.enabled).toBe(false)
  })

  it('rolls back the switch state if PUT /api/fallback fails', async () => {
    const serverEntries: FallbackEntry[] = [
      makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1, enabled: false }),
    ]

    apiFetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/profiles/active') return { activeProfileId: 7 }
      if (url === '/api/fallback?profile=7' && (!init || !init.method || init.method === 'GET')) {
        return serverEntries.map(e => ({ ...e }))
      }
      if (url === '/api/fallback?profile=7' && init?.method === 'PUT') {
        throw new Error('server unavailable')
      }
      if (url === '/api/fallback/routing') return { strategy: 'balanced', scores: [] }
      if (url === '/api/fallback/token-usage') return { totalBudget: 0, totalUsed: 0, models: [] }
      if (url === '/api/fallback/rate-limit-usage') return { rows: [] }
      return {}
    })

    await mountPage()
    expect(getSwitches()[0].getAttribute('aria-checked')).toBe('false')

    act(() => { getSwitches()[0].click() })
    await flush()

    expect(getSwitches()[0].getAttribute('aria-checked')).toBe('false')
  })
  it('lands rapid clicks on one switch in click order', async () => {
    let serverEntries: FallbackEntry[] = [
      makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1, enabled: false }),
    ]
    const pendingPuts: Array<() => void> = []
    let concurrent = 0
    let maxConcurrent = 0

    apiFetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/profiles/active') return { activeProfileId: 7 }
      if (url === '/api/fallback?profile=7' && (!init || !init.method || init.method === 'GET')) {
        return serverEntries.map(e => ({ ...e }))
      }
      if (url === '/api/fallback?profile=7' && init?.method === 'PUT') {
        const body = JSON.parse(String(init.body)) as { modelDbId: number; enabled: boolean }[]
        concurrent += 1
        maxConcurrent = Math.max(maxConcurrent, concurrent)
        await new Promise<void>(resolve => pendingPuts.push(() => {
          serverEntries = serverEntries.map(e => (e.modelDbId === body[0].modelDbId ? { ...e, enabled: body[0].enabled } : e))
          concurrent -= 1
          resolve()
        }))
        return { success: true }
      }
      if (url === '/api/fallback/routing') return { strategy: 'balanced', scores: [] }
      if (url === '/api/fallback/token-usage') return { totalBudget: 0, totalUsed: 0, models: [] }
      if (url === '/api/fallback/rate-limit-usage') return { rows: [] }
      return {}
    })

    await mountPage()
    // on, off, on: three writes for the same row, the last one must win.
    for (let i = 0; i < 3; i++) {
      act(() => { getSwitches()[0].click() })
      await flush(2)
    }
    expect(getSwitches()[0].getAttribute('aria-checked')).toBe('true')
    while (pendingPuts.length > 0 || concurrent > 0) {
      const next = pendingPuts.shift()
      if (next) act(() => next())
      await flush(3)
    }
    expect(maxConcurrent).toBe(1)
    expect(serverEntries[0].enabled).toBe(true)
    expect(getSwitches()[0].getAttribute('aria-checked')).toBe('true')
  })

describe('FallbackPage tidy enabled-first button (#317)', () => {
  function findButton(label: string): HTMLButtonElement {
    const found = Array.from(container.querySelectorAll('button')).find(b => b.textContent === label)
    if (!found) throw new Error(`no button labelled ${label}`)
    return found as HTMLButtonElement
  }

  it('asks first, then tidies the pinned chain and clears staged edits', async () => {
    let serverEntries: FallbackEntry[] = [
      makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1, enabled: false }),
      makeEntry({ modelDbId: 102, modelId: 'gemini-2.5-flash', displayName: 'Gemini 2.5 Flash', priority: 2, enabled: true }),
    ]
    const sortCalls: string[] = []
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(true)

    apiFetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/profiles/active') return { activeProfileId: 7 }
      if (url === '/api/fallback?profile=7' && (!init || !init.method || init.method === 'GET')) {
        return serverEntries.map(e => ({ ...e }))
      }
      if (url === '/api/fallback/sort/enabled-first?profile=7' && init?.method === 'POST') {
        sortCalls.push(url)
        serverEntries = [...serverEntries.filter(e => e.enabled), ...serverEntries.filter(e => !e.enabled)]
        return { success: true, preset: 'enabled-first' }
      }
      if (url === '/api/fallback/routing') return { strategy: 'priority', scores: [] }
      if (url === '/api/fallback/token-usage') return { totalBudget: 0, totalUsed: 0, models: [] }
      if (url === '/api/fallback/rate-limit-usage') return { rows: [] }
      return {}
    })

    await mountPage()
    // Stage a reorder edit first: the tidy must discard it.
    await stageReorder(2, 1)
    expect(container.textContent).toContain('Save changes')

    act(() => { findButton('Enabled first').click() })
    await flush()
    // The tidy is async (confirm → POST → invalidate → refetch): wait until
    // the staged bar is actually gone instead of asserting mid-flight.
    await vi.waitFor(() => {
      expect(container.textContent).not.toContain('Save changes')
    })

    expect(confirmSpy).toHaveBeenCalledTimes(1)
    // Pinned to the chain on screen, like save/toggle.
    expect(sortCalls).toEqual(['/api/fallback/sort/enabled-first?profile=7'])
    expect(getSwitchByName('Gemini 3.8 Flash').getAttribute('aria-checked')).toBe('false')
    expect(getSwitchByName('Gemini 2.5 Flash').getAttribute('aria-checked')).toBe('true')
    // The server-side order is tidied (enabled first).
    expect(serverEntries.map(e => e.modelDbId)).toEqual([102, 101])
    confirmSpy.mockRestore()
  })

  it('does nothing when the confirm is dismissed', async () => {
    const serverEntries: FallbackEntry[] = [
      makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1, enabled: false }),
      makeEntry({ modelDbId: 102, modelId: 'gemini-2.5-flash', displayName: 'Gemini 2.5 Flash', priority: 2, enabled: true }),
    ]
    const sortCalls: string[] = []
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(false)

    apiFetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/profiles/active') return { activeProfileId: 7 }
      if (url === '/api/fallback?profile=7' && (!init || !init.method || init.method === 'GET')) {
        return serverEntries.map(e => ({ ...e }))
      }
      if (url.startsWith('/api/fallback/sort/') && init?.method === 'POST') {
        sortCalls.push(url)
        return { success: true, preset: 'enabled-first' }
      }
      if (url === '/api/fallback/routing') return { strategy: 'priority', scores: [] }
      if (url === '/api/fallback/token-usage') return { totalBudget: 0, totalUsed: 0, models: [] }
      if (url === '/api/fallback/rate-limit-usage') return { rows: [] }
      return {}
    })

    await mountPage()
    await stageReorder(2, 1)
    expect(container.textContent).toContain('Save changes')

    act(() => { findButton('Enabled first').click() })
    await flush()

    expect(confirmSpy).toHaveBeenCalledTimes(1)
    expect(sortCalls).toEqual([])
    // The staged reorder edit is still pending.
    expect(container.textContent).toContain('Save changes')
    confirmSpy.mockRestore()
  })

  it('posts without ?profile= when no profile is active (global mode)', async () => {
    let serverEntries: FallbackEntry[] = [
      makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1, enabled: false }),
      makeEntry({ modelDbId: 102, modelId: 'gemini-2.5-flash', displayName: 'Gemini 2.5 Flash', priority: 2, enabled: true }),
    ]
    const sortCalls: string[] = []
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(true)

    apiFetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/profiles/active') return { activeProfileId: null }
      if (url === '/api/fallback' && (!init || !init.method || init.method === 'GET')) {
        return serverEntries.map(e => ({ ...e }))
      }
      if (url === '/api/fallback/sort/enabled-first' && init?.method === 'POST') {
        sortCalls.push(url)
        serverEntries = [...serverEntries.filter(e => e.enabled), ...serverEntries.filter(e => !e.enabled)]
        return { success: true, preset: 'enabled-first' }
      }
      if (url === '/api/fallback/routing') return { strategy: 'balanced', scores: [] }
      if (url === '/api/fallback/token-usage') return { totalBudget: 0, totalUsed: 0, models: [] }
      if (url === '/api/fallback/rate-limit-usage') return { rows: [] }
      return {}
    })

    await mountPage()
    act(() => { findButton('Enabled first').click() })
    await flush()
    await vi.waitFor(() => {
      expect(sortCalls).toEqual(['/api/fallback/sort/enabled-first'])
    })
    expect(serverEntries.map(e => e.modelDbId)).toEqual([102, 101])
    confirmSpy.mockRestore()
  })

  it('disables the button while the tidy is pending', async () => {
    const serverEntries: FallbackEntry[] = [
      makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1, enabled: false }),
      makeEntry({ modelDbId: 102, modelId: 'gemini-2.5-flash', displayName: 'Gemini 2.5 Flash', priority: 2, enabled: true }),
    ]
    let resolveSort: (() => void) | null = null
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(true)

    apiFetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/profiles/active') return { activeProfileId: 7 }
      if (url === '/api/fallback?profile=7' && (!init || !init.method || init.method === 'GET')) {
        return serverEntries.map(e => ({ ...e }))
      }
      if (url === '/api/fallback/sort/enabled-first?profile=7' && init?.method === 'POST') {
        await new Promise<void>(resolve => { resolveSort = resolve })
        return { success: true, preset: 'enabled-first' }
      }
      if (url === '/api/fallback/routing') return { strategy: 'balanced', scores: [] }
      if (url === '/api/fallback/token-usage') return { totalBudget: 0, totalUsed: 0, models: [] }
      if (url === '/api/fallback/rate-limit-usage') return { rows: [] }
      return {}
    })

    await mountPage()
    expect(findButton('Enabled first').disabled).toBe(false)

    act(() => { findButton('Enabled first').click() })
    await flush(2)
    expect(findButton('Enabled first').disabled).toBe(true)

    act(() => { resolveSort!() })
    await flush()
    expect(findButton('Enabled first').disabled).toBe(false)
    confirmSpy.mockRestore()
  })
})

  it('keeps an unsaved reorder staged instead of committing it with a switch', async () => {
    const serverEntries: FallbackEntry[] = [
      makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1, enabled: true }),
      makeEntry({ modelDbId: 102, modelId: 'gemini-2.5-flash', displayName: 'Gemini 2.5 Flash', priority: 2, enabled: true }),
      makeEntry({ modelDbId: 103, modelId: 'gemma-4', displayName: 'Gemma 4', priority: 3, enabled: true }),
    ]
    const putPayloads: Array<{ modelDbId: number; priority: number; enabled: boolean }[]> = []

    apiFetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/profiles/active') return { activeProfileId: 7 }
      if (url === '/api/fallback?profile=7' && (!init || !init.method || init.method === 'GET')) {
        return serverEntries.map(e => ({ ...e }))
      }
      if (url.startsWith('/api/fallback') && init?.method === 'PUT') {
        const body = JSON.parse(String(init.body)) as { modelDbId: number; priority: number; enabled: boolean }[]
        putPayloads.push(body)
        for (const item of body) {
          const row = serverEntries.find(e => e.modelDbId === item.modelDbId)
          if (row) row.enabled = item.enabled
        }
        return { success: true }
      }
      if (url === '/api/fallback/routing') return { strategy: 'priority', scores: [] }
      if (url === '/api/fallback/token-usage') return { totalBudget: 0, totalUsed: 0, models: [] }
      if (url === '/api/fallback/rate-limit-usage') return { rows: [] }
      return {}
    })

    await mountPage()
    // Stage a reorder (Gemma 4 to rank 1): no write yet, Save bar shows.
    await stageReorder(3, 1)
    expect(putPayloads).toHaveLength(0)
    expect(container.textContent).toContain('Save changes')

    // Turning one model off saves that one row only, at its SAVED priority —
    // the staged reorder must not ride along.
    act(() => { getSwitchByName('Gemini 3.8 Flash').click() })
    await flush()
    expect(putPayloads).toEqual([[{ modelDbId: 101, priority: 1, enabled: false }]])
    expect(serverEntries.map(e => e.enabled)).toEqual([false, true, true])
    // The reorder is still staged, with the click applied to it: the Save
    // bar is up and Gemma 4 still sits at the staged rank 1.
    expect(container.textContent).toContain('Save changes')
    expect(container.querySelector('tbody tr')?.textContent).toContain('Gemma 4')
    expect(getSwitchByName('Gemini 3.8 Flash').getAttribute('aria-checked')).toBe('false')

    // Discarding drops the staged reorder but not the saved click. The bar
    // unmounts after its 300ms exit animation, so poll for it.
    const discard = Array.from(container.querySelectorAll('button')).find(b => b.textContent === 'Discard')!
    act(() => { discard.click() })
    await vi.waitFor(() => {
      expect(container.textContent).not.toContain('Save changes')
    })
    expect(getSwitchByName('Gemini 3.8 Flash').getAttribute('aria-checked')).toBe('false')
    expect(getSwitchByName('Gemini 2.5 Flash').getAttribute('aria-checked')).toBe('true')
    expect(getSwitchByName('Gemma 4').getAttribute('aria-checked')).toBe('true')
  })
})
