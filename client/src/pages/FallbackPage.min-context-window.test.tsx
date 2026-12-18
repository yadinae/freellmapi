// @vitest-environment jsdom
//
// Min-context-window floor control on the routing strategy page (Phase 8
// fixup): the global routing-pool gate moved here from the settings dialog,
// rendered inside the "More options" disclosure next to the reliability
// floor. The catalog toolbar's context buckets below only filter this page's
// rows; this control decides which models may serve a request at all.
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

// Stub secondary sections so the test focuses on the floor control.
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
    enabled: true,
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
  // The "More options" disclosure remembers its state per browser; reset it
  // so every test starts collapsed, independent of earlier tests' clicks.
  globalThis.localStorage.removeItem('freellmapi.routingMoreOptions.collapsed')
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
    expect(container.querySelector('[aria-label="Routing strategy"]') ?? container.textContent).toBeTruthy()
  })
  await flush()
  return client
}

// The control lives behind the "More options" disclosure, which starts
// collapsed; expand it first. Returns the floor <select>.
function expandOptionsAndGetSelect(): HTMLSelectElement {
  const toggle = container.querySelector('button[aria-expanded]') as HTMLButtonElement
  expect(toggle).not.toBeNull()
  expect(toggle.getAttribute('aria-expanded')).toBe('false')
  act(() => { toggle.click() })
  const select = container.querySelector('select[aria-label="Minimum context window (routing pool)"]') as HTMLSelectElement
  expect(select).not.toBeNull()
  return select
}

function setSelectValue(select: HTMLSelectElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value')!.set!
  act(() => {
    setter.call(select, value)
    select.dispatchEvent(new Event('change', { bubbles: true }))
  })
}

// `floorGet` overrides the GET /api/settings/min-context-window response
// (or throws): the degradation tests use it to simulate a down server and a
// malformed payload.
function mockApi(server: { entries: FallbackEntry[]; floor: string; failNextPut: boolean; putCalls: unknown[] }, floorGet?: () => unknown) {
  apiFetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
    if (url === '/api/profiles/active') return { activeProfileId: 7 }
    if (url === '/api/fallback?profile=7' && (!init || !init.method || init.method === 'GET')) {
      return server.entries.map(e => ({ ...e }))
    }
    if (url === '/api/fallback/routing') return { strategy: 'balanced', scores: [] }
    if (url === '/api/fallback/token-usage') return { totalBudget: 0, totalUsed: 0, models: [] }
    if (url === '/api/fallback/rate-limit-usage') return { rows: [] }
    if (url === '/api/settings/min-context-window') {
      if (init?.method === 'PUT') {
        const parsed = JSON.parse(String(init.body))
        server.putCalls.push(parsed)
        if (server.failNextPut) {
          server.failNextPut = false
          throw new Error('server unavailable')
        }
        server.floor = parsed.value
        return { value: server.floor, presets: {} }
      }
      return floorGet ? floorGet() : { value: server.floor, presets: {} }
    }
    return {}
  })
}

describe('FallbackPage min-context-window floor control (Phase 8 fixup)', () => {
  it('is hidden until "More options" opens, then shows the saved floor and all six values', async () => {
    mockApi({
      entries: [makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1 })],
      floor: '128k',
      failNextPut: false,
      putCalls: [],
    })

    await mountPage()
    // Collapsed by default: the control is not in the DOM yet.
    expect(container.querySelector('select[aria-label="Minimum context window (routing pool)"]')).toBeNull()

    const select = expandOptionsAndGetSelect()
    await flush()
    expect(select.value).toBe('128k')
    // P2-1 (review round 2): the visible label itself says "(routing pool)",
    // so the global gate never reads as the toolbar's view-only filter.
    expect(select.closest('label')?.textContent).toContain('Minimum context window (routing pool)')
    expect(Array.from(select.options).map(o => o.value)).toEqual(['off', '32k', '128k', '200k', '512k', '1m'])
  })

  it('sends PUT /api/settings/min-context-window when changed, including the new 200k preset', async () => {
    const server = {
      entries: [makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1 })],
      floor: 'off',
      failNextPut: false,
      putCalls: [] as unknown[],
    }
    mockApi(server)

    await mountPage()
    const select = expandOptionsAndGetSelect()
    await flush()
    expect(select.value).toBe('off')

    setSelectValue(select, '200k')
    await flush()

    expect(server.putCalls).toEqual([{ value: '200k' }])
    expect(server.floor).toBe('200k')
    expect((container.querySelector('select[aria-label="Minimum context window (routing pool)"]') as HTMLSelectElement).value).toBe('200k')
  })

  it('rolls back to the previous floor if the PUT fails', async () => {
    const server = {
      entries: [makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1 })],
      floor: '128k',
      failNextPut: true,
      putCalls: [] as unknown[],
    }
    mockApi(server)

    await mountPage()
    const select = expandOptionsAndGetSelect()
    await flush()
    expect(select.value).toBe('128k')

    setSelectValue(select, '200k')
    await flush()

    expect(server.putCalls).toEqual([{ value: '200k' }])
    expect(server.floor).toBe('128k')
    expect((container.querySelector('select[aria-label="Minimum context window (routing pool)"]') as HTMLSelectElement).value).toBe('128k')
  })

  // P2-2 (review round 2): a failing or malformed GET must degrade to 'off'
  // without taking the page down. The strategy card and the rest of the
  // page keep rendering; the control simply shows the disabled floor.
  it('shows off and keeps the page intact when the floor GET throws', async () => {
    mockApi(
      {
        entries: [makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1 })],
        floor: '128k',
        failNextPut: false,
        putCalls: [],
      },
      () => { throw new Error('server unavailable') },
    )

    await mountPage()
    const select = expandOptionsAndGetSelect()
    await flush()
    expect(select.value).toBe('off')
    // The page did not crash: strategy pills and the toggle are still there.
    expect(container.querySelector('button[aria-expanded]')).not.toBeNull()
    expect(container.textContent).toContain('Gemini 3.8 Flash')
  })

  it("shows off and keeps the page intact when the floor GET returns a malformed payload", async () => {
    mockApi(
      {
        entries: [makeEntry({ modelDbId: 101, modelId: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', priority: 1 })],
        floor: '128k',
        failNextPut: false,
        putCalls: [],
      },
      () => ({ value: 123 }),
    )

    await mountPage()
    const select = expandOptionsAndGetSelect()
    await flush()
    expect(select.value).toBe('off')
    expect(container.querySelector('button[aria-expanded]')).not.toBeNull()
    expect(container.textContent).toContain('Gemini 3.8 Flash')
  })
})
