// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { I18nProvider } from '@/i18n'
import { ThemeProvider } from '@/theme'
import { SettingsDialog } from './settings-dialog'

let root: Root
let container: HTMLDivElement

beforeAll(() => {
  ;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true
})

beforeEach(() => {
  window.matchMedia = window.matchMedia ?? (() => ({ matches: false, addEventListener: () => {}, removeEventListener: () => {} })) as unknown as typeof window.matchMedia
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root.unmount())
  vi.unstubAllGlobals()
  container.remove()
  document.body.innerHTML = ''
})

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
}

async function waitFor(assertion: () => void, timeoutMs = 2000) {
  const deadline = Date.now() + timeoutMs
  let lastErr: unknown
  while (Date.now() < deadline) {
    await act(async () => { await new Promise(r => setTimeout(r, 10)) })
    try {
      assertion()
      return
    } catch (err) {
      lastErr = err
    }
  }
  throw lastErr
}

describe('SettingsDialog — min context window floor (Phase 8)', () => {
  it('loads the saved floor, updates via PUT /api/settings/min-context-window, and rolls back on failure', async () => {
    let savedValue = 'off'
    let failNextPut = false
    const putCalls: unknown[] = []

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/api/settings/min-context-window')) {
        if (init?.method === 'PUT') {
          const parsed = JSON.parse(String(init.body))
          putCalls.push(parsed)
          if (failNextPut) {
            failNextPut = false
            return json({ error: { message: 'boom' } }, 500)
          }
          savedValue = parsed.value
          return json({ value: savedValue, presets: { '32k': 32768, '128k': 131072, '512k': 524288, '1m': 1048576 } })
        }
        return json({ value: savedValue, presets: { '32k': 32768, '128k': 131072, '512k': 524288, '1m': 1048576 } })
      }
      return json({}, 200)
    }))

    act(() => root.render(
      <ThemeProvider>
        <I18nProvider initialLocale="en">
          <SettingsDialog open onOpenChange={() => {}} />
        </I18nProvider>
      </ThemeProvider>,
    ))

    const group = () => document.querySelector('[role="radiogroup"][aria-label="Minimum context window"]')!
    const radio = (label: string) =>
      [...group().querySelectorAll<HTMLButtonElement>('[role="radio"]')]
        .find(btn => btn.textContent?.trim() === label)!

    await waitFor(() => {
      expect(group()).not.toBeNull()
      expect(radio('Off').getAttribute('aria-checked')).toBe('true')
    })

    await act(async () => { radio('128k').click() })
    await waitFor(() => {
      expect(putCalls).toEqual([{ value: '128k' }])
      expect(radio('128k').getAttribute('aria-checked')).toBe('true')
    })

    // Rollback on PUT error
    failNextPut = true
    await act(async () => { radio('Off').click() })
    await waitFor(() => {
      expect(putCalls).toHaveLength(2)
      expect(radio('128k').getAttribute('aria-checked')).toBe('true')
    })
  })
})
