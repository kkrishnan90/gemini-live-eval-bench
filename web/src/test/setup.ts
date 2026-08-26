import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach } from 'vitest'

afterEach(() => cleanup())

// jsdom polyfills — only applied in browser-like environments (jsdom).
// The node environment (// @vitest-environment node tests) has no window.
if (typeof window !== 'undefined') {
  // Node ≥22 exposes its own experimental localStorage/sessionStorage globals
  // which shadow jsdom's Storage in vitest's jsdom environment: Node's
  // localStorage throws "getItem is not a function" without
  // --localstorage-file, and Node's sessionStorage is process-wide, leaking
  // dismissal state ACROSS tests. Replace both with a per-run in-memory
  // Storage, cleared between tests.
  const memoryStorage = (): Storage => {
    let store = new Map<string, string>()
    return {
      get length() {
        return store.size
      },
      clear: () => {
        store = new Map()
      },
      getItem: (k: string) => store.get(k) ?? null,
      key: (i: number) => [...store.keys()][i] ?? null,
      removeItem: (k: string) => {
        store.delete(k)
      },
      setItem: (k: string, v: string) => {
        store.set(k, String(v))
      },
    }
  }
  const testLocalStorage = memoryStorage()
  const testSessionStorage = memoryStorage()
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: testLocalStorage,
  })
  Object.defineProperty(globalThis, 'sessionStorage', {
    configurable: true,
    value: testSessionStorage,
  })
  afterEach(() => {
    testLocalStorage.clear()
    testSessionStorage.clear()
  })
  if (!window.matchMedia) {
    window.matchMedia = ((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: () => {},
      removeListener: () => {},
      addEventListener: () => {},
      removeEventListener: () => {},
      dispatchEvent: () => false,
    })) as unknown as typeof window.matchMedia
  }

  // Node's fetch rejects relative URLs; the app fetches '/api/...'. Resolve
  // against the jsdom location so MSW handlers with relative paths match.
  const realFetch = globalThis.fetch.bind(globalThis)
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
    if (typeof input === 'string' && input.startsWith('/')) {
      return realFetch(new URL(input, window.location.href).toString(), init)
    }
    return realFetch(input as RequestInfo, init)
  }) as typeof fetch
}

if (!('ResizeObserver' in globalThis)) {
  class RO {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  ;(globalThis as Record<string, unknown>).ResizeObserver = RO
}
