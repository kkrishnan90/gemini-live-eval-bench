import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { setupServer } from 'msw/node'
import { MemoryRouter } from 'react-router-dom'
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest'
import { AppShell } from '../shell/AppShell'
import { Guide, filterGlossary } from './Guide'
import { GLOSSARY, GLOSSARY_TERM_COUNT, WALKTHROUGH } from './guideContent'

// AppShell polls /health and lists runs; stub both so the nav renders quietly.
const server = setupServer(
  http.get('/api/health', () => HttpResponse.json({ status: 'ok' })),
  http.get('/api/runs', () => HttpResponse.json([])),
)

beforeAll(() => server.listen({ onUnhandledRequest: 'bypass' }))
afterEach(() => server.resetHandlers())
afterAll(() => server.close())

function renderGuide() {
  return render(
    <MemoryRouter initialEntries={['/guide']}>
      <Guide />
    </MemoryRouter>,
  )
}

describe('<Guide /> — both parts render', () => {
  it('shows the walkthrough part with all steps and route links', () => {
    renderGuide()
    expect(screen.getByText('Part 1 · How to run an evaluation, step by step')).toBeInTheDocument()
    // all seven steps, in order, as headings
    const stepHeadings = screen.getAllByRole('heading', { level: 3 })
    expect(stepHeadings.map((h) => h.textContent)).toEqual(WALKTHROUGH.map((s) => s.title))
    // each step links to a screen (the wizard link points at /onboarding)
    const wizardLinks = screen.getAllByRole('link', { name: 'Onboarding wizard' })
    expect(wizardLinks[0]).toHaveAttribute('href', '/onboarding')
  })

  it('shows the glossary part with every group and term', () => {
    renderGuide()
    expect(screen.getByText('Part 2 · Glossary — every term explained')).toBeInTheDocument()
    for (const group of GLOSSARY) {
      expect(document.getElementById(group.id)).not.toBeNull()
    }
    expect(
      screen.getByText(`${GLOSSARY_TERM_COUNT} of ${GLOSSARY_TERM_COUNT} terms shown`),
    ).toBeInTheDocument()
  })

  it('mirrors the reliability-gap copy users see on the results screen', () => {
    renderGuide()
    expect(screen.getByText(/deployment-readiness number/)).toBeInTheDocument()
    expect(screen.getByText(/it does, every time/)).toBeInTheDocument()
  })
})

describe('<Guide /> — anchors', () => {
  it('exposes stable anchor ids for deep links like /guide#pass-at-1', () => {
    renderGuide()
    for (const id of [
      'walkthrough',
      'glossary',
      'pass-at-1',
      'pass-hat-k',
      'reliability-gap',
      'validation-gate',
      'barge-in',
      'judge',
      'step-1',
      'step-7',
    ]) {
      expect(document.getElementById(id), `missing anchor #${id}`).not.toBeNull()
    }
  })

  it('has a unique anchor id per glossary term, all present in the DOM', () => {
    renderGuide()
    const ids = GLOSSARY.flatMap((g) => g.terms.map((t) => t.id))
    expect(new Set(ids).size).toBe(ids.length)
    for (const id of ids) {
      expect(document.getElementById(id), `missing anchor #${id}`).not.toBeNull()
    }
  })

  it('renders a sticky mini-TOC linking both parts', () => {
    renderGuide()
    const toc = screen.getByRole('complementary', { name: 'On this page' })
    expect(toc).toHaveTextContent('Part 1 · Walkthrough')
    expect(toc).toHaveTextContent('Part 2 · Glossary')
  })
})

describe('<Guide /> — glossary search filter', () => {
  it('narrows the glossary to matching terms and hides empty groups', async () => {
    const user = userEvent.setup()
    renderGuide()
    await user.type(screen.getByRole('textbox', { name: 'Filter terms' }), 'bootstrap')
    expect(screen.getByText(`1 of ${GLOSSARY_TERM_COUNT} terms shown`)).toBeInTheDocument()
    expect(document.getElementById('confidence-interval')).not.toBeNull()
    // unrelated terms and now-empty groups disappear
    expect(document.getElementById('input-contract')).toBeNull()
    expect(document.getElementById('six-metrics')).toBeNull()
    // the walkthrough is untouched by the glossary filter
    expect(screen.getAllByRole('heading', { level: 3 })).toHaveLength(WALKTHROUGH.length)
  })

  it('matches against definitions, not just term names', async () => {
    const user = userEvent.setup()
    renderGuide()
    await user.type(screen.getByRole('textbox', { name: 'Filter terms' }), 'interrupts')
    // "Barge-in" defines itself with "interrupts" in the definition body
    expect(document.getElementById('barge-in')).not.toBeNull()
    expect(document.getElementById('tts')).toBeNull()
  })

  it('shows an empty state when nothing matches, and clears back to all terms', async () => {
    const user = userEvent.setup()
    renderGuide()
    const input = screen.getByRole('textbox', { name: 'Filter terms' })
    await user.type(input, 'zzzznope')
    expect(screen.getByText(`0 of ${GLOSSARY_TERM_COUNT} terms shown`)).toBeInTheDocument()
    expect(screen.getByText(/No terms match/)).toBeInTheDocument()
    await user.clear(input)
    expect(
      screen.getByText(`${GLOSSARY_TERM_COUNT} of ${GLOSSARY_TERM_COUNT} terms shown`),
    ).toBeInTheDocument()
  })
})

describe('guide content — interruption marker kinds and new noise conditions', () => {
  const terms = GLOSSARY.flatMap((g) => g.terms)

  it('Barge-in explains the red marker, the early variant, and points at model yield', () => {
    const barge = terms.find((t) => t.id === 'barge-in')
    expect(barge?.def).toMatch(/red triangle/)
    expect(barge?.def).toMatch(/early variant/)
    expect(barge?.def).toMatch(/model yield/)
  })

  it('has a Model yield term explaining server interruption notices in plain language', () => {
    const my = terms.find((t) => t.id === 'model-yield')
    expect(my?.term).toBe('Model yield (interruption notice)')
    expect(my?.def).toMatch(/cancelled and never played/)
    expect(my?.def).toMatch(/hollow amber/)
    expect(my?.def).toMatch(/even without a barge-in condition/)
    expect(my?.def).toMatch(/background noise makes the model think the caller started talking/)
  })

  it('VAD links noise-triggered firing to the amber model-yield marker', () => {
    const vad = terms.find((t) => t.id === 'vad')
    expect(vad?.def).toMatch(/model yields/)
  })

  it('Perturbation lists all noise conditions including the new ones', () => {
    const pert = terms.find((t) => t.id === 'perturbation')
    for (const noise of [
      'café',
      'Indian street traffic with honking',
      'crowded-place chatter',
      'street',
      'office',
    ]) {
      expect(pert?.def, `perturbation def missing "${noise}"`).toContain(noise)
    }
  })
})

describe('filterGlossary', () => {
  it('is case-insensitive and trims whitespace', () => {
    expect(
      filterGlossary(GLOSSARY, '  PASS@K ').flatMap((g) => g.terms.map((t) => t.id)),
    ).toContain('pass-at-k')
  })

  it('returns all groups untouched for an empty query', () => {
    expect(filterGlossary(GLOSSARY, '')).toBe(GLOSSARY)
  })
})

describe('<AppShell /> — Guide nav entry', () => {
  it('adds a Guide link to /guide as the last primary nav link', async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/runs']}>
          <AppShell>
            <div />
          </AppShell>
        </MemoryRouter>
      </QueryClientProvider>,
    )
    const nav = screen.getByRole('navigation', { name: 'Primary' })
    const links = Array.from(nav.querySelectorAll('a.nav-link'))
    const last = links.at(-1)
    expect(last).toHaveTextContent('Guide')
    expect(last).toHaveAttribute('href', '/guide')
  })
})
