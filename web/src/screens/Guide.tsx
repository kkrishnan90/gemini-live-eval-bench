import { useEffect, useMemo, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import {
  GLOSSARY,
  GLOSSARY_TERM_COUNT,
  WALKTHROUGH,
  type GlossaryGroup,
  type GlossaryTerm,
} from './guideContent'

function termMatches(term: GlossaryTerm, query: string): boolean {
  return `${term.term} ${term.def} ${term.why}`.toLowerCase().includes(query)
}

/** Groups with only the terms matching the filter; empty groups drop out. */
export function filterGlossary(groups: GlossaryGroup[], rawQuery: string): GlossaryGroup[] {
  const query = rawQuery.trim().toLowerCase()
  if (!query) return groups
  return groups
    .map((g) => ({ ...g, terms: g.terms.filter((t) => termMatches(t, query)) }))
    .filter((g) => g.terms.length > 0)
}

function StepCard({ step }: { step: (typeof WALKTHROUGH)[number] }) {
  return (
    <article className="card guide-step" id={`step-${step.n}`}>
      <div className="guide-step-n" aria-hidden="true">
        {step.n}
      </div>
      <div>
        <h3 className="guide-step-title">{step.title}</h3>
        <p className="small guide-step-where">
          Where: <Link to={step.route}>{step.routeLabel}</Link>
        </p>
        <p className="guide-facet">
          <span className="facet-label">What you do</span>
          {step.doThis}
        </p>
        <p className="guide-facet">
          <span className="facet-label">Behind the scenes</span>
          {step.behind}
        </p>
        <p className="guide-facet" style={{ marginBottom: 0 }}>
          <span className="facet-label">Before you move on</span>
          {step.check}
        </p>
      </div>
    </article>
  )
}

function TermEntry({ term }: { term: GlossaryTerm }) {
  return (
    <div className="term" id={term.id}>
      <dt>
        {term.term}
        <a className="term-anchor mono" href={`#${term.id}`} aria-label={`Link to ${term.term}`}>
          #
        </a>
      </dt>
      <dd>
        {term.def}
        <span className="term-why">
          <strong>Why it matters:</strong> {term.why}
        </span>
      </dd>
    </div>
  )
}

export function Guide() {
  const [query, setQuery] = useState('')
  const location = useLocation()

  // Deep links (/guide#pass-at-1): scroll once the section is in the DOM.
  useEffect(() => {
    if (!location.hash) return
    document.getElementById(location.hash.slice(1))?.scrollIntoView?.({ block: 'start' })
  }, [location.hash])

  const visible = useMemo(() => filterGlossary(GLOSSARY, query), [query])
  const shown = visible.reduce((n, g) => n + g.terms.length, 0)

  return (
    <div className="stack">
      <header>
        <p className="eyebrow">Read me first</p>
        <h1 className="page-title">Guide</h1>
        <p className="page-lede">
          This bench phones your voice agent with a simulated caller under realistic audio
          conditions, then scores every call. Part 1 walks the flow end to end; Part 2 explains
          every term the app uses, in plain language. No machine-learning background required.
        </p>
      </header>

      <div className="guide-layout">
        <div className="stack">
          <section id="walkthrough" className="guide-section" aria-labelledby="walkthrough-title">
            <h2 className="eyebrow" id="walkthrough-title">
              Part 1 · How to run an evaluation, step by step
            </h2>
            <div className="stack">
              {WALKTHROUGH.map((step) => (
                <StepCard key={step.n} step={step} />
              ))}
            </div>
          </section>

          <section id="glossary" className="guide-section" aria-labelledby="glossary-title">
            <h2 className="eyebrow" id="glossary-title">
              Part 2 · Glossary — every term explained
            </h2>
            <div className="stack">
              <div className="card">
                <label className="field" style={{ marginBottom: 4 }}>
                  <span>Filter terms</span>
                  <input
                    type="text"
                    value={query}
                    placeholder="e.g. pass@k, barge-in, judge…"
                    onChange={(e) => setQuery(e.target.value)}
                  />
                </label>
                <p className="small muted" style={{ margin: 0 }} role="status">
                  {shown} of {GLOSSARY_TERM_COUNT} terms shown
                </p>
              </div>

              {visible.map((group) => (
                <section key={group.id} id={group.id} className="card guide-section">
                  <p className="eyebrow">{group.title}</p>
                  <dl className="term-list">
                    {group.terms.map((term) => (
                      <TermEntry key={term.id} term={term} />
                    ))}
                  </dl>
                </section>
              ))}

              {shown === 0 && (
                <div className="card">
                  No terms match “{query.trim()}”. Try a shorter word — the filter searches term
                  names and their explanations.
                </div>
              )}
            </div>
          </section>
        </div>

        <aside className="guide-toc card" aria-label="On this page">
          <p className="eyebrow">On this page</p>
          <a href="#walkthrough">Part 1 · Walkthrough</a>
          {WALKTHROUGH.map((step) => (
            <a key={step.n} className="sub" href={`#step-${step.n}`}>
              {step.n} · {step.title}
            </a>
          ))}
          <a href="#glossary">Part 2 · Glossary</a>
          {GLOSSARY.map((group) => (
            <a key={group.id} className="sub" href={`#${group.id}`}>
              {group.title}
            </a>
          ))}
        </aside>
      </div>
    </div>
  )
}
