import { useEffect, useState } from 'react'

/** True when the resolved theme is dark ([data-theme] override or OS scheme). */
export function useIsDark(): boolean {
  const compute = () => {
    const override = document.documentElement.dataset.theme
    if (override) return override === 'dark'
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false
  }
  const [dark, setDark] = useState(compute)
  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-color-scheme: dark)')
    const onChange = () => setDark(compute())
    mq?.addEventListener?.('change', onChange)
    const observer = new MutationObserver(onChange)
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    })
    return () => {
      mq?.removeEventListener?.('change', onChange)
      observer.disconnect()
    }
  }, [])
  return dark
}
