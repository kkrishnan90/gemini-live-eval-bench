import { describe, expect, it } from 'vitest'
import { freshRunId } from './RunDesigner'

describe('freshRunId', () => {
  it('embeds date+time and stays unique across calls', () => {
    const a = freshRunId()
    const b = freshRunId()
    expect(a).toMatch(/^run-\d{4}-\d{2}-\d{2}-\d{6}-[a-z0-9]{1,3}$/)
    expect(b).toMatch(/^run-\d{4}-\d{2}-\d{2}-\d{6}-[a-z0-9]{1,3}$/)
    expect(a).not.toBe(b)
  })
})
