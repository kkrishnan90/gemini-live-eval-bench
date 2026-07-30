import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import type { DeltasResponse } from '../api/types'
import { DeltaHeatmap, deltaGrid } from './DeltaHeatmap'

const deltas: DeltasResponse = {
  run_id: 'run-1',
  alpha: 0.05,
  n_permutations: 10_000,
  seed: 0,
  cells: {
    'baseline-v1:eva_a:noise-cafe': {
      mean_delta: -0.25,
      p_raw: 0.001,
      p_adjusted: 0.004,
      significant: true,
      n_pairs: 30,
    },
    'baseline-v1:eva_a:accent-fr': {
      mean_delta: -0.05,
      p_raw: 0.2,
      p_adjusted: 0.6,
      significant: false,
      n_pairs: 30,
    },
    'baseline-v1:eva_x:noise-cafe': {
      mean_delta: -0.4,
      p_raw: 0.0001,
      p_adjusted: 0.0008,
      significant: true,
      n_pairs: 30,
    },
    'abstracted-v2:eva_a:noise-cafe': {
      mean_delta: 0.02,
      p_raw: 0.7,
      p_adjusted: 1.0,
      significant: false,
      n_pairs: 30,
    },
  },
}

describe('deltaGrid — cell key parsing (`config:dim:condition`)', () => {
  it('extracts sorted axes from the wire keys', () => {
    const grid = deltaGrid(deltas)
    expect(grid.configs).toEqual(['abstracted-v2', 'baseline-v1'])
    expect(grid.dims).toEqual(['eva_a', 'eva_x'])
    expect(grid.conditions).toEqual(['accent-fr', 'noise-cafe'])
  })
})

describe('<DeltaHeatmap /> — Holm significance marks', () => {
  it('stars exactly the Holm-significant cells for the selected dimension', () => {
    render(<DeltaHeatmap deltas={deltas} dim="eva_a" dark={false} />)
    // significant −25% cell carries the asterisk…
    expect(screen.getByText('-25.0% *')).toBeInTheDocument()
    // …the non-significant cells do not
    expect(screen.getByText('-5.0%')).toBeInTheDocument()
    expect(screen.getByText('2.0%')).toBeInTheDocument()
    expect(screen.queryByText('-5.0% *')).not.toBeInTheDocument()
    // eva_x cells are not shown in the eva_a grid
    expect(screen.queryByText('-40.0% *')).not.toBeInTheDocument()
  })

  it('states significance in the tooltip, never color alone', () => {
    render(<DeltaHeatmap deltas={deltas} dim="eva_a" dark={false} />)
    const significant = screen.getByText('-25.0% *')
    expect(significant).toHaveAttribute('title', expect.stringContaining('Holm-adjusted p=0.0040'))
    expect(significant).toHaveAttribute('title', expect.stringContaining('→ significant'))
    const noise = screen.getByText('-5.0%')
    expect(noise).toHaveAttribute('title', expect.stringContaining('not significant'))
  })

  it('renders a dash for missing config × condition cells', () => {
    render(<DeltaHeatmap deltas={deltas} dim="eva_a" dark={false} />)
    // abstracted-v2 has no accent-fr cell in eva_a
    expect(screen.getAllByText('—').length).toBeGreaterThan(0)
  })
})
