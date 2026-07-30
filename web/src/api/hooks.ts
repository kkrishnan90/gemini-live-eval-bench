import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiGet, apiSend } from './client'
import type {
  ArtifactLinksResponse,
  AgentConfig,
  AgentConfigEnvelope,
  DeltasResponse,
  HealthResponse,
  ResultsResponse,
  ReviewRequest,
  Run,
  RunCreatedResponse,
  RunDetail,
  RunSummary,
  ScenarioEnvelope,
  TrialDetail,
} from './types'

export function useHealth() {
  return useQuery<HealthResponse>({
    queryKey: ['health'],
    queryFn: () => apiGet('/health'),
    refetchInterval: 15_000,
    retry: false,
  })
}

export function useRuns() {
  return useQuery<RunSummary[]>({ queryKey: ['runs'], queryFn: () => apiGet('/runs') })
}

export function useRun(runId: string | undefined) {
  return useQuery<RunDetail>({
    queryKey: ['runs', runId],
    queryFn: () => apiGet(`/runs/${runId}`),
    enabled: !!runId,
  })
}

export function useResults(runId: string | undefined) {
  return useQuery<ResultsResponse>({
    queryKey: ['results', runId],
    queryFn: () => apiGet(`/runs/${runId}/results`),
    enabled: !!runId,
  })
}

export function useDeltas(runId: string | undefined) {
  return useQuery<DeltasResponse>({
    queryKey: ['deltas', runId],
    queryFn: () => apiGet(`/runs/${runId}/results/deltas`),
    enabled: !!runId,
  })
}

export function useScenarios(status?: string) {
  return useQuery<ScenarioEnvelope[]>({
    queryKey: ['scenarios', status ?? 'all'],
    queryFn: () => apiGet(`/scenarios${status ? `?status=${status}` : ''}`),
  })
}

export function useAgentConfigs() {
  return useQuery<AgentConfigEnvelope[]>({
    queryKey: ['agent-configs'],
    queryFn: () => apiGet('/agent-configs'),
  })
}

export function useReviewScenario() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ scenarioId, body }: { scenarioId: string; body: ReviewRequest }) =>
      apiSend<ScenarioEnvelope>(`/scenarios/${scenarioId}/review`, 'POST', body),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['scenarios'] }),
  })
}

export function useCreateRun() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({
      run,
      launch,
      agentConfigs = [],
    }: {
      run: Run
      launch: boolean
      agentConfigs?: AgentConfig[]
    }) =>
      apiSend<RunCreatedResponse>('/runs', 'POST', {
        run,
        launch,
        agent_configs: agentConfigs,
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['runs'] }),
  })
}

export function useTrial(trialId: string | undefined) {
  return useQuery<TrialDetail>({
    queryKey: ['trials', trialId],
    queryFn: () => apiGet(`/trials/${trialId}`),
    enabled: !!trialId,
  })
}

/** Signed artifact links expire server-side (default 1 h); refetch before then. */
const ARTIFACT_LINK_STALE_MS = 45 * 60_000

export function useTrialArtifacts(trialId: string | undefined) {
  return useQuery<ArtifactLinksResponse>({
    queryKey: ['trials', trialId, 'artifacts'],
    queryFn: () => apiGet(`/trials/${trialId}/artifacts`),
    enabled: !!trialId,
    staleTime: ARTIFACT_LINK_STALE_MS,
  })
}
