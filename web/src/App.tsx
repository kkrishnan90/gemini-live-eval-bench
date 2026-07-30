import { Navigate, Route, Routes } from 'react-router-dom'
import { AppShell } from './shell/AppShell'
import { OnboardingWizard } from './screens/OnboardingWizard'
import { ScenarioStudio } from './screens/ScenarioStudio'
import { RunDesigner } from './screens/RunDesigner'
import { RunsHome } from './screens/RunsHome'
import { LiveMonitor } from './screens/LiveMonitor'
import { ResultsScreen } from './screens/Results'
import { TrialDrilldown } from './screens/TrialDrilldown'
import { Guide } from './screens/Guide'

export default function App() {
  return (
    <AppShell>
      <Routes>
        <Route path="/" element={<Navigate to="/runs" replace />} />
        <Route path="/onboarding" element={<OnboardingWizard />} />
        <Route path="/scenarios" element={<ScenarioStudio />} />
        <Route path="/runs" element={<RunsHome />} />
        <Route path="/runs/new" element={<RunDesigner />} />
        <Route path="/runs/:runId/monitor" element={<LiveMonitor />} />
        <Route path="/runs/:runId/results" element={<ResultsScreen />} />
        <Route path="/trials/:trialId" element={<TrialDrilldown />} />
        <Route path="/guide" element={<Guide />} />
        <Route path="*" element={<Navigate to="/runs" replace />} />
      </Routes>
    </AppShell>
  )
}
