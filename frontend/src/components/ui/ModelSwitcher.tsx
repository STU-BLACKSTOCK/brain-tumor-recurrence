import { useState } from 'react'
import { useAsync } from '../../hooks/useAsync'
import { api } from '../../services/api'
import Alert from './Alert'
import Badge from './Badge'
import { Spinner } from './misc'

export default function ModelSwitcher({ onSwitched }: { onSwitched?: (modelId: string) => void }) {
  const { data: models, loading, reload } = useAsync(api.availableModels)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const current = models?.find((m) => m.active)
  const servable = models?.filter((m) => m.servable) ?? []
  const offline = models?.filter((m) => !m.servable) ?? []

  async function onChange(id: string) {
    if (!id || id === current?.id) return
    setBusy(true)
    setErr(null)
    try {
      await api.selectModel(id)
      await reload()
      onSwitched?.(id)
    } catch (e) {
      setErr((e as Error).message || 'Could not switch active model')
    } finally {
      setBusy(false)
    }
  }

  if (loading && !models) return <div className="flex items-center gap-2 py-2 text-xs text-ink-muted"><Spinner />Loading available models...</div>
  if (!models?.length) return null

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-3">
        <label htmlFor="active-model-select" className="text-xs font-medium text-ink">Active model:</label>
        <select
          id="active-model-select"
          disabled={busy}
          value={current?.id ?? ''}
          onChange={(e) => onChange(e.target.value)}
          className="rounded-md border border-line bg-white px-3 py-1.5 text-sm text-ink focus:border-navy-600 focus:outline-none disabled:opacity-50"
        >
          {servable.map((m) => {
            const auc = m.summary.roc_auc != null ? ` · Test AUC ${m.summary.roc_auc.toFixed(3)}` : ''
            return (
              <option key={m.id} value={m.id}>
                {m.id} ({m.requires_imaging ? 'MRI + Clinical' : 'Clinical only'}{auc})
              </option>
            )
          })}
          {offline.length > 0 && (
            <optgroup label="Offline / benchmark only (view in Model Insights)">
              {offline.map((m) => (
                <option key={m.id} value={m.id} disabled>{m.id} (benchmark only)</option>
              ))}
            </optgroup>
          )}
        </select>
        {busy && <Spinner />}
        {current && (
          <Badge tone={current.requires_imaging ? 'navy' : 'teal'}>
            {current.requires_imaging ? 'Uses MRI scans' : 'Clinical features only'}
          </Badge>
        )}
      </div>
      {current && (
        <p className="text-xs text-ink-muted">
          {current.architecture} · {current.trained_on}
        </p>
      )}
      {err && <Alert kind="error">{err}</Alert>}
    </div>
  )
}
