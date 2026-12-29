import { useEffect, useState } from 'react'
import { ArrowUpRight, ChartNoAxesCombined, CircleAlert, Cpu, Database, Gauge, Layers3, Table2 } from 'lucide-react'
import { getEvaluation, type Evaluation } from './api'

const percent = (value: number) => `${(value * 100).toFixed(2)}%`
const titleCase = (value: string) => value.charAt(0).toUpperCase() + value.slice(1)

function ConfusionMatrix({ data }: { data: Evaluation }) {
  const [selected, setSelected] = useState<[number, number]>([0, 0])
  const { classes, test, selected: winner } = data.evaluation
  const matrix = test[winner].confusion_matrix
  const maximum = Math.max(...matrix.flat())
  const [actual, predicted] = selected
  const count = matrix[actual][predicted]
  const actualTotal = matrix[actual].reduce((sum, value) => sum + value, 0)
  return <section className="panel analytics-panel" aria-labelledby="matrix-heading">
    <div className="panel-heading"><div className="section-icon violet"><Table2 size={18} /></div><div><h2 id="matrix-heading">Confusion matrix</h2><p>Held-out actors · select a cell to inspect the count</p></div></div>
    <div className="matrix-scroll" tabIndex={0} aria-label="Scrollable confusion matrix">
      <table className="matrix"><caption>Columns show predicted expressions</caption>
        <thead><tr><th scope="col">Actual</th>{classes.map(label => <th key={label} scope="col">{titleCase(label)}</th>)}</tr></thead>
        <tbody>{matrix.map((row, rowIndex) => <tr key={classes[rowIndex]}>
          <th scope="row">{titleCase(classes[rowIndex])}</th>
          {row.map((value, columnIndex) => {
            const isActive = actual === rowIndex && predicted === columnIndex
            return <td key={classes[columnIndex]}>
              <button aria-pressed={isActive}
                aria-label={`Actual ${classes[rowIndex]}, predicted ${classes[columnIndex]}, ${value} clips`}
                title={`${titleCase(classes[rowIndex])} → ${titleCase(classes[columnIndex])}`}
                style={{ '--heat': value ? 0.12 + value / maximum * 0.56 : 0.025 } as React.CSSProperties}
                onClick={() => setSelected([rowIndex, columnIndex])}>{value}</button>
            </td>
          })}
        </tr>)}</tbody>
      </table>
    </div>
    <div className="matrix-selection" aria-live="polite"><strong>{titleCase(classes[actual])} → {titleCase(classes[predicted])}</strong><span>{count} of {actualTotal} labeled {classes[actual]} clips · {percent(count / actualTotal)}</span></div>
  </section>
}

export function Analytics({ readiness }: { readiness: string }) {
  const [data, setData] = useState<Evaluation | null>(null)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    setError('')
    getEvaluation(controller.signal).then(setData, issue => {
      if (!controller.signal.aborted) setError(issue instanceof Error ? issue.message : 'Evaluation unavailable.')
    })
    return () => controller.abort()
  }, [attempt, readiness])

  if (!data) return <div className="panel page-state" aria-live="polite">
    <ChartNoAxesCombined size={29} /><h2>{error ? 'Evaluation unavailable' : 'Loading verified evaluation'}</h2>
    {error && <><p>{error}</p><button className="button secondary" onClick={() => setAttempt(value => value + 1)}>Retry evaluation</button></>}
  </div>

  const { test, classes, selected, reference, historical_clip_split: historical } = data.evaluation
  const selectedMetrics = test[selected]
  const baseline = test[reference]
  const gain = (selectedMetrics.accuracy - baseline.accuracy) * 100
  const neutral = selectedMetrics.classification_report.neutral
  const stats = [
    ['Accuracy', percent(selectedMetrics.accuracy), 'Held-out speakers'],
    ['Macro F1', percent(selectedMetrics.macro_f1), 'Equal class weight'],
    ['Weighted F1', percent(selectedMetrics.weighted_f1), 'Weighted by clip count'],
    ['RF reference', percent(baseline.accuracy), `+${gain.toFixed(2)} pp vs. reference`],
  ]
  return <div className="analytics-layout">
    <div className="analytics-kpis">{stats.map(([label, value, context]) => <div className="panel kpi" key={label}><span>{label}</span><strong>{value}</strong><small>{label === 'RF reference' && <ArrowUpRight size={13} />}{context}</small></div>)}</div>
    <div className="notice limitation"><CircleAlert size={18} /><div><strong>Neutral class failure</strong><p>The model correctly classified {Math.round(neutral.recall * neutral.support)} of {neutral.support} neutral clips. This test covers {data.partitions.partitions.test.actors.length} actors performing scripted speech. Spontaneous-speech performance has not been validated.</p></div></div>
    <div className="analytics-grid">
      <ConfusionMatrix data={data} />
      <section className="panel analytics-panel">
        <div className="panel-heading"><div className="section-icon cyan"><ChartNoAxesCombined size={18} /></div><div><h2>Class performance</h2><p>Precision, recall and F1 on the final test set</p></div></div>
        <div className="metrics-scroll"><table className="metrics-table">
          <thead><tr><th scope="col">Expression</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th></tr></thead>
          <tbody>{classes.map(label => {
            const item = selectedMetrics.classification_report[label]
            return <tr key={label} className={`tone-${label}`}><th scope="row"><i className="score-dot" />{titleCase(label)}</th><td>{percent(item.precision)}</td><td>{percent(item.recall)}</td><td>{percent(item['f1-score'])}</td></tr>
          })}</tbody>
        </table></div>
      </section>
    </div>
    <div className="analytics-grid lower">
      <section className="panel analytics-panel">
        <div className="panel-heading"><div className="section-icon violet"><Database size={18} /></div><div><h2>Speaker-independent split</h2><p>RAVDESS audio speech subset</p></div></div>
        <div className="detail-body">
          {['train', 'validation', 'test'].map(name => {
            const partition = data.partitions.partitions[name]
            return <div className="detail-row" key={name}><span>{titleCase(name)}</span><strong>{partition.clip_count} clips / {partition.actors.length} actors</strong></div>
          })}
          <p>Actor IDs and exact PCM groups never overlap. Model selection used validation macro F1. Final scoring used the untouched four-speaker test set.</p>
        </div>
      </section>
      <section className="panel analytics-panel">
        <div className="panel-heading"><div className="section-icon cyan"><Gauge size={18} /></div><div><h2>Model & local benchmark</h2><p>Balanced logistic regression · version {data.model.model_version}</p></div></div>
        <div className="detail-body">
          <div className="detail-row"><span><Layers3 size={14} /> Acoustic features</span><strong>{data.preprocessing.feature_dimensions[data.model.profile]}</strong></div>
          <div className="detail-row"><span><Cpu size={14} /> Compressed model</span><strong>{data.model.bytes.toLocaleString()} bytes</strong></div>
          <div className="detail-row"><span>Warm median / p95</span><strong>{data.benchmark.latency_ms.warm_median.toFixed(1)} / {data.benchmark.latency_ms.warm_p95.toFixed(1)} ms</strong></div>
          <p>{data.benchmark.latency_ms.warm_repetitions} sequential {data.benchmark.machine.system} requests, one native compute thread, including decoding and features. Peak resident memory was {data.benchmark.memory_mib.after_warm_requests.peak_resident.toFixed(1)} MiB.</p>
        </div>
      </section>
    </div>
    <section className="historical"><strong>Historical clip-level baseline</strong><p>{percent(historical.accuracy)} accuracy on {historical.samples} clips. The original split allowed actor overlap, so this belongs to a separate evaluation.</p></section>
  </div>
}
