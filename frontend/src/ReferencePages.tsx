import { useState } from 'react'
import { ArrowRight, AudioLines, BookOpen, CircleAlert, Cpu, Database, FileAudio2, Fingerprint, Layers3, LockKeyhole, Radio, SlidersHorizontal, Terminal, UploadCloud } from 'lucide-react'

const stages = [
  { label: 'Audio input', icon: Radio, detail: 'The browser captures microphone PCM or decodes a local file. Playback and signal visualizations stay local until you choose Analyze audio.', output: 'Short speech recording' },
  { label: 'Preprocessing', icon: SlidersHorizontal, detail: 'The service checks duration and audio level. It mixes stereo to mono, resamples with soxr to 16 kHz, and removes DC offset while retaining relative amplitude.', output: '16 kHz mono waveform' },
  { label: 'Acoustic features', icon: AudioLines, detail: 'A centered Hann-window STFT supports MFCCs, first-order deltas, chroma and log-Mel summaries. Spectral shape, zero-crossing rate and signal energy complete the profile.', output: '260 acoustic features' },
  { label: 'StandardScaler', icon: Layers3, detail: 'The fitted scaler centers and scales the feature vector with means and variances learned on development audio.', output: 'Standardized feature vector' },
  { label: 'Logistic regression', icon: Cpu, detail: 'The selected class-weighted linear classifier was chosen on separate validation speakers and refitted on development actors before final scoring.', output: 'Eight expression scores' },
  { label: 'Ranked model scores', icon: Terminal, detail: 'The service sorts all eight scores and returns the top expression along with signal quality and measured processing time. These scores are uncalibrated.', output: 'Ranked prediction response' },
]

export function Pipeline() {
  const [index, setIndex] = useState(0)
  const stage = stages[index]
  return <section className="panel pipeline-page" aria-labelledby="pipeline-heading">
    <div className="panel-heading"><div className="section-icon violet"><Fingerprint size={20} /></div><div><h2 id="pipeline-heading">Analysis pipeline</h2><p>Select a stage to see what happens to a recording</p></div></div>
    <div className="pipeline-steps">{stages.map(({ label, icon: Icon }, at) => <button key={label} className={index === at ? 'selected' : ''} aria-pressed={index === at} onClick={() => setIndex(at)}>
      <Icon size={22} /><span>{label}</span><ArrowRight size={14} />
    </button>)}</div>
    <div className="pipeline-detail" aria-live="polite"><div className="section-icon cyan"><stage.icon size={23} /></div><div><h3>{stage.label}</h3><p>{stage.detail}</p><span className="pipeline-output"><ArrowRight size={14} /> {stage.output}</span></div></div>
  </section>
}

export function About() {
  return <div className="about-grid">
    <section className="panel information"><AudioLines size={23} /><h2>Acoustic expressions</h2><p>SonicSense ranks eight expression labels learned from short recordings of actors. The model cannot determine someone’s thoughts, intentions, honesty, feelings, or mental health.</p></section>
    <section className="panel information"><CircleAlert size={23} /><h2>Evaluation limits</h2><p>The evaluation uses four held-out RAVDESS actors. Neutral recall was zero in this split. Generalization to spontaneous speech, other languages, accents, and noisy environments has not been established.</p><p>The application is unsuitable for recruitment, medical diagnosis, psychological assessment, or surveillance.</p></section>
    <section className="panel information"><LockKeyhole size={23} /><h2>Recording privacy</h2><p>Playback and plots are computed in the browser. Analyze audio sends the current clip to the configured inference service. The service processes audio in memory and releases it after the request. Clear audio removes the active browser preview.</p></section>
    <section className="panel information"><Database size={23} /><h2>Dataset provenance</h2><p>Livingstone and Russo’s RAVDESS speech subset contains acted North American English recordings. Dataset material is licensed CC BY-NC-SA 4.0. Demo recordings require documented redistribution rights.</p><a href="https://doi.org/10.5281/zenodo.1188976" target="_blank" rel="noreferrer">RAVDESS dataset and attribution <ArrowRight size={14} /></a></section>
  </div>
}

export type Sample = { id: string; title: string; description: string; file: string; license: string; attribution: string }
const library = import.meta.glob<{ default: Sample[] }>('./samples.json', { eager: true })
const samples = (library['./samples.json']?.default ?? []).filter(sample =>
  sample.id && sample.title && sample.license && sample.attribution && /^\/samples\/[\w.-]+$/.test(sample.file))

export function Samples({ onSample, openStudio }: { onSample: (file: Blob, title: string, run: boolean) => void; openStudio: () => void }) {
  const [error, setError] = useState('')
  const [loading, setLoading] = useState('')

  async function useSample(sample: Sample, run: boolean) {
    setLoading(sample.id)
    setError('')
    try {
      const response = await fetch(sample.file)
      if (!response.ok || !response.headers.get('content-type')?.startsWith('audio/')) throw new Error('This sample could not be loaded.')
      onSample(await response.blob(), sample.title, run)
    } catch {
      setError('This sample could not be loaded. Select another recording or upload audio in the studio.')
    } finally {
      setLoading('')
    }
  }

  return <div className="sample-page">
    {error && <div role="alert" className="notice error"><CircleAlert size={16} />{error}</div>}
    {samples.length ? <div className="sample-grid">{samples.map(sample => <article className="panel information" key={sample.id}>
      <FileAudio2 size={23} /><h2>{sample.title}</h2><p>{sample.description}</p><audio controls preload="none" src={sample.file} aria-label={`Preview ${sample.title}`} />
      <p className="sample-credit">{sample.attribution} · {sample.license}</p>
      <div className="sample-actions"><button className="button secondary" disabled={!!loading} onClick={() => void useSample(sample, false)}>Select</button>
        <button className="button primary" disabled={!!loading} onClick={() => void useSample(sample, true)}>Analyze sample</button></div>
    </article>)}</div> : <section className="panel page-state">
      <div className="result-orbit"><BookOpen size={28} /></div><h2>No approved samples yet</h2><p>Record or upload short speech in the studio. Library clips will appear here when they have documented redistribution permission.</p>
      <button className="button primary" onClick={openStudio}><UploadCloud size={17} /> Go to Audio Studio</button>
    </section>}
  </div>
}
