import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import { Activity, AudioLines, Check, CircleAlert, Clock3, Cpu, FileAudio2, Headphones, LockKeyhole, Mic, Pause, Play, Square, UploadCloud, X, Zap } from 'lucide-react'
import { predict, type Prediction } from './api'
import { openMicrophone, type Capture } from './audio/capture'
import { decodeUpload, formatTime, MAX_SECONDS, type Clip } from './audio/signal'
import { SignalDisplay } from './audio/SignalDisplay'

export type IncomingSample = { file: Blob; title: string; analyze: boolean }

function Results({ result, analyzing }: { result: Prediction | null; analyzing: boolean }) {
  return (
    <section className="panel results" aria-labelledby="result-heading" aria-busy={analyzing}>
      <div className="panel-heading"><div className="section-icon cyan"><Cpu size={19} /></div><div><h2 id="result-heading">Expression Analysis</h2><p>Eight-class acoustic model</p></div></div>
      <div className="results-content" aria-live="polite">
        {analyzing ? (
          <div className="result-empty"><div className="result-orbit busy"><Activity size={31} /></div><h3>Analyzing the signal</h3><p>Extracting acoustic features and ranking expressions.</p></div>
        ) : result ? (
          <div className="result-data">
            <div className={`result-hero tone-${result.label}`}>
              <div className="result-mark"><AudioLines size={24} /></div>
              <div><div className="small-label">Top acoustic expression</div><h3 data-testid="prediction-label">{result.label}</h3></div>
            </div>
            <div className="ranking-heading"><span>Ranked expressions</span><span>Model score</span></div>
            <ol className="rankings">
              {result.model_scores.map(({ label, score }) => (
                <li key={label} className={`tone-${label}`} data-testid="score-row">
                  <div className="score-label"><span className="score-dot" />{label}</div>
                  <div className="score-track" aria-hidden="true"><div style={{ '--score-width': `${score * 100}%` } as React.CSSProperties} /></div>
                  <span className="score-value mono">{score.toFixed(3)}</span>
                </li>
              ))}
            </ol>
            <div className="result-meta mono"><span><Clock3 size={13} /> {result.processing_ms.toFixed(1)} ms</span><span title={result.model_version}>Model {result.model_version}</span></div>
            <div className="quality">
              <span><Check size={14} /> Signal passed input checks</span>
              <span className="mono">{result.audio.duration_seconds.toFixed(2)} s · {(20 * Math.log10(result.audio.rms)).toFixed(0)} dBFS RMS</span>
              {result.audio.warnings.map(warning => <p key={warning}>{warning}</p>)}
            </div>
          </div>
        ) : (
          <div className="result-empty"><div className="result-orbit"><AudioLines size={31} /></div><h3>No analysis yet</h3><p>Add a short recording and choose Analyze audio to see the model’s ranked scores.</p></div>
        )}
      </div>
      <div className="result-note"><CircleAlert size={15} /><span>Model scores are uncalibrated. Acoustic expressions cannot establish a person’s feelings or mental state.</span></div>
    </section>
  )
}

export function Studio({ active, incoming, clearIncoming }: {
  active: boolean; incoming: IncomingSample | null; clearIncoming: () => void
}) {
  const [clip, setClip] = useState<Clip | null>(null)
  const [sourceUrl, setSourceUrl] = useState('')
  const [result, setResult] = useState<Prediction | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState<'decode' | 'permission' | 'analyze' | 'finish' | null>(null)
  const [capture, setCapture] = useState<Capture | null>(null)
  const [elapsed, setElapsed] = useState(0)
  const [position, setPosition] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [dragging, setDragging] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const player = useRef<HTMLAudioElement>(null)
  const currentRequest = useRef<AbortController | null>(null)
  const currentCapture = useRef<Capture | null>(null)
  const operation = useRef(0)
  const activeRef = useRef(active)
  activeRef.current = active

  useEffect(() => {
    if (!clip) { setSourceUrl(''); return }
    const url = URL.createObjectURL(clip.wav)
    setSourceUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [clip])

  useEffect(() => () => { currentRequest.current?.abort(); currentCapture.current?.dispose() }, [])

  useEffect(() => {
    if (active) return
    player.current?.pause()
    if (currentCapture.current) {
      operation.current++
      currentCapture.current.dispose()
      currentCapture.current = null
      setCapture(null)
      setBusy(null)
      setElapsed(0)
    }
  }, [active])

  useEffect(() => {
    if (!incoming || !active) return
    clearIncoming()
    void load(incoming.file, incoming.title, incoming.analyze)
  }, [incoming, active])

  function replace(next: Clip | null) {
    player.current?.pause()
    setClip(next)
    setResult(null)
    setPosition(0)
    setPlaying(false)
  }

  async function analyze(target: Clip, id = ++operation.current) {
    currentRequest.current?.abort()
    const controller = new AbortController()
    currentRequest.current = controller
    setBusy('analyze')
    setError('')
    setResult(null)
    try {
      const prediction = await predict(target.wav, controller.signal)
      if (operation.current === id) setResult(prediction)
    } catch (issue) {
      if (!controller.signal.aborted && operation.current === id) setError(issue instanceof Error ? issue.message : 'The analysis failed.')
    } finally {
      if (operation.current === id) setBusy(null)
    }
  }

  async function load(blob: Blob, title: string, run = false) {
    const id = ++operation.current
    currentRequest.current?.abort()
    setError('')
    setBusy('decode')
    replace(null)
    try {
      const next = await decodeUpload(blob, title)
      if (operation.current !== id) return
      replace(next)
      if (run) await analyze(next, id)
    } catch (issue) {
      if (operation.current === id) setError(issue instanceof Error ? issue.message : 'Could not open this audio.')
    } finally {
      if (operation.current === id) setBusy(null)
    }
  }

  async function record() {
    const id = ++operation.current
    setBusy('permission')
    setError('')
    try {
      const microphone = await openMicrophone()
      if (operation.current !== id || !activeRef.current) { microphone.dispose(); return }
      replace(null)
      currentCapture.current = microphone
      setElapsed(0)
      setCapture(microphone)
    } catch (issue) {
      if (operation.current !== id) return
      if (issue instanceof DOMException && (issue.name === 'NotAllowedError' || issue.name === 'SecurityError')) {
        setError('Microphone permission was denied. Allow it in your browser or upload a recording.')
      } else if (issue instanceof DOMException && issue.name === 'NotFoundError') {
        setError('No microphone is available. Connect one or upload a recording.')
      } else {
        setError(issue instanceof Error ? issue.message : 'Could not open the microphone.')
      }
    } finally {
      if (operation.current === id) setBusy(null)
    }
  }

  async function stop(recording: Capture) {
    if (currentCapture.current !== recording) return
    currentCapture.current = null
    setCapture(null)
    setBusy('finish')
    const id = operation.current
    try {
      const recorded = await recording.stop()
      if (operation.current === id) replace(recorded)
    } catch (issue) {
      if (operation.current === id) setError(issue instanceof Error ? issue.message : 'Could not finish recording.')
    } finally {
      if (operation.current === id) setBusy(null)
    }
  }

  useEffect(() => {
    if (!capture) return
    const began = performance.now()
    const timer = window.setInterval(() => {
      const duration = Math.min(MAX_SECONDS, (performance.now() - began) / 1000)
      setElapsed(duration)
      if (duration >= MAX_SECONDS) void stop(capture)
    }, 65)
    return () => window.clearInterval(timer)
  }, [capture])

  function upload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.currentTarget.files?.[0]
    event.currentTarget.value = ''
    if (file) void load(file, file.name)
  }

  function drop(event: DragEvent<HTMLElement>) {
    event.preventDefault()
    setDragging(false)
    const file = event.dataTransfer.files[0]
    if (file && !capture && busy !== 'permission' && busy !== 'finish') void load(file, file.name)
  }

  function clear() {
    operation.current++
    currentRequest.current?.abort()
    setBusy(null)
    setError('')
    replace(null)
  }

  async function togglePlayback() {
    const audio = player.current
    if (!audio) return
    if (!audio.paused) { audio.pause(); return }
    try { await audio.play() } catch { setError('This recording could not be played.') }
  }

  return (
    <div className="studio-layout">
      <section className="panel capture-panel" aria-labelledby="capture-heading">
        <div className="panel-heading">
          <div className="section-icon violet"><AudioLines size={20} /></div>
          <div><h2 id="capture-heading">Signal Workspace</h2><p>Capture and inspect a short speech recording</p></div>
          <span className={`input-status ${capture ? 'recording' : clip ? 'loaded' : ''}`}><i />{capture ? 'Recording' : clip ? 'Audio loaded' : 'Standby'}</span>
        </div>
        <div className="capture-body">
          <div className="capture-controls">
            <button className={`button record-button ${capture ? 'is-recording' : ''}`} disabled={!!busy}
              onClick={() => capture ? void stop(capture) : void record()}>
              {capture ? <Square size={15} fill="currentColor" /> : <Mic size={17} />}
              {capture ? 'Stop recording' : busy === 'permission' ? 'Requesting microphone…' : 'Record microphone'}
            </button>
            <span className={`record-time mono ${capture ? 'recording' : ''}`} aria-label="Recording timer">{formatTime(capture ? elapsed : clip?.duration ?? 0)}</span>
            <span className="clip-limit">8 s max</span>
          </div>
          <input ref={input} type="file" aria-label="Upload audio file" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.webm" onChange={upload} hidden />
          <div className={`upload-zone ${dragging ? 'dragging' : ''}`}
            onDragOver={event => { event.preventDefault(); setDragging(true) }}
            onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false) }}
            onDrop={drop}>
            <div className="upload-icon">{clip ? <FileAudio2 size={20} /> : <UploadCloud size={20} />}</div>
            <div className="file-copy"><strong>{clip?.title ?? 'Drop an audio file here'}</strong><span>{clip ? `${clip.duration.toFixed(2)} seconds · Ready to preview` : 'WAV, MP3, FLAC, or another browser-supported format'}</span></div>
            <button className="button secondary small" disabled={!!capture || busy === 'permission' || busy === 'finish'} onClick={() => input.current?.click()}>{clip ? 'Replace' : 'Browse files'}</button>
            {clip && <button className="icon-button" aria-label="Clear audio" onClick={clear}><X size={17} /></button>}
          </div>
          {error && <div role="alert" className="notice error"><CircleAlert size={16} />{error}</div>}
          {busy === 'decode' && <p className="status-line" role="status">Decoding audio locally…</p>}
          <SignalDisplay clip={clip} analyser={capture?.analyser ?? null} playhead={position} />
          {clip && <div className="playback">
            <audio ref={player} src={sourceUrl || undefined} preload="metadata" onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)}
              onTimeUpdate={event => setPosition(event.currentTarget.currentTime)} />
            <button className="icon-button play-button" onClick={() => void togglePlayback()} aria-label={playing ? 'Pause audio' : 'Play audio'}>
              {playing ? <Pause size={17} /> : <Play size={17} fill="currentColor" />}
            </button>
            <input aria-label="Audio playback position" type="range" min={0} max={clip.duration} step={0.01} value={position}
              style={{ '--playback': `${position / clip.duration * 100}%` } as React.CSSProperties}
              onChange={event => { const next = Number(event.currentTarget.value); if (player.current) player.current.currentTime = next; setPosition(next) }} />
            <span className="mono">{position.toFixed(1)} / {clip.duration.toFixed(1)} s</span><Headphones size={15} />
          </div>}
          <div className="analysis-actions">
            <span><LockKeyhole size={14} /> Audio is not retained by the service</span>
            <button className="button primary" disabled={!clip || !!busy || !!capture} onClick={() => { if (clip) void analyze(clip) }}>
              <Zap size={16} /> {busy === 'analyze' ? 'Analyzing…' : 'Analyze audio'}
            </button>
          </div>
        </div>
      </section>
      <Results result={result} analyzing={busy === 'analyze'} />
    </div>
  )
}
