import { useEffect, useMemo, useRef } from 'react'
import { Activity, AudioLines, ChartNoAxesColumnIncreasing } from 'lucide-react'
import { formatTime, makeSpectrogram, MAX_FREQUENCY, type Clip } from './signal'

function context(canvas: HTMLCanvasElement | null) {
  const drawing = canvas?.getContext('2d')
  if (!canvas || !drawing) return null
  drawing.clearRect(0, 0, canvas.width, canvas.height)
  return drawing
}

function waveform(canvas: HTMLCanvasElement | null, samples?: Float32Array, live = false) {
  const drawing = context(canvas)
  if (!drawing || !canvas) return
  const { width, height } = canvas
  const middle = height / 2
  drawing.strokeStyle = '#4b436a'
  drawing.beginPath()
  drawing.moveTo(0, middle)
  drawing.lineTo(width, middle)
  drawing.stroke()
  if (!samples) return
  const ink = drawing.createLinearGradient(0, 0, width, 0)
  ink.addColorStop(0, '#a68bff')
  ink.addColorStop(0.52, '#ba9bff')
  ink.addColorStop(1, '#5ce6e7')
  drawing.strokeStyle = ink
  drawing.lineWidth = 2.4
  drawing.beginPath()
  if (live) {
    samples.forEach((sample, index) => {
      const x = index / (samples.length - 1) * width
      const y = middle - sample * middle * 0.92
      if (index === 0) drawing.moveTo(x, y)
      else drawing.lineTo(x, y)
    })
  } else {
    const columns = Math.floor(width / 3)
    let peak = 0.08
    for (const value of samples) peak = Math.max(peak, Math.abs(value))
    for (let column = 0; column < columns; column++) {
      const start = Math.floor(column * samples.length / columns)
      const end = Math.floor((column + 1) * samples.length / columns)
      let min = 0, max = 0
      for (let at = start; at < end; at++) {
        min = Math.min(min, samples[at])
        max = Math.max(max, samples[at])
      }
      const x = column * width / columns
      drawing.moveTo(x, middle - max / peak * middle * 0.89)
      drawing.lineTo(x, middle - min / peak * middle * 0.89)
    }
  }
  drawing.stroke()
}

function valuesUpTo8k(values: Float32Array, rate: number): Float32Array {
  return values.subarray(0, Math.min(values.length, Math.round(values.length * MAX_FREQUENCY / (rate / 2))))
}

function bars(canvas: HTMLCanvasElement | null, values?: Float32Array) {
  const drawing = context(canvas)
  if (!drawing || !canvas || !values) return
  const gradient = drawing.createLinearGradient(0, canvas.height, 0, 0)
  gradient.addColorStop(0, '#6f5acc')
  gradient.addColorStop(1, '#6be8e5')
  drawing.fillStyle = gradient
  const count = 36
  const step = canvas.width / count
  for (let index = 0; index < count; index++) {
    const start = Math.floor(index * values.length / count)
    const end = Math.max(start + 1, Math.floor((index + 1) * values.length / count))
    const peak = Math.max(...values.subarray(start, end))
    const intensity = Math.max(0, Math.min(1, (peak + 78) / 64))
    const height = intensity * (canvas.height - 3)
    if (height > 0) drawing.fillRect(index * step + 1, canvas.height - height, Math.max(1, step - 3), height)
  }
}

function heat(canvas: HTMLCanvasElement | null, values: Float32Array[], rate: number) {
  const drawing = context(canvas)
  if (!drawing || !canvas || !values.length) return
  const { width, height } = canvas
  const output = drawing.createImageData(width, height)
  const bins = valuesUpTo8k(values[0], rate).length
  for (let x = 0; x < width; x++) {
    const index = Math.floor(x * 180 / width) - (180 - values.length)
    if (index < 0) continue
    const frame = values[index]
    for (let y = 0; y < height; y++) {
      const bin = Math.floor((height - 1 - y) * bins / height)
      const linear = Math.max(0, Math.min(1, (frame[bin] + 85) / 67))
      const pixel = (y * width + x) * 4
      output.data[pixel] = 14 + 161 * linear
      output.data[pixel + 1] = 12 + 100 * linear + 108 * linear ** 3
      output.data[pixel + 2] = 29 + 184 * linear
      output.data[pixel + 3] = 255 * Math.min(1, linear * 2.7)
    }
  }
  drawing.putImageData(output, 0, 0)
}

export function SignalDisplay({ clip, analyser, playhead }: { clip: Clip | null; analyser: AnalyserNode | null; playhead: number }) {
  const waveRef = useRef<HTMLCanvasElement>(null)
  const spectrumRef = useRef<HTMLCanvasElement>(null)
  const heatRef = useRef<HTMLCanvasElement>(null)
  const meter = useRef<HTMLDivElement>(null)
  const level = useRef<HTMLSpanElement>(null)
  const spectrogram = useMemo(() => clip ? makeSpectrogram(clip) : [], [clip])
  const overview = useMemo(() => spectrogram.length ? Float32Array.from(spectrogram[0], (_, bin) =>
    Math.max(...spectrogram.map(frame => frame[bin]))) : null, [spectrogram])

  function setLevel(samples?: Float32Array) {
    let squared = 0
    if (samples) for (const value of samples) squared += value ** 2
    const db = samples ? 10 * Math.log10(squared / samples.length) : -Infinity
    if (meter.current) meter.current.style.width = `${Math.max(0, Math.min(100, (db + 65) / 65 * 100))}%`
    if (level.current) level.current.textContent = Number.isFinite(db) ? `${db.toFixed(0)} dBFS` : '— dBFS'
  }

  useEffect(() => {
    if (analyser) {
      const samples = new Float32Array(analyser.fftSize)
      const frequencies = new Float32Array(analyser.frequencyBinCount)
      const history: Float32Array[] = []
      let id = 0
      let updated = 0
      const loop = (now: number) => {
        if (now - updated >= 45) {
          updated = now
          analyser.getFloatTimeDomainData(samples)
          analyser.getFloatFrequencyData(frequencies)
          history.push(frequencies.slice())
          if (history.length > 180) history.shift()
          waveform(waveRef.current, samples, true)
          bars(spectrumRef.current, valuesUpTo8k(frequencies, analyser.context.sampleRate))
          heat(heatRef.current, history, analyser.context.sampleRate)
          setLevel(samples)
        }
        id = requestAnimationFrame(loop)
      }
      id = requestAnimationFrame(loop)
      return () => cancelAnimationFrame(id)
    }
    waveform(waveRef.current, clip?.samples)
    heat(heatRef.current, spectrogram, clip?.sampleRate ?? 48000)
    setLevel(clip?.samples)
  }, [clip, analyser, spectrogram])

  useEffect(() => {
    if (analyser) return
    if (!clip) { bars(spectrumRef.current); return }
    const column = Math.min(spectrogram.length - 1, Math.floor(playhead / clip.duration * spectrogram.length))
    bars(spectrumRef.current, valuesUpTo8k(playhead === 0 && overview ? overview : spectrogram[column], clip.sampleRate))
  }, [clip, analyser, playhead, spectrogram, overview])

  return (
    <div className="signal-display" data-signal={analyser ? 'live' : clip ? 'clip' : 'empty'}>
      <div className="plot-heading"><span><Activity size={15} /> Waveform</span><span className="mono">{clip ? `${clip.sampleRate / 1000} kHz · mono` : analyser ? 'Live input' : 'Amplitude'}</span></div>
      <div className="wave-plot plot-grid">
        <canvas ref={waveRef} width={960} height={220} aria-label="Audio waveform" />
        {clip && <i className="playhead" style={{ left: `${playhead / clip.duration * 100}%` }} />}
        {!clip && !analyser && <span className="plot-empty">Record or upload to inspect the signal</span>}
      </div>
      <div className="time-axis mono"><span>00:00.0</span><span>{clip ? formatTime(clip.duration / 2) : ''}</span><span>{clip ? formatTime(clip.duration) : '00:08.0'}</span></div>
      <div className="spectrum-grid">
        <div>
          <div className="plot-heading"><span><AudioLines size={14} /> Spectrogram</span><span className="mono">8 kHz</span></div>
          <div className="small-plot heat-plot"><canvas ref={heatRef} width={270} height={84} aria-label="Audio spectrogram over time" /></div>
        </div>
        <div>
          <div className="plot-heading"><span><ChartNoAxesColumnIncreasing size={14} /> Spectrum</span><span className="mono">{clip && playhead === 0 ? 'Peak · 0–8 kHz' : '0–8 kHz'}</span></div>
          <div className="small-plot"><canvas ref={spectrumRef} width={330} height={108} aria-label="Frequency spectrum" /></div>
        </div>
      </div>
      <div className="signal-meter"><span>Audio level</span><div className="level-track"><div ref={meter} /></div><span ref={level} className="mono">— dBFS</span></div>
    </div>
  )
}
