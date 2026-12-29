import { makeClip, MAX_SECONDS, type Clip } from './signal'

export type Capture = { analyser: AnalyserNode; stop: () => Promise<Clip>; dispose: () => void }

export async function openMicrophone(): Promise<Capture> {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('Microphone recording requires localhost or HTTPS and a compatible browser.')
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  })
  let audio: AudioContext | undefined
  try {
    audio = new AudioContext()
    const context = audio
    await context.audioWorklet.addModule(`${import.meta.env.BASE_URL}pcm-capture.js`)
    const source = context.createMediaStreamSource(stream)
    const analyser = context.createAnalyser()
    analyser.fftSize = 512
    analyser.smoothingTimeConstant = 0.48
    const worklet = new AudioWorkletNode(context, 'pcm-capture', {
      channelCount: 1, channelCountMode: 'explicit', numberOfOutputs: 1, outputChannelCount: [1],
    })
    const mute = context.createGain()
    mute.gain.value = 0
    source.connect(analyser).connect(worklet).connect(mute).connect(context.destination)
    const chunks: Float32Array[] = []
    let count = 0
    let flush: (() => void) | undefined
    const maxSamples = MAX_SECONDS * context.sampleRate
    worklet.port.onmessage = ({ data }: MessageEvent<Float32Array | null>) => {
      if (data === null) { flush?.(); return }
      const remaining = maxSamples - count
      if (remaining <= 0) return
      const chunk = data.length <= remaining ? data : data.subarray(0, remaining)
      chunks.push(chunk)
      count += chunk.length
    }
    const dispose = () => {
      worklet.port.close()
      stream.getTracks().forEach(track => track.stop())
      if (context.state !== 'closed') void context.close().catch(() => {})
    }
    await context.resume()
    return {
      analyser, dispose,
      stop: async () => {
        try {
          await new Promise<void>(resolve => {
            const timeout = window.setTimeout(resolve, 180)
            flush = () => { window.clearTimeout(timeout); resolve() }
            worklet.port.postMessage('finish')
          })
          const samples = new Float32Array(count)
          let offset = 0
          for (const chunk of chunks) { samples.set(chunk, offset); offset += chunk.length }
          return makeClip('Microphone recording', samples, context.sampleRate)
        } finally {
          dispose()
        }
      },
    }
  } catch (error) {
    stream.getTracks().forEach(track => track.stop())
    if (audio && audio.state !== 'closed') void audio.close().catch(() => {})
    throw error
  }
}
