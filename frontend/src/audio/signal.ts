const FFT_SIZE = 512
export const SAMPLE_RATE = 48000
export const MIN_SECONDS = 0.75
export const MAX_SECONDS = 8
export const MAX_UPLOAD = 8 * 1024 * 1024
export const MAX_FREQUENCY = 8000

export type Clip = { title: string; samples: Float32Array; sampleRate: number; duration: number; wav: Blob }

export function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const view = new DataView(buffer)
  const tag = (at: number, text: string) => [...text].forEach((character, index) => view.setUint8(at + index, character.charCodeAt(0)))
  tag(0, 'RIFF')
  view.setUint32(4, buffer.byteLength - 8, true)
  tag(8, 'WAVE')
  tag(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  tag(36, 'data')
  view.setUint32(40, samples.length * 2, true)
  samples.forEach((sample, index) => {
    const bounded = Math.max(-1, Math.min(1, sample))
    view.setInt16(44 + index * 2, Math.round(bounded * (bounded < 0 ? 32768 : 32767)), true)
  })
  return new Blob([buffer], { type: 'audio/wav' })
}

export function makeClip(title: string, samples: Float32Array, sampleRate: number): Clip {
  const duration = samples.length / sampleRate
  if (duration < MIN_SECONDS || duration > MAX_SECONDS) throw new Error('Choose a recording between 0.75 and 8 seconds.')
  return { title, samples, sampleRate, duration, wav: encodeWav(samples, sampleRate) }
}

export async function decodeUpload(file: Blob, title: string): Promise<Clip> {
  if (!file.size) throw new Error('This file is empty.')
  if (file.size > MAX_UPLOAD) throw new Error('Choose a recording smaller than 8 MiB.')
  const context = new OfflineAudioContext(1, 1, SAMPLE_RATE)
  let decoded: AudioBuffer
  try {
    decoded = await context.decodeAudioData(await file.arrayBuffer())
  } catch {
    throw new Error('This recording could not be decoded in your browser. Try PCM WAV or MP3.')
  }
  if (decoded.duration < MIN_SECONDS || decoded.duration > MAX_SECONDS) throw new Error('Choose a recording between 0.75 and 8 seconds.')
  if (decoded.numberOfChannels > 2) throw new Error('Choose a mono or stereo recording.')
  const samples = new Float32Array(decoded.length)
  for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
    const track = decoded.getChannelData(channel)
    for (let index = 0; index < track.length; index++) samples[index] += track[index] / decoded.numberOfChannels
  }
  return makeClip(title, samples, decoded.sampleRate)
}

const windowWeights = Float32Array.from({ length: FFT_SIZE }, (_, index) =>
  0.5 * (1 - Math.cos(2 * Math.PI * index / (FFT_SIZE - 1))))

export function spectrum(samples: Float32Array, offset: number): Float32Array {
  const real = new Float32Array(FFT_SIZE)
  const imaginary = new Float32Array(FFT_SIZE)
  for (let index = 0, reversed = 0; index < FFT_SIZE; index++) {
    real[reversed] = (samples[offset + index] ?? 0) * windowWeights[index]
    let bit = FFT_SIZE >> 1
    while (reversed & bit) { reversed ^= bit; bit >>= 1 }
    reversed |= bit
  }
  for (let width = 2; width <= FFT_SIZE; width *= 2) {
    for (let index = 0; index < width / 2; index++) {
      const angle = -2 * Math.PI * index / width
      const cosine = Math.cos(angle)
      const sine = Math.sin(angle)
      for (let left = index; left < FFT_SIZE; left += width) {
        const right = left + width / 2
        const r = real[right] * cosine - imaginary[right] * sine
        const i = real[right] * sine + imaginary[right] * cosine
        real[right] = real[left] - r
        imaginary[right] = imaginary[left] - i
        real[left] += r
        imaginary[left] += i
      }
    }
  }
  return Float32Array.from(real.subarray(0, FFT_SIZE / 2), (value, index) =>
    Math.max(-90, 20 * Math.log10(2 * Math.hypot(value, imaginary[index]) / (FFT_SIZE / 2))))
}

export function makeSpectrogram(clip: Clip): Float32Array[] {
  return Array.from({ length: 180 }, (_, index) =>
    spectrum(clip.samples, Math.floor(index * (clip.samples.length - FFT_SIZE) / 179)))
}

export const formatTime = (seconds: number) => `00:${seconds.toFixed(1).padStart(4, '0')}`
