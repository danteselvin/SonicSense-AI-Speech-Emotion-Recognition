import { expect, test, type Page } from '@playwright/test'
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'

const reference = resolve('../data/Audio_Speech_Actors_01-24/Actor_02/03-01-05-01-01-01-02.wav')
const directory = resolve('../artifacts/phase4-review')
const ready = (page: Page) => expect(page.getByText('API connected')).toBeVisible({ timeout: 12000 })
const upload = (page: Page, buffer = readFileSync(reference), name = 'Speech reference.wav', mimeType = 'audio/wav') =>
  page.getByLabel('Upload audio file').setInputFiles({ name, mimeType, buffer })

async function expectSignal(page: Page) {
  for (const name of ['Audio waveform', 'Audio spectrogram over time', 'Frequency spectrum']) {
    const canvas = page.getByLabel(name)
    await expect.poll(() => canvas.evaluate(element => {
      const chart = element as HTMLCanvasElement
      const pixels = chart.getContext('2d')!.getImageData(0, 0, chart.width, chart.height).data
      let ink = 0
      for (let offset = 3; offset < pixels.length; offset += 4) if (pixels[offset] > 20) ink++
      return ink
    })).toBeGreaterThan(1000)
  }
}

test.beforeAll(() => mkdirSync(directory, { recursive: true }))

test('real WAV upload, playback, spectral plots and prediction', async ({ page }) => {
  await page.goto('/')
  await ready(page)
  await expect(page.getByRole('heading', { name: 'Audio Studio' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Analyze audio' })).toBeDisabled()
  await page.screenshot({ path: resolve(directory, 'studio.png'), fullPage: true, animations: 'disabled' })

  await upload(page)
  await expect(page.getByText('Audio loaded')).toBeVisible()
  await expectSignal(page)
  await page.getByRole('button', { name: 'Play audio' }).click()
  await expect(page.getByRole('button', { name: 'Pause audio' })).toBeVisible()
  await page.getByRole('button', { name: 'Pause audio' }).click()
  const scrubber = page.getByRole('slider', { name: 'Audio playback position' })
  await scrubber.focus()
  await scrubber.press('End')
  await expect.poll(() => page.locator('audio').evaluate((audio: HTMLAudioElement) => audio.currentTime)).toBeGreaterThan(1)
  await scrubber.press('Home')
  const responsePromise = page.waitForResponse(response => response.url().endsWith('/api/v1/predict'))
  await page.getByRole('button', { name: 'Analyze audio' }).click()
  const response = await responsePromise
  expect(response.status()).toBe(200)
  const prediction = await response.json()
  expect(prediction.label).toBe('angry')
  expect(prediction.model_scores).toHaveLength(8)
  const values = prediction.model_scores.map((item: { score: number }) => item.score)
  expect(values).toEqual([...values].sort((left, right) => right - left))
  const uiScores = await page.getByTestId('score-row').locator('.score-value').allTextContents()
  expect(uiScores).toEqual(values.map((value: number) => value.toFixed(3)))
  await expect(page.getByTestId('prediction-label')).toHaveText(prediction.label)
  await page.screenshot({ path: resolve(directory, 'analysis.png'), fullPage: true, animations: 'disabled' })
  await page.getByRole('button', { name: 'Clear audio' }).click()
  await expect(page.getByRole('heading', { name: 'No analysis yet' })).toBeVisible()
})

test('browser microphone PCM recording and permission denial', async ({ page, context }) => {
  await page.goto('/')
  await ready(page)
  await page.getByRole('button', { name: 'Record microphone' }).click()
  await expect(page.getByText('Recording', { exact: true })).toBeVisible()
  await expectSignal(page)
  await expect(page.getByLabel('Recording timer')).not.toHaveText('00:00.0')
  await page.waitForTimeout(1000)
  await page.screenshot({ path: resolve(directory, 'live-recording.png'), fullPage: true, animations: 'disabled' })
  await page.getByRole('button', { name: 'Stop recording' }).click()
  await expect(page.getByText('Microphone recording', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Analyze audio' }).click()
  await expect(page.getByTestId('score-row')).toHaveCount(8)
  await page.getByRole('button', { name: 'Clear audio' }).click()
  const cdp = await context.newCDPSession(page)
  const { targetInfo } = await cdp.send('Target.getTargetInfo')
  await cdp.send('Browser.setPermission', {
    permission: { name: 'microphone' }, setting: 'denied', origin: 'http://127.0.0.1:5173',
    browserContextId: targetInfo.browserContextId,
  })
  await page.getByRole('button', { name: 'Record microphone' }).click()
  await expect(page.getByRole('alert')).toContainText('Microphone permission was denied')
})

test('MP3 decoding, corrupted input, backend failure and recovery', async ({ page }) => {
  const python = process.env.SONICSENSE_TEST_PYTHON ?? (process.platform === 'win32' ? resolve('../.venv/Scripts/python.exe') : 'python3')
  const mp3 = execFileSync(python, ['-B', '-c', [
    'import io, sys, soundfile as sf',
    'recording, rate = sf.read(sys.argv[1])',
    'output = io.BytesIO()',
    'sf.write(output, recording, rate, format="MP3", subtype="MPEG_LAYER_III")',
    'sys.stdout.buffer.write(output.getvalue())',
  ].join('\n'), reference])
  await page.goto('/')
  await ready(page)
  await upload(page, Buffer.from('not an audio file'))
  await expect(page.getByRole('alert')).toContainText('could not be decoded')
  const transfer = await page.evaluateHandle(encoded => {
    const drop = new DataTransfer()
    const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0))
    drop.items.add(new File([bytes], 'Speech reference.mp3', { type: 'audio/mpeg' }))
    return drop
  }, mp3.toString('base64'))
  await page.locator('.upload-zone').dispatchEvent('drop', { dataTransfer: transfer })
  await expect(page.getByText('Audio loaded')).toBeVisible()
  await page.route('**/api/v1/predict', route => route.abort('failed'))
  await page.getByRole('button', { name: 'Analyze audio' }).click()
  await expect(page.getByRole('alert')).toContainText('service is unavailable')
  await page.unroute('**/api/v1/predict')
  await page.getByRole('button', { name: 'Analyze audio' }).click()
  await expect(page.getByTestId('score-row')).toHaveCount(8)
})

test('silent audio is rejected by the real inference endpoint', async ({ page }) => {
  const samples = 16000
  const silent = Buffer.alloc(44 + samples * 2)
  silent.write('RIFF', 0)
  silent.writeUInt32LE(silent.length - 8, 4)
  silent.write('WAVEfmt ', 8)
  silent.writeUInt32LE(16, 16)
  silent.writeUInt16LE(1, 20)
  silent.writeUInt16LE(1, 22)
  silent.writeUInt32LE(samples, 24)
  silent.writeUInt32LE(samples * 2, 28)
  silent.writeUInt16LE(2, 32)
  silent.writeUInt16LE(16, 34)
  silent.write('data', 36)
  silent.writeUInt32LE(samples * 2, 40)
  await page.goto('/')
  await ready(page)
  await upload(page, silent, 'Silent audio.wav')
  await page.getByRole('button', { name: 'Analyze audio' }).click()
  await expect(page.getByRole('alert')).toContainText('silent or too quiet')
  await expect(page.getByTestId('score-row')).toHaveCount(0)
  await page.screenshot({ path: resolve(directory, 'unsuitable-audio.png'), fullPage: true, animations: 'disabled' })
})

test('analytics uses saved evaluation and all navigation views work', async ({ page }) => {
  await page.goto('/#analytics')
  await expect(page.getByText('54.17%')).toBeVisible()
  await expect(page.getByText('48.78%')).toBeVisible()
  await expect(page.getByText('52.03%')).toBeVisible()
  await expect(page.getByText('45.83%')).toBeVisible()
  const cell = page.getByRole('button', { name: 'Actual neutral, predicted disgust, 4 clips' })
  await cell.focus()
  await cell.press('Enter')
  await expect(page.getByText('Neutral → Disgust')).toBeVisible()
  await page.screenshot({ path: resolve(directory, 'model-analytics.png'), fullPage: true, animations: 'disabled' })
  await page.getByRole('link', { name: 'How It Works' }).click()
  const features = page.getByRole('button', { name: 'Acoustic features' })
  await features.focus()
  await features.press('Enter')
  await expect(page.getByText('260 acoustic features')).toBeVisible()
  await page.getByRole('link', { name: 'Sample Library' }).click()
  await expect(page.getByRole('heading', { name: 'No approved samples yet' })).toBeVisible()
  await page.getByRole('link', { name: 'About & Limitations' }).click()
  await expect(page.getByRole('heading', { name: 'Recording privacy' })).toBeVisible()
})

test('mobile workspace stays within the viewport and supports keyboard navigation', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/')
  await ready(page)
  await page.keyboard.press('Tab')
  await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page.locator('main')).toBeFocused()
  await upload(page)
  await page.getByRole('button', { name: 'Analyze audio' }).click()
  await expect(page.getByTestId('score-row')).toHaveCount(8)
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  await page.evaluate(() => { (document.activeElement as HTMLElement | null)?.blur(); window.scrollTo(0, 0) })
  await page.screenshot({ path: resolve(directory, 'mobile-analysis.png'), fullPage: true, animations: 'disabled' })
  await page.getByRole('button', { name: 'Open navigation' }).click()
  await page.getByRole('link', { name: 'Model Analytics' }).click()
  await expect(page.getByRole('heading', { name: 'Model Analytics' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  await page.setViewportSize({ width: 820, height: 1180 })
  await expect(page.getByText('54.17%')).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(820)
})
