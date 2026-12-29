import { defineConfig } from '@playwright/test'
import { resolve } from 'node:path'

const speechClip = resolve('../data/Audio_Speech_Actors_01-24/Actor_02/03-01-05-01-01-01-02.wav')

export default defineConfig({
  testDir: './tests',
  fullyParallel: false,
  workers: 1,
  timeout: 30000,
  use: {
    baseURL: 'http://127.0.0.1:5173',
    viewport: { width: 1440, height: 940 },
    channel: 'chrome',
    permissions: ['microphone'],
    launchOptions: { args: ['--use-fake-device-for-media-stream', `--use-file-for-fake-audio-capture=${speechClip}`] },
  },
})
