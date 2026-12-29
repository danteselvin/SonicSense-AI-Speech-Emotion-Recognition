class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.position = 0
    this.buffer = new Float32Array(2048)
    this.port.onmessage = ({ data }) => {
      if (data === 'finish') {
        this.flush()
        this.port.postMessage(null)
      }
    }
  }

  flush() {
    if (!this.position) return
    const output = this.buffer.slice(0, this.position)
    this.port.postMessage(output, [output.buffer])
    this.position = 0
  }

  process(inputs) {
    const input = inputs[0][0]
    if (input) {
      for (const sample of input) {
        this.buffer[this.position++] = sample
        if (this.position === this.buffer.length) this.flush()
      }
    }
    return true
  }
}

registerProcessor('pcm-capture', PcmCapture)
