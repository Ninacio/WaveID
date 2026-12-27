/* Runs beside the page while it listens (see src/lib/microphone.ts). Mixes what the microphone
 * hears down to one channel and hands it over as 16-bit samples, a piece at a time. */

const PIECE = 2048

class Microphone extends AudioWorkletProcessor {
  constructor() {
    super()
    this.piece = new Int16Array(PIECE)
    this.filled = 0
  }

  process([channels]) {
    // Until the microphone is connected there are none.
    if (!channels.length) return true
    for (let i = 0; i < channels[0].length; i++) {
      let sum = 0
      for (const channel of channels) sum += channel[i]
      const sample = Math.max(-1, Math.min(1, sum / channels.length))
      this.piece[this.filled++] = Math.round(sample * 32767)
      if (this.filled === PIECE) {
        this.port.postMessage(this.piece, [this.piece.buffer])
        this.piece = new Int16Array(PIECE)
        this.filled = 0
      }
    }
    return true
  }
}

registerProcessor("microphone", Microphone)
