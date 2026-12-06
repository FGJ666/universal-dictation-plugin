"use strict";
(() => {
  class PcmCapture extends AudioWorkletProcessor {
    constructor() {
      super();
      this.buffer = new Float32Array(1024);
      this.filled = 0;
    }
    process(inputs) {
      const channel = inputs[0]?.[0];
      if (!channel) return true;
      let offset = 0;
      while (offset < channel.length) {
        const take = Math.min(1024 - this.filled, channel.length - offset);
        this.buffer.set(channel.subarray(offset, offset + take), this.filled);
        this.filled += take;
        offset += take;
        if (this.filled === 1024) {
          const full = this.buffer;
          this.port.postMessage(full, [full.buffer]);
          this.buffer = new Float32Array(1024);
          this.filled = 0;
        }
      }
      return true;
    }
  }
  registerProcessor("universal-dictation-pcm", PcmCapture);
})();