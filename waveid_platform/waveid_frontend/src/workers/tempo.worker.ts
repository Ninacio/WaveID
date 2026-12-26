import { tempo } from "@/lib/tempo"

onmessage = ({ data }: MessageEvent<Float32Array>) => postMessage(tempo(data))
