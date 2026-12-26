import { matchBeats } from "@/lib/beat-match"

onmessage = ({ data }: MessageEvent<Parameters<typeof matchBeats>>) => {
  postMessage(matchBeats(...data))
}
