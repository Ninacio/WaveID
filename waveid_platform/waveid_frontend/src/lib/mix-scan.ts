import { useState } from "react"
import { useQuery } from "@tanstack/react-query"

import { queryMix, type MixResponse } from "@/lib/api"

/** Clips at least this long are scanned for more than one song. */
const MIX_SECONDS = 20

/** Scans a long clip for every song in it; does nothing for a short one. */
export function useMixScan(file: File, duration: number) {
  const [progress, setProgress] = useState<MixResponse>()
  const query = useQuery({
    queryKey: ["query-mix", file.name, file.size, file.lastModified],
    // Taking the signal stops the scan when the results are closed.
    queryFn: ({ signal }) => queryMix(file, signal, setProgress),
    enabled: duration >= MIX_SECONDS,
    retry: false,
    refetchOnWindowFocus: false,
  })
  return { ...query, progress }
}
