import { useEffect, useState } from "react"
import { useQuery } from "@tanstack/react-query"

import { queryMix, type MixResponse } from "@/lib/api"

/** Clips at least this long are scanned for more than one song. */
export const MIX_SECONDS = 20

/** Scans a long clip for every song in it; does nothing for a short one, or for a check
 * whose scan is already there. `keep` gets what is known at each step. */
export function useMixScan(
  file: File,
  duration: number,
  saved: MixResponse | undefined,
  keep: ((mix: MixResponse) => void) | undefined
) {
  const [progress, setProgress] = useState<MixResponse>()
  const query = useQuery({
    queryKey: ["query-mix", file.name, file.size, file.lastModified],
    // Taking the signal stops the scan when the results are closed.
    queryFn: ({ signal }) => queryMix(file, signal, setProgress),
    enabled: !saved && duration >= MIX_SECONDS,
    retry: false,
    refetchOnWindowFocus: false,
  })
  const latest = query.data ?? progress
  useEffect(() => {
    if (latest && !saved) keep?.(latest)
  }, [latest, saved, keep])
  if (!saved) return { ...query, progress }
  return {
    ...query,
    progress: undefined,
    data: saved,
    error: null,
    isError: false,
    isPending: false,
    isFetching: false,
    fetchStatus: "idle" as const,
  }
}
