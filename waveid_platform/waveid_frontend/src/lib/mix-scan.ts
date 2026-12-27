import { useEffect, useState } from "react"
import { useQuery } from "@tanstack/react-query"

import { queryMix, type MixResponse, type QueryResponse } from "@/lib/api"
import { needsScan } from "@/lib/scan-length"

/** Scans a clip for every song in it, unless it is short and has its answer, or its scan is
 * already there. `keep` gets what is known at each step. */
export function useMixScan(
  file: File,
  result: QueryResponse | null,
  saved: MixResponse | undefined,
  keep: ((mix: MixResponse) => void) | undefined
) {
  const [progress, setProgress] = useState<MixResponse>()
  const query = useQuery({
    queryKey: ["query-mix", file.name, file.size, file.lastModified],
    // Taking the signal stops the scan when the results are closed.
    queryFn: ({ signal }) => queryMix(file, signal, setProgress),
    enabled: !saved && !!result && needsScan(result.query_duration, result.confidence_label),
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
