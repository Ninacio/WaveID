import { useQuery } from "@tanstack/react-query"

import { queryMix } from "@/lib/api"

/** Clips at least this long are scanned for more than one song. */
const MIX_SECONDS = 20

/** Scans a long clip for every song in it; does nothing for a short one. */
export function useMixScan(file: File, duration: number) {
  return useQuery({
    queryKey: ["query-mix", file.name, file.size, file.lastModified],
    queryFn: () => queryMix(file),
    enabled: duration >= MIX_SECONDS,
    retry: false,
    refetchOnWindowFocus: false,
  })
}
