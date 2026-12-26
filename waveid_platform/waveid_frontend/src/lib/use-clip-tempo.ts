import { keepPreviousData, useQuery } from "@tanstack/react-query"

import { clipTempo } from "@/lib/clip-tempo"

/** A set changes tempo as it goes, so the beat is read again this often. */
const EVERY_SECONDS = 60
/** Where to read the beat of a whole clip: past the intro. */
const USUAL = 0.3

/** Beats per minute at the part of a clip being listened to; null if it has no beat. */
export function useClipTempo(file: File, heard = 0, duration = 0): number | null {
  const minute = Math.floor(heard / EVERY_SECONDS) * EVERY_SECONDS
  const at = minute && duration ? Math.min(1, minute / duration) : USUAL
  const { data } = useQuery({
    queryKey: ["clip-tempo", file.name, file.size, file.lastModified, at],
    queryFn: () => clipTempo(file, at),
    placeholderData: keepPreviousData,
    staleTime: Infinity,
    retry: false,
  })
  return data ?? null
}
