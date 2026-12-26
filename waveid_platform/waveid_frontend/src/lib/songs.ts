import { useCallback } from "react"
import { useQuery } from "@tanstack/react-query"

import { getCatalogue, type CatalogueTrack } from "@/lib/api"
import { trackName } from "@/lib/format"

/** Results name a song by its ID and file name only; the rest comes from the catalogue. */

type Songs = Map<string, CatalogueTrack>

const maps = new WeakMap<CatalogueTrack[], Songs>()

function byId(tracks: CatalogueTrack[]): Songs {
  let map = maps.get(tracks)
  if (!map) {
    map = new Map(tracks.map((track) => [track.track_id, track]))
    maps.set(tracks, map)
  }
  return map
}

export interface NamedSong {
  name: string
  /** Empty if it isn't known. */
  artist: string
  isrc: string
}

export type NameSong = (id: string | undefined, filename: string) => NamedSong

/** Falls back on the file name for a song that has since been deleted. */
export function useSongNames(): NameSong {
  const { data } = useQuery({ queryKey: ["catalogue"], queryFn: getCatalogue, select: byId })
  return useCallback(
    (id, filename) => {
      const track = id ? data?.get(id) : undefined
      return {
        name: trackName(track ?? { filename }),
        artist: track?.artist ?? "",
        isrc: track?.isrc ?? "",
      }
    },
    [data]
  )
}
