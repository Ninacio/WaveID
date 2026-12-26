import { ExternalLink } from "lucide-react"

import type { IdentifyCandidate, IdentifyResponse } from "@/lib/api"
import { Print } from "@/components/lab/print"
import { Button } from "@/components/ui/button"

const LINK_LABELS: Record<string, string> = {
  spotify: "Spotify",
  soundcloud: "SoundCloud",
  apple_music: "Apple Music",
  youtube: "YouTube",
  deezer: "Deezer",
  tidal: "Tidal",
}

function linkLabel(type: string): string {
  return LINK_LABELS[type] ?? type.replace(/_/g, " ")
}

function Candidate({ candidate, byName }: { candidate: IdentifyCandidate; byName: boolean }) {
  const facts = [
    byName ? "Same title and artist" : `${Math.round(candidate.score * 100)}% match`,
    candidate.release,
    candidate.isrc && `ISRC ${candidate.isrc}`,
  ].filter(Boolean)
  return (
    <li className="flex gap-4 py-4">
      <Print id={candidate.recording_id ?? candidate.title} resolution={128} className="w-16" />
      <div className="min-w-0 space-y-2">
        <div>
          <p className="text-lg leading-snug font-semibold">{candidate.title}</p>
          <p>{candidate.artist}</p>
          <p className="text-sm text-muted-foreground">{facts.join(", ")}</p>
        </div>
        {candidate.links.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {candidate.links.map((link) => (
              <Button key={link.url} variant="secondary" size="sm" asChild>
                <a href={link.url} target="_blank" rel="noreferrer">
                  <ExternalLink />
                  {linkLabel(link.type)}
                </a>
              </Button>
            ))}
          </div>
        )}
      </div>
    </li>
  )
}

export function IdentifyResults({ result }: { result: IdentifyResponse }) {
  return (
    <div className="space-y-3">
      {result.soundcloud && (
        <p>
          Looked up{" "}
          <a
            href={result.soundcloud.permalink_url}
            target="_blank"
            rel="noreferrer"
            className="font-semibold underline underline-offset-4"
          >
            {result.soundcloud.title}
          </a>{" "}
          by {result.soundcloud.artist}.
        </p>
      )}
      <p className="text-muted-foreground">{result.message}</p>
      {result.candidates.length > 0 && (
        <ol className="divide-y divide-border">
          {result.candidates.map((candidate, index) => (
            <Candidate
              key={`${candidate.recording_id ?? candidate.title}-${index}`}
              candidate={candidate}
              byName={result.source_type === "soundcloud_url"}
            />
          ))}
        </ol>
      )}
    </div>
  )
}
