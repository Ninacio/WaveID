import { ExternalLink, Disc3, Music2 } from "lucide-react"

import type { IdentifyCandidate, IdentifyResponse } from "@/lib/api"
import { Badge } from "@/components/ui/badge"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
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

function CandidateCard({
  candidate,
  rank,
  byName,
}: {
  candidate: IdentifyCandidate
  rank: number
  byName: boolean
}) {
  const pct = Math.round(candidate.score * 100)
  return (
    <Card className="border-border/80">
      <CardHeader className="pb-2">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <CardTitle className="text-base leading-snug">{candidate.title}</CardTitle>
            <CardDescription className="mt-1">{candidate.artist}</CardDescription>
          </div>
          <Badge variant={rank === 0 ? "default" : "secondary"}>#{rank + 1}</Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-3 text-sm">
        <div className="flex flex-wrap gap-2 text-xs text-muted-foreground">
          <span>{byName ? "Same title and artist" : `${pct}% match`}</span>
          {candidate.release && <span>· {candidate.release}</span>}
          {candidate.isrc && <span>· ISRC {candidate.isrc}</span>}
        </div>
        {candidate.links.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {candidate.links.map((link) => (
              <Button key={link.url} variant="outline" size="sm" asChild>
                <a href={link.url} target="_blank" rel="noreferrer">
                  <ExternalLink className="h-3.5 w-3.5" />
                  {linkLabel(link.type)}
                </a>
              </Button>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  )
}

export function IdentifyResults({ result }: { result: IdentifyResponse }) {
  return (
    <div className="space-y-4">
      {result.soundcloud && (
        <Card className="border-primary/20 bg-primary/5">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-base">
              <Music2 className="h-4 w-4 text-primary" />
              SoundCloud source
            </CardTitle>
            <CardDescription>
              {result.soundcloud.title} · {result.soundcloud.artist}
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Button variant="outline" size="sm" asChild>
              <a href={result.soundcloud.permalink_url} target="_blank" rel="noreferrer">
                <ExternalLink className="h-3.5 w-3.5" />
                Open on SoundCloud
              </a>
            </Button>
          </CardContent>
        </Card>
      )}

      <p className="text-sm text-muted-foreground">{result.message}</p>

      {result.candidates.length > 0 ? (
        <div className="space-y-3">
          <div className="flex items-center gap-2 text-sm font-medium">
            <Disc3 className="h-4 w-4" />
            Global matches
          </div>
          {result.candidates.map((c, i) => (
            <CandidateCard
              key={`${c.recording_id ?? c.title}-${i}`}
              candidate={c}
              rank={i}
              byName={result.source_type === "soundcloud_url"}
            />
          ))}
        </div>
      ) : null}
    </div>
  )
}
