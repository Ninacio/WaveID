import { useState } from "react"
import { useMutation } from "@tanstack/react-query"
import { Eye, EyeOff, Loader2 } from "lucide-react"
import { toast } from "sonner"

import { getApiKey, setApiKey, verifyApiKey } from "@/lib/api"
import { PageHeader } from "@/components/common/page-header"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { cn } from "@/lib/utils"

const LIMITS = [
  { name: "File size", value: "150 MB" },
  { name: "Length", value: "60 minutes" },
  { name: "Formats", value: "WAV, MP3, AU" },
  { name: "Compared in", value: "2-second windows" },
]

export function SettingsPage() {
  const [key, setKey] = useState(getApiKey())
  const [reveal, setReveal] = useState(false)
  // Counts failed tests, so the field shakes again on each one.
  const [wrong, setWrong] = useState(0)

  const verify = useMutation({
    mutationFn: (k: string) => verifyApiKey(k),
    onSuccess: (res) => {
      if (res.authenticated) toast.success("This key works.")
      else {
        setWrong((count) => count + 1)
        toast.error("The server doesn't accept this key.")
      }
    },
    onError: (err: Error) => toast.error(err.message),
  })

  const save = () => {
    setApiKey(key.trim())
    toast.success("Key saved.")
  }

  return (
    <div className="space-y-10">
      <PageHeader title="Settings" />

      <section className="grid gap-x-12 gap-y-5 md:grid-cols-[18rem_minmax(0,1fr)]">
        <div className="space-y-2">
          <h2 className="text-xl font-semibold">API key</h2>
          <p className="text-muted-foreground">
            Needed to add, edit or delete songs if your server asks for one. Saved in this browser
            only.
          </p>
        </div>
        <form
          className="max-w-xl space-y-4 rounded-xl bg-card p-5 sm:p-7"
          onSubmit={(event) => {
            event.preventDefault()
            save()
          }}
        >
          <Label htmlFor="api-key">Key</Label>
          <div key={wrong} className={cn("relative", wrong > 0 && "shake")}>
            <Input
              id="api-key"
              type={reveal ? "text" : "password"}
              autoComplete="off"
              value={key}
              onChange={(e) => setKey(e.target.value)}
              placeholder="Enter your WaveID API key"
              className="pr-11"
            />
            <button
              type="button"
              onClick={() => setReveal((r) => !r)}
              className="absolute top-1/2 right-1.5 -translate-y-1/2 rounded-full p-1.5 text-muted-foreground hover:text-foreground"
              aria-label={reveal ? "Hide key" : "Show key"}
            >
              {reveal ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
            </button>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button type="submit">Save key</Button>
            <Button
              type="button"
              variant="secondary"
              onClick={() => verify.mutate(key.trim())}
              disabled={!key.trim() || verify.isPending}
            >
              {verify.isPending && <Loader2 className="animate-spin" />}
              Test key
            </Button>
          </div>
        </form>
      </section>

      <section className="grid gap-x-12 gap-y-5 md:grid-cols-[18rem_minmax(0,1fr)]">
        <div className="space-y-2">
          <h2 className="text-xl font-semibold">Upload limits</h2>
          <p className="text-muted-foreground">The server checks every upload against these.</p>
        </div>
        <dl className="grid max-w-xl grid-cols-2 gap-x-6 gap-y-5">
          {LIMITS.map(({ name, value }) => (
            <div key={name}>
              <dt className="text-muted-foreground">{name}</dt>
              <dd className="text-lg font-semibold">{value}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section className="grid gap-x-12 gap-y-5 md:grid-cols-[18rem_minmax(0,1fr)]">
        <h2 className="text-xl font-semibold">For developers</h2>
        <Button variant="secondary" className="w-fit" asChild>
          <a href="/docs" target="_blank" rel="noreferrer">
            Open the API docs
          </a>
        </Button>
      </section>
    </div>
  )
}
