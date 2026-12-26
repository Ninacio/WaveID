import { useQuery } from "@tanstack/react-query"

import { cn } from "@/lib/utils"
import { getHealth } from "@/lib/api"

export function HealthPill() {
  const { data, isError, isLoading } = useQuery({
    queryKey: ["health"],
    queryFn: getHealth,
    refetchInterval: 30_000,
    retry: false,
  })

  const ok = !isError && data?.status === "ok"
  const label = isLoading ? "Checking the server" : ok ? "Server online" : "Server offline"

  return (
    <span
      className="flex items-center gap-2 text-sm text-muted-foreground"
      role="status"
      title={label}
    >
      <span
        className={cn(
          "size-2 rounded-full transition-colors",
          isLoading ? "bg-muted-foreground" : ok ? "bg-signal" : "bg-destructive"
        )}
      />
      {/* Only a problem needs words on a small screen. */}
      <span className={cn(ok || isLoading ? "sr-only xl:not-sr-only" : "text-destructive")}>
        {label}
      </span>
    </span>
  )
}
