import { useId, useState, type ReactNode } from "react"

import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"

/** On its own, so that what was typed is gone when the dialog closes. */
function Choice({
  typed,
  confirmLabel,
  cancelLabel,
  destructive,
  onConfirm,
}: {
  typed?: string
  confirmLabel: string
  cancelLabel: string
  destructive: boolean
  onConfirm: () => void
}) {
  const field = useId()
  const [text, setText] = useState("")
  const ready = !typed || text.trim().toLowerCase() === typed
  return (
    <>
      {typed && (
        <div className="space-y-1.5">
          <Label htmlFor={field}>Type &ldquo;{typed}&rdquo; to go ahead</Label>
          <Input
            id={field}
            value={text}
            onChange={(event) => setText(event.target.value)}
            autoComplete="off"
            autoCapitalize="none"
            spellCheck={false}
          />
        </div>
      )}
      <DialogFooter>
        <DialogClose asChild>
          <Button variant="outline">{cancelLabel}</Button>
        </DialogClose>
        <DialogClose asChild>
          <Button
            variant={destructive ? "destructive" : "default"}
            disabled={!ready}
            onClick={onConfirm}
          >
            {confirmLabel}
          </Button>
        </DialogClose>
      </DialogFooter>
    </>
  )
}

export function ConfirmDialog({
  trigger,
  title,
  description,
  confirmLabel = "Confirm",
  cancelLabel = "Cancel",
  destructive = false,
  typed,
  onConfirm,
  open,
  onOpenChange,
}: {
  trigger?: ReactNode
  title: string
  description?: string
  confirmLabel?: string
  cancelLabel?: string
  destructive?: boolean
  /** Words that have to be typed first, for something too big to do by a slip. */
  typed?: string
  onConfirm: () => void
  open?: boolean
  onOpenChange?: (open: boolean) => void
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      {trigger && <DialogTrigger asChild>{trigger}</DialogTrigger>}
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          {description && <DialogDescription>{description}</DialogDescription>}
        </DialogHeader>
        <Choice
          typed={typed}
          confirmLabel={confirmLabel}
          cancelLabel={cancelLabel}
          destructive={destructive}
          onConfirm={onConfirm}
        />
      </DialogContent>
    </Dialog>
  )
}
