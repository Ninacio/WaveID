import { useMemo, useRef, useState } from "react"
import { Link } from "react-router-dom"

import { HOUSE_FIGURE, type Ground } from "@/lib/chladni"
import type { Drawing } from "@/lib/page-sand"
import { figureImage, SHAPE } from "@/lib/sand-shapes"
import { FileDropzone } from "@/components/common/file-dropzone"
import { SoundLines } from "@/components/lab/sound-lines"
import { useStation } from "@/components/landing/sand-page"

const LINKS = [
  { to: "/dashboard", name: "Your crate" },
  { to: "/query", name: "Identify" },
  { to: "/catalogue", name: "Catalogue" },
]

/** The house figure, the one in the logo. */
const draw: Drawing = (context, width, height) => {
  const size = Math.min(width, height)
  const image = figureImage(HOUSE_FIGURE, SHAPE, 360)
  context.drawImage(image, (width - size) / 2, (height - size) / 2, size, size)
}

export function Closing({ home, onClip }: { home: Ground; onClip: (file: File) => void }) {
  const section = useRef<HTMLElement>(null)
  const place = useRef<HTMLDivElement>(null)
  const [over, setOver] = useState(false)
  const inks = useMemo(
    () => ({ ground: home, shape: home.sand, accent: home.sand, loose: home.sand }),
    [home]
  )
  useStation({
    place,
    when: section,
    draw,
    inks,
    figure: HOUSE_FIGURE,
    density: 0.5,
    agitation: over ? 1 : 0,
    blur: over ? 1 : 0,
  })

  return (
    <>
      <section ref={section} className="mx-auto max-w-7xl px-5 py-20 sm:px-8 lg:py-28">
        <h2 data-clear className="display w-fit text-5xl sm:text-7xl">
          <SoundLines strikes>Got a clip or a whole set?</SoundLines>
        </h2>
        <FileDropzone
          file={null}
          title="Drop it on the plate"
          onFile={(file) => file && onClip(file)}
          onOver={setOver}
          className="mt-10"
        >
          <div ref={place} className="h-[22rem] sm:h-[30rem]" />
        </FileDropzone>
      </section>
      <footer
        data-clear
        className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 gap-y-3 px-5 pb-10 text-sm sm:px-8"
      >
        <p className="mr-auto">
          The figures are Chladni&apos;s: sand on a vibrating plate settles into one shape for each
          note.
        </p>
        {LINKS.map(({ to, name }) => (
          <Link key={to} to={to} className="font-semibold underline-offset-4 hover:underline">
            {name}
          </Link>
        ))}
        <a
          href="/docs"
          target="_blank"
          rel="noreferrer"
          className="font-semibold underline-offset-4 hover:underline"
        >
          API docs
        </a>
      </footer>
    </>
  )
}
