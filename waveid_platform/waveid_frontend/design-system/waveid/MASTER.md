# WaveID design system: Sound Lab

In 1787 Ernst Chladni put sand on a brass plate, drew a violin bow along its edge, and
watched the sand settle into a figure. Each note had its own. That is the picture WaveID is
built on: a sound, however it is played, settles into something you can recognise.

## Ideas to keep

- **Every track has a figure and a plate colour.** Both are picked from its ID
  (`src/lib/chladni.ts`), so a track looks the same in the crate, the catalogue, a verdict
  and a mix. They are decoration: never say they are computed from the audio, and always
  show the name beside them.
- **The sand shows certainty.** High confidence lies still, medium shifts, low never settles.
- **The page is the plate during a search.** An avatar in headphones, made of sand, stands in
  front and nods at the clip's own tempo. Behind it the sand of the whole page jumps on the
  beat and tries one track's figure after another. When a song turns up, the avatar lifts its
  head, that song's colour runs over the page and the sand settles into its figure, then
  listening goes on. A sure answer keeps the colour, down to the end of the headline area.
  Sand keeps off the avatar and off text. The tempo is never shown as a number.
- **The avatar wears what it hears.** The shells of its headphones
  show the figure of the song being tried and then of the song found, cut from the
  same figure as its sleeve. Two different cups mean two songs that play at once. Each result has
  its own posture (`Mood` in `src/lib/listener.ts`): head up and a bigger nod when sure, head
  tilted and a cup pressed closer when it might be the song, one cup slipped off when nothing
  matches. Then the cups show the clip's own figure, never the closest song's. It has no face,
  hair or name.
- **Two songs at once get a moment of their own.** The first is shown as soon as it is found.
  When another turns up under it, the avatar starts, turns to its other cup and presses it
  closer while the first song stays on the page. Then the second takes over the page, and last
  both are shown together: the page splits into their two colours with the avatar on the seam,
  and one record lies between two sleeves. "Beat" and "Vocals" stand over the names only when
  the check is sure of them. A clip of just two such songs ends like this; a longer set goes on.
- **It lifts a hand only to press a cup:** when it notices a second song, and while a match only
  "might be" right. The arm is as plain and round as the rest of it: one soft limb out of the
  shoulder, with a mitten for a hand and no separate fingers, and its outer edge mirrors the
  other shoulder. It folds up from the shoulder and elbow, sets off gently and settles softly,
  and hangs back into the side of the body afterwards; it never slides in as a loose hand. The
  mitten holds the cup from behind so that the figure stays clear. With reduced motion the hand
  is simply there for a "might be". It is on the Identify page only, never in the logo.
- **The avatar is known by its outline.** It wears thickly padded headphones with large cups, and
  leans in with its chin over its chest. They have to look worn: the band follows the head closely
  and slims towards the cups; a solid cushion sits on each ear and a rounded shell closes over it.
  The figure lies on the outside of the shell, so don't turn the cups to the front to show it.
  The head shows it: to music it turns from side to side every eight beats and tilts every four,
  and without music it rests half turned. It stands in for whatever is missing: an empty
  crate, a song that isn't there, a slip without a match. The logo stays the logo. Only while a
  clip is being listened to does the avatar take its place in the browser tab (`public/listening.svg`), with
  plain cups, because a figure turns to mud at that size.
- **Sound is opt-in.** A check is silent until someone turns sound on, and remembers it. Then
  the clip plays, the avatar nods on its beats, and a find goes over to the original and back at
  the same moment of the music. The original takes the clip's tempo, the clip runs on unheard
  underneath, and both changes wait for a note to hide them. Never cut, pause or jump between the
  two. The last song of a check doesn't go back: it plays on for about 30 seconds, past the end of
  the clip if need be, and fades out slowly. A song that begins within ten seconds is waited for. To reach any other, the clip is mixed
  into it like a DJ would: on the beat, at one tempo, over about four seconds, with only one bass
  at a time. Without a clear beat it is a long, soft fade. Never ask a player to jump to a time in
  an MP3: browsers land seconds away and don't know it, so give it the file from there on. Only go
  over for a sure or likely match, and always say which of the two is playing.
- **The plate can listen.** "Listen" on the plate for clips records through the microphone, and the
  sand there jumps to the room. Its loudness is measured against the loudest lately, so quiet music
  moves the sand as well. The recording becomes a WAV and goes on like any other clip. For one song
  it checks the latest part every few seconds and stops by itself, but only at a sure answer: never
  name a song on the plate before that. For a DJ set it goes on until it is stopped. It searches
  the catalogue, so never say it knows any song. If the microphone can't be used, the plate says why
  and what to do, and on a phone it leads to the secure page. Keep it apart from "Listen along", which plays the sound of a check.
- **Every match can be heard.** Each song found has its part of the clip above the same part of
  the reference, to play together or one at a time. In a mix they open from the list, one at a
  time, and the first is open.
- **A check can be reopened.** Each has its own address and opens again with everything it found.
  The list of past checks sums up its songs: how many, which, and how many at each confidence.
- **The home page shows a check, it doesn't describe one.** The same avatar listens at the top.
  Asked to, it hears each song bent, and the real matcher names it from the three seconds played
  so far. Then the headline takes the song's name, its colour runs over the page and the original
  carries on from the same moment. The headline is as wide and as high as the song was stretched
  and shifted. The sections below follow whichever song was last bent.
- **The home page is one plate.** One layer of sand stays in the window while the page scrolls
  over it. The grains that form the avatar pour into the shape of each section in turn: the clip
  and the songs, the windows, the shortlist, the search, the song's figure, a heap for each result
  and last the figure in the logo. The page takes a section's plate colour once the reader stays
  there: it runs out from the shape over two seconds, one colour at a time, and the words change
  as it reaches them. The first three steps of the method share a colour.
- **The plates are the colour.** Every other page stays plain around them.

## Colour

Tokens live in `src/index.css`.

| Token | Light | Dark | Use |
| --- | --- | --- | --- |
| `background` | `#f2f4fc` | `#0f1033` | Page |
| `foreground` | `#15143a` | `#eef0ff` | Text |
| `primary` | `#1f3dff` cobalt | `#ffc629` brass | Main action, current page |
| `brass`, `ink` | `#ffc629`, `#15143a` | same | Brand; the same in both themes |
| `signal`, `accent`, `destructive` | | | Confidence and errors, nothing else |

The eight plate colours are `GROUNDS` in `src/lib/chladni.ts`. Each comes with the one sand
colour that reads on it; use them as pairs.

## Type

- **Anybody** for headings (`display`). Its width axis is the point: letters stretch and
  squeeze like the audio does. `display-narrow` is the condensed cut.
- **Instrument Sans** for everything else, with tabular figures.
- Sentence case. No all-caps labels, no monospace, no small heading above a heading.

## Motion

- Motion answers something: a drag, a drop, a result, a sound playing. On the home page the
  headline stretches once and the avatar sways while it waits; everything else follows the scroll.
- `swap-in` for a word or number that changes in place, `page-in` for a new page, `shake` for
  a rejected key. Springs for anything that is picked up or slides.
- A sure or likely match has the song's name as its headline. A weak one doesn't: it would
  read as an answer. Never show the embedding similarity as a percentage, because songs that
  differ score over 90%.
- Reduced motion shows the finished state: sand already settled, sleeves already out. Sand asks
  `useStillSand`, which also covers the fader in Settings at "Still".

## Pieces

| Piece | File |
| --- | --- |
| Live plate | `components/lab/plate.tsx` (engine in `lib/sand.ts`) |
| Avatar on a page of sand | `components/query/stage.tsx` (`lib/listener.ts`, `lib/backdrop.ts`, beat in `lib/tempo.ts`) |
| Avatar by itself, on empty pages | `components/lab/avatar.tsx`, `components/common/empty-state.tsx` |
| Show at the top of the home page | `components/landing/hero.tsx` (`lib/showcase.ts`) |
| Listening through the microphone | `components/common/file-dropzone.tsx` (`lib/use-microphone.ts`, `lib/keep-listening.ts`, `lib/microphone.ts`, `public/microphone.js`) |
| Sound during a check | `components/query/listen-button.tsx` (`lib/listen-along.ts`, `lib/line-up.ts`, `lib/loudness.ts`, `lib/beat.ts`) |
| Still figure | `components/lab/print.tsx` |
| Record | `components/lab/vinyl.tsx` |
| Timeline of a set, to play from | `components/query/set-timeline.tsx` (`lib/set-player.ts`) |
| Tracklist to copy or save | `components/query/tracklist-export.tsx` (`lib/tracklist.ts`) |
| How much of a clip each song covers | `lib/coverage.ts`, shown by `components/query/mix-songs.tsx`, the slip and the exports |
| Match slip to save or send | `components/query/match-slip.tsx` (what it says in `lib/slip.ts`, drawn by `lib/draw-slip.ts`) |
| Sand that carries a find | `lib/flying-sand.ts`, sent from `components/query/verdict-view.tsx` |
| Song in the headline, beside its sleeve | `components/query/song-headline.tsx` |
| Record crate | `components/lab/crate.tsx`, `lib/open-song.ts` |
| Headline cut into sound lines | `components/lab/sound-lines.tsx`, `lib/line-sound.ts` |
| Slider drawn as sound | `components/lab/wave-slider.tsx` |
| Upright fader and level meter | `components/lab/fader.tsx` |
| Mixing desk in Settings | `pages/settings.tsx`, `components/settings/strips.tsx` |
| Volume and sand movement | `lib/preferences.ts` |
| Sliding choice | `components/lab/segmented.tsx` |
| Sand behind the home page | `components/landing/sand-page.tsx` (engine in `lib/page-sand.ts`, shapes in `lib/sand-shapes.ts`) |

## The crate

Records stand one behind another, newest in front. Drag or swipe sideways, press one further back,
use the arrow keys or the colour strip, and the front one tips over onto the pile. Only the
records near the front are drawn, so the whole catalogue fits. Scrolling down the page never
flips. The name has a fixed space, so the buttons stay under the pointer. While a song plays,
flipping on plays the next one.

The record in front opens into its song's page: sleeve, vinyl and name move there and back, by a
view transition between elements marked `data-travels` (`lib/open-song.ts`). They have to be laid
out in the first render, because frames and observers wait while the page changes. The crate
remembers which record was in front. With reduced motion, records change and pages open at once.

## The desk in Settings

Settings is a mixing desk under a plate. Each control has a strip, and picking one up gives the
sand that control's figure (`lib/desk-figures.ts`). The sand then answers: it jumps as loud as the
volume's note, beats as hard as the sand fader says, scatters when checks are cleared or a key is
tried, settles into the logo's figure for a right key and never settles for a wrong one. Only put
things there that change the app.

- Everything the app plays goes through `audioOutput`, so one volume covers it. The level is read
  before the volume: sand and headlines move as much to a quiet app. While the app is muted, a
  small speaker in the top bar says so and leads here.
- `sandStrength` scales every jump of the sand and the avatar's nod. It is 1 in the middle, as
  designed. At 0 the sand is drawn where it ends up, as with reduced motion.
- The theme follows the computer until someone picks light or dark.

## Headlines cut into sound lines

While a song plays, the big letters that name it are cut into lines. Each line follows one part
of the sound, bass at the bottom and treble at the top, and moves by how far that part stands out
from the last second or so. In silence the letters are whole. It is for the name of what is heard,
never for labels or small text. A line moves a tenth of the letter size at most, or narrow names
get hard to read.

A section heading on the home page, and a song that was just found, swing once as they arrive.
Reduced motion keeps every headline whole. `SoundLines` goes inside the heading and any link,
because its content is drawn once per line; the copies are hidden from anything that reads the page.

## Sand that carries a find

When a check finds a song, sand leaves the avatar and comes down as the figure on its sleeve, and
as its block and row in the list if those are in or near the window. It flies once for each find,
for under two seconds, and keeps off the words where there is room. The name and the confidence never wait for it.
Grains bound for the list are partly in the plate's colour, because the sand's own can be hard to
see there. A check that is opened again has no flight, and neither has reduced motion.

## The match slip

Every finished check prints a paper slip, once its slot is on screen; a check that is opened again
has it already. It is one canvas drawing, so what is on the page is what gets saved or sent, and it
stays white in both themes. It says no more than the results do: a weak match names no song in the
headline, and a scan that was stopped says how far it got. The picture is shown as a `data:` address
because the server's security headers allow no `blob:` images. The paper comes out in one steady
feed, after the song's colour has run over the page. Nothing slow may happen while it moves: the
copy to save or send is drawn once it is out.

## Sand on the home page

A section gives the sand a shape with `useStation`: where it goes, when it forms, its colours and
a function that draws it on a canvas. White is the first ink, red the second, and the more
see-through a part is, the less sand it gets. Mark anything to be read with `data-clear`: loose
sand and grains on their way keep off it. Text and buttons take the page's colours from the
usual tokens, so never give them fixed ones. Shapes are worked out ahead of time while the page
is idle, and nothing runs once the sand lies still. With reduced motion each shape is simply there.

## The bench on the home page

`src/lib/bench.ts` bends a clip of one of four songs and finds it again from its samples
alone, in a worker. `src/lib/bench-songs.ts` names the songs. Their audio comes from the
catalogue when the page opens: never add it to the repository. Without them, three
synthesised tunes stand in. The four have plate colours of their own on the home page, because
two tracks can get the same colour from their IDs. It is a small version of the audio check with the app's cut-offs
(0.55 and 0.45). It really matches, so don't replace it with a canned animation, and don't
quote its results as the app's.
