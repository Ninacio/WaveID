/** The kinds of file the server reads (see ALLOWED_EXTENSIONS in config.py). */
export const ACCEPTED = [".wav", ".mp3", ".m4a", ".au"]
export const KINDS = "WAV, MP3, M4A or AU"

/** For the file picker. Phones sort files by type, and call these recordings all three. */
export const PICKABLE = [...ACCEPTED, "audio/mp4", "audio/m4a", "audio/x-m4a"].join(",")

export function isAudioFile(file: File): boolean {
  return ACCEPTED.some((extension) => file.name.toLowerCase().endsWith(extension))
}
