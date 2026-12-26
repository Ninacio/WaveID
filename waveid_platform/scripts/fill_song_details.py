"""Fill in missing titles and artists of songs that are already in the catalogue.

Uploads read these from the file's own tags. This does the same for songs added before
that. Only empty details are filled, so anything typed in by hand stays.

    python -m scripts.fill_song_details            # show what would change
    python -m scripts.fill_song_details --write    # change it, after copying catalogue.json

Stop the server first, or restart it straight afterwards: it keeps the catalogue in memory
and would write the old details back.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime

from waveid_backend.services import catalogue
from waveid_backend.services.song_details import read_file_details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="save the changes")
    write = parser.parse_args().write

    changed = 0
    for track in catalogue.list_tracks():
        track_id, filename = str(track["track_id"]), str(track["filename"])
        path = catalogue.reference_audio_path(track_id)
        if path is None:
            print(f"{filename}: no stored audio, skipped")
            continue
        found = read_file_details(path, filename)
        details = {"title": found.title, "artist": found.artist, "isrc": found.isrc}
        changed += catalogue.fill_details(track_id, details)
        now = catalogue.get_track(track_id)
        print(f"{filename}\n    title: {now['title'] or '-'}\n    artist: {now['artist'] or '-'}")

    if not write:
        print(f"\n{changed} would change. Run again with --write to save.")
    elif changed:
        saved = catalogue._CATALOGUE_PATH
        copy = saved.with_name(f"catalogue.before-details-{datetime.now():%Y%m%d-%H%M%S}.json")
        shutil.copy2(saved, copy)
        catalogue.save()
        print(f"\n{changed} changed. The old catalogue is in {copy}")
    else:
        print("\nNothing to fill in.")


if __name__ == "__main__":
    main()
