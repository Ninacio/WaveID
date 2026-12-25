"""
Run query evaluation over transformed clips and write a CSV report.

Every clip is scored twice: by the fingerprint ranking alone (``hit_top1``, ``hit_topk``,
``rank``) and after the audio check the app also does (``checked_*``).

Usage:
    python -m scripts.run_evaluation --reference "path/to/ref.wav" --queries-dir "data/query/eval/blues00000_short"
"""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.isolated_index import isolated_index
from waveid_backend.config import (
    AUDIO_CHECK_TOP_K,
    HOP_SECONDS,
    MAX_DURATION_SECONDS,
    MAX_REFERENCE_SECONDS,
    MODEL_VERSION,
    MONO,
    NORMALIZE,
    PEAK_NOMINEES,
    QUERY_TRACK_TOP_K,
    SAMPLE_RATE,
    SEGMENT_SECONDS,
)
from waveid_backend.services import catalogue
from waveid_backend.services import landmarks
from waveid_backend.services.alignment import check_against_audio
from waveid_backend.services.audio_io import load_audio_from_bytes
from waveid_backend.services.catalogue import add_segments, add_track
from waveid_backend.services.confidence import confidence_label
from waveid_backend.services.embedding import extract_embedding
from waveid_backend.services.ranking import match_catalogue
from waveid_backend.services.search import add_reference_embeddings
from waveid_backend.services.segmentation import segment_audio


def ingest_reference(path: Path, model_version: str | None = None) -> str:
    version = model_version or MODEL_VERSION
    contents = path.read_bytes()
    waveform, sr = load_audio_from_bytes(
        contents,
        filename=path.name,
        target_sr=SAMPLE_RATE,
        mono=MONO,
        normalize=NORMALIZE,
        max_duration_seconds=MAX_REFERENCE_SECONDS,
    )
    duration_seconds = float(waveform.size / sr) if sr else 0.0
    track_id = add_track(path.name, duration_seconds, sr, version)
    segments = segment_audio(waveform, sr, SEGMENT_SECONDS, HOP_SECONDS)
    embeddings = [extract_embedding(segment.samples, sr, model_version=version) for segment in segments]
    embedding_ids = add_reference_embeddings(embeddings)
    segment_records = [
        {
            "start_time": segment.start_time,
            "end_time": segment.end_time,
            "embedding_id": embedding_id,
        }
        for segment, embedding_id in zip(segments, embedding_ids)
    ]
    add_segments(track_id, segment_records)
    landmarks.add_track(track_id, waveform, sr)

    catalogue.REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    reference_path = catalogue.REFERENCE_DIR / f"{track_id}{path.suffix.lower()}"
    reference_path.write_bytes(contents)
    return track_id


@dataclass
class QueryResult:
    ranked: list[dict[str, Any]]  # tracks by fingerprint alone, best first
    checked: list[dict[str, Any]]  # the same after the audio check, as in the app
    fit: float | None  # how well the clip fits the top checked track's audio
    label: str  # confidence label the app would show
    start: float | None  # where the clip starts in that track, if it could be placed


def rank_of(track_id: str, matches: list[dict[str, Any]]) -> int | None:
    """Position of a track in a result list, counting from 1."""
    for position, match in enumerate(matches, start=1):
        if str(match["track_id"]) == track_id:
            return position
    return None


def checked_columns(result: QueryResult, track_id: str) -> dict[str, Any]:
    """CSV columns for the result after the audio check."""
    rank = rank_of(track_id, result.checked)
    return {
        "checked_top1": int(rank == 1),
        "checked_topk": int(rank is not None),
        "checked_rank": rank if rank is not None else "",
        "checked_filename": result.checked[0]["filename"] if result.checked else "",
        "audio_fit": f"{result.fit:.4f}" if result.fit is not None else "",
        "confidence_label": result.label,
        "matched_start": f"{result.start:.2f}" if result.start is not None else "",
    }


def query_track(
    path: Path,
    top_k: int,
    max_query_segments: int | None,
    model_version: str | None = None,
) -> QueryResult:
    """
    Run a query clip against the index, with and without the audio check.

    Each query clip is split into segments, each segment is fingerprinted,
    and the results are aggregated at the track level so one score per track
    is returned rather than one score per segment. With ``max_query_segments``,
    the audio check hears only those segments too.
    """
    contents = path.read_bytes()
    waveform, sr = load_audio_from_bytes(
        contents,
        filename=path.name,
        target_sr=SAMPLE_RATE,
        mono=MONO,
        normalize=NORMALIZE,
        max_duration_seconds=MAX_DURATION_SECONDS,
    )
    query_segments = segment_audio(waveform, sr, SEGMENT_SECONDS, HOP_SECONDS)
    # Optionally cap the number of segments to speed up evaluation
    if max_query_segments is not None and max_query_segments > 0:
        query_segments = query_segments[:max_query_segments]
    version = model_version or MODEL_VERSION
    if query_segments:
        segment_embeddings = [extract_embedding(segment.samples, sr, model_version=version) for segment in query_segments]
    else:
        segment_embeddings = [extract_embedding(waveform, sr, model_version=version)]

    times = [(s.start_time, s.end_time) for s in query_segments] or [
        (0.0, waveform.size / sr)
    ]
    nominated = landmarks.nominate(waveform, sr, PEAK_NOMINEES)
    rows = match_catalogue(
        segment_embeddings,
        top_k=max(top_k, AUDIO_CHECK_TOP_K),
        always_keep=AUDIO_CHECK_TOP_K,
        include=nominated,
    )
    heard = waveform[: int(round(times[-1][1] * sr))]
    checked, found = check_against_audio(rows, heard, sr, times, nominated)

    def shown(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [m for i, m in enumerate(matches) if i == 0 or m["is_near"]][:top_k]

    label = "low"
    if checked:
        top = checked[0]
        label = confidence_label(
            top["similarity"],
            top["margin"],
            top["hits"],
            len(segment_embeddings),
            fit=found.score if found else None,
            standout=bool(found and found.standout),
            **(found.cutoffs if found else {}),
        )
    return QueryResult(
        ranked=shown(rows),
        checked=shown(checked),
        fit=found.score if found else None,
        label=label,
        start=found.start if found and found.placed else None,
    )


def parse_transform(stem: str) -> tuple[str, str]:
    """Infer the transform type and severity from a generated filename (e.g. 'track_pitch_p4')."""
    if stem.endswith("_orig"):
        return ("orig", "none")
    for kind in ("compound", "bandpass", "lossy", "pitch", "tempo", "noise", "crop"):
        marker = f"_{kind}_"
        if marker in stem:
            severity = stem.split(marker, 1)[1]
            return (kind, severity)
    return ("unknown", "unknown")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate transformed query clips.")
    parser.add_argument("--reference", required=True, help="Path to reference WAV/MP3.")
    parser.add_argument("--queries-dir", required=True, help="Directory containing transformed WAV queries.")
    parser.add_argument("--output-csv", default="data/index/eval_results.csv", help="CSV output path.")
    parser.add_argument("--top-k", type=int, default=QUERY_TRACK_TOP_K, help="Track-level top-k.")
    parser.add_argument(
        "--max-query-segments",
        type=int,
        default=3,
        help="Cap query segments for faster evaluation; 0 uses the whole clip, as the app does.",
    )
    parser.add_argument(
        "--limit-queries",
        type=int,
        default=None,
        help="Optional maximum number of query files to evaluate.",
    )
    parser.add_argument(
        "--fresh-index",
        action="store_true",
        help="Use a temporary catalogue/index instead of the app's own.",
    )
    parser.add_argument(
        "--model-version",
        choices=["baseline-v1", "contrastive-v1"],
        default=None,
        help="Embedding model: baseline-v1 (MFCC) or contrastive-v1 (CNN). Default from config.",
    )
    args = parser.parse_args()

    reference_path = Path(args.reference)
    queries_dir = Path(args.queries_dir)
    output_csv = Path(args.output_csv)
    if not reference_path.exists():
        print(f"Reference not found: {reference_path}")
        return 1
    if not queries_dir.exists():
        print(f"Queries dir not found: {queries_dir}")
        return 1

    query_files = sorted(queries_dir.glob("*.wav"))
    if args.limit_queries is not None:
        query_files = query_files[: args.limit_queries]
    if not query_files:
        print(f"No WAV files found in: {queries_dir}")
        return 1

    with isolated_index() if args.fresh_index else nullcontext():
        return _evaluate(reference_path, query_files, output_csv, args)


def _evaluate(
    reference_path: Path,
    query_files: list[Path],
    output_csv: Path,
    args: argparse.Namespace,
) -> int:
    model_version = args.model_version
    reference_track_id = ingest_reference(reference_path, model_version=model_version)
    rows: list[dict[str, Any]] = []
    for query_file in query_files:
        result = query_track(
            query_file,
            top_k=max(1, args.top_k),
            max_query_segments=args.max_query_segments,
            model_version=model_version,
        )
        transform, severity = parse_transform(query_file.stem)
        matches = result.ranked
        rank = rank_of(reference_track_id, matches)
        top = matches[0] if matches else {}
        rows.append(
            {
                "query_file": query_file.name,
                "transform": transform,
                "severity": severity,
                "top_track_id": top.get("track_id", ""),
                "top_filename": top.get("filename", ""),
                "top_score": top.get("score", ""),
                "top_hits": top.get("hits", ""),
                "hit_top1": int(rank == 1),
                "hit_topk": int(rank is not None),
                "rank": rank if rank is not None else "",
                "num_matches": len(matches),
                **checked_columns(result, reference_track_id),
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    top1 = sum(int(row["hit_top1"]) for row in rows)
    topk = sum(int(row["hit_topk"]) for row in rows)
    print(f"Reference track id: {reference_track_id}")
    print(f"Queries evaluated: {len(rows)}")
    print(f"Top-1 hits: {top1}/{len(rows)}")
    print(f"Top-{max(1, args.top_k)} hits: {topk}/{len(rows)}")
    checked = sum(int(row["checked_top1"]) for row in rows)
    print(f"Top-1 hits with audio check: {checked}/{len(rows)}")
    print(f"Saved CSV: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
