# Documaker
Turn your Workflows into documents

## Current processing

The CLI accepts a video and timestamped Word transcript and generates a Word how-to
document:

```powershell
python main.py video.mp4 transcript.docx -o howto.docx
```

Phase 1 generates cached visual candidates before transcript processing. Candidates
are sampled once per second by default, compared with SSIM and grayscale histograms,
and filtered into stable visual segments:

```powershell
python main.py video.mp4 transcript.docx --sample-fps 1 --change-threshold 0.12 --stable-window 3
```

Candidate data is written to `work/candidates.json`, low-resolution analysis frames
are retained under `work/candidates/samples/`, and reusable metadata is cached in
`work/candidates/candidate_cache.json`.

## Phase 2 duplicate removal

Stable candidates are grouped using 64-bit perceptual hashes. Frames with a Hamming
distance at or below `--phash-threshold` are treated as near-duplicates; only the
highest-quality representative is retained in each group:

```powershell
python main.py video.mp4 transcript.docx --phash-threshold 8
```

Raw and deduplicated data are available in:

- `work/candidates/raw_candidates.json`
- `work/candidates.json`
- `work/candidates/deduplication.json`
- `work/candidates/dedup_cache.json`

## Phase 3 semantic transcript sections

The LLM now groups timestamped transcript chunks into meaningful topics rather than
treating every timestamp as a separate step. Transcript timestamps remain the source
of truth and sections use `title`, `text`, `start_time`, and `end_time`.

```powershell
py main.py video.mp4 transcript.docx
```

Use local grouping without an API call:

```powershell
py main.py video.mp4 transcript.docx --deterministic-segments --section-duration 45
```

Segmentation output is written to `work/segmentation.json` and reused through
`work/segmentation_cache.json` when the transcript and settings are unchanged.

## Phase 4 screenshot matching

Each semantic section searches candidate frames in its timestamp range plus a
configurable window. Candidates are ranked using temporal proximity, visual change,
stability, quality, and optional OCR/text similarity:

```powershell
py main.py video.mp4 transcript.docx --match-window 5 --match-threshold 0.55
```

OCR is run only for the highest-ranked shortlist (`--match-ocr-limit 3` by default).
Sections with no sufficiently relevant candidate remain text-only.

Important tuning options:

- `--match-change-weight`
- `--match-ocr-weight`
- `--match-temporal-weight`
- `--match-stability-weight`
- `--match-quality-weight`
- `--no-ocr`

Matching reports are written to `work/candidates/matches.json`, OCR is cached in
`work/candidates/ocr_cache.json`, and accepted full-resolution screenshots are stored
under `work/screenshots/`.

## Phase 5 vision fallback

Vision fallback is opt-in and runs only when deterministic scoring is ambiguous:

```powershell
py -3.14 main.py video.mp4 transcript.docx --vision-fallback
```

It sends at most `--vision-limit` shortlisted frames to Azure OpenAI or Anthropic,
requires `--vision-threshold` confidence, and caches decisions under
`work/candidates/matches.json` and `work/candidates/match_cache.json`.

Useful tuning options:

- `--vision-limit`
- `--vision-low-confidence`
- `--vision-margin`
- `--vision-threshold`

## Phase 6 document generation

The Word document is assembled from semantic sections and accepted screenshots.
Rejected matches are omitted so a section can remain text-only. Captions identify
the section and selected timestamp.

Generated document details are written to `work/document_report.json`, including:

- Section count
- Inserted screenshot count
- Text-only section count
- Absolute output path

## Tests

Use Python 3.14 with the project dependencies installed:

```powershell
py -3.14 -m pip install -r requirements.txt
py -3.14 -m unittest discover -s tests -v
```

The synthetic tests cover Phases 1-6 without FFmpeg, sample media, OCR binaries, or
LLM credentials.

## API credentials

Copy your provider's values into the project `.env` file. The application loads
`.env` automatically; values already set in the shell take precedence. Keep real
credentials out of Git. `.env` is ignored, while the checked-in `.env.example`
contains placeholders only.