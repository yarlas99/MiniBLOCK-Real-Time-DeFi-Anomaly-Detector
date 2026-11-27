#!/usr/bin/env python3
"""
Video + Word transcript  ->  step-by-step how-to document (.docx) with screenshots.

Usage:
    python main.py video.mp4 transcript.docx -o howto.docx

    LLM provider (auto-detected, or set LLM_PROVIDER=azure|openai|anthropic):
    Azure OpenAI : AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY,
                   AZURE_OPENAI_DEPLOYMENT  (optional: AZURE_OPENAI_API_VERSION)
    OpenAI       : OPENAI_API_KEY, OPENAI_MODEL
                   (optional: OPENAI_VISION_MODEL)
    Anthropic    : ANTHROPIC_API_KEY  (optional: ANTHROPIC_MODEL)

Requires ffmpeg + ffprobe on PATH.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.shared import Inches
from docx.table import Table
from docx.text.paragraph import Paragraph
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"), override=False)

from frame_selection import generate_candidate_frames
from deduplication import deduplicate_candidates
from transcript_segmentation import (
    SEGMENTATION_PROMPT,
    SEGMENTATION_SYSTEM,
    fallback_segment_transcript,
    load_segment_cache,
    normalize_guide,
    save_segment_cache,
)
from relevance_scoring import match_screenshot_sections
from document_generation import build_section_document

# Matches 0:05, 12:34, 1:02:03
TS = re.compile(r"(?<!\d)(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?!\d)")


# ----------------------------------------------------------------- transcript
def to_sec(m):
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def read_transcript(path):
    """Parse a .docx transcript into [{'t': seconds, 'text': str}, ...].

    Tolerant of Teams-style ("0:05 Speaker" then text on next line),
    "[00:05] text", and "Speaker  0:05" layouts, including tables.
    """
    doc = Document(path)
    lines = []
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            text = Paragraph(child, doc).text.strip()
            if text:
                lines.append(text)
        elif child.tag.endswith("}tbl"):
            for row in Table(child, doc).rows:
                cells = []
                for c in row.cells:
                    t = c.text.strip()
                    if t and t not in cells:
                        cells.append(t)
                if cells:
                    lines.append("  ".join(cells))

    segs = []
    for line in lines:
        m = TS.search(line)
        if m and m.start() < 60:
            rest = (line[: m.start()] + " " + line[m.end():]).strip(" -\u2013\u2014:[]()\t")
            segs.append({"t": to_sec(m), "text": rest})
        elif segs:
            segs[-1]["text"] = (segs[-1]["text"] + " " + line).strip()
    if not segs:
        sys.exit("Could not find any timestamps in the transcript. "
                 "Open it and check the format (expected things like 0:05 or 00:01:30).")
    return segs


def fmt(sec):
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


# ------------------------------------------------------------------------ LLM
SYSTEM = SEGMENTATION_SYSTEM

PROMPT = SEGMENTATION_PROMPT


def call_llm(prompt):
    provider = os.environ.get("LLM_PROVIDER") or (
                "azure" if os.environ.get("AZURE_OPENAI_ENDPOINT")
                else "openai" if os.environ.get("OPENAI_API_KEY")
                else "anthropic"
                )

    if provider == "azure":
        from openai import AzureOpenAI

        client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )
        r = client.chat.completions.create(
            model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        return r.choices[0].message.content
    
    if provider == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

        response = client.chat.completions.create(
            model=os.environ["OPENAI_MODEL"],
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        return response.choices[0].message.content


    



    import anthropic

    client = anthropic.Anthropic()
    r = client.messages.create(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        max_tokens=4000,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return r.content[0].text


def extract_json(text):
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b == -1:
        raise ValueError("No JSON found in model output:\n" + text[:500])
    return json.loads(text[a : b + 1])


# ---------------------------------------------------------------------- video
def video_duration(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", video],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def grab_frame(video, sec, out_path):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{sec:.2f}", "-i", video,
         "-frames:v", "1", "-q:v", "2", str(out_path)],
        check=True,
    )


# ------------------------------------------------------------------- document
def build_docx(guide, shots, out_path):
    return build_section_document(guide, shots, out_path)


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("transcript", help=".docx transcript with timestamps")
    ap.add_argument("-o", "--out", default="howto.docx")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="seconds added to every screenshot time (tune if shots are early/late)")
    ap.add_argument("--sample-fps", type=float, default=1.0,
                    help="candidate frame sampling rate (default: 1 frame per second)")
    ap.add_argument("--change-threshold", type=float, default=0.12,
                    help="visual change threshold for separating stable segments (default: 0.12)")
    ap.add_argument("--stable-window", type=int, default=3,
                    help="minimum consecutive sampled frames for a stable segment (default: 3)")
    ap.add_argument("--analysis-width", type=int, default=320,
                    help="frame width used for visual analysis (default: 320)")
    ap.add_argument("--phash-threshold", type=int, default=8,
                    help="pHash Hamming distance used to merge near-identical frames (0-64, default: 8)")
    ap.add_argument("--section-duration", type=float, default=45.0,
                    help="target duration for deterministic transcript sections (default: 45 seconds)")
    ap.add_argument("--deterministic-segments", action="store_true",
                    help="group transcript chunks locally without an LLM")
    ap.add_argument("--match-window", type=float, default=5.0,
                    help="seconds searched before and after each section (default: 5)")
    ap.add_argument("--match-threshold", type=float, default=0.55,
                    help="minimum screenshot relevance score (0-1, default: 0.55)")
    ap.add_argument("--match-change-weight", type=float, default=0.30,
                    help="weight for visual change significance")
    ap.add_argument("--match-ocr-weight", type=float, default=0.30,
                    help="weight for OCR/transcript text similarity")
    ap.add_argument("--match-temporal-weight", type=float, default=0.15,
                    help="weight for temporal proximity")
    ap.add_argument("--match-stability-weight", type=float, default=0.15,
                    help="weight for frame stability")
    ap.add_argument("--match-quality-weight", type=float, default=0.10,
                    help="weight for frame quality")
    ocr_group = ap.add_mutually_exclusive_group()
    ocr_group.add_argument("--ocr-enabled", dest="ocr_enabled", action="store_true",
                           help="enable OCR on the shortlist")
    ocr_group.add_argument("--no-ocr", dest="ocr_enabled", action="store_false",
                           help="disable OCR")
    ap.set_defaults(ocr_enabled=True)
    ap.add_argument("--match-ocr-limit", type=int, default=3,
                    help="maximum candidates receiving OCR per section (default: 3)")
    ap.add_argument("--vision-fallback", action="store_true",
                    help="use a vision model only for ambiguous deterministic matches")
    ap.add_argument("--vision-limit", type=int, default=2,
                    help="maximum frames sent to the vision model per section (default: 2)")
    ap.add_argument("--vision-low-confidence", type=float, default=0.45,
                    help="lowest deterministic score eligible for vision fallback")
    ap.add_argument("--vision-margin", type=float, default=0.08,
                    help="score margin used to classify an ambiguous top candidate")
    ap.add_argument("--vision-threshold", type=float, default=0.65,
                    help="minimum vision confidence required to accept a frame")
    ap.add_argument("--prompt-only", action="store_true",
                    help="no API call: write work/prompt.txt to paste into any chat (e.g. free claude.ai)")
    ap.add_argument("--steps", metavar="JSON",
                    help="no API call: use a steps JSON file (e.g. the chat's answer saved as steps.json)")
    args = ap.parse_args()

    work = Path("work")
    work.mkdir(exist_ok=True)

    segs = read_transcript(args.transcript)
    dur = video_duration(args.video)
    print(f"Transcript: {len(segs)} segments | video: {dur:.0f}s")

    if args.sample_fps <= 0:
        sys.exit("--sample-fps must be greater than 0")
    if not 0 <= args.change_threshold <= 1:
        sys.exit("--change-threshold must be between 0 and 1")
    if args.stable_window < 2:
        sys.exit("--stable-window must be at least 2")
    if args.analysis_width < 64:
        sys.exit("--analysis-width must be at least 64")
    if not 0 <= args.phash_threshold <= 64:
        sys.exit("--phash-threshold must be between 0 and 64")
    if args.section_duration < 5:
        sys.exit("--section-duration must be at least 5 seconds")
    if args.match_window < 0:
        sys.exit("--match-window must be at least 0")
    if not 0 <= args.match_threshold <= 1:
        sys.exit("--match-threshold must be between 0 and 1")
    if args.match_ocr_limit < 1:
        sys.exit("--match-ocr-limit must be at least 1")
    if args.vision_limit < 1:
        sys.exit("--vision-limit must be at least 1")
    if not 0 <= args.vision_low_confidence <= 1:
        sys.exit("--vision-low-confidence must be between 0 and 1")
    if not 0 <= args.vision_margin <= 1:
        sys.exit("--vision-margin must be between 0 and 1")
    if not 0 <= args.vision_threshold <= 1:
        sys.exit("--vision-threshold must be between 0 and 1")
    match_weights = (
        args.match_change_weight,
        args.match_ocr_weight,
        args.match_temporal_weight,
        args.match_stability_weight,
        args.match_quality_weight,
    )
    if any(weight < 0 for weight in match_weights) or sum(match_weights) <= 0:
        sys.exit("Screenshot matching weights must be non-negative and have a positive sum")

    raw_candidates = generate_candidate_frames(args.video, work, dur, args)
    candidates = deduplicate_candidates(
        raw_candidates,
        work,
        args.phash_threshold,
    )

    transcript_text = "\n".join(f"[{s['t']}s] {s['text']}" for s in segs)
    prompt = PROMPT.format(duration=dur, transcript=transcript_text)

    if args.prompt_only:
        (work / "prompt.txt").write_text(SYSTEM + "\n\n" + prompt, encoding="utf-8")
        print("Wrote work/prompt.txt. Paste it into a chat, save the JSON reply as steps.json, "
              "then rerun with --steps steps.json")
        return

    if args.steps:
        guide = extract_json(Path(args.steps).read_text(encoding="utf-8"))
        guide = normalize_guide(guide, dur)
        print(f"Loaded {len(guide['steps'])} steps from {args.steps} (no API call)")
    elif args.deterministic_segments:
        guide = fallback_segment_transcript(segs, dur, args.section_duration)
        save_segment_cache(work, segs, dur, args.section_duration, "deterministic", guide)
        print(
            f"Grouped transcript into {len(guide['steps'])} deterministic sections "
            "(no API call)"
        )
    else:
        cached = load_segment_cache(work, segs, dur, args.section_duration)
        if cached is not None:
            guide = normalize_guide(cached, dur)
            print(
                f"Loaded {len(guide['steps'])} semantically grouped sections "
                "(cached)"
            )
        else:
            raw = call_llm(prompt)
            parsed = extract_json(raw)
            guide = normalize_guide(parsed, dur)
            save_segment_cache(work, segs, dur, args.section_duration, "llm", guide)
            (work / "steps.json").write_text(
                json.dumps(guide, indent=2),
                encoding="utf-8",
            )
            print(
                f"LLM produced {len(guide['steps'])} semantically grouped sections "
                "(saved work/steps.json)"
            )

    for step in guide["steps"]:
        step["needs_screenshot"] = False

    shots = match_screenshot_sections(
        args.video,
        guide,
        candidates,
        work,
        dur,
        args,
        grab_frame,
    )

    document_result = build_docx(guide, shots, args.out)
    document_report = {
        "sections": document_result["sections"],
        "screenshots": document_result["screenshots"],
        "text_only_sections": (
            document_result["sections"] - document_result["screenshots"]
        ),
        "output_path": document_result["path"],
    }
    (work / "document_report.json").write_text(
        json.dumps(document_report, indent=2),
        encoding="utf-8",
    )
    print(
        f"Done -> {args.out} "
        f"({document_result['screenshots']} screenshots, "
        f"{document_report['text_only_sections']} text-only sections)"
    )


if __name__ == "__main__":
    main()