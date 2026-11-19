"""Phase 3 semantic transcript segmentation."""

import hashlib
import json
import re
from pathlib import Path


SEGMENTATION_SYSTEM = (
    "You turn timestamped transcript chunks into a structured, chronological "
    "how-to document. Use only supplied transcript facts. Reply with JSON only."
)


SEGMENTATION_PROMPT = """Below is a timestamped transcript of a screen recording.
The video is {duration:.0f} seconds long. Each line starts at its timestamp in seconds.

Group related transcript chunks into semantically coherent topics or steps.
Do not preserve every timestamp as a separate section.
Do not select screenshots or invent visual actions.

Return exactly this JSON shape:
{{
  "title": "short title for the process",
  "overview": "1-3 sentence summary",
  "prerequisites": ["optional list of requirements"],
  "sections": [
    {{
      "title": "short descriptive title",
      "text": "clear instructions or explanation from the transcript",
      "start_time": 0,
      "end_time": 0
    }}
  ]
}}

Rules:
- Use only information present in the transcript.
- Merge fragments that belong to the same action or topic.
- Split when the subject, screen state, or action materially changes.
- Preserve chronological order.
- start_time/end_time must come from the supplied transcript range and must not exceed {duration:.0f}.
- Remove filler, repetition, greetings, and unrelated asides.
- Prefer sections of roughly 20-60 seconds, but follow semantic boundaries over a fixed size.

TRANSCRIPT:
{transcript}
"""


def _cache_key(segs, dur, section_duration):
    payload = json.dumps({
        "dur": round(float(dur), 3),
        "section_duration": float(section_duration),
        "segments": segs,
    }, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_segment_cache(work, segs, dur, section_duration):
    cache_path = work / "segmentation_cache.json"
    if not cache_path.exists():
        return None
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if cache.get("cache_key") != _cache_key(segs, dur, section_duration):
        return None
    guide = cache.get("guide")
    return guide if isinstance(guide, dict) else None


def save_segment_cache(work, segs, dur, section_duration, provider, guide):
    cache_key = _cache_key(segs, dur, section_duration)
    cache = {
        "cache_key": cache_key,
        "provider": provider,
        "guide": guide,
    }
    (work / "segmentation_cache.json").write_text(
        json.dumps(cache, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (work / "segmentation.json").write_text(
        json.dumps({
            "title": guide.get("title", "Process Guide"),
            "overview": guide.get("overview", ""),
            "prerequisites": guide.get("prerequisites", []),
            "sections": [
                {
                    "title": step["title"],
                    "text": step["description"],
                    "start_time": step["start_sec"],
                    "end_time": step["end_sec"],
                }
                for step in guide.get("steps", [])
            ],
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _safe_time(value, dur, fallback):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return max(0.0, min(result, dur))


def normalize_guide(parsed, dur):
    """Normalize LLM/new JSON and legacy steps JSON into document-compatible steps."""
    if not isinstance(parsed, dict):
        raise ValueError("Transcript segmentation output must be a JSON object")

    guide = {
        "title": str(parsed.get("title") or "Process Guide").strip(),
        "overview": str(parsed.get("overview") or "").strip(),
        "prerequisites": [
            str(item).strip()
            for item in parsed.get("prerequisites", [])
            if str(item).strip()
        ],
        "steps": [],
    }

    sections = parsed.get("sections")
    if isinstance(sections, list):
        for position, section in enumerate(sections, 1):
            if not isinstance(section, dict):
                continue
            title = str(section.get("title") or f"Section {position}").strip()
            text = str(section.get("text") or "").strip()
            if not text:
                continue
            start = _safe_time(section.get("start_time"), dur, 0.0)
            end = _safe_time(section.get("end_time"), dur, start)
            if end < start:
                start, end = end, start
            guide["steps"].append({
                "title": title,
                "description": text,
                "start_sec": start,
                "end_sec": end,
                "needs_screenshot": False,
            })
        return guide

    legacy_steps = parsed.get("steps")
    if not isinstance(legacy_steps, list):
        return guide

    for position, step in enumerate(legacy_steps, 1):
        if not isinstance(step, dict):
            continue
        description = str(
            step.get("description") or step.get("text") or ""
        ).strip()
        if not description:
            continue
        title = str(step.get("title") or "").strip()
        if not title:
            title = _title_for_text(description)
        start = _safe_time(
            step.get("start_sec", step.get("start_time")),
            dur,
            0.0,
        )
        end = _safe_time(
            step.get("end_sec", step.get("end_time")),
            dur,
            start,
        )
        if end < start:
            start, end = end, start

        normalized = {
            "title": title,
            "description": description,
            "start_sec": start,
            "end_sec": end,
        }

        if "screenshot_sec" in step or "needs_screenshot" in step:
            normalized["needs_screenshot"] = bool(
                step.get("needs_screenshot", False)
            )
            normalized["screenshot_sec"] = _safe_time(
                step.get("screenshot_sec", end),
                dur,
                end,
            )
        else:
            normalized["needs_screenshot"] = False
        guide["steps"].append(normalized)
    return guide


def _title_for_text(text):
    cleaned = re.sub(r"^[\s\d.:\-]+", "", text).strip()
    words = cleaned.split()
    if not words:
        return "Continue"
    title = " ".join(words[:8])
    if len(words) > 8:
        title += "..."
    return title


def fallback_segment_transcript(segs, dur, target_duration=45.0):
    """Simple deterministic grouping based on semantic gap and target duration."""
    if not segs:
        raise ValueError("No timestamped transcript chunks supplied")

    groups = []
    current = []
    current_start = float(segs[0]["t"])

    for index, seg in enumerate(segs):
        start = float(seg["t"])
        previous = segs[index - 1]["t"] if index > 0 else start
        if current:
            elapsed = start - current_start
            gap = start - float(previous)
            if elapsed >= target_duration or gap >= 12.0:
                groups.append(current)
                current = []
                current_start = start
        current.append(seg)
    if current:
        groups.append(current)

    steps = []
    for index, group in enumerate(groups, 1):
        start = float(group[0]["t"])
        end = float(group[-1]["t"])
        text = " ".join(str(item["text"]).strip() for item in group if str(item["text"]).strip())
        if not text:
            continue
        steps.append({
            "title": _title_for_text(text),
            "description": text,
            "start_sec": max(0.0, start),
            "end_sec": min(dur, max(start, end)),
            "needs_screenshot": False,
        })

    return {
        "title": "Process Guide",
        "overview": "",
        "prerequisites": [],
        "steps": steps,
    }
