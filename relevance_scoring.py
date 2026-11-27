"""Phase 4 matching of deduplicated candidate frames to semantic sections."""

import hashlib
import json
import re
import os
from pathlib import Path

from vision_fallback import call_vision_model, is_ambiguous


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "how", "in", "into", "is", "it", "of", "on", "or", "our", "the", "then",
    "this", "to", "up", "we", "with", "you", "your",
}


def _cache_key(video, guide, candidates, args):
    payload = json.dumps({
        "video_path": str(Path(video).resolve()),
        "guide": guide,
        "candidates": [
            {
                key: candidate.get(key)
                for key in (
                    "frame_path", "timestamp", "visual_change_significance",
                    "stability", "quality",
                )
            }
            for candidate in candidates
        ],
        "window": args.match_window,
        "threshold": args.match_threshold,
        "weights": {
            "change": args.match_change_weight,
            "ocr": args.match_ocr_weight,
            "temporal": args.match_temporal_weight,
            "stability": args.match_stability_weight,
            "quality": args.match_quality_weight,
        },
        "ocr": args.ocr_enabled,
        "offset": args.offset,
        "vision_fallback": getattr(args, "vision_fallback", False),
        "vision_limit": getattr(args, "vision_limit", 2),
        "vision_low_confidence": getattr(args, "vision_low_confidence", 0.45),
        "vision_margin": getattr(args, "vision_margin", 0.08),
        "vision_threshold": getattr(args, "vision_threshold", 0.65),
        "vision_provider": ( os.environ.get("LLM_PROVIDER") or ("azure" if os.environ.get("AZURE_OPENAI_ENDPOINT") 
                                                                else "openai" if os.environ.get("OPENAI_API_KEY")
                                                                else "anthropic"
                                                                )
                                                                ),
        "vision_model": (
                            os.environ.get("OPENAI_VISION_MODEL")
                            or os.environ.get("OPENAI_MODEL")
                            if os.environ.get("LLM_PROVIDER") == "openai"
                            else os.environ.get("AZURE_OPENAI_DEPLOYMENT")
                            if os.environ.get("LLM_PROVIDER") == "azure"
                            else os.environ.get(
                                "ANTHROPIC_VISION_MODEL",
                                os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
                            )
),


    }, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_cache(cache_path, cache_key):
    if not cache_path.exists():
        return None
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if cache.get("cache_key") != cache_key:
        return None
    return cache


def _tokens(text):
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return {word for word in words if len(word) >= 3 and word not in STOP_WORDS}


def _token_overlap(left, right):
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = left_tokens & right_tokens
    return len(intersection) / max(len(left_tokens), len(right_tokens))


def _load_ocr_cache(work):
    path = work / "candidates" / "ocr_cache.json"
    if not path.exists():
        return path, {}
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
        return path, cache if isinstance(cache, dict) else {}
    except (json.JSONDecodeError, OSError):
        return path, {}


def _extract_ocr(frame_path):
    try:
        import cv2
        import pytesseract
    except ImportError:
        return ""

    frame = cv2.imread(str(frame_path))
    if frame is None:
        return ""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    try:
        return " ".join(pytesseract.image_to_string(gray, timeout=10).split())
    except Exception:
        return ""


def _temporal_score(timestamp, start, end, window):
    if start <= timestamp <= end:
        return 1.0
    distance = start - timestamp if timestamp < start else timestamp - end
    return max(0.0, 1.0 - distance / max(window, 0.1))


def _provisional_score(candidate, section_text, start, end, window, weights):
    timestamp = float(candidate["timestamp"])
    return (
        weights["temporal"] * _temporal_score(timestamp, start, end, window)
        + weights["change"] * float(candidate.get("visual_change_significance", 0.0))
        + weights["stability"] * float(candidate.get("stability", 0.0))
        + weights["quality"] * float(candidate.get("quality", 0.0))
    )


def _weighted_score(
    candidate,
    section_text,
    start,
    end,
    window,
    weights,
    ocr_text,
):
    timestamp = float(candidate["timestamp"])
    temporal = _temporal_score(timestamp, start, end, window)
    ocr_similarity = _token_overlap(section_text, ocr_text)
    return {
        "score": (
            weights["change"] * float(candidate.get("visual_change_significance", 0.0))
            + weights["ocr"] * ocr_similarity
            + weights["temporal"] * temporal
            + weights["stability"] * float(candidate.get("stability", 0.0))
            + weights["quality"] * float(candidate.get("quality", 0.0))
        ),
        "temporal": temporal,
        "ocr_similarity": ocr_similarity,
        "ocr_text": ocr_text,
    }


def match_screenshot_sections(
    video,
    guide,
    candidates,
    work,
    dur,
    args,
    grab_frame,
):
    candidate_dir = work / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    report_path = candidate_dir / "matches.json"
    cache_path = candidate_dir / "match_cache.json"
    cache_key = _cache_key(video, guide, candidates, args)

    cached = _load_cache(cache_path, cache_key)
    if cached is not None:
        shots = {}
        for match in cached.get("sections", []):
            frame_path = match.get("selected_frame_path")
            section_index = match.get("section_index")
            if (
                section_index is not None
                and frame_path
                and Path(frame_path).exists()
            ):
                shots[section_index] = Path(frame_path)
        if report_path.exists():
            print(
                f"Loaded section-frame matches for "
                f"{len(shots)} of {len(guide['steps'])} sections"
            )
        return shots

    weights = {
        "change": args.match_change_weight,
        "ocr": args.match_ocr_weight,
        "temporal": args.match_temporal_weight,
        "stability": args.match_stability_weight,
        "quality": args.match_quality_weight,
    }
    weight_total = sum(weights.values())
    if weight_total <= 0:
        raise RuntimeError("Screenshot matching weights must have a positive sum")
    weights = {name: value / weight_total for name, value in weights.items()}

    ocr_path, ocr_cache = _load_ocr_cache(work)
    ocr_changed = False
    selected_paths = set()
    shots = {}
    section_reports = []
    screenshots_dir = work / "screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    for section_index, step in enumerate(guide["steps"], 1):
        section_text = f"{step.get('title', '')} {step.get('description', '')}"
        start = max(
            0.0,
            min(dur, float(step.get("start_sec", 0.0)) + args.offset),
        )
        end = max(
            0.0,
            min(dur, float(step.get("end_sec", start)) + args.offset),
        )
        if end < start:
            start, end = end, start

        search_start = max(0.0, start - args.match_window)
        search_end = min(dur, end + args.match_window)
        nearby = [
            candidate
            for candidate in candidates
            if search_start <= float(candidate["timestamp"]) <= search_end
        ]

        ranked = []
        for candidate in nearby:
            provisional = _provisional_score(
                candidate,
                section_text,
                start,
                end,
                args.match_window,
                weights,
            )
            ranked.append((provisional, candidate))
        ranked.sort(
            key=lambda item: (
                item[0],
                float(item[1].get("quality", 0.0)),
                float(item[1].get("stability", 0.0)),
                -abs(
                    float(item[1]["timestamp"])
                    - ((start + end) / 2.0)
                ),
            ),
            reverse=True,
        )

        shortlist = ranked[:args.match_ocr_limit]
        scored = []
        for provisional, candidate in shortlist:
            frame_path = Path(candidate["frame_path"])
            ocr_text = ""
            if args.ocr_enabled:
                cache_key_frame = str(frame_path.resolve())
                if cache_key_frame not in ocr_cache:
                    ocr_text = _extract_ocr(frame_path)
                    ocr_cache[cache_key_frame] = ocr_text
                    ocr_changed = True
                else:
                    ocr_text = str(ocr_cache[cache_key_frame])

            details = _weighted_score(
                candidate,
                section_text,
                start,
                end,
                args.match_window,
                weights,
                ocr_text,
            )
            details.update({
                "candidate_timestamp": float(candidate["timestamp"]),
                "candidate_frame_path": str(frame_path.resolve()),
                "provisional_score": provisional,
            })
            scored.append(details)

        scored.sort(
            key=lambda item: (
                item["score"],
                item["ocr_similarity"],
                item["temporal"],
            ),
            reverse=True,
        )

        selected = None
        if scored:
            best = scored[0]
            candidate_path = best["candidate_frame_path"]
            vision_used = False
            vision_result = None

            if (
                getattr(args, "vision_fallback", False)
                and candidate_path not in selected_paths
                and is_ambiguous(
                    scored,
                    args.match_threshold,
                    getattr(args, "vision_low_confidence", 0.45),
                    getattr(args, "vision_margin", 0.08),
                )
            ):
                vision_used = True
                vision_shortlist = scored[:getattr(args, "vision_limit", 2)]
                try:
                    vision_result = call_vision_model(
                        section_text,
                        vision_shortlist,
                    )
                    frame_id = vision_result.get("frame_id")
                    confidence = float(vision_result.get("confidence", 0.0))
                    if (
                        isinstance(frame_id, int)
                        and 0 <= frame_id < len(vision_shortlist)
                        and confidence >= getattr(
                            args, "vision_threshold", 0.65
                        )
                    ):
                        best = vision_shortlist[frame_id]
                        candidate_path = best["candidate_frame_path"]
                        best["vision_confidence"] = confidence
                        best["vision_reason"] = str(
                            vision_result.get("reason", "")
                        )
                except Exception as exc:
                    vision_result = {
                        "frame_id": None,
                        "confidence": 0.0,
                        "reason": f"Vision fallback failed: {exc}",
                    }

            if (
                (
                    not vision_used
                    and best["score"] >= args.match_threshold
                )
                or (
                    vision_used
                    and vision_result is not None
                    and isinstance(vision_result.get("frame_id"), int)
                    and float(vision_result.get("confidence", 0.0))
                    >= getattr(args, "vision_threshold", 0.65)
                    and candidate_path not in selected_paths
                )
            ):
                selected_timestamp = best["candidate_timestamp"]
                selected_path = screenshots_dir / f"step_{section_index:02d}.jpg"
                try:
                    grab_frame(
                        str(video),
                        max(0.0, min(float(selected_timestamp), dur - 0.1)),
                        selected_path,
                    )
                    if selected_path.exists():
                        selected = best
                        selected["selected_frame_path"] = str(selected_path.resolve())
                        selected["selected_timestamp"] = selected_timestamp
                        selected_paths.add(candidate_path)
                        shots[section_index] = selected_path
                        step["screenshot_sec"] = selected_timestamp
                        step["needs_screenshot"] = True
                    else:
                        selected = None
                except Exception as exc:
                    selected = None
                    best["extraction_error"] = str(exc)

        section_reports.append({
            "section_index": section_index,
            "title": step.get("title", ""),
            "text": section_text.strip(),
            "start_time": start,
            "end_time": end,
            "candidate_count": len(nearby),
            "ranked_candidates": scored,
            "vision_used": (
                vision_used if "vision_used" in locals() else False
            ),
            "vision_result": (
                vision_result if "vision_result" in locals() else None
            ),
            "selected": selected,
            "selected_frame_path": (
                selected["selected_frame_path"] if selected else None
            ),
        })

    if ocr_changed:
        ocr_path.write_text(
            json.dumps(ocr_cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    report = {
        "cache_key": cache_key,
        "window_seconds": args.match_window,
        "threshold": args.match_threshold,
        "weights": weights,
        "ocr_enabled": args.ocr_enabled,
        "sections_with_screenshots": len(shots),
        "sections": section_reports,
    }
    cache_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (candidate_dir / "matches.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Matched screenshots: {len(shots)} of {len(guide['steps'])} sections"
    )
    return shots
