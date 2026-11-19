import tempfile
import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from docx import Document

from frame_selection import CandidateConfig, select_stable_candidates
from deduplication import deduplicate_candidates
from transcript_segmentation import (
    fallback_segment_transcript,
    normalize_guide,
)
from relevance_scoring import match_screenshot_sections
from vision_fallback import is_ambiguous
from document_generation import build_section_document, screenshot_caption


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def write_frame(self, name, pixel, width=160, height=100):
        frame_path = self.temp_dir / name
        frame = np.full((height, width), pixel, dtype=np.uint8)
        cv2.rectangle(frame, (15, 15), (145, 85), 255 - pixel, 2)
        cv2.putText(
            frame,
            name,
            (20, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            255,
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(frame_path), frame)
        return frame_path

    def test_phase1_finds_stable_visual_segments(self):
        frames = [
            self.write_frame("sample_000001.jpg", 70),
            self.write_frame("sample_000002.jpg", 70),
            self.write_frame("sample_000003.jpg", 70),
            self.write_frame("sample_000004.jpg", 200),
            self.write_frame("sample_000005.jpg", 200),
            self.write_frame("sample_000006.jpg", 200),
        ]
        cache_path = self.temp_dir / "candidate_cache.json"

        candidates = select_stable_candidates(
            frames,
            dur=6.0,
            config=CandidateConfig(
                sampling_fps=1.0,
                change_threshold=0.12,
                stable_window=2,
                analysis_width=320,
            ),
            cache_path=cache_path,
            cache_key="test-phase1",
        )

        self.assertGreaterEqual(len(candidates), 1)
        self.assertTrue(all(
            0.0 <= candidate["timestamp"] <= 6.0
            for candidate in candidates
        ))
        self.assertTrue(all(
            0.0 <= candidate["stability"] <= 1.0
            for candidate in candidates
        ))
        self.assertTrue(cache_path.exists())

    def test_phase2_deduplicates_near_identical_frames(self):
        first = self.write_frame("phase2_first.jpg", 80)
        duplicate = self.temp_dir / "phase2_duplicate.jpg"
        cv2.imwrite(str(duplicate), cv2.imread(str(first)))
        distinct = self.write_frame("phase2_distinct.jpg", 220)
        candidates = [
            {
                "frame_path": str(first),
                "timestamp": 10.0,
                "visual_change_significance": 0.5,
                "stability": 0.8,
                "quality": 0.9,
            },
            {
                "frame_path": str(duplicate),
                "timestamp": 11.0,
                "visual_change_significance": 0.5,
                "stability": 0.7,
                "quality": 0.8,
            },
            {
                "frame_path": str(distinct),
                "timestamp": 30.0,
                "visual_change_significance": 0.9,
                "stability": 0.9,
                "quality": 0.9,
            },
        ]

        retained = deduplicate_candidates(candidates, self.temp_dir, threshold=8)
        retained_cached = deduplicate_candidates(
            candidates, self.temp_dir, threshold=8
        )

        self.assertLessEqual(len(retained), 2)
        self.assertEqual(len(retained_cached), len(retained))
        self.assertTrue((self.temp_dir / "candidates.json").exists())
        self.assertTrue(
            (self.temp_dir / "candidates" / "deduplication.json").exists()
        )

    def test_phase3_groups_and_normalizes_transcript_sections(self):
        segs = [
            {"t": 0, "text": "Open the settings menu."},
            {"t": 20, "text": "Choose the export option."},
            {"t": 55, "text": "Enter the output file name."},
            {"t": 75, "text": "Select Save."},
        ]

        guide = fallback_segment_transcript(segs, 90, 45)
        normalized = normalize_guide({
            "title": "Export file",
            "sections": [
                {
                    "title": "Save",
                    "text": "Enter a name and select Save.",
                    "start_time": 55,
                    "end_time": 75,
                }
            ],
        }, 90)

        self.assertGreaterEqual(len(guide["steps"]), 2)
        self.assertTrue(all(
            step["needs_screenshot"] is False
            for step in guide["steps"]
        ))
        self.assertEqual(normalized["steps"][0]["start_sec"], 55)
        self.assertEqual(normalized["steps"][0]["end_sec"], 75)
        self.assertEqual(normalized["steps"][0]["needs_screenshot"], False)

    def test_phase4_matches_only_relevant_high_quality_candidates(self):
        candidate = self.write_frame("phase4_export.jpg", 180)
        candidates = [
            {
                "frame_path": str(candidate),
                "timestamp": 12.0,
                "visual_change_significance": 0.8,
                "stability": 0.9,
                "quality": 0.9,
            }
        ]
        guide = {
            "title": "Test",
            "steps": [
                {
                    "title": "Open Export",
                    "description": "Open the export menu.",
                    "start_sec": 10,
                    "end_sec": 12,
                },
                {
                    "title": "Read overview",
                    "description": "Read the overview text.",
                    "start_sec": 40,
                    "end_sec": 42,
                },
            ],
        }
        args = SimpleNamespace(
            match_window=5,
            match_threshold=0.55,
            match_change_weight=0.30,
            match_ocr_weight=0.30,
            match_temporal_weight=0.15,
            match_stability_weight=0.15,
            match_quality_weight=0.10,
            ocr_enabled=False,
            match_ocr_limit=3,
            offset=0,
        )

        def grab_frame(video, timestamp, out_path):
            frame = cv2.imread(str(candidate))
            cv2.imwrite(str(out_path), frame)

        shots = match_screenshot_sections(
            str(self.temp_dir / "video.mp4"),
            guide,
            candidates,
            self.temp_dir,
            dur=100,
            args=args,
            grab_frame=grab_frame,
        )

        self.assertEqual(len(shots), 1)
        self.assertIn(1, shots)
        self.assertNotIn(2, shots)
        self.assertTrue(
            (self.temp_dir / "candidates" / "matches.json").exists()
        )

    def test_phase5_vision_fallback_accepts_ambiguous_confident_choice(self):
        candidate = self.write_frame("phase5_dialog.jpg", 160)
        candidates = [
            {
                "frame_path": str(candidate),
                "timestamp": 12.0,
                "visual_change_significance": 0.5,
                "stability": 0.6,
                "quality": 0.7,
            },
            {
                "frame_path": str(self.write_frame("phase5_loading.jpg", 100)),
                "timestamp": 13.0,
                "visual_change_significance": 0.45,
                "stability": 0.55,
                "quality": 0.65,
            },
        ]
        guide = {
            "title": "Test",
            "steps": [
                {
                    "title": "Open Export",
                    "description": "Open the export dialog.",
                    "start_sec": 10,
                    "end_sec": 12,
                }
            ],
        }
        args = SimpleNamespace(
            match_window=5,
            match_threshold=0.55,
            match_change_weight=0.30,
            match_ocr_weight=0.30,
            match_temporal_weight=0.15,
            match_stability_weight=0.15,
            match_quality_weight=0.10,
            ocr_enabled=False,
            match_ocr_limit=3,
            offset=0,
            vision_fallback=True,
            vision_limit=2,
            vision_low_confidence=0.45,
            vision_margin=0.08,
            vision_threshold=0.65,
        )

        def grab_frame(video, timestamp, out_path):
            frame = cv2.imread(str(candidate))
            cv2.imwrite(str(out_path), frame)

        scored = [
            {"score": 0.50, "candidate_timestamp": 12.0},
            {"score": 0.48, "candidate_timestamp": 13.0},
        ]
        self.assertTrue(is_ambiguous(scored, 0.55, 0.45, 0.08))

        with patch(
            "relevance_scoring.call_vision_model",
            return_value={
                "frame_id": 0,
                "confidence": 0.82,
                "reason": "The export dialog is visible.",
            },
        ):
            shots = match_screenshot_sections(
                str(self.temp_dir / "video.mp4"),
                guide,
                candidates,
                self.temp_dir,
                dur=100,
                args=args,
                grab_frame=grab_frame,
            )

        self.assertEqual(len(shots), 1)
        report = json.loads(
            (self.temp_dir / "candidates" / "matches.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertTrue(report["sections"][0]["vision_used"])

    def test_phase6_generates_document_with_accepted_and_text_only_sections(self):
        candidate = self.write_frame("phase6_export.jpg", 180)
        guide = {
            "title": "Export a document",
            "overview": "Export the current document as a PDF.",
            "prerequisites": ["The source document is open."],
            "steps": [
                {
                    "title": "Open Export",
                    "description": "Open the export menu.",
                    "start_sec": 10,
                    "end_sec": 12,
                    "screenshot_sec": 12,
                },
                {
                    "title": "Review settings",
                    "description": "Review the export settings.",
                    "start_sec": 40,
                    "end_sec": 42,
                },
            ],
        }
        output = self.temp_dir / "phase6.docx"

        result = build_section_document(
            guide,
            {1: candidate},
            output,
        )

        self.assertTrue(output.exists())
        self.assertEqual(result["sections"], 2)
        self.assertEqual(result["screenshots"], 1)
        self.assertEqual(Path(result["path"]), output.resolve())

        rebuilt = Document(str(output))
        all_text = "\n".join(paragraph.text for paragraph in rebuilt.paragraphs)
        self.assertIn("Open Export", all_text)
        self.assertIn("Review settings", all_text)
        self.assertIn("Illustration for Open Export - at 00:12", all_text)


if __name__ == "__main__":
    unittest.main()
