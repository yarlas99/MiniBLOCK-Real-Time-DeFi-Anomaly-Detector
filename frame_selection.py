"""Phase 1 visual candidate extraction and stable-frame selection."""

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True) # creates a data class that is immutable (frozen) and provides methods like __init__, __repr__, and __eq__ automatically
class CandidateConfig: # this class is used to store configuration parameters for candidate frame selection
    sampling_fps: float = 1.0
    change_threshold: float = 0.12
    stable_window: int = 3
    analysis_width: int = 320
    cache_version: int = 1

# this function generates a unique cache key for a given video file, its duration, and the configuration parameters
def source_cache_key(video, dur, config): 
    video_path = Path(video) # video_path is a Path object from Python’s pathlib
    stat = video_path.stat() # retrieves the file's status information, including size and modification time
    identity = (
        f"{video_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|"
        f"{dur:.3f}|{json.dumps(asdict(config), sort_keys=True)}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def load_candidate_cache(cache_path, cache_key):
    if not cache_path.exists():
        return None
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8")) # reads the cache file and parses it as JSON
    except (json.JSONDecodeError, OSError):
        return None
    if cache.get("cache_key") != cache_key: # checks if the cache key in the file matches the expected cache key; if not, it returns None
        return None
    candidates = cache.get("candidates", [])
    if all(Path(candidate["frame_path"]).exists() for candidate in candidates): # checks if all the frame paths in the cached candidates exist; if they do, it returns the candidates
        return candidates
    return None

# this function samples frames from the video file and selects stable candidates based on the configuration parameters
# it does this by first checking if there is a cached version of the candidates; 
# if not, it uses ffmpeg to extract frames and then analyzes them for stability and quality
# it determines which is stable based on visual change significance and quality, and returns a list of candidate frames
# visual change significance is calculated using the Structural Similarity Index (SSIM) and histogram comparison between consecutive frames
# SSIM means how similar two images are, and histogram comparison measures the distribution of pixel intensities in the images
def sample_video_frames(video, work, dur, config): 
    sample_dir = work / "candidates" / "samples" # creates a directory path for storing sampled frames from the video
    sample_dir.mkdir(parents=True, exist_ok=True)

    cache_path = work / "candidates" / "candidate_cache.json"
    cache_key = source_cache_key(video, dur, config)
    cached = load_candidate_cache(cache_path, cache_key)
    if cached is not None:
        print(f"Loaded {len(cached)} cached visual candidates")
        return cached

    # this loop iterates over all files in the sample_dir that match the pattern "sample_*.jpg" and deletes them to ensure that old frames do not interfere with the new sampling process
    for old_frame in sample_dir.glob("sample_*.jpg"): 
        old_frame.unlink() # unlink removes the file from the filesystem, effectively deleting it

    # this line constructs a string that specifies the video filter parameters for ffmpeg
    # including the desired frames per second (fps) and the width to which the frames should be scaled (analysis_width).
    # The height is set to -2, which tells ffmpeg to automatically calculate the height while maintaining the aspect ratio of the video.
    vf = f"fps={config.sampling_fps:g},scale={config.analysis_width}:-2"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
            "-vf", vf, "-q:v", "3",
            str(sample_dir / "sample_%06d.jpg"),
        ],
        check=True,
    )

    frame_paths = sorted(sample_dir.glob("sample_*.jpg"))
    if not frame_paths:
        raise RuntimeError("FFmpeg did not produce any candidate frames")

    return select_stable_candidates(
        frame_paths, dur, config, cache_path, cache_key
    )


def select_stable_candidates(frame_paths, dur, config, cache_path, cache_key):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Phase 1 frame analysis requires opencv-python-headless."
        ) from exc

    frames = []
    quality = []
    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            continue
        frames.append((frame_path, frame))
        laplacian = cv2.Laplacian(frame, cv2.CV_64F)
        quality.append(min(float(laplacian.var()) / 500.0, 1.0))

    if not frames:
        return []

    change_scores = []

    # this loop iterates over pairs of consecutive frames (left and right) to calculate the visual change significance between them

    for (_, left), (_, right) in zip(frames, frames[1:]):
        left_float = left.astype("float32")
        right_float = right.astype("float32")
        # mathematically gaussian blur means that the image is smoothed by averaging pixel values with a Gaussian kernel, which helps reduce noise and detail in the image
        mu_left = cv2.GaussianBlur(left_float, (11, 11), 1.5) 
        mu_right = cv2.GaussianBlur(right_float, (11, 11), 1.5)
        mu_left_sq = mu_left * mu_left
        mu_right_sq = mu_right * mu_right
        mu_cross = mu_left * mu_right
        sigma_left = cv2.GaussianBlur(left_float * left_float, (11, 11), 1.5) - mu_left_sq
        sigma_right = cv2.GaussianBlur(right_float * right_float, (11, 11), 1.5) - mu_right_sq
        sigma_cross = cv2.GaussianBlur(left_float * right_float, (11, 11), 1.5) - mu_cross
        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2
        ssim_map = ( 
            (2 * mu_cross + c1) * (2 * sigma_cross + c2)
            / ((mu_left_sq + mu_right_sq + c1) * (sigma_left + sigma_right + c2))
        )
        ssim = float(ssim_map.mean())
        left_hist = cv2.calcHist([left], [0], None, [64], [0, 256])
        right_hist = cv2.calcHist([right], [0], None, [64], [0, 256])
        cv2.normalize(left_hist, left_hist)
        cv2.normalize(right_hist, right_hist)
        histogram_distance = cv2.compareHist(
            left_hist, right_hist, cv2.HISTCMP_BHATTACHARYYA
        )
        change = max(1.0 - float(ssim), float(histogram_distance) * 0.35)
        change_scores.append(min(change, 1.0))

    boundaries = [-1]
    boundaries.extend(
        i for i, change in enumerate(change_scores)
        if change >= config.change_threshold
    )
    boundaries.append(len(frames) - 1)

    candidates = []
    for segment_number, (segment_start, segment_end) in enumerate(
        zip(boundaries, boundaries[1:])
    ):
        start = segment_start + 1
        end = segment_end
        if end - start + 1 < config.stable_window:
            continue

        core_start = start + 1
        core_end = end - 1
        if core_start > core_end:
            core_start, core_end = start, end

        segment_changes = change_scores[start:end]
        segment_stability = 1.0 - min(
            1.0,
            sum(segment_changes) / max(len(segment_changes), 1),
        )
        representative = max(
            range(core_start, core_end + 1),
            key=lambda i: quality[i] * 0.65 + segment_stability * 0.35,
        )

        incoming_change = change_scores[start - 1] if start > 0 else 0.0
        outgoing_change = (
            change_scores[end] if end < len(change_scores) else 0.0
        )
        frame_path, _ = frames[representative]
        timestamp = min(representative / config.sampling_fps, dur)
        candidates.append({
            "frame_path": str(frame_path.resolve()),
            "timestamp": round(timestamp, 3),
            "frame_index": representative,
            "segment_number": segment_number,
            "visual_change_significance": round(
                max(incoming_change, outgoing_change), 4
            ),
            "stability": round(segment_stability, 4),
            "quality": round(quality[representative], 4),
        })

    candidates.sort(key=lambda candidate: candidate["timestamp"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({
            "cache_key": cache_key,
            "candidates": candidates,
        }, indent=2),
        encoding="utf-8",
    )
    return candidates


def generate_candidate_frames(video, work, dur, args):
    config = CandidateConfig(
        sampling_fps=args.sample_fps,
        change_threshold=args.change_threshold,
        stable_window=args.stable_window,
        analysis_width=args.analysis_width,
    )
    candidates = sample_video_frames(video, work, dur, config)
    (work / "candidates" / "raw_candidates.json").write_text(
        json.dumps(candidates, indent=2),
        encoding="utf-8",
    )
    (work / "candidates.json").write_text(
        json.dumps(candidates, indent=2),
        encoding="utf-8",
    )
    print(
        f"Visual candidates: {len(candidates)} stable representatives "
        f"(sampled at {config.sampling_fps:g} fps)"
    )
    return candidates
