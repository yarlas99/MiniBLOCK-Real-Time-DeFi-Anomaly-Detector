"""Phase 2 perceptual-hash deduplication for visual candidates."""

import hashlib
import json
from pathlib import Path


def _cache_key(candidates, threshold):
    entries = []
    for candidate in sorted(candidates, key=lambda item: item["timestamp"]):
        path = Path(candidate["frame_path"])
        try:
            # Include file metadata so replacing a frame invalidates its cached hash.
            stat = path.stat()
            identity = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
        except OSError:
            identity = str(path.resolve())
        entries.append(identity)
    return hashlib.sha256(
        (
            "|".join(entries)
            # Threshold and algorithm version both affect duplicate grouping.
            + f"|phash_threshold={threshold}"
            + "|dedup_algorithm=dct-pHash-v1"
        ).encode("utf-8")
    ).hexdigest()


def _load_cache(cache_path, cache_key, candidates):
    if not cache_path.exists():
        return None
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if cache.get("cache_key") != cache_key:
        return None

    indices = cache.get("retained_indices")
    if not isinstance(indices, list):
        return None
    # Cached indices are valid only when they still point into this candidate list.
    if any(index < 0 or index >= len(candidates) for index in indices):
        return None
    if any(not Path(candidates[index]["frame_path"]).exists() for index in indices):
        return None
    return {
        "retained": [dict(candidates[index]) for index in indices],
        "report": cache.get("report"),
    }


def _phash(frame, hash_size=8):
    """Compute a DCT-based 64-bit perceptual hash without imagehash."""
    import cv2
    import numpy as np

    pixels = frame.astype(np.float32)
    dct = cv2.dct(pixels)
    # Low-frequency DCT values represent broad structure and tolerate small
    # brightness, scale, and compression differences.
    low_frequency = dct[:hash_size, :hash_size].copy()
    low_frequency[0, 0] = 0
    median = float(np.median(low_frequency))
    bits = low_frequency >= median
    return sum(1 << index for index, value in enumerate(bits.ravel()) if value)


def _hamming_distance(left, right):
    # A differing bit marks a difference between the two perceptual hashes.
    return (left ^ right).bit_count()


def _candidate_score(candidate):
    # Prefer stable, sharp frames while slightly favoring frames at visual changes.
    stability = float(candidate.get("stability", 0.0))
    quality = float(candidate.get("quality", 0.0))
    change = float(candidate.get("visual_change_significance", 0.0))
    return stability * 0.45 + quality * 0.40 + change * 0.15


def deduplicate_candidates(candidates, work, threshold=8):
    candidate_dir = work / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    cache_path = candidate_dir / "dedup_cache.json"
    cache_key = _cache_key(candidates, threshold)

    cached = _load_cache(cache_path, cache_key, candidates)
    if cached is not None:
        retained = cached["retained"]
        print(f"Loaded {len(retained)} deduplicated candidates from cache")
        cached_report = cached["report"]
        if not isinstance(cached_report, dict):
            cached_report = {
                "threshold": threshold,
                "raw_count": len(candidates),
                "retained_count": len(retained),
                "duplicates_removed": len(candidates) - len(retained),
                "retained": retained,
                "groups": [],
            }
        (candidate_dir / "deduplication.json").write_text(
            json.dumps(cached_report, indent=2),
            encoding="utf-8",
        )
        (work / "candidates.json").write_text(
            json.dumps(retained, indent=2),
            encoding="utf-8",
        )
        return retained

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Phase 2 duplicate removal requires opencv-python-headless."
        ) from exc

    hashes = []
    valid_candidates = []
    for candidate in candidates:
        frame_path = Path(candidate["frame_path"])
        if not frame_path.exists():
            continue
        frame = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            continue
        frame = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
        image_hash = _phash(frame)
        valid_candidates.append(candidate)
        hashes.append(image_hash)

    parent = list(range(len(valid_candidates)))

    def find(index):
        # Path compression makes repeated group lookups efficient.
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    # Group transitively: if A matches B and B matches C, all share one cluster.
    for left in range(len(valid_candidates)):
        for right in range(left):
            if _hamming_distance(hashes[left], hashes[right]) <= threshold:
                union(left, right)

    clustered = {}
    for index in range(len(valid_candidates)):
        root = find(index)
        clustered.setdefault(root, []).append(index)
    clusters = list(clustered.values())

    group_output = []
    retained = []
    for cluster in clusters:
        # Keep the strongest candidate; prefer the earlier frame when scores tie.
        representative_index = max(
            cluster,
            key=lambda index: (
                _candidate_score(valid_candidates[index]),
                -valid_candidates[index]["timestamp"],
            ),
        )
        retained.append(dict(valid_candidates[representative_index]))
        members = []
        for member_index in cluster:
            members.append({
                "timestamp": valid_candidates[member_index]["timestamp"],
                "frame_path": valid_candidates[member_index]["frame_path"],
                "hamming_distance_from_representative": _hamming_distance(
                    hashes[member_index],
                    hashes[representative_index],
                ),
            })
        representative = valid_candidates[representative_index]
        group_output.append({
            "representative": representative,
            "member_count": len(members),
            "members": members,
        })

    retained.sort(key=lambda candidate: candidate["timestamp"])

    group_output.sort(
        key=lambda group: group["representative"]["timestamp"]
    )
    deduplication_report = {
        "threshold": threshold,
        "raw_count": len(candidates),
        "valid_frame_count": len(valid_candidates),
        "retained_count": len(retained),
        "duplicates_removed": len(valid_candidates) - len(retained),
        "retained": retained,
        "groups": group_output,
    }

    candidate_dir.mkdir(parents=True, exist_ok=True)
    (candidate_dir / "deduplication.json").write_text(
        json.dumps(deduplication_report, indent=2),
        encoding="utf-8",
    )
    (work / "candidates.json").write_text(
        json.dumps(retained, indent=2),
        encoding="utf-8",
    )

    candidate_indices = []
    for candidate in retained:
        frame_path = str(Path(candidate["frame_path"]).resolve())
        for index, original in enumerate(candidates):
            if str(Path(original["frame_path"]).resolve()) == frame_path:
                candidate_indices.append(index)
                break
    cache_path.write_text(
        json.dumps({
            "cache_key": cache_key,
            "retained_indices": candidate_indices,
            "report": deduplication_report,
        }, indent=2),
        encoding="utf-8",
    )

    print(
        f"Deduplicated: {len(valid_candidates)} valid candidates -> "
        f"{len(retained)} representatives "
        f"(pHash threshold: {threshold})"
    )
    return retained
