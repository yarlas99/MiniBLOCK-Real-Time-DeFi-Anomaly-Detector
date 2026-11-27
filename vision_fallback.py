"""Optional Phase 5 vision-model fallback for ambiguous frame matches."""

import base64
import json
import os
from pathlib import Path


def _image_mime_type(path):
    suffix = path.suffix.lower()
    return "image/png" if suffix == ".png" else "image/jpeg"


def _encode_image(path):
    """Encode a single shortlisted frame as a compact data URI."""
    import cv2

    frame_path = Path(path)
    frame = cv2.imread(str(frame_path))
    if frame is None:
        raise RuntimeError(f"Could not read frame for vision matching: {frame_path}")

    height, width = frame.shape[:2]
    max_width = 960
    max_height = 540
    scale = min(max_width / max(width, 1), max_height / max(height, 1), 1.0)
    if scale < 1.0:
        frame = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 88],
    )
    if not ok:
        raise RuntimeError(f"Could not encode frame for vision matching: {frame_path}")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def extract_json(text):
    text = str(text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Vision model did not return JSON")
    return json.loads(text[start:end + 1])


def call_vision_model(section_text, shortlist):
    """Ask Azure OpenAI or Anthropic to choose one frame or null.

    `shortlist` is a list of dictionaries containing
    candidate_timestamp, candidate_frame_path, and score.
    """
    provider = os.environ.get("LLM_PROVIDER") or (
        "azure" if os.environ.get("AZURE_OPENAI_ENDPOINT") 
        else "openai" if os.environ.get("OPENAI_VISION_MODEL")
        else "anthropic"
    )

    prompt = {
        "section": {
            "text": section_text,
        },
        "frame_ids": [
            {
                "id": index,
                "timestamp": candidate["candidate_timestamp"],
            }
            for index, candidate in enumerate(shortlist)
        ],
        "instructions": (
            "Return JSON only. Choose the frame that most clearly illustrates "
            "the described screen activity. The same image may be relevant only "
            "if it visibly matches the section. If none is useful, return null."
        ),
        "response_shape": {
            "frame_id": "integer or null",
            "confidence": "0.0 to 1.0",
            "reason": "short reason",
        },
    }

    image_parts = []
    for index, candidate in enumerate(shortlist):
        image_b64 = _encode_image(candidate["candidate_frame_path"])
        image_parts.append({
            "index": index,
            "mime_type": "image/jpeg",
            "base64": image_b64,
        })

    if provider == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        content = [{
            "type": "text",
            "text": (
                json.dumps(prompt)
                + "\nThe images follow in the exact frame_ids order above."
            ),
        }]

        for image in image_parts:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": (
                        f"data:{image['mime_type']};base64,{image['base64']}"
                    ),
                    "detail": "high",
                },
            })

        response = client.chat.completions.create(
            model=os.environ.get(
                "OPENAI_VISION_MODEL",
                os.environ["OPENAI_MODEL"],
            ),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Compare the screenshot images to the transcript section. "
                        "Choose the best matching frame or null. Return JSON only."
                    ),
                },
                {"role": "user", "content": content},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=300,
        )
        return extract_json(response.choices[0].message.content)


    if provider == "azure":
        from openai import AzureOpenAI

        client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )

        content = [{"type": "text", "text": json.dumps(prompt)}]
        for image in image_parts:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{image['mime_type']};base64,{image['base64']}",
                },
            })
        content.append({
            "type": "text",
            "text": (
                "The images appear in frame_id order. "
                f"Valid frame_id values are 0-{len(shortlist) - 1}, or null."
            ),
        })

        response = client.chat.completions.create(
            model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You judge whether video screenshots illustrate a transcript "
                        "section. Return JSON only."
                    ),
                },
                {"role": "user", "content": content},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=300,
        )
        return extract_json(response.choices[0].message.content)

    import anthropic

    client = anthropic.Anthropic()
    content = [{"type": "text", "text": json.dumps(prompt)}]
    for image in image_parts:
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": image["mime_type"],
                "data": image["base64"],
            },
        })
    content.append({
        "type": "text",
        "text": (
            "The images appear in frame_id order. "
            f"Valid frame_id values are 0-{len(shortlist) - 1}, or null."
        ),
    })

    response = client.messages.create(
        model=os.environ.get(
            "ANTHROPIC_VISION_MODEL",
            os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
        ),
        max_tokens=300,
        system=(
            "You judge whether video screenshots illustrate a transcript section. "
            "Return JSON only."
        ),
        messages=[{"role": "user", "content": content}],
    )
    return extract_json(response.content[0].text)


def is_ambiguous(scored, threshold, low_confidence, margin):
    if not scored:
        return False
    best_score = float(scored[0]["score"])
    second_score = float(scored[1]["score"]) if len(scored) > 1 else -1.0
    return (
        best_score < threshold
        and best_score >= low_confidence
        or len(scored) > 1
        and threshold - margin <= best_score < threshold
        and best_score - second_score <= margin
    )
