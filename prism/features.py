"""One frozen current-question CLIP encoder for cache creation and routing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def current_question(text: str) -> str:
    return " ".join(str(text).replace("<image>", " ").split())


def training_rows(config: dict) -> list[dict]:
    """Read single-QA manifests; answers never enter a routing feature or ID."""
    rows = []
    for task in config["tasks"]:
        records = json.loads(Path(task["train_file"]).read_text())
        if not isinstance(records, list) or not records:
            raise ValueError("Training annotations must be a nonempty JSON list")
        for index, record in enumerate(records):
            conversation = record.get("conversations")
            if (not isinstance(conversation, list) or len(conversation) != 2
                    or conversation[0].get("from") != "human"
                    or conversation[1].get("from") != "gpt"):
                raise ValueError("Each training row must contain exactly one human question and gpt answer")
            question = current_question(conversation[0]["value"])
            if not question or not str(conversation[1].get("value", "")).strip():
                raise ValueError("Every training QA needs a nonempty question and answer")
            image = record.get("image")
            image_path = (Path(task["image_root"]) / image).resolve() if image else None
            if image_path:
                try:
                    source = image_path.relative_to(Path(config["data_root"])) .as_posix()
                except ValueError as exc:
                    raise ValueError("Image roots must be inside data_root, or supply explicit group_id and an in-root manifest") from exc
                default_group = "image:" + source
            else:
                default_group = "text:" + hashlib.sha256(question.encode()).hexdigest()
            group = str(record.get("group_id") or default_group)
            raw_id = str(record.get("question_id", record.get("id", index)))
            # The ordinal distinguishes repeated caption references without using answer content.
            unit = str(record.get("unit_id") or f"{task['name']}:{raw_id}:{index}")
            rows.append({"task": task["id"], "question": question, "image": str(image_path) if image_path else None,
                         "unit_id": unit, "group_id": group})
    if len({r["unit_id"] for r in rows}) != len(rows):
        raise ValueError("unit_id values must be globally unique")
    return rows


def select_rows(rows: list[dict], per_partition: int = 512) -> list[dict]:
    """Use the core's exact split/sample salts before decoding any image."""
    import numpy as np
    from purelora_plus.cache import identifier, prepare_cache

    count = len(rows)
    dummy = {name: np.ones((count, 1), dtype=np.float32) for name in ("image", "text")}
    dummy.update({name + "_present": np.ones(count, dtype=bool) for name in ("image", "text")})
    for name in ("unit_id", "group_id"):
        dummy[name] = np.asarray([row[name] for row in rows], dtype=str)
    dummy["task"] = np.asarray([row["task"] for row in rows], dtype=np.int64)
    selected = prepare_cache(dummy, per_partition=per_partition)
    lookup = {identifier(row["unit_id"]): row for row in rows}
    return [lookup[bytes(value)] for value in selected["unit_hash"]]


class FrozenCLIPEncoder:
    """CLIP projected image and pooled text vectors, with frozen FP32 weights."""

    def __init__(self, config: dict, device: str = "cpu"):
        import torch
        from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection

        self.device = torch.device(device)
        self.processor = CLIPImageProcessor.from_pretrained(config["routing_tower"], local_files_only=True)
        self.tokenizer = CLIPTokenizer.from_pretrained(config["text_tower"], local_files_only=True)
        self.vision = CLIPVisionModelWithProjection.from_pretrained(config["routing_tower"], local_files_only=True)
        self.text = CLIPTextModel.from_pretrained(config["text_tower"], local_files_only=True)
        self.vision.requires_grad_(False).eval().to(self.device, dtype=torch.float32)
        self.text.requires_grad_(False).eval().to(self.device, dtype=torch.float32)
        self.dimensions = {"image": self.vision.config.projection_dim, "text": self.text.config.hidden_size}

    def __call__(self, question: str, image_path: str | None) -> dict:
        import numpy as np
        import torch
        from PIL import Image

        question = current_question(question)
        result = {name: np.zeros((1, size), dtype=np.float32) for name,size in self.dimensions.items()}
        result.update(image_present=np.asarray([bool(image_path)]), text_present=np.asarray([bool(question)]))
        with torch.no_grad():
            if image_path:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                width, height = image.size
                side = max(width, height)
                canvas = Image.new("RGB", (side, side), tuple(int(v * 255) for v in self.processor.image_mean))
                canvas.paste(image, ((side - width) // 2, (side - height) // 2))
                pixels = self.processor.preprocess(canvas, return_tensors="pt")["pixel_values"].to(self.device)
                result["image"] = self.vision(pixels).image_embeds.float().cpu().numpy()
            if question:
                tokens = self.tokenizer(question, max_length=77, truncation=True,
                                        padding="longest", return_tensors="pt").to(self.device)
                result["text"] = self.text(**tokens).pooler_output.float().cpu().numpy()
        return result


def extract(config: dict, output: Path, *, device: str = "cpu", per_partition: int = 512, encoder=None) -> dict:
    import numpy as np
    from purelora_plus import save_npz

    if output.exists():
        raise FileExistsError(output)
    selected = select_rows(training_rows(config), per_partition)
    encoder = encoder or FrozenCLIPEncoder(config, device)
    encoded = [encoder(row["question"], row["image"]) for row in selected]
    arrays = {name: np.concatenate([value[name] for value in encoded], axis=0)
              for name in ("image", "text", "image_present", "text_present")}
    arrays.update(task=np.asarray([row["task"] for row in selected], dtype=np.int64),
                  unit_id=np.asarray([row["unit_id"] for row in selected], dtype=str),
                  group_id=np.asarray([row["group_id"] for row in selected], dtype=str))
    output.parent.mkdir(parents=True, exist_ok=True)
    save_npz(output, arrays)
    return {"rows": len(selected), "tasks": len(config["tasks"]), "output": str(output),
            "per_partition": per_partition, "question_definition": "current user question; image placeholder removed; whitespace collapsed"}
