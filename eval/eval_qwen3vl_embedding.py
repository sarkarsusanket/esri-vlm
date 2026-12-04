"""
Evaluate Qwen/Qwen3-VL-Embedding-2B on the same benchmarks as eval/eval.py.

This reuses the exact metric definitions from eval/eval.py (copied here to avoid
importing the training stack, which forces CUDA_VISIBLE_DEVICES="1,2").
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import io
import json
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLPreTrainedModel,
    Qwen3VLConfig,
)
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from transformers.modeling_outputs import ModelOutput
from qwen_vl_utils.vision_process import process_vision_info

BENCHMARK_ROOT = r"E:\Data\vlm\eval"

MAX_LENGTH = 8192
IMAGE_FACTOR = 32
MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_PIXELS = 1800 * IMAGE_FACTOR * IMAGE_FACTOR
DEFAULT_INSTRUCTION = "Represent the user's input."


# ==========================================
# Qwen3-VL Embedding model
# ==========================================

@dataclass
class Qwen3VLForEmbeddingOutput(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    attention_mask: Optional[torch.Tensor] = None


class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
    _checkpoint_conversion_mapping = {}
    accepts_loss_kwargs = False
    config: Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_image_features(self, pixel_values, image_grid_thw=None):
        return self.model.get_image_features(pixel_values, image_grid_thw)

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        cache_position=None,
        logits_to_keep=0,
        **kwargs,
    ):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )
        return Qwen3VLForEmbeddingOutput(
            last_hidden_state=outputs.last_hidden_state,
            attention_mask=attention_mask,
        )


class Qwen3VLEmbedder:
    def __init__(self, model_name_or_path: str, max_length: int = MAX_LENGTH,
                 min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS,
                 default_instruction: str = DEFAULT_INSTRUCTION, **kwargs):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.max_length = max_length
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.default_instruction = default_instruction

        self.model = Qwen3VLForEmbedding.from_pretrained(
            model_name_or_path, trust_remote_code=True, **kwargs
        ).to(device)
        self.processor = Qwen3VLProcessor.from_pretrained(
            model_name_or_path, padding_side="right"
        )
        self.model.eval()

    def _format_model_input(self, text=None, image=None, instruction=None):
        if instruction:
            instruction = instruction.strip()
            if instruction and not unicodedata.category(instruction[-1]).startswith("P"):
                instruction = instruction + "."

        content = []
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": instruction or self.default_instruction}]},
            {"role": "user", "content": content},
        ]

        texts = [] if text is None else ([text] if isinstance(text, str) else text)
        images = [] if image is None else ([image] if not isinstance(image, list) else image)

        if not texts and not images:
            content.append({"type": "text", "text": "NULL"})
            return conversation

        for img in images:
            if isinstance(img, Image.Image):
                image_content = img
            elif isinstance(img, str):
                image_content = img if img.startswith(("http://", "https://")) else "file://" + img
            else:
                raise TypeError(f"Unrecognized image type: {type(img)}")
            if image_content:
                content.append({
                    "type": "image",
                    "image": image_content,
                    "min_pixels": self.min_pixels,
                    "max_pixels": self.max_pixels,
                })

        for txt in texts:
            content.append({"type": "text", "text": txt})

        return conversation

    def _preprocess_inputs(self, conversations):
        text = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False
        )
        images, video_inputs, video_kwargs = process_vision_info(
            conversations, image_patch_size=16,
            return_video_metadata=True, return_video_kwargs=True,
        )
        if video_inputs is not None:
            videos, video_metadata = zip(*video_inputs)
            videos, video_metadata = list(videos), list(video_metadata)
        else:
            videos, video_metadata = None, None

        inputs = self.processor(
            text=text, images=images, videos=videos, video_metadata=video_metadata,
            truncation=True, max_length=self.max_length, padding=True,
            do_resize=False, return_tensors="pt", **video_kwargs,
        )
        return inputs

    @staticmethod
    def _pooling_last(hidden_state, attention_mask):
        flipped = attention_mask.flip(dims=[1])
        last_one_positions = flipped.argmax(dim=1)
        col = attention_mask.shape[1] - last_one_positions - 1
        row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
        return hidden_state[row, col]

    @torch.no_grad()
    def process(self, inputs: List[Dict[str, Any]], normalize: bool = True) -> torch.Tensor:
        conversations = [
            self._format_model_input(
                text=ele.get("text"),
                image=ele.get("image"),
                instruction=ele.get("instruction"),
            )
            for ele in inputs
        ]
        processed = self._preprocess_inputs(conversations)
        processed = {k: v.to(self.model.device) for k, v in processed.items()}
        outputs = self.model(**processed)
        embeddings = self._pooling_last(outputs.last_hidden_state, outputs.attention_mask)
        if normalize:
            embeddings = F.normalize(embeddings, p=2, dim=-1)
        return embeddings


# ==========================================
# Datasets (PIL images, no ImageNet transform)
# ==========================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


class ImageFolderPIL:
    def __init__(self, root: str):
        self.root = Path(root)
        self.class_names = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        self.samples: List[Tuple[Path, str]] = []
        for cls_name in self.class_names:
            for p in sorted((self.root / cls_name).iterdir()):
                if p.suffix.lower() in IMG_EXTS:
                    self.samples.append((p, cls_name))

    def __len__(self):
        return len(self.samples)

    def get_image(self, idx):
        path, cls_name = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224))
        return img, self.class_to_idx[cls_name]


class ParquetCaptionPIL:
    def __init__(self, parquet_path: str):
        self.df = pd.read_parquet(parquet_path)

    def __len__(self):
        return len(self.df)

    def get_item(self, idx):
        row = self.df.iloc[idx]
        caption = str(row["caption"])
        try:
            img = Image.open(io.BytesIO(row["image"])).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224))
        return img, caption


# ==========================================
# Metrics (identical to eval/eval.py)
# ==========================================

def compute_retrieval_metrics(sim_matrix: np.ndarray, is_1to1: bool = False, img_labels: np.ndarray = None):
    n_text, n_img = sim_matrix.shape

    t2i_r1, t2i_r5, t2i_r10 = 0.0, 0.0, 0.0
    for i in range(n_text):
        ranks = np.argsort(-sim_matrix[i, :])
        matched = (ranks == i) if is_1to1 else (img_labels[ranks] == i)
        hit_ranks = np.where(matched)[0]
        if len(hit_ranks) > 0:
            first_hit = hit_ranks[0]
            if first_hit < 1: t2i_r1 += 1.0
            if first_hit < 5: t2i_r5 += 1.0
            if first_hit < 10: t2i_r10 += 1.0

    t2i_res = {
        "T2I_R@1": t2i_r1 / n_text,
        "T2I_R@5": t2i_r5 / n_text,
        "T2I_R@10": t2i_r10 / n_text,
    }

    i2t_r1, i2t_r5, i2t_r10 = 0.0, 0.0, 0.0
    for j in range(n_img):
        ranks = np.argsort(-sim_matrix[:, j])
        matched = (ranks == j) if is_1to1 else (ranks == img_labels[j])
        hit_ranks = np.where(matched)[0]
        if len(hit_ranks) > 0:
            first_hit = hit_ranks[0]
            if first_hit < 1: i2t_r1 += 1.0
            if first_hit < 5: i2t_r5 += 1.0
            if first_hit < 10: i2t_r10 += 1.0

    i2t_res = {
        "I2T_R@1": i2t_r1 / n_img,
        "I2T_R@5": i2t_r5 / n_img,
        "I2T_R@10": i2t_r10 / n_img,
    }
    return {**t2i_res, **i2t_res}


def compute_classification_accuracy(sim_matrix: np.ndarray, img_labels: np.ndarray) -> Dict[str, float]:
    logits = sim_matrix.T
    probs = F.softmax(torch.tensor(logits), dim=-1).numpy()

    top1_correct = 0
    top5_correct = 0
    n_samples = len(img_labels)

    for i in range(n_samples):
        ranking = np.argsort(-probs[i])
        target = img_labels[i]
        if target == ranking[0]:
            top1_correct += 1
        if target in ranking[:5]:
            top5_correct += 1

    return {
        "Acc@1": top1_correct / n_samples,
        "Acc@5": top5_correct / n_samples,
    }


def evaluate_mrl_metrics(txt_emb_full, img_emb_full, mrl_dims, is_1to1, img_labels=None, evaluate_cls=False):
    mrl_results = {}
    max_dim = txt_emb_full.shape[1]
    for dim in mrl_dims:
        if dim > max_dim:
            continue
        txt_sub = txt_emb_full[:, :dim]
        img_sub = img_emb_full[:, :dim]
        txt_sub = txt_sub / np.linalg.norm(txt_sub, axis=-1, keepdims=True)
        img_sub = img_sub / np.linalg.norm(img_sub, axis=-1, keepdims=True)
        sim_matrix = txt_sub @ img_sub.T
        dim_res = compute_retrieval_metrics(sim_matrix, is_1to1=is_1to1, img_labels=img_labels)
        if evaluate_cls and img_labels is not None:
            dim_res.update(compute_classification_accuracy(sim_matrix, img_labels))
        mrl_results[dim] = dim_res
    return mrl_results


# ==========================================
# Encoding helpers
# ==========================================

def encode_images(embedder, dataset, batch_size, desc="images", limit=None):
    n = len(dataset) if limit is None else min(limit, len(dataset))
    all_emb, all_labels = [], []
    for start in tqdm(range(0, n, batch_size), desc=desc):
        idxs = list(range(start, min(start + batch_size, n)))
        batch_imgs, batch_labels = [], []
        for i in idxs:
            img, label = dataset.get_image(i)
            batch_imgs.append(img)
            batch_labels.append(label)
        try:
            emb = embedder.process([{"image": im} for im in batch_imgs])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            emb_chunks = []
            for im in batch_imgs:
                emb_chunks.append(embedder.process([{"image": im}]))
            emb = torch.cat(emb_chunks, dim=0)
        all_emb.append(emb.float().cpu().numpy())
        all_labels.extend(batch_labels)
    return np.concatenate(all_emb, axis=0), np.array(all_labels)


def encode_captions(embedder, dataset, batch_size, desc="images", limit=None):
    n = len(dataset) if limit is None else min(limit, len(dataset))
    all_img_emb, all_txt_emb = [], []
    for start in tqdm(range(0, n, batch_size), desc=desc):
        idxs = list(range(start, min(start + batch_size, n)))
        batch_imgs, batch_caps = [], []
        for i in idxs:
            img, cap = dataset.get_item(i)
            batch_imgs.append(img)
            batch_caps.append(cap)
        try:
            img_emb = embedder.process([{"image": im} for im in batch_imgs])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            img_emb = torch.cat([embedder.process([{"image": im}]) for im in batch_imgs], dim=0)
        txt_emb = embedder.process([{"text": c} for c in batch_caps])
        all_img_emb.append(img_emb.float().cpu().numpy())
        all_txt_emb.append(txt_emb.float().cpu().numpy())
    return np.concatenate(all_img_emb, axis=0), np.concatenate(all_txt_emb, axis=0)


def encode_texts(embedder, texts, batch_size, desc="texts"):
    all_emb = []
    for start in tqdm(range(0, len(texts), batch_size), desc=desc):
        chunk = texts[start:start + batch_size]
        emb = embedder.process([{"text": t} for t in chunk])
        all_emb.append(emb.float().cpu().numpy())
    return np.concatenate(all_emb, axis=0)


# ==========================================
# Main
# ==========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-Embedding-2B")
    parser.add_argument("--benchmark_root", type=str, default=BENCHMARK_ROOT)
    parser.add_argument("--output_dir", type=str, default=r"D:\Code\esri-vlm\eval\qwen3vl_embed_results")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--mrl_dims", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--max_pixels", type=int, default=MAX_PIXELS)
    parser.add_argument("--limit_per_dataset", type=int, default=None)
    parser.add_argument("--datasets", type=str, nargs="+", default=None,
                        help="Optional subset of dataset names to evaluate")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ...")
    embedder = Qwen3VLEmbedder(args.model, max_pixels=args.max_pixels, torch_dtype=torch.bfloat16)
    print(f"Device: {embedder.device}")

    benchmark_root = Path(args.benchmark_root)
    class_dir = benchmark_root / "image-class"
    cap_dir = benchmark_root / "image-cap"

    class_results: Dict[str, Dict] = {}
    cap_results: Dict[str, Dict] = {}

    if class_dir.exists():
        for ds in sorted([d for d in class_dir.iterdir() if d.is_dir()]):
            if args.datasets and ds.name not in args.datasets:
                continue
            print(f"\n[Image-Class] {ds.name}")
            t0 = time.time()
            dataset = ImageFolderPIL(str(ds))
            img_emb, img_labels = encode_images(embedder, dataset, args.batch_size, desc=ds.name, limit=args.limit_per_dataset)
            prompts = [f"{cls.replace('_', ' ')}" for cls in dataset.class_names]
            txt_emb = encode_texts(embedder, prompts, args.batch_size, desc=f"{ds.name}-prompts")

            sim_full = txt_emb @ img_emb.T
            retrieval = compute_retrieval_metrics(sim_full, is_1to1=False, img_labels=img_labels)
            cls_metrics = compute_classification_accuracy(sim_full, img_labels)
            mrl = evaluate_mrl_metrics(txt_emb, img_emb, args.mrl_dims, False, img_labels=img_labels, evaluate_cls=True)

            res = {
                "num_images": int(len(img_labels)),
                "num_classes": len(dataset.class_names),
                **retrieval,
                **cls_metrics,
                "mrl_metrics": mrl,
            }
            class_results[ds.name] = res
            print(f"  done ({time.time()-t0:.1f}s) Acc@1={res['Acc@1']*100:.2f}% T2I R@1={res['T2I_R@1']*100:.2f}%")

    if cap_dir.exists():
        for p_file in sorted(cap_dir.glob("*.parquet")):
            ds_name = p_file.stem
            if args.datasets and ds_name not in args.datasets:
                continue
            print(f"\n[Image-Cap] {ds_name}")
            t0 = time.time()
            dataset = ParquetCaptionPIL(str(p_file))
            img_emb, txt_emb = encode_captions(embedder, dataset, args.batch_size, desc=ds_name, limit=args.limit_per_dataset)

            sim_full = txt_emb @ img_emb.T
            retrieval = compute_retrieval_metrics(sim_full, is_1to1=True)
            mrl = evaluate_mrl_metrics(txt_emb, img_emb, args.mrl_dims, True, evaluate_cls=False)

            res = {
                "num_images": int(img_emb.shape[0]),
                "T2I_R@1": retrieval["T2I_R@1"],
                "I2T_R@1": retrieval["I2T_R@1"],
                "mrl_metrics": mrl,
            }
            cap_results[ds_name] = res
            print(f"  done ({time.time()-t0:.1f}s) T2I R@1={res['T2I_R@1']*100:.2f}% I2T R@1={res['I2T_R@1']*100:.2f}%")

    payload = {
        "model": args.model,
        "benchmark_root": str(benchmark_root),
        "batch_size": args.batch_size,
        "max_pixels": args.max_pixels,
        "mrl_dims": args.mrl_dims,
        "class_results": class_results,
        "cap_results": cap_results,
    }
    json_path = out_dir / "qwen3vl_embedding_2b_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=float)
    print(f"\nSaved metrics JSON to {json_path}")


if __name__ == "__main__":
    main()
