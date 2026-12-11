"""Build a homogenized referring-segmentation collection in /data/susanket/ref-seg/.

Downloads 4 HF datasets (already fetched by the companion download jobs) and
converts every one of them into a single uniform layout:

    ref-seg/
    ├── images/<source>/<original image name>      (hard-linked from staging, zero extra disk)
    ├── masks/<source>/<target_id>.png             (1-channel PNG, values {0,255}, same HxW as image)
    ├── train.jsonl  val.jsonl  test.jsonl         (one record per (expression, target) pair)
    └── README.md + summary.json                    (format docs + per-source statistics)

Record schema (JSONL, one object per line):
    {
      "id":         "<source>/<unique record key>",
      "source":     "remotesam270k" | "risbench" | "aeriald" | "rrsisd",
      "split":      "train" | "val" | "test",
      "split_orig": "<split as published by the source>" (e.g. testA),
      "image":      "images/<source>/<name>",
      "mask":       "masks/<source>/<target_id>.png",
      "target_id":  "<source>/<target key>" (masks are deduped per target),
      "expression": "<the referring expression text>",
      "category":   "<category name>" or null,
      "exist":      true|false (only for sources that publish existence; null-mask samples)
    }

Sources (priority order):
    1. remotesam270k  1e12Leon/RemoteSAM270k   REFER-style: refs(unc).p + instances.json + JPEG tar
    2. risbench       guneetmutreja/RISBench    phrases_{split}.jsonl + img_rgb/mask zips
    3. aeriald        luisml77/aerial-d         VOC-like XML w/ RLE segmentations + expressions
    4. rrsisd         VoyageWang/rrsis-d        REFER-style: refs(unc).p + instances.json + JPEG zip

Usage:
    python build_refseg.py remotesam270k
    python build_refseg.py risbench
    python build_refseg.py aeriald
    python build_refseg.py rrsisd
    python build_refseg.py finish     # README + summary
    python build_refseg.py all        # everything in priority order (skips already-done stages)

Idempotent: every stage checks its output marker (ref-seg/<source>.done) and skips if present.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import threading

import numpy as np
from PIL import Image
from pycocotools import mask as cocomask

_WRITE_LOCK = threading.Lock()  # guards "seen + write" of mask files across threads

RAW = Path("/data/susanket/tmp/refseg_raw")
OUT = Path("/data/susanket/ref-seg")
IMG_THREADS = 8


# --------------------------------------------------------------------------- utilities

def log(msg: str) -> None:
    print(f"[refseg] {msg}", flush=True)


def norm_split(s: str) -> str:
    s = str(s).strip().lower()
    if s in ("train", "val", "test"):
        return s
    if "test" in s:
        return "test"
    return s


def decode_coco_seg(seg, h: int, w: int) -> np.ndarray:
    """Decode a COCO segmentation (polygon list or RLE dict) to a uint8 binary mask (H,W)."""
    if isinstance(seg, list) and seg and isinstance(seg[0], dict):
        rle = seg  # list of RLE dicts (RemoteSAM-270K style)
    elif isinstance(seg, list):
        rle = cocomask.frPyObjects(seg, h, w)  # polygon(s)
    else:
        rle = dict(seg)
    try:
        # official path first: pycocotools handles str counts the way the
        # upstream rrsis-d / RemoteSAM code does
        m = cocomask.decode(rle)
    except Exception:
        rle = dict(rle)
        counts = rle["counts"]
        if isinstance(counts, str):
            try:
                counts = base64.b64decode(counts)  # COCO JSON convention
            except Exception:
                counts = counts.encode("utf-8")
        elif isinstance(counts, (bytes, bytearray)):
            counts = bytes(counts)
        else:
            counts = np.asarray(counts, np.uint8)
        rle["counts"] = counts
        m = cocomask.decode(rle)
    if m.ndim == 3:
        m = np.sum(m, axis=2)  # collapse possible multi-channel
    return m.astype(np.uint8)


def lookup(d: dict, key):
    """Dict lookup tolerant of int/str id mismatches between refs and instances."""
    if key in d:
        return d[key]
    try:
        if str(key) in d:
            return d[str(key)]
        return d[int(key)]
    except (ValueError, TypeError):
        return None


def save_mask_png(path: Path, m: np.ndarray) -> None:
    # NOTE: no optimize=True — ~17x slower (measured). compress_level=1 is ~3x
    # faster than the default 6 with only ~1.6x larger files.
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(m * 255, mode="L").save(path, compress_level=1)


def hardlink_into(src: Path, dst: Path) -> None:
    # Race-safe: a sibling worker may link the same (src, dst) pair between our
    # exists() check and os.link(). FileExistsError then just means "done".
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return
    except FileExistsError:
        return
    except OSError:
        pass  # cross-device fallback
    if dst.exists():
        return
    try:
        shutil.copy2(src, dst)
    except shutil.SameFileError:
        pass  # dst is already a link to src


def load_refer(source: str, refs_file: Path, instances_file: Path):
    """Load REFER-style refs pickle + COCO instances.json into indexed maps."""
    with open(refs_file, "rb") as f:
        refs = pickle.load(f)
    with open(instances_file, "r") as f:
        inst = json.load(f)
    anns = {a["id"]: a for a in inst["annotations"]}
    imgs = {i["id"]: i for i in inst["images"]}
    cats = {c["id"]: c["name"] for c in inst.get("categories", [])}
    log(f"{source}: refs={len(refs)} anns={len(anns)} imgs={len(imgs)} cats={len(cats)}")
    return refs, anns, imgs, cats


def first_sentence_text(sent: dict) -> str:
    for k in ("raw", "sent", "phrase", "text"):
        if k in sent and sent[k]:
            return str(sent[k]).strip()
    return ""


TEMPLATE_EXPR = re.compile(r"^(.*?)\s+in the image\.?$", re.I)


def remotesam_category(expression: str, ann: dict, ref: dict, cats: dict) -> str | None:
    """RemoteSAM-270K category: ann.categories_id is a real class id for
    attribute-rich refs; placeholder (20 'target' / 21 'background') otherwise.
    Template 'X in the image.' refs carry the category only in the text."""
    cid = ann.get("categories_id", ann.get("category_id"))
    name = cats.get(cid) if cid is not None else None
    if name is None and "category_id" in ref:
        name = cats.get(ref.get("category_id"))
    if name is not None and name.lower() not in ("target", "background"):
        return name
    m = TEMPLATE_EXPR.match(expression.strip())
    if m and m.group(1).strip():
        return m.group(1).strip()
    return None


def make_record(source: str, split_orig: str, image_rel: str, mask_rel: str,
                target_key: str, expression: str, category=None, exist=None,
                extra=None) -> dict:
    rec = {
        "id": f"{source}/{target_key}",
        "source": source,
        "split": norm_split(split_orig),
        "split_orig": str(split_orig),
        "image": image_rel,
        "mask": mask_rel,
        "target_id": f"{source}/{target_key}",
        "expression": expression,
        "category": category,
        "exist": exist,
    }
    if extra:
        rec.update(extra)
    return rec


# ------------------------------------------------------------ source 1: remotesam270k

def convert_remotesam270k() -> dict:
    src = RAW / "remotesam270k"
    refs_file = src / "refs(unc)_RemoteSAM.p"
    inst_file = src / "instances.json"
    parts = sorted(src.glob("RemoteSAM-270K/RemoteSAM270K.tar.gz.*"))
    for p in (refs_file, inst_file):
        if not p.is_file():
            raise FileNotFoundError(f"missing {p} — download incomplete?")
    if not parts:
        raise FileNotFoundError(f"no tar parts in {src}/RemoteSAM-270K/")

    # --- extract (idempotent)
    extract_root = src / "extracted"
    tarball = src / "RemoteSAM-270K.tar.gz"
    if not (extract_root / "EXTRACTED.ok").is_file():
        if not tarball.is_file() or tarball.stat().st_size < sum(p.stat().st_size for p in parts):
            log(f"remotesam270k: concatenating {len(parts)} tar parts ...")
            with open(tarball, "wb") as out:
                for p in parts:
                    with open(p, "rb") as part:
                        shutil.copyfileobj(part, out, 64 << 20)
            if tarball.stat().st_size != sum(p.stat().st_size for p in parts):
                raise RuntimeError("concatenated tar size mismatch")
        log(f"remotesam270k: extracting {tarball.stat().st_size/1e9:.1f} GB ...")
        extract_root.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        subprocess.run(["tar", "-xzf", str(tarball), "-C", str(extract_root)], check=True)
        (extract_root / "EXTRACTED.ok").write_text(time.ctime())
        log(f"remotesam270k: extracted in {time.time()-t0:.0f}s")
    else:
        log("remotesam270k: extraction already present")

    # locate image dir inside the extracted tree
    img_dirs = [d for d in extract_root.glob("**/JPEGImages") if d.is_dir()]
    if not img_dirs:
        # fall back: any dir with many image files
        candidates = [d for d in extract_root.rglob("*") if d.is_dir()]
        img_dirs = [d for d in candidates if sum(1 for _ in d.iterdir() if _ is not None and _.is_file()) > 1000]
    if not img_dirs:
        raise RuntimeError("could not locate JPEGImages dir in extraction")
    img_dir = img_dirs[0]
    img_by_name = {p.name: p for p in img_dir.iterdir() if p.is_file()}
    log(f"remotesam270k: image dir={img_dir} ({len(img_by_name)} files)")

    refs, anns, imgs, cats = load_refer("remotesam270k", refs_file, inst_file)

    # inspect split distribution + ref keys once
    split_counts = Counter(r.get("split") for r in refs)
    log(f"remotesam270k: split values: {dict(split_counts)}")
    sample = refs[0]
    log(f"remotesam270k: sample ref keys: {list(sample.keys())}")

    out_img = OUT / "images" / "remotesam270k"
    out_mask = OUT / "masks" / "remotesam270k"
    out_img.mkdir(parents=True, exist_ok=True)
    out_mask.mkdir(parents=True, exist_ok=True)

    global _REMOTESAM_CTX
    _REMOTESAM_CTX = dict(
        anns=anns, imgs=imgs, img_by_name=img_by_name, cats=cats,
        out_img=out_img, out_mask=out_mask)

    # Parallelize with a FORK pool (module-level worker + context global):
    # the earlier ThreadPoolExecutor run died with a hard process death (no
    # traceback) around 118k refs — consistent with a C-level crash in
    # pycocotools/PIL under threads. Separate processes are safe.
    # Existing mask files are skipped, so reruns are resumable.
    n_pending = sum(1 for r in refs if not (out_mask / f"{r['ref_id']}.png").is_file())
    log(f"remotesam270k: {len(refs)-n_pending}/{len(refs)} masks already present; {n_pending} to decode")

    t0 = time.time()
    records = []
    stats = Counter()
    import multiprocessing as mp
    CH = 500
    chunks = [refs[i:i + CH] for i in range(0, len(refs), CH)]
    ctx = mp.get_context("fork")
    with ctx.Pool(24) as pool:
        for recs, st in pool.imap_unordered(_remotesam_process_chunk, chunks):
            records.extend(recs)
            stats.update(st)
            if len(records) % 20000 < CH:
                log(f"remotesam270k: {len(records)}/{len(refs)} records ...")
    log(f"remotesam270k: converted {len(records)} records in {time.time()-t0:.0f}s; stats={dict(stats)}")
    return {"records": records, "stats": dict(stats)}


_REMOTESAM_CTX = None


def _remotesam_process_chunk(chunk):
    """Fork-pool worker: decode+write missing masks and build records for a
    chunk of refs. Context comes from _REMOTESAM_CTX (inherited via fork)."""
    c = _REMOTESAM_CTX
    anns, imgs, img_by_name, cats = c["anns"], c["imgs"], c["img_by_name"], c["cats"]
    out_img, out_mask = c["out_img"], c["out_mask"]
    recs = []
    st = Counter()
    for ref in chunk:
        ref_id = ref["ref_id"]
        ann = lookup(anns, ref["ann_id"])
        if ann is None:
            st["missing_ann"] += 1
            continue
        sent = ref.get("sentences") or []
        if not sent:
            st["no_sentence"] += 1
            continue
        s0 = sent[0]
        expression = first_sentence_text(s0)
        if not expression:
            st["empty_expression"] += 1
            continue
        exist = s0.get("exist") if "exist" in s0 else None
        img_name = ref.get("file_name") or (lookup(imgs, ref.get("image_id")) or {}).get("file_name")
        if img_name is None or img_name not in img_by_name:
            st["missing_image"] += 1
            continue

        mask_path = out_mask / f"{ref_id}.png"
        if not mask_path.is_file():
            img = lookup(imgs, ref.get("image_id")) or {}
            h, w = int(img.get("height", 0)), int(img.get("width", 0))
            if not h or not w:
                with Image.open(img_by_name[img_name]) as pil:
                    w, h = pil.size
            try:
                m = decode_coco_seg(ann["segmentation"], h, w)
            except Exception:
                st["decode_fail"] += 1
                continue
            if m.shape != (h, w):
                m = np.asarray(Image.fromarray(m).resize((w, h), Image.NEAREST), np.uint8)
            if not mask_path.is_file():
                save_mask_png(mask_path, m)
        hardlink_into(img_by_name[img_name], out_img / img_name)
        recs.append(make_record(
            "remotesam270k", ref.get("split", "train"),
            f"images/remotesam270k/{img_name}", f"masks/remotesam270k/{ref_id}.png",
            f"{ref_id}", expression,
            category=remotesam_category(expression, ann, ref, cats), exist=exist))
    return recs, dict(st)


# ---------------------------------------------------------------- source 2: risbench

def _risbench_arrow_dir() -> Path:
    """RISBench arrow files from the local HF cache (already downloaded)."""
    cache = Path("/home/susanket/.cache/huggingface/hub/datasets--guneetmutreja--RISBench/snapshots")
    snaps = sorted(cache.glob("*")) if cache.is_dir() else []
    for s in snaps:
        if (s / "train").is_dir() and (s / "test").is_dir():
            return s
    raise FileNotFoundError("RISBench arrow cache not found under ~/.cache/huggingface — download it first")


def convert_risbench() -> dict:
    import pyarrow as pa

    arrow_root = _risbench_arrow_dir()
    split_map = {"train": "train", "val": "validation", "test": "test"}
    for split, d in split_map.items():
        if not (arrow_root / d).is_dir():
            raise FileNotFoundError(f"missing arrow split dir {arrow_root / d}")

    out_img = OUT / "images" / "risbench"
    out_mask = OUT / "masks" / "risbench"
    out_img.mkdir(parents=True, exist_ok=True)
    out_mask.mkdir(parents=True, exist_ok=True)

    records = []
    stats = Counter()
    for split, d in split_map.items():
        t0 = time.time()
        n = 0
        for arrow in sorted((arrow_root / d).glob("data-*.arrow")):
            reader = pa.ipc.open_stream(arrow)
            for batch in reader:
                img_col = batch.column("image")
                mask_col = batch.column("mask")
                phrase_col = batch.column("phrase")
                for i in range(batch.num_rows):
                    img = img_col[i].as_py()
                    msk = mask_col[i].as_py()
                    phrase = str(phrase_col[i].as_py() or "").strip()
                    if not phrase:
                        stats["empty_phrase"] += 1
                        continue
                    img_name = str(img.get("path", "")).split("/")[-1] or f"img_{n}.png"
                    mask_name = str(msk.get("path", "")).split("/")[-1] or f"mask_{n}.png"
                    img_bytes = img.get("bytes")
                    mask_bytes = msk.get("bytes")
                    if not img_bytes or not mask_bytes:
                        stats["missing_bytes"] += 1
                        continue
                    dst_img = out_img / img_name
                    dst_mask = out_mask / mask_name
                    if not dst_img.exists():
                        with _WRITE_LOCK:
                            if not dst_img.exists():
                                dst_img.parent.mkdir(parents=True, exist_ok=True)
                                dst_img.write_bytes(img_bytes)
                    if not dst_mask.exists():
                        with _WRITE_LOCK:
                            if not dst_mask.exists():
                                dst_mask.parent.mkdir(parents=True, exist_ok=True)
                                dst_mask.write_bytes(mask_bytes)
                    key = mask_name[:-4] if mask_name.lower().endswith(".png") else mask_name
                    records.append(make_record(
                        "risbench", split,
                        f"images/risbench/{img_name}", f"masks/risbench/{mask_name}",
                        key, phrase, category=None))
                    n += 1
            reader.close()
        stats[f"records_{split}"] = n
        log(f"risbench: {split}: {n} records in {time.time()-t0:.0f}s")
    return {"records": records, "stats": dict(stats)}


# ------------------------------------------------------------------- source 3: aeriald

def _decode_aeriald_rle(text: str, h: int, w: int) -> np.ndarray:
    """Decode aerial-d XML <segmentation> RLE.

    Format: a Python-dict-as-string, {'size': [h, w], 'counts': '<byte string>'},
    where counts is the raw RLE byte sequence serialized as text (latin-1).
    Verified: decoded area == XML <area> for sample objects.
    """
    import ast
    s = text.strip()
    try:
        d = ast.literal_eval(s)
        if isinstance(d, dict) and "counts" in d and "size" in d:
            counts = d["counts"]
            if isinstance(counts, str):
                try:
                    counts = counts.encode("latin-1")  # 1 char = 1 byte
                except UnicodeEncodeError:
                    counts = counts.encode("utf-8")
            rle = {"size": [int(x) for x in d["size"]], "counts": counts}
            m = cocomask.decode(rle)
            if m.ndim == 3:
                m = np.sum(m, axis=2)
            return m.astype(np.uint8)
    except (ValueError, SyntaxError):
        pass
    raise ValueError(f"cannot decode aerial-d RLE: {s[:80]}...")


def convert_aeriald() -> dict:
    src = RAW / "aeriald"
    z = src / "aeriald.zip"
    if not z.is_file():
        raise FileNotFoundError(f"missing {z} — download incomplete?")
    unzip_dir = src / "unzipped"
    if not (unzip_dir / "UNZIPPED.ok").is_file():
        unzip_dir.mkdir(parents=True, exist_ok=True)
        log("aeriald: unzipping 13.8 GB ...")
        t0 = time.time()
        subprocess.run(["unzip", "-q", str(z), "-d", str(unzip_dir)], check=True)
        (unzip_dir / "UNZIPPED.ok").write_text(time.ctime())
        log(f"aeriald: unzipped in {time.time()-t0:.0f}s")
    else:
        log("aeriald: unzip already present")

    root = next((d for d in unzip_dir.rglob("aeriald") if d.is_dir()), unzip_dir)
    splits = [s for s in ("train", "val", "test") if (root / s / "annotations").is_dir()]
    if not splits:
        raise RuntimeError(f"no annotations dirs under {root}")
    log(f"aeriald: splits={splits}")

    out_img = OUT / "images" / "aeriald"
    out_mask = OUT / "masks" / "aeriald"
    out_img.mkdir(parents=True, exist_ok=True)
    out_mask.mkdir(parents=True, exist_ok=True)

    records = []
    stats = Counter()
    for split in splits:
        ann_dir = root / split / "annotations"
        img_dir = root / split / "images"
        xmls = sorted(p for p in ann_dir.iterdir() if p.suffix.lower() in (".xml", ".txt"))
        n = 0
        for i, xml_path in enumerate(xmls):
            try:
                tree = ET.parse(xml_path)
            except ET.ParseError:
                stats["xml_parse_fail"] += 1
                continue
            r = tree.getroot()
            fname_el = r.find("filename")
            img_name = fname_el.text if fname_el is not None and fname_el.text else xml_path.stem + ".png"
            src_img = img_dir / img_name
            if not src_img.is_file():
                stats["missing_image"] += 1
                continue
            try:
                h = int(r.find("size/height").text)
                w = int(r.find("size/width").text)
            except (AttributeError, TypeError):
                with Image.open(src_img) as pil:
                    w, h = pil.size
            dst_img = out_img / img_name

            # pre-decode object masks
            objects = []
            for obj in r.findall("object"):
                seg_el = obj.find("segmentation")
                if seg_el is None or not seg_el.text:
                    stats["no_seg"] += 1
                    continue
                try:
                    m = _decode_aeriald_rle(seg_el.text, h, w)
                except Exception:
                    stats["decode_fail"] += 1
                    continue
                if m.shape != (h, w):
                    m = np.asarray(Image.fromarray(m).resize((w, h), Image.NEAREST), np.uint8)
                obj_id = (obj.findtext("id") or f"o{len(objects)}").strip()
                name = (obj.findtext("name") or "").strip() or None
                exprs_el = obj.find("expressions")
                exprs = []
                if exprs_el is not None:
                    for e in exprs_el.findall("expression"):
                        if e.text and e.text.strip():
                            exprs.append((e.text.strip(), e.get("type")))
                objects.append((obj_id, name, m, exprs))

            groups = []
            g_el = r.find("groups")
            if g_el is not None:
                obj_by_id = {o[0]: o[2] for o in objects}
                for g in g_el.findall("group"):
                    g_id = (g.findtext("id") or f"g{len(groups)}").strip()
                    cat = (g.findtext("category") or "").strip() or None
                    ids_el = g.find("instance_ids")
                    if ids_el is None or not ids_el.text:
                        continue
                    ids = [x.strip() for x in ids_el.text.split(",") if x.strip()]
                    gm = None
                    for oid in ids:
                        if oid in obj_by_id:
                            gm = obj_by_id[oid] if gm is None else (gm | obj_by_id[oid])
                    if gm is None:
                        stats["group_no_members"] += 1
                        continue
                    gm = (gm > 0).astype(np.uint8)
                    exprs_el = g.find("expressions")
                    exprs = []
                    if exprs_el is not None:
                        for e in exprs_el.findall("expression"):
                            if e.text and e.text.strip():
                                exprs.append((e.text.strip(), e.get("type")))
                    groups.append((g_id, cat, gm, exprs))

            hardlink_into(src_img, dst_img)
            for obj_id, name, m, exprs in objects:
                if not exprs:
                    stats["object_no_exprs"] += 1
                    continue
                mask_path = out_mask / f"{img_name[:-4]}__{obj_id}.png"
                if not mask_path.exists():
                    save_mask_png(mask_path, m)
                for j, (text, etype) in enumerate(exprs):
                    records.append(make_record(
                        "aeriald", split,
                        f"images/aeriald/{img_name}", f"masks/aeriald/{img_name[:-4]}__{obj_id}.png",
                        f"{split}/{img_name[:-4]}/{obj_id}", text,
                        category=name, extra={"expr_type": etype} if etype else None))
                    n += 1
            for g_id, cat, gm, exprs in groups:
                if not exprs:
                    stats["group_no_exprs"] += 1
                    continue
                mask_path = out_mask / f"{img_name[:-4]}__g{g_id}.png"
                if not mask_path.exists():
                    save_mask_png(mask_path, gm)
                for j, (text, etype) in enumerate(exprs):
                    records.append(make_record(
                        "aeriald", split,
                        f"images/aeriald/{img_name}", f"masks/aeriald/{img_name[:-4]}__g{g_id}.png",
                        f"{split}/{img_name[:-4]}/g{g_id}", text,
                        category=cat, extra={"expr_type": etype, "group": True} if etype else {"group": True}))
                    n += 1
            if (i + 1) % 5000 == 0:
                log(f"aeriald {split}: {i+1}/{len(xmls)} xml files, {n} records")
        stats[f"records_{split}"] = n
        log(f"aeriald: {split}: {n} records")
    return {"records": records, "stats": dict(stats)}


# -------------------------------------------------------------------- source 4: rrsisd

def convert_rrsisd() -> dict:
    src = RAW / "rrsisd"
    img_zip = src / "JPEGImages.zip"
    refs_file = src / "refs(unc).p"
    inst_file = src / "instances.json"
    for p in (img_zip, refs_file, inst_file):
        if not p.is_file():
            raise FileNotFoundError(f"missing {p} — download incomplete?")

    unzip_dir = src / "unzipped"
    if not (unzip_dir / "UNZIPPED.ok").is_file():
        unzip_dir.mkdir(parents=True, exist_ok=True)
        log("rrsisd: unzipping JPEGImages.zip ...")
        t0 = time.time()
        subprocess.run(["unzip", "-q", str(img_zip), "-d", str(unzip_dir)], check=True)
        (unzip_dir / "UNZIPPED.ok").write_text(time.ctime())
        log(f"rrsisd: unzipped in {time.time()-t0:.0f}s")
    img_root = next((d for d in unzip_dir.rglob("JPEGImages") if d.is_dir()), None)
    if img_root is None:
        img_root = unzip_dir
    img_by_name = {p.name: p for p in img_root.iterdir() if p.is_file()}
    log(f"rrsisd: {len(img_by_name)} images in {img_root}")

    refs, anns, imgs, cats = load_refer("rrsisd", refs_file, inst_file)
    split_counts = Counter(r.get("split") for r in refs)
    log(f"rrsisd: split values: {dict(split_counts)}")
    sample = refs[0]
    log(f"rrsisd: sample ref keys: {list(sample.keys())}, sentences sample: {sample.get('sentences', [])[:1]}")

    out_img = OUT / "images" / "rrsisd"
    out_mask = OUT / "masks" / "rrsisd"
    out_img.mkdir(parents=True, exist_ok=True)
    out_mask.mkdir(parents=True, exist_ok=True)

    records = []
    stats = Counter()
    seen_masks: set[str] = set()

    def work(ref):
        ann_id = ref["ann_id"]
        ann = lookup(anns, ann_id)
        if ann is None:
            stats["missing_ann"] += 1
            return []
        img_id = ref["image_id"]
        img = lookup(imgs, img_id) or {}
        img_name = img.get("file_name")
        if img_name is None or img_name not in img_by_name:
            stats["missing_image"] += 1
            return []
        h, w = int(img.get("height", 0)), int(img.get("width", 0))
        if not h or not w:
            with Image.open(img_by_name[img_name]) as pil:
                w, h = pil.size
        try:
            m = decode_coco_seg(ann["segmentation"], h, w)
        except Exception:
            stats["decode_fail"] += 1
            return []
        if m.shape != (h, w):
            m = np.asarray(Image.fromarray(m).resize((w, h), Image.NEAREST), np.uint8)

        recs = []
        for j, sent in enumerate(ref.get("sentences") or []):
            expression = first_sentence_text(sent)
            if not expression:
                continue
            key = f"{ann_id}"
            mask_path = out_mask / f"{ann_id}.png"
            with _WRITE_LOCK:
                if key not in seen_masks:
                    save_mask_png(mask_path, m)
                    seen_masks.add(key)
            hardlink_into(img_by_name[img_name], out_img / img_name)
            recs.append(make_record(
                "rrsisd", ref.get("split", "train"),
                f"images/rrsisd/{img_name}", f"masks/rrsisd/{ann_id}.png",
                f"{ref['ref_id']}:{j}", expression,
                category=cats.get(ref.get("category_id")) or cats.get(ann.get("categories_id", ann.get("category_id")))))
        return recs

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=IMG_THREADS) as ex:
        for recs in ex.map(work, refs):
            records.extend(recs)
            if len(records) % 10000 < 50:
                log(f"rrsisd: {len(records)} records so far ...")
    log(f"rrsisd: converted {len(records)} records in {time.time()-t0:.0f}s; stats={dict(stats)}")
    return {"records": records, "stats": dict(stats)}


# --------------------------------------------------------------------------- finalize

def finalize() -> None:
    # merge per-source jsonls (written by each stage) into split files
    sources = ["remotesam270k", "risbench", "aeriald", "rrsisd"]
    by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    per_source = {}
    for s in sources:
        f = OUT / f"{s}.records.jsonl"
        if not f.is_file():
            continue
        recs = [json.loads(l) for l in open(f)]
        per_source[s] = recs
        for r in recs:
            by_split[r["split"]].append(r)
    for split, recs in by_split.items():
        recs.sort(key=lambda r: (r["source"], r["id"]))
        p = OUT / f"{split}.jsonl"
        with open(p, "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"wrote {p} ({len(recs)} records)")

    # summary
    summary = {
        "built": time.ctime(),
        "sources": {
            s: {
                "records": len(per_source[s]),
                "by_split": dict(Counter(r["split"] for r in per_source[s])),
                "unique_images": len({r["image"] for r in per_source[s]}),
                "unique_masks": len({r["mask"] for r in per_source[s]}),
                "n_categories": len({r["category"] for r in per_source[s] if r["category"]}),
            } for s in per_source
        },
        "total_records": sum(len(v) for v in by_split.values()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # README
    readme = """# ref-seg — homogenized referring-segmentation collection

Four referring-expression segmentation datasets, converted to one uniform format.

## Layout
```
ref-seg/
├── images/<source>/<original name>     RGB image (original pixels, hard-linked from the raw download)
├── masks/<source>/<target>.png         binary mask, 1-channel PNG, values {0,255}, same HxW as the image
├── train.jsonl  val.jsonl  test.jsonl  unified records (schema below)
├── <source>.records.jsonl              per-source records (pre-merge)
├── summary.json                        per-source statistics
└── README.md
```

## Record schema (one JSON object per line)
| field        | type   | meaning |
|--------------|--------|---------|
| id           | str    | unique: `<source>/<target key>` |
| source       | str    | `remotesam270k` / `risbench` / `aeriald` / `rrsisd` |
| split        | str    | `train` / `val` / `test` (normalized) |
| split_orig   | str    | split exactly as published (e.g. `testA`) |
| image        | str    | path to the image (relative to this dir) |
| mask         | str    | path to the binary mask PNG (relative to this dir) |
| target_id    | str    | mask identity — records sharing a target share this mask file |
| expression   | str    | the referring expression |
| category     | str?   | object category name, null where the source doesn't publish one |
| exist        | bool?  | only for sources with existence labels (remotesam270k); `false` = null-mask sample |

Masks are deduplicated per target: multiple expressions referring to the same object
share one mask file (one record per expression).

## Sources
| source | HF repo | records (approx) | notes |
|--------|---------|------------------|-------|
| remotesam270k | 1e12Leon/RemoteSAM270k | 270K | VLM-generated, 297 classes, incl. null-mask ("One-to-Zero") samples |
| risbench | guneetmutreja/RISBench | 52K | train/val/test |
| aeriald | luisml77/aerial-d | 1.5M expressions / 37K patches | 480x480 aerial patches, instances + groups, 21 classes |
| rrisd | VoyageWang/rrsis-d | 17K | 20 classes, testA/B/C |

## Loading
```python
import json
from PIL import Image
recs = [json.loads(l) for l in open("/data/susanket/ref-seg/train.jsonl")]
r = recs[0]
img = Image.open(f"/data/susanket/ref-seg/{r['image']}").convert("RGB")
mask = (Image.open(f"/data/susanket/ref-seg/{r['mask']}").convert("L") .point(lambda v: 1 if v > 127 else 0))
# r['expression'], r['category'], img.size == mask.size
```
"""
    (OUT / "README.md").write_text(readme)
    log("wrote README.md + summary.json")


# ----------------------------------------------------------------------------- main

STAGES = {
    "remotesam270k": convert_remotesam270k,
    "risbench": convert_risbench,
    "aeriald": convert_aeriald,
    "rrsisd": convert_rrsisd,
}


def run_stage(name: str) -> None:
    done = OUT / f"{name}.done"
    if done.is_file():
        log(f"{name}: already done — skipping")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"=== stage {name} start ===")
    res = STAGES[name]()
    recs = res["records"]
    recs.sort(key=lambda r: r["id"])
    p = OUT / f"{name}.records.jsonl"
    with open(p, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"{name}: wrote {p} ({len(recs)} records) in {time.time()-t0:.0f}s")
    done.write_text(time.ctime())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES) + ["finish", "all"])
    args = ap.parse_args()
    order = ["remotesam270k", "risbench", "aeriald", "rrsisd"]
    if args.stage == "all":
        for s in order:
            run_stage(s)
        finalize()
    elif args.stage == "finish":
        finalize()
    else:
        run_stage(args.stage)


if __name__ == "__main__":
    main()
