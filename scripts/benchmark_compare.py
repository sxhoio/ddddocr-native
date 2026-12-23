#!/usr/bin/env python3
"""Batch parity & accuracy benchmark comparing Rust ddddocr-api against Python ddddocr.

Compares three implementations side-by-side:
  1. py_v15: Canonical ddddocr v1.5.8 logic ([-1, 1] norm, subset argmax, cv2.Canny(100, 200))
  2. py_v16: Upstream ddddocr v1.6.1 logic ([0, 1] norm, post-argmax filter)
  3. rust:   Rust ddddocr-api HTTP server

Usage (synthetic + repo samples):
  python3 scripts/benchmark_compare.py --url http://127.0.0.1:18080 --models-dir ./models --out report.json

Usage (with your own real captcha directories):
  python3 scripts/benchmark_compare.py --url http://127.0.0.1:18080 --models-dir ./models \\
      --ocr-dir /path/to/ocr_images --det-dir /path/to/det_images
  (Optional: filename prefix before '_' is treated as ground truth when --labeled is set, e.g. 3n3d_001.png)
"""

import argparse
import base64
import io
import json
import math
import os
import random
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ort.set_default_logger_severity(3)


# ---------------------------------------------------------------------------
# Reference Python engines (canonical v1.5.8 & upstream v1.6.1)
# ---------------------------------------------------------------------------

def load_charset_json(path: Path) -> List[str]:
    return json.loads(path.read_text(encoding="utf-8"))


def pil_png_fix(im: Image.Image) -> Image.Image:
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    bg.paste(im, (0, 0), mask=im)
    return bg


def py_color_filter(im: Image.Image, colors: List[str], version: str = "v16") -> Image.Image:
    if not colors:
        return im
    presets_v15 = {
        "red": [((0, 100, 100), (10, 255, 255)), ((170, 100, 100), (180, 255, 255))],
        "green": [((35, 50, 50), (85, 255, 255))],
        "blue": [((90, 50, 50), (130, 255, 255))],
        "yellow": [((20, 100, 100), (35, 255, 255))],
        "orange": [((10, 100, 100), (20, 255, 255))],
        "purple": [((130, 50, 50), (170, 255, 255))],
        "pink": [((140, 50, 50), (170, 255, 255))],
        "brown": [((0, 50, 50), (20, 255, 150))],
    }
    presets_v16 = {
        "red": [((0, 50, 50), (10, 255, 255)), ((170, 50, 50), (180, 255, 255))],
        "green": [((40, 50, 50), (80, 255, 255))],
        "blue": [((100, 50, 50), (130, 255, 255))],
        "yellow": [((20, 50, 50), (40, 255, 255))],
        "orange": [((10, 50, 50), (20, 255, 255))],
        "purple": [((130, 50, 50), (170, 255, 255))],
        "cyan": [((80, 50, 50), (100, 255, 255))],
        "black": [((0, 0, 0), (180, 255, 50))],
        "white": [((0, 0, 200), (180, 30, 255))],
        "gray": [((0, 0, 50), (180, 30, 200))],
    }
    table = presets_v15 if version == "v15" else presets_v16
    bgr = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for c in colors:
        for lo, hi in table.get(c.lower(), []):
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
    out = cv2.bitwise_and(bgr, bgr, mask=mask)
    out[mask == 0] = [255, 255, 255]
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), mode="RGB")


def preset_chars(code: int, full_charset: List[str]) -> List[str]:
    digits = list("0123456789")
    lower = list("abcdefghijklmnopqrstuvwxyz")
    upper = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    mapping = {
        0: digits,
        1: lower,
        2: upper,
        3: lower + upper,
        4: lower + digits,
        5: upper + digits,
        6: lower + upper + digits,
    }
    if code in mapping:
        return mapping[code]
    excl = set(lower + upper + digits)
    return [c for c in full_charset if c and c not in excl]


class PyRefEngines:
    def __init__(self, models_dir: Path, assets_dir: Path):
        self.cs_old = load_charset_json(assets_dir / "charset_old.json")
        self.cs_beta = load_charset_json(assets_dir / "charset_beta.json")
        self.idx_old = {c: i for i, c in enumerate(self.cs_old)}
        self.idx_beta = {c: i for i, c in enumerate(self.cs_beta)}
        self.sess_old = ort.InferenceSession(str(models_dir / "common_old.onnx"), providers=["CPUExecutionProvider"])
        self.sess_beta = ort.InferenceSession(str(models_dir / "common.onnx"), providers=["CPUExecutionProvider"])
        self.sess_det = ort.InferenceSession(str(models_dir / "common_det.onnx"), providers=["CPUExecutionProvider"])

    def ocr(
        self,
        img_bytes: bytes,
        beta: bool = False,
        version: str = "v15",
        png_fix: bool = False,
        colors: Optional[List[str]] = None,
        charset_range: Optional[int] = None,
    ) -> Tuple[str, float]:
        t0 = time.perf_counter()
        im = Image.open(io.BytesIO(img_bytes))
        if png_fix and im.mode in ("RGBA", "LA", "PA"):
            im = pil_png_fix(im)
        if colors:
            im = py_color_filter(im, colors, version=version)
        w = max(1, int(im.size[0] * (64 / im.size[1])))
        im = im.resize((w, 64), Image.LANCZOS).convert("L")
        arr = np.array(im, dtype=np.float32)[None, None, :, :] / 255.0
        if version == "v15":
            arr = (arr - 0.5) / 0.5
        sess = self.sess_beta if beta else self.sess_old
        charset = self.cs_beta if beta else self.cs_old
        idx_map = self.idx_beta if beta else self.idx_old
        iname = sess.get_inputs()[0].name
        out = sess.run(None, {iname: arr})[0]  # (seq, 1, 8210)
        logits = out[:, 0, :]

        if charset_range is not None:
            allowed = preset_chars(charset_range, charset)
            valid = [0] + sorted({idx_map[c] for c in allowed if c in idx_map})
            if version == "v15":
                # Subset argmax (canonical v1.5, fixing index-0 blank tracking)
                res, last = [], 0
                for row in logits:
                    best = valid[int(np.argmax(row[valid]))]
                    if best != last:
                        last = best
                        if best != 0:
                            res.append(charset[best])
                return "".join(res), (time.perf_counter() - t0) * 1000.0
            else:
                # Upstream v1.6.1 bug-free-ish post-argmax filtering (keeping its int preset note)
                valid_set = set(valid)
                seq = np.argmax(logits, axis=1)
                res, last = [], 0
                for idx in seq:
                    idx = int(idx)
                    if idx != last:
                        last = idx
                        if idx != 0 and idx in valid_set:
                            res.append(charset[idx])
                return "".join(res), (time.perf_counter() - t0) * 1000.0

        seq = np.argmax(logits, axis=1)
        res, last = [], 0
        for idx in seq:
            idx = int(idx)
            if idx != last:
                last = idx
                if idx != 0:
                    res.append(charset[idx])
        return "".join(res), (time.perf_counter() - t0) * 1000.0

    def det(self, img_bytes: bytes, score_thr: float = 0.1, nms_thr: float = 0.45) -> Tuple[List[List[int]], float]:
        t0 = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        padded = np.ones((416, 416, 3), dtype=np.uint8) * 114
        r = min(416 / img.shape[0], 416 / img.shape[1])
        resized = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
        padded[: int(img.shape[0] * r), : int(img.shape[1] * r)] = resized
        im_in = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32)[None, ...]
        iname = self.sess_det.get_inputs()[0].name
        out = self.sess_det.run(None, {iname: im_in})[0].copy()

        grids, strides_arr = [], []
        for s in (8, 16, 32):
            hs, ws = 416 // s, 416 // s
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            g = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(g)
            strides_arr.append(np.full((*g.shape[:2], 1), s))
        grids = np.concatenate(grids, 1)
        strides_arr = np.concatenate(strides_arr, 1)
        out[..., :2] = (out[..., :2] + grids) * strides_arr
        out[..., 2:4] = np.exp(out[..., 2:4]) * strides_arr
        preds = out[0]
        boxes = preds[:, :4]
        scores = preds[:, 4:5] * preds[:, 5:]
        xyxy = np.empty_like(boxes)
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
        xyxy /= r
        cls_scores = scores.max(axis=1)
        mask = cls_scores > score_thr
        if not np.any(mask):
            return [], (time.perf_counter() - t0) * 1000.0
        vb, vs = xyxy[mask], cls_scores[mask]
        x1, y1, x2, y2 = vb[:, 0], vb[:, 1], vb[:, 2], vb[:, 3]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = vs.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[np.where(ovr <= nms_thr)[0] + 1]
        result = []
        for b in vb[keep]:
            result.append([
                max(0, int(b[0])),
                max(0, int(b[1])),
                min(int(img.shape[1]), int(b[2])),
                min(int(img.shape[0]), int(b[3])),
            ])
        return result, (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def slide_match_v15(target_bytes: bytes, bg_bytes: bytes, simple_target: bool = False) -> Tuple[Dict[str, Any], float]:
        t0 = time.perf_counter()
        tx, ty = 0, 0
        if not simple_target:
            im = Image.open(io.BytesIO(target_bytes))
            if im.mode in ("RGBA", "LA"):
                rgba = np.array(im.convert("RGBA"))
                ys, xs = np.where(rgba[:, :, 3] > 0)
                if len(xs) > 0 and (xs.max() - xs.min() + 1 < im.width or ys.max() - ys.min() + 1 < im.height):
                    tx, ty = int(xs.min()), int(ys.min())
                    cropped = rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1, :3]
                    target = cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR)
                else:
                    target = cv2.imdecode(np.frombuffer(target_bytes, np.uint8), cv2.IMREAD_COLOR)
            else:
                target = cv2.imdecode(np.frombuffer(target_bytes, np.uint8), cv2.IMREAD_COLOR)
        else:
            target = cv2.imdecode(np.frombuffer(target_bytes, np.uint8), cv2.IMREAD_COLOR)

        bg = cv2.imdecode(np.frombuffer(bg_bytes, np.uint8), cv2.IMREAD_COLOR)
        bg_edge = cv2.Canny(bg, 100, 200)
        tpl_edge = cv2.Canny(target, 100, 200)
        res = cv2.matchTemplate(bg_edge, tpl_edge, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        h, w = target.shape[:2]
        out = {
            "target_x": tx,
            "target_y": ty,
            "target": [int(max_loc[0]), int(max_loc[1]), int(max_loc[0] + w), int(max_loc[1] + h)],
            "confidence": float(max_val),
        }
        return out, (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def slide_comparison_v15(target_bytes: bytes, bg_bytes: bytes) -> Tuple[List[int], float]:
        t0 = time.perf_counter()
        target = Image.open(io.BytesIO(target_bytes)).convert("RGB")
        bg = Image.open(io.BytesIO(bg_bytes)).convert("RGB")
        diff = ImageChops.difference(bg, target).point(lambda x: 255 if x > 80 else 0)
        arr = np.array(diff)
        non_black = np.any(arr != 0, axis=2)
        sx, sy = 0, 0
        for x in range(diff.width):
            ys = np.where(non_black[:, x])[0]
            if len(ys) >= 5:
                sy = max(0, int(ys[4]) - 5)
                sx = min(diff.width - 1, x + 2)
                break
        return [sx, sy], (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Rust HTTP Client
# ---------------------------------------------------------------------------

class RustClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def ocr(self, img_bytes: bytes, beta: bool = False, png_fix: bool = False, colors=None, charset_range=None) -> Tuple[str, float]:
        body: Dict[str, Any] = {
            "image": base64.b64encode(img_bytes).decode("ascii"),
            "model": "beta" if beta else "default",
            "png_fix": png_fix,
        }
        if colors:
            body["colors"] = colors
        if charset_range is not None:
            body["charset_range"] = charset_range
        r = self._post("/ocr", body)
        return r["result"], r["processing_time"] * 1000.0

    def det(self, img_bytes: bytes) -> Tuple[List[List[int]], float]:
        r = self._post("/det", {"image": base64.b64encode(img_bytes).decode("ascii")})
        return r["result"], r["processing_time"] * 1000.0

    def slide_match(self, target_bytes: bytes, bg_bytes: bytes, simple_target: bool = False) -> Tuple[dict, float]:
        r = self._post("/slide_match", {
            "target_image": base64.b64encode(target_bytes).decode("ascii"),
            "background_image": base64.b64encode(bg_bytes).decode("ascii"),
            "simple_target": simple_target,
        })
        return r["result"], r["processing_time"] * 1000.0

    def slide_comparison(self, target_bytes: bytes, bg_bytes: bytes) -> Tuple[List[int], float]:
        r = self._post("/slide_comparison", {
            "target_image": base64.b64encode(target_bytes).decode("ascii"),
            "background_image": base64.b64encode(bg_bytes).decode("ascii"),
        })
        return r["result"]["target"], r["processing_time"] * 1000.0


# ---------------------------------------------------------------------------
# Deterministic realistic synthetic captcha generators
# ---------------------------------------------------------------------------

def pick_fonts(candidates: List[str]) -> List[str]:
    found = [p for p in candidates if os.path.exists(p)]
    return found


LATIN_FONTS = pick_fonts([
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Courier.ttc",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Avenir.ttc",
    "/System/Library/Fonts/MarkerFelt.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
])

CJK_FONTS = pick_fonts([
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/PingFang.ttc",
])

COMMON_HANZI = list(
    "天地玄黄宇宙洪荒日月盈昃辰宿列张寒来暑往秋收冬藏山水风云花鸟鱼虫春夏秋冬"
    "东西南北中大小多少上下左右前后金木水火土人手口耳目心明月光杯尾鸡龙马牛羊"
    "书画琴棋诗酒茶梅兰竹菊松柏枫柳青红蓝绿黑白黄紫高矮胖瘦快慢远近新旧好坏"
)


def to_bytes(im: Image.Image, fmt: str = "PNG", quality: int = 85) -> bytes:
    buf = io.BytesIO()
    if fmt == "JPEG":
        im.convert("RGB").save(buf, format="JPEG", quality=quality)
    else:
        im.save(buf, format=fmt)
    return buf.getvalue()


def make_text_captcha(
    rng: random.Random,
    text: str,
    fonts: List[str],
    w: int = 180,
    h: int = 64,
    rotate_deg: float = 0.0,
    noise_lines: int = 0,
    noise_dots: int = 0,
    blur: float = 0.0,
    fg_color: Optional[Tuple[int, int, int]] = None,
    distractor_color: Optional[Tuple[int, int, int]] = None,
    transparent_black: bool = False,
    jpeg_quality: Optional[int] = None,
) -> bytes:
    if transparent_black:
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    else:
        bg_tone = rng.randint(232, 255)
        im = Image.new("RGBA", (w, h), (bg_tone, rng.randint(232, 255), rng.randint(232, 255), 255))

    font_path = rng.choice(fonts) if fonts else None
    step = (w - 20) / max(1, len(text))

    for i, ch in enumerate(text):
        fsize = rng.randint(int(h * 0.56), int(h * 0.72))
        font = ImageFont.truetype(font_path, fsize) if font_path else ImageFont.load_default()
        color = (0, 0, 0, 255) if transparent_black else (
            (*(fg_color if fg_color else (rng.randint(10, 90), rng.randint(10, 90), rng.randint(10, 90))), 255)
        )
        tile = Image.new("RGBA", (int(h * 1.1), int(h * 1.1)), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        td.text((tile.width // 2, tile.height // 2), ch, fill=color, font=font, anchor="mm")
        if rotate_deg > 0:
            tile = tile.rotate(rng.uniform(-rotate_deg, rotate_deg), resample=Image.BICUBIC, expand=False)
        px = int(10 + i * step + step * 0.5 - tile.width / 2 + rng.randint(-2, 2))
        py = int(h / 2 - tile.height / 2 + rng.randint(-4, 4))
        im.alpha_composite(tile, (px, py))

    draw = ImageDraw.Draw(im)
    for _ in range(noise_lines):
        lc = (0, 0, 0, 180) if transparent_black else (
            (*(distractor_color if distractor_color else (rng.randint(80, 190), rng.randint(80, 190), rng.randint(80, 190))), 255)
        )
        draw.line(
            [(rng.randint(0, w), rng.randint(0, h)), (rng.randint(0, w), rng.randint(0, h))],
            fill=lc,
            width=rng.randint(1, 2),
        )
    for _ in range(noise_dots):
        dc = (0, 0, 0, 200) if transparent_black else (
            (*(distractor_color if distractor_color else (rng.randint(40, 200), rng.randint(40, 200), rng.randint(40, 200))), 255)
        )
        x, y = rng.randint(0, w - 1), rng.randint(0, h - 1)
        draw.point((x, y), fill=dc)

    if blur > 0 and not transparent_black:
        im = im.filter(ImageFilter.GaussianBlur(radius=blur))

    if transparent_black:
        return to_bytes(im, "PNG")
    if jpeg_quality is not None:
        return to_bytes(im, "JPEG", quality=jpeg_quality)
    return to_bytes(im.convert("RGB"), "PNG")


def make_textured_bg(rng: random.Random, w: int = 320, h: int = 160, complexity: str = "medium") -> np.ndarray:
    """Create rich photographic-like synthetic background with smooth gradients, hills, shapes & grain."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c1 = np.array([rng.randint(20, 200) for _ in range(3)], dtype=np.float32)
    c2 = np.array([rng.randint(40, 240) for _ in range(3)], dtype=np.float32)
    angle = rng.uniform(0, math.pi)
    t = (xx / w) * math.cos(angle) + (yy / h) * math.sin(angle)
    t = (t - t.min()) / max(1e-5, (t.max() - t.min()))
    img = (c1[None, None, :] * (1 - t[..., None]) + c2[None, None, :] * t[..., None])

    # Add multi-frequency sinusoidal waves (landscape/cloud texture)
    freqs = 4 if complexity == "medium" else 9
    for _ in range(freqs):
        fx = rng.uniform(0.015, 0.12 if complexity == "hard" else 0.06)
        fy = rng.uniform(0.015, 0.12 if complexity == "hard" else 0.06)
        ph = rng.uniform(0, 6.28)
        amp = rng.uniform(8, 28)
        ch_w = np.array([rng.uniform(-1, 1) for _ in range(3)], dtype=np.float32)
        img += np.sin(xx * fx + yy * fy + ph)[..., None] * amp * ch_w[None, None, :]

    arr = np.clip(img, 0, 255).astype(np.uint8)
    n_shapes = 12 if complexity == "medium" else 28
    for _ in range(n_shapes):
        col = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        kind = rng.choice(["circle", "line", "poly"])
        if kind == "circle":
            cv2.circle(arr, (rng.randint(0, w), rng.randint(0, h)), rng.randint(8, 42), col, -1 if rng.random() < 0.6 else 2)
        elif kind == "line":
            cv2.line(arr, (rng.randint(0, w), rng.randint(0, h)), (rng.randint(0, w), rng.randint(0, h)), col, rng.randint(1, 3))
        else:
            pts = np.array([[rng.randint(0, w), rng.randint(0, h)] for _ in range(3)], np.int32)
            cv2.fillPoly(arr, [pts], col)

    if complexity == "hard":
        noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 10, arr.shape)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return arr  # RGB


def make_jigsaw_mask(size: int = 48, tab_r: int = 8, jigsaw: bool = True) -> np.ndarray:
    """Create square or classic concave+convex jigsaw puzzle piece alpha mask (uint8 0/255)."""
    pad = tab_r if jigsaw else 0
    full = size + 2 * pad
    mask = np.zeros((full, full), dtype=np.uint8)
    mask[pad : pad + size, pad : pad + size] = 255
    if jigsaw:
        # Protruding tab on top & right
        cv2.circle(mask, (pad + size // 2, pad), tab_r, 255, -1)
        cv2.circle(mask, (pad + size, pad + size // 2), tab_r, 255, -1)
        # Indented slot on left
        cv2.circle(mask, (pad, pad + size // 2), tab_r - 1, 0, -1)
    return mask


def make_slider_pair(rng: random.Random, mode: str) -> Tuple[bytes, bytes, int, int, bool]:
    """Generate (target_bytes, bg_bytes, true_x, true_y, simple_target).

    Modes:
      - clean_crop: simple_target=True exact crop + crisp notch border
      - rgba_jigsaw: concave/convex jigsaw piece placed on transparent vertical strip
      - realistic_shadow: real-world Geetest-like darkened gap + inner glow + bright piece rim
      - weak_edge_jpeg: low-contrast soft-shadow gap + heavy JPEG compression (quality=55)
    """
    w, h = 320, 160
    bg_rgb = make_textured_bg(rng, w, h, complexity="hard" if mode in ("realistic_shadow", "weak_edge_jpeg") else "medium")
    jigsaw = mode != "clean_crop"
    mask = make_jigsaw_mask(size=44, tab_r=8, jigsaw=jigsaw)
    mh, mw = mask.shape
    true_x = rng.randint(95, w - mw - 12)
    true_y = rng.randint(12, h - mh - 12)

    # Extract original piece from clean background
    patch = bg_rgb[true_y : true_y + mh, true_x : true_x + mw].copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    bg_with_gap = bg_rgb.copy()
    roi = bg_with_gap[true_y : true_y + mh, true_x : true_x + mw].astype(np.float32)
    m_bool = mask > 0

    # Tight opaque offset inside mask (left side has an indented slot, so col 0..pad-1 is empty).
    ys_m, xs_m = np.where(mask > 0)
    off_x, off_y = int(xs_m.min()), int(ys_m.min())

    if mode == "clean_crop":
        roi[m_bool] *= 0.45
        bg_with_gap[true_y : true_y + mh, true_x : true_x + mw] = roi.astype(np.uint8)
        cv2.drawContours(bg_with_gap[true_y : true_y + mh, true_x : true_x + mw], contours, -1, (240, 240, 240), 2)
        cv2.drawContours(patch, contours, -1, (240, 240, 240), 2)
        return to_bytes(Image.fromarray(patch), "PNG"), to_bytes(Image.fromarray(bg_with_gap), "PNG"), true_x, true_y, True

    if mode == "rgba_jigsaw":
        roi[m_bool] *= 0.45
        bg_with_gap[true_y : true_y + mh, true_x : true_x + mw] = roi.astype(np.uint8)
        cv2.drawContours(bg_with_gap[true_y : true_y + mh, true_x : true_x + mw], contours, -1, (255, 255, 255), 2)
        cv2.drawContours(patch, contours, -1, (255, 255, 255), 2)
        strip = np.zeros((h, mw + 16, 4), dtype=np.uint8)
        sx = rng.randint(2, 12)
        strip[true_y : true_y + mh, sx : sx + mw, :3] = patch
        strip[true_y : true_y + mh, sx : sx + mw, 3] = mask
        return to_bytes(Image.fromarray(strip, "RGBA"), "PNG"), to_bytes(Image.fromarray(bg_with_gap), "JPEG", 88), true_x + off_x, true_y + off_y, False

    if mode == "realistic_shadow":
        # Darkened gap + shifted inner shadow + subtle rim + optional decoy faint notch
        roi[m_bool] = roi[m_bool] * 0.35 + 10
        bg_with_gap[true_y : true_y + mh, true_x : true_x + mw] = np.clip(roi, 0, 255).astype(np.uint8)
        cv2.drawContours(bg_with_gap[true_y : true_y + mh, true_x : true_x + mw], contours, -1, (20, 20, 20), 2)
        cv2.drawContours(bg_with_gap[true_y : true_y + mh, true_x : true_x + mw], contours, -1, (230, 230, 210), 1)
        # Piece gets bright highlight rim (different brightness from gap — tests edge matching!)
        cv2.drawContours(patch, contours, -1, (250, 245, 190), 2)
        strip = np.zeros((h, mw + 12, 4), dtype=np.uint8)
        sx = rng.randint(1, 8)
        strip[true_y : true_y + mh, sx : sx + mw, :3] = patch
        strip[true_y : true_y + mh, sx : sx + mw, 3] = mask
        return to_bytes(Image.fromarray(strip, "RGBA"), "PNG"), to_bytes(Image.fromarray(bg_with_gap), "JPEG", 78), true_x + off_x, true_y + off_y, False

    # weak_edge_jpeg: subtle darkening, no bright rim, blurred & heavily JPEG compressed
    roi[m_bool] = roi[m_bool] * 0.62
    bg_with_gap[true_y : true_y + mh, true_x : true_x + mw] = np.clip(roi, 0, 255).astype(np.uint8)
    bg_with_gap = cv2.GaussianBlur(bg_with_gap, (3, 3), 0.7)
    cv2.drawContours(patch, contours, -1, (190, 190, 190), 1)
    strip = np.zeros((h, mw + 10, 4), dtype=np.uint8)
    strip[true_y : true_y + mh, 4 : 4 + mw, :3] = patch
    strip[true_y : true_y + mh, 4 : 4 + mw, 3] = mask
    return to_bytes(Image.fromarray(strip, "RGBA"), "PNG"), to_bytes(Image.fromarray(bg_with_gap), "JPEG", 55), true_x + off_x, true_y + off_y, False


def make_det_scene(rng: random.Random) -> bytes:
    w, h = 344, 344
    bg = Image.fromarray(make_textured_bg(rng, w, h, complexity="medium")).convert("RGBA")
    n_chars = rng.randint(3, 5)
    placed = []
    for _ in range(n_chars):
        ch = rng.choice(COMMON_HANZI if CJK_FONTS and rng.random() < 0.7 else list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"))
        fp = rng.choice(CJK_FONTS) if ch in COMMON_HANZI and CJK_FONTS else (rng.choice(LATIN_FONTS) if LATIN_FONTS else None)
        fsize = rng.randint(34, 52)
        font = ImageFont.truetype(fp, fsize) if fp else ImageFont.load_default()
        tile = Image.new("RGBA", (fsize + 24, fsize + 24), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        # Stroke + bright fill like typical Chinese click captcha
        fill = (rng.randint(210, 255), rng.randint(150, 240), rng.randint(30, 100), 255)
        td.text((tile.width // 2, tile.height // 2), ch, fill=fill, font=font, anchor="mm", stroke_width=2, stroke_fill=(15, 15, 15, 255))
        tile = tile.rotate(rng.uniform(-35, 35), resample=Image.BICUBIC)
        for _try in range(25):
            cx = rng.randint(10, w - tile.width - 10)
            cy = rng.randint(10, h - tile.height - 10)
            if all(abs(cx - px) > 52 or abs(cy - py) > 52 for px, py in placed):
                placed.append((cx, cy))
                bg.alpha_composite(tile, (cx, cy))
                break
    return to_bytes(bg.convert("RGB"), "JPEG", 88)


def box_iou(a: List[int], b: List[int]) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, xx2 - xx1), max(0, yy2 - yy1)
    inter = iw * ih
    ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_ocr_group(
    name: str,
    cases: List[dict],
    py: PyRefEngines,
    rs: RustClient,
    beta: bool = False,
) -> dict:
    same_v15 = 0
    same_v15_ci = 0
    same_v16 = 0
    same_v16_ci = 0
    gt_rs = gt_v15 = gt_v16 = 0
    has_gt = 0
    t_rs, t_py15, t_py16 = [], [], []
    diffs_v15 = []
    diffs_v16 = []

    for c in cases:
        img = c["bytes"]
        gt = c.get("gt")
        kw = dict(
            beta=beta,
            png_fix=c.get("png_fix", False),
            colors=c.get("colors"),
            charset_range=c.get("charset_range"),
        )
        r_rs, ms_rs = rs.ocr(img, **kw)
        r_15, ms_15 = py.ocr(img, version="v15", **kw)
        r_16, ms_16 = py.ocr(img, version="v16", **kw)
        t_rs.append(ms_rs)
        t_py15.append(ms_15)
        t_py16.append(ms_16)

        if r_rs == r_15:
            same_v15 += 1
        elif len(diffs_v15) < 10:
            diffs_v15.append({"id": c["id"], "gt": gt, "rust": r_rs, "py_v15": r_15, "py_v16": r_16})
        if r_rs.lower() == r_15.lower():
            same_v15_ci += 1

        if r_rs == r_16:
            same_v16 += 1
        elif len(diffs_v16) < 10:
            diffs_v16.append({"id": c["id"], "gt": gt, "rust": r_rs, "py_v15": r_15, "py_v16": r_16})
        if r_rs.lower() == r_16.lower():
            same_v16_ci += 1

        if gt is not None:
            has_gt += 1
            if r_rs.lower() == gt.lower():
                gt_rs += 1
            if r_15.lower() == gt.lower():
                gt_v15 += 1
            if r_16.lower() == gt.lower():
                gt_v16 += 1

    n = len(cases)
    return {
        "group": name,
        "model": "beta" if beta else "default",
        "count": n,
        "exact_match_vs_py_v15": same_v15,
        "exact_match_vs_py_v15_pct": round(100.0 * same_v15 / n, 2) if n else 0.0,
        "ci_match_vs_py_v15": same_v15_ci,
        "ci_match_vs_py_v15_pct": round(100.0 * same_v15_ci / n, 2) if n else 0.0,
        "exact_match_vs_py_v16": same_v16,
        "exact_match_vs_py_v16_pct": round(100.0 * same_v16 / n, 2) if n else 0.0,
        "ci_match_vs_py_v16": same_v16_ci,
        "ci_match_vs_py_v16_pct": round(100.0 * same_v16_ci / n, 2) if n else 0.0,
        "labeled_count": has_gt,
        "gt_acc_rust_pct": round(100.0 * gt_rs / has_gt, 2) if has_gt else None,
        "gt_acc_py_v15_pct": round(100.0 * gt_v15 / has_gt, 2) if has_gt else None,
        "gt_acc_py_v16_pct": round(100.0 * gt_v16 / has_gt, 2) if has_gt else None,
        "gt_hits": {"rust": gt_rs, "py_v15": gt_v15, "py_v16": gt_v16},
        "avg_ms": {
            "rust": round(statistics.mean(t_rs), 2) if t_rs else 0.0,
            "py_v15": round(statistics.mean(t_py15), 2) if t_py15 else 0.0,
            "py_v16": round(statistics.mean(t_py16), 2) if t_py16 else 0.0,
        },
        "sample_diffs_vs_v15": diffs_v15,
        "sample_diffs_vs_v16": diffs_v16,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--models-dir", default="./models")
    ap.add_argument("--assets-dir", default="./assets")
    ap.add_argument("--repo-samples", default="./samples")
    ap.add_argument("--ocr-dir", default=None, help="Optional directory of your own OCR images")
    ap.add_argument("--det-dir", default=None, help="Optional directory of your own detection images")
    ap.add_argument("--labeled", action="store_true", help="Treat filename prefix before '_' as ground truth")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="Write detailed JSON report to file")
    args = ap.parse_args()

    py = PyRefEngines(Path(args.models_dir), Path(args.assets_dir))
    rs = RustClient(args.url)
    rng = random.Random(args.seed)

    # Warmup both sides
    yzm1_path = Path(args.repo_samples) / "yzm1.png"
    if yzm1_path.exists():
        wb = yzm1_path.read_bytes()
        for b in (False, True):
            rs.ocr(wb, beta=b)
            py.ocr(wb, beta=b)

    report: Dict[str, Any] = {"ocr": [], "detection": {}, "slide_match": [], "slide_comparison": {}}

    # Custom user OCR directory mode
    if args.ocr_dir:
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
        files = sorted(p for p in Path(args.ocr_dir).iterdir() if p.suffix.lower() in exts)
        custom_cases = []
        for p in files:
            gt = p.stem.split("_")[0] if args.labeled else None
            custom_cases.append({"id": p.name, "bytes": p.read_bytes(), "gt": gt})
        for beta in (False, True):
            res = run_ocr_group("user_ocr_dir", custom_cases, py, rs, beta=beta)
            report["ocr"].append(res)
            print(f"[OCR user_dir {'beta' if beta else 'def '}] n={res['count']} vs_v15={res['exact_match_vs_py_v15_pct']}% vs_v16={res['exact_match_vs_py_v16_pct']}% rust_ms={res['avg_ms']['rust']} py_ms={res['avg_ms']['py_v15']}")
    else:
        # 1. Real repo samples (yzm1 + yzm2 3 Chinese crops)
        real_cases = []
        if yzm1_path.exists():
            real_cases.append({"id": "yzm1.png", "bytes": yzm1_path.read_bytes(), "gt": "3n3D"})
        yzm2_path = Path(args.repo_samples) / "yzm2.jpeg"
        if yzm2_path.exists():
            im2 = Image.open(yzm2_path)
            for lbl, box in [("杯", (6, 186, 62, 246)), ("尾", (125, 166, 185, 226)), ("鸡", (226, 123, 288, 185))]:
                real_cases.append({"id": f"yzm2_{lbl}", "bytes": to_bytes(im2.crop(box)), "gt": lbl})

        # 2. Synthetic OCR suites (160 total images across 6 realistic categories)
        alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        clean_cases = [
            {"id": f"clean_{i}", "gt": (t := "".join(rng.choices(alphabet, k=4))), "bytes": make_text_captcha(rng, t, LATIN_FONTS)}
            for i in range(25)
        ]
        hard_latin = [
            {
                "id": f"noisy_{i}",
                "gt": (t := "".join(rng.choices(alphabet, k=rng.choice([4, 5])))),
                "bytes": make_text_captcha(
                    rng, t, LATIN_FONTS, w=200, h=68,
                    rotate_deg=22, noise_lines=5, noise_dots=120,
                    blur=rng.choice([0.0, 0.5, 0.8]),
                    jpeg_quality=rng.choice([None, 70, 55]),
                ),
            }
            for i in range(35)
        ]
        color_cases = []
        for i in range(20):
            cname, fg, dist = rng.choice([
                ("green", (20, 175, 35), (215, 45, 35)),
                ("blue", (25, 70, 220), (225, 130, 20)),
                ("red", (220, 25, 25), (30, 175, 45)),
            ])
            t = "".join(rng.choices(alphabet, k=4))
            color_cases.append({
                "id": f"color_{cname}_{i}",
                "gt": t,
                "colors": [cname],
                "bytes": make_text_captcha(rng, t, LATIN_FONTS, rotate_deg=14, noise_lines=7, noise_dots=140, fg_color=fg, distractor_color=dist),
            })

        rgba_cases = [
            {
                "id": f"rgba_{i}",
                "gt": (t := "".join(rng.choices(alphabet, k=4))),
                "png_fix": True,
                "bytes": make_text_captcha(rng, t, LATIN_FONTS, rotate_deg=12, transparent_black=True),
            }
            for i in range(20)
        ]

        chinese_cases = [
            {
                "id": f"zh_{i}",
                "gt": (t := "".join(rng.choices(COMMON_HANZI, k=rng.choice([1, 2, 4])))),
                "bytes": make_text_captcha(
                    rng, t, CJK_FONTS, w=max(84, len(t) * 58 + 20), h=68,
                    rotate_deg=18, noise_lines=2, noise_dots=40,
                    jpeg_quality=rng.choice([None, 80]),
                ),
            }
            for i in range(40)
        ]

        digits_cases = [
            {
                "id": f"digits_{i}",
                "gt": (t := "".join(rng.choices("0123456789", k=4))),
                "charset_range": 0,
                "bytes": make_text_captcha(rng, t, LATIN_FONTS, rotate_deg=20, noise_lines=4, noise_dots=90, blur=0.5),
            }
            for i in range(20)
        ]

        suites = [
            ("real_repo_samples", real_cases),
            ("alnum_clean", clean_cases),
            ("alnum_noisy_rot_jpeg", hard_latin),
            ("color_filter_hsv", color_cases),
            ("rgba_png_fix", rgba_cases),
            ("chinese_hanzi", chinese_cases),
            ("charset_preset_digits", digits_cases),
        ]

        for beta in (False, True):
            m = "beta" if beta else "default"
            print(f"\n=== OCR Suite ({m}) ===")
            for sname, scases in suites:
                res = run_ocr_group(sname, scases, py, rs, beta=beta)
                report["ocr"].append(res)
                print(
                    f"  {sname:22s} n={res['count']:2d} | "
                    f"match(v1.5)={res['exact_match_vs_py_v15']:2d}/{res['count']:2d} ({res['exact_match_vs_py_v15_pct']:6.2f}%) | "
                    f"match(v1.6)={res['exact_match_vs_py_v16']:2d}/{res['count']:2d} ({res['exact_match_vs_py_v16_pct']:6.2f}%) | "
                    f"GT acc: rust={res['gt_acc_rust_pct']:6.2f}% v1.5={res['gt_acc_py_v15_pct']:6.2f}% v1.6={res['gt_acc_py_v16_pct']:6.2f}% | "
                    f"ms: rust={res['avg_ms']['rust']:5.2f} py={res['avg_ms']['py_v15']:5.2f}"
                )

    # 3. Target Detection (20 scenes: yzm2 + 19 synthetic click captchas, or user dir)
    det_images: List[Tuple[str, bytes]] = []
    if args.det_dir:
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        det_images = [(p.name, p.read_bytes()) for p in sorted(Path(args.det_dir).iterdir()) if p.suffix.lower() in exts]
    else:
        yzm2_path = Path(args.repo_samples) / "yzm2.jpeg"
        if yzm2_path.exists():
            det_images.append(("yzm2.jpeg", yzm2_path.read_bytes()))
        for i in range(19):
            det_images.append((f"det_scene_{i}", make_det_scene(rng)))

    exact_count = 0
    px_diffs = []
    ious = []
    t_det_rs, t_det_py = [], []
    det_mismatches = []
    for name, b in det_images:
        pb, mpy = py.det(b)
        rb, mrs = rs.det(b)
        t_det_py.append(mpy)
        t_det_rs.append(mrs)
        if len(pb) == len(rb):
            exact_count += 1
        else:
            det_mismatches.append({"id": name, "py_n": len(pb), "rs_n": len(rb)})
        # Greedy match each python box to best rust box
        for pbox in pb:
            if not rb:
                ious.append(0.0)
                continue
            best = max(rb, key=lambda rbox: box_iou(pbox, rbox))
            ious.append(box_iou(pbox, best))
            px_diffs.extend(abs(a - c) for a, c in zip(pbox, best))

    report["detection"] = {
        "count": len(det_images),
        "same_box_count": exact_count,
        "same_box_count_pct": round(100.0 * exact_count / len(det_images), 2) if det_images else 0.0,
        "total_py_boxes": len(ious),
        "mean_iou": round(statistics.mean(ious), 4) if ious else 0.0,
        "min_iou": round(min(ious), 4) if ious else 0.0,
        "mean_coord_diff_px": round(statistics.mean(px_diffs), 3) if px_diffs else 0.0,
        "max_coord_diff_px": max(px_diffs) if px_diffs else 0,
        "avg_ms": {
            "rust": round(statistics.mean(t_det_rs), 2) if t_det_rs else 0.0,
            "py": round(statistics.mean(t_det_py), 2) if t_det_py else 0.0,
        },
        "count_mismatches": det_mismatches[:10],
    }
    print(f"\n=== Target Detection (n={len(det_images)}, {len(ious)} boxes) ===")
    print(" ", json.dumps(report["detection"], ensure_ascii=False))

    # 4. Slide match across 4 difficulty tiers (15 each = 60 pairs!)
    print("\n=== Slide Match (tolerance <= 3px of ground truth x) ===")
    for mode in ("clean_crop", "rgba_jigsaw", "realistic_shadow", "weak_edge_jpeg"):
        n_pairs = 15
        rs_ok = py_ok = agree_3px = 0
        rs_errs, py_errs, rs_py_dx = [], [], []
        t_sm_rs, t_sm_py = [], []
        examples = []
        for i in range(n_pairs):
            tb, bb, tx, ty, simple = make_slider_pair(rng, mode)
            r_rs, mrs = rs.slide_match(tb, bb, simple_target=simple)
            r_py, mpy = py.slide_match_v15(tb, bb, simple_target=simple)
            t_sm_rs.append(mrs)
            t_sm_py.append(mpy)
            ex_rs = abs(r_rs["target"][0] - tx)
            ex_py = abs(r_py["target"][0] - tx)
            dx_between = abs(r_rs["target"][0] - r_py["target"][0])
            rs_errs.append(ex_rs)
            py_errs.append(ex_py)
            rs_py_dx.append(dx_between)
            if ex_rs <= 3:
                rs_ok += 1
            if ex_py <= 3:
                py_ok += 1
            if dx_between <= 3:
                agree_3px += 1
            if ex_rs > 3 or ex_py > 3:
                if len(examples) < 5:
                    examples.append({
                        "i": i, "true_x": tx,
                        "rust_x": r_rs["target"][0], "rust_conf": round(r_rs["confidence"], 3),
                        "py_x": r_py["target"][0], "py_conf": round(r_py["confidence"], 3),
                    })
        entry = {
            "mode": mode,
            "count": n_pairs,
            "rust_hit_3px": rs_ok,
            "rust_hit_pct": round(100.0 * rs_ok / n_pairs, 2),
            "py_cv2_hit_3px": py_ok,
            "py_cv2_hit_pct": round(100.0 * py_ok / n_pairs, 2),
            "agree_within_3px": agree_3px,
            "agree_pct": round(100.0 * agree_3px / n_pairs, 2),
            "median_err_px": {"rust": statistics.median(rs_errs), "py": statistics.median(py_errs)},
            "avg_ms": {"rust": round(statistics.mean(t_sm_rs), 2), "py": round(statistics.mean(t_sm_py), 2)},
            "miss_examples": examples,
        }
        report["slide_match"].append(entry)
        print(
            f"  {mode:18s} n={n_pairs} | "
            f"rust_hit={rs_ok:2d}/{n_pairs} ({entry['rust_hit_pct']:6.2f}%) | "
            f"py_cv2_hit={py_ok:2d}/{n_pairs} ({entry['py_cv2_hit_pct']:6.2f}%) | "
            f"agree={agree_3px:2d}/{n_pairs} | "
            f"ms: rust={entry['avg_ms']['rust']:5.2f} py={entry['avg_ms']['py']:5.2f}"
        )

    # 5. Slide comparison (20 pairs)
    sc_exact = 0
    t_sc_rs, t_sc_py = [], []
    for i in range(20):
        bg = make_textured_bg(rng, 300, 150, complexity="medium")
        gap = bg.copy()
        gx, gy = rng.randint(50, 220), rng.randint(15, 90)
        # Ensure strong pixel difference (>80) as required by slide_comparison
        patch = gap[gy : gy + 40, gx : gx + 40].astype(np.int16)
        patch = np.where(patch > 128, patch - 115, patch + 115)
        gap[gy : gy + 40, gx : gx + 40] = np.clip(patch, 0, 255).astype(np.uint8)
        tb, bb = to_bytes(Image.fromarray(gap), "PNG"), to_bytes(Image.fromarray(bg), "PNG")
        r_rs, mrs = rs.slide_comparison(tb, bb)
        r_py, mpy = py.slide_comparison_v15(tb, bb)
        t_sc_rs.append(mrs)
        t_sc_py.append(mpy)
        if r_rs == r_py:
            sc_exact += 1
    report["slide_comparison"] = {
        "count": 20,
        "exact_match": sc_exact,
        "exact_match_pct": round(100.0 * sc_exact / 20, 2),
        "avg_ms": {"rust": round(statistics.mean(t_sc_rs), 2), "py": round(statistics.mean(t_sc_py), 2)},
    }
    print(f"\n=== Slide Comparison (n=20) === exact={sc_exact}/20 (100.00%={sc_exact==20}) rust_ms={report['slide_comparison']['avg_ms']['rust']} py_ms={report['slide_comparison']['avg_ms']['py']}")

    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON report to {args.out}")


if __name__ == "__main__":
    main()
