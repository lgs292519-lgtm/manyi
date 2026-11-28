"""Local manga text detection, Japanese OCR and Chinese lettering.

The CTD ONNX tensor interface and bottom/right letterboxing are documented by
dmMaze/comic-text-detector (GPL-3.0):
https://github.com/dmMaze/comic-text-detector/blob/master/inference.py
https://github.com/dmMaze/comic-text-detector/blob/master/basemodel.py
https://github.com/dmMaze/comic-text-detector/blob/master/utils/imgproc_utils.py
This is an independent, small ONNX adapter; no upstream implementation is vendored.
OCR defaults to genshiai-daichi/baberu-ocr (Apache-2.0) when its ONNX files are
installed, with kha-white/manga-ocr-base (Apache-2.0) as the batched GPU option.
Model licenses remain with their model files.

Coordinates are original-image pixel coordinates with exclusive right/bottom
edges. ``_mask`` is a PRIVATE uint8 crop (same size as bbox), never a JSON field.
``process`` and ``erase_and_render`` can safely be called by a threaded service.
"""

from __future__ import annotations

import logging
import importlib.util
import math
import os
from pathlib import Path
import re
import threading
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LOG = logging.getLogger(__name__)


def _bounded_box(box, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = box
    return [max(0, min(width, int(math.floor(x1)))),
            max(0, min(height, int(math.floor(y1)))),
            max(0, min(width, int(math.ceil(x2)))),
            max(0, min(height, int(math.ceil(y2))))]


def _reading_order(regions: list[dict]) -> list[dict]:
    """Group overlapping text rows; read a row from right to left.

    Adjacent vertical balloons belong to one row even when their tops differ.
    Long balloons cannot join disjoint rows by chaining through their full height.
    """
    rows: list[list[dict]] = []
    for region in sorted(regions, key=lambda r: (r["bbox"][1], -r["bbox"][2])):
        x1, y1, x2, y2 = region["bbox"]
        chosen = None
        for row in rows:
            anchor = row[0]["bbox"]
            overlap = min(y2, anchor[3]) - max(y1, anchor[1])
            shorter = min(y2 - y1, anchor[3] - anchor[1])
            top_distance = abs(y1 - anchor[1])
            if overlap >= 0.35 * shorter and top_distance <= max(24, shorter * 0.7):
                chosen = row
                break
        if chosen is None:
            rows.append([region])
        else:
            chosen.append(region)
    result = []
    for row in rows:
        result.extend(sorted(row, key=lambda r: (-r["bbox"][2], r["bbox"][1])))
    return result


def _has_ink(rgb: np.ndarray) -> bool:
    if not rgb.size:
        return False
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # In particular, never pass a white/flat image to a generative OCR model.
    return (float(gray.std()) >= 6.0 and
            int(gray.max()) - int(gray.min()) >= 28 and
            np.count_nonzero(gray < 220) >= max(4, gray.size * 0.002))


def _refine_mask(rgb: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Keep detector-supported character components, not whole balloon boxes."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    seed = np.asarray(probability > 0.28, np.uint8)
    if not seed.any():
        return seed
    # Connect anti-aliased parts of a glyph, while avoiding distant illustration.
    background = float(np.percentile(gray, 80))
    cutoff = min(220, max(60, background - 24))
    dark = (gray < cutoff).astype(np.uint8)
    light = (gray > max(180, float(np.percentile(gray, 20)) + 35)).astype(np.uint8)
    # White lettering on a dark background needs the inverse polarity.
    foreground = dark if background >= 150 else light
    n, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, 8)
    supported = np.bincount(labels[seed != 0].ravel(), minlength=n)
    selected = np.zeros(n, dtype=bool)
    area_limit = max(24, gray.size * 0.28)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if supported[i] > 0 and 1 <= area <= area_limit:
            # A contour around a balloon often touches every side of the crop.
            component_w = int(stats[i, cv2.CC_STAT_WIDTH])
            component_h = int(stats[i, cv2.CC_STAT_HEIGHT])
            spanning = component_w >= gray.shape[1] * 0.97 and component_h >= gray.shape[0] * 0.97
            if not spanning or supported[i] / area > 0.5:
                selected[i] = True
    mask = selected[labels].astype(np.uint8) * 255
    # Retain high-confidence light outlines too. A manga effect often has a
    # black glyph with a thick white stroke; keeping only dark connected
    # components would leave a recognisable white copy of the old lettering.
    strong = probability > 0.55
    if float(strong.mean()) <= 0.42:
        mask[strong] = 255
    # A restrained fallback accommodates coloured lettering without accepting a
    # large mask over an illustration. It is still confined to the detected box.
    if not mask.any() and 0.002 <= float(seed.mean()) <= 0.38:
        mask = seed * 255
    radius = max(1, min(4, round(min(gray.shape) * 0.025)))
    if mask.any():
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                       (radius * 2 + 1,) * 2))
    return mask


class MangaVision:
    """CTD/OpenCV detection plus Baberu CPU or batched Manga OCR on CUDA."""

    def __init__(self, models_dir: Path, device: str = "auto"):
        self.models_dir = Path(models_dir)
        self.detector_path = self.models_dir / "comictextdetector.pt.onnx"
        self.ocr_path = self.models_dir / "manga-ocr-base"
        if not self.detector_path.is_file():
            raise FileNotFoundError(f"漫画文字检测模型缺失：{self.detector_path}")
        self._requested_device = device
        self.device = device
        self._net = None
        self._ocr = None
        self._baberu = None
        self._processor = None
        self._tokenizer = None
        self._lock = threading.RLock()
        self.confidence_threshold = 0.4
        self.nms_threshold = 0.35
        self.batch_size = 4
        self.max_regions = 80
        requested_engine = os.environ.get("MANGA_OCR_ENGINE", "auto").lower()
        if requested_engine not in {"auto", "manga", "baberu"}:
            raise ValueError("MANGA_OCR_ENGINE must be auto, manga or baberu")
        baberu_root = self.models_dir / "baberu-ocr"
        baberu_ready = all((baberu_root / name).is_file() for name in [
            "onnx/vision_fp16.onnx", "onnx/decoder_prefill_int8.onnx",
            "onnx/decoder_step_int8.onnx", "tokenizer/vocab.json", "onnx_infer.py"])
        self.ocr_engine = ("baberu" if baberu_ready else "manga") if requested_engine == "auto" else requested_engine
        if self.ocr_engine == "baberu" and not baberu_ready:
            raise FileNotFoundError(f"Baberu OCR 模型或官方推理代码不完整：{baberu_root}")
        if self.ocr_engine == "manga" and not (self.ocr_path / "config.json").is_file():
            raise FileNotFoundError(f"漫画 OCR 模型缺失：{self.ocr_path}")

    def prepare(self) -> None:
        """Load real model files before service readiness, without fake OCR.

        On return, ``ocr_engine`` and ``device`` describe the selected, loaded
        engine. Errors propagate so the service can show a startup failure.
        """
        with self._lock:
            self._load_detector()
            self._load_ocr()

    def _load_detector(self):
        if self._net is None:
            self._net = cv2.dnn.readNetFromONNX(str(self.detector_path))
            self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def _load_ocr(self):
        if self.ocr_engine == "baberu":
            if self._baberu is None:
                self._load_baberu()
            return
        if self._ocr is not None:
            return
        import torch
        from transformers import AutoTokenizer, ViTImageProcessor, VisionEncoderDecoderModel
        if self._requested_device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self._requested_device
        if str(self.device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("请求了 CUDA OCR，但当前 PyTorch 无法使用 CUDA")
        self._processor = ViTImageProcessor.from_pretrained(str(self.ocr_path), local_files_only=True)
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.ocr_path), local_files_only=True, tokenizer_type="bert-japanese")
        dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
        model = VisionEncoderDecoderModel.from_pretrained(
            str(self.ocr_path), local_files_only=True, torch_dtype=dtype)
        model.to(self.device).eval()
        self._ocr = model
        LOG.info("Manga OCR loaded on %s; batch size %d", self.device, self.batch_size)

    def _load_baberu(self):
        """Use the reviewed official Apache-2.0 decoder, kept with its LICENSE.

        https://huggingface.co/genshiai-daichi/baberu-ocr/blob/main/onnx_infer.py
        Only session threading is configured locally; decoding is upstream's.
        """
        import onnxruntime as ort
        root = self.models_dir / "baberu-ocr"
        script = root / "onnx_infer.py"
        if not script.is_file():
            raise FileNotFoundError(f"Baberu OCR 官方推理代码缺失：{script}")
        spec = importlib.util.spec_from_file_location("manyi_baberu_official", script)
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        # Avoid three independent inference-session pools busy-waiting on all
        # CPU cores while the translation LLM also uses CPU expert offloading.
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = max(1, int(os.environ.get("MANGA_OCR_THREADS", "4")))
        session_options.inter_op_num_threads = 1
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        engine = official.BaberuOnnxOCR.__new__(official.BaberuOnnxOCR)
        for attribute, filename in [("vis", "vision_fp16.onnx"),
                                    ("pre", "decoder_prefill_int8.onnx"),
                                    ("stp", "decoder_step_int8.onnx")]:
            setattr(engine, attribute, ort.InferenceSession(str(root / "onnx" / filename),
                    sess_options=session_options, providers=["CPUExecutionProvider"]))
        engine.vocab = official.Vocab(root / "tokenizer" / "vocab.json")
        self._baberu = engine
        self.device = "cpu"
        LOG.info("Baberu OCR loaded on CPU (%s threads)", session_options.intra_op_num_threads)

    def _detect(self, rgb: np.ndarray) -> list[dict]:
        self._load_detector()
        height, width = rgb.shape[:2]
        side = 1024
        ratio = min(side / width, side / height)
        resized_w, resized_h = max(1, round(width * ratio)), max(1, round(height * ratio))
        resized = cv2.resize(rgb, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((side, side, 3), dtype=np.uint8)
        canvas[:resized_h, :resized_w] = resized
        # PIL already supplies RGB, exactly the colour order used by CTD DNN.
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (side, side), swapRB=False)
        self._net.setInput(blob)
        outputs = self._net.forward(self._net.getUnconnectedOutLayersNames())
        predictions = None
        mask_output = None
        line_output = None
        for output in outputs:
            if output.ndim == 3 and output.shape[-1] >= 6:
                predictions = output[0]
            elif output.ndim == 4 and output.shape[1] == 1:
                mask_output = output[0, 0]
            elif output.ndim == 4 and output.shape[1] == 2:
                line_output = output[0, 0]
        if predictions is None or mask_output is None:
            raise RuntimeError(f"无法识别 CTD ONNX 输出：{[list(o.shape) for o in outputs]}")
        # OpenCV versions may return mask and line maps in different positions;
        # channel count above disambiguates them without relying on output names.
        mask_square = cv2.resize(mask_output, (side, side), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask_square[:resized_h, :resized_w], (width, height),
                          interpolation=cv2.INTER_LINEAR)
        scores = predictions[:, 4] * np.max(predictions[:, 5:], axis=1)
        viable = np.flatnonzero(np.isfinite(scores) & (scores >= self.confidence_threshold))
        predictions, scores = predictions[viable], scores[viable]
        valid_geometry = np.isfinite(predictions[:, :4]).all(axis=1) & (predictions[:, 2:4] > 0).all(axis=1)
        predictions, scores = predictions[valid_geometry], scores[valid_geometry]
        xywh = predictions[:, :4].copy()
        xywh[:, :2] -= xywh[:, 2:] / 2
        kept = (cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(),
                                 self.confidence_threshold, self.nms_threshold)
                if len(predictions) else [])
        proposals = []
        for index in np.asarray(kept).reshape(-1)[:self.max_regions]:
            x, y, w, h = xywh[index]
            proposals.append(([x * width / resized_w - 2, y * height / resized_h - 2,
                               (x + w) * width / resized_w + 2,
                               (y + h) * height / resized_h + 2], float(scores[index])))
        if line_output is not None:
            line_square = cv2.resize(line_output, (side, side), interpolation=cv2.INTER_LINEAR)
            lines = cv2.resize(line_square[:resized_h, :resized_w], (width, height))
            # CTD has a second DBNet text-line head. It recovers real lettering
            # such as signs/handwriting that the balloon-block head can miss.
            proposals.extend(self._line_proposals(lines, mask, proposals, rgb))
        # The detector sometimes predicts both a whole bubble and one column
        # inside it. Retaining both makes OCR and lettering duplicate that text.
        proposals = self._remove_contained(proposals)
        regions = []
        for coordinates, confidence in proposals:
            # Map using actual rounded dimensions, avoiding a 1px drift on
            # very narrow/tall images. Bottom/right padding has zero origin.
            box = _bounded_box(coordinates, width, height)
            x1, y1, x2, y2 = box
            if x2 - x1 < 5 or y2 - y1 < 7:
                continue
            crop = rgb[y1:y2, x1:x2]
            probabilities = mask[y1:y2, x1:x2]
            if not _has_ink(crop) or np.count_nonzero(probabilities > 0.28) < max(5, probabilities.size * 0.002):
                continue
            local_mask = _refine_mask(crop, probabilities)
            if not local_mask.any():
                continue
            regions.append({"bbox": box, "source": "", "confidence": round(confidence, 3),
                            "_mask": local_mask})
        return _reading_order(regions)

    @staticmethod
    def _remove_contained(proposals):
        ordered = sorted(proposals, key=lambda p: (p[0][2] - p[0][0]) * (p[0][3] - p[0][1]), reverse=True)
        kept = []
        for box, score in ordered:
            area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
            if any(max(0, min(box[2], other[2]) - max(box[0], other[0])) *
                   max(0, min(box[3], other[3]) - max(box[1], other[1])) / area > 0.94
                   for other, _ in kept):
                continue
            kept.append((box, score))
        return kept

    @staticmethod
    def _line_proposals(lines, mask, existing, rgb=None):
        height, width = lines.shape
        contours, _ = cv2.findContours(np.uint8(lines > 0.3), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        proposals = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if min(w, h) < 3 or w * h < 50:
                continue
            polygon = np.zeros((h, w), np.uint8)
            cv2.drawContours(polygon, [contour - np.array([[[x, y]]])], -1, 1, -1)
            score = float(lines[y:y+h, x:x+w][polygon != 0].mean())
            if score < 0.6:
                continue
            if any(max(0, min(x+w, b[2]) - max(x, b[0])) *
                   max(0, min(y+h, b[3]) - max(y, b[1])) > w*h*0.55
                   for b, _ in existing):
                continue
            padding = max(3, round(min(w, h) * 0.6))
            x1, y1, x2, y2 = _bounded_box([x-padding, y-padding, x+w+padding, y+h+padding], width, height)
            support = mask[y1:y2, x1:x2] > 0.55
            count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(support), 8)
            # A few isolated high-score pixels on neighbouring artwork should
            # not stretch a sign's crop down to an unrelated caption.
            valid = np.zeros(count, dtype=bool)
            valid[1:] = stats[1:, cv2.CC_STAT_AREA] >= 8
            support = valid[labels]
            if rgb is not None and support.any():
                colours = rgb[y1:y2, x1:x2][support].astype(np.int16)
                # Weak line-only responses on highly coloured decorative
                # strokes often crop half a sound effect and make OCR invent
                # words. Regular CTD block detections remain unrestricted.
                if np.mean(np.ptp(colours, axis=1) > 90) > 0.45:
                    continue
            # Both independent heads must support extra text. Tighten to the
            # character head to avoid a weak line response extending into art.
            ys, xs = np.nonzero(support)
            if len(xs) < 12:
                continue
            box = [x1 + int(xs.min()) - 3, y1 + int(ys.min()) - 3,
                   x1 + int(xs.max()) + 4, y1 + int(ys.max()) + 4]
            proposals.append((box, score))
        return proposals

    def _recognize(self, crops: list[Image.Image]) -> list[str]:
        if not crops:
            return []
        self._load_ocr()
        if self.ocr_engine == "baberu":
            result = []
            for crop in crops:
                text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", self._baberu(crop))).strip()
                result.append(text if any(character.isalnum() for character in text) else "")
            return result
        import torch
        texts = []
        for offset in range(0, len(crops), self.batch_size):
            batch = [crop.convert("L").convert("RGB") for crop in crops[offset:offset + self.batch_size]]
            pixels = self._processor(images=batch, return_tensors="pt").pixel_values
            pixels = pixels.to(device=self.device, dtype=next(self._ocr.parameters()).dtype)
            try:
                with torch.inference_mode():
                    tokens = self._ocr.generate(pixels, max_new_tokens=220, num_beams=1,
                                                do_sample=False, use_cache=True)
            except torch.cuda.OutOfMemoryError:
                # One dense page should not bring down a running browser service.
                del pixels
                torch.cuda.empty_cache()
                if len(batch) == 1:
                    raise
                previous = self.batch_size
                self.batch_size = 1
                try:
                    texts.extend(self._recognize(batch))
                finally:
                    self.batch_size = previous
                continue
            for text in self._tokenizer.batch_decode(tokens, skip_special_tokens=True):
                text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).strip()
                # Suppress empty/punctuation-only generative output. Real kana,
                # kanji, Latin letters and digits remain eligible for translation.
                if not any(character.isalnum() for character in text):
                    text = ""
                texts.append(text)
        return texts

    def process(self, image: Image.Image) -> list[dict]:
        image = image.convert("RGB")
        rgb = np.asarray(image)
        if not _has_ink(rgb):
            return []
        with self._lock:
            height, width = rgb.shape[:2]
            if height > 2200 and height > width * 2.5:
                # Keep narrow webtoon lettering at page-like scale. Each mask
                # remains a small bbox crop, never a copy of the whole strip.
                tile_height, overlap = 2048, 384
                starts = list(range(0, max(1, height - tile_height + 1), tile_height - overlap))
                if starts[-1] + tile_height < height:
                    starts.append(max(0, height - tile_height))
                candidates = []
                for top in starts:
                    tile = rgb[top:min(height, top + tile_height)]
                    if not _has_ink(tile):
                        continue
                    for region in self._detect(tile):
                        box = region["bbox"]
                        clipped = ((top > 0 and box[1] <= 3) or
                                   (top + tile.shape[0] < height and box[3] >= tile.shape[0] - 3))
                        region["_tile_clipped"] = clipped
                        region["bbox"] = [box[0], box[1] + top, box[2], box[3] + top]
                        candidates.append(region)
                regions = self._deduplicate_tiles(candidates)
            else:
                regions = self._detect(rgb)
            texts = self._recognize([image.crop(region["bbox"]) for region in regions])
        result = []
        for region, text in zip(regions, texts):
            if text:
                region["source"] = text
                result.append(region)
        return result

    @staticmethod
    def _deduplicate_tiles(candidates: list[dict]) -> list[dict]:
        # Prefer a complete balloon over a higher-confidence seam fragment.
        candidates.sort(key=lambda r: (not r.get("_tile_clipped", False),
                                        r["confidence"]), reverse=True)
        kept = []
        for region in candidates:
            a = region["bbox"]
            a_area = (a[2] - a[0]) * (a[3] - a[1])
            duplicate = False
            for previous in kept:
                b = previous["bbox"]
                intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                b_area = (b[2] - b[0]) * (b[3] - b[1])
                if intersection / max(1, a_area + b_area - intersection) > 0.35 or intersection / max(1, min(a_area, b_area)) > 0.8:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(region)
        for region in kept:
            region.pop("_tile_clipped", None)
        return _reading_order(kept)

    def erase_and_render(self, image: Image.Image, regions: list[dict]) -> Image.Image:
        return erase_and_render(image, regions)


FONT_DIR = Path(__file__).resolve().parent / "models" / "fonts"


def _font_path() -> str:
    """Pick a CJK font. Fonts are never shipped in the repository: either the
    open-licensed font fetched by download_models.py, or one the OS provides."""
    configured = os.environ.get("MANYI_FONT") or os.environ.get("MANGA_FONT")
    downloaded = sorted(FONT_DIR.glob("*.[ot]t[fc]")) if FONT_DIR.is_dir() else []
    candidates = ([configured] if configured else []) + [str(p) for p in downloaded] + [
        str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"),
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("未找到中文字体：运行 python download_models.py 下载开源字体，"
                            "或把环境变量 MANYI_FONT 设为一个中文字体文件路径")


_FONT_CACHE: dict = {}


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    """Load a font size once; variable fonts (Noto Sans SC) get a bold-ish weight
    because thin strokes disappear in small manga balloons."""
    key = (path, size)
    font = _FONT_CACHE.get(key)
    if font is None:
        font = ImageFont.truetype(path, size)
        try:
            axes = font.get_variation_axes()
            weight = float(os.environ.get("MANYI_FONT_WEIGHT", "650"))
            font.set_variation_by_axes([max(a["minimum"], min(a["maximum"], weight)) if
                                        str(a.get("name", b"")).lower().find("weight") >= 0 or i == 0
                                        else a["default"] for i, a in enumerate(axes)])
        except Exception:
            pass  # static font
        if len(_FONT_CACHE) > 512:
            _FONT_CACHE.clear()
        _FONT_CACHE[key] = font
    return font


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines = []
    closing = set("，。！？；：、,.!?;:…—）】》」』〉〕％%")
    opening = set("（【《「『〈〔")
    for paragraph in text.splitlines() or [text]:
        line = ""
        for character in paragraph:
            if line and font.getlength(line + character) > width:
                if character in closing:
                    # Move one preceding character with the punctuation run;
                    # this avoids an orphan ! without forcing the whole bubble
                    # to a tiny font just to fit punctuation on a full line.
                    cut = len(line) - 1
                    while cut > 0 and line[cut] in closing:
                        cut -= 1
                    if cut > 0:
                        lines.append(line[:cut])
                        line = line[cut:] + character
                    else:
                        line += character
                elif line[-1] in opening:
                    lines.append(line[:-1])
                    line = line[-1] + character
                else:
                    lines.append(line)
                    line = character
            else:
                line += character
        lines.append(line)
    return lines


# Vertical presentation forms (U+FE10.., U+FE30..) for tategaki lettering.
_VERTICAL_FORMS = {
    "，": "︐", "、": "︑", "。": "︒", "：": "︓", "；": "︔", "！": "︕", "？": "︖",
    "…": "︙", "‥": "︰", "—": "︱", "–": "︲", "（": "︵", "）": "︶", "(": "︵", ")": "︶",
    "｛": "︷", "｝": "︸", "【": "︻", "】": "︼", "《": "︽", "》": "︾", "〈": "︿", "〉": "﹀",
    "「": "﹁", "」": "﹂", "『": "﹃", "』": "﹄", "“": "﹁", "”": "﹂", "‘": "﹃", "’": "﹄",
}
_ROTATE = set("~～ー-－=＝→←")
_SMALL_PUNCT = set("，、。．,.")
_NO_COLUMN_START = set("，、。：；！？!?…‥）)】》〉」』”’~～ー")
_BANG = set("!?！？")

# auto | vertical | horizontal. English targets are always horizontal.
LAYOUT = os.environ.get("MANYI_LAYOUT", "auto")


def _vertical_cells(text: str) -> list[list[str]]:
    """Split into paragraphs of cells. A run of 2-3 !/? becomes one cell
    (tate-chu-yoko), as does a short run of half-width digits."""
    paragraphs = []
    for paragraph in text.splitlines() or [text]:
        cells, i = [], 0
        paragraph = paragraph.strip()
        while i < len(paragraph):
            ch = paragraph[i]
            if ch in _BANG:
                j = i
                while j < len(paragraph) and paragraph[j] in _BANG and j - i < 3:
                    j += 1
                run = paragraph[i:j]
                cells.append(run if len(run) > 1 else ch)
                i = j
                continue
            if ch.isascii() and ch.isdigit():
                j = i
                while j < len(paragraph) and paragraph[j].isascii() and paragraph[j].isdigit():
                    j += 1
                if j - i <= 3:
                    cells.append(paragraph[i:j])
                    i = j
                    continue
            if ch == " ":
                i += 1
                continue
            cells.append(ch)
            i += 1
        if cells:
            paragraphs.append(cells)
    return paragraphs


def _vertical_columns(paragraphs: list[list[str]], per_column: int) -> list[list[str]]:
    columns = []
    for cells in paragraphs:
        column: list[str] = []
        for cell in cells:
            if len(column) >= per_column:
                if cell in _NO_COLUMN_START or cell[0] in _NO_COLUMN_START:
                    column.append(cell)  # hang punctuation at the column end
                    continue
                columns.append(column)
                column = []
            column.append(cell)
        if column:
            columns.append(column)
    return columns


def _vertical_fit(text: str, inner_w: int, inner_h: int, path: str):
    paragraphs = _vertical_cells(text)
    count = sum(len(p) for p in paragraphs)
    if not count:
        return None
    max_font = min(56, max(8, int(math.sqrt(inner_w * inner_h / count) * 1.3)))
    for font_size in range(max_font, 5, -1):
        pitch_y = font_size * 1.04
        pitch_x = font_size * 1.16
        per_column = int((inner_h + font_size * 0.04) // pitch_y)
        if per_column < 1:
            continue
        columns = _vertical_columns(paragraphs, per_column)
        width = len(columns) * pitch_x - (pitch_x - font_size)
        tallest = max(len(c) for c in columns) * pitch_y
        if width <= inner_w and tallest <= inner_h + pitch_y * 0.6:
            return font_size, columns
    return None


def _draw_vertical(columns, font_size: int, path: str, colour: tuple, outline: bool) -> Image.Image:
    font = _load_font(path, font_size)
    stroke = 1 if outline and font_size >= 9 else 0
    pitch_y, pitch_x = font_size * 1.04, font_size * 1.16
    width = int(math.ceil(len(columns) * pitch_x - (pitch_x - font_size))) + 4
    height = int(math.ceil(max(len(c) for c in columns) * pitch_y)) + 4
    block = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(block)
    for index, column in enumerate(columns):
        x0 = width - 2 - font_size - index * pitch_x  # right to left
        y = 2.0
        for cell in column:
            box = (x0, y, x0 + font_size, y + font_size)
            if len(cell) > 1:  # tate-chu-yoko: squeeze 2-3 half-width marks into one square
                half = "".join("!" if c in "!！" else "?" if c in "?？" else c for c in cell)
                small = _load_font(path, max(6, int(font_size * (0.62 if len(cell) == 2 else 0.5))))
                bb = small.getbbox(half, stroke_width=stroke)
                tx = box[0] + (font_size - (bb[2] - bb[0])) / 2 - bb[0]
                ty = box[1] + (font_size - (bb[3] - bb[1])) / 2 - bb[1]
                draw.text((tx, ty), half, font=small, fill=colour,
                          stroke_width=stroke, stroke_fill=(255, 255, 255, 255))
            elif cell in _ROTATE or (cell not in _VERTICAL_FORMS and cell in "…‥" ):
                glyph = Image.new("RGBA", (font_size * 2, font_size * 2))
                gd = ImageDraw.Draw(glyph)
                bb = font.getbbox(cell, stroke_width=stroke)
                gd.text((font_size - (bb[0] + bb[2]) / 2, font_size - (bb[1] + bb[3]) / 2), cell, font=font,
                        fill=colour, stroke_width=stroke, stroke_fill=(255, 255, 255, 255))
                glyph = glyph.rotate(-90, resample=Image.Resampling.BICUBIC)
                glyph = glyph.crop((font_size // 2, font_size // 2, font_size // 2 + font_size, font_size // 2 + font_size))
                block.alpha_composite(glyph, (int(round(box[0])), int(round(box[1]))))
            else:
                glyph = _VERTICAL_FORMS.get(cell, cell)
                if cell in _SMALL_PUNCT and glyph == cell:
                    # no vertical form: tuck it into the upper right of its cell
                    bb = font.getbbox(cell, stroke_width=stroke)
                    tx = box[0] + font_size * 0.62 - bb[0]
                    ty = box[1] + font_size * 0.05 - bb[1]
                else:
                    bb = font.getbbox(glyph, stroke_width=stroke)
                    tx = box[0] + (font_size - (bb[2] - bb[0])) / 2 - bb[0]
                    ty = box[1] + (font_size - (bb[3] - bb[1])) / 2 - bb[1]
                draw.text((tx, ty), glyph, font=font, fill=colour,
                          stroke_width=stroke, stroke_fill=(255, 255, 255, 255))
            y += pitch_y
    return block


def _letter_layer(text: str, size: tuple[int, int], path: str, colour: tuple,
                  outline: bool) -> Image.Image:
    """Fit every glyph inside a local layer; never draw outside a text box.

    Tall balloons get vertical (right-to-left column) lettering like the
    original; otherwise whichever orientation allows the larger type wins."""
    width, height = size
    padding = max(1, min(5, round(min(size) * 0.06)))
    inner_w, inner_h = max(1, width - padding * 2), max(1, height - padding * 2)
    horizontal = _horizontal_block(text, inner_w, inner_h, path, colour, outline)
    vertical = None
    if LAYOUT != "horizontal" and re.search(r"[㐀-鿿]", text):
        fit = _vertical_fit(text.strip(), inner_w, inner_h, path)
        if fit:
            vertical = fit
    use_vertical = False
    if vertical:
        v_size, h_size = vertical[0], horizontal[1]
        tall = height >= width * 1.15
        use_vertical = (LAYOUT == "vertical" or (tall and v_size >= h_size * 0.8) or v_size >= h_size * 1.25)
    block = _draw_vertical(vertical[1], vertical[0], path, colour, outline) if use_vertical else horizontal[0]
    scale = min(1.0, inner_w / block.width, inner_h / block.height)
    if scale < 1:
        block = block.resize((max(1, int(block.width * scale)),
                              max(1, int(block.height * scale))), Image.Resampling.LANCZOS)
    layer = Image.new("RGBA", size)
    layer.alpha_composite(block, ((width - block.width) // 2, (height - block.height) // 2))
    return layer


def _horizontal_block(text: str, inner_w: int, inner_h: int, path: str, colour: tuple,
                      outline: bool) -> tuple[Image.Image, int]:
    text = text.strip()
    max_font = min(48, max(8, int(math.sqrt(inner_w * inner_h / max(1, len(text))) * 1.3)))
    selected = None
    for font_size in range(max_font, 3, -1):
        font = _load_font(path, font_size)
        stroke = 1 if outline and font_size >= 9 else 0
        lines = _wrap(text, font, max(1, inner_w - 2 * stroke))
        bounds = [font.getbbox(line or " ", stroke_width=stroke) for line in lines]
        line_height = max(b[3] - b[1] for b in bounds)
        gap = max(1, round(font_size * 0.17))
        total_h = len(lines) * line_height + max(0, len(lines) - 1) * gap
        max_w = max(b[2] - b[0] for b in bounds)
        selected = (font, lines, bounds, line_height, gap, total_h, max_w, stroke)
        if total_h <= inner_h and max_w <= inner_w:
            break
    font, lines, bounds, line_height, gap, total_h, max_w, stroke = selected
    # The rare tiny box / very long translation is downscaled as a complete
    # block, so there is no silent truncation or spilling onto artwork.
    block = Image.new("RGBA", (max(1, max_w + 2), max(1, total_h + 2)))
    draw = ImageDraw.Draw(block)
    y = 1
    for line, bounds in zip(lines, bounds):
        x = (block.width - (bounds[2] - bounds[0])) / 2 - bounds[0]
        draw.text((x, y - bounds[1]), line, font=font, fill=colour,
                  stroke_width=stroke, stroke_fill=(255, 255, 255, 255))
        y += line_height + gap
    scale = min(1.0, inner_w / block.width, inner_h / block.height)
    return block, int(font.size * scale)


def _complete_outline(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Include whole white glyph strokes, while retaining bubble boundaries.

    Coloured dialogue often has a 6-12 pixel white outline. A fixed dilation
    leaves its outer rim behind, which an inpainter copies into white blotches.
    Connected light components recover that rim without blurring all the art.
    """
    pale = ((np.min(crop, axis=2) >= 238) &
            (np.ptp(crop, axis=2) <= 24)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pale, 8)
    near = cv2.dilate(mask, np.ones((5, 5), np.uint8)) != 0
    supported = np.bincount(labels[near].ravel(), minlength=count)
    selected = np.zeros(count, bool)
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        # A white balloon/background itself must never become an erase mask.
        if 3 <= area < mask.size * 0.38 and supported[index] >= max(2, area * 0.025):
            selected[index] = True
    # Include antialiased cream pixels as well as pure white. The original
    # outline can be much wider than the CTD character stroke at page scale.
    radius = max(5, min(14, round(min(crop.shape[:2]) * 0.065)))
    reachable = cv2.dilate(mask, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)) != 0
    result = np.maximum(mask, (selected[labels] & reachable).astype(np.uint8) * 255)
    light_edge = (np.min(crop, axis=2) > 205) & (np.ptp(crop, axis=2) < 70)
    result[reachable & light_edge] = 255
    # One final pixel removes antialiasing along the recovered white outlines.
    result = cv2.dilate(result, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return result if np.mean(result != 0) < 0.92 else mask


def _largest_safe_rectangle(surface: np.ndarray) -> tuple[int, int, int, int] | None:
    """Largest completely interior rectangle, on a small conservative grid."""
    height, width = surface.shape
    scale = min(1.0, 240 / max(width, height))
    small = cv2.resize(surface.astype(np.float32),
                       (max(1, round(width * scale)), max(1, round(height * scale))),
                       interpolation=cv2.INTER_AREA) >= 0.999
    columns = np.zeros(small.shape[1], np.int32)
    best_area, best = 0, None
    for bottom, row in enumerate(small):
        columns = np.where(row, columns + 1, 0)
        stack = []
        for right in range(len(columns) + 1):
            current = int(columns[right]) if right < len(columns) else 0
            start = right
            while stack and stack[-1][1] > current:
                left, rect_h = stack.pop()
                area = (right - left) * rect_h
                if area > best_area:
                    best_area = area
                    best = (left, bottom + 1 - rect_h, right, bottom + 1)
                start = left
            if not stack or stack[-1][1] < current:
                stack.append((start, current))
    if best is None:
        return None
    sx, sy = width / small.shape[1], height / small.shape[0]
    return (math.ceil(best[0] * sx), math.ceil(best[1] * sy),
            math.floor(best[2] * sx), math.floor(best[3] * sy))


def _lettering_box(crop: np.ndarray, mask: np.ndarray) -> tuple[int, int, int, int]:
    """Find a bright bubble interior, excluding artwork inside its text bbox.

    Detection boxes can enclose two lobes or a side note outside a bubble. Text
    is placed into a safe interior rectangle, rather than across that envelope.
    This changes lettering only; erasing remains restricted to character masks.
    """
    height, width = mask.shape
    fallback = (0, 0, width, height)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    unmasked = mask == 0
    bright_colour = unmasked & (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 190)
    surface = None
    if np.mean(bright_colour) > 0.12:
        histogram = np.bincount((hsv[:, :, 0][bright_colour] // 6), minlength=30)
        hue = int(np.argmax(histogram)) * 6 + 3
        distance = np.abs(hsv[:, :, 0].astype(np.int16) - hue)
        distance = np.minimum(distance, 180 - distance)
        # Coloured/transparent balloons retain shade variations and the art
        # underneath; only their colour membership is used for text placement.
        surface = (distance < 13) & (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 170)
    else:
        surface = (np.min(crop, axis=2) > 222) & (np.ptp(crop, axis=2) < 35)
    if np.mean(surface & unmasked) < 0.14:
        return fallback
    # Text and its outline are holes in a balloon, not obstacles. Limit filling
    # to masked pixels adjacent to its actual colour so exterior notes cannot
    # attach a large invented rectangle to the interior.
    surface = surface.astype(np.uint8)
    # Recover the interior underneath the original glyphs. Long vertical
    # columns can divide a balloon's visible colour into disconnected strips.
    surface[mask != 0] = 1
    kernel = max(5, min(25, round(min(width, height) * 0.1)))
    surface = cv2.morphologyEx(surface, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    contours, _ = cv2.findContours(surface, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(surface)
    for contour in contours:
        if cv2.contourArea(contour) >= mask.size * 0.03:
            cv2.drawContours(filled, [contour], -1, 1, -1)
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    padding = max(3, min(10, round(min(width, height) * 0.035)))
    safe = cv2.erode(filled, np.ones((padding * 2 + 1,) * 2, np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    box = _largest_safe_rectangle(safe)
    if box and (box[2] - box[0]) >= max(20, width * 0.22) and (box[3] - box[1]) >= max(20, height * 0.18):
        return box
    return fallback


def _smooth_coloured_repair(context: np.ndarray, mask: np.ndarray,
                            repaired: np.ndarray) -> np.ndarray:
    """Interpolate a coloured bubble from clean colour, never white outlines.

    A translucent balloon does not need exact recovery of art hidden by text.
    Smooth local colour is preferable to copying bright outline remnants into
    a chain of visible spots; clean pixels and the outer boundary stay intact.
    """
    hsv = cv2.cvtColor(context, cv2.COLOR_RGB2HSV)
    available = (mask == 0) & (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 190)
    if np.mean(available) < 0.08:
        return repaired
    bins = np.bincount(hsv[:, :, 0][available] // 6, minlength=30)
    hue = int(np.argmax(bins)) * 6 + 3
    distance = np.abs(hsv[:, :, 0].astype(np.int16) - hue)
    distance = np.minimum(distance, 180 - distance)
    colour = (distance < 13) & (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 170)
    # The dominant colour must belong to a substantial light surface.
    if np.mean(colour & (mask == 0)) < 0.12:
        return repaired
    kernel = max(9, min(29, round(min(mask.shape) * 0.08)))
    interior = cv2.morphologyEx(colour.astype(np.uint8), cv2.MORPH_CLOSE,
                                np.ones((kernel, kernel), np.uint8))
    contours, _ = cv2.findContours(interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = np.zeros(mask.shape, np.uint8)
    for contour in contours:
        if cv2.contourArea(contour) > mask.size * 0.04:
            cv2.drawContours(area, [contour], -1, 1, -1)
    weights = (colour & (mask == 0)).astype(np.float32)
    sigma = max(8, min(28, min(mask.shape) / 12))
    denominator = cv2.GaussianBlur(weights, (0, 0), sigma)
    numerator = cv2.GaussianBlur(context.astype(np.float32) * weights[:, :, None], (0, 0), sigma)
    smooth = numerator / np.maximum(denominator[:, :, None], 1e-6)
    median = np.median(context[weights != 0], axis=0)
    smooth[denominator < 0.015] = median
    replace = (mask != 0) & (area != 0)
    repaired[replace] = np.clip(smooth[replace], 0, 255).astype(np.uint8)
    return repaired


def _inside(inner, outer, slack: int = 8) -> bool:
    return (inner[0] >= outer[0] - slack and inner[1] >= outer[1] - slack and
            inner[2] <= outer[2] + slack and inner[3] <= outer[3] + slack)


def _balloon_box(rgb: np.ndarray, box, others) -> list[int]:
    """Grow a lettering box to the largest safe rectangle of its white balloon.

    Works on the erased page. Gives up (keeps ``box``) when the white region
    leaks out of the search window, i.e. an open balloon or page background,
    or when the grown box would touch another text region."""
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return box
    reach = max(bw, bh)  # a closed balloon fits well inside this window; a leak runs to its edge
    wx1, wy1 = max(0, x1 - reach), max(0, y1 - reach)
    wx2, wy2 = min(width, x2 + reach), min(height, y2 + reach)
    window = rgb[wy1:wy2, wx1:wx2]
    white = ((np.min(window, axis=2) > 225) & (np.ptp(window, axis=2) < 30)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, 4)
    inner = labels[y1 - wy1:y2 - wy1, x1 - wx1:x2 - wx1]
    votes = np.bincount(inner.ravel(), minlength=count)
    votes[0] = 0
    label = int(np.argmax(votes))
    if label == 0 or votes[label] < inner.size * 0.5:
        return box
    balloon = (labels == label).astype(np.uint8)
    # Leak test: a closed balloon touches the window border only where the window was clipped by the page.
    border = np.concatenate([balloon[0, :] if wy1 > 0 else [], balloon[-1, :] if wy2 < height else [],
                             balloon[:, 0] if wx1 > 0 else [], balloon[:, -1] if wx2 < width else []])
    if len(border) and np.mean(border) > 0.01:
        return box
    balloon = cv2.morphologyEx(balloon, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    pad = max(5, min(14, round(min(bw, bh) * 0.08)))
    safe = cv2.erode(balloon, np.ones((pad * 2 + 1,) * 2, np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    grown = _largest_safe_rectangle(safe)
    if not grown:
        return box
    gx1, gy1, gx2, gy2 = grown
    candidate = [wx1 + gx1, wy1 + gy1, wx1 + gx2, wy1 + gy2]
    # Must still cover the middle of the original text and must not reach other text.
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if not (candidate[0] <= cx <= candidate[2] and candidate[1] <= cy <= candidate[3]):
        return box
    for o in others:
        if min(candidate[2], o[2]) > max(candidate[0], o[0]) and min(candidate[3], o[3]) > max(candidate[1], o[1]):
            return box
    if (candidate[2] - candidate[0]) * (candidate[3] - candidate[1]) < bw * bh * 1.1:
        return box
    return candidate


def erase_and_render(image: Image.Image, regions: list[dict]) -> Image.Image:
    """Erase only translated characters, then render Chinese within each bbox.

    Use the same in-memory region dictionaries returned by ``process`` to retain
    their private masks. Empty/failed translations leave the original intact.
    Without a mask, a region is deliberately left untouched.
    """
    rgb = np.array(image.convert("RGB"), copy=True)
    height, width = rgb.shape[:2]
    pending = []
    for region in regions:
        translation = str(region.get("translation") or "").strip()
        if not translation or translation == str(region.get("source", "")).strip():
            continue
        box = _bounded_box(region["bbox"], width, height)
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            continue
        local_mask = region.get("_mask")
        if local_mask is None:
            local_mask = region.get("mask")
        if local_mask is None:
            continue
        local_mask = np.asarray(local_mask, dtype=np.uint8)
        if local_mask.shape != (y2 - y1, x2 - x1) or not local_mask.any():
            continue
        crop = rgb[y1:y2, x1:x2]
        unmasked = crop[local_mask == 0]
        if len(unmasked) < max(10, crop.shape[0] * crop.shape[1] * 0.15):
            # A nearly full-frame segmentation is not safe for text removal.
            continue
        background = np.median(unmasked, axis=0)
        bright = np.min(unmasked, axis=1) >= 228
        # An irregular balloon can occupy only two thirds of its rectangular
        # detection box. Its uniform white interior is still safe to fill;
        # treating it as artwork lets outline expansion eat the balloon edge.
        uniform = np.max(np.abs(unmasked.astype(np.float32) - background), axis=1) < 5
        flat_white = bool(np.min(background) > 235 and
                          (np.mean(bright) > 0.85 or np.mean(uniform) > 0.50))
        layout_box = _lettering_box(crop, local_mask)
        if flat_white:
            crop[local_mask != 0] = np.round(background).astype(np.uint8)
        else:
            # On artwork, black letters frequently carry a white outline that
            # the dark-stroke mask does not entirely cover. Extend only into
            # nearby light pixels, not arbitrary surrounding illustration.
            # Include a small context rim; inpainting at the crop edge would
            # otherwise use incomplete surroundings and produce dark streaks.
            rim = max(12, min(24, round(min(crop.shape[:2]) * 0.08)))
            rx1, ry1 = max(0, x1 - rim), max(0, y1 - rim)
            rx2, ry2 = min(width, x2 + rim), min(height, y2 + rim)
            context = rgb[ry1:ry2, rx1:rx2].copy()
            mask = np.zeros(context.shape[:2], dtype=np.uint8)
            mask[y1 - ry1:y2 - ry1, x1 - rx1:x2 - rx1] = local_mask
            mask = _complete_outline(context, mask)
            repaired = cv2.inpaint(context, mask, 5, cv2.INPAINT_TELEA)
            repaired = _smooth_coloured_repair(context, mask, repaired)
            rgb[ry1:ry2, rx1:rx2] = repaired
        # Use the repaired surface for lettering contrast; the unmasked border
        # can be dark artwork even when inpainting made the text area light.
        lx1, ly1, lx2, ly2 = layout_box
        layout = [x1 + lx1, y1 + ly1, x1 + lx2, y1 + ly2]
        pending.append((layout, translation, flat_white, np.mean(crop[ly1:ly2, lx1:lx2], axis=(0, 1))))
    if not pending:
        return Image.fromarray(rgb, "RGB")
    # Second pass, after every balloon is erased: let text use the whole white
    # balloon interior rather than just the original glyphs' footprint.
    others = [_bounded_box(r["bbox"], width, height) for r in regions]
    grown = []
    for index, (box, translation, flat_white, background) in enumerate(pending):
        if flat_white:
            box = _balloon_box(rgb, box, [o for o in others if not _inside(o, box)])
        grown.append((box, translation, flat_white, background))
    pending = grown
    result = Image.fromarray(rgb, "RGB")
    path = _font_path()
    for box, translation, flat_white, background in pending:
        x1, y1, x2, y2 = box
        dark_background = float(np.mean(background)) < 100
        colour = (255, 255, 255, 255) if dark_background else (20, 20, 20, 255)
        layer = _letter_layer(translation, (x2 - x1, y2 - y1), path,
                              colour, outline=not flat_white and not dark_background)
        result.paste(layer, (x1, y1), layer)
    return result
