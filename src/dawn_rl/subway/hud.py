"""Exact HUD digit reader for Subway Surfers v3.72.10 at 540x1200."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


_FRAME_SHAPE = (1200, 540, 3)
_TEMPLATE_SIZE = 24
_WHITE_MIN = 210
_MIN_MATCH_MARGIN = 0.08


@dataclass(frozen=True)
class HudReading:
    score: int | None
    coins: int | None
    score_confidence: float
    coins_confidence: float


@dataclass(frozen=True)
class _Glyph:
    x: int
    right: int
    mask: np.ndarray


def _find_glyphs(
    mask: np.ndarray,
    *,
    x_offset: int,
    y_offset: int,
    top_min: int,
    top_max: int,
    height_min: int,
    height_max: int,
    width_min: int,
    width_max: int,
    area_min: int,
) -> list[_Glyph]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    glyphs: list[_Glyph] = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        global_y = y + y_offset
        if not top_min <= global_y <= top_max:
            continue
        if not height_min <= height <= height_max:
            continue
        if not width_min <= width <= width_max or area < area_min:
            continue
        glyph_mask = (labels[y : y + height, x : x + width] == label).astype(np.uint8)
        glyphs.append(
            _Glyph(
                x=x + x_offset,
                right=x + x_offset + width,
                mask=glyph_mask,
            )
        )
    glyphs.sort(key=lambda glyph: glyph.x)
    return glyphs


def _canonical_mask(glyph: np.ndarray) -> np.ndarray | None:
    height, width = glyph.shape
    resized_width = max(1, int(round(width * _TEMPLATE_SIZE / height)))
    if resized_width > _TEMPLATE_SIZE:
        return None
    resized = cv2.resize(
        glyph,
        (resized_width, _TEMPLATE_SIZE),
        interpolation=cv2.INTER_NEAREST,
    )
    canvas = np.zeros((_TEMPLATE_SIZE, _TEMPLATE_SIZE), dtype=np.float32)
    x = (_TEMPLATE_SIZE - resized_width) // 2
    canvas[:, x : x + resized_width] = resized
    return canvas


def _load_templates(kind: str) -> np.ndarray:
    directory = Path(__file__).with_name("hud_templates")
    templates = []
    for digit in range(10):
        path = directory / f"{kind}_{digit}.png"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (_TEMPLATE_SIZE, _TEMPLATE_SIZE):
            raise RuntimeError(f"Invalid HUD template: {path}")
        templates.append((image > 127).astype(np.float32))
    stack = np.stack(templates)
    stack = np.stack([cv2.GaussianBlur(image, (3, 3), 0) for image in stack])
    centered = stack - stack.mean(axis=(1, 2), keepdims=True)
    norms = np.linalg.norm(centered, axis=(1, 2), keepdims=True)
    if np.any(norms == 0.0):
        raise RuntimeError(f"Empty HUD template set: {kind}")
    return centered / norms


def _gaps_are_plausible(glyphs: list[_Glyph]) -> bool:
    return all(
        0 <= following.x - current.right <= 12
        for current, following in zip(glyphs, glyphs[1:])
    )


class SubwayHudReader:
    """Read score and coin digits without guessing on unknown layouts."""

    def __init__(self, min_confidence: float = 0.88) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        self.min_confidence = float(min_confidence)
        self._score_templates = _load_templates("score")
        self._coin_templates = _load_templates("coin")

    @staticmethod
    def _match(glyph: _Glyph, templates: np.ndarray) -> tuple[int, float, float]:
        candidate = _canonical_mask(glyph.mask)
        if candidate is None:
            return 0, 0.0, 0.0
        candidate = cv2.GaussianBlur(candidate, (3, 3), 0)
        centered = candidate - float(candidate.mean())
        norm = float(np.linalg.norm(centered))
        if norm == 0.0:
            return 0, 0.0, 0.0
        scores = np.tensordot(templates, centered, axes=((1, 2), (0, 1))) / norm
        best = int(np.argmax(scores))
        best_score = float(np.clip(scores[best], 0.0, 1.0))
        if len(scores) > 1:
            other_scores = np.delete(scores, best)
            margin = float(scores[best] - other_scores.max())
        else:
            margin = 1.0
        return best, best_score, max(0.0, margin)

    def _read_digits(
        self,
        glyphs: list[_Glyph],
        templates: np.ndarray,
        *,
        reject_leading_zero: bool = False,
    ) -> tuple[int | None, float]:
        matches = [self._match(glyph, templates) for glyph in glyphs]
        confidence = min((match[1] for match in matches), default=0.0)
        if confidence < self.min_confidence:
            return None, confidence
        if any(match[2] < _MIN_MATCH_MARGIN for match in matches):
            return None, confidence
        digits = [match[0] for match in matches]
        if reject_leading_zero and len(digits) > 1 and digits[0] == 0:
            return None, confidence
        value = int("".join(str(digit) for digit in digits))
        return value, confidence

    def _read_score(self, white: np.ndarray) -> tuple[int | None, float]:
        glyphs = _find_glyphs(
            white,
            x_offset=390,
            y_offset=85,
            top_min=87,
            top_max=93,
            height_min=20,
            height_max=26,
            width_min=8,
            width_max=21,
            area_min=80,
        )
        if len(glyphs) != 6 or not 395 <= glyphs[0].x <= 399:
            return None, 0.0
        if not _gaps_are_plausible(glyphs):
            return None, 0.0
        return self._read_digits(glyphs, self._score_templates)

    def _read_coins(self, white: np.ndarray, rgb: np.ndarray) -> tuple[int | None, float]:
        glyphs = _find_glyphs(
            white,
            x_offset=390,
            y_offset=142,
            top_min=147,
            top_max=152,
            height_min=18,
            height_max=24,
            width_min=7,
            width_max=20,
            area_min=60,
        )
        if not 1 <= len(glyphs) <= 4:
            return None, 0.0
        if not 486 <= glyphs[-1].right <= 490 or not _gaps_are_plausible(glyphs):
            return None, 0.0
        icon = rgb[144:176, 497:527].astype(np.int16, copy=False)
        gold = (
            (icon[:, :, 0] > 175)
            & (icon[:, :, 1] > 105)
            & (icon[:, :, 2] < 130)
            & (icon[:, :, 0] > icon[:, :, 1] + 15)
            & (icon[:, :, 1] > icon[:, :, 2] + 30)
        )
        if float(gold.mean()) < 0.12:
            return None, 0.0
        return self._read_digits(glyphs, self._coin_templates, reject_leading_zero=True)

    def read(self, rgb: np.ndarray) -> HudReading:
        # The HUD is anchored to the top edge, so any 540-wide frame that holds its rows is valid.
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[1:] != _FRAME_SHAPE[1:] or rgb.shape[0] < 180:
            shape = getattr(rgb, "shape", None)
            raise ValueError(f"Expected RGB uint8 frame with shape (>=180, 540, 3), got {shape}")
        if rgb.dtype != np.uint8:
            raise ValueError(f"Expected RGB uint8 frame, got dtype {rgb.dtype}")

        hud = rgb[85:180, 390:530]
        white = (hud.min(axis=2) > _WHITE_MIN).astype(np.uint8)
        score, score_confidence = self._read_score(white[0:35, 0:140])
        coins, coins_confidence = self._read_coins(white[57:95, 0:106], rgb)
        return HudReading(
            score=score,
            coins=coins,
            score_confidence=score_confidence,
            coins_confidence=coins_confidence,
        )


class HudDeltaTracker:
    """Track plausible per-field deltas independently for score and coins."""

    def __init__(self) -> None:
        self._score: int | None = None
        self._coins: int | None = None

    def reset(self) -> None:
        self._score = None
        self._coins = None

    @property
    def last_score(self) -> int | None:
        return self._score

    @property
    def last_coins(self) -> int | None:
        return self._coins

    @staticmethod
    def _update_field(
        previous: int | None,
        current: int | None,
        max_delta: int,
    ) -> tuple[int | None, int]:
        if current is None:
            return previous, 0
        if previous is None:
            return current, 0
        delta = current - previous
        if delta < 0 or delta > max_delta:
            return previous, 0
        return current, delta

    def update(self, reading: HudReading) -> tuple[int, int]:
        self._score, score_delta = self._update_field(self._score, reading.score, 500)
        self._coins, coin_delta = self._update_field(self._coins, reading.coins, 20)
        return score_delta, coin_delta
