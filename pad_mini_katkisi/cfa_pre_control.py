"""Deterministic CFA/demosaic sensor-provenance consistency evidence.

Physical basis
--------------
Every single-sensor camera samples colour behind a colour filter array
(typically Bayer RGGB): each photosite measures one component only.

    R G R G        green is sampled at two of the four positions of the
    G B G B        2x2 cell (a diagonal/quincunx layout); red and blue at
    R G R G        one position each.
    G B G B

The two missing green values are reconstructed by demosaicing. That step has
an unavoidable consequence: at reconstructed positions the value is, by
construction, a linear combination of its neighbours, so a neighbour-based
prediction error is structurally small. At measured positions the prediction
error carries the real fine texture and is larger. The prediction error

    e = G - K * G ,    K = (1/4) * [[0,1,0],[1,0,1],[0,1,0]]

therefore carries a period-2 energy pattern. Because green uses the diagonal
layout, the informative split is not four phases but two diagonal groups:

    A = {(0,0), (1,1)}          B = {(0,1), (1,0)}

and the measured quantity is their energy contrast

    contrast = |E_A - E_B| / (E_A + E_B)

This value is exactly the Nyquist-diagonal component of the e^2 map, that is
mean(e^2 * (-1)^(x+y)); no separate FFT is required.

What this module scores, and what it refuses to score
-----------------------------------------------------
The tempting claim - "no CFA trace, therefore synthetic" - is not made here,
because the absence of the trace has many innocent causes: resizing for social
media, screenshots, aggressive re-compression, strong denoising. Scoring the
absence would flag ordinary photographs.

The scored quantity is instead the *disagreement between the face ROI and the
surrounding background ring of the same frame*. Both regions passed through
the same lens, the same sensor, the same encoder at the same quality, so a
difference cannot come from capture or compression. It can only come from the
face region having a different origin than the frame that contains it, which
is the signature of an inserted or re-rendered face.

The global trace strength is still measured, and it serves two purposes:

* it is the *support gate*: if the background carries no measurable trace,
  the comparison is meaningless and the method reports unsupported rather
  than inventing evidence ("we could not see it" is not "it is not there");
* it is reported as a raw feature for explainability.

Scope limits enforced in code
-----------------------------
* Input must be unresampled. Any ROI whose transform history shows resizing
  is rejected, because interpolation both destroys a real trace and can
  fabricate a periodic one. This is the reason the module reads ``raw_face``,
  ``background_ring`` and ``full_frame`` and never an aligned/resized crop.
* CPU is bounded by cropping, never by downscaling, for the same reason.
* No PRNU, no source-camera identification, no Noiseprint, no learned model.
  The only claim is "the periodic demosaic signature of these two regions of
  one frame is or is not consistent".
"""

from collections import deque

import cv2
import numpy as np

import config
from deterministic_normalization import smoothstep
from model_free_analysis import ModelFreeAnalysisResult


PREDICTION_KERNEL = np.array(
    [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]],
    dtype=np.float32,
)

# Transform-history markers that make a ROI unusable for CFA analysis. The
# check is substring based so that any future resize step is caught by
# default rather than silently accepted.
RESAMPLING_MARKERS = ("resize", "resiz", "scale", "rescal", "interp", "warp")


class CFASensorTracePreController:
    """Compare the demosaic periodicity of the face ROI and its background.

    The method belongs to its own ``sensor`` evidence family. It is not a
    frequency-family method: it measures a fixed period-2 sampling lattice in
    the spatial prediction error, not scene spatial frequency, so it does not
    duplicate the FFT/moire/periodicity vote.
    """

    MODULE_NAME = "CFA / Sensor Provenance"
    EVIDENCE_FAMILY = "sensor"
    ATTACK_TARGETS = ["sensor_inconsistency", "digital_injection"]

    def __init__(self):
        self.score_history = deque(
            maxlen=config.EXPERIMENTAL_CFA_HISTORY_SIZE
        )
        self.invalid_streak = 0
        self.debug_images = {}

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def analyze(self, context):
        self.debug_images = {}
        if context is None or not context.face_quality_valid:
            return self._unsupported(
                context.quality_reason
                if context is not None
                else "shared context unavailable"
            )
        if not context.rois:
            return self._unsupported("ROI topology unavailable")

        face_roi = context.rois.get("raw_face")
        background_roi = context.rois.get("background_ring")
        if face_roi is None or not face_roi.valid or face_roi.image is None:
            return self._unsupported("raw face ROI unavailable")
        if (
            background_roi is None
            or not background_roi.valid
            or background_roi.image is None
        ):
            return self._unsupported("background ring ROI unavailable")

        for roi in (face_roi, background_roi):
            marker = self._resampling_marker(roi)
            if marker is not None:
                return self._unsupported(
                    "ROI '"
                    + str(roi.name)
                    + "' was resampled ('"
                    + marker
                    + "'); demosaic periodicity cannot be read"
                )

        face = self._measure_region(face_roi.image, None)
        background = self._measure_region(
            background_roi.image,
            getattr(background_roi, "mask", None),
        )

        raw_features = {
            "face_block_count": face["block_count"],
            "background_block_count": background["block_count"],
            "face_clipped_pixel_ratio": face["clipped_ratio"],
            "background_clipped_pixel_ratio": background["clipped_ratio"],
            "face_prediction_error_std": face["residual_std"],
            "background_prediction_error_std": background["residual_std"],
            "input_transform": "raw_unresampled_crop_green_channel",
        }

        clipped = max(face["clipped_ratio"], background["clipped_ratio"])
        if clipped >= config.EXPERIMENTAL_CFA_UNSUPPORTED_CLIPPING:
            return self._unsupported(
                "exposure clipping prevents demosaic interpretation",
                raw_features=raw_features,
            )
        if (
            face["block_count"] < config.EXPERIMENTAL_CFA_MINIMUM_BLOCKS
            or background["block_count"]
            < config.EXPERIMENTAL_CFA_MINIMUM_BLOCKS
        ):
            return self._unsupported(
                "not enough textured blocks for a region comparison",
                raw_features=raw_features,
            )

        raw_features.update(
            {
                "face_cfa_contrast": face["contrast"],
                "face_cfa_phase_consistency": face["consistency"],
                "face_cfa_strength": face["strength"],
                "background_cfa_contrast": background["contrast"],
                "background_cfa_phase_consistency": background["consistency"],
                "background_cfa_strength": background["strength"],
            }
        )

        # Support gate. Without a measurable trace in the background there is
        # nothing to compare the face against, and the absence on its own is
        # not evidence.
        if (
            background["strength"]
            < config.EXPERIMENTAL_CFA_BACKGROUND_TRACE_GATE
        ):
            return self._unsupported(
                "background carries no measurable demosaic trace "
                "(strength "
                + format(background["strength"], ".4f")
                + " < "
                + format(
                    config.EXPERIMENTAL_CFA_BACKGROUND_TRACE_GATE,
                    ".2f",
                )
                + "); absence alone is not evidence",
                raw_features=raw_features,
            )

        total = face["strength"] + background["strength"]
        mismatch = (
            abs(background["strength"] - face["strength"]) / total
            if total > 1e-9
            else 0.0
        )
        mismatch_component = smoothstep(
            mismatch,
            config.EXPERIMENTAL_CFA_MISMATCH_START,
            config.EXPERIMENTAL_CFA_MISMATCH_FULL,
        )
        raw_score = float(np.clip(100.0 * mismatch_component, 0.0, 100.0))
        self.score_history.append(raw_score)
        self.invalid_streak = 0
        stabilized_score = float(np.median(self.score_history))

        reliability = self._reliability(face, background, clipped)
        triggered = bool(
            stabilized_score >= config.EXPERIMENTAL_CFA_TRIGGER_SCORE
            and face["strength"] < background["strength"]
        )

        if triggered:
            status = "Face sensor provenance differs from background"
            reason_codes = ["CFA_FACE_BACKGROUND_MISMATCH"]
            evidence = [
                "The background carries a demosaic periodicity that the face "
                "region does not share",
                "Both regions passed the same capture and compression path, "
                "so the difference points to a face of different origin",
            ]
        elif raw_score >= config.EXPERIMENTAL_CFA_SUPPORTING_SCORE:
            status = "Partial sensor provenance difference"
            reason_codes = ["CFA_PARTIAL_MISMATCH"]
            evidence = [
                "Face and background demosaic strength differ, but not by "
                "enough to separate them from normal texture variation"
            ]
        else:
            status = "Consistent sensor provenance"
            reason_codes = []
            evidence = [
                "Face and background share the same demosaic periodicity"
            ]

        raw_features.update(
            {
                "cfa_region_mismatch": mismatch,
                "cfa_mismatch_component": mismatch_component,
                "cfa_face_weaker_than_background": bool(
                    face["strength"] < background["strength"]
                ),
                "normalization_mode": "experimental_monotonic_smoothstep",
            }
        )
        self.debug_images = self._build_debug_images(face, background)

        return ModelFreeAnalysisResult(
            module_name=self.MODULE_NAME,
            available=True,
            raw_features=raw_features,
            raw_score=raw_score,
            stabilized_score=stabilized_score,
            confidence=reliability,
            status=status,
            evidence=evidence,
            warnings=[
                "Experimental thresholds require device-specific calibration",
                "Absence of a demosaic trace is never scored on its own",
                "No PRNU, source-camera or Noiseprint claim is made",
            ],
            debug_data={
                "quality_status": "Sufficient",
                "possible_attack": (
                    "inserted_or_rendered_face" if triggered else "none"
                ),
                "face_cfa_strength": face["strength"],
                "background_cfa_strength": background["strength"],
            },
            calibrated=False,
            evidence_family=self.EVIDENCE_FAMILY,
            attack_targets=list(self.ATTACK_TARGETS),
            reason_codes=reason_codes,
            human_explanation=" ".join(evidence),
            triggered=triggered,
        )

    def get_debug_images(self):
        return dict(self.debug_images)

    def reset(self):
        self.score_history.clear()
        self.invalid_streak = 0
        self.debug_images = {}

    # ------------------------------------------------------------------
    # measurement
    # ------------------------------------------------------------------
    def measure_cfa_strength(self, image, mask=None):
        """Public helper returning the demosaic metrics of one region."""
        return self._measure_region(image, mask)

    def _measure_region(self, image, mask):
        empty = {
            "contrast": 0.0,
            "consistency": 0.0,
            "strength": 0.0,
            "block_count": 0,
            "clipped_ratio": 0.0,
            "residual_std": 0.0,
            "signed_map": None,
        }
        if image is None or image.size == 0:
            return empty

        cropped_image, cropped_mask = self._bounded_region(image, mask)
        if cropped_image.ndim == 3:
            green = cropped_image[:, :, 1].astype(np.float32)
        else:
            green = cropped_image.astype(np.float32)
        if min(green.shape[:2]) < config.EXPERIMENTAL_CFA_MINIMUM_SIDE:
            return empty

        empty["clipped_ratio"] = float(
            np.mean((green <= 2.0) | (green >= 253.0))
        )
        prediction = cv2.filter2D(
            green,
            cv2.CV_32F,
            PREDICTION_KERNEL,
            borderType=cv2.BORDER_REFLECT,
        )
        error = green - prediction
        empty["residual_std"] = float(np.std(error))

        group_a, group_b, coverage = self._diagonal_group_energies(
            (error * error).astype(np.float64),
            cropped_mask,
        )
        if group_a is None:
            return empty

        total = group_a + group_b
        usable = (
            (total > config.EXPERIMENTAL_CFA_MINIMUM_BLOCK_ENERGY)
            & (coverage >= config.EXPERIMENTAL_CFA_MINIMUM_BLOCK_COVERAGE)
        )
        block_count = int(np.count_nonzero(usable))
        if block_count < config.EXPERIMENTAL_CFA_MINIMUM_BLOCKS:
            empty["block_count"] = block_count
            return empty

        signed = np.where(
            usable,
            (group_a - group_b) / np.maximum(total, 1e-12),
            np.nan,
        )
        values = signed[usable]
        contrast = float(np.median(np.abs(values)))
        dominant = 1.0 if float(np.median(values)) >= 0.0 else -1.0
        consistency = float(np.mean(np.sign(values) == dominant))
        strength = float(contrast * max(0.0, 2.0 * consistency - 1.0))

        return {
            "contrast": contrast,
            "consistency": consistency,
            "strength": strength,
            "block_count": block_count,
            "clipped_ratio": empty["clipped_ratio"],
            "residual_std": empty["residual_std"],
            "signed_map": signed,
        }

    def _diagonal_group_energies(self, squared_error, mask):
        """Block-average the two diagonal phase groups of the 2x2 lattice.

        Returns ``(group_a, group_b, coverage)`` block grids, or ``(None,
        None, None)`` when the region cannot host a single full block.
        """
        block = int(config.EXPERIMENTAL_CFA_BLOCK_SIZE)
        half = block // 2
        height, width = squared_error.shape[:2]
        height -= height % 2
        width -= width % 2
        if height < block or width < block:
            return None, None, None
        squared_error = squared_error[:height, :width]

        if mask is None:
            weight = np.ones((height, width), dtype=np.float64)
        else:
            weight = (mask[:height, :width] > 0).astype(np.float64)

        blocks_y = (height // 2) // half
        blocks_x = (width // 2) // half
        if blocks_y < 1 or blocks_x < 1:
            return None, None, None

        def phase_grid(source, dy, dx):
            phase = source[dy::2, dx::2][: blocks_y * half, : blocks_x * half]
            return phase.reshape(blocks_y, half, blocks_x, half).mean(
                axis=(1, 3)
            )

        # Masked pixels must not contribute energy, so the error is weighted
        # before averaging and the same weights give the block coverage.
        weighted_error = squared_error * weight
        energies = {}
        coverages = {}
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            energies[(dy, dx)] = phase_grid(weighted_error, dy, dx)
            coverages[(dy, dx)] = phase_grid(weight, dy, dx)

        coverage = sum(coverages.values()) / 4.0
        safe_coverage = np.maximum(coverage, 1e-9)
        group_a = (energies[(0, 0)] + energies[(1, 1)]) / (2.0 * safe_coverage)
        group_b = (energies[(0, 1)] + energies[(1, 0)]) / (2.0 * safe_coverage)
        return group_a, group_b, coverage

    def _bounded_region(self, image, mask):
        """Bound CPU by centre-cropping. Downscaling is forbidden here.

        Interpolation would remove a genuine demosaic trace and can create a
        synthetic one, so the analysis window is reduced by cropping only.
        """
        maximum = int(config.EXPERIMENTAL_CFA_MAXIMUM_SIDE)
        height, width = image.shape[:2]
        if height <= maximum and width <= maximum:
            return image, mask

        new_height = min(height, maximum)
        new_width = min(width, maximum)
        # Keep the crop origin even so that the Bayer phase parity of the
        # cropped window matches the parity of the full frame.
        top = ((height - new_height) // 2) & ~1
        left = ((width - new_width) // 2) & ~1
        cropped = image[top : top + new_height, left : left + new_width]
        cropped_mask = (
            None
            if mask is None
            else mask[top : top + new_height, left : left + new_width]
        )
        return cropped, cropped_mask

    # ------------------------------------------------------------------
    # reliability, debug and unsupported paths
    # ------------------------------------------------------------------
    def _reliability(self, face, background, clipped_ratio):
        target = float(config.EXPERIMENTAL_CFA_TARGET_BLOCK_COUNT)
        coverage = min(
            1.0,
            min(face["block_count"], background["block_count"]) / max(1.0, target),
        )
        # A comparison is only as trustworthy as the trace it is measured
        # against: a barely-above-gate background gives a noisy ratio.
        gate = float(config.EXPERIMENTAL_CFA_BACKGROUND_TRACE_GATE)
        margin = min(1.0, background["strength"] / max(gate * 2.0, 1e-9))
        exposure = 1.0 - min(
            1.0,
            clipped_ratio / config.EXPERIMENTAL_CFA_UNSUPPORTED_CLIPPING,
        )
        return float(
            np.clip(
                coverage * margin * exposure,
                0.0,
                config.EXPERIMENTAL_CFA_MAXIMUM_RELIABILITY,
            )
        )

    def _build_debug_images(self, face, background):
        images = {}
        for name, region in (
            ("cfa_face_phase_map", face),
            ("cfa_background_phase_map", background),
        ):
            signed = region.get("signed_map")
            if signed is None:
                continue
            magnitude = np.abs(np.nan_to_num(signed, nan=0.0))
            images[name] = cv2.applyColorMap(
                self._normalize_map(magnitude),
                cv2.COLORMAP_TURBO,
            )
        return images

    def _unsupported(self, reason, raw_features=None):
        self.invalid_streak += 1
        if self.invalid_streak >= config.EXPERIMENTAL_CFA_INVALID_RESET_FRAMES:
            self.score_history.clear()
        result = ModelFreeAnalysisResult.unavailable(
            self.MODULE_NAME,
            reason,
            debug_data={
                "quality_status": "Insufficient",
                "possible_attack": "none",
            },
            calibrated=False,
        )
        result.raw_features = dict(raw_features or {})
        result.evidence_family = self.EVIDENCE_FAMILY
        result.attack_targets = list(self.ATTACK_TARGETS)
        result.reason_codes = ["CFA_UNSUPPORTED"]
        result.human_explanation = reason
        return result

    @staticmethod
    def _resampling_marker(roi):
        history = list(getattr(roi, "transform_history", None) or [])
        space = getattr(roi, "coordinate_space", None)
        if space:
            history.append(str(space))
        for step in history:
            lowered = str(step).lower()
            for marker in RESAMPLING_MARKERS:
                if marker in lowered:
                    return str(step)
        return None

    @staticmethod
    def _normalize_map(values):
        array = np.asarray(values, dtype=np.float32)
        if array.size == 0 or not np.any(np.isfinite(array)):
            return np.zeros((64, 64), dtype=np.uint8)
        finite = array[np.isfinite(array)]
        lower, upper = np.percentile(finite, [1.0, 99.0])
        if upper <= lower:
            return np.zeros(array.shape, dtype=np.uint8)
        normalized = np.clip((array - lower) / (upper - lower), 0.0, 1.0)
        return np.round(normalized * 255.0).astype(np.uint8)


CFAPreController = CFASensorTracePreController
