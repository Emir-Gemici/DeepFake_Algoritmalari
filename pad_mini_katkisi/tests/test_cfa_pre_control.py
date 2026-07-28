import unittest

import cv2
import numpy as np

import config
from cfa_pre_control import CFASensorTracePreController
from data_models import FaceBox
from model_free_analysis import ModelFreePreControlContextBuilder


FRAME_SIDE = 640
FACE_BOX = FaceBox(192, 192, 256, 256)


def textured_frame(seed, side=FRAME_SIDE):
    """Multi-octave texture with fine detail and structural edges.

    Fine detail is required: the demosaic trace lives in the prediction error,
    and a smooth image carries no measurable prediction error at all.
    """
    random = np.random.default_rng(seed)
    image = np.full((side, side, 3), (96.0, 112.0, 138.0), dtype=np.float32)
    for octave, amplitude in ((1, 9.0), (2, 13.0), (4, 18.0), (8, 24.0)):
        coarse = random.normal(
            0.0,
            1.0,
            (max(2, side // octave), max(2, side // octave)),
        ).astype(np.float32)
        image += amplitude * cv2.resize(
            coarse,
            (side, side),
            interpolation=cv2.INTER_LINEAR,
        )[..., None]
    for _ in range(6):
        x0 = int(random.integers(0, side))
        y0 = int(random.integers(0, side))
        tone = float(random.uniform(40.0, 190.0))
        cv2.rectangle(
            image,
            (x0, y0),
            (
                int(np.clip(x0 + random.integers(30, 160), 0, side)),
                int(np.clip(y0 + random.integers(30, 160), 0, side)),
            ),
            (tone, tone * 0.95, tone * 0.9),
            -1,
        )
    image += random.normal(0.0, 4.5, image.shape).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.uint8)


def bayer_demosaic(image):
    """Send an image through a real Bayer sampling and demosaic chain.

    Each pixel keeps a single colour component (RGGB layout) and the two
    missing green values are reconstructed by OpenCV. The result carries the
    same period-2 interpolation signature that a real camera leaves.
    """
    height, width = image.shape[:2]
    height -= height % 2
    width -= width % 2
    cropped = image[:height, :width]
    mosaic = np.zeros((height, width), dtype=np.uint8)
    blue, green, red = cropped[:, :, 0], cropped[:, :, 1], cropped[:, :, 2]
    mosaic[0::2, 0::2] = red[0::2, 0::2]
    mosaic[0::2, 1::2] = green[0::2, 1::2]
    mosaic[1::2, 0::2] = green[1::2, 0::2]
    mosaic[1::2, 1::2] = blue[1::2, 1::2]
    return cv2.cvtColor(mosaic, cv2.COLOR_BayerBG2BGR)


def build_context(frame, face_box=FACE_BOX):
    return ModelFreePreControlContextBuilder().build(
        0.0,
        frame,
        frame,
        face_box,
    )


class CFASensorTraceTests(unittest.TestCase):
    def test_demosaic_chain_produces_a_measurable_trace(self):
        """Positive control: the physics must be measurable at all."""
        analyzer = CFASensorTracePreController()
        plain = textured_frame(11)
        camera = bayer_demosaic(plain)

        plain_strength = analyzer.measure_cfa_strength(plain)["strength"]
        camera_strength = analyzer.measure_cfa_strength(camera)["strength"]

        self.assertGreater(
            camera_strength,
            config.EXPERIMENTAL_CFA_BACKGROUND_TRACE_GATE,
        )
        self.assertLess(plain_strength, camera_strength)

    def test_consistent_camera_frame_is_not_flagged(self):
        frame = bayer_demosaic(textured_frame(12))

        result = CFASensorTracePreController().analyze(build_context(frame))

        self.assertTrue(result.available)
        self.assertFalse(result.triggered)
        self.assertLess(result.raw_score, config.EXPERIMENTAL_CFA_TRIGGER_SCORE)
        self.assertNotIn(
            "CFA_FACE_BACKGROUND_MISMATCH",
            result.reason_codes,
        )

    def test_face_without_sensor_trace_inside_camera_frame_is_flagged(self):
        """The scored case: background keeps the trace, the face does not."""
        plain = textured_frame(13)
        frame = bayer_demosaic(plain)
        # The inserted face content never passed through the CFA. Everything
        # else about the frame is unchanged, so only provenance differs.
        frame[
            FACE_BOX.y : FACE_BOX.y + FACE_BOX.height,
            FACE_BOX.x : FACE_BOX.x + FACE_BOX.width,
        ] = plain[
            FACE_BOX.y : FACE_BOX.y + FACE_BOX.height,
            FACE_BOX.x : FACE_BOX.x + FACE_BOX.width,
        ]

        result = CFASensorTracePreController().analyze(build_context(frame))

        self.assertTrue(result.available)
        self.assertTrue(result.triggered)
        self.assertIn("CFA_FACE_BACKGROUND_MISMATCH", result.reason_codes)
        self.assertGreater(
            result.raw_features["background_cfa_strength"],
            result.raw_features["face_cfa_strength"],
        )
        self.assertEqual(result.evidence_family, "sensor")

    def test_absent_trace_everywhere_is_unsupported_not_suspicious(self):
        """Absence alone must never become evidence."""
        frame = textured_frame(14)

        result = CFASensorTracePreController().analyze(build_context(frame))

        self.assertFalse(result.supported)
        self.assertIsNone(result.score)
        self.assertEqual(result.reliability, 0.0)
        self.assertIn("CFA_UNSUPPORTED", result.reason_codes)
        self.assertIn("absence alone", result.human_explanation)

    def test_resampled_roi_is_rejected(self):
        frame = bayer_demosaic(textured_frame(15))
        context = build_context(frame)
        context.rois["raw_face"].transform_history = [
            "decoded_bgr",
            "resize_to_analysis_size",
        ]

        result = CFASensorTracePreController().analyze(context)

        self.assertFalse(result.supported)
        self.assertIn("CFA_UNSUPPORTED", result.reason_codes)
        self.assertIn("resampled", result.human_explanation)

    def test_measurement_is_invariant_to_horizontal_mirroring(self):
        """The pipeline mirrors frames; that must not change the verdict.

        A horizontal flip swaps the two diagonal phase groups when the width
        is even. Because the measurement uses the absolute group difference
        and a globally dominant sign, the strength is unchanged.
        """
        analyzer = CFASensorTracePreController()
        camera = bayer_demosaic(textured_frame(16))

        direct = analyzer.measure_cfa_strength(camera)["strength"]
        mirrored = analyzer.measure_cfa_strength(cv2.flip(camera, 1))["strength"]

        self.assertAlmostEqual(direct, mirrored, delta=0.05)

    def test_debug_images_are_produced_for_supported_frames(self):
        analyzer = CFASensorTracePreController()
        frame = bayer_demosaic(textured_frame(17))

        result = analyzer.analyze(build_context(frame))
        images = analyzer.get_debug_images()

        self.assertTrue(result.available)
        self.assertEqual(
            set(images),
            {"cfa_face_phase_map", "cfa_background_phase_map"},
        )
        self.assertTrue(all(image.size > 0 for image in images.values()))


if __name__ == "__main__":
    unittest.main()
