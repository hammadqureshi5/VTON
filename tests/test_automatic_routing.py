import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image

import app as app_module
import clothing_classifier
import flux_client
from clothing_taxonomy import CATEGORY_LABELS, GARMENTS
from dynamic_prompts import build_prompt


def make_png(size=(768, 1024), color=(120, 140, 160)) -> bytes:
    output = BytesIO()
    Image.new("RGB", size, color).save(output, format="PNG")
    return output.getvalue()


class TaxonomyAndPromptTests(unittest.TestCase):
    def test_every_subcategory_has_role_prompts_and_builds(self):
        self.assertEqual(
            {spec.category for spec in GARMENTS.values()},
            set(CATEGORY_LABELS),
        )

        for key, spec in GARMENTS.items():
            with self.subTest(key=key):
                self.assertGreaterEqual(len(spec.prompts), 3)
                self.assertTrue(spec.detail_focus)
                prompt = build_prompt(
                    "unknown",
                    key,
                    source_confident=False,
                    target_confident=False,
                )
                self.assertIn("IMAGE 1 is the source person", prompt)
                self.assertIn("IMAGE 2 is the clothing reference", prompt)
                self.assertIn(spec.subcategory, prompt)
                self.assertIn(spec.detail_focus, prompt)
                self.assertIn("Reproduce only visible evidence", prompt)

    def test_upper_prompt_preserves_lower_garment(self):
        prompt = build_prompt("short-top-and-bottom", "hoodie")
        self.assertIn("Modify only the upper-body clothing", prompt)
        self.assertIn("lower garment and footwear unchanged", prompt)
        self.assertNotIn("Transfer both the upper and lower pieces", prompt)

    def test_lower_prompt_preserves_upper_garment(self):
        prompt = build_prompt("dress-or-gown", "jeans")
        self.assertIn("Replace only the lower-body garment", prompt)
        self.assertIn("upper garments and footwear unchanged", prompt)
        self.assertIn("denim wash and texture", prompt)

    def test_full_outfit_prompt_transfers_all_visible_pieces(self):
        prompt = build_prompt("long-top-and-bottom", "suit")
        self.assertIn("Replace the complete visible outfit", prompt)
        self.assertIn("Transfer both the upper and lower pieces", prompt)
        self.assertIn("matching trouser cut", prompt)

    def test_partial_edit_handles_one_piece_source_boundary(self):
        upper_prompt = build_prompt("dress-or-gown", "shirt")
        lower_prompt = build_prompt("jumpsuit", "trousers")

        self.assertIn("separate skirt-like lower garment", upper_prompt)
        self.assertIn("Preserve its bodice as a separate upper garment", lower_prompt)

    def test_outerwear_does_not_split_one_piece_source(self):
        prompt = build_prompt("dress-or-gown", "jacket")

        self.assertIn("existing one-piece garment intact", prompt)
        self.assertIn("Place the referenced outerwear over it", prompt)
        self.assertNotIn("separate skirt-like lower garment", prompt)

    def test_uncertain_source_does_not_force_structural_conversion(self):
        prompt = build_prompt(
            "dress-or-gown",
            "shirt",
            source_confident=False,
        )

        self.assertIn("source-outfit classification is uncertain", prompt)
        self.assertNotIn("separate skirt-like lower garment", prompt)

    def test_legacy_labels_remain_supported(self):
        prompt = build_prompt("kurta", "shirt and pants")
        self.assertIn("Shirt and bottom outfit", prompt)
        self.assertIn("long tunic-style upper garment", prompt)


class RoleAwareClassifierTests(unittest.TestCase):
    def test_reference_role_uses_reference_taxonomy(self):
        def fake_classifier(_image, candidate_labels, hypothesis_template):
            self.assertEqual(
                hypothesis_template,
                clothing_classifier.HYPOTHESIS_TEMPLATE,
            )
            return [
                {
                    "label": label,
                    "score": 1.0 if "hooded sweatshirt product" in label else 0.001,
                }
                for label in candidate_labels
            ]

        with patch.object(
            clothing_classifier,
            "get_classifier",
            return_value=fake_classifier,
        ):
            results = clothing_classifier.classify_clothing(
                make_png(),
                role="reference",
            )

        self.assertEqual(results[0]["label"], "hoodie")
        self.assertEqual(results[0]["category"], "upper-garment")
        self.assertEqual(results[0]["subcategory"], "Hoodie")

    def test_invalid_role_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "role must"):
            clothing_classifier.classify_clothing(make_png(), role="invalid")

    def test_tiny_absolute_scores_remain_low_confidence(self):
        def weak_classifier(_image, candidate_labels, hypothesis_template):
            return [
                {
                    "label": label,
                    "score": 0.002 if "hooded sweatshirt product" in label else 0.001,
                }
                for label in candidate_labels
            ]

        with patch.object(
            clothing_classifier,
            "get_classifier",
            return_value=weak_classifier,
        ):
            results = clothing_classifier.classify_clothing(
                make_png(),
                role="reference",
            )

        self.assertEqual(results[0]["label"], "hoodie")
        self.assertLess(results[0]["score"], 0.01)
        self.assertFalse(results[0]["confident"])


class AutomaticGenerateRouteTests(unittest.TestCase):
    def setUp(self):
        app_module.app.config.update(TESTING=True)
        self.client = app_module.app.test_client()

    def test_index_exposes_only_automatic_two_upload_workflow(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="image-a"', response.data)
        self.assertIn(b'id="image-b"', response.data)
        self.assertNotIn(b'id="category"', response.data)
        self.assertNotIn(b'id="auto-classify"', response.data)

    def test_generation_needs_only_two_uploads(self):
        source = {
            "label": "short-top-and-bottom",
            "category": "source-outfit",
            "subcategory": "Short Top And Bottom",
            "structure": "two-piece",
            "score": 0.72,
            "margin": 0.2,
            "runner_up": "outerwear-and-bottom",
            "confident": True,
        }
        reference = {
            "label": "hoodie",
            "category": "upper-garment",
            "subcategory": "Hoodie",
            "structure": "upper-layer",
            "score": 0.61,
            "margin": 0.18,
            "runner_up": "sweater",
            "confident": True,
        }

        with (
            patch.object(
                app_module.clothing_classifier,
                "classify_clothing",
                side_effect=[[source], [reference]],
            ) as classify,
            patch.object(
                app_module.flux_client,
                "generate",
                return_value={
                    "images": ["ZmFrZS1wbmc="],
                    "job_id": "test-job",
                    "timings": {
                        "total": 1.0,
                        "poll": 0.8,
                        "flux_inference": 0.6,
                        "flux_inference_source": "upstream",
                    },
                },
            ) as generate,
        ):
            response = self.client.post(
                "/api/generate",
                data={
                    "image_a": (BytesIO(make_png()), "person.png"),
                    "image_b": (BytesIO(make_png((600, 600))), "hoodie.png"),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["classification"]["garment"]["label"], "hoodie")
        self.assertIn("elapsed", payload["classification"]["person"])
        self.assertIn("elapsed", payload["classification"]["garment"])
        self.assertIn("classifier_person", payload["timings"])
        self.assertIn("classifier_garment", payload["timings"])
        self.assertEqual(payload["timings"]["flux_inference"], 0.6)
        self.assertGreaterEqual(payload["timings"]["ai_inference_total"], 0.6)
        self.assertEqual(classify.call_args_list[0].kwargs["role"], "source")
        self.assertEqual(classify.call_args_list[1].kwargs["role"], "reference")

        prompt = generate.call_args.args[0]
        settings = generate.call_args.kwargs
        self.assertIn("Upper garment > Hoodie", prompt)
        self.assertEqual(settings["width"], 768)
        self.assertEqual(settings["height"], 1024)
        self.assertEqual(settings["num_inference_steps"], 30)
        self.assertEqual(settings["guidance_scale"], 7.5)

    def test_invalid_image_returns_clear_400(self):
        response = self.client.post(
            "/api/generate",
            data={
                "image_a": (BytesIO(b"not an image"), "person.jpg"),
                "image_b": (BytesIO(make_png()), "garment.png"),
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("valid supported image", response.get_json()["error"])

    def test_extreme_person_aspect_ratio_is_rejected(self):
        response = self.client.post(
            "/api/generate",
            data={
                "image_a": (BytesIO(make_png((2048, 128))), "person.png"),
                "image_b": (BytesIO(make_png()), "garment.png"),
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("aspect ratio is too extreme", response.get_json()["error"])

    def test_classifier_outage_returns_503(self):
        with (
            patch.object(
                app_module.clothing_classifier,
                "classify_clothing",
                side_effect=clothing_classifier.ClassificationError(
                    "clothing analysis is temporarily unavailable"
                ),
            ),
            patch.object(app_module.flux_client, "generate") as generate,
        ):
            response = self.client.post(
                "/api/generate",
                data={
                    "image_a": (BytesIO(make_png()), "person.png"),
                    "image_b": (BytesIO(make_png()), "garment.png"),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 503)
        self.assertFalse(generate.called)

    def test_request_limit_remains_413(self):
        original_limit = app_module.app.config["MAX_CONTENT_LENGTH"]
        app_module.app.config["MAX_CONTENT_LENGTH"] = 100
        try:
            response = self.client.post(
                "/api/generate",
                data={
                    "image_a": (BytesIO(make_png()), "person.png"),
                    "image_b": (BytesIO(make_png()), "garment.png"),
                },
                content_type="multipart/form-data",
            )
        finally:
            app_module.app.config["MAX_CONTENT_LENGTH"] = original_limit

        self.assertEqual(response.status_code, 413)


class FluxTimingTests(unittest.TestCase):
    def test_reads_model_reported_inference_seconds(self):
        self.assertEqual(
            flux_client._extract_inference_seconds({
                "timings": {"inference_time": "1.25"}
            }),
            1.25,
        )

    def test_converts_reported_milliseconds(self):
        self.assertEqual(
            flux_client._extract_inference_seconds({"generation_ms": 850}),
            0.85,
        )

    def test_missing_or_invalid_inference_time_returns_none(self):
        self.assertIsNone(
            flux_client._extract_inference_seconds({
                "inference_time": "not-a-number"
            })
        )


if __name__ == "__main__":
    unittest.main()
