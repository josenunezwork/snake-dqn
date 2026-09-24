"""Synthetic-only provenance qualification, never historical files or models.

Ten test methods exercise at most32 validator calls,128 authenticated in-memory
JSON reads/hashes and128MiB aggregate decoded fixture bytes. No filesystem reads,
checkpoints, native worlds or model calls are involved. Fixture bytes per complete
four-source set are asserted below1MiB before the reader is made available.
"""

import copy
import hashlib
import json
import unittest

from src.evaluation.seed_provenance import (
    COVERAGE,
    DERIVATIONS,
    RUN_SEEDS,
    SCHEMA_VERSION,
    SOURCE_FIELDS,
    SOURCE_SHA256,
    TRAINING_WORLD_COUNT,
    validate_seed_provenance,
)


class StrictSeedProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.training = list(range(2**40, 2**40 + TRAINING_WORLD_COUNT))
        old = {
            name: list(range(2**48 + i * 32, 2**48 + (i + 1) * 32))
            for i, name in enumerate(("solo", "food_pressure", "mixed"))
        }
        preview = {
            name: {"world_seeds": list(range(2**49 + i * 32, 2**49 + (i + 1) * 32))}
            for i, name in enumerate(("solo", "mixed"))
        }
        self.records = {
            "completed_evaluation": {
                "study_id": "task-aligned-20260924",
                "lineages": [2026096101, 2026096102, 2026096103],
                "training_world_seeds": self.training,
                "world_seeds": old,
            },
            "preview": {
                "study_id": "task-aligned-first-lineage-preview-20260924",
                "profiles": preview,
            },
            "training_intent": {
                "study_id": "task-aligned-20260924",
                "runtime_seeds": {"2026096102": 2026092402},
                "parents": {},
            },
            "cz_report": {
                "schema": "cz-pqn-enemy-access-training/v1",
                "seed": 2026096102,
                "config": {"seed": 2026096102, "sgd_seed": 2027096102},
                "provenance": {"seed": 2026096102},
            },
        }
        self.namespaces = {
            "training": list(self.training),
            "development": [1, 2],
            "shakedown": [3, 4],
            "pilot": [5, 6],
            "final": list(range(100, 140)),
            "serving": list(range(200, 250)),
        }
        self.value = {
            "schema_version": SCHEMA_VERSION,
            "source_checkpoint_sha256": SOURCE_SHA256,
            "serving_checkpoint_sha256": SOURCE_SHA256,
            "metadata_sources": {},
            "run_seeds": copy.deepcopy(RUN_SEEDS),
            "derivations": dict(DERIVATIONS),
            "coverage": dict(COVERAGE),
            "selection_world_ids": [x for values in old.values() for x in values]
            + [x for row in preview.values() for x in row["world_seeds"]],
        }
        self.reads = []
        self.seal()

    def seal(self) -> None:
        """Create four small synthetic byte objects and their source descriptors."""
        cz_bytes = json.dumps(self.records["cz_report"], sort_keys=True).encode()
        self.records["training_intent"]["parents"] = {
            "2026096102": {
                "report_path": "/synthetic/cz_report.json",
                "report_sha256": hashlib.sha256(cz_bytes).hexdigest(),
            }
        }
        self.blobs = {}
        for name, record in self.records.items():
            path = f"/synthetic/{name}.json"
            encoded = json.dumps(record, sort_keys=True).encode()
            self.blobs[path] = encoded
            self.value["metadata_sources"][name] = {
                "path": path,
                "sha256": hashlib.sha256(encoded).hexdigest(),
                "fields": list(SOURCE_FIELDS[name]),
            }
        self.assertLess(sum(map(len, self.blobs.values())), 1024**2)

    def read_metadata(self, path: str, expected: str) -> dict:
        self.reads.append(path)
        data = self.blobs[path]
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("synthetic authentication mismatch")
        return json.loads(data)

    def validate(self) -> dict:
        return validate_seed_provenance(
            self.value,
            seed_namespaces=self.namespaces,
            source_checkpoint_sha256=SOURCE_SHA256,
            serving_checkpoint_sha256=SOURCE_SHA256,
            read_metadata=self.read_metadata,
        )

    def test_authenticates_exact_four_sources_and_detaches_summary(self) -> None:
        result = self.validate()
        self.assertEqual(len(self.reads), 4)
        self.assertEqual(len(set(self.reads)), 4)
        self.assertEqual(result["training_world_count"], TRAINING_WORLD_COUNT)
        self.assertEqual(result["selection_world_count"], 160)
        self.assertEqual(result["metadata_bytes_ceiling"], 11 * 1024**2)
        self.assertEqual(
            result["metadata_role_byte_ceilings"],
            {
                "cz_report": 8 * 1024**2,
                "completed_evaluation": 1024**2,
                "preview": 1024**2,
                "training_intent": 1024**2,
            },
        )
        self.assertEqual(result["coverage"]["ancestry"], "incomplete")
        result["run_seeds"][0]["value"] = 0
        self.assertEqual(self.value["run_seeds"], RUN_SEEDS)
        json.dumps(result, allow_nan=False)

    def test_uint64_max_and_low_word_are_not_conflated(self) -> None:
        self.records["completed_evaluation"]["training_world_seeds"][-1] = 2**64 - 1
        self.namespaces["training"][-1] = 2**64 - 1
        self.namespaces["development"] = [2**32 - 1]
        self.seal()
        self.assertEqual(self.validate()["training_world_count"], TRAINING_WORLD_COUNT)

    def test_rejects_narrowing_and_noninteger_ids_before_reads(self) -> None:
        original = copy.deepcopy(self.namespaces)
        for value in (True, 1.0, -1, 2**64):
            self.namespaces = copy.deepcopy(original)
            self.namespaces["training"][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.validate()
        self.namespaces = copy.deepcopy(original)
        self.namespaces["development"] = [2**32]
        with self.assertRaises(ValueError):
            self.validate()
        self.assertEqual(self.reads, [])

    def test_rejects_duplicate_and_cross_namespace_ids(self) -> None:
        original = copy.deepcopy(self.namespaces)
        for namespace, ids in (
            ("training", [self.training[1], *self.training[1:]]),
            ("pilot", [1, 6]),
            ("serving", list(range(200, 249))),
        ):
            self.namespaces = copy.deepcopy(original)
            self.namespaces[namespace] = ids
            with self.subTest(namespace=namespace), self.assertRaises(ValueError):
                self.validate()
        self.assertEqual(self.reads, [])

    def test_rejects_exact_historical_overlap(self) -> None:
        self.records["completed_evaluation"]["training_world_seeds"][0] = 1
        self.namespaces["training"][0] = 1
        self.seal()
        with self.assertRaises(ValueError):
            self.validate()
        self.assertEqual(self.reads, [])
        self.records["completed_evaluation"]["training_world_seeds"][0] = 2**40
        self.namespaces["training"][0] = 2**40
        old_id = self.records["completed_evaluation"]["world_seeds"]["solo"][0]
        self.records["completed_evaluation"]["world_seeds"]["solo"][0] = 1
        self.value["selection_world_ids"].remove(old_id)
        self.value["selection_world_ids"].append(1)
        self.seal()
        with self.assertRaises(ValueError):
            self.validate()
        self.assertEqual(self.reads, [])

    def test_rejects_missing_or_fabricated_recorded_ids(self) -> None:
        self.namespaces["training"][0] = 2026092402  # A run seed is not a recorded world.
        with self.assertRaises(ValueError):
            self.validate()
        self.namespaces["training"] = list(self.training)
        self.value["selection_world_ids"][0] += 10**6
        with self.assertRaises(ValueError):
            self.validate()

    def test_rejects_changed_authenticated_bytes(self) -> None:
        path = "/synthetic/completed_evaluation.json"
        self.blobs[path] += b" "
        with self.assertRaisesRegex(ValueError, "authentication"):
            self.validate()
        self.assertEqual(len(self.reads), 1)

    def test_rejects_unbound_fields_derivation_and_coverage_claims(self) -> None:
        original = copy.deepcopy(self.value)
        changes = (
            lambda v: v["metadata_sources"]["preview"].update(fields=["arbitrary"]),
            lambda v: v["metadata_sources"]["preview"].update(path="/synthetic/../raw.json"),
            lambda v: v["metadata_sources"]["preview"].update(path="/synthetic/model.pth"),
            lambda v: v["derivations"].update(task_aligned_world="truncate32"),
            lambda v: v["coverage"].update(all_history_novelty=True),
            lambda v: v["run_seeds"][0].update(kind="world_seed"),
        )
        for change in changes:
            self.value = copy.deepcopy(original)
            change(self.value)
            with self.assertRaises(ValueError):
                self.validate()
        self.assertEqual(self.reads, [])

    def test_rejects_source_identity_and_unsupported_descriptor_fields(self) -> None:
        self.value["source_checkpoint_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.validate()
        self.value["source_checkpoint_sha256"] = SOURCE_SHA256
        self.value["extra"] = "unsupported"
        with self.assertRaises(ValueError):
            self.validate()
        del self.value["extra"]
        with self.assertRaises(ValueError):
            validate_seed_provenance(
                self.value,
                seed_namespaces=self.namespaces,
                source_checkpoint_sha256=SOURCE_SHA256,
                serving_checkpoint_sha256="a" * 64,
                read_metadata=self.read_metadata,
            )
        self.assertEqual(self.reads, [])

    def test_rejects_authenticated_wrong_seed_and_parent_report_link(self) -> None:
        self.records["cz_report"]["config"]["sgd_seed"] += 1
        self.seal()
        with self.assertRaises(ValueError):
            self.validate()
        self.records["cz_report"]["config"]["sgd_seed"] -= 1
        self.seal()
        entry = self.records["training_intent"]["parents"]["2026096102"]
        entry["report_sha256"] = "0" * 64
        path = "/synthetic/training_intent.json"
        self.blobs[path] = json.dumps(self.records["training_intent"], sort_keys=True).encode()
        self.value["metadata_sources"]["training_intent"]["sha256"] = hashlib.sha256(
            self.blobs[path]
        ).hexdigest()
        with self.assertRaises(ValueError):
            self.validate()
