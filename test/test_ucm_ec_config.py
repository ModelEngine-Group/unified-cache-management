"""EC configuration, state and batched loads; CPU tensors and mocked Store I/O."""

import base64
import copy
import ctypes
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import uuid
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, patch

import numpy as np
import torch
import yaml
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

from ucm.integration.vllm import ucm_ec_connector as ec
from ucm.integration.vllm.ec import common as ec_common
from ucm.integration.vllm.ec import scheduler as ec_scheduler
from ucm.integration.vllm.ec import store_adapter as ec_store
from ucm.integration.vllm.ec import worker as ec_worker
from ucm.integration.vllm.request_hasher import RequestHasher
from ucm.store.ucmstore_v1 import UcmKVStoreBaseV1
from ucm.utils import Config


def cpu_chunk(address, layout):
    """View raw CPU chunk bytes without retaining the original Tensor owner."""
    buffer = (ctypes.c_ubyte * layout.chunk_bytes).from_address(int(address))
    return torch.frombuffer(buffer, dtype=torch.uint8)


class ECConfigTest(unittest.TestCase):
    def setUp(self):
        self.config = {
            "ucm_connector_name": "CustomRegisteredStore",
            "ucm_connector_config": {"storage_backends": "/first:/second"},
            "encoder_cache_config": {"chunk_bytes_kb": 32},
        }
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                model="org/model",
                dtype=torch.bfloat16,
                hf_config=None,
                multimodal_config=None,
                revision=None,
                code_revision=None,
                tokenizer_revision=None,
                get_inputs_embeds_size=lambda: 5120,
            ),
            parallel_config=SimpleNamespace(
                data_parallel_rank=0,
                tensor_parallel_size=4,
            ),
            instance_id="instance",
            ec_transfer_config=SimpleNamespace(engine_id="engine"),
        )

    def layout(self, config=None):
        return ec.resolve_encoder_cache_layout(
            self.vllm_config,
            self.config["encoder_cache_config"] if config is None else config,
        )

    def create_store(self, role=ec.ECConnectorRole.SCHEDULER, layout=None):
        with (
            patch.object(ec_store.UcmConnectorFactoryV1, "create_connector") as factory,
            patch.object(
                ec_store,
                "create_device",
                return_value=SimpleNamespace(get_numa_node=lambda _: 0),
            ),
            patch.object(
                ec_store, "_scheduler_read_unique_id", return_value="uid-scheduler"
            ),
            patch.object(
                ec_store, "_worker_generate_unique_id", return_value="uid-worker"
            ),
        ):
            result = ec.create_ucm_ec_store(
                vllm_config=self.vllm_config,
                role=role,
                layout=self.layout() if layout is None else layout,
                ec_config=self.config,
                device_id=-1 if role == ec.ECConnectorRole.SCHEDULER else 0,
            )
        self.assertIs(result, factory.return_value)
        name, config = factory.call_args.args
        self.assertEqual(name, "CustomRegisteredStore")
        return config

    def test_ec_yaml_loads_without_kv_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ec.yaml"
            path.write_text(yaml.safe_dump({"ucm_ec_connector": self.config}))
            transfer = SimpleNamespace(
                ec_connector_extra_config={"UCM_CONFIG_FILE": str(path)}
            )
            self.assertEqual(Config.load_ec_config(transfer), self.config)

    def test_invalid_ec_yaml_fails_at_loading_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ec.yaml"
            transfer = SimpleNamespace(
                ec_connector_extra_config={"UCM_CONFIG_FILE": str(path)}
            )
            for content in ("", "[", "[]", "ucm_ec_connector: []"):
                with self.subTest(content=content):
                    path.write_text(content)
                    with self.assertRaises(ValueError):
                        Config.load_ec_config(transfer)

    def test_existing_kv_config_entrypoints_are_preserved(self):
        self.assertEqual(Config(None).get_config(), {})
        inline = {"ucm_connectors": [{"ucm_connector_name": "ExistingStore"}]}
        self.assertEqual(
            Config(SimpleNamespace(kv_connector_extra_config=inline)).get_config(),
            inline,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kv.yaml"
            path.write_text(yaml.safe_dump(inline))
            transfer = SimpleNamespace(
                kv_connector_extra_config={"UCM_CONFIG_FILE": str(path)}
            )
            self.assertEqual(Config(transfer).get_config(), inline)

    def test_chunk_bytes_kb_default_and_explicit_independent_of_width_and_dtype(self):
        self.vllm_config.model_config.get_inputs_embeds_size = Mock(
            side_effect=AssertionError("not needed for fixed-byte layout")
        )
        default_layout = self.layout({})
        self.assertEqual(
            default_layout.chunk_bytes, ec.DEFAULT_CHUNK_BYTES_KB * 1024
        )
        self.assertEqual(default_layout.dtype, torch.bfloat16)

        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                self.vllm_config.model_config.dtype = dtype
                with patch.object(ec_common.logger, "warning") as warn:
                    layout = self.layout({"chunk_bytes_kb": 64})
                self.assertEqual(layout.chunk_bytes, 64 * 1024)
                self.assertEqual(layout.dtype, dtype)
                warn.assert_not_called()

        with patch.object(ec_common.logger, "warning") as warn:
            unaligned = self.layout({"chunk_bytes_kb": 6})
        self.assertEqual(unaligned.chunk_bytes, 6 * 1024)
        warn.assert_called_once()
        self.vllm_config.model_config.get_inputs_embeds_size.assert_not_called()

    def test_invalid_chunk_bytes_kb_are_rejected(self):
        for kb in (0, -1, 1.5, "512", True, None):
            with self.subTest(kb=kb), self.assertRaises(ec.EncoderCacheLayoutError):
                self.layout({"chunk_bytes_kb": kb})

    def test_explicit_ec_width_supports_int_and_per_modality_dict(self):
        model = self.vllm_config.model_config
        model.get_inputs_embeds_size = Mock(side_effect=AssertionError("not needed"))
        uniform = self.hash_connector(
            encoder_config={
                "chunk_bytes_kb": 512,
                "encoder_cache_hidden_dim": 4096,
            }
        )
        self.assertEqual(uniform.config.configured_hidden_dim, 4096)
        self.assertEqual(uniform.config.configured_hidden_dims, {})
        self.assertEqual(uniform.layout.chunk_bytes, 512 * 1024)

        per_mod = self.hash_connector(
            encoder_config={
                "chunk_bytes_kb": 512,
                "encoder_cache_hidden_dim": {"image": 3584, "video": 3589},
            }
        )
        self.assertIsNone(per_mod.config.configured_hidden_dim)
        self.assertEqual(
            per_mod.config.configured_hidden_dims, {"image": 3584, "video": 3589}
        )
        model.get_inputs_embeds_size.assert_not_called()

    def test_deepstack_width_uses_structure_independently_of_model_name(self):
        model = self.vllm_config.model_config
        model.hf_config = SimpleNamespace(
            vision_config=SimpleNamespace(
                out_hidden_size=1024,
                deepstack_visual_indexes=[1, 3, 5],
            )
        )
        model.get_inputs_embeds_size = Mock(side_effect=AssertionError("not needed"))
        for name in ("org/renamed-model", "/local/checkpoint"):
            with self.subTest(name=name):
                model.model = name
                self.assertEqual(ec_common._configured_encoder_width(model), 4096)

    def test_empty_deepstack_falls_back_to_inputs_embeds_width(self):
        self.vllm_config.model_config.hf_config = SimpleNamespace(
            vision_config=SimpleNamespace(
                out_hidden_size=1024,
                deepstack_visual_indexes=[],
            ),
        )
        self.assertEqual(
            ec_common._configured_encoder_width(self.vllm_config.model_config),
            5120,
        )

    def test_missing_or_none_deepstack_falls_back_to_inputs_embeds_width(self):
        for vision_config in (
            SimpleNamespace(out_hidden_size=1024),
            SimpleNamespace(out_hidden_size=1024, deepstack_visual_indexes=None),
        ):
            with self.subTest(vision_config=vision_config):
                self.vllm_config.model_config.hf_config = SimpleNamespace(
                    vision_config=vision_config,
                )
                self.assertEqual(
                    ec_common._configured_encoder_width(
                        self.vllm_config.model_config
                    ),
                    5120,
                )

    def test_missing_output_width_uses_vllm_input_width(self):
        self.vllm_config.model_config.hf_config = SimpleNamespace(
            vision_config=SimpleNamespace(deepstack_visual_indexes=[1, 3]),
        )
        self.assertEqual(
            ec_common._configured_encoder_width(self.vllm_config.model_config),
            5120,
        )

    def test_invalid_explicit_width_is_rejected(self):
        for width in (
            0,
            -1,
            True,
            1.5,
            "4096",
            {},
            {"": 4096},
            {"image": 0},
            {"image": True},
            {"image": 1.5},
        ):
            with (
                self.subTest(width=width),
                self.assertRaises(ec.EncoderCacheLayoutError),
            ):
                self.hash_connector(
                    encoder_config={
                        "chunk_bytes_kb": 512,
                        "encoder_cache_hidden_dim": width,
                    }
                )

    def test_measured_output_widths_drive_scheduler_keys_with_fixed_byte_store(self):
        base = self.hash_connector()
        req = FakeRequest("req-img", ("image", 7))
        self.assertTrue(base.ensure_cache_available(req, 0))
        base_entry = base._scheduler._active_items["image"]
        self.assertEqual(base_entry.spec.tensor_info.width, 5120)

        measured_cfg = copy.deepcopy(self.vllm_config)
        measured_cfg.ec_transfer_config.mm_encoder_output_widths = {
            "image": 8192,
            "video": 3589,
        }
        measured = self.hash_connector(config=measured_cfg)
        self.assertEqual(measured.layout.chunk_bytes, base.layout.chunk_bytes)
        req_measured = FakeRequest("req-measured", ("image", 7))
        self.assertTrue(measured.ensure_cache_available(req_measured, 0))
        measured_entry = measured._scheduler._active_items["image"]
        self.assertEqual(measured_entry.spec.tensor_info.width, 8192)
        self.assertNotEqual(
            base_entry.spec.chunk_ids, measured_entry.spec.chunk_ids
        )

    def test_disabled_epd_keeps_ordinary_configuration(self):
        implicit = self.hash_connector()
        explicit = self.hash_connector(
            encoder_config={"enable_epd_disaggregate": False}
        )
        self.assertFalse(explicit.config.enable_epd_disaggregate)
        self.assertEqual(self.chunk_keys(implicit), self.chunk_keys(explicit))

    def test_epd_options_validate_types_before_opening_store(self):
        transfer = self.vllm_config.ec_transfer_config
        transfer.is_ec_producer = False
        transfer.is_ec_consumer = True
        for name, values in (
            ("epd_timeout_ms", (0, -1, True, False, 1.5, "30000", None)),
            ("enable_epd_disaggregate", ("false", "true", 0, 1, None, [])),
        ):
            for value in values:
                config = copy.deepcopy(self.config)
                config["encoder_cache_config"][name] = value
                with (
                    self.subTest(name=name, value=value),
                    patch.object(Config, "load_ec_config", return_value=config),
                    patch.object(ec_store, "create_ucm_ec_store") as create_store,
                    self.assertRaisesRegex(ValueError, name),
                ):
                    ec.UCMECConnector(self.vllm_config, ec.ECConnectorRole.SCHEDULER)
                create_store.assert_not_called()
        for enabled in (True, False):
            connector = self.hash_connector(
                encoder_config={
                    "enable_epd_disaggregate": enabled,
                    "epd_timeout_ms": 50,
                }
            )
            self.assertEqual(connector.config.enable_epd_disaggregate, enabled)
            self.assertEqual(connector.config.epd_timeout_ms, 50)

    def test_pruning_is_allowed_and_salts_hash_meta_without_changing_non_pruning_seed(
        self,
    ):
        base_meta = json.loads(ec.build_ec_hash_meta(self.vllm_config, {}))
        self.assertEqual(base_meta[0], "ucm:ec:v2")
        self.assertEqual(len(base_meta), 3)

        variants = [
            None,
            ("evs", 0.5),
            ("evs", 0.7),
            ("vidcom2", 0.5),
        ]
        for namespace in ({}, {"cache_namespace": "shared"}):
            key_sets = []
            for spec in variants:
                cfg = copy.deepcopy(self.vllm_config)
                if spec is not None:
                    method, rate = spec
                    cfg.model_config.multimodal_config = SimpleNamespace(
                        compute_hash=lambda: "mm-same",
                        is_multimodal_pruning_enabled=lambda: True,
                        get_video_pruning_spec=lambda m=method, r=rate: (m, r),
                    )
                else:
                    cfg.model_config.multimodal_config = SimpleNamespace(
                        compute_hash=lambda: "mm-same",
                        is_multimodal_pruning_enabled=lambda: False,
                        get_video_pruning_spec=lambda: None,
                    )
                meta = json.loads(ec.build_ec_hash_meta(cfg, namespace))
                self.assertEqual(meta[0], "ucm:ec:v2")
                if spec is None:
                    self.assertEqual(len(meta), 3)
                else:
                    self.assertEqual(len(meta), 4)
                    self.assertEqual(meta[3], [spec[0], spec[1]])
                connector = self.hash_connector(config=cfg, encoder_config=namespace)
                self.assertEqual(connector.config.pruning_spec, spec)
                key_sets.append(self.chunk_keys(connector, width=3589))
            self.assertEqual(len(set(key_sets)), len(variants))

    def test_epd_keeps_existing_role_and_pipeline_acceptance(self):
        self.config["ucm_connector_name"] = "UcmPipelineStore"
        self.config["encoder_cache_config"]["enable_epd_disaggregate"] = True
        for producer, consumer in ((True, False), (False, True), (True, True)):
            self.vllm_config.ec_transfer_config.is_ec_producer = producer
            self.vllm_config.ec_transfer_config.is_ec_consumer = consumer
            for pipeline in ("Cache", "Cache|Empty", "Cache|Posix"):
                self.config["ucm_connector_config"]["store_pipeline"] = pipeline
                with (
                    self.subTest(
                        producer=producer, consumer=consumer, pipeline=pipeline
                    ),
                    patch.object(Config, "load_ec_config", return_value=self.config),
                    patch.object(ec_store, "create_ucm_ec_store") as create_store,
                ):
                    connector = ec.UCMECConnector(
                        self.vllm_config, ec.ECConnectorRole.SCHEDULER
                    )
                self.assertEqual(
                    (connector.is_producer, connector.is_consumer), (producer, consumer)
                )
                create_store.assert_called_once()

    def test_ec_meta_preserves_model_identity(self):
        model = self.vllm_config.model_config
        model.revision = "weights-revision"
        model.code_revision = "code-revision"
        model.tokenizer_revision = "tokenizer-revision"
        model.hf_config = SimpleNamespace(
            _commit_hash="commit",
            architectures=["CustomArchitecture"],
        )
        model.multimodal_config = SimpleNamespace(compute_hash=lambda: "mm-hash")
        self.assertEqual(
            json.loads(ec.build_ec_hash_meta(self.vllm_config, {})),
            [
                "ucm:ec:v2",
                [
                    "org/model",
                    "weights-revision",
                    "code-revision",
                    "tokenizer-revision",
                    "commit",
                    ["CustomArchitecture"],
                    "mm-hash",
                ],
                [],
            ],
        )

    def test_explicit_namespace_bypasses_model_identity(self):
        self.assertEqual(
            json.loads(
                ec.build_ec_hash_meta(SimpleNamespace(), {"cache_namespace": "shared"})
            ),
            ["ucm:ec:v2", "shared", []],
        )

    def hash_connector(
        self, config=None, encoder_config=None, role=ec.ECConnectorRole.SCHEDULER
    ):
        config = copy.deepcopy(self.vllm_config if config is None else config)
        config.ec_transfer_config.is_ec_producer = True
        config.ec_transfer_config.is_ec_consumer = True
        ec_config = copy.deepcopy(self.config)
        ec_config["ucm_connector_name"] = "UcmPipelineStore"
        ec_config["ucm_connector_config"]["store_pipeline"] = "Cache|Posix"
        if encoder_config is not None:
            ec_config["encoder_cache_config"].update(encoder_config)
        with (
            patch.object(Config, "load_ec_config", return_value=ec_config),
            patch.object(ec_store, "create_ucm_ec_store", return_value=Mock()),
            patch.object(ec_store, "get_current_device_id", return_value=0),
            patch.object(
                ec_store,
                "get_ucm_worker_torch_device",
                return_value=torch.device("cpu"),
            ),
            patch.object(ec_store, "create_device", return_value=Mock()),
            patch.object(ec, "_is_ec_save_rank", return_value=True),
        ):
            return ec.UCMECConnector(config, role)

    def chunk_keys(self, connector, identifier="image", num_embeds=7, width=5120):
        return connector._store.make_load_spec(
            identifier, num_embeds, width
        ).chunk_ids

    def test_chunk_keys_isolate_layout_even_with_explicit_namespace(self):
        for namespace in ({}, {"cache_namespace": "shared"}):
            base = self.hash_connector(encoder_config=namespace)
            for change in ("width", "dtype", "chunk_bytes"):
                with self.subTest(namespace=namespace, change=change):
                    config = copy.deepcopy(self.vllm_config)
                    overrides = dict(namespace)
                    other_width = 5120
                    if change == "width":
                        other_width = 4096
                    elif change == "dtype":
                        # Same element size, different interpretation.
                        config.model_config.dtype = torch.float16
                    else:
                        overrides["chunk_bytes_kb"] = 64
                    other = self.hash_connector(config, overrides)
                    self.assertEqual(
                        base._store._hasher.meta_bytes,
                        other._store._hasher.meta_bytes,
                    )
                    self.assertNotEqual(
                        self.chunk_keys(base, width=5120),
                        self.chunk_keys(other, width=other_width),
                    )

    def test_chunk_keys_ignore_kv_deployment_metadata(self):
        base = self.chunk_keys(self.hash_connector())
        for change in ("tp", "rank", "dp", "speculative", "sparse"):
            with self.subTest(change=change):
                config = copy.deepcopy(self.vllm_config)
                if change == "tp":
                    config.parallel_config.tensor_parallel_size = 2
                elif change == "rank":
                    config.parallel_config.rank = 1
                elif change == "dp":
                    config.parallel_config.data_parallel_rank = 1
                elif change == "speculative":
                    config.speculative_config = SimpleNamespace(
                        method="mtp", num_speculative_tokens=3
                    )
                else:
                    config.additional_config = {
                        "enable_sparse_sfa_c8": True,
                        "enable_sparse_li_c8": True,
                    }
                self.assertEqual(base, self.chunk_keys(self.hash_connector(config)))

    def test_chunk_keys_isolate_deepstack_layers_including_equal_width(self):
        for namespace in ({}, {"cache_namespace": "shared"}):
            keys = []
            for indexes in ([], [8, 16], [7, 15], [16, 8]):
                config = copy.deepcopy(self.vllm_config)
                config.model_config.hf_config = SimpleNamespace(
                    vision_config=SimpleNamespace(
                        out_hidden_size=1024, deepstack_visual_indexes=indexes
                    )
                )
                connector = self.hash_connector(config, namespace)
                keys.append(self.chunk_keys(connector, width=3072))
            self.assertEqual(len(set(keys)), 4)

    def test_chunk_keys_preserve_identity_rows_and_index_isolation(self):
        connector = self.hash_connector()
        keys = self.chunk_keys(connector)
        self.assertEqual(keys, self.chunk_keys(self.hash_connector()))
        self.assertEqual(len(set(keys)), 3)
        self.assertNotEqual(keys, self.chunk_keys(connector, identifier="other"))
        self.assertNotEqual(keys, self.chunk_keys(connector, num_embeds=8))
        for field in ("model", "revision"):
            config = copy.deepcopy(self.vllm_config)
            setattr(config.model_config, field, "other")
            self.assertNotEqual(keys, self.chunk_keys(self.hash_connector(config)))
        self.assertNotEqual(
            self.chunk_keys(
                self.hash_connector(encoder_config={"cache_namespace": "a"})
            ),
            self.chunk_keys(
                self.hash_connector(encoder_config={"cache_namespace": "b"})
            ),
        )

    def test_real_multimodal_config_generates_identical_chunk_keys_for_e_and_pd(
        self,
    ):
        from vllm.config.multimodal import MultiModalConfig

        e_config = copy.deepcopy(self.vllm_config)
        e_config.model_config.multimodal_config = MultiModalConfig(
            mm_encoder_only=True,
            mm_shm_cache_buffer_name="e_shm_buf",
        )
        pd_config = copy.deepcopy(self.vllm_config)
        pd_config.model_config.multimodal_config = MultiModalConfig(
            mm_encoder_only=False,
            allow_missing_mm_embeddings=True,
            mm_shm_cache_buffer_name="pd_shm_buf",
        )
        e_keys = self.chunk_keys(self.hash_connector(e_config))
        pd_keys = self.chunk_keys(self.hash_connector(pd_config))
        self.assertEqual(e_keys, pd_keys)

    def test_scheduler_keys_match_saved_chunks_and_load_round_trip(self):
        scheduler = self.hash_connector(role=ec.ECConnectorRole.SCHEDULER)
        scheduler.ensure_cache_available(FakeRequest("request", ("image", 7)), 0)
        entry = scheduler._scheduler._active_items["image"]
        self.assertEqual(entry.spec.tensor_info.width, 5120)
        worker = self.hash_connector(role=ec.ECConnectorRole.WORKER)
        worker._store._transfer_device.get_event_handle.return_value = 11
        stored = {}

        def dump(block_ids, shard_indices, addresses, **kwargs):
            for block_id, (address,) in zip(block_ids, addresses):
                stored[block_id] = cpu_chunk(address, worker.layout).clone()
            return Mock()

        worker._store._store.dump_data.side_effect = dump
        tensor = torch.arange(7 * 5120, dtype=torch.float32).reshape(7, 5120).to(
            worker.layout.dtype
        )
        worker.save_caches({"image": tensor}, "image")
        worker.get_finished(set())
        ids, _, _ = worker._store._store.dump_data.call_args.args
        self.assertEqual(ids, list(entry.spec.chunk_ids))

        def load(block_ids, shard_indices, destinations, prerequisite_handle=0):
            self.assertEqual(prerequisite_handle, 11)
            self.assertEqual(block_ids, ids)
            for block_id, (address,) in zip(block_ids, destinations):
                cpu_chunk(address, worker.layout).copy_(stored[block_id])
            return Mock()

        worker._store._store.load_data.side_effect = load
        worker.bind_connector_metadata(
            ec.UCMECConnectorMetadata(loads={"image": entry.spec})
        )
        cache = {}
        worker.start_load_caches(cache)
        torch.testing.assert_close(cache["image"], tensor)
        self.assertEqual(cache["image"].untyped_storage().nbytes(), 7 * 5120 * 2)

    def test_store_overrides_do_not_mutate_yaml_and_split_backends(self):
        self.config["ucm_connector_config"].update(
            share_buffer_enable=False,
            local_rank_size=99,
        )
        original = copy.deepcopy(self.config)
        config = self.create_store(ec.ECConnectorRole.WORKER)
        self.assertEqual(self.config, original)
        self.assertEqual(config["storage_backends"], ["/first", "/second"])
        self.assertTrue(config["share_buffer_enable"])
        self.assertEqual(config["local_rank_size"], 4)
        self.assertEqual(config["tensor_size_list"], [32768])
        self.assertEqual(config["shard_size"], 32768)
        self.assertEqual(config["block_size"], 32768)
        self.assertNotIn("gpu_kv_buffer_addrs", config)
        self.assertNotIn("gpu_kv_buffer_sizes", config)

    def test_cache_domain_capacity_default_and_explicit_budget(self):
        config = self.create_store()
        self.assertEqual(config["cache_buffer_capacity_gb"], 160)

        self.config["ucm_connector_config"]["cache_buffer_capacity_gb"] = 32
        config = self.create_store()
        self.assertEqual(config["cache_buffer_capacity_gb"], 32)

    def test_gdr_is_disabled_and_warns_only_when_configured(self):
        with patch.object(ec_store.logger, "warning") as warning:
            self.assertFalse(self.create_store()["use_gdr"])
            warning.assert_not_called()
        for value in (True, False):
            self.config["ucm_connector_config"]["use_gdr"] = value
            with (
                self.subTest(value=value),
                patch.object(ec_store.logger, "warning") as warning,
            ):
                self.assertFalse(self.create_store()["use_gdr"])
                warning.assert_called_once()

    def test_gc_owner_overrides_user_flag_and_passes_capacity_to_store(self):
        for role in ec.ECConnectorRole:
            for dp_rank in (0, 1):
                for capacity in (0, 10240):
                    with self.subTest(role=role, dp_rank=dp_rank, capacity=capacity):
                        self.vllm_config.parallel_config.data_parallel_rank = dp_rank
                        owner = role == ec.ECConnectorRole.SCHEDULER and dp_rank == 0
                        self.config["ucm_connector_config"].update(
                            posix_gc_enable=not owner,
                            posix_capacity_gb=capacity,
                        )
                        config = self.create_store(role)
                        self.assertEqual(config["posix_gc_enable"], owner)
                        self.assertEqual(config["posix_capacity_gb"], capacity)
                        if owner:
                            self.assertEqual(config["block_size"], 32768)
                        elif role == ec.ECConnectorRole.SCHEDULER:
                            self.assertNotIn("block_size", config)
                        else:
                            self.assertEqual(config["block_size"], 32768)

    def test_yuanrong_posix_gc_uses_persisted_object_size(self):
        self.config["ucm_connector_config"]["store_pipeline"] = "YuanRong|Posix"
        with patch.object(ec_common.logger, "warning"):
            unaligned_layout = self.layout({"chunk_bytes_kb": 30})
        config = self.create_store(
            ec.ECConnectorRole.SCHEDULER, layout=unaligned_layout
        )
        self.assertEqual(config["block_size"], 30 * 1024)

    def test_store_namespace_handshake_generates_isolated_unique_id(self):
        def build_store(role):
            with (
                patch.object(
                    ec_store.UcmConnectorFactoryV1, "create_connector"
                ) as factory,
                patch.object(
                    ec_store,
                    "create_device",
                    return_value=SimpleNamespace(get_numa_node=lambda _: 0),
                ),
                patch.object(
                    ec_store,
                    "_scheduler_read_unique_id",
                    return_value="uid-scheduler",
                ) as scheduler_uid,
                patch.object(
                    ec_store,
                    "_worker_generate_unique_id",
                    return_value="uid-worker",
                ) as worker_uid,
            ):
                config = ec.create_ucm_ec_store(
                    vllm_config=self.vllm_config,
                    role=role,
                    layout=self.layout(),
                    ec_config=self.config,
                    device_id=-1 if role == ec.ECConnectorRole.SCHEDULER else 0,
                )
                self.assertIs(config, factory.return_value)
                _, config = factory.call_args.args
            return config, scheduler_uid, worker_uid

        for role in ec.ECConnectorRole:
            with self.subTest(role=role):
                config, scheduler_uid, worker_uid = build_store(role)
                if role == ec.ECConnectorRole.SCHEDULER:
                    self.assertEqual(config["unique_id"], "uid-scheduler.ec.dp0")
                    scheduler_uid.assert_called_once_with(prefix="ucm_ec")
                    worker_uid.assert_not_called()
                else:
                    self.assertEqual(config["unique_id"], "uid-worker.ec.dp0")
                    worker_uid.assert_called_once_with(prefix="ucm_ec")
                    scheduler_uid.assert_not_called()


class FakeRequest:
    def __init__(self, request_id, *features):
        self.request_id = request_id
        self.mm_features = []
        self.append(*features)

    def append(self, *features):
        offset = sum(feature.mm_position.length for feature in self.mm_features)
        for item in features:
            if len(item) == 3:
                identifier, rows, modality = item
            else:
                identifier, rows = item
                modality = "image"
            self.mm_features.append(
                SimpleNamespace(
                    identifier=identifier,
                    rows=rows,
                    data=None,
                    modality=modality,
                    mm_position=PlaceholderRange(offset=offset, length=rows),
                )
            )
            offset += rows

    def get_num_encoder_embeds(self, index):
        return self.mm_features[index].rows


def _make_load_spec(
    num_embeds: int,
    width: int,
    chunk_ids: tuple[bytes, ...],
    *,
    chunk_bytes: int = 24,
    dtype: torch.dtype = torch.float32,
) -> ec.ECLoadSpec:
    payload_bytes = num_embeds * width * int(dtype.itemsize)
    num_full_chunks, tail_bytes = divmod(payload_bytes, chunk_bytes)
    num_chunks = num_full_chunks + (1 if tail_bytes else 0)
    return ec.ECLoadSpec(
        tensor_info=ec.ECTensorInfo(
            num_embeds=num_embeds,
            width=width,
            payload_bytes=payload_bytes,
            num_chunks=num_chunks,
            num_full_chunks=num_full_chunks,
            tail_bytes=tail_bytes,
        ),
        chunk_ids=chunk_ids,
    )


_UNSET: Any = object()


def _make_test_config(
    *,
    layout: ec.EncoderCacheLayout | None = None,
    enable_epd: bool = False,
    epd_timeout_ms: int = 1000,
    enable_event_sync: bool = True,
    configured_hidden_dim: Any = _UNSET,
    configured_hidden_dims: dict[str, int] | None = None,
    pruning_spec: tuple[str, float] | None = None,
) -> ec.UCMECConfig:
    resolved_layout = layout or ec.EncoderCacheLayout(
        dtype=torch.float32, chunk_bytes=24
    )
    if configured_hidden_dim is _UNSET:
        hidden_dim = 2 if layout is None else None
    else:
        hidden_dim = configured_hidden_dim
    return ec.UCMECConfig(
        store_connector_name="UcmPipelineStore",
        store_connector_config={"store_pipeline": "Cache|Posix"},
        layout=resolved_layout,
        hash_meta="test",
        enable_epd_disaggregate=enable_epd,
        epd_timeout_ms=epd_timeout_ms,
        enable_event_sync=enable_event_sync,
        configured_hidden_dim=hidden_dim,
        configured_hidden_dims=dict(configured_hidden_dims or {}),
        pruning_spec=pruning_spec,
    )


def _make_worker_connector(
    *,
    config: ec.UCMECConfig | None = None,
    store: Any = None,
    transfer_device: Any = None,
    is_producer: bool = False,
    is_consumer: bool = True,
    is_save_rank: bool = True,
) -> ec.UCMECConnector:
    cfg = config or _make_test_config()
    vllm_config = SimpleNamespace(
        ec_transfer_config=SimpleNamespace(
            is_ec_producer=is_producer,
            is_ec_consumer=is_consumer,
        )
    )
    recorder = ec.ECMetricsRecorder(rank="0", enabled=True)
    adapter = ec.UCMStoreV1Adapter(
        cfg,
        vllm_config,
        ec.ECConnectorRole.WORKER,
        store=store if store is not None else Mock(spec=UcmKVStoreBaseV1),
        device=torch.device("cpu"),
        transfer_device=transfer_device if transfer_device is not None else Mock(),
        metrics=recorder,
    )
    connector = ec.UCMECConnector.__new__(ec.UCMECConnector)
    ec.ECConnectorBase.__init__(connector, vllm_config, ec.ECConnectorRole.WORKER)
    connector.config = cfg
    connector.layout = cfg.layout
    connector._worker_rank = "0"
    connector._metrics = recorder
    connector._vllm_metrics_enabled = True
    connector._include_store_metrics = False
    connector._store_metric_definitions = []
    connector._metrics_dispatcher = None
    connector._stats_logger = None
    connector._store = adapter
    connector._scheduler = None
    connector._worker = ec_worker.ECWorker(
        cfg,
        adapter,
        is_producer=is_producer,
        is_consumer=is_consumer,
        is_save_rank=is_save_rank,
        metrics=recorder,
    )
    return connector


def _make_scheduler_connector(
    *,
    config: ec.UCMECConfig | None = None,
    vllm_config: Any = None,
    store: Any = None,
    resolver: Any = None,
    is_producer: bool = False,
    is_consumer: bool = True,
) -> ec.UCMECConnector:
    cfg = config or _make_test_config()
    if vllm_config is None:
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(),
            ec_transfer_config=SimpleNamespace(
                is_ec_producer=is_producer,
                is_ec_consumer=is_consumer,
            ),
        )
    recorder = ec.ECMetricsRecorder(rank="scheduler", enabled=True)
    adapter = ec.UCMStoreV1Adapter(
        cfg,
        vllm_config,
        ec.ECConnectorRole.SCHEDULER,
        store=store if store is not None else Mock(),
        metrics=recorder,
    )
    connector = ec.UCMECConnector.__new__(ec.UCMECConnector)
    ec.ECConnectorBase.__init__(connector, vllm_config, ec.ECConnectorRole.SCHEDULER)
    connector.config = cfg
    connector.layout = cfg.layout
    connector._worker_rank = "scheduler"
    connector._metrics = recorder
    connector._vllm_metrics_enabled = True
    connector._include_store_metrics = False
    connector._store_metric_definitions = []
    connector._metrics_dispatcher = None
    connector._stats_logger = None
    connector._store = adapter
    connector._worker = None
    connector._scheduler = ec_scheduler.ECScheduler(
        cfg,
        vllm_config,
        adapter,
        is_producer=is_producer,
        is_consumer=is_consumer,
        resolver=resolver,
        metrics=recorder,
    )
    return connector


class ECConnectorLoadTest(unittest.TestCase):
    def _build_connector(
        self, *, enable_epd: bool = False, enable_event_sync: bool = True
    ) -> None:
        self.transfer_device = Mock()
        self.recorded_events = []
        self.load_events = {}
        self.transfer_device.get_event_handle.side_effect = self.record_event
        self.expected_event = 0
        self.mock_store = Mock()
        self.mock_store.load_data.side_effect = self.load
        self.mock_store.wait.side_effect = self.wait
        self.connector = _make_worker_connector(
            config=_make_test_config(
                enable_epd=enable_epd,
                enable_event_sync=enable_event_sync,
            ),
            store=self.mock_store,
            transfer_device=self.transfer_device,
            is_producer=False,
            is_consumer=True,
        )
        self.connector.bind_connector_metadata(
            ec.UCMECConnectorMetadata(
                loads={
                    "A": _make_load_spec(4, 2, (b"A0", b"A1")),
                    "B": _make_load_spec(3, 2, (b"B0",)),
                    "C": _make_load_spec(2, 2, (b"C0",)),
                }
            )
        )

    def setUp(self):
        self.cache = {}
        self.events = []
        self.destinations = {}
        self.submit_failure = None
        self.wait_failures = set()
        self.failure = RuntimeError("injected Store failure")
        self._build_connector()

    def record_event(self):
        handle = 71 + len(self.recorded_events)
        self.recorded_events.append(handle)
        self.expected_event = handle
        return handle

    def load(self, chunk_ids, shard_indices, destinations, prerequisite_handle=0):
        self.assertEqual(prerequisite_handle, self.expected_event)
        identifier = chr(chunk_ids[0][0])
        self.load_events[identifier] = prerequisite_handle
        self.events.append(("load", identifier))
        self.assertEqual(shard_indices, [0] * len(chunk_ids))
        self.assertEqual(destinations.dtype, np.dtype(np.uint64))
        self.assertEqual(destinations.shape, (len(chunk_ids), 1))
        self.assertTrue(destinations.flags.c_contiguous)
        if identifier == self.submit_failure:
            raise self.failure
        self.destinations[identifier] = destinations
        return identifier

    def wait(self, identifier):
        self.events.append(("wait", identifier))
        # A destination must not be exposed before its transfer completes.
        self.assertNotIn(identifier, self.cache)
        handle = self.load_events[identifier]
        if handle:
            self.assertNotIn(
                unittest.mock.call(handle),
                self.transfer_device.destroy_event_handle.call_args_list,
            )
        if identifier in self.wait_failures:
            raise self.failure
        for index, (address,) in enumerate(self.destinations[identifier]):
            cpu_chunk(address, self.connector.layout).view(
                self.connector.layout.dtype
            ).fill_(ord(identifier) + index)

    def test_submits_batch_before_waiting_and_publishes_unpadded_tensors(self):
        self._build_connector(enable_epd=True)
        resident = torch.ones(1, 2)
        self.cache["B"] = resident
        self.connector.start_load_caches(self.cache)

        self.assertEqual(
            self.events, [("load", "A"), ("load", "C"), ("wait", "A"), ("wait", "C")]
        )
        self.assertIs(self.cache["B"], resident)
        torch.testing.assert_close(
            self.cache["A"], torch.tensor([[65.0, 65.0]] * 3 + [[66.0, 66.0]])
        )
        torch.testing.assert_close(self.cache["C"], torch.full((2, 2), 67.0))
        # Exact destination allocation with zero permanent HBM padding.
        self.assertEqual(self.cache["A"].untyped_storage().nbytes(), 4 * 2 * 4)
        self.assertEqual(self.cache["C"].untyped_storage().nbytes(), 2 * 2 * 4)
        self.assertIsNone(self.connector.build_connector_worker_meta())

    def test_submission_errors_drain_earlier_tasks_and_preserve_original_error(self):
        for failure_kind in ("submit", "metadata", "allocation", "submit_and_wait"):
            with self.subTest(failure_kind=failure_kind):
                self.setUp()
                expected_type = ec.UCMEncoderCacheError
                if failure_kind == "metadata":
                    self.connector._connector_metadata.loads["B"] = (
                        _make_load_spec(4, 2, (b"B0",))
                    )
                    expected_type = ec.EncoderCacheLayoutError
                elif failure_kind == "allocation":
                    expected_type = MemoryError
                else:
                    self.submit_failure = "B"
                if failure_kind == "submit_and_wait":
                    self.wait_failures.add("A")

                allocate = torch.empty

                def allocate_or_fail(shape, **kwargs):
                    if failure_kind == "allocation" and shape == (3, 2):
                        raise MemoryError("injected allocation failure")
                    return allocate(shape, **kwargs)

                with patch.object(ec_store.torch, "empty", side_effect=allocate_or_fail):
                    with self.assertRaises(expected_type) as caught:
                        self.connector.start_load_caches(self.cache)

                waits = [
                    identifier for event, identifier in self.events if event == "wait"
                ]
                self.assertEqual(waits, ["A"])
                self.assertNotIn("B", self.cache)
                self.assertNotIn("C", self.cache)
                self.assertEqual("A" in self.cache, not self.wait_failures)
                expected_destroyed = (
                    [72, 71] if failure_kind in {"submit", "submit_and_wait"} else [71]
                )
                self.assertEqual(
                    self.transfer_device.destroy_event_handle.call_args_list,
                    [unittest.mock.call(handle) for handle in expected_destroyed],
                )
                if expected_type is ec.UCMEncoderCacheError:
                    self.assertEqual(caught.exception.identifier, "B")
                    self.assertIs(caught.exception.__cause__, self.failure)
                    worker_meta = self.connector.build_connector_worker_meta()
                    self.assertIsNotNone(worker_meta)
                    expected_failed = (
                        {"A", "B"} if failure_kind == "submit_and_wait" else {"B"}
                    )
                    self.assertEqual(worker_meta.failed_load_ids, expected_failed)

    def test_wait_errors_drain_all_tasks_and_only_publish_successful_items(self):
        self.wait_failures = {"A", "B"}
        with self.assertRaises(ec.UCMEncoderCacheError) as caught:
            self.connector.start_load_caches(self.cache)
        self.assertEqual(
            self.events,
            [("load", key) for key in "ABC"] + [("wait", key) for key in "ABC"],
        )
        self.assertEqual(caught.exception.identifier, "A")
        self.assertIs(caught.exception.__cause__, self.failure)
        self.assertEqual(set(self.cache), {"C"})
        torch.testing.assert_close(self.cache["C"], torch.full((2, 2), 67.0))
        self.assertEqual(
            self.transfer_device.destroy_event_handle.call_args_list,
            [unittest.mock.call(handle) for handle in (71, 72, 73)],
        )
        worker_meta = self.connector.build_connector_worker_meta()
        self.assertIsNotNone(worker_meta)
        self.assertEqual(worker_meta.failed_load_ids, {"A", "B"})
        self.assertIsNone(self.connector.build_connector_worker_meta())

    def test_each_allocation_records_and_submits_its_own_event(self):
        timeline = []
        allocate = torch.empty

        def allocate_and_record(*args, **kwargs):
            timeline.append("allocate")
            return allocate(*args, **kwargs)

        def record():
            timeline.append("record")
            return self.record_event()

        def submit(*args, **kwargs):
            timeline.append("submit")
            return self.load(*args, **kwargs)

        def wait(task):
            timeline.append("wait")
            return self.wait(task)

        self.transfer_device.get_event_handle.side_effect = record
        self.transfer_device.destroy_event_handle.side_effect = (
            lambda handle: timeline.append("destroy")
        )
        self.mock_store.load_data.side_effect = submit
        self.mock_store.wait.side_effect = wait
        with patch.object(ec_store.torch, "empty", side_effect=allocate_and_record):
            self.connector.start_load_caches(self.cache)
        # A and C allocate destination + temporary uint8 tail; B is exact-multiple.
        self.assertEqual(
            timeline,
            ["allocate", "allocate", "record", "submit"]
            + ["allocate", "record", "submit"]
            + ["allocate", "allocate", "record", "submit"]
            + ["wait", "destroy"] * 3,
        )
        self.transfer_device.synchronize.assert_not_called()

    def test_event_record_error_drains_prior_submissions(self):
        def record_or_fail():
            if self.recorded_events:
                raise self.failure
            return self.record_event()

        self.transfer_device.get_event_handle.side_effect = record_or_fail
        with self.assertRaises(RuntimeError) as caught:
            self.connector.start_load_caches(self.cache)
        self.assertIs(caught.exception, self.failure)
        self.assertEqual(self.events, [("load", "A"), ("wait", "A")])
        self.transfer_device.destroy_event_handle.assert_called_once_with(71)

    def test_event_failure_or_disabled_mode_synchronizes_before_submission(self):
        for disabled in (False, True):
            with self.subTest(disabled=disabled):
                self.setUp()
                self._build_connector(enable_event_sync=not disabled)
                self.expected_event = 0
                self.transfer_device.get_event_handle.side_effect = None
                self.transfer_device.get_event_handle.return_value = 0
                submit = self.load

                def load_after_sync(*args, **kwargs):
                    self.assertEqual(
                        self.transfer_device.synchronize.call_count,
                        len(self.destinations) + 1,
                    )
                    return submit(*args, **kwargs)

                self.mock_store.load_data.side_effect = load_after_sync
                self.connector.start_load_caches(self.cache)
                self.transfer_device.destroy_event_handle.assert_not_called()
                if disabled:
                    self.transfer_device.get_event_handle.assert_not_called()

    def test_resident_items_do_not_create_or_synchronize_event(self):
        self.cache.update({key: torch.ones(1, 2) for key in "ABC"})
        self.connector.start_load_caches(self.cache)
        self.mock_store.load_data.assert_not_called()
        self.transfer_device.get_event_handle.assert_not_called()
        self.transfer_device.synchronize.assert_not_called()
        self.transfer_device.destroy_event_handle.assert_not_called()

    def test_load_debug_logs_item_and_step_summaries(self):
        self.cache["B"] = torch.ones(1, 2)
        with self.assertLogs(ec_store.logger, level="DEBUG") as captured:
            self.connector.start_load_caches(self.cache)

        messages = [record.getMessage() for record in captured.records]
        self.assertTrue(
            any(
                "EC load item A: shape=[4, 2], chunks=2, bytes=48" in message
                for message in messages
            )
        )
        self.assertTrue(
            any(
                "EC load item C: shape=[2, 2], chunks=1, bytes=24" in message
                for message in messages
            )
        )
        self.assertTrue(
            any(
                "EC loads: submitted=2, loaded=2, failed=0, skipped=1, "
                "chunks=3, bytes=72" in message
                for message in messages
            )
        )

    def test_load_wait_failure_is_counted_in_step_summary(self):
        self.cache["B"] = torch.ones(1, 2)
        self.wait_failures.add("A")
        with (
            self.assertLogs(ec_store.logger, level="DEBUG") as captured,
            self.assertRaises(ec.UCMEncoderCacheError),
        ):
            self.connector.start_load_caches(self.cache)

        messages = [record.getMessage() for record in captured.records]
        self.assertTrue(
            any(
                "EC loads: submitted=2, loaded=1, failed=1, skipped=1, "
                "chunks=1, bytes=24" in message
                for message in messages
            )
        )


class ECConnectorSaveTest(unittest.TestCase):
    def _build_connector(
        self,
        *,
        enable_epd: bool = False,
        is_producer: bool = True,
        is_save_rank: bool = True,
    ) -> None:
        self.transfer_device = Mock()
        self.transfer_device.get_event_handle.side_effect = [11, 12, 13]
        self.mock_store = Mock(spec=UcmKVStoreBaseV1)
        self.mock_store.dump_data.side_effect = self.dump
        self.mock_store.wait.side_effect = self.wait
        self.connector = _make_worker_connector(
            config=_make_test_config(enable_epd=enable_epd),
            store=self.mock_store,
            transfer_device=self.transfer_device,
            is_producer=is_producer,
            is_consumer=False,
            is_save_rank=is_save_rank,
        )
        self.connector.bind_connector_metadata(ec.UCMECConnectorMetadata())

    def setUp(self):
        self.calls = []
        self.transfers = []
        self.completed = []
        self.wait_failures = set()
        self._build_connector()

    def dump(self, ids, shards, addresses, prerequisite_handle=0):
        self.assertEqual(addresses.dtype, np.dtype(np.uint64))
        self.assertEqual(addresses.shape, (len(ids), 1))
        self.assertTrue(addresses.flags.c_contiguous)
        self.assertEqual(shards, [0] * len(ids))
        task = len(self.transfers)
        self.calls.append(("dump", task))
        self.transfers.append((addresses.copy(), prerequisite_handle))
        return task

    def wait(self, task):
        self.calls.append(("wait", task))
        addresses, event = self.transfers[task]
        # Event and raw-pointer owners must survive through completion.
        self.assertNotIn(
            ((event,), {}),
            self.transfer_device.destroy_event_handle.call_args_list,
        )
        if task in self.wait_failures:
            raise RuntimeError("injected wait failure")
        self.completed.append(
            torch.cat(
                [
                    cpu_chunk(address, self.connector.layout).clone()
                    for (address,) in addresses
                ]
            )
            .view(self.connector.layout.dtype)
            .reshape(-1, 2)
        )

    def test_epd_cached_and_new_outputs_share_step_dedup(self):
        self._build_connector(enable_epd=True)
        metadata = ec.UCMECConnectorMetadata(save_identifiers=("A", "B", "A"))
        self.connector.bind_connector_metadata(metadata)
        cache = {"A": torch.ones(4, 2), "unrelated": torch.ones(3, 2)}
        self.connector.start_save_caches(cache)
        self.assertEqual(self.calls, [("dump", 0)])
        self.assertIs(self.connector._worker._pending_saves[0].pinned_tensors[0], cache["A"])

        cache["B"] = torch.full((3, 2), 2.0)
        self.connector.save_caches(cache, "B")
        self.connector.save_caches(cache, "A")
        self.assertEqual(self.calls, [("dump", 0), ("dump", 1)])
        self.assertEqual(self.connector._worker._step_saved_ids, {"A", "B"})
        self.connector.get_finished(set())
        self.assertFalse(self.connector._worker._step_saved_ids)
        torch.testing.assert_close(self.completed[0][:4], cache["A"])
        torch.testing.assert_close(self.completed[1], cache["B"])

        # A later request must submit the same cached tensor again.
        self.connector.bind_connector_metadata(
            ec.UCMECConnectorMetadata(save_identifiers=("A",))
        )
        self.connector.start_save_caches(cache)
        self.assertEqual(self.calls[-1], ("dump", 2))
        self.connector.get_finished(set())

    def test_non_epd_single_step_save_deduplicates_duplicate_mm_hash(self):
        self._build_connector(enable_epd=False)
        cache = {"A": torch.ones(4, 2)}
        self.connector.start_save_caches(cache)
        self.connector.save_caches(cache, "A")
        self.connector.save_caches(cache, "A")
        self.assertEqual(self.calls, [("dump", 0)])
        self.assertEqual(self.connector._worker._step_saved_ids, {"A"})
        self.connector.get_finished(set())
        self.assertFalse(self.connector._worker._step_saved_ids)
        self.assertIsNone(self.connector.build_connector_worker_meta())
        stats = self.connector.get_ec_connector_stats()
        self.assertIsNotNone(stats)
        self.assertEqual(
            stats.data["counters_by_rank"]["0"]["ec_save_dedup_skipped_total"],
            1.0,
        )
        # Next step can save the same item again.
        self.connector.save_caches(cache, "A")
        self.assertEqual(self.calls[-1], ("dump", 1))
        self.connector.get_finished(set())

    def test_epd_cached_save_submission_failure_can_retry(self):
        self._build_connector(enable_epd=True)
        self.connector.bind_connector_metadata(
            ec.UCMECConnectorMetadata(save_identifiers=("A",))
        )
        cache = {"A": torch.ones(4, 2)}
        self.mock_store.dump_data.side_effect = RuntimeError("submit failed")
        with patch.object(ec_store.logger, "error_limit") as logged:
            self.connector.start_save_caches(cache)
        logged.assert_called_once()
        self.assertNotIn("A", self.connector._worker._step_saved_ids)
        self.transfer_device.destroy_event_handle.assert_called_once_with(11)
        worker_meta = self.connector.build_connector_worker_meta()
        self.assertIsNotNone(worker_meta)
        self.assertEqual(worker_meta.failed_save_ids, {"A"})
        self.mock_store.dump_data.side_effect = self.dump
        self.connector.save_caches(cache, "A")
        self.assertEqual(self.connector._worker._step_saved_ids, {"A"})
        self.connector.get_finished(set())

    def test_cached_save_hook_respects_mode_role_rank_and_metadata(self):
        for epd, producer, writer in (
            (False, True, True),
            (True, False, True),
            (True, True, False),
        ):
            with self.subTest(epd=epd, producer=producer, writer=writer):
                self.setUp()
                self._build_connector(
                    enable_epd=epd, is_producer=producer, is_save_rank=writer
                )
                self.connector.bind_connector_metadata(
                    ec.UCMECConnectorMetadata(save_identifiers=("A",))
                )
                self.connector.start_save_caches({"A": torch.ones(3, 2)})
                self.assertFalse(self.calls)
        self.setUp()
        self._build_connector(enable_epd=True, is_producer=True, is_save_rank=True)
        self.connector.bind_connector_metadata(object())
        with self.assertRaisesRegex(TypeError, "UCMECConnectorMetadata"):
            self.connector.start_save_caches({})

    def test_submits_all_items_before_waiting_and_preserves_padding(self):
        inputs = [
            torch.arange(n * 2, dtype=torch.float32).reshape(n, 2) for n in (7, 6, 2)
        ]
        for index, tensor in enumerate(inputs):
            self.connector.save_caches({str(index): tensor}, str(index))
        self.assertEqual(self.calls, [("dump", i) for i in range(3)])
        self.transfer_device.destroy_event_handle.assert_not_called()
        # Full chunks point directly into each input; only a tail is allocated.
        for tensor, (addresses, _) in zip(inputs, self.transfers):
            for index in range(tensor.shape[0] // 3):
                self.assertEqual(
                    int(addresses[index, 0]), tensor.data_ptr() + index * 24
                )
        self.assertEqual(self.connector.get_finished(set()), (None, None))
        self.assertEqual(
            self.calls,
            [("dump", i) for i in range(3)] + [("wait", i) for i in range(3)],
        )
        for tensor, saved in zip(inputs, self.completed):
            torch.testing.assert_close(saved[: len(tensor)], tensor)
            self.assertEqual(torch.count_nonzero(saved[len(tensor) :]).item(), 0)
        self.assertFalse(self.connector._worker._pending_saves)
        self.assertEqual(self.transfer_device.destroy_event_handle.call_count, 3)
        self.connector.get_finished(set())
        self.assertEqual(self.mock_store.wait.call_count, 3)

    def test_owners_survive_cache_eviction_and_are_released_after_wait(self):
        tensor = torch.ones(4, 2)
        reference = weakref.ref(tensor)
        cache = {"image": tensor}
        self.connector.save_caches(cache, "image")
        tail_reference = weakref.ref(
            self.connector._worker._pending_saves[0].pinned_tensors[1]
        )
        cache.clear()
        del tensor
        self.assertIsNotNone(reference())
        self.assertIsNotNone(tail_reference())
        self.connector.get_finished(set())
        self.assertIsNone(reference())
        self.assertIsNone(tail_reference())
        torch.testing.assert_close(self.completed[0][:4], torch.ones(4, 2))

    def test_wait_failure_does_not_skip_later_tasks_or_event_cleanup(self):
        for identifier in ("A", "B"):
            self.connector.save_caches({identifier: torch.ones(3, 2)}, identifier)
        self.wait_failures.add(0)
        self.connector.get_finished(set())
        self.assertEqual(
            self.calls, [("dump", 0), ("dump", 1), ("wait", 0), ("wait", 1)]
        )
        self.assertEqual(self.transfer_device.destroy_event_handle.call_count, 2)
        self.assertFalse(self.connector._worker._pending_saves)
        worker_meta = self.connector.build_connector_worker_meta()
        self.assertIsNotNone(worker_meta)
        self.assertEqual(worker_meta.failed_save_ids, {"A"})

    def test_submission_failure_releases_its_event_and_keeps_earlier_task(self):
        self.connector.save_caches({"A": torch.ones(3, 2)}, "A")
        self.mock_store.dump_data.side_effect = RuntimeError("submission failed")
        self.connector.save_caches({"B": torch.ones(4, 2)}, "B")
        self.transfer_device.destroy_event_handle.assert_called_once_with(12)
        self.connector.get_finished(set())
        self.assertEqual(self.calls, [("dump", 0), ("wait", 0)])

    def test_clear_metadata_preserves_pending_saves_and_their_owners(self):
        tensor = torch.ones(4, 2)
        cache = {"A": tensor}
        self.connector.save_caches(cache, "A")
        tensor_reference = weakref.ref(tensor)
        tail_reference = weakref.ref(
            self.connector._worker._pending_saves[0].pinned_tensors[1]
        )
        cache.clear()
        del tensor

        self.connector.clear_connector_metadata()

        self.assertIsNone(self.connector._connector_metadata)
        self.assertEqual(self.calls, [("dump", 0)])
        self.assertEqual(len(self.connector._worker._pending_saves), 1)
        self.assertIsNotNone(tensor_reference())
        self.assertIsNotNone(tail_reference())
        self.transfer_device.destroy_event_handle.assert_not_called()
        self.connector.get_finished(set())
        self.assertEqual(self.calls, [("dump", 0), ("wait", 0)])
        self.assertIsNone(tensor_reference())
        self.assertIsNone(tail_reference())

    def test_shutdown_drains_before_clearing_state_and_closing_store(self):
        for wait_fails in (False, True):
            with self.subTest(wait_fails=wait_fails):
                self.setUp()
                self.connector.save_caches({"A": torch.ones(4, 2)}, "A")
                store = self.mock_store
                if wait_fails:
                    self.wait_failures.add(0)

                def wait(task):
                    self.assertIsNotNone(self.connector._connector_metadata)
                    self.wait(task)

                store.wait.side_effect = wait
                # close is optional on the Store interface.
                store.close = Mock(side_effect=lambda: self.calls.append(("close", 0)))
                self.connector.shutdown()
                self.assertEqual(self.calls, [("dump", 0), ("wait", 0), ("close", 0)])
                self.assertIsNone(self.connector._connector_metadata)
                self.assertFalse(self.connector._worker._pending_saves)
                self.assertIsNone(self.connector._store._store)
                self.transfer_device.destroy_event_handle.assert_called_once_with(11)
                self.connector.shutdown()
                store.wait.assert_called_once_with(0)
                store.close.assert_called_once()

    def test_worker_reset_drains_saves_and_clears_step_state(self):
        self._build_connector(enable_epd=True)
        self.connector.save_caches({"A": torch.ones(3, 2)}, "A")
        self.assertEqual(self.connector._worker._step_saved_ids, {"A"})
        self.connector.reset()
        self.assertEqual(self.calls, [("dump", 0), ("wait", 0)])
        self.assertFalse(self.connector._worker._pending_saves)
        self.assertFalse(self.connector._worker._step_saved_ids)
        self.assertIsNone(self.connector.build_connector_worker_meta())

    def test_poll_saves_reaps_only_finished_handles(self):
        self.connector.save_caches({"A": torch.ones(3, 2)}, "A")
        self.connector.save_caches({"B": torch.ones(3, 2)}, "B")
        self.mock_store.check.side_effect = lambda task: task == 0
        handles = list(self.connector._worker._pending_saves)
        remaining, failed = self.connector._store.poll_saves(handles)
        self.assertEqual([h.identifier for h in remaining], ["B"])
        self.assertFalse(failed)
        self.transfer_device.destroy_event_handle.assert_called_once_with(11)
        self.connector._worker._pending_saves = remaining
        self.connector.get_finished(set())
        self.assertEqual(self.transfer_device.destroy_event_handle.call_count, 2)

    def test_event_is_recorded_after_padding_before_submission(self):
        def record():
            self.assertFalse(self.transfers)
            # Captured uint8 tail has already been filled on the compute stream.
            torch.testing.assert_close(
                tails[0][:8].view(torch.float32).reshape(1, 2), torch.ones(1, 2)
            )
            self.assertEqual(torch.count_nonzero(tails[0][8:]).item(), 0)
            return 11

        tails = []
        zeros = torch.zeros

        def allocate(*args, **kwargs):
            tail = zeros(*args, **kwargs)
            tails.append(tail)
            return tail

        self.transfer_device.get_event_handle.side_effect = record
        with patch.object(ec_store.torch, "zeros", side_effect=allocate):
            self.connector.save_caches({"A": torch.ones(4, 2)}, "A")
        self.assertEqual(self.transfers[0][1], 11)
        self.transfer_device.synchronize.assert_not_called()
        self.connector.get_finished(set())

    def test_save_records_event_without_waiting_with_or_without_tail(self):
        for num_rows in (3, 4):
            with self.subTest(num_rows=num_rows):
                self.setUp()
                device = self.transfer_device

                def record():
                    self.calls.append(("record", 11))
                    return 11

                device.get_event_handle.side_effect = record
                tensor = torch.ones(num_rows, 2)
                # Device owns platform operations; EC must not create or wait
                # on its own CUDA/NPU events or streams.
                with (
                    patch.object(ec_store.torch, "cuda") as cuda,
                    patch.object(ec_store.torch, "npu", create=True) as npu,
                ):
                    self.connector.save_caches({"A": tensor}, "A")
                self.assertEqual(self.calls, [("record", 11), ("dump", 0)])
                self.assertEqual(device.mock_calls, [call.get_event_handle()])
                self.assertEqual(cuda.mock_calls, [])
                self.assertEqual(npu.mock_calls, [])
                self.assertEqual(self.transfers[0][1], 11)
                self.mock_store.wait.assert_not_called()
                self.connector.get_finished(set())
                device.destroy_event_handle.assert_called_once_with(11)

    def test_dump_debug_logs_shape_and_padded_size(self):
        with self.assertLogs(ec_store.logger, level="DEBUG") as captured:
            self.connector.save_caches({"A": torch.ones(7, 2)}, "A")
        message = captured.records[0].getMessage()
        self.assertIn(
            "EC dump item A: shape=[7, 2], chunks=3, tail_bytes=8, bytes=72",
            message,
        )
        self.assertIn("submit_ms=", message)

        with self.assertLogs(ec_store.logger, level="DEBUG") as captured:
            self.connector.save_caches({"B": torch.ones(6, 2)}, "B")
        self.assertIn(
            "EC dump item B: shape=[6, 2], chunks=2, tail_bytes=0, bytes=48",
            captured.records[0].getMessage(),
        )

    def test_failed_event_skips_dump_and_preserves_prior_work(self):
        for failure in (0, RuntimeError("injected event failure")):
            with self.subTest(failure=failure):
                self.setUp()
                self.transfer_device.get_event_handle.side_effect = [11, failure]
                self.connector.save_caches({"A": torch.ones(3, 2)}, "A")
                with patch.object(ec_store.logger, "error_limit") as log_error:
                    self.connector.save_caches({"B": torch.ones(4, 2)}, "B")
                log_error.assert_called_once()
                self.assertEqual(self.calls, [("dump", 0)])
                self.assertEqual(len(self.connector._worker._pending_saves), 1)
                self.transfer_device.synchronize.assert_not_called()
                self.transfer_device.destroy_event_handle.assert_not_called()
                self.connector.get_finished(set())
                self.assertEqual(self.calls, [("dump", 0), ("wait", 0)])
                self.transfer_device.destroy_event_handle.assert_called_once_with(11)

    def test_producer_and_rank_gates_prevent_submission(self):
        for producer, rank in ((False, True), (True, False)):
            self._build_connector(is_producer=producer, is_save_rank=rank)
            self.connector.save_caches({}, "absent")
        self.assertFalse(self.calls)
        self.transfer_device.get_event_handle.assert_not_called()

    def test_invalid_layout_never_submits_and_prior_work_can_be_drained(self):
        self.connector.save_caches({"A": torch.ones(3, 2)}, "A")
        for bad in (
            torch.ones(3, 2, dtype=torch.float16),
            torch.ones(6),
            torch.empty(0, 2),
            torch.ones(2, 3).t(),
        ):
            with self.subTest(shape=tuple(bad.shape), dtype=bad.dtype):
                with self.assertRaises(ec.EncoderCacheLayoutError):
                    self.connector.save_caches({"B": bad}, "B")
        self.connector.get_finished(set())
        self.connector.clear_connector_metadata()
        self.assertEqual(self.calls, [("dump", 0), ("wait", 0)])

    def test_address_arithmetic_handles_unsigned_high_bit_and_storage_offset(self):
        addresses = self.connector._store._chunk_addresses(2**63 + 128, 3)
        self.assertEqual(
            addresses[:, 0].tolist(), [2**63 + 128 + i * 24 for i in range(3)]
        )
        tensor = torch.arange(16, dtype=torch.float32).reshape(8, 2)[2:]
        self.connector.save_caches({"A": tensor}, "A")
        self.connector.get_finished(set())
        torch.testing.assert_close(self.completed[0], tensor)

    def test_fixed_byte_round_trip_pruned_and_heterogeneous_widths_zero_hbm_padding(
        self,
    ):
        layout = ec.EncoderCacheLayout(dtype=torch.bfloat16, chunk_bytes=4096)
        cfg = _make_test_config(layout=layout, pruning_spec=("evs", 0.5))
        stored: dict[bytes, torch.Tensor] = {}
        next_event = [100]

        def get_event():
            next_event[0] += 1
            return next_event[0]

        transfer_device = Mock()
        transfer_device.get_event_handle.side_effect = get_event
        mock_store = Mock(spec=UcmKVStoreBaseV1)

        def dump_data(block_ids, shard_indices, addresses, prerequisite_handle=0):
            del shard_indices, prerequisite_handle
            for block_id, (address,) in zip(block_ids, addresses):
                stored[block_id] = cpu_chunk(address, layout).clone()
            return ("dump", tuple(block_ids))

        def load_data(block_ids, shard_indices, destinations, prerequisite_handle=0):
            del shard_indices, prerequisite_handle
            for block_id, (address,) in zip(block_ids, destinations):
                cpu_chunk(address, layout).copy_(stored[block_id])
            return ("load", tuple(block_ids))

        mock_store.dump_data.side_effect = dump_data
        mock_store.load_data.side_effect = load_data
        mock_store.wait.return_value = None

        worker = _make_worker_connector(
            config=cfg,
            store=mock_store,
            transfer_device=transfer_device,
            is_producer=True,
            is_consumer=True,
            is_save_rank=True,
        )

        # Cover: odd pruned widths (Qwen2.5-VL +4, Qwen3-VL +5), exact multiple
        # (tail_bytes=0), and sub-chunk small audio (0 full chunks + 1 tail).
        cases = {
            "vid_qwen25_evs": torch.randn(137, 3588, dtype=torch.bfloat16),
            "vid_qwen3_evs": torch.randn(211, 14341, dtype=torch.bfloat16),
            "img_exact_chunk": torch.randn(64, 32, dtype=torch.bfloat16),
            "audio_sub_chunk": torch.randn(5, 128, dtype=torch.bfloat16),
        }
        save_cache = dict(cases)
        for identifier in cases:
            worker.save_caches(save_cache, identifier)
        worker.get_finished(set())

        load_specs = {
            identifier: worker._store.make_load_spec(
                identifier, tensor.shape[0], tensor.shape[1]
            )
            for identifier, tensor in cases.items()
        }

        loaded_cache: dict[str, torch.Tensor] = {}
        worker.bind_connector_metadata(ec.UCMECConnectorMetadata(loads=load_specs))
        worker.start_load_caches(loaded_cache)

        for identifier, original in cases.items():
            loaded = loaded_cache[identifier]
            self.assertEqual(loaded.shape, original.shape)
            self.assertEqual(loaded.dtype, original.dtype)
            self.assertTrue(torch.equal(loaded, original))
            self.assertEqual(
                loaded.untyped_storage().nbytes(),
                original.numel() * original.element_size(),
            )


class _FakeResolver:
    def __init__(self, metadata_fields: set[str] | None = None):
        self._fields = (
            set(metadata_fields)
            if metadata_fields is not None
            else {"image_grid_thw"}
        )

    def fields_for(self, modality: str) -> set[str]:
        del modality
        return set(self._fields)

    def has_encoder_input(self, feature: Any) -> bool:
        data = feature.data
        if not data:
            return False
        metadata = self.fields_for(feature.modality)
        return any(
            value.data is not None
            for key, value in data.items()
            if key not in metadata
        )


class ECConnectorStateTest(unittest.TestCase):
    def _build_connector(
        self,
        *,
        enable_epd: bool = False,
        epd_timeout_ms: int = 1000,
        is_producer: bool = False,
        is_consumer: bool = True,
        resolver: Any = None,
        local_cache: dict[str, int] | None = None,
    ) -> None:
        self.mock_store = Mock()
        self.mock_store.lookup_on_prefix.side_effect = lambda ids: len(ids) - 1
        self.mock_store.lookup.side_effect = lambda ids: [True] * len(ids)
        self.resolver = resolver if resolver is not None else _FakeResolver()
        self.connector = _make_scheduler_connector(
            config=_make_test_config(
                enable_epd=enable_epd,
                epd_timeout_ms=epd_timeout_ms,
            ),
            store=self.mock_store,
            resolver=self.resolver,
            is_producer=is_producer,
            is_consumer=is_consumer,
        )
        self.hash_mock = Mock(
            side_effect=lambda value: hashlib.sha256(repr(value).encode()).digest()
        )
        self.connector._store._hasher = self.hash_mock
        self.local_cache = {} if local_cache is None else local_cache
        self.connector.bind_encoder_cache_query(
            lambda request, idx: self.local_cache.get(
                request.mm_features[idx].identifier
            )
        )

    def setUp(self):
        self._build_connector()

    @property
    def sched(self) -> ec_scheduler.ECScheduler:
        assert self.connector._scheduler is not None
        return self.connector._scheduler

    def ensure(self, request):
        self.assertTrue(self.connector.ensure_cache_available(request, 0))

    def select_load(self, request, index=0):
        identifier = request.mm_features[index].identifier
        self.assertTrue(self.connector.has_cache_item(identifier))
        self.connector.update_state_after_alloc(request, index)

    def metadata(self, *, freed_mm_hashes=(), encoder_inputs=None, **scheduled_tokens):
        return self.connector.build_connector_meta(
            SimpleNamespace(
                num_scheduled_tokens=scheduled_tokens,
                free_encoder_mm_hashes=list(freed_mm_hashes),
                scheduled_encoder_inputs=encoder_inputs or {},
            )
        )

    def test_streaming_append_registers_new_items_once_and_reuses_shared_state(self):
        first = FakeRequest("first", ("X", 4), ("X", 4))
        other = FakeRequest("other", ("Y", 7))
        self.ensure(first)
        self.ensure(other)
        shared = self.sched._active_items["Y"]
        hash_calls = self.hash_mock.call_count
        first.append(("X", 4), ("Y", 7), ("Y", 7), ("Z", 2))
        self.ensure(first)
        self.ensure(first)

        states = self.sched._active_items
        self.assertIs(states["Y"], shared)
        self.assertIs(
            self.sched._req_records["first"].item_specs["Y"], shared.spec
        )
        self.assertIs(
            self.sched._req_records["other"].item_specs["Y"], shared.spec
        )
        # Only Z is new to the connector, and its two rows fit in one chunk.
        self.assertEqual(self.hash_mock.call_count, hash_calls + 1)
        self.assertEqual(
            {key: entry.ref_count for key, entry in states.items()},
            {"X": 1, "Y": 2, "Z": 1},
        )
        self.select_load(first, 3)
        self.select_load(first, 5)
        self.assertEqual(set(self.metadata(first=1).loads), {"Y", "Z"})

        self.connector.request_finished(first)
        self.connector.request_finished(first)
        self.assertEqual(set(states), {"Y"})
        self.assertEqual(shared.ref_count, 1)
        self.connector.request_finished(other)
        self.assertFalse(states)
        self.assertFalse(self.sched._req_records)

    def test_on_new_request_preregisters_items_without_recomputing_hashes(self):
        request = FakeRequest("req", ("X", 4), ("Y", 2))
        self.connector.on_new_request(request)
        hash_calls = self.hash_mock.call_count
        self.ensure(request)
        self.assertEqual(self.hash_mock.call_count, hash_calls)
        self.assertTrue(self.connector.has_cache_item("X"))
        self.assertTrue(self.connector.has_cache_item("Y"))

    def test_unchanged_features_are_not_revalidated(self):
        request = FakeRequest("request", ("X", 4))
        self.ensure(request)
        request.get_num_encoder_embeds = Mock(side_effect=AssertionError("old feature"))
        self.ensure(request)
        request.get_num_encoder_embeds.assert_not_called()

    def test_empty_request_can_later_receive_media(self):
        request = FakeRequest("request")
        self.ensure(request)
        request.append(("X", 4))
        self.ensure(request)
        self.assertTrue(self.connector.has_cache_item("X"))

    def test_append_conflict_keeps_old_registration_and_commits_no_partial_batch(self):
        request = FakeRequest("request", ("X", 4))
        self.ensure(request)
        request.append(("Y", 5), ("X", 8))
        with self.assertLogs(ec_scheduler.logger, level="ERROR") as logs:
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
        self.assertTrue(any("within request" in line for line in logs.output))
        self.assertEqual(self.connector.take_unavailable_requests(), {"request"})
        self.assertEqual(self.connector.take_unavailable_requests(), set())
        self.assertEqual(set(self.sched._active_items), {"X"})
        self.assertEqual(
            self.sched._req_records["request"].processed_feature_count, 1
        )
        self.connector.request_finished(request)
        self.assertFalse(self.sched._active_items)

    def test_duplicate_in_new_batch_with_different_rows_is_rejected(self):
        request = FakeRequest("request", ("X", 4))
        self.ensure(request)
        request.append(("Y", 5), ("Y", 8))
        with self.assertLogs(ec_scheduler.logger, level="ERROR") as logs:
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
        self.assertTrue(any("within request" in line for line in logs.output))
        self.assertEqual(self.connector.take_unavailable_requests(), {"request"})
        self.assertEqual(set(self.sched._active_items), {"X"})
        self.connector.request_finished(request)
        self.assertFalse(self.sched._active_items)

    def test_cross_request_append_conflict_does_not_change_existing_refs(self):
        request = FakeRequest("request", ("X", 4))
        other = FakeRequest("other", ("Y", 5))
        self.ensure(request)
        self.ensure(other)
        request.append(("Z", 2), ("Y", 8))
        with self.assertLogs(ec_scheduler.logger, level="ERROR") as logs:
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
        self.assertTrue(
            any("across active requests" in line for line in logs.output)
        )
        self.assertEqual(self.connector.take_unavailable_requests(), {"request"})
        self.assertEqual(set(self.sched._active_items), {"X", "Y"})
        self.connector.request_finished(request)
        self.assertEqual(self.sched._active_items["Y"].ref_count, 1)
        # Healthy request still schedules normally after the conflicting request fails.
        self.ensure(other)
        self.select_load(other)
        self.assertEqual(set(self.metadata(other=5).loads), {"Y"})

    def test_on_new_request_row_conflict_fails_single_request_without_breaking_healthy(
        self,
    ):
        active = FakeRequest("active", ("A", 4))
        conflict = FakeRequest("conflict", ("A", 6))
        healthy = FakeRequest("healthy", ("B", 5))
        self.connector.on_new_request(active)
        with self.assertLogs(ec_scheduler.logger, level="ERROR") as logs:
            self.connector.on_new_request(conflict)
        self.assertTrue(
            any("across active requests" in line for line in logs.output)
        )
        # Conflict never escapes on_new_request and does not corrupt active refs.
        self.assertFalse(self.connector.ensure_cache_available(conflict, 0))
        self.assertEqual(
            self.connector.take_unavailable_requests(), {"conflict"}
        )
        self.assertEqual(self.connector.take_unavailable_requests(), set())
        self.assertEqual(set(self.sched._active_items), {"A"})
        self.assertEqual(self.sched._active_items["A"].ref_count, 1)
        self.connector.request_finished(conflict)

        # Both the original active request and a subsequent healthy request work.
        self.connector.on_new_request(healthy)
        self.ensure(active)
        self.ensure(healthy)
        self.select_load(active)
        self.select_load(healthy)
        self.assertEqual(
            set(self.metadata(active=4, healthy=5).loads), {"A", "B"}
        )

    def test_removed_features_are_rejected_without_losing_refs(self):
        request = FakeRequest("request", ("X", 4))
        self.ensure(request)
        request.mm_features.clear()
        with self.assertLogs(ec_scheduler.logger, level="ERROR") as logs:
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
        self.assertTrue(any("cannot be removed" in line for line in logs.output))
        self.assertEqual(self.connector.take_unavailable_requests(), {"request"})
        self.connector.request_finished(request)
        self.assertFalse(self.sched._active_items)

    def test_cancelled_request_loads_are_filtered_using_final_schedule(self):
        cancelled = FakeRequest("cancelled", ("X", 4))
        surviving = FakeRequest("surviving", ("Y", 5))
        self.ensure(cancelled)
        self.ensure(surviving)
        self.select_load(cancelled)
        self.select_load(surviving)
        metadata = self.metadata(surviving=2, cancelled=0)
        self.assertEqual(set(metadata.loads), {"Y"})
        self.assertFalse(self.sched._pending_loads)
        self.assertFalse(self.sched._step_verified_hits)
        # Step rollback must not end the preempted request's registration.
        self.ensure(cancelled)
        self.assertEqual(self.sched._active_items["X"].ref_count, 1)
        self.assertFalse(self.metadata(surviving=1).loads)
        self.assertEqual(set(metadata.loads), {"Y"})

    def test_local_sharing_survivor_keeps_load_without_its_own_alloc_callback(self):
        cancelled = FakeRequest("cancelled", ("X", 4))
        surviving = FakeRequest("surviving", ("X", 4))
        self.ensure(cancelled)
        self.ensure(surviving)
        self.select_load(cancelled)
        # The cache manager can let surviving reuse X without a connector callback.
        self.assertEqual(set(self.metadata(surviving=1).loads), {"X"})

    def test_evicted_load_is_filtered_despite_future_shared_identifier(self):
        manager = EncoderCacheManager(cache_size=8)
        preempted = FakeRequest("A", ("X", 4))
        surviving = FakeRequest("B", ("Y", 4), ("X", 4))
        other = FakeRequest("C", ("Z", 4))
        for request in (preempted, surviving, other):
            self.ensure(request)

        self.assertTrue(manager.can_allocate(preempted, 0, 8, 0))
        manager.allocate(preempted, 0)
        self.select_load(preempted)
        # B only uses Y in this step; its future X has no cache reference.
        self.assertTrue(manager.can_allocate(surviving, 0, 8, 0))
        manager.allocate(surviving, 0)
        manager.free(preempted)
        self.assertTrue(manager.can_allocate(other, 0, 8, 0))
        manager.allocate(other, 0)
        freed = manager.get_freed_mm_hashes()

        self.assertEqual(set(manager.cached), {"Y", "Z"})
        self.assertEqual(freed, ["X"])
        metadata = self.metadata(freed_mm_hashes=freed, B=4, C=4)
        self.assertNotIn("X", metadata.loads)
        self.assertFalse(self.sched._pending_loads)
        self.assertFalse(self.sched._step_verified_hits)

    def test_referenced_shared_load_survives_preemption(self):
        manager = EncoderCacheManager(cache_size=4)
        preempted = FakeRequest("A", ("X", 4))
        surviving = FakeRequest("B", ("X", 4))
        for request in (preempted, surviving):
            self.ensure(request)

        self.assertTrue(manager.can_allocate(preempted, 0, 4, 0))
        manager.allocate(preempted, 0)
        self.select_load(preempted)
        self.assertTrue(manager.check_and_update_cache(surviving, 0))
        manager.free(preempted)
        freed = manager.get_freed_mm_hashes()

        self.assertEqual(manager.cached["X"], {"B"})
        self.assertEqual(freed, [])
        # B shares X without its own connector allocation callback.
        metadata = self.metadata(freed_mm_hashes=freed, B=4)
        self.assertEqual(set(metadata.loads), {"X"})

    def test_same_step_reallocation_keeps_external_load(self):
        manager = EncoderCacheManager(cache_size=4)
        preempted = FakeRequest("A", ("X", 4))
        other = FakeRequest("C", ("Z", 4))
        surviving = FakeRequest("B", ("X", 4))
        for request in (preempted, other, surviving):
            self.ensure(request)

        self.assertTrue(manager.can_allocate(preempted, 0, 4, 0))
        manager.allocate(preempted, 0)
        self.select_load(preempted)
        manager.free(preempted)
        self.assertTrue(manager.can_allocate(other, 0, 4, 0))
        manager.allocate(other, 0)
        self.assertNotIn("X", manager.cached)
        manager.free(other)
        self.assertTrue(manager.can_allocate(surviving, 0, 4, 0))
        manager.allocate(surviving, 0)
        self.select_load(surviving)
        freed = manager.get_freed_mm_hashes()

        self.assertEqual(manager.cached, {"X": {"B"}})
        self.assertEqual(freed, ["Z"])
        metadata = self.metadata(freed_mm_hashes=freed, B=4)
        self.assertEqual(set(metadata.loads), {"X"})

    def test_no_scheduled_requests_produces_no_loads(self):
        request = FakeRequest("request", ("X", 4))
        self.ensure(request)
        self.select_load(request)
        self.assertFalse(self.metadata().loads)

    def test_hit_summary_logged_once_at_request_finish(self):
        request = FakeRequest("request", ("X", 4), ("Y", 5))
        self.ensure(request)
        self.select_load(request, 0)
        self.select_load(request, 1)
        # Steps never log; hits accumulate silently until the request ends.
        with self.assertNoLogs(ec_scheduler.logger, level="INFO"):
            metadata = self.metadata(request=1)
        self.assertEqual(set(metadata.loads), {"X", "Y"})

        with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
            self.connector.request_finished(request)
        self.assertEqual(len(captured.records), 1)
        message = captured.records[0].getMessage()
        self.assertIn("req=request", message)
        self.assertIn("total_items=2", message)
        self.assertIn("kv_prefix_hits=0", message)
        self.assertIn("hbm_hits=0", message)
        self.assertIn("ucm_hits=2", message)
        self.assertIn("computed=0", message)

        # Finishing again is a no-op and logs nothing.
        with self.assertNoLogs(ec_scheduler.logger, level="INFO"):
            self.connector.request_finished(request)

    def test_all_miss_request_gets_zero_hit_summary_at_finish(self):
        request = FakeRequest("request", ("X", 4))
        self.ensure(request)
        # No alloc callback ever verifies a hit, so steps stay silent...
        with self.assertNoLogs(ec_scheduler.logger, level="INFO"):
            self.metadata(request=1)
        # ...and the request's single summary line reports the zero.
        with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
            self.connector.request_finished(request)
        message = captured.records[0].getMessage()
        self.assertIn("req=request", message)
        self.assertIn("total_items=1", message)
        self.assertIn("ucm_hits=0", message)

    def test_lookup_boundary_returns_drive_the_full_hit_predicate(self):
        request = FakeRequest("request", ("X", 4))
        self.ensure(request)
        chunks = len(self.sched._active_items["X"].spec.chunk_ids)
        self.assertGreaterEqual(chunks, 2)
        for last, expect_hit in ((-1, False), (chunks - 2, False), (chunks - 1, True)):
            with self.subTest(last=last, expect_hit=expect_hit):
                self.setUp()
                request = FakeRequest("request", ("X", 4))
                self.ensure(request)
                self.mock_store.lookup_on_prefix.side_effect = (
                    lambda ids, last=last: last
                )
                self.assertEqual(self.connector.has_cache_item("X"), expect_hit)
                self.connector.update_state_after_alloc(request, 0)
                self.assertEqual(
                    set(self.metadata(request=1).loads),
                    {"X"} if expect_hit else set(),
                )
                with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
                    self.connector.request_finished(request)
                self.assertIn(
                    f"ucm_hits={1 if expect_hit else 0}",
                    captured.records[0].getMessage(),
                )

    def test_store_adapter_batch_lookup_and_prefetch(self):
        s1 = self.connector._store.make_load_spec("A", 4, 2)  # 2 chunks
        s2 = self.connector._store.make_load_spec("B", 2, 2)  # 1 chunk
        self.mock_store.lookup.side_effect = None
        self.mock_store.lookup.return_value = [True, False, True]
        self.assertEqual(
            self.connector._store.batched_has_items([s1, s2, s1]),
            [False, True, False],
        )
        self.mock_store.lookup.assert_called_once_with(
            list(s1.chunk_ids) + list(s2.chunk_ids)
        )
        self.connector._store.prefetch_items([s1, s2, s1])
        self.mock_store.prefetch.assert_called_once_with(
            list(s1.chunk_ids) + list(s2.chunk_ids)
        )

    def test_shutdown_clears_streaming_and_step_state(self):
        request = FakeRequest("request", ("X", 4))
        self.ensure(request)
        request.append(("Y", 5))
        self.ensure(request)
        self.select_load(request, 1)
        store = self.mock_store
        self.connector.shutdown()
        self.assertFalse(self.sched._req_records)
        self.assertFalse(self.sched._active_items)
        self.assertFalse(self.sched._pending_loads)
        self.assertFalse(self.sched._step_verified_hits)
        store.close.assert_called_once()

    def test_scheduler_reset_clears_transient_and_epd_state(self):
        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        request = FakeRequest("waiting", ("X", 4))
        self.mock_store.lookup.side_effect = lambda ids: [False] * len(ids)
        with patch.object(ec_scheduler.time, "monotonic", return_value=10.0) as now:
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
            now.return_value = 10.2
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
        self.assertEqual(self.connector.take_unavailable_requests(), {"waiting"})
        self.connector.reset()
        self.assertFalse(self.sched._pending_loads)
        self.assertFalse(self.sched._step_verified_hits)
        self.assertFalse(self.sched._epd._req_states)
        self.assertFalse(self.sched._epd._failed_reqs)
        # After reset, the request can be re-evaluated cleanly.
        self.mock_store.lookup.side_effect = lambda ids: [True] * len(ids)
        self.assertTrue(self.connector.ensure_cache_available(request, 0))

    def test_worker_metadata_aggregate_and_scheduler_update_output(self):
        m1 = ec.UCMECWorkerMetadata(
            failed_load_ids={"A"},
            failed_save_ids={"S1"},
        )
        m2 = ec.UCMECWorkerMetadata(
            failed_load_ids={"B"},
            failed_save_ids={"S2"},
        )
        merged = m1.aggregate(m2)
        self.assertEqual(merged.failed_load_ids, {"A", "B"})
        self.assertEqual(merged.failed_save_ids, {"S1", "S2"})
        with self.assertLogs(ec_scheduler.logger, level="WARNING") as captured:
            self.connector.update_connector_output(
                SimpleNamespace(ec_connector_worker_meta=merged)
            )
        self.assertEqual(len(captured.records), 2)

    def test_epd_local_reuse_uses_bound_encoder_cache_query_until_eviction(self):
        self._build_connector(enable_epd=True, epd_timeout_ms=1000)
        manager = EncoderCacheManager(cache_size=8)
        self.connector.bind_encoder_cache_query(
            manager.get_cached_num_encoder_embeds
        )
        first = FakeRequest("first", ("X", 4))
        self.ensure(first)
        self.assertTrue(manager.can_allocate(first, 0, 8, 0))
        manager.allocate(first, 0)
        self.select_load(first)
        self.assertEqual(set(self.metadata(first=4).loads), {"X"})
        self.connector.update_state_after_free(first, 0)
        self.connector.request_finished(first)
        manager.free(first)

        # Still resident in EncoderCacheManager until evicted by another item.
        lookup = self.mock_store.lookup
        lookup.reset_mock()
        lookup.side_effect = lambda ids: [False] * len(ids)
        second = FakeRequest("second", ("X", 4))
        with self.assertLogs(ec_scheduler.logger, level="DEBUG") as logs:
            self.ensure(second)
        self.assertTrue(any("EC local cache reuse" in line for line in logs.output))
        lookup.assert_not_called()
        self.assertFalse(self.sched._epd._active_verified_ids)

        # Evict X from EncoderCacheManager; EPD must now probe Store again.
        evictor = FakeRequest("evictor", ("Y", 8))
        self.assertTrue(manager.can_allocate(evictor, 0, 8, 0))
        manager.allocate(evictor, 0)
        self.assertEqual(manager.get_freed_mm_hashes(), ["X"])
        self.assertFalse(self.connector.ensure_cache_available(second, 0))
        lookup.assert_called_once()

    def test_epd_local_and_store_hits_remain_separate_while_waiting(self):
        self._build_connector(
            enable_epd=True, epd_timeout_ms=1000, local_cache={"local": 4}
        )
        request = FakeRequest("mixed", ("local", 4), ("stored", 4), ("missing", 4))
        self.connector.on_new_request(request)
        ids = {
            key: list(item.chunk_ids)
            for key, item in self.sched._req_records[
                request.request_id
            ].item_specs.items()
        }
        stored_set = set(ids["stored"])
        lookup = self.mock_store.lookup
        lookup.reset_mock()
        lookup.side_effect = lambda blocks: [b in stored_set for b in blocks]
        with patch.object(ec_scheduler.time, "monotonic", return_value=100.0):
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
        # Local item is never queried; stored + missing are batch-looked up once.
        lookup.assert_called_once_with(ids["stored"] + ids["missing"])
        state = self.sched._epd._req_states[request.request_id]
        self.assertEqual(state.wait_started_at, 100.0)
        with patch.object(ec_scheduler.time, "monotonic", return_value=100.02):
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
        self.assertEqual(
            lookup.call_args_list[-1], call(ids["stored"] + ids["missing"])
        )
        self.assertEqual(state.wait_started_at, 100.0)

    def test_epd_producer_save_candidates_include_cached_and_shared_media(self):
        self._build_connector(
            enable_epd=True, is_producer=True, is_consumer=False
        )
        active = FakeRequest("active", ("cached", 4), ("new", 4), ("cached", 4))
        shared = FakeRequest("shared", ("cached", 4))
        cancelled = FakeRequest("cancelled", ("other", 4))
        for request in (active, shared, cancelled):
            self.ensure(request)
        # No allocation callback: all candidates can already be in E HBM.
        metadata = self.metadata(active=4, shared=4, cancelled=0)
        self.assertEqual(metadata.save_identifiers, ("cached", "new"))
        self.assertFalse(metadata.loads)
        self.assertEqual(
            self.metadata(freed_mm_hashes=("cached",), active=4).save_identifiers,
            ("new",),
        )
        self.assertFalse(self.metadata().save_identifiers)

    def test_epd_visibility_defers_only_missing_requests_and_never_preloads(self):
        self._build_connector(enable_epd=True, epd_timeout_ms=1000)
        waiting = FakeRequest("waiting", ("X", 4))
        ready = FakeRequest("ready", ("Y", 3))
        self.connector.on_new_request(waiting)
        missing_set = set(self.sched._active_items["X"].spec.chunk_ids)
        self.mock_store.lookup.side_effect = lambda ids: [
            b not in missing_set for b in ids
        ]
        with patch.object(ec_scheduler.time, "monotonic", return_value=100.0) as now:
            self.assertFalse(self.connector.ensure_cache_available(waiting, 0))
            queries = self.mock_store.lookup.call_count
            self.assertFalse(self.connector.ensure_cache_available(waiting, 0))
            self.assertEqual(self.mock_store.lookup.call_count, queries)
            self.assertTrue(self.connector.ensure_cache_available(ready, 0))
            self.assertFalse(self.sched._pending_loads)

            # Same-step selection uses the fresh step-verified batch lookup.
            self.mock_store.lookup.reset_mock()
            self.select_load(ready)
            self.mock_store.lookup.assert_not_called()
            self.assertEqual(set(self.metadata(ready=3).loads), {"Y"})

            now.return_value = 100.02
            self.mock_store.lookup.side_effect = lambda ids: [True] * len(ids)
            self.assertTrue(self.connector.ensure_cache_available(waiting, 0))
            # KV fully covering [0, 4) skips Store lookup entirely.
            self.mock_store.lookup.reset_mock()
            self.assertTrue(self.connector.ensure_cache_available(waiting, 4))
            self.mock_store.lookup.assert_not_called()

    def test_epd_visibility_timeout_fails_single_request_gracefully_and_append_rechecks(
        self,
    ):
        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        request = FakeRequest("request", ("X", 4))
        healthy = FakeRequest("healthy", ("H", 3))
        self.connector.on_new_request(request)
        x_set = set(self.sched._active_items["X"].spec.chunk_ids)
        self.mock_store.lookup.side_effect = lambda ids: [
            b not in x_set for b in ids
        ]
        with patch.object(ec_scheduler.time, "monotonic", return_value=10.0) as now:
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
            now.return_value = 10.02
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
            now.return_value = 10.101
            with self.assertLogs(ec_scheduler.logger, level="ERROR") as logs:
                self.assertFalse(self.connector.ensure_cache_available(request, 0))
            self.assertTrue(
                any(
                    "Timed out waiting for encoder cache visibility" in line
                    for line in logs.output
                )
            )
            # Healthy request is unaffected; timed-out request is reported via
            # take_unavailable_requests() without crashing the scheduler.
            self.assertTrue(self.connector.ensure_cache_available(healthy, 0))
            self.assertEqual(self.connector.take_unavailable_requests(), {"request"})
            self.assertEqual(self.connector.take_unavailable_requests(), set())
            # Repeated checks before request_finished do not re-query store.
            calls_before = self.mock_store.lookup.call_count
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
            self.assertEqual(self.mock_store.lookup.call_count, calls_before)
        self.connector.request_finished(request)
        self.connector.request_finished(healthy)
        self.assertFalse(self.sched._req_records)
        self.assertFalse(self.sched._active_items)

        request = FakeRequest("append", ("X", 4))
        self.mock_store.lookup.side_effect = lambda ids: [True] * len(ids)
        with patch.object(ec_scheduler.time, "monotonic", return_value=20.0) as now:
            self.assertTrue(self.connector.ensure_cache_available(request, 0))
            request.append(("Y", 7))
            self.mock_store.lookup.side_effect = lambda ids: [False] * len(ids)
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
            state = self.sched._epd._req_states["append"]
            self.assertEqual(state.wait_started_at, 20.0)
            now.return_value = 20.02
            self.mock_store.lookup.side_effect = lambda ids: [True] * len(ids)
            self.assertTrue(self.connector.ensure_cache_available(request, 0))
            self.assertIsNone(state.wait_started_at)
            self.assertEqual(self.sched._epd._active_verified_ids, {"X", "Y"})

    def test_epd_visibility_kv_coverage_and_rollback(self):
        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        lookup = self.mock_store.lookup
        for elapsed in (0.001, 0.101):
            with self.subTest(elapsed=elapsed):
                request = FakeRequest(f"coverage-{elapsed}", ("X", 4), ("Y", 3))
                self.connector.on_new_request(request)
                x_ids = list(self.sched._active_items["X"].spec.chunk_ids)
                y_ids = list(self.sched._active_items["Y"].spec.chunk_ids)
                lookup.reset_mock()
                lookup.side_effect = lambda ids: [True] * len(ids)
                with patch.object(
                    ec_scheduler.time, "monotonic", return_value=10.0
                ) as now:
                    # The [0, 4) item is fully covered; the future item is not.
                    self.assertTrue(self.connector.ensure_cache_available(request, 4))
                    lookup.assert_called_once_with(y_ids)
                    self.assertEqual(self.sched._epd._active_verified_ids, {"Y"})

                    # A rollback into X re-verifies both uncovered items in one batch.
                    lookup.reset_mock()
                    lookup.side_effect = lambda ids: [False] * len(ids)
                    self.assertFalse(self.connector.ensure_cache_available(request, 3))
                    lookup.assert_called_once_with(x_ids + y_ids)
                    state = self.sched._epd._req_states[request.request_id]
                    self.assertEqual(state.wait_started_at, 10.0)

                    # Coverage wins over both the throttle and an expired wait.
                    now.return_value = 10.0 + elapsed
                    self.assertTrue(self.connector.ensure_cache_available(request, 7))
                    lookup.assert_called_once_with(x_ids + y_ids)
                    self.assertIsNone(state.wait_started_at)
                    self.assertEqual(state.next_lookup_at, 0.0)

                    # Skipping X for KV coverage never marks it as a lookup hit.
                    self.assertFalse(self.connector.ensure_cache_available(request, 3))
                    self.assertEqual(
                        lookup.call_args_list,
                        [call(x_ids + y_ids), call(x_ids + y_ids)],
                    )
                    self.assertEqual(state.wait_started_at, now.return_value)
                self.connector.request_finished(request)

    def test_epd_visibility_batch_rechecks_all_items_while_waiting(self):
        self._build_connector(enable_epd=True, epd_timeout_ms=1000)
        request = FakeRequest("waiting", ("A", 4), ("A", 4), ("B", 7), ("C", 2))
        self.connector.on_new_request(request)
        ids = {
            key: list(value.spec.chunk_ids)
            for key, value in self.sched._active_items.items()
        }
        all_uncovered = ids["A"] + ids["B"] + ids["C"]
        missing: set[bytes] = {ids["B"][-1]}
        lookup = self.mock_store.lookup
        lookup.side_effect = lambda blocks: [b not in missing for b in blocks]
        with patch.object(ec_scheduler.time, "monotonic", return_value=100.0) as now:
            # First A is covered, but its second occurrence still requires EC.
            self.assertFalse(self.connector.ensure_cache_available(request, 4))
            state = self.sched._epd._req_states[request.request_id]
            self.assertEqual(lookup.call_args_list, [call(all_uncovered)])
            # Throttled call does not hit Store again.
            self.assertFalse(self.connector.ensure_cache_available(request, 4))
            self.assertEqual(lookup.call_count, 1)

            # Even if B becomes visible, A disappearing must keep request waiting.
            missing.clear()
            missing.update(ids["A"])
            now.return_value = 100.02
            self.assertFalse(self.connector.ensure_cache_available(request, 4))
            self.assertEqual(state.wait_started_at, 100.0)
            self.assertEqual(lookup.call_count, 2)

            # Once all items are simultaneously present, request is admitted.
            missing.clear()
            now.return_value = 100.04
            self.assertTrue(self.connector.ensure_cache_available(request, 4))
            self.assertIsNone(state.wait_started_at)
            self.assertEqual(
                self.sched._epd._active_verified_ids, {"A", "B", "C"}
            )
            self.assertEqual(
                lookup.call_args_list,
                [call(all_uncovered), call(all_uncovered), call(all_uncovered)],
            )

            # An identical item in another request performs its own lookup.
            lookup.reset_mock()
            lookup.side_effect = lambda blocks: [False] * len(blocks)
            other = FakeRequest("other", ("A", 4))
            self.assertFalse(self.connector.ensure_cache_available(other, 0))
            lookup.assert_called_once_with(ids["A"])
        self.connector.request_finished(request)
        self.assertNotIn(request.request_id, self.sched._req_records)

    def test_epd_eviction_during_wait_rechecks_and_never_schedules_stale_load(
        self,
    ):
        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        # 1. Metadata-only request: X hits first, Y misses; X evicted while Y arrives.
        meta_req = FakeRequest("meta_evict", ("X", 4), ("Y", 3))
        self.connector.on_new_request(meta_req)
        x_ids = set(self.sched._active_items["X"].spec.chunk_ids)
        y_ids = set(self.sched._active_items["Y"].spec.chunk_ids)
        present = set(x_ids)
        self.mock_store.lookup.side_effect = lambda blocks: [
            b in present for b in blocks
        ]
        with patch.object(ec_scheduler.time, "monotonic", return_value=10.0) as now:
            # Step 1: X present, Y missing -> deferred.
            self.assertFalse(self.connector.ensure_cache_available(meta_req, 0))
            # During wait: X is evicted from Store and Y becomes visible.
            present.clear()
            present.update(y_ids)
            now.return_value = 10.02
            # Must NOT admit with stale X!
            self.assertFalse(self.connector.ensure_cache_available(meta_req, 0))
            self.assertFalse(self.connector.has_cache_item("X"))
            # Past timeout -> gracefully fails single request without crashing.
            now.return_value = 10.101
            self.assertFalse(self.connector.ensure_cache_available(meta_req, 0))
            self.assertEqual(
                self.connector.take_unavailable_requests(), {"meta_evict"}
            )
            self.assertFalse(self.metadata(meta_evict=0).loads)
        self.connector.request_finished(meta_req)

        # 2. Raw-input request: evicted X falls back locally while Y loads from Store.
        raw_req = FakeRequest("raw_evict", ("X", 4), ("Y", 3))
        raw_req.mm_features[0].data = {
            "pixel_values": SimpleNamespace(data=torch.ones(2))
        }
        present.clear()
        present.update(x_ids)
        with patch.object(ec_scheduler.time, "monotonic", return_value=20.0) as now:
            self.assertFalse(self.connector.ensure_cache_available(raw_req, 0))
            present.clear()
            present.update(y_ids)
            now.return_value = 20.101
            self.assertTrue(self.connector.ensure_cache_available(raw_req, 0))
            self.assertFalse(self.connector.has_cache_item("X"))
            self.assertTrue(self.connector.has_cache_item("Y"))
            self.select_load(raw_req, 1)
            self.assertEqual(set(self.metadata(raw_evict=7).loads), {"Y"})
        self.connector.request_finished(raw_req)

    def test_epd_same_step_eviction_of_local_ec_rechecks_store_and_readmits(self):
        from vllm.v1.core.sched.scheduler import Scheduler

        def _make_scheduler(manager):
            scheduler = Scheduler.__new__(Scheduler)
            scheduler.is_encoder_decoder = False
            scheduler.vllm_config = SimpleNamespace(
                model_config=SimpleNamespace(multimodal_config=None)
            )
            scheduler.scheduler_config = SimpleNamespace(
                disable_chunked_mm_input=False
            )
            scheduler.encoder_cache_manager = manager
            scheduler.encoder_cache_mismatch_reqs = set()
            scheduler.ec_connector = self.connector
            return scheduler

        def _seed_local_b_and_c(manager):
            seed_b = FakeRequest("seed_b", ("B", 4))
            seed_c = FakeRequest("seed_c", ("C", 3))
            self.assertTrue(manager.can_allocate(seed_b, 0, 16, 0))
            manager.allocate(seed_b, 0)
            self.assertTrue(manager.can_allocate(seed_c, 0, 16, 0))
            manager.allocate(seed_c, 0)
            manager.free(seed_b)
            manager.free(seed_c)

        # Case 1 & 2: B is evicted by A's same-step allocation while B is in Store.
        # Both without ec_transfer_params (has_cache_item fallback) and with
        # ec_transfer_params (requires_encoder_cache_readmission + has_cache_item).
        for transfer_params in (None, {"A": {"metadata": {}}, "B": {"metadata": {}}}):
            with self.subTest(ec_transfer_params=transfer_params is not None):
                self._build_connector(enable_epd=True, epd_timeout_ms=100)
                manager = EncoderCacheManager(cache_size=10)
                self.connector.bind_encoder_cache_query(
                    manager.get_cached_num_encoder_embeds
                )
                _seed_local_b_and_c(manager)

                req = FakeRequest("meta_req", ("A", 5), ("B", 4))
                req.has_encoder_inputs = True
                req.ec_transfer_params = transfer_params
                self.mock_store.lookup.reset_mock()
                self.mock_store.lookup_on_prefix.reset_mock()
                self.assertTrue(self.connector.ensure_cache_available(req, 0))
                # Admission probed only A (B was resident locally).
                a_ids = list(self.sched._active_items["A"].spec.chunk_ids)
                b_ids = list(self.sched._active_items["B"].spec.chunk_ids)
                self.mock_store.lookup.assert_called_once_with(a_ids)
                self.mock_store.lookup_on_prefix.assert_not_called()

                scheduler = _make_scheduler(manager)
                compute, tokens, _budget, external, *_ = (
                    scheduler._try_schedule_encoder_inputs(req, 0, 9, 16)
                )
                self.assertEqual(compute, [])
                self.assertEqual(tokens, 9)
                self.assertEqual(external, [0, 1])
                self.assertFalse(scheduler.encoder_cache_mismatch_reqs)
                # Evicted B was re-probed once in Store and scheduled for load.
                self.mock_store.lookup_on_prefix.assert_called_once_with(b_ids)
                for idx in external:
                    manager.allocate(req, idx)
                    self.connector.update_state_after_alloc(req, idx)
                self.assertEqual(
                    set(self.metadata(meta_req=9).loads), {"A", "B"}
                )
                self.connector.request_finished(req)

        # Case 3: With ec_transfer_params and B missing in Store, readmission
        # defers B to the next step on vLLM builds supporting the hook (vLLM #65079+).
        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        manager = EncoderCacheManager(cache_size=10)
        self.connector.bind_encoder_cache_query(
            manager.get_cached_num_encoder_embeds
        )
        _seed_local_b_and_c(manager)

        req = FakeRequest("readmit_req", ("A", 5), ("B", 4))
        req.has_encoder_inputs = True
        req.ec_transfer_params = {"A": {"metadata": {}}, "B": {"metadata": {}}}
        self.assertTrue(self.connector.ensure_cache_available(req, 0))
        b_ids = list(self.sched._active_items["B"].spec.chunk_ids)
        self.mock_store.lookup_on_prefix.reset_mock()
        self.mock_store.lookup_on_prefix.side_effect = lambda ids: -1

        if hasattr(ec.ECConnectorBase, "requires_encoder_cache_readmission"):
            scheduler = _make_scheduler(manager)
            compute, tokens, _budget, external, *_ = (
                scheduler._try_schedule_encoder_inputs(req, 0, 9, 16)
            )
            self.assertEqual(compute, [])
            self.assertEqual(external, [0])
            self.assertEqual(tokens, 5)
            self.assertFalse(scheduler.encoder_cache_mismatch_reqs)
        else:
            # Older v0.34.0 / v0.34.1rc0 Scheduler does not invoke the hook yet;
            # verify the connector method itself requests readmission on miss.
            self.assertTrue(
                self.connector.requires_encoder_cache_readmission(req, 1)
            )
        self.mock_store.lookup_on_prefix.assert_called_once_with(b_ids)
        self.connector.request_finished(req)

    def test_epd_raw_input_timeout_uses_native_encoder_scheduling(self):
        from vllm.v1.core.sched.scheduler import Scheduler

        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        manager = EncoderCacheManager(16)
        self.connector.bind_encoder_cache_query(
            manager.get_cached_num_encoder_embeds
        )
        request = FakeRequest("raw", ("X", 4))
        request.has_encoder_inputs = True
        request.ec_transfer_params = {"X": {"metadata": {}}}
        request.mm_features[0].data = {
            "pixel_values": SimpleNamespace(data=torch.ones(2))
        }
        self.mock_store.lookup.side_effect = lambda ids: [False] * len(ids)
        with patch.object(ec_scheduler.time, "monotonic", return_value=10.0) as now:
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
            now.return_value = 10.101
            self.assertTrue(self.connector.ensure_cache_available(request, 0))
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.is_encoder_decoder = False
        scheduler.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(multimodal_config=None)
        )
        scheduler.scheduler_config = SimpleNamespace(disable_chunked_mm_input=False)
        scheduler.encoder_cache_manager = manager
        scheduler.ec_connector = self.connector
        compute, tokens, budget, external, *duplicates = (
            scheduler._try_schedule_encoder_inputs(request, 0, 4, 16)
        )
        self.assertEqual((compute, tokens, budget, external), ([0], 4, 12, []))
        self.assertIn(duplicates, ([], [[]]))
        manager.allocate(request, 0)
        self.connector.update_state_after_alloc(request, 0)
        self.assertFalse(self.sched._pending_loads)
        self.assertFalse(self.metadata(raw=4, encoder_inputs={"raw": [0]}).loads)
        self.connector.request_finished(request)
        manager.free(request)
        self.mock_store.lookup.reset_mock()
        self.ensure(FakeRequest("reuse", ("X", 4)))
        self.mock_store.lookup.assert_not_called()

    def test_epd_metadata_fields_and_missing_payload_cannot_fallback(self):
        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        for data in (
            None,
            {},
            {"image_grid_thw": SimpleNamespace(data=torch.ones(3))},
            {"pixel_values": SimpleNamespace(data=None)},
        ):
            request = FakeRequest(str(id(data)), ("X", 4))
            request.mm_features[0].data = data
            self.mock_store.lookup.side_effect = lambda ids: [False] * len(ids)
            with patch.object(ec_scheduler.time, "monotonic", return_value=10.0) as now:
                self.assertFalse(self.connector.ensure_cache_available(request, 0))
                now.return_value = 10.101
                self.assertFalse(self.connector.ensure_cache_available(request, 0))
            self.assertEqual(
                self.connector.take_unavailable_requests(), {request.request_id}
            )
            self.assertFalse(
                self.sched._epd._req_states[
                    request.request_id
                ].local_fallback_inputs
            )
            self.connector.request_finished(request)

    def test_epd_raw_input_uses_store_when_visible_before_deadline(self):
        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        request = FakeRequest("raw", ("X", 4))
        request.mm_features[0].data = {
            "pixel_values": SimpleNamespace(data=torch.ones(2))
        }
        lookup = self.mock_store.lookup
        lookup.side_effect = lambda ids: [False] * len(ids)
        with patch.object(ec_scheduler.time, "monotonic", return_value=10.0) as now:
            self.assertFalse(self.connector.ensure_cache_available(request, 0))
            now.return_value = 10.02
            lookup.side_effect = lambda ids: [True] * len(ids)
            self.ensure(request)
        self.select_load(request)
        self.assertFalse(
            self.sched._epd._req_states["raw"].local_fallback_inputs
        )
        self.assertEqual(set(self.metadata(raw=4).loads), {"X"})

    def test_epd_lookup_error_falls_back_only_with_local_input(self):
        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        raw_req = FakeRequest("raw_only", ("raw", 4))
        raw_req.mm_features[0].data = {
            "image_embeds": SimpleNamespace(data=torch.ones(4, 2))
        }
        self.mock_store.lookup.side_effect = OSError("injected lookup failure")
        self.ensure(raw_req)
        self.assertFalse(self.connector.has_cache_item("raw"))
        self.assertFalse(self.metadata(raw_only=4).loads)
        # Subsequent checks keep local fallback without hitting Store again.
        self.ensure(raw_req)
        self.assertFalse(self.connector.has_cache_item("raw"))

        metadata_req = FakeRequest("metadata", ("X", 4))
        self.assertFalse(self.connector.ensure_cache_available(metadata_req, 0))
        self.assertEqual(
            self.connector.take_unavailable_requests(), {"metadata"}
        )

    def test_epd_fallback_is_request_local_and_keeps_allocation_separate(self):
        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        raw = FakeRequest("raw", ("X", 4))
        raw.mm_features[0].data = {"pixel_values": SimpleNamespace(data=torch.ones(2))}
        metadata = FakeRequest("metadata", ("X", 4))
        self.mock_store.lookup.side_effect = OSError("unavailable")
        self.ensure(raw)
        self.assertFalse(self.connector.has_cache_item("X"))
        self.mock_store.lookup.side_effect = lambda ids: [True] * len(ids)
        self.ensure(metadata)
        self.select_load(metadata)
        self.ensure(raw)
        self.assertFalse(self.connector.has_cache_item("X"))
        self.connector.update_state_after_alloc(raw, 0)
        self.assertFalse(self.sched._req_records["raw"].hit_identifiers)
        self.assertEqual(set(self.metadata(metadata=4, raw=4).loads), {"X"})

    def test_epd_fallback_rechecks_uncovered_metadata_occurrences(self):
        self._build_connector(enable_epd=True, epd_timeout_ms=100)
        request = FakeRequest("rollback", ("X", 4), ("X", 4))
        request.mm_features[1].data = {
            "pixel_values": SimpleNamespace(data=torch.ones(2))
        }
        self.mock_store.lookup.side_effect = OSError("unavailable")
        self.assertTrue(self.connector.ensure_cache_available(request, 4))
        self.assertFalse(self.connector.has_cache_item("X"))
        self.assertFalse(self.connector.ensure_cache_available(request, 0))
        self.assertEqual(
            self.connector.take_unavailable_requests(), {"rollback"}
        )
        self.assertFalse(
            self.sched._epd._req_states["rollback"].local_fallback_inputs
        )

    def test_epd_producer_returns_native_metadata_without_consumer_state(self):
        self._build_connector(
            enable_epd=True,
            is_producer=True,
            is_consumer=False,
            resolver=_FakeResolver({"image_grid_thw"}),
        )
        request = FakeRequest("encoder", ("image", 4), ("image", 4))
        for feature in request.mm_features:
            feature.modality = "image"
            feature.data = SimpleNamespace(
                get_data=lambda: {"image_grid_thw": torch.tensor([[1, 2, 2]])}
            )
        self.assertFalse(self.sched._req_records)
        delayed, params = self.connector.request_finished(request)
        self.assertFalse(delayed)
        self.assertEqual(
            params,
            {
                "image": {
                    "modality": "image",
                    "item_indices": [0, 1],
                    "metadata": {"image_grid_thw": [[1, 2, 2]]},
                    "encoder_output_width": 2,
                }
            },
        )

    def test_scheduler_width_resolution_four_levels_and_pruning_fallback(self):
        # Level 1 (EPD consumer only) > Level 2 > Level 3 > Level 4
        vllm_cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=None,
                get_inputs_embeds_size=lambda: 5120,
            ),
            ec_transfer_config=SimpleNamespace(
                is_ec_producer=False,
                is_ec_consumer=True,
                mm_encoder_output_widths={"video": 3589},
            ),
        )
        layout = ec.EncoderCacheLayout(
            dtype=torch.bfloat16,
            chunk_bytes=4096,
        )
        mock_store = Mock()
        mock_store.lookup_on_prefix.side_effect = lambda ids: len(ids) - 1
        mock_store.lookup.side_effect = lambda ids: [True] * len(ids)
        connector = _make_scheduler_connector(
            config=_make_test_config(
                layout=layout,
                enable_epd=True,
                configured_hidden_dim=4096,
                configured_hidden_dims={"audio": 1280},
            ),
            vllm_config=vllm_cfg,
            store=mock_store,
            resolver=_FakeResolver(),
        )
        req = FakeRequest(
            "multi-level",
            ("from_epd", 8, "video"),
            ("from_measured", 8, "video"),
            ("from_mod_cfg", 8, "audio"),
            ("from_uniform_cfg", 8, "image"),
        )
        req.ec_transfer_params = {
            "from_epd": {"encoder_output_width": 14341},
        }
        self.assertTrue(connector.ensure_cache_available(req, 0))
        specs = connector._scheduler._req_records["multi-level"].item_specs
        self.assertEqual(specs["from_epd"].tensor_info.width, 14341)
        self.assertEqual(specs["from_measured"].tensor_info.width, 3589)
        self.assertEqual(specs["from_mod_cfg"].tensor_info.width, 1280)
        self.assertEqual(specs["from_uniform_cfg"].tensor_info.width, 4096)

        # Non-EPD mode ignores ec_transfer_params and uses Level 2 measured width.
        non_epd = _make_scheduler_connector(
            config=_make_test_config(
                layout=layout,
                enable_epd=False,
                configured_hidden_dim=4096,
            ),
            vllm_config=vllm_cfg,
            store=mock_store,
        )
        non_epd_req = FakeRequest("non-epd", ("vid", 8, "video"))
        non_epd_req.ec_transfer_params = {
            "vid": {"encoder_output_width": 14341},
        }
        self.assertTrue(non_epd.ensure_cache_available(non_epd_req, 0))
        self.assertEqual(
            non_epd._scheduler._active_items["vid"].spec.tensor_info.width,
            3589,
        )

        # Width conflict across requests fails only the conflicting request.
        conflict = FakeRequest("width-conflict", ("from_epd", 8, "video"))
        conflict.ec_transfer_params = {
            "from_epd": {"encoder_output_width": 9999},
        }
        with self.assertLogs(ec_scheduler.logger, level="ERROR") as logs:
            self.assertFalse(connector.ensure_cache_available(conflict, 0))
        self.assertTrue(any("inconsistent widths" in line for line in logs.output))
        self.assertEqual(
            connector.take_unavailable_requests(), {"width-conflict"}
        )

        # Level 4 static fallback when pruning is disabled.
        no_cfg_connector = _make_scheduler_connector(
            config=_make_test_config(
                layout=ec.EncoderCacheLayout(
                    dtype=torch.bfloat16, chunk_bytes=4096
                ),
                pruning_spec=None,
            ),
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_config=None, get_inputs_embeds_size=lambda: 5120
                ),
                ec_transfer_config=SimpleNamespace(
                    is_ec_producer=False, is_ec_consumer=True
                ),
            ),
            store=mock_store,
        )
        r4 = FakeRequest("level4", ("img", 4, "image"))
        self.assertTrue(no_cfg_connector.ensure_cache_available(r4, 0))
        self.assertEqual(
            no_cfg_connector._scheduler._active_items["img"].spec.tensor_info.width,
            5120,
        )

        # Pruning enabled without width from Levels 1-3:
        # - metadata-only -> unavailable
        # - EPD consumer with raw input -> local fallback
        pruned_connector = _make_scheduler_connector(
            config=_make_test_config(
                layout=ec.EncoderCacheLayout(
                    dtype=torch.bfloat16, chunk_bytes=4096
                ),
                enable_epd=True,
                pruning_spec=("evs", 0.5),
            ),
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_config=None, get_inputs_embeds_size=lambda: 5120
                ),
                ec_transfer_config=SimpleNamespace(
                    is_ec_producer=False, is_ec_consumer=True
                ),
            ),
            store=mock_store,
            resolver=_FakeResolver(),
        )
        meta_only = FakeRequest("pruned-meta", ("vid-meta", 10, "video"))
        with self.assertLogs(ec_scheduler.logger, level="ERROR"):
            self.assertFalse(
                pruned_connector.ensure_cache_available(meta_only, 0)
            )
        self.assertEqual(
            pruned_connector.take_unavailable_requests(), {"pruned-meta"}
        )

        raw_req = FakeRequest("pruned-raw", ("vid-raw", 10, "video"))
        raw_req.mm_features[0].data = {
            "pixel_values_videos": SimpleNamespace(data=torch.ones(2))
        }
        with self.assertLogs(ec_scheduler.logger, level="WARNING"):
            self.assertTrue(pruned_connector.ensure_cache_available(raw_req, 0))
        self.assertFalse(pruned_connector.has_cache_item("vid-raw"))
        self.assertNotIn("vid-raw", pruned_connector._scheduler._active_items)

    def test_epd_producer_propagates_measured_width_to_zero_config_consumer_under_pruning(
        self,
    ):
        layout = ec.EncoderCacheLayout(dtype=torch.bfloat16, chunk_bytes=4096)
        pruning_cfg = _make_test_config(
            layout=layout,
            enable_epd=True,
            pruning_spec=("evs", 0.5),
        )
        producer = _make_scheduler_connector(
            config=pruning_cfg,
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=None),
                ec_transfer_config=SimpleNamespace(
                    is_ec_producer=True,
                    is_ec_consumer=False,
                    mm_encoder_output_widths={"image": 3584, "video": 3589},
                ),
            ),
            store=Mock(),
            resolver=_FakeResolver({"image_grid_thw", "video_grid_thw"}),
            is_producer=True,
            is_consumer=False,
        )
        e_req = FakeRequest(
            "e-req", ("img1", 10, "image"), ("vid1", 25, "video")
        )
        e_req.mm_features[0].data = SimpleNamespace(
            get_data=lambda: {"image_grid_thw": torch.tensor([[1, 2, 2]])}
        )
        e_req.mm_features[1].data = SimpleNamespace(
            get_data=lambda: {"video_grid_thw": torch.tensor([[2, 4, 4]])}
        )
        self.assertTrue(producer.ensure_cache_available(e_req, 0))
        e_specs = dict(producer._scheduler._req_records["e-req"].item_specs)
        delayed, transfer_params = producer.request_finished(e_req)
        self.assertFalse(delayed)
        self.assertIsNotNone(transfer_params)
        self.assertEqual(transfer_params["img1"]["encoder_output_width"], 3584)
        self.assertEqual(transfer_params["vid1"]["encoder_output_width"], 3589)

        # Consumer has NO mm_encoder_output_widths and NO encoder_cache_hidden_dim.
        consumer_store = Mock()
        consumer_store.lookup.side_effect = lambda ids: [True] * len(ids)
        consumer = _make_scheduler_connector(
            config=pruning_cfg,
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=None),
                ec_transfer_config=SimpleNamespace(
                    is_ec_producer=False,
                    is_ec_consumer=True,
                ),
            ),
            store=consumer_store,
            resolver=_FakeResolver({"image_grid_thw", "video_grid_thw"}),
            is_producer=False,
            is_consumer=True,
        )
        pd_req = FakeRequest(
            "pd-req", ("img1", 10, "image"), ("vid1", 25, "video")
        )
        pd_req.ec_transfer_params = transfer_params
        self.assertTrue(consumer.ensure_cache_available(pd_req, 0))
        pd_specs = consumer._scheduler._req_records["pd-req"].item_specs
        self.assertEqual(pd_specs["img1"], e_specs["img1"])
        self.assertEqual(pd_specs["vid1"], e_specs["vid1"])
        self.assertTrue(consumer.has_cache_item("img1"))
        self.assertTrue(consumer.has_cache_item("vid1"))
        consumer.update_state_after_alloc(pd_req, 0)
        consumer.update_state_after_alloc(pd_req, 1)
        meta = consumer.build_connector_meta(
            SimpleNamespace(
                num_scheduled_tokens={"pd-req": 35},
                free_encoder_mm_hashes=[],
                scheduled_encoder_inputs={},
            )
        )
        self.assertEqual(meta.loads["img1"].tensor_info.width, 3584)
        self.assertEqual(meta.loads["vid1"].tensor_info.width, 3589)


class EncoderWidthTest(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            hf_config=None, get_inputs_embeds_size=Mock(return_value=5120)
        )

    def test_explicit_width_parses_uniform_and_per_modality_mappings(self):
        self.assertEqual(ec.resolve_configured_encoder_widths({}), (None, {}))
        self.assertEqual(
            ec.resolve_configured_encoder_widths(
                {"encoder_cache_hidden_dim": 4096}
            ),
            (4096, {}),
        )
        self.assertEqual(
            ec.resolve_configured_encoder_widths(
                {
                    "encoder_cache_hidden_dim": {
                        "image": 3584,
                        "video": 3589,
                    }
                }
            ),
            (None, {"image": 3584, "video": 3589}),
        )
        self.model.get_inputs_embeds_size.assert_not_called()
        for value in (
            True,
            0,
            -1,
            "4096",
            1.5,
            {},
            {"": 4096},
            {"image": 0},
            {"image": True},
        ):
            with self.subTest(width=value), self.assertRaises(ValueError):
                ec.resolve_configured_encoder_widths(
                    {"encoder_cache_hidden_dim": value}
                )

    def test_legacy_deepstack_layout_without_private_vllm_import(self):
        vision = SimpleNamespace(
            out_hidden_size=1024, deepstack_visual_indexes=[1, 3, 5]
        )
        self.model.hf_config = SimpleNamespace(vision_config=vision)
        self.assertEqual(ec_common._configured_encoder_width(self.model), 4096)
        self.model.get_inputs_embeds_size.assert_not_called()
        for layers in ([], None):
            vision.deepstack_visual_indexes = layers
            self.assertEqual(
                ec_common._configured_encoder_width(self.model), 5120
            )
        del vision.out_hidden_size
        vision.deepstack_visual_indexes = [1, 3]
        self.assertEqual(ec_common._configured_encoder_width(self.model), 5120)

    def test_get_video_pruning_spec_supports_method_and_attribute_fallback(self):
        self.assertIsNone(ec.get_video_pruning_spec(SimpleNamespace()))
        self.assertIsNone(
            ec.get_video_pruning_spec(
                SimpleNamespace(
                    model_config=SimpleNamespace(multimodal_config=None)
                )
            )
        )
        via_method = SimpleNamespace(
            model_config=SimpleNamespace(
                multimodal_config=SimpleNamespace(
                    get_video_pruning_spec=lambda: ("vidcom2", 0.4)
                )
            )
        )
        self.assertEqual(
            ec.get_video_pruning_spec(via_method), ("vidcom2", 0.4)
        )
        via_attrs = SimpleNamespace(
            model_config=SimpleNamespace(
                multimodal_config=SimpleNamespace(
                    is_multimodal_pruning_enabled=lambda: True,
                    video_pruning_method="evs",
                    video_pruning_rate=0.5,
                )
            )
        )
        self.assertEqual(ec.get_video_pruning_spec(via_attrs), ("evs", 0.5))


class _FakePromValue:
    def __init__(self) -> None:
        self.value = 0.0

    def inc(self, amount: float) -> None:
        self.value += amount


class _FakePromMetric:
    def __init__(
        self,
        name: str,
        documentation: str,
        labelnames: list[str] | None = None,
        buckets: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        self.name = name
        self.documentation = documentation
        self.labelnames = list(labelnames or [])
        self.buckets = list(buckets or [])
        self.kwargs = kwargs
        self.children: dict[tuple[Any, ...], "_FakePromMetric"] = {}
        self.increments: list[float] = []
        self.set_values: list[float] = []
        self.observations: list[float] = []
        self._buckets = [_FakePromValue() for _ in range(len(self.buckets) + 1)]
        self._sum = _FakePromValue()

    def labels(self, *values: Any) -> "_FakePromMetric":
        key = tuple(values)
        if key not in self.children:
            child = _FakePromMetric(
                self.name, self.documentation, self.labelnames, self.buckets
            )
            self.children[key] = child
        return self.children[key]

    def inc(self, amount: float) -> None:
        self.increments.append(amount)

    def set(self, value: float) -> None:
        self.set_values.append(value)

    def observe(self, value: float) -> None:
        self.observations.append(value)


class ECConnectorMetricsAndLoggingTest(unittest.TestCase):
    def test_stats_aggregate_accumulates_same_rank_and_reduces(self):
        s1 = ec.UCMECConnectorStats(
            data={
                "counters_by_rank": {
                    "scheduler": {
                        "ec_lookup_items_total": 3.0,
                        "ec_kv_prefix_hit_items_total": 1.0,
                        "ec_hbm_hit_items_total": 1.0,
                        "ec_ucm_hit_items_total": 1.0,
                        "ec_epd_poll_rounds_total": 2.0,
                    },
                    "0": {
                        "ec_load_items_total": 1.0,
                        "ec_load_chunks_total": 2.0,
                        "ec_load_bytes_total": 1024 * 1024,
                    },
                },
                "gauges_by_rank": {"0": {"ec_inflight_saves": 3.0}},
                "histograms_by_rank": {
                    "0": {
                        "ec_load_duration_ms": {
                            "bucket_counts": [0, 1, 0],
                            "sum": 4.0,
                        }
                    },
                    "scheduler": {
                        "ec_epd_wait_duration_ms": {
                            "bucket_counts": [1, 0],
                            "sum": 12.0,
                        }
                    },
                },
            }
        )
        s2 = ec.UCMECConnectorStats(
            data={
                "counters_by_rank": {
                    "scheduler": {
                        "ec_lookup_items_total": 2.0,
                        "ec_ucm_hit_items_total": 1.0,
                        "ec_miss_items_total": 1.0,
                        "ec_lookup_errors_total": 1.0,
                    },
                    "0": {
                        "ec_load_items_total": 1.0,
                        "ec_load_chunks_total": 3.0,
                        "ec_load_bytes_total": 1024 * 1024,
                        "ec_save_items_total": 2.0,
                        "ec_save_chunks_total": 4.0,
                        "ec_save_bytes_total": 2 * 1024 * 1024,
                        "ec_save_dedup_skipped_total": 1.0,
                    },
                },
                "gauges_by_rank": {"0": {"ec_inflight_saves": 0.0}},
                "histograms_by_rank": {
                    "0": {
                        "ec_load_duration_ms": {
                            "bucket_counts": [1, 0, 0],
                            "sum": 6.0,
                        },
                        "ec_save_duration_ms": {
                            "bucket_counts": [0, 2, 0],
                            "sum": 8.0,
                        },
                    }
                },
            }
        )

        merged = s1.aggregate(s2)
        self.assertEqual(
            merged.data["counters_by_rank"]["scheduler"]["ec_lookup_items_total"],
            5.0,
        )
        self.assertEqual(
            merged.data["gauges_by_rank"]["0"]["ec_inflight_saves"], 0.0
        )
        self.assertEqual(
            merged.data["histograms_by_rank"]["0"]["ec_load_duration_ms"],
            {"bucket_counts": [1, 1, 0], "sum": 10.0},
        )

        reduced = merged.reduce()
        self.assertEqual(reduced["lookup_items"], 5)
        self.assertEqual(reduced["kv_prefix_hits"], 1)
        self.assertEqual(reduced["hbm_hits"], 1)
        self.assertEqual(reduced["ucm_hits"], 2)
        self.assertEqual(reduced["misses"], 1)
        self.assertEqual(reduced["hit_rate"], 0.75)
        self.assertEqual(reduced["epd_polls"], 2)
        self.assertEqual(reduced["epd_wait_avg_ms"], 12.0)
        self.assertEqual(reduced["load_items"], 2)
        self.assertEqual(reduced["load_chunks"], 5)
        self.assertEqual(reduced["load_mb"], 2.0)
        self.assertEqual(reduced["load_avg_ms"], 5.0)
        self.assertEqual(reduced["save_items"], 2)
        self.assertEqual(reduced["save_chunks"], 4)
        self.assertEqual(reduced["save_mb"], 2.0)
        self.assertEqual(reduced["save_avg_ms"], 4.0)
        self.assertEqual(reduced["save_dedup_skipped"], 1)
        self.assertEqual(reduced["errors"], 1)

        # Store-only passthrough payload must still produce a non-empty summary
        # because upstream ECConnectorLogging.log() has no empty-dict guard.
        store_only = ec.UCMECConnectorStats(
            data={
                "counters_by_rank": {
                    "0": {"cache_lookup_hit_blocks_total": 7.0}
                },
                "gauges_by_rank": {},
                "histograms_by_rank": {},
            }
        )
        self.assertEqual(store_only.reduce(), {"store_metrics_reported": 1})

    def test_default_metrics_config_keeps_ec_and_kv_registration_disjoint(self):
        from ucm.default_metrics_config import get_default_metrics_config
        from ucm.metrics_config import get_vllm_connector_metric_definitions

        cfg = get_default_metrics_config()
        kv_names = {d.name for d in get_vllm_connector_metric_definitions(cfg)}
        ec_coexist_names = {
            d.name
            for d in ec.get_ec_metric_definitions(
                cfg, include_store_metrics=False
            )
        }
        ec_only_names = {
            d.name
            for d in ec.get_ec_metric_definitions(
                cfg, include_store_metrics=True
            )
        }

        self.assertEqual(ec_coexist_names, ec.EC_METRIC_NAMES)
        self.assertTrue(kv_names.isdisjoint(ec_coexist_names))
        self.assertTrue(ec.EC_METRIC_NAMES.issubset(ec_only_names))
        self.assertIn("cache_lookup_hit_blocks_total", ec_only_names)
        self.assertIn("posix_store_health", ec_only_names)
        self.assertNotIn("total_prefix_query_tokens_total", ec_only_names)
        self.assertNotIn("connector_lookup_errors_total", ec_only_names)

    def test_has_ucm_kv_connector_and_prom_metrics_ownership(self):
        from ucm.default_metrics_config import get_default_metrics_config

        self.assertFalse(ec.has_ucm_kv_connector(SimpleNamespace()))
        self.assertFalse(
            ec.has_ucm_kv_connector(
                SimpleNamespace(
                    kv_transfer_config=SimpleNamespace(
                        kv_connector="NixlConnector"
                    )
                )
            )
        )
        self.assertTrue(
            ec.has_ucm_kv_connector(
                SimpleNamespace(
                    kv_transfer_config=SimpleNamespace(
                        kv_connector="UCMConnector"
                    )
                )
            )
        )
        self.assertTrue(
            ec.has_ucm_kv_connector(
                SimpleNamespace(
                    kv_transfer_config=SimpleNamespace(
                        kv_connector="MultiConnector",
                        kv_connector_extra_config={
                            "connectors": [
                                {"kv_connector": "NixlConnector"},
                                {"kv_connector": "UCMConnector"},
                            ]
                        },
                    )
                )
            )
        )

        if not ec.UCM_EC_HAS_PROM_METRICS:
            return

        from prometheus_client import Counter, Gauge, Histogram

        created_coexist: dict[str, _FakePromMetric] = {}
        created_ec_only: dict[str, _FakePromMetric] = {}

        def _make_factory(sink: dict[str, _FakePromMetric]):
            def _ctor(name, documentation, labelnames=None, buckets=None, **kw):
                metric = _FakePromMetric(
                    name, documentation, labelnames, buckets, **kw
                )
                sink[name] = metric
                return metric

            return {Gauge: _ctor, Counter: _ctor, Histogram: _ctor}

        cfg = get_default_metrics_config()
        vllm_coexist = SimpleNamespace(
            ec_transfer_config=SimpleNamespace(ec_connector="UCMECConnector"),
            kv_transfer_config=SimpleNamespace(kv_connector="UCMConnector"),
        )
        prom_coexist = ec.UCMECPromMetrics(
            vllm_coexist,
            _make_factory(created_coexist),
            ["model_name", "engine"],
            {0: ["qwen-vl", "0"]},
            metrics_config=cfg,
        )
        self.assertEqual(
            set(created_coexist), {f"ucm:{name}" for name in ec.EC_METRIC_NAMES}
        )
        self.assertNotIn("ucm:cache_lookup_hit_blocks_total", created_coexist)

        prom_coexist.observe(
            {
                "counters_by_rank": {
                    "scheduler": {"ec_ucm_hit_items_total": 3.0}
                },
                "gauges_by_rank": {"0": {"ec_inflight_saves": 2.0}},
                "histograms_by_rank": {
                    "scheduler": {
                        "ec_item_chunks": {
                            "bucket_counts": [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                            "sum": 2.0,
                        }
                    }
                },
            },
            engine_idx=0,
        )
        counter_child = created_coexist["ucm:ec_ucm_hit_items_total"].children[
            ("qwen-vl", "0", "scheduler")
        ]
        self.assertEqual(counter_child.increments, [3.0])
        gauge_child = created_coexist["ucm:ec_inflight_saves"].children[
            ("qwen-vl", "0", "0")
        ]
        self.assertEqual(gauge_child.set_values, [2.0])
        hist_child = created_coexist["ucm:ec_item_chunks"].children[
            ("qwen-vl", "0", "scheduler")
        ]
        self.assertEqual(hist_child._buckets[1].value, 1.0)
        self.assertEqual(hist_child._sum.value, 2.0)

        vllm_ec_only = SimpleNamespace(
            ec_transfer_config=SimpleNamespace(ec_connector="UCMECConnector"),
            kv_transfer_config=None,
        )
        ec.UCMECPromMetrics(
            vllm_ec_only,
            _make_factory(created_ec_only),
            ["model_name", "engine"],
            {0: ["qwen-vl", "0"]},
            metrics_config=cfg,
        )
        self.assertIn("ucm:ec_ucm_hit_items_total", created_ec_only)
        self.assertIn("ucm:cache_lookup_hit_blocks_total", created_ec_only)
        self.assertNotIn(
            "ucm:total_prefix_query_tokens_total", created_ec_only
        )

    def test_scheduler_metrics_and_request_summary_cover_kv_hbm_ucm_and_miss(
        self,
    ):
        mock_store = Mock()
        mock_store.lookup_on_prefix.side_effect = (
            lambda ids: len(ids) - 1 if ids == list(ucm_spec.chunk_ids) else -1
        )
        connector = _make_scheduler_connector(store=mock_store)
        manager = EncoderCacheManager(cache_size=32)
        connector.bind_encoder_cache_query(
            manager.get_cached_num_encoder_embeds
        )

        # Pre-seed "HBM_ITEM" in local HBM encoder cache.
        seed_req = FakeRequest("seed", ("HBM_ITEM", 4))
        manager.allocate(seed_req, 0)
        manager.free(seed_req)

        # Request with 4 items:
        #   0: KV_ITEM  (offset 0..4, covered by num_computed_tokens=4)
        #   1: HBM_ITEM (resident in local HBM)
        #   2: UCM_ITEM (hit in external UCM store)
        #   3: MISS_ITEM (computed locally)
        req = FakeRequest(
            "req-4way",
            ("KV_ITEM", 4),
            ("HBM_ITEM", 4),
            ("UCM_ITEM", 6),
            ("MISS_ITEM", 2),
        )
        ucm_spec = connector._store.make_load_spec("UCM_ITEM", 6, 2)

        self.assertTrue(connector.ensure_cache_available(req, 4))
        self.assertTrue(connector.has_cache_item("UCM_ITEM"))
        connector.update_state_after_alloc(req, 2)
        self.assertFalse(connector.has_cache_item("MISS_ITEM"))
        connector.build_connector_meta(
            SimpleNamespace(
                num_scheduled_tokens={"req-4way": 10},
                free_encoder_mm_hashes=[],
                scheduled_encoder_inputs={"req-4way": [3]},
            )
        )

        with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
            connector.request_finished(req)
        self.assertEqual(len(captured.records), 1)
        summary_msg = captured.records[0].getMessage()
        self.assertIn("req=req-4way", summary_msg)
        self.assertIn("total_items=4", summary_msg)
        self.assertIn("kv_prefix_hits=1", summary_msg)
        self.assertIn("hbm_hits=1", summary_msg)
        self.assertIn("ucm_hits=1", summary_msg)
        self.assertIn("computed=1", summary_msg)

        stats = connector.get_ec_connector_stats()
        self.assertIsNotNone(stats)
        sched_counters = stats.data["counters_by_rank"]["scheduler"]
        self.assertEqual(sched_counters["ec_lookup_items_total"], 4.0)
        self.assertEqual(sched_counters["ec_kv_prefix_hit_items_total"], 1.0)
        self.assertEqual(sched_counters["ec_hbm_hit_items_total"], 1.0)
        self.assertEqual(sched_counters["ec_ucm_hit_items_total"], 1.0)
        self.assertEqual(sched_counters["ec_miss_items_total"], 1.0)

        sched_hists = stats.data["histograms_by_rank"]["scheduler"]
        # 4 registered items -> 4 observations in ec_item_bytes & ec_item_chunks
        self.assertEqual(len(sched_hists["ec_item_bytes"]), 4)
        self.assertEqual(len(sched_hists["ec_item_chunks"]), 4)
        # 4+4+6+2 = 16 rows * width(2) * float32(4B) = 128 bytes total
        self.assertEqual(sum(sched_hists["ec_item_bytes"]), 128.0)
        # Chunks with chunk_bytes=24: ceil(32/24)+ceil(32/24)+ceil(48/24)+ceil(16/24)=7
        self.assertEqual(sum(sched_hists["ec_item_chunks"]), 7.0)
        self.assertEqual(len(sched_hists["ec_lookup_duration_ms"]), 2)

        # Text-only request must not emit an EC request summary log.
        text_req = FakeRequest("text-only")
        self.assertTrue(connector.ensure_cache_available(text_req, 0))
        with self.assertNoLogs(ec_scheduler.logger, level="INFO"):
            connector.request_finished(text_req)

    def test_freshly_encoded_item_is_not_recounted_as_hbm_hit_on_readmission(
        self,
    ):
        mock_store = Mock()
        mock_store.lookup_on_prefix.side_effect = lambda ids: -1
        connector = _make_scheduler_connector(store=mock_store)
        manager = EncoderCacheManager(cache_size=32)
        connector.bind_encoder_cache_query(
            manager.get_cached_num_encoder_embeds
        )

        # Step 1: req misses both HBM and UCM and computes "ENC1" locally.
        req = FakeRequest("req-chunked", ("ENC1", 4))
        self.assertTrue(connector.ensure_cache_available(req, 0))
        self.assertFalse(connector.has_cache_item("ENC1"))
        # vLLM allocates and schedules "ENC1" for local compute into HBM cache.
        manager.allocate(req, 0)
        connector.build_connector_meta(
            SimpleNamespace(
                num_scheduled_tokens={"req-chunked": 4},
                free_encoder_mm_hashes=[],
                scheduled_encoder_inputs={"req-chunked": [0]},
            )
        )

        # Step 2: chunked prefill / preemption calls ensure_cache_available again.
        self.assertTrue(connector.ensure_cache_available(req, 0))

        with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
            connector.request_finished(req)
        msg = captured.records[0].getMessage()
        self.assertIn("total_items=1", msg)
        self.assertIn("hbm_hits=0", msg)
        self.assertIn("ucm_hits=0", msg)
        self.assertIn("computed=1", msg)

        stats = connector.get_ec_connector_stats()
        self.assertIsNotNone(stats)
        counters = stats.data["counters_by_rank"]["scheduler"]
        self.assertEqual(counters.get("ec_hbm_hit_items_total", 0.0), 0.0)
        self.assertEqual(counters["ec_miss_items_total"], 1.0)
        self.assertEqual(counters["ec_lookup_items_total"], 1.0)

    def test_request_summary_reports_na_when_hbm_query_not_bound(self):
        mock_store = Mock()
        mock_store.lookup_on_prefix.side_effect = lambda ids: len(ids) - 1
        connector = _make_scheduler_connector(store=mock_store)
        req = FakeRequest("req-v0340", ("X", 4))
        self.assertTrue(connector.ensure_cache_available(req, 0))
        self.assertTrue(connector.has_cache_item("X"))
        connector.update_state_after_alloc(req, 0)
        with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
            connector.request_finished(req)
        msg = captured.records[0].getMessage()
        self.assertIn("hbm_hits=n/a", msg)
        self.assertIn("computed=0", msg)
        self.assertIn("ucm_hits=1", msg)

    def test_cancelled_request_does_not_report_unexecuted_media_as_computed(
        self,
    ):
        mock_store = Mock()
        mock_store.lookup_on_prefix.side_effect = lambda ids: -1
        connector = _make_scheduler_connector(store=mock_store)
        manager = EncoderCacheManager(cache_size=32)
        connector.bind_encoder_cache_query(
            manager.get_cached_num_encoder_embeds
        )

        # Cancelled in queue before any encoder input is scheduled.
        aborted = FakeRequest("req-aborted", ("A1", 4), ("A2", 4))
        self.assertTrue(connector.ensure_cache_available(aborted, 0))
        with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
            connector.request_finished(aborted)
        msg = captured.records[0].getMessage()
        self.assertIn("total_items=2", msg)
        self.assertIn("computed=0", msg)

        # Cancelled midway through chunked prefill after only item 0 ran.
        partial = FakeRequest("req-partial", ("P1", 4), ("P2", 4))
        self.assertTrue(connector.ensure_cache_available(partial, 0))
        connector.build_connector_meta(
            SimpleNamespace(
                num_scheduled_tokens={"req-partial": 4},
                free_encoder_mm_hashes=[],
                scheduled_encoder_inputs={"req-partial": [0]},
            )
        )
        with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
            connector.request_finished(partial)
        msg = captured.records[0].getMessage()
        self.assertIn("total_items=2", msg)
        self.assertIn("computed=1", msg)

    def test_full_kv_prefix_hit_summary_uses_rate_limited_info(self):
        mock_store = Mock()
        mock_store.lookup_on_prefix.side_effect = lambda ids: -1
        connector = _make_scheduler_connector(store=mock_store)
        manager = EncoderCacheManager(cache_size=32)
        connector.bind_encoder_cache_query(
            manager.get_cached_num_encoder_embeds
        )

        # Full KV prefix hit with no new compute -> rate-limited info_limit.
        kv_only = FakeRequest("req-kv-full", ("KV1", 4), ("KV2", 4))
        kv_only.mm_features[0].mm_position.offset = 0
        kv_only.mm_features[0].mm_position.length = 4
        kv_only.mm_features[1].mm_position.offset = 4
        kv_only.mm_features[1].mm_position.length = 4
        self.assertTrue(connector.ensure_cache_available(kv_only, 8))
        with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
            connector.request_finished(kv_only)
        self.assertEqual(len(captured.records), 1)
        self.assertTrue(getattr(captured.records[0], "ucm_rate_limit", False))
        self.assertIn("kv_prefix_hits=2", captured.records[0].getMessage())
        self.assertIn("computed=0", captured.records[0].getMessage())

        # Fresh HBM EC hit (not covered by KV prefix) -> unlimited info.
        warm = FakeRequest("warm-hbm", ("HBM1", 4))
        manager.allocate(warm, 0)
        hbm_req = FakeRequest("req-hbm-hit", ("HBM1", 4))
        hbm_req.mm_features[0].mm_position.offset = 10
        hbm_req.mm_features[0].mm_position.length = 4
        self.assertTrue(connector.ensure_cache_available(hbm_req, 0))
        with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
            connector.request_finished(hbm_req)
        self.assertEqual(len(captured.records), 1)
        self.assertFalse(getattr(captured.records[0], "ucm_rate_limit", False))
        self.assertIn("hbm_hits=1", captured.records[0].getMessage())

        # Partial KV prefix hit + new local compute -> unlimited info.
        mixed = FakeRequest("req-kv-plus-new", ("KV1", 4), ("NEW1", 4))
        mixed.mm_features[0].mm_position.offset = 0
        mixed.mm_features[0].mm_position.length = 4
        mixed.mm_features[1].mm_position.offset = 10
        mixed.mm_features[1].mm_position.length = 4
        self.assertTrue(connector.ensure_cache_available(mixed, 8))
        connector.build_connector_meta(
            SimpleNamespace(
                num_scheduled_tokens={"req-kv-plus-new": 14},
                free_encoder_mm_hashes=[],
                scheduled_encoder_inputs={"req-kv-plus-new": [1]},
            )
        )
        with self.assertLogs(ec_scheduler.logger, level="INFO") as captured:
            connector.request_finished(mixed)
        self.assertEqual(len(captured.records), 1)
        self.assertFalse(getattr(captured.records[0], "ucm_rate_limit", False))
        self.assertIn("kv_prefix_hits=1", captured.records[0].getMessage())
        self.assertIn("computed=1", captured.records[0].getMessage())

    def test_epd_scheduler_records_polls_wait_fallback_timeout_and_layout(self):
        mock_store = Mock()
        mock_store.lookup.side_effect = lambda ids: [False] * len(ids)
        resolver = SimpleNamespace(
            has_encoder_input=lambda feat: bool(feat.data),
            fields_for=lambda _mod: set(),
        )
        connector = _make_scheduler_connector(
            config=_make_test_config(enable_epd=True, epd_timeout_ms=100),
            store=mock_store,
            resolver=resolver,
        )

        meta_req = FakeRequest("meta-timeout", ("M1", 4))
        with patch.object(ec_scheduler.time, "monotonic", return_value=10.0) as now:
            self.assertFalse(connector.ensure_cache_available(meta_req, 0))
            now.return_value = 10.2
            with self.assertLogs(ec_scheduler.logger, level="ERROR"):
                self.assertFalse(connector.ensure_cache_available(meta_req, 0))

        raw_req = FakeRequest("raw-fallback", ("R1", 4))
        raw_req.mm_features[0].data = {
            "pixel_values": SimpleNamespace(data=torch.ones(2))
        }
        with patch.object(ec_scheduler.time, "monotonic", return_value=20.0) as now:
            self.assertFalse(connector.ensure_cache_available(raw_req, 0))
            now.return_value = 20.2
            with self.assertLogs(ec_scheduler.logger, level="WARNING"):
                self.assertTrue(connector.ensure_cache_available(raw_req, 0))

        bad_req = FakeRequest("bad-layout", ("B1", 4), ("B1", 5))
        with self.assertLogs(ec_scheduler.logger, level="ERROR"):
            connector.on_new_request(bad_req)

        stats = connector.get_ec_connector_stats()
        self.assertIsNotNone(stats)
        counters = stats.data["counters_by_rank"]["scheduler"]
        self.assertEqual(counters["ec_epd_poll_rounds_total"], 4.0)
        self.assertEqual(counters["ec_epd_timeout_requests_total"], 1.0)
        self.assertEqual(counters["ec_epd_fallback_items_total"], 1.0)
        self.assertEqual(counters["ec_layout_error_requests_total"], 1.0)
        hists = stats.data["histograms_by_rank"]["scheduler"]
        self.assertEqual(len(hists["ec_epd_wait_duration_ms"]), 2)
        self.assertAlmostEqual(
            sum(hists["ec_epd_wait_duration_ms"]), 400.0, places=3
        )

    def test_worker_metrics_record_load_save_dedup_inflight_and_errors(self):
        transfer_device = Mock()
        transfer_device.get_event_handle.return_value = 77
        mock_store = Mock()
        mock_store.load_data.return_value = "load-task"
        mock_store.dump_data.return_value = "save-task"
        mock_store.wait.return_value = None

        connector = _make_worker_connector(
            config=_make_test_config(enable_epd=True),
            store=mock_store,
            transfer_device=transfer_device,
            is_producer=True,
            is_consumer=True,
            is_save_rank=True,
        )

        # Load 1 item (4 rows -> 2 chunks with chunk_bytes=24, 32 payload bytes)
        spec = connector._store.make_load_spec("L1", 4, 2)
        connector.bind_connector_metadata(
            ec.UCMECConnectorMetadata(loads={"L1": spec})
        )
        cache: dict[str, torch.Tensor] = {}
        connector.start_load_caches(cache)

        # Save 1 item (5 rows -> 2 chunks, 40 payload bytes) + 1 dedup skip
        save_cache = {"S1": torch.ones(5, 2, dtype=torch.float32)}
        connector.save_caches(save_cache, "S1")
        connector.save_caches(save_cache, "S1")
        connector.get_finished(set())

        stats = connector.get_ec_connector_stats()
        self.assertIsNotNone(stats)
        counters = stats.data["counters_by_rank"]["0"]
        self.assertEqual(counters["ec_load_items_total"], 1.0)
        self.assertEqual(counters["ec_load_chunks_total"], 2.0)
        self.assertEqual(counters["ec_load_bytes_total"], 32.0)
        self.assertEqual(counters["ec_save_items_total"], 1.0)
        self.assertEqual(counters["ec_save_chunks_total"], 2.0)
        self.assertEqual(counters["ec_save_bytes_total"], 40.0)
        self.assertEqual(counters["ec_save_dedup_skipped_total"], 1.0)
        # Step peak inflight saves is preserved after get_finished() drain.
        self.assertEqual(
            stats.data["gauges_by_rank"]["0"]["ec_inflight_saves"], 1.0
        )
        hists = stats.data["histograms_by_rank"]["0"]
        self.assertEqual(len(hists["ec_load_duration_ms"]), 1)
        self.assertEqual(len(hists["ec_save_duration_ms"]), 1)

        # Next idle step resets ec_inflight_saves back to 0.0, then stays quiet.
        connector.get_finished(set())
        idle_stats = connector.get_ec_connector_stats()
        self.assertIsNotNone(idle_stats)
        self.assertEqual(
            idle_stats.data["gauges_by_rank"]["0"]["ec_inflight_saves"], 0.0
        )
        connector.get_finished(set())
        self.assertIsNone(connector.get_ec_connector_stats())

        # Submit error increments ec_save_submit_errors_total
        mock_store.dump_data.side_effect = RuntimeError("disk full")
        with self.assertLogs(ec_store.logger, level="ERROR"):
            connector.save_caches({"S2": torch.ones(3, 2)}, "S2")
        err_stats = connector.get_ec_connector_stats()
        self.assertIsNotNone(err_stats)
        self.assertEqual(
            err_stats.data["counters_by_rank"]["0"][
                "ec_save_submit_errors_total"
            ],
            1.0,
        )

    def test_multiproc_mirror_only_writes_ucmmetrics_when_enabled(self):
        import ucm.shared.metrics as ucm_metrics_pkg

        fake_ucmmetrics = Mock()
        with (
            patch.dict(
                sys.modules, {"ucm.shared.metrics.ucmmetrics": fake_ucmmetrics}
            ),
            patch.object(
                ucm_metrics_pkg,
                "ucmmetrics",
                fake_ucmmetrics,
                create=True,
            ),
        ):
            rec_off = ec.ECMetricsRecorder(
                rank="0", enabled=True, mirror_to_ucmmetrics=False
            )
            rec_off.inc("ec_load_items_total", 2.0)
            rec_off.set_gauge("ec_inflight_saves", 1.0)
            rec_off.observe("ec_load_duration_ms", 5.0)
            fake_ucmmetrics.update_stats.assert_not_called()

            rec_on = ec.ECMetricsRecorder(
                rank="0", enabled=True, mirror_to_ucmmetrics=True
            )
            rec_on.inc("ec_load_items_total", 2.0)
            rec_on.set_gauge("ec_inflight_saves", 1.0)
            rec_on.observe("ec_load_duration_ms", 5.0)
            self.assertEqual(
                fake_ucmmetrics.update_stats.call_args_list,
                [
                    call({"ec_load_items_total": 2.0}),
                    call({"ec_inflight_saves": 1.0}),
                    call({"ec_load_duration_ms": 5.0}),
                ],
            )

    def test_custom_vllm_connector_buckets_observe_raw_ec_observations(self):
        if not ec.UCM_EC_HAS_PROM_METRICS:
            return
        from prometheus_client import Counter, Gauge, Histogram

        custom_cfg = {
            "vllm_connector_prefix": "ucm:",
            "consumers": {"vllm_connector": True},
            "histogram": [
                {
                    "name": "ec_load_duration_ms",
                    "documentation": "EC load duration",
                    "buckets": [1, 10, 100],
                    "vllm_connector_buckets": [0.005, 0.05],
                    "vllm_connector_value_scale": 0.001,
                    "vllm_connector_enabled": False,
                }
            ],
        }
        created: dict[str, _FakePromMetric] = {}

        def _ctor(name, documentation, labelnames=None, buckets=None, **kw):
            metric = _FakePromMetric(
                name, documentation, labelnames, buckets, **kw
            )
            created[name] = metric
            return metric

        prom = ec.UCMECPromMetrics(
            SimpleNamespace(
                ec_transfer_config=SimpleNamespace(
                    ec_connector="UCMECConnector"
                ),
                kv_transfer_config=SimpleNamespace(
                    kv_connector="UCMConnector"
                ),
            ),
            {Gauge: _ctor, Counter: _ctor, Histogram: _ctor},
            ["model_name", "engine"],
            {0: ["qwen-vl", "0"]},
            metrics_config=custom_cfg,
        )
        recorder = ec.ECMetricsRecorder(rank="0", enabled=True)
        recorder.observe("ec_load_duration_ms", 12.5)
        snapshot = recorder.snapshot_and_reset()
        self.assertIsNotNone(snapshot)
        prom.observe(snapshot.data, engine_idx=0)
        child = created["ucm:ec_load_duration_ms"].children[
            ("qwen-vl", "0", "0")
        ]
        self.assertEqual(child.buckets, [0.005, 0.05])
        self.assertEqual(child.observations, [0.0125])

    def test_inline_multiproc_only_config_starts_prometheus_stats_logger(self):
        inline_cfg = {
            "consumers": {"multiproc": True, "vllm_connector": False},
            "counter": [
                {
                    "name": "ec_save_items_total",
                    "documentation": "EC saved items",
                    "vllm_connector_enabled": False,
                }
            ],
            "histogram": [
                {
                    "name": "ec_save_duration_ms",
                    "documentation": "EC save duration",
                    "buckets": [1, 10, 100],
                    "vllm_connector_enabled": False,
                }
            ],
        }
        cfg = _make_test_config()
        cfg = ec.UCMECConfig(
            store_connector_name=cfg.store_connector_name,
            store_connector_config=cfg.store_connector_config,
            layout=cfg.layout,
            hash_meta=cfg.hash_meta,
            enable_epd_disaggregate=cfg.enable_epd_disaggregate,
            epd_timeout_ms=cfg.epd_timeout_ms,
            metrics_launch_config={
                "metrics_config": inline_cfg,
                "metrics_config_path": "/ignored/other.yaml",
            },
        )
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                served_model_name="qwen-vl", model="qwen-vl"
            ),
            ec_transfer_config=SimpleNamespace(engine_id="eng-e0"),
            kv_transfer_config=None,
        )
        connector = ec.UCMECConnector.__new__(ec.UCMECConnector)
        connector.config = cfg
        connector._worker_rank = "0"
        with (
            patch.object(ec, "setup_ucm_metrics") as setup_mock,
            patch.object(ec, "get_metrics_dispatcher") as disp_mock,
            patch.object(ec, "PrometheusStatsLogger") as logger_cls,
        ):
            connector._setup_ec_metrics(vllm_config, ec.ECConnectorRole.WORKER)
        setup_mock.assert_called_once_with(inline_cfg)
        disp_mock.assert_called_once_with(inline_cfg)
        # Inline metrics_config takes precedence over metrics_config_path.
        logger_cls.assert_called_once_with("qwen-vl", "eng-e0_0", inline_cfg)
        self.assertFalse(connector._vllm_metrics_enabled)
        self.assertTrue(connector._metrics.enabled)
        self.assertFalse(connector._metrics.buffer_local)

        # Multiproc-only recorder mirrors to ucmmetrics without local buffering.
        import ucm.shared.metrics as ucm_metrics_pkg

        fake_ucmmetrics = Mock()
        with (
            patch.dict(
                sys.modules, {"ucm.shared.metrics.ucmmetrics": fake_ucmmetrics}
            ),
            patch.object(
                ucm_metrics_pkg,
                "ucmmetrics",
                fake_ucmmetrics,
                create=True,
            ),
        ):
            connector._metrics.inc("ec_save_items_total", 1.0)
            connector._metrics.observe("ec_save_duration_ms", 12.5)
        self.assertFalse(connector._metrics.has_data())
        self.assertIsNone(connector.get_ec_connector_stats())
        self.assertEqual(
            fake_ucmmetrics.update_stats.call_args_list,
            [
                call({"ec_save_items_total": 1.0}),
                call({"ec_save_duration_ms": 12.5}),
            ],
        )

    def test_kv_ec_coexistence_multiproc_skips_duplicate_exporter_and_shutdown(
        self,
    ):
        from ucm import observability as ucm_obs

        inline_cfg = {
            "consumers": {"multiproc": True, "vllm_connector": False},
            "counter": [
                {
                    "name": "ec_save_items_total",
                    "documentation": "EC saved items",
                    "vllm_connector_enabled": False,
                }
            ],
        }
        cfg = _make_test_config()
        cfg = ec.UCMECConfig(
            store_connector_name=cfg.store_connector_name,
            store_connector_config=cfg.store_connector_config,
            layout=cfg.layout,
            hash_meta=cfg.hash_meta,
            enable_epd_disaggregate=cfg.enable_epd_disaggregate,
            epd_timeout_ms=cfg.epd_timeout_ms,
            metrics_launch_config={"metrics_config": inline_cfg},
        )
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                served_model_name="qwen-vl", model="qwen-vl"
            ),
            ec_transfer_config=SimpleNamespace(engine_id="eng-pd0"),
            kv_transfer_config=SimpleNamespace(kv_connector="UCMConnector"),
        )
        connector = ec.UCMECConnector.__new__(ec.UCMECConnector)
        connector.config = cfg
        connector._worker_rank = "0"
        connector._scheduler = None
        connector._worker = None
        connector._connector_metadata = None
        with (
            patch.object(ec, "setup_ucm_metrics") as setup_mock,
            patch.object(ec, "PrometheusStatsLogger") as logger_cls,
        ):
            connector._setup_ec_metrics(vllm_config, ec.ECConnectorRole.WORKER)
        setup_mock.assert_called_once_with(inline_cfg)
        logger_cls.assert_not_called()
        self.assertIsNone(connector._stats_logger)
        connector.shutdown()

        # PrometheusStatsLogger preserves no-thread attribute on early return
        # while shutdown() remains safe.
        with patch.dict(
            ucm_obs._metric_mappings, {"existing": Mock()}, clear=False
        ):
            skipped_logger = ucm_obs.PrometheusStatsLogger(
                "qwen-vl", "eng-pd0_0", inline_cfg
            )
        self.assertFalse(hasattr(skipped_logger, "thread"))
        skipped_logger.shutdown()


@unittest.skipUnless(
    os.getenv("UCM_EPD_PROXY_URL"),
    "Set UCM_EPD_PROXY_URL for container EPD validation.",
)
class EPDEndToEndTest(unittest.TestCase):
    def test_image_request_and_reuse(self):
        from PIL import Image

        self.assertTrue(
            os.getenv("UCM_EPD_LOG_DIR"),
            "Set UCM_EPD_LOG_DIR with encoder.log, prefill-decode.log and proxy.log.",
        )
        logs = Path(os.environ["UCM_EPD_LOG_DIR"])
        paths = {
            name: logs / filename
            for name, filename in (
                ("encoder", "encoder.log"),
                ("decoder", "prefill-decode.log"),
                ("proxy", "proxy.log"),
            )
        }
        for path in paths.values():
            self.assertTrue(path.is_file(), f"Capture the service log at {path}.")
        run_id = uuid.uuid4().hex
        pixels = Image.new("RGB", (224, 224), color=(220, 30, 20))
        for index, value in enumerate(bytes.fromhex(run_id)):
            pixels.paste(
                (value, 255 - value, index * 15), (index * 14, 0, (index + 1) * 14, 14)
            )
        image = io.BytesIO()
        pixels.save(image, format="PNG")
        image_url = (
            "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()
        )
        payload = {
            "model": os.environ["UCM_EPD_MODEL"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Validation {run_id}, prefix 0."},
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": "Describe the image in one sentence."},
                    ],
                }
            ],
            "max_tokens": 32,
            "temperature": 0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        transferred = set()
        for attempt in range(3):
            with self.subTest(attempt=attempt):
                # A different prefix before the same image forces the second
                # request to exercise EC reuse even with KV prefix caching.
                payload["messages"][0]["content"][0][
                    "text"
                ] = f"Validation {run_id}, prefix {min(attempt, 1)}."
                offsets = {name: path.stat().st_size for name, path in paths.items()}
                request = urllib.request.Request(
                    os.environ["UCM_EPD_PROXY_URL"].rstrip("/")
                    + "/v1/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=600) as response:
                    result = json.load(response)
                self.assertTrue(result["choices"][0]["message"]["content"])
                self.assertGreater(result["usage"]["prompt_tokens"], 0)
                deadline = time.monotonic() + 5
                while True:
                    delta = {}
                    for name, path in paths.items():
                        self.assertGreaterEqual(
                            path.stat().st_size,
                            offsets[name],
                            "Log rotated during validation.",
                        )
                        with path.open("rb") as stream:
                            stream.seek(offsets[name])
                            delta[name] = stream.read().decode(
                                "utf-8", errors="replace"
                            )
                    saved = set(re.findall(r"EC dump item ([^: ]+):", delta["encoder"]))
                    loaded = set(
                        re.findall(r"EC load item ([^: ]+):", delta["decoder"])
                    )
                    ready = "as metadata references" in delta["proxy"]
                    if attempt == 0:
                        ready = ready and bool(saved & loaded)
                    else:
                        ready = (
                            ready
                            and bool(saved & transferred)
                            and bool(
                                re.search(
                                    r"EC cached saves: candidates=\d+, submitted=[1-9]",
                                    delta["encoder"],
                                )
                            )
                        )
                        if attempt == 1:
                            ready = (
                                ready and "EC local cache reuse:" in delta["decoder"]
                            )
                    if ready or time.monotonic() >= deadline:
                        break
                    time.sleep(0.05)
                self.assertIn("as metadata references", delta["proxy"])
                if attempt == 0:
                    transferred = saved & loaded
                    self.assertTrue(
                        transferred,
                        "This request must dump and load the same identifier.",
                    )
                else:
                    self.assertTrue(
                        saved & transferred, "Warm E must save this image again."
                    )
                    self.assertRegex(
                        delta["encoder"],
                        r"EC cached saves: candidates=\d+, submitted=[1-9]",
                    )
                    self.assertFalse(
                        loaded & transferred,
                        "Warm PD must reuse EC or KV without reloading this item.",
                    )
                    if attempt == 1:
                        self.assertIn("EC local cache reuse:", delta["decoder"])


@unittest.skipUnless(
    os.getenv("UCM_EPD_DELETE_REPRO_ROOT"),
    "Set UCM_EPD_DELETE_REPRO_ROOT for the destructive, isolated EPD repro.",
)
class EPDSharedStorageDeletionReproTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ["UCM_EPD_DELETE_REPRO_ROOT"]).resolve()
        marker = self.root / ".epd-delete-repro"
        self.assertEqual(marker.read_text(), os.environ["UCM_EPD_DELETE_REPRO_TOKEN"])
        self.backend = (self.root / "shared").resolve()
        self.assertEqual(self.backend.parent, self.root)
        config = yaml.safe_load((self.root / "epd.yaml").read_text())
        configured = config["ucm_ec_connector"]["ucm_connector_config"]
        self.assertEqual(Path(configured["storage_backends"]).resolve(), self.backend)
        self.logs = self.root / "logs"

    def payload(self):
        from PIL import Image

        image = io.BytesIO()
        Image.new("RGB", (224, 224), color=(30, 160, 210)).save(image, format="PNG")
        return {
            "model": os.environ["UCM_EPD_MODEL"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,"
                                + base64.b64encode(image.getvalue()).decode()
                            },
                        },
                        {"type": "text", "text": "Name the main color briefly."},
                    ],
                }
            ],
            "max_tokens": 8,
            "temperature": 0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def post(self, label):
        request = urllib.request.Request(
            os.environ["UCM_EPD_PROXY_URL"].rstrip("/") + "/v1/chat/completions",
            data=json.dumps(self.payload()).encode(),
            headers={"Content-Type": "application/json", "x-request-id": label},
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                status, body = response.status, json.load(response)
        except urllib.error.HTTPError as error:
            status, body = error.code, error.read().decode()
        result = {
            "status": status,
            "elapsed_s": time.monotonic() - started,
            "body": body,
        }
        (self.root / f"{label}.json").write_text(json.dumps(result, indent=2))
        print(label, "status=", status, "elapsed_s=", result["elapsed_s"], flush=True)
        return result

    def cache_files(self):
        files = []
        for path in self.backend.rglob("*"):
            if not path.is_file() or not re.fullmatch(r"[0-9a-f]{32}", path.name):
                continue
            self.assertFalse(path.is_symlink())
            self.assertTrue(path.resolve().is_relative_to(self.backend))
            files.append(path)
        return files

    def counters(self):
        return {
            "e_dump": (self.logs / "encoder.log").read_text().count("EC dump item "),
            "pd_load": (self.logs / "prefill-decode.log")
            .read_text()
            .count("EC load item "),
        }

    def test_delete_then_repeat_with_warm_pd(self):
        self.assertFalse(self.cache_files(), "Use a fresh, dedicated backend.")
        first = self.post("first")
        self.assertEqual(first["status"], 200, first)
        self.assertTrue(first["body"]["choices"][0]["message"]["content"])
        before = self.counters()
        self.assertGreater(before["e_dump"], 0)
        self.assertGreater(before["pd_load"], 0)
        files = self.cache_files()
        self.assertTrue(files, "No published EC file to delete.")
        deleted = [{"path": str(path), "bytes": path.stat().st_size} for path in files]
        for path in files:
            path.unlink()
        self.assertFalse(self.cache_files())
        second = self.post("second-warm-pd")
        after = self.counters()
        (self.root / "warm-observation.json").write_text(
            json.dumps({"deleted": deleted, "before": before, "after": after}, indent=2)
        )
        self.assertEqual(second["status"], 200, second)
        self.assertTrue(second["body"]["choices"][0]["message"]["content"])
        self.assertGreater(
            after["e_dump"], before["e_dump"], "Warm E must submit save."
        )
        self.assertEqual(after["pd_load"], before["pd_load"], "PD must reuse local EC.")
        self.assertFalse(
            self.cache_files(), "Cache2 READY unexpectedly rewrote backend."
        )

    def test_replay_after_pd_restart(self):
        self.assertTrue((self.root / "warm-observation.json").is_file())
        self.assertTrue((self.root / "pd-restarted.json").is_file())
        self.assertFalse(self.cache_files())
        before = self.counters()["e_dump"]
        result = self.post("third-cold-pd")
        self.assertEqual(result["status"], 500, result)
        self.assertIn(
            "Timed out waiting for encoder cache visibility",
            (self.logs / "prefill-decode.log").read_text(),
        )
        self.assertGreater(
            self.counters()["e_dump"], before, "Warm E must submit save."
        )
        self.assertFalse(self.cache_files())


if __name__ == "__main__":
    unittest.main()
