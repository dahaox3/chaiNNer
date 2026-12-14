from __future__ import annotations

import hashlib
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import cv2
import numpy as np
import psutil
import pytest

from api import Aborted, NodeContext, Progress
from nodes.impl.native_png import NativePng, write_input_png
from nodes.impl.opencomic import pipeline as oc
from nodes.impl.opencomic.runtime import process_image


def steps(**changes):
    args: dict[str, Any] = {
        "width": 1000,
        "height": 1000,
        "artifact": oc.OFF,
        "artifact_param": None,
        "descreen": oc.OFF,
        "descreen_param": None,
        "keep": True,
        "min_size": 3,
        "upscale": oc.OFF,
        "upscale_param": None,
        "native": 2,
        "auto": False,
        "scale": 2,
        "max_mp": 2,
        "noise": 0,
        "tile": 0,
        "tta": False,
        "fp32": False,
    }
    return oc.steps_for(**(args | changes))


def pixels(result: np.ndarray | NativePng) -> np.ndarray:
    assert isinstance(result, np.ndarray)
    return result


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_native_input_png_is_exact_across_strips(tmp_path, channels):
    image = np.random.default_rng(108).random((405, 943, channels), dtype=np.float32)
    image[0, :255, 0] = (np.arange(255, dtype=np.float32) + 0.5) / 255
    image = image[:, ::-1]
    image.setflags(write=False)
    expected = np.rint(image[:, :, :3] * 255).astype(np.uint8)
    if channels == 1:
        expected = np.repeat(expected, 3, axis=2)
        image = image[:, :, 0]
    path = tmp_path / "input.png"
    write_input_png(path, image)
    data = path.read_bytes()
    assert NativePng.from_worker(data, 943, 405) is not None
    np.testing.assert_array_equal(
        cv2.imdecode(np.frombuffer(data, np.uint8), 1), expected
    )


def test_reader_order_mask_and_bypass():
    image = np.array([[0.123456]], np.float32)
    assert process_image(Mock(spec=NodeContext), image, *steps()) is image
    passes, factor = steps(descreen=oc.DESCREEN)
    assert factor == 1
    mask = passes[0]["keepBigHalftone"]
    assert mask == {
        "model": oc.MASK,
        "minSize": 3,
        "artifactRemoval": {"model": oc.ARTIFACT},
    }
    passes, factor = steps(
        artifact=oc.ARTIFACT, descreen=oc.DESCREEN, upscale=oc.UPSCALE
    )
    assert [p["model"] for p in passes] == [oc.ARTIFACT, oc.DESCREEN, oc.UPSCALE]
    assert "artifactRemoval" not in passes[1]["keepBigHalftone"]
    assert factor == 2
    assert "keepBigHalftone" not in steps(descreen=oc.DESCREEN, keep=False)[0][0]


def test_v4_halftone_mask_selects_its_own_weights():
    key = "opencomic-ai-descreen-mask-fast-v4"
    passes, _ = steps(descreen=oc.DESCREEN, mask_model=key)
    assert passes[0]["keepBigHalftone"]["model"] == key
    assert set(oc.MODELS["descreen-mask"][key]["files"]) <= oc.model_files(passes)
    with pytest.raises(ValueError, match="Unknown OpenComic halftone mask"):
        steps(descreen=oc.DESCREEN, mask_model="invalid")


def test_fast_v4_artifact_uses_fp32_for_that_stage():
    passes, _ = steps(
        artifact=oc.ARTIFACT_FAST_V4,
        descreen=oc.DESCREEN,
        upscale=oc.UPSCALE,
    )
    assert passes[0] == {"model": oc.ARTIFACT_FAST_V4, "fp32": True}
    assert all("fp32" not in stage for stage in passes[1:])


@pytest.mark.parametrize(
    "width,height,limit,auto,model,manual,factor",
    [
        (500, 500, 2, True, oc.UPSCALE, 2, 4),
        (1000, 1000, 2, True, oc.UPSCALE, 2, 3),
        (2000, 1000, 2, True, oc.UPSCALE, 4, 2),
        (2001, 1000, 2, False, oc.UPSCALE, 4, 1),
        (3000, 2000, 0, False, oc.UPSCALE, 3, 3),
        (500, 500, 2, False, "waifu2x-models-cunet", 8, 8),
        (1000, 1000, 2, False, "waifu2x-models-cunet", 3, 2),
    ],
)
def test_scale_gate(width, height, limit, auto, model, manual, factor):
    chain, actual = steps(
        width=width,
        height=height,
        max_mp=limit,
        auto=auto,
        upscale=model,
        scale=manual,
        descreen=oc.DESCREEN,
    )
    assert actual == factor
    assert len(chain) == (1 if factor == 1 else 2)


def test_catalog_and_custom_pair(tmp_path):
    for stage, models in oc.MODELS.items():
        assert models
        for key, model in models.items():
            assert set(model["files"]) <= oc.CATALOG["files"].keys()
            assert all(
                name.startswith(stage + "/")
                for name in oc.model_files([{"model": key}])
            )
    param = tmp_path / "custom.param"
    param.touch()
    with pytest.raises(ValueError, match="matching"):
        steps(upscale=oc.CUSTOM, upscale_param=param)
    weights = param.with_suffix(".bin")
    weights.write_bytes(b"one")
    args = {"upscale": oc.CUSTOM, "upscale_param": param, "native": 3}
    passes, scale = steps(**args)
    assert not oc.model_files(passes)
    assert scale == 3
    weights.write_bytes(b"different")
    assert passes[0]["model"] != steps(**args)[0][0]["model"]


def test_download_verification_and_retry(tmp_path, monkeypatch):
    data = b"correct"
    sha = hashlib.sha1(b"blob 7\x00" + data).hexdigest()
    monkeypatch.setitem(oc.CATALOG, "files", {"model.bin": [7, sha]})
    monkeypatch.setattr(oc, "model_files", lambda _: {"model.bin"})
    body = Mock()
    body.iter_content.side_effect = [[b"damaged"], [data], [data]]
    get = Mock(side_effect=lambda *a, **k: nullcontext(body))
    monkeypatch.setattr(oc.requests, "get", get)
    root = Path(tmp_path)
    run = lambda: oc.prepare_models(root, [], Progress.noop_progress())  # noqa: E731
    with pytest.raises(ValueError, match="incorrect"):
        run()
    assert not list(root.iterdir())
    run()
    run()
    assert get.call_count == 2
    path = root / "model.bin"
    path.write_bytes(b"broken")
    run()
    assert path.read_bytes() == data


@pytest.mark.skipif(
    not os.environ.get("CHAINNER_OPENCOMIC_GPU_TEST"),
    reason="Optional native Vulkan runtime",
)
def test_native_worker_reuse_cancel_and_alpha():
    ctx = Mock(spec=NodeContext)
    image = np.random.default_rng(42).random((95, 103, 4), dtype=np.float32)
    passes, scale = steps(descreen=oc.DESCREEN)
    try:
        output = pixels(process_image(ctx, image, passes, scale))
        np.testing.assert_array_equal(output[:, :, 3], image[:, :, 3])
        worker = ctx.add_cleanup.call_args.args[0].__self__
        proc = psutil.Process(worker.proc.pid)
        native = proc.children(recursive=True)
        assert native
        output = pixels(process_image(ctx, image[:, :, 0], passes, scale))
        assert output.shape == image.shape[:2]
        assert set(native) & set(proc.children(recursive=True))
        ctx.check_aborted.side_effect = Aborted()
        with pytest.raises(Aborted):
            process_image(ctx, np.tile(image, (8, 8, 1)), passes, scale)
        assert not psutil.wait_procs([proc, *native], timeout=5)[1]
    finally:
        for call in ctx.add_cleanup.call_args_list:
            call.args[0]()


@pytest.mark.skipif(
    not os.environ.get("CHAINNER_OPENCOMIC_GPU_TEST"),
    reason="Optional native Vulkan runtime",
)
def test_tta_changes_pixels_and_reuses_the_right_network():
    ctx = Mock(spec=NodeContext)
    image = np.random.default_rng(17).random((65, 97, 3), dtype=np.float32)
    off = steps(upscale=oc.UPSCALE)
    on = steps(upscale=oc.UPSCALE, tta=True)
    try:
        plain = pixels(process_image(ctx, image, *off))
        worker = ctx.add_cleanup.call_args.args[0].__self__
        proc = psutil.Process(worker.proc.pid)

        def native_networks():
            return [
                child
                for child in proc.children(recursive=True)
                if child.name().lower().removesuffix(".exe") == "upscayl-bin"
            ]

        original = native_networks()
        assert len(original) == 1 and "-x" not in original[0].cmdline()
        augmented = pixels(process_image(ctx, image, *on))
        networks = set(native_networks())
        assert len(networks) == 2
        assert any("-x" in child.cmdline() for child in networks)
        assert np.any(plain != augmented)
        np.testing.assert_array_equal(pixels(process_image(ctx, image, *on)), augmented)
        np.testing.assert_array_equal(pixels(process_image(ctx, image, *off)), plain)
        assert set(native_networks()) == networks
    finally:
        for call in ctx.add_cleanup.call_args_list:
            call.args[0]()


@pytest.mark.skipif(
    not os.environ.get("CHAINNER_OPENCOMIC_GPU_TEST"),
    reason="Optional native Vulkan runtime",
)
@pytest.mark.parametrize(
    ("height", "width"),
    [(175, 193), (37, 67)],
    ids=["multiple-tiles", "odd-winograd-border"],
)
def test_masked_gpu_restore_preserves_rgb_and_releases_on_switch(height, width):
    runtime = Path(
        os.environ.get(
            "CHAINNER_OPENCOMIC_RUNTIME",
            Path(oc.__file__).resolve().parents[4] / "opencomic-runtime",
        )
    )
    if not (runtime / "opencomic-halftone.exe").is_file():
        pytest.skip("Requires the Windows Vulkan halftone helper")
    ctx = Mock(spec=NodeContext)
    image = np.random.default_rng(35).random((height, width, 3), dtype=np.float32)
    pipeline = steps(
        artifact="opencomic-ai-artifact-removal-balanced-v4-preview",
        descreen="opencomic-ai-descreen-hard-balanced-v4-preview",
        mask_model="opencomic-ai-descreen-mask-fast-v4",
        upscale="opencomic-ai-upscale-balanced-v3",
        tile=128,
    )
    try:
        expected = pixels(process_image(ctx, image, *pipeline))
        worker = ctx.add_cleanup.call_args.args[0].__self__
        proc = psutil.Process(worker.proc.pid)
        result = pixels(process_image(ctx, image, *pipeline, combine_models=True))
        helper = [
            p for p in proc.children() if p.name().lower() == "opencomic-halftone.exe"
        ]
        assert len(helper) == 1
        np.testing.assert_array_equal(result, expected)
        ctx.execution_fingerprint = "reader"
        ctx.accepts_native_png = True
        encoded = process_image(ctx, image, *pipeline, combine_models=True)
        assert isinstance(encoded, NativePng)
        decoded = cv2.imdecode(np.frombuffer(encoded.data, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(decoded, np.rint(expected * 255).astype(np.uint8))
        # Switching back to the normal worker must restore pixel delivery.
        np.testing.assert_array_equal(
            pixels(process_image(ctx, image, *pipeline)), expected
        )
        assert not helper[0].is_running()
    finally:
        for call in ctx.add_cleanup.call_args_list:
            call.args[0]()
