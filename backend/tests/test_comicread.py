"""Real loopback HTTP, cache and executor lifecycle regression tests."""

from __future__ import annotations

import asyncio
import importlib
import io
import socket
import struct
import threading
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from ipaddress import IPv4Interface
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import requests
from PIL import Image, ImageOps

from api import ExecutionOptions, InputId, NodeId, OutputId, SettingsParser, registry
from chain.cache import OutputCache
from chain.chain import Edge, EdgeSource, EdgeTarget, FunctionNode
from chain.json import parse_json
from chain.service import png_return_nodes, service_fingerprint
from events import EventQueue
from nodes.impl.comicread import (
    BridgeError,
    ImageCache,
    ImageService,
    _decode_pixels,
    decode_image,
    encode_image,
    lan_interface,
    return_image,
)
from nodes.impl.native_png import NativePng, get_native_png, remember_native_png
from process import (
    ExecutionId,
    Executor,
    RegularOutput,
    _ExecutorNodeContext,
    _IterationTimer,
)
from progress_controller import Aborted, ProgressController

TOKEN = "comicread-test-token-0123456789"


def image_bytes(value=0.4):
    return encode_image(np.full((9, 13, 3), value, np.float32))


def context(tmp_path):
    return _ExecutorNodeContext(
        ProgressController(),
        SettingsParser({}),
        tmp_path,
        execution_fingerprint="test-pipeline",
    )


@pytest.fixture
def service(tmp_path):
    instance = ImageService(
        0, TOKEN, tmp_path / "cache", 1024**2, "test-pipeline", context(tmp_path)
    )
    yield instance
    instance.close()


def api(service, route, method="GET", **kwargs):
    with requests.Session() as session:
        session.trust_env = False
        return session.request(
            method,
            f"http://127.0.0.1:{service.port}/v1{route}",
            headers={"Authorization": f"Bearer {TOKEN}"},
            timeout=3,
            **kwargs,
        )


def upload(service, data=None, identifier=None, priority=0):
    return api(
        service,
        "/jobs",
        "POST",
        files={
            "image": (
                "page.png",
                data if data is not None else image_bytes(),
                "image/png",
            )
        },
        data={"request_id": identifier or uuid.uuid4().hex, "priority": priority},
    )


def test_optional_lan_listener_reuses_local_work_and_keeps_the_token(
    tmp_path, monkeypatch
):
    assert str(lan_interface("192.168.1.2/24")) == "192.168.1.2/24"
    for address in ("0.0.0.0/0", "192.168.1.2/8", "8.8.8.8/24"):
        with pytest.raises(ValueError, match="private IPv4"):
            lan_interface(address)

    # Use two loopback addresses in CI. The launch configuration separately
    # checks that the opt-in address belongs to a private LAN.
    monkeypatch.setattr(
        socket, "getfqdn", Mock(side_effect=AssertionError("unexpected DNS lookup"))
    )
    service = ImageService(
        0,
        TOKEN,
        tmp_path / "cache",
        1024**2,
        "test-pipeline",
        context(tmp_path),
        lan=IPv4Interface("127.0.0.2/8"),
    )
    try:
        with requests.Session() as client:
            client.trust_env = False
            base = f"http://127.0.0.2:{service.port}/v1"
            local = f"http://127.0.0.1:{service.port}/v1"
            assert client.get(local + "/status", timeout=2).status_code == 401
            status = client.get(base + "/status", timeout=2)
            assert status.json() == api(service, "/status").json()
            assert "Access-Control-Allow-Origin" not in status.headers
            for headers in (
                {"Host": "unrelated.test"},
                {"Origin": "https://unrelated.test"},
            ):
                response = client.get(base + "/status", headers=headers, timeout=2)
                assert response.status_code == 403
                assert "Access-Control-Allow-Origin" not in response.headers
            origin = "chrome-extension://abcdefghijklmnop"
            preflight = client.options(
                base + "/jobs", headers={"Origin": origin}, timeout=2
            )
            assert preflight.headers["Access-Control-Allow-Origin"] == origin
            assert client.delete(base + "/cache", timeout=2).status_code == 403
            identifier = uuid.uuid4().hex
            submitted = client.post(
                base + "/jobs",
                params={"request_id": identifier},
                headers={"Content-Type": "application/octet-stream", "Origin": origin},
                data=image_bytes(),
                timeout=2,
            )
            assert submitted.json()["state"] == "queued"
            image, request_id = service.next_image()
            return_image(image, request_id)
            result = client.get(base + f"/jobs/{identifier}/result", timeout=2)
            assert result.content == image_bytes()
            shared = upload(service).json()
            assert shared["state"] == "ready"
            assert (
                api(service, f"/jobs/{shared['id']}/result").content == result.content
            )
            assert client.delete(base + f"/jobs/{identifier}", timeout=2).ok
            assert api(service, f"/jobs/{shared['id']}", "DELETE").ok
            cached = client.get(base + f"/cache/{shared['cache_ticket']}", timeout=2)
            assert cached.content == result.content
            assert not service.jobs
            assert upload(service).json()["cached"]
    finally:
        service.close()
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.2", service.port), timeout=0.2)


def test_http_auth_validation_and_roundtrip(service):
    with requests.Session() as session:
        session.trust_env = False
        assert (
            session.get(
                f"http://127.0.0.1:{service.port}/v1/status", timeout=2
            ).status_code
            == 401
        )
    assert api(service, "/status").json()["protocol"] == 1
    assert upload(service, b"not an image").status_code == 400
    assert not service.works
    response = upload(service)
    assert response.status_code == 200
    job = response.json()
    assert api(service, f"/jobs/{job['id']}/result").status_code == 409
    image, request_id = service.next_image()
    return_image(np.repeat(np.repeat(image, 2, axis=0), 2, axis=1), request_id)
    result = api(service, f"/jobs/{job['id']}/result")
    assert result.headers["Content-Type"] == "image/png"
    assert decode_image(result.content).shape == (18, 26, 3)
    assert upload(service).json()["state"] == "ready"


def test_alias_cancellation_priority_and_idempotency(service):
    identifier = uuid.uuid4().hex
    assert upload(service, identifier=identifier, priority=5).status_code == 200
    assert upload(service, identifier=identifier).json()["id"] == identifier
    alias = upload(service, priority=3).json()["id"]
    assert len(service.works) == 1
    assert api(service, f"/jobs/{identifier}", "DELETE").status_code == 200
    assert upload(service, identifier=identifier).status_code == 409
    current = upload(service, image_bytes(0.8), priority=0).json()["id"]
    assert (
        api(
            service, f"/jobs/{alias}/priority", "POST", json={"priority": 0}
        ).status_code
        == 200
    )
    image, request_id = service.next_image()
    assert image.mean() == pytest.approx(0.4, abs=0.01)
    return_image(image, request_id)
    assert api(service, f"/jobs/{alias}").json()["state"] == "ready"
    assert api(service, f"/jobs/{current}").json()["state"] == "queued"
    # Cancellation before a delayed upload must also prevent orphan GPU work.
    late_id = uuid.uuid4().hex
    assert api(service, f"/jobs/{late_id}", "DELETE").status_code == 200
    assert upload(service, image_bytes(0.9), late_id).status_code == 409


@pytest.mark.parametrize("cache_enabled", [True, False])
def test_ready_jobs_survive_memory_pressure_and_disk_eviction(
    service, monkeypatch, cache_enabled
):
    monkeypatch.setattr("nodes.impl.comicread.RESULT_MEMORY_LIMIT", 1)
    first_png = image_bytes(0.25)
    service.cache.limit = len(first_png) if cache_enabled else 0
    first = upload(service, first_png).json()["id"]
    alias = upload(service, first_png).json()["id"]
    image, request_id = service.next_image()
    return_image(image, request_id)
    spill = service.jobs[first].work.spill
    assert spill and not spill.closed
    # A second page can evict the first from the persistent LRU.
    second = upload(service, image_bytes(0.75)).json()["id"]
    image, request_id = service.next_image()
    return_image(image, request_id)
    assert api(service, "/status").status_code == 200
    assert api(service, f"/jobs/{first}/result").content == first_png
    assert api(service, f"/jobs/{first}", "DELETE").ok
    assert api(service, f"/jobs/{alias}/result").content == first_png
    assert api(service, f"/jobs/{second}/result").content == image_bytes(0.75)
    assert api(service, f"/jobs/{alias}", "DELETE").ok
    assert spill.closed


def test_binary_and_multipart_subscribers_share_inference(service):
    assert api(service, "/status").json()["binary_upload"]
    identifier = uuid.uuid4().hex
    with requests.Session() as client:
        client.trust_env = False
        res = client.post(
            f"http://127.0.0.1:{service.port}/v1/jobs",
            params={"request_id": identifier, "priority": 7},
            headers={
                "Content-Type": "application/octet-stream",
                "Authorization": f"Bearer {TOKEN}",
            },
            data=image_bytes(),
            timeout=3,
        )
    assert res.json()["id"] == identifier
    assert service.jobs[identifier].priority == 7
    alias = upload(service).json()["id"]
    assert service.jobs[alias].work is service.jobs[identifier].work
    image, request_id = service.next_image()
    return_image(image, request_id)
    assert api(service, f"/jobs/{identifier}/result").content == image_bytes()


def test_cache_ticket_survives_job_release_but_not_cache_clear(service):
    data = image_bytes()
    job = upload(service, data).json()
    assert "cache_ticket" not in job
    image, request_id = service.next_image()
    return_image(image, request_id)
    route = f"/jobs/{job['id']}"
    ready = api(service, route).json()
    ticket = ready["cache_ticket"]
    assert api(service, route).json()["cache_ticket"] == ticket
    assert api(service, route, "DELETE").ok
    assert not service.jobs and not service.works
    url = f"/cache/{ticket}"
    with requests.Session() as client:
        client.trust_env = False
        assert (
            client.get(
                f"http://127.0.0.1:{service.port}/v1{url}", timeout=2
            ).status_code
            == 401
        )
    result = api(service, url)
    assert result.content == data and result.headers["Content-Type"] == "image/png"
    assert not service.jobs and not service.works
    assert api(service, f"/cache/{uuid.uuid4().hex}").status_code == 404
    # No caller can address a stored PNG by its file name.
    assert api(service, f"/cache/{request_id.split(':')[1]}").status_code == 404
    assert api(service, "/cache", "DELETE").ok
    assert api(service, url).status_code == 404


def test_cache_ticket_bound_eviction_and_disk_hits(service, monkeypatch):
    monkeypatch.setattr("nodes.impl.comicread.MAX_CACHE_TICKETS", 2)
    data = image_bytes(0.25)
    service.cache.limit = len(data)
    first = upload(service, data).json()["id"]
    image, request_id = service.next_image()
    return_image(image, request_id)
    first_ticket = api(service, f"/jobs/{first}").json()["cache_ticket"]
    assert api(service, f"/jobs/{first}", "DELETE").ok
    hit = None
    for _ in range(2):
        hit = upload(service, data).json()
        assert hit["cached"]
        assert api(service, f"/jobs/{hit['id']}", "DELETE").ok
    assert api(service, f"/cache/{first_ticket}").status_code == 404
    assert hit is not None
    route = f"/cache/{hit['cache_ticket']}"
    assert api(service, route).content == data
    service.cache.put("a" * 64, data)
    assert api(service, route).status_code == 404
    service.cache.limit = 0
    job = upload(service, image_bytes(0.5)).json()
    image, request_id = service.next_image()
    return_image(image, request_id)
    assert "cache_ticket" not in api(service, f"/jobs/{job['id']}").json()


def test_cache_index_overwrite_restart_and_external_deletion(tmp_path):
    cache = ImageCache(tmp_path, 9)
    a, b, c = "a" * 64, "b" * 64, "c" * 64
    cache.put(a, b"large")
    cache.put(a, b"a")
    cache.put(b, b"bbbb")
    assert cache.get(a) == b"a"
    cache = ImageCache(tmp_path, 9)
    cache.put(c, b"ccccc")
    assert cache.get(b) is None
    assert cache.get(a) == b"a"
    (tmp_path / f"{c}.png").unlink()
    cache.put(b, b"bbbb")
    assert cache.total_size == 5


def test_preload_decode_does_not_block_foreground_or_cancellation(service, monkeypatch):
    from nodes.impl import comicread

    slow, visible = image_bytes(0.1), image_bytes(0.9)
    started, release = threading.Event(), threading.Event()

    def decode(data):
        if data == slow:
            started.set()
            assert release.wait(6)
        return _decode_pixels(data)

    monkeypatch.setattr(comicread, "_decode_pixels", decode)
    identifier = uuid.uuid4().hex
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(upload, service, slow, identifier, 3)
        try:
            assert started.wait(2)
            assert api(service, "/status").json()["queued"] == 1
            assert api(service, "/cache", "DELETE").status_code == 409
            assert upload(service, visible).status_code == 200
            image, request = pool.submit(service.next_image).result(timeout=2)
            np.testing.assert_array_equal(image, decode_image(visible))
            return_image(image, request)
            assert api(service, f"/jobs/{identifier}", "DELETE").status_code == 200
        finally:
            release.set()
        assert pending.result().status_code == 409
    assert api(service, "/status").json()["queued"] == 0
    assert len(service.works) == 1


@pytest.mark.parametrize("valid", [True, False])
def test_concurrent_uploads_share_decode_and_validation(service, monkeypatch, valid):
    from nodes.impl import comicread

    started, release = threading.Event(), threading.Event()
    calls = []

    def decode(data):
        calls.append(data)
        started.set()
        assert release.wait(6)
        return _decode_pixels(data)

    monkeypatch.setattr(comicread, "_decode_pixels", decode)
    data = image_bytes() if valid else b"invalid"
    with ThreadPoolExecutor() as pool:
        first = pool.submit(upload, service, data, uuid.uuid4().hex, 3)
        try:
            assert started.wait(2)
            second = pool.submit(upload, service, data)
            with service.condition:
                assert service.condition.wait_for(lambda: len(service.jobs) == 2, 2)
                assert not second.done()
        finally:
            release.set()
        assert (
            first.result().status_code
            == second.result().status_code
            == (200 if valid else 400)
        )
    assert calls == [data]
    assert len(service.works) == (1 if valid else 0)
    assert len(service.jobs) == (2 if valid else 0)


def test_queue_bound_and_clear(service):
    for i in range(8):
        assert upload(service, image_bytes(i / 10)).status_code == 200
    assert upload(service, image_bytes(0.99)).status_code == 429
    assert api(service, "/cache", "DELETE").status_code == 409
    for job in list(service.jobs):
        api(service, f"/jobs/{job}", "DELETE")
    assert api(service, "/cache", "DELETE").status_code == 200


def test_visible_pages_have_reserved_queue_slots(service):
    # Background clients can fill six slots, while another client is reading.
    for i in range(6):
        assert upload(service, image_bytes(i / 10), priority=2).status_code == 200
    assert upload(service, image_bytes(0.6), priority=1).status_code == 429
    # Another subscription to queued content doesn't consume a slot.
    assert upload(service, image_bytes(0.2), priority=1).status_code == 200
    first = upload(service, image_bytes(0.7)).json()
    second = upload(service, image_bytes(0.8)).json()
    assert first["state"] == second["state"] == "queued"
    assert upload(service, image_bytes(0.9)).status_code == 429

    image, request_id = service.next_image()
    assert request_id.endswith(service.jobs[first["id"]].work.key)
    return_image(image, request_id)
    assert api(service, f"/jobs/{first['id']}/result").content == image_bytes(0.7)


def test_waiting_for_job_state_wakes_on_changes(service, monkeypatch):
    assert api(service, "/status").json()["wait_for_state"] is True
    route = f"/jobs/{upload(service).json()['id']}"
    entered = threading.Event()
    original_wait = service.condition.wait_for

    def track_wait(*args, **kwargs):
        entered.set()
        return original_wait(*args, **kwargs)

    monkeypatch.setattr(service.condition, "wait_for", track_wait)
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(api, service, f"{route}?wait_while=queued")
        assert entered.wait(1) and not waiting.done()
        image, request_id = service.next_image()
        assert waiting.result(timeout=1).json()["state"] == "processing"

        entered.clear()
        waiting = pool.submit(api, service, f"{route}?wait_while=processing")
        assert entered.wait(1) and not waiting.done()
        return_image(image, request_id)
        assert waiting.result(timeout=1).json()["state"] == "ready"

        queued_route = f"/jobs/{upload(service, image_bytes(0.2)).json()['id']}"
        entered.clear()
        waiting = pool.submit(api, service, f"{queued_route}?wait_while=queued")
        assert entered.wait(1) and not waiting.done()
        assert api(service, queued_route, "DELETE").status_code == 200
        assert waiting.result(timeout=1).json()["state"] == "cancelled"


def test_disk_cache_restarts_and_profile_invalidation(service, tmp_path):
    upload(service)
    image, request_id = service.next_image()
    return_image(image, request_id)
    cache_path = service.cache.directory
    service.close()
    second = ImageService(
        0, TOKEN, cache_path, 1024**2, "test-pipeline", context(tmp_path)
    )
    try:
        assert upload(second).json()["cached"] is True
    finally:
        second.close()
    third = ImageService(
        0, TOKEN, cache_path, 1024**2, "different-model-or-scale", context(tmp_path)
    )
    try:
        assert upload(third).json()["state"] == "queued"
    finally:
        third.close()


def test_cache_lru_and_clear_only_own_files(tmp_path):
    cache = ImageCache(tmp_path, 10)
    unrelated = tmp_path / "my-picture.png"
    unrelated.write_bytes(b"preserve")
    cache.put("a" * 64, b"aaaa")
    cache.put("b" * 64, b"bbbb")
    assert cache.get("a" * 64) == b"aaaa"
    cache.put("c" * 64, b"cccc")
    assert cache.get("a" * 64) is not None
    assert cache.get("b" * 64) is None
    cache.clear()
    assert unrelated.read_bytes() == b"preserve"


def test_alpha_and_color_roundtrip():
    image = np.array([[[0.1, 0.2, 0.8, 0.4]]], np.float32)
    np.testing.assert_allclose(decode_image(encode_image(image)), image, atol=1 / 255)
    with pytest.raises(BridgeError):
        decode_image(b"broken")


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_encode_matches_clipping_and_round_to_even(channels):
    values = np.arange(255, dtype=np.float32) + 0.5
    values /= 255
    boundaries = np.concatenate(
        [values, np.nextafter(values, -np.inf), np.nextafter(values, np.inf)]
    )
    image = np.tile(boundaries.reshape(15, 51, 1), (1, 1, channels))
    for sample in (image, image * 2 - 0.25, image.astype(np.float64), image[::-1]):
        expected = np.rint(np.clip(sample, 0, 1) * 255).astype(np.uint8)
        sample.setflags(write=False)
        assert encode_image(sample) == cv2.imencode(".png", expected)[1].tobytes()
    for value in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            encode_image(np.full((1, 2, channels), value, np.float32))


@pytest.mark.parametrize("channels", [3, 4])
def test_grayscale_strip_boundaries_preserve_tolerance_and_ignore_alpha(channels):
    from packages.chaiNNer_standard.image_utility.miscellaneous.is_grayscale import (
        is_grayscale_node,
    )

    image = np.full((287, 1024, channels), 128 / 255, np.float32)
    if channels == 4:
        image[:, :, 3] = 0
    image[-1, -1, 1] = 108 / 255
    image[-1, -1, 2] = 148 / 255
    assert is_grayscale_node(image, 20)
    assert not is_grayscale_node(image, 19)
    image[0, 0, 2] = 149 / 255
    assert not is_grayscale_node(image, 20)
    assert is_grayscale_node(image[:, :, 0])


@pytest.mark.parametrize("kind", ["rgb", "rotated", "palette", "grayscale"])
def test_queued_pixels_match_oriented_graph_input(service, kind):
    # The corners distinguish rotations and RGB/BGR, and alpha is not premultiplied.
    pixels = np.arange(60, dtype=np.uint8).reshape(4, 5, 3) * 4
    source = Image.fromarray(pixels)
    options = {}
    if kind == "rotated":
        exif = Image.Exif()
        exif[274] = 6
        options["exif"] = exif
    elif kind == "palette":
        source = source.convert("P", palette=Image.Palette.ADAPTIVE)
        options["transparency"] = 0
    elif kind == "grayscale":
        source = source.convert("L")
    buf = io.BytesIO()
    source.save(buf, format="PNG", **options)
    data = buf.getvalue()
    with Image.open(io.BytesIO(data)) as decoded:
        reference = ImageOps.exif_transpose(decoded).convert(
            "RGBA" if kind == "palette" else "RGB"
        )
        channels = [2, 1, 0, 3] if kind == "palette" else [2, 1, 0]
        expected = np.array(reference)[:, :, channels].astype(np.float32) / 255
    job = service.submit(data, uuid.uuid4().hex, 0)
    queued = service.jobs[job["id"]].work.image
    assert queued is not None and queued.nbytes == expected.size
    result, _ = service.next_image()
    assert result.dtype == np.float32 and result.flags.c_contiguous
    np.testing.assert_array_equal(result, expected)


def png_with_chunk(png, kind, payload):
    chunk = kind + payload
    return (
        png[:33]
        + struct.pack(">I", len(payload))
        + chunk
        + struct.pack(">I", zlib.crc32(chunk))
        + png[33:]
    )


def test_native_png_is_returned_for_its_read_only_rgb_image(service):
    job = upload(service).json()["id"]
    image, request_id = service.next_image()
    png = encode_image(image)
    native = png_with_chunk(png, b"gAMA", struct.pack(">I", 45455))
    native = png_with_chunk(native, b"sRGB", b"\0")
    image.setflags(write=False)
    remember_native_png(image, native)
    return_image(image, request_id)
    result = api(service, f"/jobs/{job}/result")
    assert result.headers["Content-Type"] == "image/png"
    assert result.content == native and result.content != png

    job = upload(service, image_bytes(0.6)).json()["id"]
    image, request_id = service.next_image()
    image.setflags(write=False)
    remember_native_png(image, encode_image(image))
    result_image = 1 - image
    return_image(result_image, request_id)
    assert api(service, f"/jobs/{job}/result").content == encode_image(result_image)


def test_native_png_lookup_rejects_changed_layout_and_color_metadata():
    data = image_bytes()
    image = decode_image(data)
    image.setflags(write=False)
    remember_native_png(image, png_with_chunk(data, b"gAMA", struct.pack(">I", 100000)))
    assert get_native_png(image) is None
    remember_native_png(image, data)
    assert get_native_png(image) == data
    assert get_native_png(image[:, ::-1]) is None
    image.shape = (13, 9, 3)
    assert get_native_png(image) is None


def test_native_result_checks_size_color_and_checksums():
    png = image_bytes()
    assert NativePng.from_worker(png, 13, 9) == NativePng(13, 9, png)
    assert NativePng.from_worker(png, 9, 13) is None
    assert NativePng.from_worker(png[:-5], 13, 9) is None
    assert NativePng.from_worker(png_with_chunk(png, b"tRNS", bytes(6)), 13, 9) is None
    for index in (31, png.index(b"IDAT") + 4, len(png) - 1):
        damaged = bytearray(png)
        damaged[index] ^= 1
        assert NativePng.from_worker(bytes(damaged), 13, 9) is None


def test_encoded_return_uses_the_same_metadata_cache_and_delivery(service, monkeypatch):
    model = importlib.import_module(
        "packages.chaiNNer_standard.image.opencomic.opencomic_ai"
    )
    sender = importlib.import_module("packages.chaiNNer_standard.image.io.return_image")
    data = image_bytes()
    job = upload(service, data).json()["id"]
    pixels, request_id = service.next_image()
    png = NativePng.from_worker(data, 13, 9)
    output = model.OpenComicOutput()
    assert output.get_broadcast_data(png) == output.get_broadcast_data(pixels)
    assert output.get_broadcast_type(png) == output.get_broadcast_type(pixels)
    assert sender.ReturnImageInput().enforce(output.enforce(png)) is png
    monkeypatch.setattr(
        "nodes.impl.comicread.encode_image", Mock(side_effect=AssertionError)
    )
    sender.return_image_node(png, request_id)
    assert api(service, f"/jobs/{job}/result").content == data
    assert api(service, f"/jobs/{job}", "DELETE").ok
    assert upload(service, data).json()["cached"]


def test_stream_timing_is_bounded():
    timer = _IterationTimer(ProgressController(), streaming=True)
    for _ in range(1000):
        timer.add()
    assert timer.iterations == 1000
    assert len(timer.times) == 100


@pytest.fixture
def service_chain(tmp_path, monkeypatch):
    receiver = importlib.import_module(
        "packages.chaiNNer_standard.image.io.receive_image"
    )
    sender = importlib.import_module("packages.chaiNNer_standard.image.io.return_image")
    for data in receiver.io_group.nodes:
        monkeypatch.setitem(registry.nodes, data.schema_id, (data, receiver.io_group))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    chain = parse_json(
        [
            {
                "id": NodeId("receive"),
                "schemaId": "chainner:image:receive_image",
                "nodeType": "generator",
                "parent": None,
                "inputs": [
                    {"type": "value", "value": value}
                    for value in (port, TOKEN, str(tmp_path / "cache"), 1)
                ],
            },
            {
                "id": NodeId("return"),
                "schemaId": "chainner:image:return_image",
                "nodeType": "regularNode",
                "parent": None,
                "inputs": [
                    {"type": "edge", "id": NodeId("receive"), "index": index}
                    for index in (0, 1)
                ],
            },
        ]
    )
    return chain, port, sender


async def wait_until_listening(port):
    for _ in range(50):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                return
        except OSError:
            await asyncio.sleep(0.02)
    raise AssertionError("Service did not start")


@pytest.mark.asyncio
async def test_executor_wait_pause_stop_and_port_release(
    service_chain, tmp_path, monkeypatch
):
    chain, port, _ = service_chain
    receiver = importlib.import_module(
        "packages.chaiNNer_standard.image.io.receive_image"
    )
    factory = Mock(wraps=receiver.ImageService)
    monkeypatch.setattr(receiver, "ImageService", factory)
    pool = ThreadPoolExecutor(max_workers=2)
    executor = Executor(
        ExecutionId("comicread-test"),
        chain,
        False,
        ExecutionOptions({}),
        asyncio.get_running_loop(),
        EventQueue(),
        pool,
        tmp_path,
        parent_cache=OutputCache(static_data={NodeId("return"): RegularOutput([])}),
    )
    task = asyncio.create_task(executor.run())
    try:
        await wait_until_listening(port)
        executor.pause()

        # Pausing must not hold the service lock or block status requests.
        address = SimpleNamespace(port=port)
        response = await asyncio.to_thread(api, address, "/status")
        assert response.json()["paused"] is True
        executor.resume()
        job = await asyncio.to_thread(upload, address)
        for _ in range(50):
            state = await asyncio.to_thread(api, address, f"/jobs/{job.json()['id']}")
            if state.json()["state"] == "ready":
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("The submitted image did not reach Return Image.")
        assert factory.call_count == 1
        executor.kill()
        with pytest.raises(Aborted):
            await asyncio.wait_for(task, 2)
        replacement = ImageService(
            port, TOKEN, tmp_path / "other", 0, "test", context(tmp_path)
        )
        replacement.close()
    finally:
        executor.kill()
        if not task.done():
            await asyncio.gather(task, return_exceptions=True)
        pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_downstream_failure_closes_listener(service_chain, tmp_path, monkeypatch):
    chain, port, sender = service_chain

    def fail(_image, _request_id):
        raise RuntimeError("simulated inference failure")

    monkeypatch.setattr(sender, "return_image", fail)
    with ThreadPoolExecutor(max_workers=2) as pool:
        executor = Executor(
            ExecutionId("comicread-error"),
            chain,
            False,
            ExecutionOptions({}),
            asyncio.get_running_loop(),
            EventQueue(),
            pool,
            tmp_path,
        )
        task = asyncio.create_task(executor.run())
        try:
            await wait_until_listening(port)

            address = SimpleNamespace(port=port)
            await asyncio.to_thread(upload, address)
            with pytest.raises(Exception, match="simulated inference failure"):
                await asyncio.wait_for(task, 3)
            with (
                pytest.raises(OSError),
                socket.create_connection(("127.0.0.1", port), timeout=0.2),
            ):
                pass
        finally:
            executor.kill()
            if not task.done():
                await asyncio.gather(task, return_exceptions=True)


def test_only_exclusive_direct_or_conditional_outputs_stay_encoded(
    service_chain, monkeypatch
):
    chain, _, sender = service_chain
    chain.remove_edge(chain.edge_to("return", 0))

    def node(name, schema):
        data = replace(chain.nodes["return"].data, schema_id=schema, side_effects=False)
        monkeypatch.setitem(registry.nodes, schema, (data, sender.io_group))
        chain.add_node(FunctionNode(NodeId(name), schema))

    def connect(source, target, slot=0):
        chain.add_edge(
            Edge(EdgeSource(source, OutputId(0)), EdgeTarget(target, InputId(slot)))
        )

    node("model", "chainner:image:opencomic_ai")
    node("condition", "chainner:utility:conditional")
    node("edit", "test:edit")
    connect("receive", "model")
    connect("model", "return")
    assert png_return_nodes(chain) == {"model"}
    chain.remove_edge(chain.edge_to("return", 0))
    connect("model", "condition", 1)
    connect("receive", "condition", 2)
    connect("condition", "return")
    assert png_return_nodes(chain) == {"model"}
    connect("condition", "edit")
    assert not png_return_nodes(chain)
    chain.remove_edge(chain.edge_to("edit", 0))
    connect("model", "edit")
    assert not png_return_nodes(chain)
    chain.remove_edge(chain.edge_to("condition", 1))
    connect("edit", "condition", 1)
    assert not png_return_nodes(chain)


def test_workflow_identity_and_missing_return(service_chain):
    chain, _, _ = service_chain
    first = service_fingerprint(chain, ExecutionOptions({}))
    assert first == service_fingerprint(chain, ExecutionOptions({}))
    chain.inputs.inputs["receive"][3] = 2
    assert first != service_fingerprint(chain, ExecutionOptions({}))
    chain.remove_node("return")
    with pytest.raises(ValueError, match="exactly one"):
        service_fingerprint(chain, ExecutionOptions({}))


def test_model_file_and_precision_invalidate_identity(
    service_chain, tmp_path, monkeypatch
):
    from nodes.properties.inputs import PthFileInput

    chain, _, sender = service_chain
    model = tmp_path / "model.pth"
    model.write_bytes(b"weights-v1")
    data = replace(
        chain.nodes["return"].data,
        schema_id="test:comicread_file",
        inputs=[PthFileInput().with_id(0)],
        side_effects=False,
    )
    monkeypatch.setitem(registry.nodes, data.schema_id, (data, sender.io_group))
    node = FunctionNode(NodeId("file"), data.schema_id)
    chain.add_node(node)
    chain.inputs.set(node.id, data.inputs[0].id, str(model))
    original = service_fingerprint(chain, ExecutionOptions({}))
    assert original != service_fingerprint(
        chain, ExecutionOptions({"chaiNNer_standard": {"precision": "fp16"}})
    )
    model.write_bytes(b"different-weights-v2")
    assert original != service_fingerprint(chain, ExecutionOptions({}))


def test_port_conflict_does_not_close_existing_listener(service, tmp_path):
    with pytest.raises(OSError):
        ImageService(
            service.port,
            TOKEN,
            tmp_path / "second-cache",
            0,
            "other",
            context(tmp_path),
        )
    assert api(service, "/status").status_code == 200
