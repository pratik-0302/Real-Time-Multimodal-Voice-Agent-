"""Unit & reliability tests for ZaiVLMProvider (glm-4.6v-flash)."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import json

import httpx
from PIL import Image

from app.inference.config import ProviderConfigError, VLMConfig
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import MockTextLLMProvider
from app.inference.asr import MockASRProvider
from app.inference.tts import MockTTSProvider
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import (
    VLMError,
    VLMImageInput,
    VLMRequest,
    VLMTimeoutError,
    ZaiVLMProvider,
)
from app.session import SessionManager
from app.video.frame_buffer import VideoFrame


def _sample_image_bytes(fmt: str = "JPEG") -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), (210, 40, 40)).save(buf, format=fmt)
    return buf.getvalue()


def _make_vlm_request(encoding: str = "jpeg", cancel_event: asyncio.Event | None = None) -> VLMRequest:
    fmt = "PNG" if encoding == "png" else "JPEG"
    return VLMRequest(
        session_id="s_zai",
        turn_id="t_1",
        request_id="r_1",
        pcm_audio=b"\x00\x00" * 800,
        utterance_start_us=0,
        utterance_end_us=50_000,
        frames=(
            VLMImageInput(
                payload=_sample_image_bytes(fmt),
                encoding=encoding,  # type: ignore[arg-type]
                timestamp_us=10_000,
                is_scene_change=True,
            ),
        ),
        prompt_text="Describe the color.",
        cancel_event=cancel_event,
    )


def test_zai_config_validation_and_safe_redaction() -> None:
    cfg = VLMConfig(
        provider="zai",
        zai_api_key="zai_secret_value_123",
        zai_model="glm-4.6v-flash",
        zai_timeout_s=15.0,
    )
    safe = cfg.to_safe_dict()
    assert safe["provider"] == "zai"
    assert safe["zai_model"] == "glm-4.6v-flash"
    assert safe["has_zai_api_key"] is True
    assert "zai_secret_value_123" not in str(safe)
    assert "zai_secret_value_123" not in repr(cfg)

    try:
        VLMConfig(provider="zai", zai_api_key="   ")
        assert False, "Expected ProviderConfigError"
    except ProviderConfigError:
        pass


def test_zai_successful_image_understanding_and_payload_encoding() -> None:
    async def _run() -> None:
        captured: list[dict[str, object]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            captured.append(
                {
                    "url": str(request.url),
                    "auth": request.headers.get("authorization"),
                    "body": json.loads(request.content.decode("utf-8")),
                }
            )
            sse = (
                'data: {"choices":[{"delta":{"content":"A red "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"square."},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        cfg = VLMConfig(provider="zai", zai_api_key="zai_key_abc", zai_model="glm-4.6v-flash")
        provider = ZaiVLMProvider(cfg, client=client)
        try:
            for enc, expected_mime in (("jpeg", "image/jpeg"), ("png", "image/png")):
                req = _make_vlm_request(encoding=enc)
                chunks = [c async for c in provider.stream_response(req)]
                assert "".join(c.delta for c in chunks) == "A red square."
                assert chunks[-1].is_final is True
                assert chunks[-1].usage is not None
                assert chunks[-1].usage.total_tokens == 14

                sent = captured[-1]
                assert sent["url"] == "https://api.z.ai/api/paas/v4/chat/completions"
                assert sent["auth"] == "Bearer zai_key_abc"
                body = sent["body"]
                assert body["model"] == "glm-4.6v-flash"
                assert body["stream"] is True
                user_msg = body["messages"][-1]
                img_part = user_msg["content"][1]
                url_val = img_part["image_url"]["url"]
                assert url_val.startswith(f"data:{expected_mime};base64,")
                raw_b64 = url_val.split(",", 1)[1]
                assert base64.b64decode(raw_b64) == req.frames[0].payload
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_zai_http_429_bounded_retries_and_recovery() -> None:
    async def _run() -> None:
        calls = 0

        def _handler_recover(_req: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls < 2:
                return httpx.Response(429, headers={"retry-after": "0.01"}, json={"error": "rate limit"})
            return httpx.Response(
                200,
                content=b'data: {"choices":[{"delta":{"content":"Recovered."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )

        c1 = httpx.AsyncClient(transport=httpx.MockTransport(_handler_recover))
        p1 = ZaiVLMProvider(
            VLMConfig(provider="zai", zai_api_key="zai_k", zai_max_retries=2),
            client=c1,
        )
        chunks = [c async for c in p1.stream_response(_make_vlm_request())]
        await c1.aclose()
        assert calls == 2
        assert "".join(c.delta for c in chunks) == "Recovered."

        # Persistent 429 must stop after 1 + zai_max_retries = 3 attempts
        calls = 0

        def _handler_always_429(_req: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(429, headers={"retry-after": "0.01"}, json={"error": "rate limit"})

        c2 = httpx.AsyncClient(transport=httpx.MockTransport(_handler_always_429))
        p2 = ZaiVLMProvider(
            VLMConfig(provider="zai", zai_api_key="zai_secret_429", zai_max_retries=2),
            client=c2,
        )
        try:
            _ = [c async for c in p2.stream_response(_make_vlm_request())]
            assert False, "Expected VLMError on persistent 429"
        except VLMError as exc:
            assert "429" in str(exc)
            assert "zai_secret_429" not in str(exc)
        finally:
            await c2.aclose()
        assert calls == 3

    asyncio.run(_run())


def test_zai_auth_timeout_connection_malformed_and_empty_errors() -> None:
    async def _run() -> None:
        cases = [
            (httpx.Response(401, json={"error": {"message": "Invalid API key"}}), VLMError),
            (httpx.ReadTimeout("timed out"), VLMTimeoutError),
            (httpx.ConnectError("connection refused"), VLMError),
            (httpx.Response(200, content=b"data: {broken_json\n\n"), VLMError),
            (httpx.Response(200, content=b"data: [DONE]\n\n"), VLMError),
        ]
        for outcome, expected_cls in cases:
            def _handler(_req: httpx.Request, out: object = outcome) -> httpx.Response:
                if isinstance(out, Exception):
                    raise out
                return out  # type: ignore[return-value]

            c = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
            p = ZaiVLMProvider(
                VLMConfig(provider="zai", zai_api_key="zai_secret_never_leak", zai_max_retries=0),
                client=c,
            )
            try:
                _ = [c_chunk async for c_chunk in p.stream_response(_make_vlm_request())]
                assert False, f"Expected {expected_cls.__name__}"
            except expected_cls as exc:
                assert "zai_secret_never_leak" not in str(exc)
            finally:
                await c.aclose()

    asyncio.run(_run())


def test_zai_camera_toggle_cancellation_stale_protection_and_disconnect_cleanup() -> None:
    async def _run() -> None:
        api_calls = 0

        def _handler(_req: httpx.Request) -> httpx.Response:
            nonlocal api_calls
            api_calls += 1
            return httpx.Response(
                200,
                content=b'data: {"choices":[{"delta":{"content":"Blue square."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        vlm = ZaiVLMProvider(
            VLMConfig(provider="zai", zai_api_key="zai_test_key"),
            client=client,
        )
        mgr = SessionManager(max_sessions=4)
        sess = mgr.create_session()
        vctx = VisualContextManager()
        events: list[dict[str, object]] = []
        coord = TextFirstInferenceCoordinator(
            session=sess,
            asr_provider=MockASRProvider(),
            text_llm_provider=MockTextLLMProvider(),
            tts_provider=MockTTSProvider(),
            vlm_provider=vlm,
            dispatch_json=events.append,
            enqueue_binary_audio=lambda *_a: asyncio.sleep(0, result=True),  # type: ignore[arg-type]
            purge_turn_audio=lambda _seq: 0,
            visual_context=vctx,
        )
        coord.start()
        try:
            # Camera disabled: no API request on background refresh
            coord.set_camera_enabled(False)
            sess.ingest_video_frame(
                VideoFrame(0, 1_000_000, 64, 64, "jpeg", _sample_image_bytes("JPEG"))
            )
            assert vctx.schedule_background_refresh(sess, vlm) is False
            assert api_calls == 0

            # Camera re-enabled: VLM requests resume
            coord.set_camera_enabled(True)
            sess.ingest_video_frame(
                VideoFrame(1, 2_000_000, 64, 64, "jpeg", _sample_image_bytes("JPEG"))
            )
            assert vctx.schedule_background_refresh(sess, vlm) is True
            for _ in range(100):
                if vctx.latest is not None:
                    break
                await asyncio.sleep(0.01)
            assert api_calls == 1
            assert vctx.latest is not None and vctx.latest.description == "Blue square."

            # Stale response protection: old generation cannot overwrite newer generation
            old_gen = vctx.generation
            vctx.clear()  # advances generation
            assert (
                vctx.update_context(
                    "Stale description",
                    captured_timestamp_us=1_000_000,
                    frame_sequence=0,
                    generation=old_gen,
                )
                is False
            )
            assert vctx.latest is None

            # Cancellation aborts stream cleanly
            cancel_ev = asyncio.Event()
            cancel_ev.set()
            cancelled_out = [
                ch async for ch in vlm.stream_response(_make_vlm_request(cancel_event=cancel_ev))
            ]
            assert cancelled_out == []
        finally:
            await coord.stop()
            mgr.delete_session(sess.session_id)
            await client.aclose()

        assert mgr.active_count == 0

    asyncio.run(_run())


def test_zai_error_classification_distinguishes_overload_quota_and_auth() -> None:
    async def _run() -> None:
        from app.inference.visual_context import _classify_refresh_error

        # 1. Z.AI 429 code=1305 overload -> "overload" (not quota exhausted)
        def _overload(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                json={"error": {"code": "1305", "message": "The service may be temporarily overloaded"}},
            )

        c1 = httpx.AsyncClient(transport=httpx.MockTransport(_overload))
        p1 = ZaiVLMProvider(VLMConfig(provider="zai", zai_api_key="k1", zai_max_retries=0), client=c1)
        try:
            _ = [c async for c in p1.stream_response(_make_vlm_request())]
            assert False, "Expected VLMError"
        except VLMError as exc:
            assert _classify_refresh_error(exc) == "overload"
        finally:
            await c1.aclose()

        # 2. Z.AI 429 code=1113 quota -> "rate_limit"
        def _quota(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                json={"error": {"code": "1113", "message": "Insufficient balance or quota exhausted"}},
            )

        c2 = httpx.AsyncClient(transport=httpx.MockTransport(_quota))
        p2 = ZaiVLMProvider(VLMConfig(provider="zai", zai_api_key="k2", zai_max_retries=0), client=c2)
        try:
            _ = [c async for c in p2.stream_response(_make_vlm_request())]
            assert False, "Expected VLMError"
        except VLMError as exc:
            assert _classify_refresh_error(exc) == "rate_limit"
        finally:
            await c2.aclose()

        # 3. Z.AI 401 -> "auth_error"
        def _auth(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

        c3 = httpx.AsyncClient(transport=httpx.MockTransport(_auth))
        p3 = ZaiVLMProvider(VLMConfig(provider="zai", zai_api_key="k3", zai_max_retries=0), client=c3)
        try:
            _ = [c async for c in p3.stream_response(_make_vlm_request())]
            assert False, "Expected VLMError"
        except VLMError as exc:
            assert _classify_refresh_error(exc) == "auth_error"
        finally:
            await c3.aclose()

    asyncio.run(_run())
