"""Controlled 6-scene diagnostic script for Gemini VLM -> VisualContextManager -> Groq LLM."""

from __future__ import annotations

import asyncio
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from dotenv import load_dotenv
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / ".env", override=False)

from app.inference.config import InferenceConfig  # noqa: E402
from app.inference.text_llm import OpenAICompatibleTextLLMProvider, TextLLMRequest  # noqa: E402
from app.inference.visual_context import VisualContextManager  # noqa: E402
from app.inference.vlm import PersistentGeminiVLMProvider  # noqa: E402
from app.session import SessionManager  # noqa: E402
from app.video.frame_buffer import VideoFrame  # noqa: E402


def _render_scene_jpeg(draw_fn) -> bytes:
    img = Image.new("RGB", (640, 480), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw_fn(draw)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


async def main() -> None:
    cfg = InferenceConfig.from_env()
    vlm = PersistentGeminiVLMProvider(cfg.vlm, limits=cfg.limits)
    llm = OpenAICompatibleTextLLMProvider(
        base_url=cfg.text_llm_base_url,
        api_key=cfg.text_llm_api_key,
        model=cfg.text_llm_model,
        timeout_s=cfg.text_llm_timeout_s,
        max_tokens=cfg.text_llm_max_tokens,
    )
    mgr = SessionManager(max_sessions=8)
    session = mgr.create_session()
    vctx = VisualContextManager(max_age_us=5_000_000)

    scenes = [
        ("1_red_object", lambda d: d.rectangle([200, 140, 440, 340], fill=(220, 30, 30)), "What color is the object?"),
        ("2_blue_object", lambda d: d.rectangle([200, 140, 440, 340], fill=(30, 80, 220)), "What color is the object?"),
        ("3_blue_to_red_circle", lambda d: d.ellipse([220, 140, 420, 340], fill=(220, 30, 30)), "What shape and color do you see now?"),
        ("4_hold_yellow_cup", lambda d: (d.rectangle([240, 160, 400, 340], fill=(235, 200, 30)), d.text((280, 230), "COFFEE", fill=(20, 20, 20))), "What object am I holding up?"),
        ("5_move_cup_right", lambda d: (d.rectangle([420, 160, 580, 340], fill=(235, 200, 30)), d.text((460, 230), "COFFEE", fill=(20, 20, 20))), "What changed in the scene?"),
        ("6_followup_same_scene", None, "What color is that object?"),
    ]

    seq = 0
    base_ts_us = 1_000_000
    history: list[tuple[str, str]] = []
    report_rows: list[dict[str, object]] = []

    try:
        for idx, (name, draw_fn, question) in enumerate(scenes):
            if draw_fn is not None:
                # Pace requests ~4.5s apart to avoid artificial 429 burst while testing real Gemini behavior
                if idx > 0:
                    await asyncio.sleep(4.5)
                jpeg_bytes = _render_scene_jpeg(draw_fn)
                capture_ts_us = base_ts_us + idx * 5_000_000
                rx_ns = time.perf_counter_ns()
                vf = VideoFrame(
                    sequence=seq,
                    timestamp_us=capture_ts_us,
                    width=640,
                    height=480,
                    encoding="jpeg",
                    payload=jpeg_bytes,
                )
                seq += 1
                session.ingest_video_frame(vf)

                # Invalidate old generation if scene changed (matches schedule_background_refresh)
                latest_entries = session.video_buffer.retained_entries()
                latest_entry = latest_entries[-1]
                if latest_entry.is_scene_change and vctx._latest is not None:
                    vctx._generation += 1
                    vctx._latest = None

                t_gem0 = time.perf_counter_ns()
                gem_err: str | None = None
                try:
                    entry = await vctx.refresh_now(
                        session,
                        vlm,
                        end_timestamp_us=capture_ts_us,
                        trigger="controlled_scene",
                    )
                except Exception as exc:
                    entry = None
                    gem_err = f"{type(exc).__name__}: {exc}"
                t_gem1 = time.perf_counter_ns()
                gem_ms = round((t_gem1 - t_gem0) / 1e6, 2)
                frame_age_ms = round((t_gem0 - rx_ns) / 1e6, 2)
            else:
                # Follow-up on same scene without new frame
                capture_ts_us = base_ts_us + (idx - 1) * 5_000_000 + 1_000_000
                latest_entry = session.video_buffer.retained_entries()[-1]
                gem_ms = 0.0
                gem_err = None
                frame_age_ms = None

            decision = vctx.evaluate_visual_freshness(reference_timestamp_us=capture_ts_us)
            llm_req = TextLLMRequest(
                session_id=session.session_id,
                turn_id=f"turn_{idx+1}",
                request_id=f"req_{idx+1}",
                transcript=question,
                visual_context_text=decision.entry.description if (decision.is_fresh and decision.entry) else None,
                visual_context_is_fresh=decision.is_fresh,
                visual_context_age_ms=decision.age_ms,
                history=tuple(history[-6:]),
            )
            sanitized_prompt = llm.build_user_prompt(llm_req)
            resp_parts: list[str] = []
            llm_err: str | None = None
            try:
                async for ch in llm.stream_response(llm_req):
                    if ch.delta:
                        resp_parts.append(ch.delta)
            except Exception as exc:
                llm_err = f"{type(exc).__name__}: {exc}"
            answer = "".join(resp_parts).strip()
            history.append(("user", question))
            if answer:
                history.append(("assistant", answer))

            report_rows.append(
                {
                    "scenario": name,
                    "question": question,
                    "frame_seq": latest_entry.frame.sequence,
                    "is_scene_change": latest_entry.is_scene_change,
                    "capture_ts_us": latest_entry.frame.timestamp_us,
                    "frame_age_at_gemini_ms": frame_age_ms,
                    "gemini_model": cfg.vlm.gemini_model,
                    "gemini_duration_ms": gem_ms,
                    "gemini_error": gem_err,
                    "gemini_output": decision.entry.description if decision.entry else None,
                    "visual_generation": decision.generation,
                    "visual_is_fresh": decision.is_fresh,
                    "visual_reason": decision.reason,
                    "sanitized_groq_prompt": sanitized_prompt,
                    "groq_answer": answer,
                    "groq_error": llm_err,
                }
            )
    finally:
        await vlm.aclose()
        await llm.aclose()
        mgr.delete_session(session.session_id)

    out_path = ROOT / "reports" / "debug_visual_pipeline.json"
    out_path.write_text(json.dumps(report_rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report_rows, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
