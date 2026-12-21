#!/usr/bin/env python3
"""Record and render a synchronized live side-by-side speed comparison GIF:
SGLang Standard SD (left) vs. AcceptMoE (right) on a real GPU (e.g., 1x RTX 5090).

Every frame is driven strictly by timestamped streamed SSE text chunks captured
from live SGLang servers (interim token counters are estimated from chunk
progress; final token totals, elapsed times, and speedup come from server usage
records — no fast-forward or synthetic text).

Recommended single-GPU workflow (avoids GPU memory / PCIe contention on 1x RTX 5090):
  1) Start SGLang Standard SD (offload, X=48) on port 31070, then record:
       python demos/record_side_by_side_demo.py record \\
         --url http://127.0.0.1:31070 \\
         --label "SGLang Baseline (Standard SD)" \\
         --sublabel "Natural routing (offload, X=48)" \\
         --out outputs/demo_baseline_trace.json
  2) Stop baseline server, start AcceptMoE (offload, X=48) on port 31070, then record:
       python demos/record_side_by_side_demo.py record \\
         --url http://127.0.0.1:31070 \\
         --label "AcceptMoE (Ours)" \\
         --sublabel "Self-sizing + Residency Pruning (offload, X=48)" \\
         --out outputs/demo_acceptmoe_trace.json
  3) Synchronize both real traces at t=0 and render a 1.0x real-time GIF:
       python demos/record_side_by_side_demo.py render \\
         --baseline outputs/demo_baseline_trace.json \\
         --acceptmoe outputs/demo_acceptmoe_trace.json \\
         --out assets/demo_5090_side_by_side.gif

If you have two GPUs running both servers simultaneously, you can also run:
  python demos/record_side_by_side_demo.py live \\
    --baseline-url http://127.0.0.1:31070 \\
    --acceptmoe-url http://127.0.0.1:31071 \\
    --out assets/demo_5090_side_by_side.gif
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import time
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PROMPT = (
    "Write a concise, well-documented O(n) Python function "
    "longest_balanced_subarray(nums) that returns the length of the longest "
    "contiguous subarray with an equal number of even and odd integers, "
    "followed by two short assert self-tests."
)


def _detect_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    return "GPU"


def _load_font(size: int, bold: bool = False, mono: bool = False):
    from PIL import ImageFont
    candidates = []
    if mono:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ]
    else:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def stream_sglang_completion(
    base_url: str,
    prompt: str,
    *,
    max_tokens: int = 256,
    model: str = "default",
    warmup: bool = True,
) -> dict:
    """Stream one greedy completion from a live SGLang server and record real timestamps."""
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported SGLang server URL (must be http:// or https://): {base_url!r}")
    url = base_url.rstrip("/") + "/v1/chat/completions"

    def _run_once(content: str, limit: int) -> tuple[list[dict], float, int | None, str]:
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": int(limit),
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}
        )
        events: list[dict] = []
        reported_tokens: int | None = None
        served_model = model
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                if chunk.get("model"):
                    served_model = str(chunk["model"])
                usage = chunk.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    reported_tokens = int(usage["completion_tokens"])
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        events.append({
                            "t": round(time.perf_counter() - t0, 4),
                            "text": piece,
                        })
        elapsed = time.perf_counter() - t0
        return events, elapsed, reported_tokens, served_model

    if warmup:
        _run_once("Say ready.", 8)

    events, elapsed, reported_tokens, served_model = _run_once(prompt, max_tokens)
    if not events:
        raise RuntimeError(f"Received 0 streamed chunks from {url}")
    n_tokens = reported_tokens if reported_tokens is not None else len(events)
    return {
        "mode": "live_capture",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": _detect_gpu_name(),
        "served_model": served_model,
        "prompt": prompt,
        "max_tokens": int(max_tokens),
        "elapsed_s": round(elapsed, 4),
        "n_tokens": int(n_tokens),
        "tok_s": round(n_tokens / max(elapsed, 1e-6), 3),
        "token_count_source": "server_usage" if reported_tokens is not None else "sse_chunk_count",
        "events": events,
    }


def _wrap_lines(text: str, max_chars: int) -> list[str]:
    out: list[str] = []
    for raw in text.split("\n"):
        if not raw:
            out.append("")
            continue
        while len(raw) > max_chars:
            out.append(raw[:max_chars])
            raw = raw[max_chars:]
        out.append(raw)
    return out


def render_side_by_side_gif(
    baseline: dict,
    acceptmoe: dict,
    out_gif: Path,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    fps: int = 10,
    speed_scale: float = 1.0,
    hold_end_s: float = 2.6,
    width: int = 1200,
    height: int = 680,
) -> Path:
    """Render a crisp dark-IDE synchronized split-screen GIF from two live traces."""
    from PIL import Image, ImageDraw

    for name, arm in (("baseline", baseline), ("acceptmoe", acceptmoe)):
        if arm.get("mode") != "live_capture":
            raise ValueError(
                f"Refusing to render {name} trace with mode={arm.get('mode')!r}; "
                "only genuine live_capture traces are permitted."
            )
    if baseline.get("prompt") != acceptmoe.get("prompt"):
        raise ValueError("Baseline and AcceptMoE traces used different prompts.")

    font_title = _load_font(20, bold=True)
    font_sub = _load_font(13, bold=False)
    font_hdr = _load_font(16, bold=True)
    font_meta = _load_font(12, bold=False)
    font_stat = _load_font(14, bold=True, mono=True)
    font_code = _load_font(13, bold=False, mono=True)
    font_prompt = _load_font(13, bold=False)
    font_badge = _load_font(14, bold=True)
    font_foot = _load_font(11, bold=False)

    gpu = acceptmoe.get("gpu") or baseline.get("gpu") or "GPU"
    hdr_title = title or f"Live Physical Expert Offloading Capture on 1× {gpu}"
    hdr_sub = subtitle or (
        f"{acceptmoe.get('served_model', 'MoE + EAGLE-3')}  •  "
        f"Same prompt, greedy decoding, batch size 1  •  {speed_scale:.1f}× real-time"
    )
    footer = (
        f"Live SGLang capture ({speed_scale:.1f}× real-time) • "
        f"Baseline {baseline['tok_s']:.1f} tok/s vs AcceptMoE {acceptmoe['tok_s']:.1f} tok/s • "
        "Paper 12-pair offload mean: 2.06× (range 1.54×–2.99×)"
    )

    total_sim_s = max(float(baseline["elapsed_s"]), float(acceptmoe["elapsed_s"]))
    n_run_frames = max(2, int(math.ceil((total_sim_s / speed_scale) * fps)))

    BG = (13, 17, 23)
    CARD = (22, 27, 34)
    BORDER = (48, 54, 61)
    PROMPT_BG = (28, 33, 41)
    TEXT = (230, 237, 243)
    MUTED = (139, 148, 158)
    CODE_FG = (210, 224, 240)
    LEFT_COL = (241, 143, 122)
    RIGHT_COL = (79, 209, 197)
    DONE_BG = (20, 68, 58)
    DONE_BD = (79, 209, 197)

    speedup = float(acceptmoe["tok_s"]) / max(float(baseline["tok_s"]), 1e-6)

    def arm_state(arm: dict, sim_t: float) -> tuple[str, int, float, bool]:
        events = arm["events"]
        parts = []
        n_ev = 0
        for ev in events:
            if ev["t"] <= sim_t:
                parts.append(ev["text"])
                n_ev += 1
            else:
                break
        done = sim_t >= float(arm["elapsed_s"]) - 1e-6
        shown_t = float(arm["elapsed_s"]) if done else sim_t
        est_tok = int(arm["n_tokens"]) if done else int(round(int(arm["n_tokens"]) * n_ev / max(1, len(events))))
        return "".join(parts), est_tok, shown_t, done

    def draw_frame(sim_t: float, frame_idx: int):
        img = Image.new("RGB", (width, height), BG)
        draw = ImageDraw.Draw(img)

        draw.text((24, 14), hdr_title, fill=TEXT, font=font_title)
        draw.text((24, 41), hdr_sub, fill=MUTED, font=font_sub)

        pill_text = f"This prompt: {speedup:.2f}× Faster"
        pw = int(draw.textlength(pill_text, font=font_badge)) + 28
        draw.rounded_rectangle(
            [width - 24 - pw, 16, width - 24, 52],
            radius=10, fill=DONE_BG, outline=DONE_BD, width=2,
        )
        draw.text((width - 24 - pw + 14, 25), pill_text, fill=RIGHT_COL, font=font_badge)

        draw.rounded_rectangle(
            [24, 66, width - 24, 110],
            radius=8, fill=PROMPT_BG, outline=BORDER, width=1,
        )
        prompt_text = "Prompt:  " + baseline["prompt"]
        if len(prompt_text) > 128:
            prompt_text = prompt_text[:125] + "..."
        draw.text((38, 79), prompt_text, fill=(195, 208, 224), font=font_prompt)

        pane_top = 124
        pane_bottom = height - 38
        gap = 18
        pane_w = (width - 48 - gap) // 2
        panes = [
            (24, baseline, LEFT_COL, False),
            (24 + pane_w + gap, acceptmoe, RIGHT_COL, True),
        ]

        for x0, arm, accent, is_ours in panes:
            x1 = x0 + pane_w
            draw.rounded_rectangle(
                [x0, pane_top, x1, pane_bottom],
                radius=10, fill=CARD, outline=accent if is_ours else BORDER, width=2 if is_ours else 1,
            )
            label = arm.get("label") or ("AcceptMoE (Ours)" if is_ours else "SGLang Baseline (Standard SD)")
            sublabel = arm.get("sublabel") or (
                "Self-sizing + Residency Pruning (offload)" if is_ours else "Natural routing (offload)"
            )
            draw.text((x0 + 16, pane_top + 12), label, fill=accent, font=font_hdr)
            draw.text((x0 + 16, pane_top + 35), sublabel, fill=MUTED, font=font_meta)

            text_so_far, n_tok, shown_t, done = arm_state(arm, sim_t)
            frac = min(1.0, n_tok / max(1, int(arm["n_tokens"])))

            stat_y = pane_top + 58
            live_rate = float(arm["tok_s"]) if done else (n_tok / max(shown_t, 1e-3) if shown_t > 0.15 else 0.0)
            status_txt = f"DONE in {float(arm['elapsed_s']):.1f}s" if done else f"Streaming {shown_t:4.1f}s"
            draw.text(
                (x0 + 16, stat_y),
                f"{n_tok:3d}/{int(arm['n_tokens'])} tok  |  {live_rate:4.1f} tok/s  |  {status_txt}",
                fill=TEXT, font=font_stat,
            )

            pb_y0 = stat_y + 22
            pb_y1 = pb_y0 + 8
            draw.rounded_rectangle([x0 + 16, pb_y0, x1 - 16, pb_y1], radius=4, fill=(38, 45, 54))
            fill_w = int((pane_w - 32) * frac)
            if fill_w > 4:
                draw.rounded_rectangle([x0 + 16, pb_y0, x0 + 16 + fill_w, pb_y1], radius=4, fill=accent)

            div_y = pb_y1 + 10
            draw.line([(x0 + 14, div_y), (x1 - 14, div_y)], fill=BORDER, width=1)

            code_y = div_y + 10
            max_lines = 22
            lines = _wrap_lines(text_so_far, max_chars=66)
            if len(lines) > max_lines:
                lines = lines[-max_lines:]
            cursor = "" if done else ("█" if (frame_idx % 4) < 2 else " ")
            if lines:
                lines[-1] = lines[-1] + cursor
            else:
                lines = [cursor]
            for li, line in enumerate(lines):
                draw.text((x0 + 16, code_y + li * 17), line, fill=CODE_FG, font=font_code)

            if done:
                badge = (
                    f"FINISHED in {float(arm['elapsed_s']):.1f}s ({speedup:.2f}× faster)"
                    if is_ours else f"FINISHED in {float(arm['elapsed_s']):.1f}s"
                )
                bw = int(draw.textlength(badge, font=font_badge)) + 24
                bx0 = x1 - 16 - bw
                by0 = pane_bottom - 40
                draw.rounded_rectangle(
                    [bx0, by0, x1 - 16, pane_bottom - 12],
                    radius=7,
                    fill=DONE_BG if is_ours else (56, 40, 38),
                    outline=accent,
                    width=1,
                )
                draw.text((bx0 + 12, by0 + 6), badge, fill=accent, font=font_badge)

        draw.text((24, height - 25), footer, fill=MUTED, font=font_foot)
        return img

    frames = []
    durations: list[int] = []
    frame_ms = int(round(1000 / fps))
    for i in range(n_run_frames + 1):
        sim_t = min(total_sim_s, (i / fps) * speed_scale)
        frames.append(draw_frame(sim_t, i).quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        durations.append(frame_ms)
    last_frame = draw_frame(total_sim_s + 1.0, 0).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames.append(last_frame)
    durations.append(int(hold_end_s * 1000))

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out_gif


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record live SGLang traces on real GPU hardware and render a 1.0x real-time split-screen GIF."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("record", help="Record one live SGLang offload run into a JSON trace (ideal for 1x RTX 5090).")
    p_rec.add_argument("--url", required=True, help="Live SGLang URL, e.g. http://127.0.0.1:31070")
    p_rec.add_argument("--label", required=True, help="Pane label, e.g. 'SGLang Baseline (Standard SD)' or 'AcceptMoE (Ours)'")
    p_rec.add_argument("--sublabel", default="", help="Optional pane sublabel")
    p_rec.add_argument("--prompt", default=DEFAULT_PROMPT)
    p_rec.add_argument("--max-tokens", type=int, default=256)
    p_rec.add_argument("--model", default="default")
    p_rec.add_argument("--served-model", default="", help="Optional display name for the loaded checkpoint in trace metadata.")
    p_rec.add_argument("--no-warmup", action="store_true")
    p_rec.add_argument("--out", required=True, help="Output JSON trace path")

    p_ren = sub.add_parser("render", help="Render two recorded live traces synchronized at t=0 into a GIF.")
    p_ren.add_argument("--baseline", required=True, help="Baseline live trace JSON")
    p_ren.add_argument("--acceptmoe", required=True, help="AcceptMoE live trace JSON")
    p_ren.add_argument("--out", required=True, help="Output GIF path")
    p_ren.add_argument("--title", default=None)
    p_ren.add_argument("--subtitle", default=None)
    p_ren.add_argument("--fps", type=int, default=10)
    p_ren.add_argument("--speed-scale", type=float, default=1.0)

    p_live = sub.add_parser("live", help="Capture both live servers back-to-back and render immediately.")
    p_live.add_argument("--baseline-url", required=True)
    p_live.add_argument("--acceptmoe-url", required=True)
    p_live.add_argument("--prompt", default=DEFAULT_PROMPT)
    p_live.add_argument("--max-tokens", type=int, default=256)
    p_live.add_argument("--model", default="default")
    p_live.add_argument("--trace-dir", default=str(ROOT / "outputs" / "live_demo"))
    p_live.add_argument("--out", required=True)
    p_live.add_argument("--fps", type=int, default=10)
    p_live.add_argument("--speed-scale", type=float, default=1.0)

    args = parser.parse_args()

    if args.command == "record":
        trace = stream_sglang_completion(
            args.url,
            args.prompt,
            max_tokens=args.max_tokens,
            model=args.model,
            warmup=not args.no_warmup,
        )
        trace["label"] = args.label
        if args.served_model:
            trace["served_model"] = args.served_model
        if args.sublabel:
            trace["sublabel"] = args.sublabel
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
        print(
            f"Recorded live trace -> {out_path} "
            f"({trace['n_tokens']} tok in {trace['elapsed_s']:.2f}s = {trace['tok_s']:.1f} tok/s)"
        )
        return 0

    if args.command == "render":
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        acceptmoe = json.loads(Path(args.acceptmoe).read_text(encoding="utf-8"))
        out = render_side_by_side_gif(
            baseline,
            acceptmoe,
            Path(args.out),
            title=args.title,
            subtitle=args.subtitle,
            fps=args.fps,
            speed_scale=args.speed_scale,
        )
        print(f"Rendered live side-by-side GIF -> {out} ({out.stat().st_size / 1024:.1f} KiB)")
        return 0

    trace_dir = Path(args.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    print("Streaming live baseline SGLang server...")
    baseline = stream_sglang_completion(args.baseline_url, args.prompt, max_tokens=args.max_tokens, model=args.model)
    baseline["label"] = "SGLang Baseline (Standard SD)"
    (trace_dir / "baseline_trace.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    print(f"  Baseline: {baseline['n_tokens']} tok in {baseline['elapsed_s']:.2f}s ({baseline['tok_s']:.1f} tok/s)")

    print("Streaming live AcceptMoE SGLang server...")
    acceptmoe = stream_sglang_completion(args.acceptmoe_url, args.prompt, max_tokens=args.max_tokens, model=args.model)
    acceptmoe["label"] = "AcceptMoE (Ours)"
    (trace_dir / "acceptmoe_trace.json").write_text(json.dumps(acceptmoe, indent=2) + "\n", encoding="utf-8")
    print(f"  AcceptMoE: {acceptmoe['n_tokens']} tok in {acceptmoe['elapsed_s']:.2f}s ({acceptmoe['tok_s']:.1f} tok/s)")

    out = render_side_by_side_gif(
        baseline, acceptmoe, Path(args.out), fps=args.fps, speed_scale=args.speed_scale
    )
    print(f"Rendered live side-by-side GIF -> {out} ({out.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
