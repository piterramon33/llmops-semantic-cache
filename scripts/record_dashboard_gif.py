"""Record docs/dashboard.gif: the dashboard filling up under simulated traffic.

Runs fully offline: fakeredis instead of Redis, the hashing embedder instead of OpenAI, and stubs
with realistic latency and token counts instead of Claude and the Haiku hit check. Prices are the
configured Claude Opus 5.5 and Haiku 5.5 rates, so the dollar figures are what that traffic would
have cost. The traffic includes the cases the dashboard labels: exact repeats, verified rewordings,
a close match the check rejects (benefits vs drawbacks) and a burst of identical requests.

    pip install -r requirements-dev.txt playwright pillow
    python scripts/record_dashboard_gif.py              # uses your installed Chrome
    python scripts/record_dashboard_gif.py --browser chromium   # after `playwright install chromium`
"""

from __future__ import annotations

import argparse
import asyncio
import io
import random
import sys
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fakeredis  # noqa: E402
import httpx  # noqa: E402
import uvicorn  # noqa: E402
from PIL import Image  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

from app.cache import Pricing, SemanticCache  # noqa: E402
from app.embeddings import HashingEmbedder  # noqa: E402
from app.llm import LLMResult  # noqa: E402
from app.main import create_app  # noqa: E402
from app.store import RedisStore  # noqa: E402
from app.vector_index import VectorIndex  # noqa: E402
from app.verifier import Verdict  # noqa: E402

PORT = 8766
BASE = f"http://127.0.0.1:{PORT}"
TOPICS = [
    "reset my password", "refund policy for damaged orders", "shipping times to Spain",
    "cancel my subscription", "difference between FAISS and HNSW", "pricing of the pro plan",
    "export my invoices as CSV", "change the email on my account",
]
TEMPLATES = ["How do I {}?", "how do i {}", "How can I {}?", "Tell me about the {}", "tell me about the {} please"]
# Scripted moments, by request number: a reworded question the check accepts, one it rejects
# (the hashing embedder scores benefits vs drawbacks at 0.90, above the threshold, much as real
# embeddings scored 0.931), and four identical new questions sent at the same moment.
SCRIPTED = {
    13: "What are the benefits of the pro plan?",
    17: "what are the benefits of the pro plan please",
    21: "What are the drawbacks of the pro plan?",
    27: ("burst", "How do I rotate my API key?", 4),
}
FILLER = {"how", "do", "i", "can", "tell", "me", "about", "the", "please", "what", "are", "of", "a"}


def content_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) - FILLER


class StubVerifier:
    """Stands in for the Haiku check: says yes only when both questions ask about the same things.

    Rewordings from TEMPLATES pass; benefits vs drawbacks, or two different topics that the
    embedder happens to score as close, are rejected.
    """

    model = "claude-haiku-5-5"

    async def verify(self, new_prompt, cached_prompt, cached_response):
        await asyncio.sleep(random.uniform(0.3, 0.6))
        same = content_words(new_prompt) == content_words(cached_prompt)
        return Verdict(same_answer=same, input_tokens=random.randint(350, 900), output_tokens=random.randint(25, 60))


class StubModel:
    """Stands in for Claude: sleeps like a real call and reports plausible token usage."""

    model = "claude-opus-5-5"

    async def complete(self, system, messages):
        await asyncio.sleep(random.uniform(0.9, 2.2))
        return LLMResult("(stub answer)", self.model, "end_turn",
                         input_tokens=random.randint(600, 2400), output_tokens=random.randint(300, 1100))


def start_server() -> uvicorn.Server:
    embedder = HashingEmbedder()
    cache = SemanticCache(
        embedder=embedder, index=VectorIndex(embedder.dim),
        store=RedisStore(fakeredis.FakeAsyncRedis(), "demo"), llm=StubModel(),
        pricing=Pricing(4.0, 20.0, 0.0, verify_input_per_mtok=0.10, verify_output_per_mtok=0.50),
        threshold=0.75, verifier=StubVerifier(),
    )
    server = uvicorn.Server(uvicorn.Config(create_app(cache, api_key=""), host="127.0.0.1", port=PORT, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        try:
            httpx.get(f"{BASE}/healthz", timeout=1)
            return server
        except httpx.HTTPError:
            time.sleep(0.2)
    raise RuntimeError("demo server did not start")


def prompts(n: int, seed: int = 11) -> list:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        pool = TOPICS[: min(len(TOPICS), 2 + i // 4)]  # new topics keep arriving, so misses keep happening
        out.append(SCRIPTED.get(i) or rng.choice(TEMPLATES).format(rng.choice(pool)))
    return out


def send(client: httpx.Client, item) -> None:
    if isinstance(item, tuple):  # a burst: identical requests released together, as separate connections
        _, prompt, copies = item
        barrier = threading.Barrier(copies)

        def one(_):
            barrier.wait()
            httpx.post(f"{BASE}/v1/chat", json={"prompt": prompt}, timeout=30)

        with ThreadPoolExecutor(copies) as pool:
            list(pool.map(one, range(copies)))
    else:
        client.post("/v1/chat", json={"prompt": item})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", default="chrome", help="'chrome', 'msedge' (installed) or 'chromium' (bundled)")
    parser.add_argument("--requests", type=int, default=36)
    parser.add_argument("--out", default=str(ROOT / "docs" / "dashboard.gif"))
    args = parser.parse_args()

    random.seed(5)
    server = start_server()
    width, height = 1100, 820
    frames: list[tuple[Image.Image, int]] = []

    with sync_playwright() as pw, httpx.Client(base_url=BASE, timeout=30) as client:
        launch = {} if args.browser == "chromium" else {"channel": args.browser}
        browser = pw.chromium.launch(**launch)
        page = browser.new_page(viewport={"width": width, "height": 1000}, color_scheme="dark", locale="en-US")
        page.goto(f"{BASE}/dashboard")
        page.wait_for_timeout(600)

        def snap(ms: int) -> None:
            png = page.screenshot(clip={"x": 0, "y": 0, "width": width, "height": height})
            frames.append((Image.open(io.BytesIO(png)).convert("RGB"), ms))

        snap(1200)
        for item in prompts(args.requests):
            send(client, item)
            page.evaluate("() => refresh()")
            snap(380)

        # Hold on the finished dashboard, then show tooltips: savings, the rejected close match,
        # and a request that shared an in-flight answer.
        snap(1800)
        box = page.locator("#savings").bounding_box()
        page.mouse.move(box["x"] + box["width"] * 0.8, box["y"] + box["height"] / 2)
        page.wait_for_timeout(300)  # let the tooltip finish fading in
        snap(2200)
        for find in ("e => e.verification === 'rejected'", "e => e.coalesced"):
            # Bars are drawn oldest first, each with a transparent hover target in the same order.
            i = page.evaluate(f"() => last.events.slice().reverse().findIndex({find})")
            box = page.locator('#latency rect[fill="transparent"]').nth(i).bounding_box()
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] * 0.85)
            page.wait_for_timeout(300)
            snap(2400)
        browser.close()

    server.should_exit = True

    # One shared palette keeps colours stable across frames and the file small.
    palette = frames[-3][0].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    images = [img.quantize(palette=palette, dither=Image.Dither.NONE) for img, _ in frames]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=[ms for _, ms in frames],
                   loop=0, optimize=True, disposal=1)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB, {len(images)} frames)")


if __name__ == "__main__":
    main()
