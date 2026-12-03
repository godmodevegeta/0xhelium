"""Browser smoke test for the live Playground against a running Studio release."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import websockets
from ui_checks import Page, button, launch, nav


async def check(base: str, out: Path) -> None:
    active_shoves = "[...document.querySelectorAll('.playground-shoves button:not(:disabled)')]"
    proc, ws_url = launch(1440, 900, 9355)
    try:
        async with websockets.connect(ws_url, max_size=2**28) as ws:
            page = Page(ws)
            await page.call("Page.enable")
            await page.call(
                "Page.addScriptToEvaluateOnNewDocument",
                source="""(() => {
                  window.apiRequests = [];
                  const fetchOriginal = window.fetch.bind(window);
                  window.fetch = (input, init) => {
                    const url = new URL(input?.url ?? input, window.location.href);
                    if (url.pathname.startsWith('/api/')) window.apiRequests.push(url.pathname);
                    return fetchOriginal(input, init);
                  };
                })();""",
            )
            for width, height in ((1440, 900), (390, 844)):
                await page.size(width, height)
                await page.call("Page.navigate", url=base + "/?tab=playground")
                await page.until("Boolean(document.querySelector('nav.nav'))", 60)
                await page.until(f"Boolean({nav('Playground')})", 20)
                await page.until(f"Boolean({button('Walk')})", 90)
                await page.until("document.querySelector('main canvas') !== null", 30)
                await page.until(
                    "document.querySelector('.playground-time')?.textContent.includes('0.00')"
                )
                assert await page.eval("document.documentElement.scrollWidth <= innerWidth")
                assert await page.eval(
                    f"({button('v0 baseline')}).getAttribute('aria-pressed') === 'true'"
                )
                await page.shot(out / f"playground-{width}.png")
                await page.eval("window.apiRequests.length = 0")
                await page.click(button("Walk"))
                await page.until(f"Boolean({button('Pause')})")
                await page.until(
                    "parseFloat(document.querySelector('.playground-time')?.textContent) >= 0.2"
                )
                await page.click(
                    f"{active_shoves}.find(b => b.textContent.endsWith('Shove right'))"
                )
                await page.click(button("v1 promoted"))
                await page.until(f"Boolean({button('Walk')})")
                assert await page.eval(
                    f"({button('v1 promoted')}).getAttribute('aria-pressed') === 'true'"
                )
                await page.click(button("Walk"))
                await page.until(f"Boolean({button('Pause')})")
                await page.eval(
                    f"{active_shoves}.find(b => b.textContent.endsWith('Shove left')).focus()"
                )
                await page.key("Enter", "Enter", 13)
                await page.click(button("Reset"))
                await page.until(f"Boolean({button('Walk')})")
                assert await page.eval(
                    "parseFloat(document.querySelector('.playground-time')?.textContent) === 0"
                )
                assert await page.eval("window.apiRequests") == []

                await page.eval(
                    "window.oldPlaygroundCanvas = document.querySelector('main canvas')"
                )
                await page.click(nav("Results"))
                await page.until("!window.oldPlaygroundCanvas.isConnected")
                await page.click(nav("Playground"))
                await page.until(f"Boolean({button('Walk')})", 90)
                assert await page.eval("!window.oldPlaygroundCanvas.isConnected")
                assert await page.eval(
                    f"({button('v0 baseline')}).getAttribute('aria-pressed') === 'true'"
                )
                print(
                    f"{width}×{height} Playground controls, section cleanup, and offline physics passed."
                )

            await page.call(
                "Page.addScriptToEvaluateOnNewDocument",
                source="""(() => {
                  const fetchOriginal = window.fetch.bind(window);
                  window.fetch = (input, init) => {
                    const url = new URL(input?.url ?? input, window.location.href);
                    if (url.pathname.endsWith('.wasm')) return Promise.resolve(new Response(null, {status: 404}));
                    return fetchOriginal(input, init);
                  };
                })();""",
            )
            await page.call(
                "Page.navigate", url=base + "/?tab=playground&simulation-test=unavailable"
            )
            fallback = button("Open hardening example")
            await page.until(f"Boolean({fallback})", 90)
            await page.click(fallback)
            await page.until(
                "document.querySelector('nav [aria-current=page]')?.textContent.includes('Harden')"
            )
            print("An unavailable WASM module falls back to recorded hardening.")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, default=Path("runs/playground/browser"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(check(args.base.rstrip("/"), args.out))


if __name__ == "__main__":
    main()
