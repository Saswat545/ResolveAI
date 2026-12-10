"""Capture and render the ResolveAI portfolio demo from the running workbench."""

import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from resolveai import ROOT

ASSETS = ROOT / "docs/assets"
FRAMES = ROOT / "data/portfolio-video"
CAPTIONS = [
    "Technical support with traceable evidence",
    "Investigate a technical-support ticket",
    "Read the response and its citation",
    "Inspect the retrieved documentation",
    "Compare real experiments on held-out tickets",
]


def main():
    FRAMES.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto("http://127.0.0.1:8765")
        page.get_by_role("heading", name="Support workspace", exact=True).wait_for()
        assert page.locator(".brand img").evaluate(
            "(image) => image.complete && image.naturalWidth > 0"
        )
        page.screenshot(path=str(ASSETS / "workspace.png"))
        page.get_by_role("button", name="Use example ticket").click()
        page.screenshot(path=str(FRAMES / "ticket.png"))
        with page.expect_response(
            lambda r: r.url.endswith("/api/support"), timeout=90000
        ) as response:
            page.get_by_role("button", name="Investigate ticket").click()
        assert response.value.ok
        result = page.locator("article").first
        result.wait_for()
        result.scroll_into_view_if_needed()
        page.screenshot(path=str(ASSETS / "ticket-result.png"))
        nav = page.get_by_role("navigation", name="Workspace")
        for name, file in (
            ("Evidence explorer", "evidence"),
            ("Experiments", "experiments"),
        ):
            nav.get_by_role("button", name=name, exact=True).click()
            page.locator("article").first.wait_for()
            page.evaluate("window.scrollTo(0, 0)")
            page.screenshot(path=str(ASSETS / f"{file}.png"))
        page.set_viewport_size({"width": 390, "height": 844})
        for tab in (
            "Support workspace",
            "Evidence explorer",
            "Routing inspector",
            "Experiments",
            "Monitoring",
        ):
            nav.get_by_role("button", name=tab, exact=True).click()
            page.get_by_role("heading", name=tab, exact=True).wait_for()
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            ), tab
        browser.close()

    frames = [
        ASSETS / "social-preview.png",
        FRAMES / "ticket.png",
        ASSETS / "ticket-result.png",
        ASSETS / "evidence.png",
        ASSETS / "experiments.png",
    ]
    for i, (frame, caption) in enumerate(zip(frames, CAPTIONS, strict=True)):
        canvas = Image.new("RGB", (1920, 1080), "#182a25")
        shot = Image.open(frame).convert("RGB")
        shot.thumbnail((1810, 933), Image.Resampling.LANCZOS)
        canvas.paste(shot, ((1920 - shot.width) // 2, (970 - shot.height) // 2))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (80, 991),
            caption,
            font=ImageFont.truetype("segoeuib.ttf", 37),
            fill="#f5f5ef",
        )
        canvas.save(FRAMES / f"scene{i}.png")

    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "1/4",
            "-i",
            str(FRAMES / "scene%d.png"),
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.045*sin(2*PI*110*t)*(0.4+0.6*sin(PI*t)^6)+0.01*sin(2*PI*164.81*t):s=48000:d=20",
            "-vf",
            "fps=30,format=yuv420p,fade=in:0:10,fade=out:585:15",
            "-af",
            "afade=in:d=0.5,afade=out:st=18.5:d=1.5",
            "-t",
            "20",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(ASSETS / "resolveai-demo.mp4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
