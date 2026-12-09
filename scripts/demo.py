"""Record a captioned tour of the running local app using actual browser screenshots."""

import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from resolveai import ROOT


def main():
    temp = ROOT / "data/tour"
    temp.mkdir(exist_ok=True)
    captions = [
        (
            "Support workspace",
            "Enter the product, error and version. The local demonstration retrieves IBM technical support passages.",
        ),
        (
            "Investigate the ticket",
            "The pipeline ranks documentation and checks whether the retrieved evidence is sufficient.",
        ),
        (
            "Review the result",
            "An independent verifier compares the candidate statement with its cited passage. Technical applicability still needs review.",
        ),
        (
            "Evidence explorer",
            "Inspect the exact passages returned for this ticket. Each identifier includes its starting word offset.",
        ),
        (
            "Routing inspector",
            "Follow retrieval, evidence evaluation and verification. Archived router probabilities are displayed for comparison.",
        ),
        (
            "Retrieval experiments",
            "Compare BM25, dense search, rank fusion and reranking on the same frozen internal test questions.",
        ),
        (
            "Routing experiments",
            "Compare coverage and adherence. Replay costs use illustrative units. Recorded outcomes come from archived generations.",
        ),
        (
            "Monitoring",
            "Inspect completed requests and latency in this server session. No hosted model is needed for the local tour.",
        ),
    ]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(
            viewport={"width": 1280, "height": 720}, device_scale_factor=1
        )
        page.goto("http://127.0.0.1:8765")

        def shot(i):
            page.screenshot(path=str(temp / f"{i}.png"))

        shot(0)
        page.get_by_role("button", name="Use example ticket").click()
        shot(1)
        with page.expect_response(
            lambda r: r.url.endswith("/api/support"), timeout=180000
        ) as response:
            page.get_by_role("button", name="Investigate ticket").click()
        assert response.value.status == 200
        page.locator("article").first.wait_for()
        page.locator("article").first.scroll_into_view_if_needed()
        shot(2)
        for i, name in [
            (3, "Evidence explorer"),
            (4, "Routing inspector"),
            (5, "Experiments"),
            (7, "Monitoring"),
        ]:
            page.get_by_role("button", name=name, exact=True).click()
            page.get_by_role("heading", name=name, exact=True).wait_for()
            page.wait_for_timeout(400)
            shot(i)
            if i == 5:
                page.get_by_role(
                    "heading", name="Routing replay"
                ).scroll_into_view_if_needed()
                shot(6)
        page.set_viewport_size({"width": 390, "height": 844})
        page.get_by_role("button", name="Support workspace").click()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        browser.close()
    for i, (title, caption) in enumerate(captions):
        canvas = Image.new("RGB", (1280, 850), "#203654")
        canvas.paste(Image.open(temp / f"{i}.png"), (0, 0))
        draw = ImageDraw.Draw(canvas)
        titlefont = ImageFont.truetype("segoeuib.ttf", 26)
        body = ImageFont.truetype("segoeui.ttf", 19)
        import textwrap

        draw.text((32, 730), title, font=titlefont, fill="white")
        draw.multiline_text(
            (32, 770), "\n".join(textwrap.wrap(caption, 116)), font=body, fill="#daebf4"
        )
        canvas.save(temp / f"frame{i}.png")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "1/15",
            "-i",
            str(temp / "frame%d.png"),
            "-vf",
            "fps=12,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(ROOT / "reports/demo.mp4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
