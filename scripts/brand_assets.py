"""Produce ResolveAI's high-resolution mark, social card, and pipeline diagram."""

from PIL import Image, ImageDraw, ImageFont

from resolveai import ROOT

ASSETS = ROOT / "docs/assets"
INK = "#182a25"
GREEN = "#185d49"
MINT = "#ccecd6"
PAPER = "#f5f5ef"


def font(size, bold=False):
    return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    mark = Image.new("RGBA", (512, 512))
    draw = ImageDraw.Draw(mark)
    draw.rounded_rectangle((4, 4, 508, 508), radius=113, fill=GREEN)
    # Two cited lines converge into the check.
    draw.rounded_rectangle((107, 134, 304, 158), radius=12, fill=MINT)
    draw.rounded_rectangle((107, 203, 259, 227), radius=12, fill=MINT)
    draw.line(
        [(117, 306), (208, 382), (391, 192)], fill="white", width=33, joint="curve"
    )
    for x, y in [(117, 306), (391, 192)]:
        draw.ellipse((x - 16, y - 16, x + 16, y + 16), fill="white")
    mark.save(ASSETS / "logo.png")
    mark.resize((128, 128), Image.Resampling.LANCZOS).save(
        ROOT / "frontend/public/resolveai.png"
    )
    card = Image.new("RGB", (1200, 630), PAPER)
    draw = ImageDraw.Draw(card)
    card.paste(
        mark.resize((96, 96), Image.Resampling.LANCZOS),
        (68, 58),
        mark.resize((96, 96), Image.Resampling.LANCZOS),
    )
    draw.text((188, 66), "ResolveAI", font=font(63, True), fill=INK)
    draw.text((68, 211), "Technical support with", font=font(72, True), fill=INK)
    draw.text((68, 302), "evidence you can inspect", font=font(72, True), fill=GREEN)
    draw.line((68, 454, 1132, 454), fill="#b4c7b9", width=2)
    draw.text(
        (68, 487),
        "Retrieve documentation. Verify claims. Show the decision.",
        font=font(33),
        fill=INK,
    )
    card.save(ASSETS / "social-preview.png")
    card.save(ROOT / "frontend/public/social-preview.png")

    diagram = Image.new("RGB", (1200, 380), PAPER)
    draw = ImageDraw.Draw(diagram)
    draw.text((48, 34), "How ResolveAI handles a ticket", fill=INK, font=font(40, True))
    steps = [
        ("Retrieve", "BM25 · BGE · FAISS", "RRF + MiniLM"),
        ("Assess evidence", "XGBoost classifier", "One query rewrite"),
        ("Select response", "Local extraction", "Optional model routing"),
        ("Verify", "DeBERTa NLI", "Cite evidence or abstain"),
    ]
    for i, (title, line1, line2) in enumerate(steps):
        x = 48 + 280 * i
        draw.rounded_rectangle(
            (x, 125, x + 252, 288),
            radius=14,
            fill="#ffffff",
            outline="#b4c7b9",
            width=2,
        )
        draw.text((x + 16, 145), title, font=font(27, True), fill=GREEN)
        draw.text((x + 16, 200), line1, font=font(21), fill=INK)
        draw.text((x + 16, 233), line2, font=font(21), fill=INK)
        if i < 3:
            draw.line((x + 252, 206, x + 274, 206), width=2, fill=GREEN)
            draw.polygon([(x + 275, 206), (x + 268, 201), (x + 268, 211)], fill=GREEN)
    diagram.save(ASSETS / "architecture.png")


if __name__ == "__main__":
    main()
