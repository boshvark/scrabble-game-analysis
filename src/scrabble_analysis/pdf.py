"""PDF page rendering and image input helpers."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import List, Optional, Sequence

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".tiff"})

_SWIFT_RENDER_SCRIPT = """
import Foundation
import PDFKit
import AppKit

let args = CommandLine.arguments
guard args.count >= 4 else {
    fputs("Usage: render <pdf> <out_dir> <dpi> [page_numbers...]\\n", stderr)
    exit(1)
}
let pdfURL = URL(fileURLWithPath: args[1])
let outDir = URL(fileURLWithPath: args[2])
let dpi = Double(args[3]) ?? 150.0
let requested = args.count > 4 ? Set(args[4...].compactMap { Int($0) }) : nil

guard let doc = PDFDocument(url: pdfURL) else {
    fputs("Failed to open PDF: \\(pdfURL.path)\\n", stderr)
    exit(1)
}

for idx in 0..<doc.pageCount {
    let pageNum = idx + 1
    if let req = requested, !req.contains(pageNum) {
        continue
    }
    guard let page = doc.page(at: idx) else { continue }
    let bounds = page.bounds(for: .mediaBox)
    let rawScale = CGFloat(dpi / 72.0)
    let maxDim: CGFloat = 2000.0
    let maxSide = max(bounds.width * rawScale, bounds.height * rawScale)
    let scale = maxSide > maxDim ? rawScale * (maxDim / maxSide) : rawScale
    let width = Int(bounds.width * scale)
    let height = Int(bounds.height * scale)
    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: width,
        pixelsHigh: height,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    ) else { continue }
    NSGraphicsContext.saveGraphicsState()
    if let ctx = NSGraphicsContext(bitmapImageRep: rep) {
        NSGraphicsContext.current = ctx
        NSColor.white.setFill()
        NSRect(x: 0, y: 0, width: width, height: height).fill()
        let cg = ctx.cgContext
        cg.scaleBy(x: scale, y: scale)
        page.draw(with: .mediaBox, to: cg)
    }
    NSGraphicsContext.restoreGraphicsState()
    if let jpeg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.85]) {
        let filename = String(format: "page_%03d.jpg", pageNum)
        let outURL = outDir.appendingPathComponent(filename)
        try? jpeg.write(to: outURL)
        print(outURL.path)
    }
}
"""


def render_pdf_pages(
    pdf_path: Path,
    output_dir: Path,
    *,
    dpi: int = 150,
    pages: Optional[Sequence[int]] = None,
) -> List[Path]:
    """Render PDF pages to PNG files using PyMuPDF when installed or macOS PDFKit."""
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prefer PyMuPDF when available for cross-platform speed.
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(pdf_path))
        page_filter = set(pages) if pages is not None else None
        rendered: List[Path] = []
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        for idx in range(len(doc)):
            page_num = idx + 1
            if page_filter is not None and page_num not in page_filter:
                continue
            pix = doc[idx].get_pixmap(matrix=matrix)
            out_file = output_dir / f"page_{page_num:03d}.png"
            pix.save(str(out_file))
            rendered.append(out_file)
        return rendered
    except ImportError:
        pass

    # Fall back to macOS built-in PDFKit via swift when PyMuPDF is not installed.
    if shutil.which("swift") is None:
        raise RuntimeError(
            "Rendering PDFs requires either PyMuPDF ('pip install pymupdf') or macOS swift/PDFKit."
        )

    with tempfile.NamedTemporaryFile("w", suffix=".swift", delete=False) as script_file:
        script_file.write(_SWIFT_RENDER_SCRIPT)
        script_path = Path(script_file.name)

    try:
        cmd = ["swift", str(script_path), str(pdf_path), str(output_dir), str(dpi)]
        if pages is not None:
            cmd.extend(str(p) for p in pages)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return [Path(line.strip()) for line in proc.stdout.splitlines() if line.strip()]
    finally:
        script_path.unlink(missing_ok=True)


def prepare_input_images(
    input_path: Path,
    work_dir: Path,
    *,
    dpi: int = 150,
    pages: Optional[Sequence[int]] = None,
) -> List[Path]:
    """Return a list of image paths from either a PDF document or a single image file."""
    input_path = Path(input_path)
    suffix = input_path.suffix.lower()
    if suffix == ".pdf":
        return render_pdf_pages(input_path, work_dir, dpi=dpi, pages=pages)
    if suffix in IMAGE_EXTENSIONS:
        return [input_path]
    raise ValueError(f"Unsupported input file type: {input_path.suffix!r}")
