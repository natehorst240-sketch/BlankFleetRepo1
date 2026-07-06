"""Handwriting OCR engine backed by the standalone Go neural network.

The rest of this app already does its job well; the genuinely hard part is
reading *handwritten* logbook entries, which PaddleOCR (tuned for printed text)
struggles with. This module routes that one task to the dependency-free Go
recognizer in ``handwriting/`` — a trained neural net shipped as a single static
binary, no LLM and no Python ML stack required.

It shells out to the binary's ``read`` subcommand (JSON output) and returns
text, so it is a drop-in alternative to ``ocr.ocr_image`` / ``ocr.ocr_page`` for
handwritten scans. If the binary or a trained model is missing it degrades
gracefully: callers can fall back to the existing PaddleOCR path.

Enable it by setting ``HANDWRITING_OCR=1``. Point ``HANDWRITING_BIN`` at the
binary and ``HANDWRITING_MODEL`` at a trained model if they are not on the
default search path / embedded in the binary.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

# Where to find the compiled Go binary. We try, in order: an explicit env var,
# the conventional build output under ./handwriting, then anything named
# "handwriting" on PATH.
_ENV_BIN = "HANDWRITING_BIN"
_ENV_MODEL = "HANDWRITING_MODEL"
_ENV_ENABLE = "HANDWRITING_OCR"

def _env_int(name: str, default: int) -> int:
    """Parse a positive integer env var, falling back to ``default`` rather than
    crashing module import on a malformed value."""
    raw = os.environ.get(name, "").strip()
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


_DEFAULT_TIMEOUT = _env_int("HANDWRITING_TIMEOUT", 60)
# Fine-tuning re-trains on the whole accumulated correction corpus, so give it
# more room than a read (still bounded — a hung trainer must not wedge the app).
_TRAIN_TIMEOUT = _env_int("HANDWRITING_TRAIN_TIMEOUT", 600)


class HandwritingOCRError(RuntimeError):
    """Raised when the Go recognizer is unavailable or fails."""


def enabled() -> bool:
    """True when the deployment opted into the Go handwriting engine."""
    return os.environ.get(_ENV_ENABLE, "").strip().lower() in {
        "1", "true", "yes", "on"}


def _binary_path() -> str | None:
    """Locate the Go recognizer binary, or None if not found."""
    explicit = os.environ.get(_ENV_BIN)
    if explicit and Path(explicit).is_file():
        return explicit

    here = Path(__file__).resolve().parent
    for candidate in (
        here / "handwriting" / "handwriting",
        here / "handwriting" / "handwriting.exe",
        here / "handwriting.exe",
        here / "handwriting",
    ):
        if candidate.is_file():
            return str(candidate)

    found = shutil.which("handwriting")
    return found


def is_available(timeout: int = 5) -> tuple[bool, str]:
    """Check the binary exists and runs. Returns ``(ok, message)`` for the UI."""
    if not enabled():
        return False, "Handwriting OCR disabled (set HANDWRITING_OCR=1)."
    binary = _binary_path()
    if not binary:
        return False, (
            "Go handwriting binary not found. Build it with "
            "`cd handwriting && make build`, or set HANDWRITING_BIN."
        )
    try:
        # `help` exits cleanly and proves the binary runs on this platform.
        proc = subprocess.run(
            [binary, "help"], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"Go handwriting binary failed to run: {exc}"
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "non-zero exit"
        return False, f"Go handwriting binary failed health check: {detail}"
    return True, f"Go handwriting recognizer ready ({binary})."


def _run_read(image_path: str, multiline: bool, min_conf: float) -> dict:
    """Invoke `handwriting read -json` and return the parsed result."""
    binary = _binary_path()
    if not binary:
        raise HandwritingOCRError("Go handwriting binary not found")

    cmd = [binary, "read", "-json", "-image", str(image_path)]
    if multiline:
        cmd.append("-multiline")
    if min_conf > 0:
        cmd += ["-minconf", str(min_conf)]
    model = os.environ.get(_ENV_MODEL)
    if model:
        cmd += ["-model", model]
    # A trained CRNN line model (see `handwriting seq-train`) reads each line
    # whole — the path for connected/cursive writing that per-character
    # segmentation can't split.
    seq_model = os.environ.get("HANDWRITING_SEQMODEL")
    if seq_model:
        cmd += ["-seqmodel", seq_model]

    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=_DEFAULT_TIMEOUT
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise HandwritingOCRError(f"recognizer failed to run: {exc}") from exc

    if proc.returncode != 0:
        raise HandwritingOCRError(
            f"recognizer error: {proc.stderr.strip() or 'unknown error'}"
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise HandwritingOCRError(
            f"recognizer returned invalid JSON: {proc.stdout[:200]}"
        ) from exc


def read_file(image_path: str, multiline: bool = True,
              min_conf: float = 0.0) -> dict:
    """Transcribe a handwritten image file.

    Returns the recognizer's structured result:
    ``{"text", "lines": [...], "glyphs": [[...]], "mean_confidence"}``.
    """
    return _run_read(image_path, multiline, min_conf)


def read_text(image_path: str, multiline: bool = True) -> str:
    """Transcribe a handwritten image file to plain text."""
    return read_file(image_path, multiline=multiline).get("text", "")


def ocr_image(image, multiline: bool = True) -> str:
    """OCR an in-memory image (an OpenCV/numpy array), mirroring ``ocr.ocr_image``.

    The Go binary reads files, so the array is written to a temporary PNG first.
    This lets the Go engine slot directly into ``form_detector.ocr_boxes`` for
    handwritten field boxes.
    """
    import cv2  # lazy: only needed when actually OCR-ing an array

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "box.png")
        if not cv2.imwrite(path, image):
            raise HandwritingOCRError("could not write temp image for OCR")
        return read_text(path, multiline=multiline)


def ocr_image_with_confidence(image, multiline: bool = False) -> dict:
    """Like ``ocr_image`` but also returns the recognizer's mean confidence,
    so callers (e.g. field-box OCR) can flag uncertain reads for human review.

    Returns ``{"text": str, "confidence": float}``. A field box is usually one
    line, so ``multiline`` defaults to False.
    """
    import cv2

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "box.png")
        if not cv2.imwrite(path, image):
            raise HandwritingOCRError("could not write temp image for OCR")
        res = read_file(path, multiline=multiline)
        return {
            "text": res.get("text", ""),
            "confidence": res.get("mean_confidence", 0.0),
        }


def ocr_page(image_path: str) -> str:
    """Full handwritten-page pipeline mirroring ``ocr.ocr_page``."""
    return read_text(image_path, multiline=True)


def export_uncertain_glyphs(image_path: str, out_dir: str,
                            max_conf: float = 0.6,
                            multiline: bool = True) -> int:
    """Write the glyphs the model reads *below* ``max_conf`` to ``out_dir`` as
    PNGs (pre-labelled with the model's guess), for a human to correct and feed
    back into training. Returns the number of glyphs written.

    This is the capture half of the review loop: the characters the recognizer
    wasn't sure about become labelled training data once a human fixes them.
    """
    binary = _binary_path()
    if not binary:
        raise HandwritingOCRError("Go handwriting binary not found")
    cmd = [binary, "export-glyphs", "-image", str(image_path),
           "-out", str(out_dir), "-maxconf", str(max_conf)]
    if not multiline:
        cmd.append("-line")
    model = os.environ.get(_ENV_MODEL)
    if model:
        cmd += ["-model", model]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=_DEFAULT_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as exc:
        raise HandwritingOCRError(f"export-glyphs failed to run: {exc}") from exc
    if proc.returncode != 0:
        raise HandwritingOCRError(
            f"export-glyphs error: {proc.stderr.strip() or 'unknown error'}")
    # stdout: "wrote N glyph images ..." — pull the count back out.
    for token in proc.stdout.split():
        if token.isdigit():
            return int(token)
    return 0


def learn_from_correction(image_path: str, truth: str, corpus_dir: str,
                          multiline: bool = True,
                          model_out: str | None = None,
                          epochs: int = 8, lr: float = 0.01,
                          augment: int = 6) -> dict:
    """Teach the recognizer from a human-corrected transcription.

    This is the other half of the review loop, fully automated: the Go binary
    re-segments ``image_path``, pairs each segmented glyph with the matching
    character of ``truth`` (the text the human verified), and files every glyph
    into ``corpus_dir`` as labelled training data — no manual sorting. When
    ``model_out`` is given it then fine-tunes the model on the *whole*
    accumulated corpus and saves it there, so the recognizer literally gets
    better every time someone corrects a sloppy sign-off.

    Lines whose glyph count doesn't match the corrected text are skipped, not
    guessed at (see ``lines_skipped`` in the result); mislabelled training data
    would make the model worse. Returns the recognizer's JSON summary:
    ``{"labeled", "lines_aligned", "lines_skipped", "chars_unmapped",
    "retrained", "corpus_size", "corpus_accuracy", "model_out"}``.
    """
    binary = _binary_path()
    if not binary:
        raise HandwritingOCRError("Go handwriting binary not found")

    with tempfile.TemporaryDirectory() as tmp:
        # The corrected text goes via a file so newlines and shell-hostile
        # characters survive verbatim on every platform.
        truth_file = os.path.join(tmp, "truth.txt")
        Path(truth_file).write_text(truth, encoding="utf-8")

        cmd = [binary, "learn", "-json", "-image", str(image_path),
               "-truth-file", truth_file, "-corpus", str(corpus_dir),
               "-epochs", str(epochs), "-lr", str(lr),
               "-augment", str(augment)]
        if multiline:
            cmd.append("-multiline")
        if model_out:
            cmd += ["-update", str(model_out)]
        model = os.environ.get(_ENV_MODEL)
        if model:
            cmd += ["-model", model]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=_TRAIN_TIMEOUT)
        except (OSError, subprocess.SubprocessError) as exc:
            raise HandwritingOCRError(f"learn failed to run: {exc}") from exc

    if proc.returncode != 0:
        raise HandwritingOCRError(
            f"learn error: {proc.stderr.strip() or 'unknown error'}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise HandwritingOCRError(
            f"learn returned invalid JSON: {proc.stdout[:200]}") from exc


if __name__ == "__main__":
    import sys

    ok, message = is_available()
    print(message)
    if ok and len(sys.argv) > 1:
        print("---")
        print(read_text(sys.argv[1]))
