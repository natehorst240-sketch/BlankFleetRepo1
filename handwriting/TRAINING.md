# Training the handwriting recognizer on your own logs

The model shipped in the binary is trained on public datasets (MNIST digits,
optionally EMNIST letters). Real aviation logbooks have their own hands, pens,
and quirks, so the way to get genuinely good accuracy is to train on **your
own** scans before publishing. This is a human-in-the-loop loop:

```
 real scans ──► export-glyphs ──► (human labels) ──► train -dir ──► quantize ──► embed ──► ship
      ▲                                                                                │
      └────────────────────── repeat until accuracy is good enough ◄──────────────────┘
```

Everything runs locally. Use the Go binary directly, or the training container
(`Dockerfile.train`) if you'd rather not install Go.

## The fast loop: `learn` from corrections (no manual sorting)

When a human has already corrected a transcription — exactly what the app's
**Read Handwritten Log** page collects — the whole loop above collapses into
one command:

```bash
handwriting learn -image signoff.png -truth "RTS W.SMITH A&P 3712345" \
    -corpus corpus/ -update mylogs.gob
```

`learn` re-segments the image, pairs each segmented glyph with the matching
character of the corrected text, and files every glyph into `corpus/<char>/`
automatically. With `-update` it then **fine-tunes** the current model on the
whole accumulated corpus and saves the result — so the recognizer measurably
improves with every correction it is given. Fine-tuning uses a gentle learning
rate and augments each glyph with distorted copies via `-augment` (**default 6
for `learn`**; pass `-augment 0` to disable — note plain `train` defaults to
0, so opt in there). The app's *Teach recognizer this correction*
button is exactly this command; corrections accumulate in
`uploads/handwriting_corpus/` and reads automatically switch to the fine-tuned
`adapted.gob` once it exists.

Two honesty rules built into `learn`:

- a line whose segmented glyph count doesn't match the corrected text is
  **skipped, not guessed at** (sloppy strokes sometimes merge or split under
  segmentation; mislabelled data would make the model worse). Label those the
  manual way below.
- characters outside the model's alphabet are counted (`chars_unmapped`) and
  skipped; a lowercase correction folds onto the uppercase class when the model
  only has one case.

Lowercase classes are stored as `a_lower/`, `b_lower/`, … so the corpus also
works on case-insensitive filesystems (Windows, macOS).

## Making the model robust to sloppy writing: `-augment`

Both `train` and `learn` accept `-augment N`, which adds N randomly distorted
copies of every training glyph — small rotations (±12°), slant/shear, per-axis
stretch, and a thicker or thinner pen stroke. That is precisely the variation
between a careful sign-off and a rushed one, so augmentation buys robustness to
sloppiness without needing thousands of real examples. Validation always runs
on the real, un-augmented glyphs.

```bash
handwriting train -dir labeled/ -augment 8 -epochs 40 -out mylogs.gob
```

## Fine-tuning instead of retraining: `train -resume`

`train -resume <model.gob|embedded>` continues training an existing model on
new data instead of starting from scratch — the labels of your `-dir` folders
are mapped onto the model's existing alphabet, and the learning rate defaults
to a gentle 0.01 so new examples nudge the weights without bulldozing what the
model already knows:

```bash
handwriting train -resume embedded -dir labeled/ -augment 6 -epochs 10 -out mylogs.gob
```

Fine-tuning always trains on the **whole** corpus you point it at, not just the
newest glyphs — that replay is what stops the network forgetting last month's
corrections while absorbing this week's. Keep every labelled glyph in one
growing folder tree and re-run against all of it. If you ever notice regression
on characters you rarely correct, mix some public-dataset glyphs (EMNIST) into
the corpus folders as ballast.

## Cursive / connected writing: train the CRNN line reader

Every `learn` run also banks a **whole-line** training pair (image + your
corrected text) under `corpus/lines/` — no alignment needed, so even the
cursive lines the glyph engine skips become training data. Once a few dozen
have accumulated:

```bash
handwriting seq-train -lines corpus/lines -epochs 60 -out seq.gob
handwriting read -seqmodel seq.gob -image cursive_line.png
```

The CRNN (conv feature columns → bidirectional RNN → CTC) reads each line in
one shot with no per-character segmentation. Its alphabet comes from your
corrected texts (spaces included), `-resume seq.gob` fine-tunes an existing
model as the corpus grows, and the app uses it when `HANDWRITING_SEQMODEL`
points at the model file. Sequence models are data-hungry: expect usable
results after hundreds of lines, not dozens — the printed number after
training is fit-to-corpus, so judge it by read-time confidence on fresh scans.

## Higher glyph accuracy: the CNN (`train -conv`)

`train -conv` swaps the MLP for a small convolutional network (two conv/pool
blocks + dense). Shared filters recognise a stroke shape wherever it sits in
the cell, which is worth several accuracy points on sloppy hand-printing.
All flags compose (`-augment`, `-resume`, `-dir`, IDX datasets); conv models
can't be int8-quantized yet, so embed or ship the float `.gob`.

## The manual loop (for lines `learn` can't align)

## 1. Export glyphs from real scans

Point the recognizer at scanned pages; it segments each into individual
character images, normalised exactly the way the trainer expects, and (using the
current model) prefixes each filename with its best guess to speed up sorting:

```bash
handwriting export-glyphs -image scans/logbook_page1.png -out unlabeled/
# wrote 248 glyph images to unlabeled/
```

`-line` treats the image as a single line; the default is a multi-line page.

**Capture just the hard ones.** Add `-maxconf 0.6` to export *only* the glyphs
the model read below that confidence — the characters it wasn't sure about.
This is the most efficient data to label: it targets exactly the model's blind
spots. It's also what the app's **Read Handwritten Log** page does when you
click *Save flagged glyphs for retraining*, so review and training share one
loop — a human deciphers the uncertain characters, and those same glyphs become
the next round of training data.

```bash
handwriting export-glyphs -image scans/page1.png -out unlabeled/ -maxconf 0.6
```

## 2. Label them

Sort the PNGs in `unlabeled/` into one sub-folder per character. The folder name
*is* the label (use any filesystem-safe name; e.g. a folder literally called `7`
or `N`):

```
labeled/
  0/   ... .png
  1/   ...
  7/   ...
  A/   ...
  N/   ...
```

Because `export-glyphs` pre-labels filenames with the model's guess, most of the
work is dragging correctly-guessed PNGs into the right folder and fixing the
mistakes. The more hands and pens you include, the better the model generalises.

## 3. Train on your labels

```bash
handwriting train -dir labeled/ -hidden 256 -epochs 40 -out mylogs.gob
# class labels and count are read straight from the folder names
```

Tips:
- Aim for **at least ~50–100 examples per character**; more for ambiguous pairs
  (0/O, 1/I/l, 2/Z, 5/S, 8/B).
- `-val 0.15` holds out 15% to report honest accuracy each epoch.
- Combine your data with a public set (copy EMNIST-derived glyphs into the same
  folders) if you're short on examples for some characters.

### Train/inference parity (`-normalize`)

`train` defaults to `-normalize`, which runs IDX datasets (MNIST/EMNIST) through
the **same** image normalisation the recognizer applies to real scans. This
matters: a model trained on a dataset's *native* framing can score ~80% on that
dataset's test set yet only ~60% on real images, because the glyphs are centred
and scaled differently. Normalising at train time closes that gap (measured
+16 points on EMNIST through the image pipeline). Glyph-folder training (`-dir`)
is already in this frame — `export-glyphs` produces normalised crops — so no
flag is needed there.

## 4. Quantize, embed, ship

```bash
handwriting quantize -in mylogs.gob -out mylogs.q8.gob   # ~8x smaller
make embed-model MODEL=mylogs.q8.gob                     # bake into the binary
make dist                                                # cross-compile to ship
```

The app picks up the model automatically (embedded, or via `HANDWRITING_MODEL`).

## Using the training container

No Go toolchain needed — build once, then run subcommands against a `./data`
volume:

```bash
docker build -f Dockerfile.train -t handwriting-trainer .

docker run --rm -v "$PWD/data:/data" handwriting-trainer \
  export-glyphs -image /data/scans/page1.png -out /data/unlabeled
# ...label /data/unlabeled into /data/labeled/<char>/ ...
docker run --rm -v "$PWD/data:/data" handwriting-trainer \
  train -dir /data/labeled -hidden 256 -epochs 40 -out /data/mylogs.gob
docker run --rm -v "$PWD/data:/data" handwriting-trainer \
  quantize -in /data/mylogs.gob -out /data/mylogs.q8.gob
```

Then `make embed-model MODEL=data/mylogs.q8.gob` on the host.

## Where the per-character model runs out of road

This recognizer classifies **segmented** characters, which works for hand-
*printed* entries. Truly **cursive** writing, where letters join, can't be split
by whitespace and needs a segmentation-free sequence model (CRNN + CTC), or a
pretrained one run via [onnx-go](https://github.com/oramasearch/onnx-go). The
labelling you do here (steps 1–2) is exactly the data such a model would need, so
none of this effort is wasted if you later upgrade the architecture.
