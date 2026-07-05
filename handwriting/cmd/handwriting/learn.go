package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"hash/fnv"
	"image"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"unicode"

	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/data"
	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/imageprep"
	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/model"
	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/nn"
	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/segment"
)

// cmdLearn turns a human-corrected transcription into labelled training data,
// and (optionally) fine-tunes the model on the spot. This is the "learn as it
// sees more" loop in one command:
//
//	handwriting learn -image signoff.png -truth "RTS W.SMITH A&P 3712345" \
//	    -corpus corpus/ -update mylogs.gob
//
// It segments the image exactly as `read` does, aligns each segmented glyph
// with the corresponding character of the corrected text, and writes every
// aligned glyph into corpus/<char>/ — no manual sorting. A line whose glyph
// count doesn't match its corrected text (sloppy writing can merge or split
// characters under segmentation) is skipped rather than mislabelled; use
// export-glyphs + manual sorting for those.
//
// With -update, the model is then fine-tuned on the *whole* accumulated corpus
// (not just this correction) and saved. Training on everything seen so far is
// deliberate: it is the replay that stops the network forgetting last week's
// corrections while absorbing today's.
func cmdLearn(args []string) error {
	fs := flag.NewFlagSet("learn", flag.ExitOnError)
	imgPath := fs.String("image", "", "the scanned line/page the human corrected (PNG/JPEG)")
	truth := fs.String("truth", "", "the corrected transcription (use \\n between lines of a page)")
	truthFile := fs.String("truth-file", "", "read the corrected transcription from a file instead (overrides -truth)")
	corpus := fs.String("corpus", "corpus", "directory the auto-labelled glyphs accumulate in")
	modelPath := fs.String("model", "", "model to map labels against and fine-tune (optional if one is embedded)")
	update := fs.String("update", "", "fine-tune the model on the whole corpus and save it here (empty = collect labels only)")
	multiline := fs.Bool("multiline", false, "segment the image into multiple text lines first")
	epochs := fs.Int("epochs", 8, "fine-tune epochs")
	lr := fs.Float64("lr", 0.01, "fine-tune learning rate (gentle, to preserve what the model already knows)")
	batch := fs.Int("batch", 16, "fine-tune mini-batch size")
	augment := fs.Int("augment", 6, "distorted copies of each corpus glyph during fine-tuning (covers sloppier variants)")
	seed := fs.Int64("seed", 1, "random seed")
	asJSON := fs.Bool("json", false, "emit a machine-readable summary (for the app integration)")
	fs.Parse(args)

	if *imgPath == "" {
		return fmt.Errorf("learn: -image is required")
	}
	truthText := *truth
	if *truthFile != "" {
		b, err := os.ReadFile(*truthFile)
		if err != nil {
			return fmt.Errorf("learn: %w", err)
		}
		truthText = string(b)
	}
	if strings.TrimSpace(truthText) == "" {
		return fmt.Errorf("learn: provide the corrected text via -truth or -truth-file")
	}

	raw, err := os.ReadFile(*imgPath)
	if err != nil {
		return err
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return fmt.Errorf("learn: decode %s: %w", *imgPath, err)
	}

	// The model is optional for collecting labels (the truth text is the
	// label), but required to fine-tune — and when present it lets us fold a
	// correction onto the alphabet the model actually has (e.g. "n" -> "N"
	// for an uppercase-only model).
	m, mErr := resolveModel(*modelPath)
	if mErr != nil {
		if *update != "" {
			return fmt.Errorf("learn: -update needs a model: %w", mErr)
		}
		m = nil
	}

	var lines []segment.TextLine
	if *multiline {
		lines = segment.Page(img, segment.DefaultPageParams())
	} else {
		lines = []segment.TextLine{{Glyphs: segment.Line(img, segment.DefaultParams())}}
	}
	truthLines := nonEmptyLines(truthText)

	res := learnResult{Corpus: *corpus, LinesTotal: len(lines)}
	if len(truthLines) != len(lines) {
		fmt.Fprintf(os.Stderr, "note: image segments into %d line(s) but the corrected text has %d — pairing them in order\n",
			len(lines), len(truthLines))
	}

	// A stable per-scan tag keeps filenames unique across many learn runs
	// without clobbering a different scan that happens to share a file name.
	tag := fmt.Sprintf("%08x", fnvHash(raw))
	base := strings.TrimSuffix(filepath.Base(*imgPath), filepath.Ext(*imgPath))

	n := len(lines)
	if len(truthLines) < n {
		n = len(truthLines)
	}
	res.LinesSkipped = res.LinesTotal - n

	// Every truth-paired line also becomes CRNN training data (corpus/lines/):
	// a full line crop plus its text. Unlike the per-glyph corpus below, this
	// needs no character alignment, so even cursive lines that defeat
	// segmentation feed the sequence model (`seq-train -lines`).
	if *multiline || len(lines) == 1 {
		grid := imageprep.FromImage(img)
		lineDir := filepath.Join(*corpus, "lines")
		for li := 0; li < n; li++ {
			crop := grid
			if *multiline {
				crop = grid.CropRows(lines[li].Y0, lines[li].Y1)
			}
			if err := os.MkdirAll(lineDir, 0o755); err != nil {
				return err
			}
			stem := fmt.Sprintf("%s_%s_l%02d", base, tag, li)
			if err := imageprep.SaveGridPNG(
				filepath.Join(lineDir, stem+".png"), crop); err != nil {
				return err
			}
			if err := os.WriteFile(filepath.Join(lineDir, stem+".gt.txt"),
				[]byte(strings.TrimSpace(truthLines[li])+"\n"), 0o644); err != nil {
				return err
			}
			res.LineSamples++
		}
	}

	for li := 0; li < n; li++ {
		glyphs := inkGlyphs(lines[li].Glyphs)
		want := []rune(stripSpaces(truthLines[li]))
		if len(glyphs) != len(want) {
			// Mislabelling a glyph is worse than not learning from it.
			res.LinesSkipped++
			fmt.Fprintf(os.Stderr, "skip line %d: %d segmented glyph(s) vs %d corrected character(s) — can't align safely\n",
				li+1, len(glyphs), len(want))
			continue
		}
		res.LinesAligned++
		for gi, g := range glyphs {
			label := labelFor(m, want[gi])
			if label == "" {
				res.CharsUnmapped++
				continue
			}
			dir := filepath.Join(*corpus, data.FolderForLabel(label))
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return err
			}
			name := fmt.Sprintf("%s_%s_l%02d_g%02d.png", base, tag, li, gi)
			if err := imageprep.SavePNG(filepath.Join(dir, name), g.Pixels); err != nil {
				return err
			}
			res.Labeled++
		}
	}

	// Fine-tune only when the corpus actually holds labelled glyphs. A first
	// correction on cursive writing can align zero lines (everything lands in
	// corpus/lines/ for seq-train instead); that is a normal outcome, not an
	// error — the caller still gets its JSON and keeps the line samples.
	if *update != "" && !corpusHasGlyphs(*corpus) {
		fmt.Fprintln(os.Stderr, "no labelled glyphs in the corpus yet — skipping "+
			"glyph fine-tune (line samples are saved for seq-train)")
	} else if *update != "" {
		if res.Labeled == 0 {
			fmt.Fprintln(os.Stderr, "nothing newly labelled; fine-tuning on the existing corpus anyway")
		}
		acc, size, err := fineTuneOnCorpus(m, *corpus, *epochs, *lr, *batch, *augment, *seed)
		if err != nil {
			return fmt.Errorf("learn: fine-tune: %w", err)
		}
		if err := (&model.Model{
			Net:      m.Net,
			Conv:     m.Conv,
			Labels:   m.Labels,
			Dataset:  m.Dataset + "+learn",
			Accuracy: acc,
		}).Save(*update); err != nil {
			return err
		}
		res.Retrained = true
		res.CorpusSize = size
		res.CorpusAccuracy = acc
		res.ModelOut = *update
	}

	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(res)
	}
	fmt.Printf("labelled %d glyph(s) into %s (%d/%d line(s) aligned", res.Labeled, *corpus, res.LinesAligned, res.LinesTotal)
	if res.CharsUnmapped > 0 {
		fmt.Printf(", %d character(s) outside the model's alphabet skipped", res.CharsUnmapped)
	}
	fmt.Println(")")
	if res.Retrained {
		fmt.Printf("fine-tuned on %d corpus glyph(s): accuracy %.4f -> saved %s\n",
			res.CorpusSize, res.CorpusAccuracy, res.ModelOut)
	}
	return nil
}

// learnResult is the machine-readable summary the app integration consumes.
type learnResult struct {
	Labeled        int     `json:"labeled"`
	LinesTotal     int     `json:"lines_total"`
	LinesAligned   int     `json:"lines_aligned"`
	LinesSkipped   int     `json:"lines_skipped"`
	LineSamples    int     `json:"line_samples"` // CRNN pairs saved to corpus/lines/
	CharsUnmapped  int     `json:"chars_unmapped"`
	Corpus         string  `json:"corpus"`
	Retrained      bool    `json:"retrained"`
	CorpusSize     int     `json:"corpus_size,omitempty"`
	CorpusAccuracy float64 `json:"corpus_accuracy,omitempty"`
	ModelOut       string  `json:"model_out,omitempty"`
}

// fineTuneOnCorpus continues training m's network on every labelled glyph in
// corpusDir (augmented with distorted copies) and returns the model's accuracy
// over the real (un-augmented) corpus plus the corpus size. Corpora are usually
// far too small for a meaningful held-out split, so the reported number is a
// fit-to-corpus measure: it should be high; watch the read-time confidences for
// the real signal.
func fineTuneOnCorpus(m *model.Model, corpusDir string, epochs int, lr float64, batch, augmentN int, seed int64) (float64, int, error) {
	ds, dirLabels, err := data.LoadImageDir(corpusDir)
	if err != nil {
		return 0, 0, err
	}
	if err := remapToModel(ds, dirLabels, m); err != nil {
		return 0, 0, err
	}
	realInputs, realLabels := ds.Inputs(), ds.Labels()
	size := len(ds.Samples)

	rng := rand.New(rand.NewSource(seed))
	train := &data.Dataset{Rows: ds.Rows, Cols: ds.Cols, Samples: append([]data.Sample(nil), ds.Samples...)}
	train.Augment(augmentN, rng)
	train.Shuffle(rng)

	numClasses := len(m.Labels)
	cfg := nn.DefaultConfig(numClasses)
	cfg.Epochs = epochs
	cfg.BatchSize = batch
	cfg.LearningRate = lr
	cfg.Seed = seed

	if err := m.TrainNet(cfg, train.Inputs(), train.OneHot(numClasses), nil); err != nil {
		return 0, 0, err
	}
	return m.Evaluate(realInputs, realLabels), size, nil
}

// corpusHasGlyphs reports whether the corpus holds at least one labelled
// glyph image (any class folder except the reserved "lines" with an image
// inside), i.e. whether glyph fine-tuning has anything to train on.
func corpusHasGlyphs(dir string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, e := range entries {
		if !e.IsDir() || e.Name() == "lines" {
			continue
		}
		files, err := os.ReadDir(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		for _, f := range files {
			switch strings.ToLower(filepath.Ext(f.Name())) {
			case ".png", ".jpg", ".jpeg", ".bmp", ".gif":
				return true
			}
		}
	}
	return false
}

// labelFor maps a corrected character onto the model's alphabet, falling back
// to the other case when only one case exists. Returns "" if the character has
// no class to learn into (or is unprintable). With no model, the character
// itself is the label.
func labelFor(m *model.Model, ch rune) string {
	if unicode.IsSpace(ch) || !unicode.IsPrint(ch) {
		return ""
	}
	s := string(ch)
	if m == nil {
		return s
	}
	for _, l := range m.Labels {
		if l == s {
			return s
		}
	}
	if up := strings.ToUpper(s); up != s {
		for _, l := range m.Labels {
			if l == up {
				return up
			}
		}
	}
	if lo := strings.ToLower(s); lo != s {
		for _, l := range m.Labels {
			if l == lo {
				return lo
			}
		}
	}
	return ""
}

// inkGlyphs filters out the space markers, leaving only drawable glyphs.
func inkGlyphs(gs []segment.Glyph) []segment.Glyph {
	var out []segment.Glyph
	for _, g := range gs {
		if !g.IsSpace {
			out = append(out, g)
		}
	}
	return out
}

// nonEmptyLines splits corrected text into its meaningful lines.
func nonEmptyLines(s string) []string {
	var out []string
	for _, l := range strings.Split(strings.ReplaceAll(s, "\r\n", "\n"), "\n") {
		if strings.TrimSpace(l) != "" {
			out = append(out, l)
		}
	}
	return out
}

// stripSpaces removes all whitespace so characters align 1:1 with ink glyphs.
func stripSpaces(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) {
			return -1
		}
		return r
	}, s)
}

func fnvHash(b []byte) uint32 {
	h := fnv.New32a()
	h.Write(b)
	return h.Sum32()
}
