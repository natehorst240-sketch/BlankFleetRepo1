package main

import (
	"flag"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/imageprep"
	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/seqnn"
)

// seqLineHeight is the CRNN's fixed input height; widths vary per line.
const seqLineHeight = 32

// cmdSeqTrain trains the segmentation-free CRNN+CTC line recognizer on a
// folder of (line image, ground-truth text) pairs: for every image file the
// truth lives in "<stem>.gt.txt" (or "<stem>.txt"). The `learn` command
// writes exactly this layout into corpus/lines/ from every human-corrected
// transcription, so cursive lines that defeat per-glyph segmentation still
// become training data.
func cmdSeqTrain(args []string) error {
	fs := flag.NewFlagSet("seq-train", flag.ExitOnError)
	dir := fs.String("lines", "", "folder of line images + <stem>.gt.txt truths")
	out := fs.String("out", "seq.gob", "output model path")
	resume := fs.String("resume", "", "fine-tune an existing CRNN instead of training fresh")
	epochs := fs.Int("epochs", 40, "training epochs")
	batch := fs.Int("batch", 8, "mini-batch size")
	lr := fs.Float64("lr", 0.02, "learning rate")
	hidden := fs.Int("hidden", 48, "RNN hidden units per direction")
	seed := fs.Int64("seed", 1, "random seed")
	fs.Parse(args)

	if *dir == "" {
		return fmt.Errorf("seq-train: -lines is required")
	}
	pairs, err := loadLinePairs(*dir)
	if err != nil {
		return err
	}
	if len(pairs) == 0 {
		return fmt.Errorf("seq-train: no (image, .gt.txt) pairs under %s", *dir)
	}

	rng := rand.New(rand.NewSource(*seed))
	var m *seqnn.Model
	if *resume != "" {
		m, err = seqnn.Load(*resume)
		if err != nil {
			return fmt.Errorf("seq-train: %w", err)
		}
		fmt.Printf("resuming CRNN (%d classes)\n", len(m.Labels)+1)
	} else {
		labels := alphabetOf(pairs)
		m = seqnn.New(seqLineHeight, 8, 16, *hidden, labels, rng)
		fmt.Printf("CRNN: height %d, 8+16 channels, hidden %d×2, alphabet %q\n",
			seqLineHeight, *hidden, strings.Join(labels, ""))
	}

	samples, skipped := toSamples(m, pairs)
	fmt.Printf("lines: %d usable, %d skipped (unknown chars or too narrow)\n",
		len(samples), skipped)
	if len(samples) == 0 {
		return fmt.Errorf("seq-train: no trainable lines")
	}

	cfg := seqnn.DefaultTrainConfig()
	cfg.Epochs = *epochs
	cfg.BatchSize = *batch
	cfg.LearningRate = *lr
	cfg.Seed = *seed
	err = m.Train(cfg, samples, func(epoch int, loss float64) {
		fmt.Printf("epoch %3d/%d  ctc-loss %.4f\n", epoch, cfg.Epochs, loss)
	})
	if err != nil {
		return err
	}

	// Report exact-match sequence accuracy over the training lines (honest
	// caveat printed alongside: it is fit, not held-out generalisation).
	correct := 0
	for _, p := range pairs {
		got, _ := m.Read(p.grid.Data, p.grid.W)
		if got == p.truth {
			correct++
		}
	}
	m.Accuracy = float64(correct) / float64(len(pairs))
	m.Dataset = "lines:" + filepath.Base(*dir)
	if *resume != "" {
		m.Dataset += "+resume"
	}
	if err := m.Save(*out); err != nil {
		return err
	}
	fmt.Printf("saved %s  (reads %d/%d training lines exactly; watch real-scan "+
		"confidence, not this number)\n", *out, correct, len(pairs))
	return nil
}

// linePair is one training line: normalised grid + truth text.
type linePair struct {
	grid  *imageprep.Grid
	truth string
}

// loadLinePairs reads every image in dir that has a matching truth file.
func loadLinePairs(dir string) ([]linePair, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var pairs []linePair
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext != ".png" && ext != ".jpg" && ext != ".jpeg" {
			continue
		}
		stem := strings.TrimSuffix(e.Name(), filepath.Ext(e.Name()))
		var truth string
		for _, cand := range []string{stem + ".gt.txt", stem + ".txt"} {
			if b, err := os.ReadFile(filepath.Join(dir, cand)); err == nil {
				truth = strings.TrimSpace(string(b))
				break
			}
		}
		if truth == "" {
			continue
		}
		grid, err := imageprep.LoadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			return nil, fmt.Errorf("seq-train: %s: %w", e.Name(), err)
		}
		pairs = append(pairs, linePair{
			grid:  grid.NormalizeLineHeight(seqLineHeight),
			truth: truth,
		})
	}
	return pairs, nil
}

// alphabetOf collects the sorted set of characters used by the truths.
// Space is a normal class, so the CRNN learns word gaps from the text itself.
func alphabetOf(pairs []linePair) []string {
	set := map[rune]bool{}
	for _, p := range pairs {
		for _, r := range p.truth {
			set[r] = true
		}
	}
	runes := make([]rune, 0, len(set))
	for r := range set {
		runes = append(runes, r)
	}
	sort.Slice(runes, func(i, j int) bool { return runes[i] < runes[j] })
	labels := make([]string, len(runes))
	for i, r := range runes {
		labels[i] = string(r)
	}
	return labels
}

// toSamples maps pairs onto the model's alphabet, skipping lines with
// characters the model can't emit.
func toSamples(m *seqnn.Model, pairs []linePair) (samples []seqnn.Sample, skipped int) {
	for _, p := range pairs {
		label := make([]int, 0, len(p.truth))
		ok := true
		for _, r := range p.truth {
			cl := m.ClassOf(string(r))
			if cl < 0 {
				ok = false
				break
			}
			label = append(label, cl)
		}
		if !ok || len(label) == 0 || p.grid.W/4 < 2*len(label)+1 {
			skipped++
			continue
		}
		samples = append(samples, seqnn.Sample{
			Pixels: p.grid.Data, W: p.grid.W, Label: label})
	}
	return samples, skipped
}
