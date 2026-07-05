// Package model persists a trained network together with the metadata needed to
// turn raw class indices back into human-readable characters.
package model

import (
	"encoding/gob"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/nn"
)

// Model bundles the network with its label alphabet and the dataset it was
// trained on, so a saved file is self-describing.
//
// When Quant is non-nil the float weights in Net are dropped on disk and the
// network is reconstructed from the compact int8 payload at load time. This is
// what lets a quantised model ship as a small blob embedded in the binary.
type Model struct {
	Net      *nn.Network // fully-connected classifier (nil if Conv is set)
	Conv     *nn.ConvNet // convolutional classifier (nil if Net is set)
	Labels   []string    // Labels[class] -> printable glyph, e.g. "0".."9" or "A".."Z"
	Dataset  string      // free-form provenance, e.g. "mnist" or "emnist-letters"
	Accuracy float64     // held-out accuracy at save time (for reporting)
	Quant    *Quantization
}

// Classify dispatches to whichever network the model carries.
func (m *Model) Classify(input []float64) (int, float64) {
	if m.Conv != nil {
		return m.Conv.Classify(input)
	}
	return m.Net.Classify(input)
}

// Predict returns the class-probability vector from the model's network.
func (m *Model) Predict(input []float64) []float64 {
	if m.Conv != nil {
		return m.Conv.Predict(input)
	}
	return m.Net.Predict(input)
}

// Evaluate returns top-1 accuracy over a labelled set.
func (m *Model) Evaluate(inputs [][]float64, labels []int) float64 {
	if m.Conv != nil {
		return m.Conv.Evaluate(inputs, labels)
	}
	return m.Net.Evaluate(inputs, labels)
}

// TrainNet continues training the model's network (fine-tuning path).
func (m *Model) TrainNet(cfg nn.Config, inputs, targets [][]float64,
	onEpoch func(int, float64)) error {
	if m.Conv != nil {
		return m.Conv.Train(cfg, inputs, targets, onEpoch)
	}
	return m.Net.Train(cfg, inputs, targets, onEpoch)
}

// DigitLabels returns "0".."9" for an MNIST model.
func DigitLabels() []string {
	out := make([]string, 10)
	for i := 0; i < 10; i++ {
		out[i] = string(rune('0' + i))
	}
	return out
}

// LetterLabels returns "A".."Z" for an EMNIST-letters model (26 classes).
func LetterLabels() []string {
	out := make([]string, 26)
	for i := 0; i < 26; i++ {
		out[i] = string(rune('A' + i))
	}
	return out
}

// Label maps a class index to its glyph, or "?" if out of range.
func (m *Model) Label(class int) string {
	if class < 0 || class >= len(m.Labels) {
		return "?"
	}
	return m.Labels[class]
}

// Quantized reports whether the model is stored in int8 form.
func (m *Model) Quantized() bool { return m.Quant != nil }

// Write gob-encodes the model to w.
func (m *Model) Write(w io.Writer) error {
	if err := gob.NewEncoder(w).Encode(m); err != nil {
		return fmt.Errorf("model: encode: %w", err)
	}
	return nil
}

// Save gob-encodes the model to path, atomically: encode to a temp file in
// the same directory, then rename into place, so a failed write never
// truncates a model that readers (the app, another learn run) rely on.
func (m *Model) Save(path string) error {
	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp*")
	if err != nil {
		return err
	}
	tmp := f.Name()
	if err := m.Write(f); err != nil {
		f.Close()
		os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}

// maxModelBytes caps how much a model file can decode into, so a corrupt or
// malicious gob payload can't exhaust memory (encoding/gob is not hardened
// against untrusted input). Real models are well under a megabyte.
const maxModelBytes = 64 << 20

// Read decodes a model from r, reconstructing float weights if it was quantised.
func Read(r io.Reader) (*Model, error) {
	var m Model
	if err := gob.NewDecoder(io.LimitReader(r, maxModelBytes)).Decode(&m); err != nil {
		return nil, fmt.Errorf("model: decode: %w", err)
	}
	if m.Quant != nil {
		if err := m.Quant.materialize(m.Net); err != nil {
			return nil, err
		}
	}
	return &m, nil
}

// Load reads a model previously written by Save.
func Load(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	m, err := Read(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return m, nil
}
