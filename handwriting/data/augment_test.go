package data

import (
	"math/rand"
	"testing"

	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/imageprep"
)

// barGlyph builds a simple synthetic glyph: a thick vertical bar with a foot,
// asymmetric enough that rotations/shears visibly move ink.
func barGlyph() []float64 {
	side := imageprep.Side
	pix := make([]float64, side*side)
	for y := 4; y < 24; y++ {
		for x := 12; x <= 14; x++ {
			pix[y*side+x] = 1
		}
	}
	for x := 12; x < 20; x++ { // foot, like an "L"
		pix[23*side+x] = 1
	}
	g := &imageprep.Grid{W: side, H: side, Data: pix}
	return g.Normalize()
}

func TestAugmentGrowsDatasetAndKeepsLabels(t *testing.T) {
	ds := &Dataset{Rows: imageprep.Side, Cols: imageprep.Side}
	ds.Samples = []Sample{
		{Pixels: barGlyph(), Label: 3, Rows: imageprep.Side, Cols: imageprep.Side},
		{Pixels: barGlyph(), Label: 7, Rows: imageprep.Side, Cols: imageprep.Side},
	}
	ds.Augment(4, rand.New(rand.NewSource(1)))

	if got, want := len(ds.Samples), 2*(4+1); got != want {
		t.Fatalf("augmented size = %d, want %d", got, want)
	}
	counts := map[int]int{}
	for _, s := range ds.Samples {
		counts[s.Label]++
		if len(s.Pixels) != imageprep.Side*imageprep.Side {
			t.Fatalf("sample has %d pixels, want %d", len(s.Pixels), imageprep.Side*imageprep.Side)
		}
		for _, v := range s.Pixels {
			if v < 0 || v > 1 {
				t.Fatalf("pixel out of range: %v", v)
			}
		}
	}
	if counts[3] != 5 || counts[7] != 5 {
		t.Fatalf("label counts wrong: %v", counts)
	}
}

func TestDistortChangesGlyphButKeepsInk(t *testing.T) {
	orig := barGlyph()
	rng := rand.New(rand.NewSource(42))
	changed := false
	for i := 0; i < 5; i++ {
		d := Distort(orig, imageprep.Side, imageprep.Side, rng)
		var ink float64
		for _, v := range d {
			ink += v
		}
		if ink == 0 {
			t.Fatalf("distorted copy %d lost all ink", i)
		}
		for j := range d {
			if d[j] != orig[j] {
				changed = true
				break
			}
		}
	}
	if !changed {
		t.Fatal("five distorted copies were all pixel-identical to the original")
	}
}

func TestDistortDeterministicForSeed(t *testing.T) {
	orig := barGlyph()
	a := Distort(orig, imageprep.Side, imageprep.Side, rand.New(rand.NewSource(9)))
	b := Distort(orig, imageprep.Side, imageprep.Side, rand.New(rand.NewSource(9)))
	for i := range a {
		if a[i] != b[i] {
			t.Fatal("same seed produced different distortions")
		}
	}
}
