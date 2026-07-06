package data

import (
	"math"
	"math/rand"

	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/imageprep"
)

// Augment appends n randomly distorted copies of every sample, in place. This
// is how the model gets robust to *sloppy* writing without needing thousands of
// real examples: each glyph is re-seen slanted, rotated, stretched, and with a
// thicker or thinner pen stroke — the exact ways a rushed sign-off deviates
// from a careful one. Every copy is re-run through the standard imageprep
// normalisation, so augmented glyphs stay in the same frame the recognizer
// produces at inference time.
//
// The distortions are deliberately modest (±12° rotation, ±0.25 shear, ±15%
// per-axis scale, one step of stroke dilation/erosion): enough to cover natural
// hand variation, not enough to turn one character into another.
func (d *Dataset) Augment(n int, rng *rand.Rand) {
	if n <= 0 || len(d.Samples) == 0 {
		return
	}
	orig := d.Samples
	out := make([]Sample, 0, len(orig)*(n+1))
	out = append(out, orig...)
	for _, s := range orig {
		for i := 0; i < n; i++ {
			out = append(out, Sample{
				Pixels: Distort(s.Pixels, s.Rows, s.Cols, rng),
				Label:  s.Label,
				Rows:   imageprep.Side,
				Cols:   imageprep.Side,
			})
		}
	}
	d.Samples = out
	d.Rows, d.Cols = imageprep.Side, imageprep.Side
}

// Distort returns one randomly warped copy of a glyph: a small random affine
// transform (rotation, shear, anisotropic scale) sampled bilinearly, followed
// by an optional stroke thickness change, then MNIST-style re-normalisation so
// the result is a Side×Side vector centred like every other model input.
func Distort(pixels []float64, rows, cols int, rng *rand.Rand) []float64 {
	theta := (rng.Float64()*2 - 1) * 0.21 // ~±12°
	shear := (rng.Float64()*2 - 1) * 0.25
	sx := 0.85 + rng.Float64()*0.30
	sy := 0.85 + rng.Float64()*0.30

	// Forward map M = R(θ)·Shear·Scale about the image centre.
	cosT, sinT := math.Cos(theta), math.Sin(theta)
	a := cosT * sx
	b := cosT*shear*sy - sinT*sy
	c := sinT * sx
	e := sinT*shear*sy + cosT*sy
	det := a*e - b*c
	if math.Abs(det) < 1e-9 {
		return append([]float64(nil), pixels...) // degenerate; keep original
	}
	// Inverse map (dest -> source) for sampling.
	ia, ib := e/det, -b/det
	ic, ie := -c/det, a/det

	cx, cy := float64(cols-1)/2, float64(rows-1)/2
	warped := make([]float64, rows*cols)
	for y := 0; y < rows; y++ {
		for x := 0; x < cols; x++ {
			u, v := float64(x)-cx, float64(y)-cy
			srcX := ia*u + ib*v + cx
			srcY := ic*u + ie*v + cy
			warped[y*cols+x] = bilinear(pixels, rows, cols, srcX, srcY)
		}
	}

	// Stroke weight jitter: a heavier or lighter pen, one pixel either way.
	switch rng.Intn(3) {
	case 0:
		warped = morphCross(warped, rows, cols, math.Max)
	case 1:
		warped = morphCross(warped, rows, cols, math.Min)
	}

	g := &imageprep.Grid{W: cols, H: rows, Data: warped}
	return g.Normalize()
}

// bilinear samples pixels at a fractional coordinate; out of bounds reads 0.
func bilinear(pix []float64, rows, cols int, x, y float64) float64 {
	x0, y0 := int(math.Floor(x)), int(math.Floor(y))
	fx, fy := x-float64(x0), y-float64(y0)
	at := func(xx, yy int) float64 {
		if xx < 0 || yy < 0 || xx >= cols || yy >= rows {
			return 0
		}
		return pix[yy*cols+xx]
	}
	return at(x0, y0)*(1-fx)*(1-fy) +
		at(x0+1, y0)*fx*(1-fy) +
		at(x0, y0+1)*(1-fx)*fy +
		at(x0+1, y0+1)*fx*fy
}

// morphCross applies a 3×3-cross morphological pass: math.Max dilates the
// stroke (thicker pen), math.Min erodes it (finer pen).
func morphCross(pix []float64, rows, cols int, op func(float64, float64) float64) []float64 {
	out := make([]float64, len(pix))
	at := func(x, y int) float64 {
		if x < 0 || y < 0 || x >= cols || y >= rows {
			// neutral element: 0 for dilation; for erosion the border acts blank
			return 0
		}
		return pix[y*cols+x]
	}
	for y := 0; y < rows; y++ {
		for x := 0; x < cols; x++ {
			v := at(x, y)
			v = op(v, at(x-1, y))
			v = op(v, at(x+1, y))
			v = op(v, at(x, y-1))
			v = op(v, at(x, y+1))
			out[y*cols+x] = v
		}
	}
	return out
}
