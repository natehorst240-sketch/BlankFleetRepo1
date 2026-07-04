package imageprep

import (
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
)

// NormalizeLineHeight prepares a text-line grid for the CRNN: crop to the
// ink's bounding box (small margin), scale to the given height preserving
// aspect ratio, and pad the width up to a multiple of 4 (the CRNN's two 2×2
// pools). Returns a blank 4-column grid if the line holds no ink.
func (g *Grid) NormalizeLineHeight(height int) *Grid {
	x0, y0, x1, y1, found := g.boundingBox(0.15)
	if !found {
		return &Grid{W: 4, H: height, Data: make([]float64, 4*height)}
	}
	// One pixel of margin keeps strokes off the hard edge.
	if x0 > 0 {
		x0--
	}
	if y0 > 0 {
		y0--
	}
	if x1 < g.W-1 {
		x1++
	}
	if y1 < g.H-1 {
		y1++
	}
	cw, ch := x1-x0+1, y1-y0+1
	scale := float64(height) / float64(ch)
	dw := int(math.Round(float64(cw) * scale))
	if dw < 1 {
		dw = 1
	}
	scaled := g.resizeRegion(x0, y0, cw, ch, dw, height)

	w := (dw + 3) / 4 * 4 // pad to a multiple of 4
	out := &Grid{W: w, H: height, Data: make([]float64, w*height)}
	for y := 0; y < height; y++ {
		copy(out.Data[y*w:y*w+dw], scaled[y*dw:(y+1)*dw])
	}
	return out
}

// CropRows extracts the full-width band of rows [y0,y1] as its own grid
// (used to hand one segmented text line to the CRNN or the line corpus).
func (g *Grid) CropRows(y0, y1 int) *Grid {
	if y0 < 0 {
		y0 = 0
	}
	if y1 >= g.H {
		y1 = g.H - 1
	}
	h := y1 - y0 + 1
	sub := &Grid{W: g.W, H: h, Data: make([]float64, g.W*h)}
	copy(sub.Data, g.Data[y0*g.W:(y1+1)*g.W])
	return sub
}

// SaveGridPNG writes any Grid as a grayscale PNG (dark ink on white paper),
// used to persist line crops for the CRNN training corpus.
func SaveGridPNG(path string, g *Grid) error {
	if g.W <= 0 || g.H <= 0 || len(g.Data) != g.W*g.H {
		return fmt.Errorf("imageprep: invalid grid %dx%d (%d px)", g.W, g.H, len(g.Data))
	}
	img := image.NewGray(image.Rect(0, 0, g.W, g.H))
	for i, v := range g.Data {
		if v < 0 {
			v = 0
		} else if v > 1 {
			v = 1
		}
		img.Pix[i] = uint8(255 * (1 - v))
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return png.Encode(f, img)
}
