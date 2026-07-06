package nn

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sync"
)

// ConvNet is a small convolutional classifier for Side×Side glyphs:
//
//	conv3×3(1→C1) · ReLU · maxpool2 · conv3×3(C1→C2) · ReLU · maxpool2
//	→ flatten → dense(Hidden) · ReLU → dense(Classes) · softmax
//
// Unlike the MLP, the conv layers see local stroke structure and reuse the
// same filters everywhere on the glyph, which is what buys robustness to the
// stroke-position jitter of sloppy handwriting. Everything — forward,
// backprop through pooling and convolution, SGD with momentum — is written
// out by hand on the standard library, matching the spirit of the rest of
// this package.
//
// Exported fields gob-serialise so a trained ConvNet rides inside model.Model
// exactly like the MLP does.
type ConvNet struct {
	H, W            int // input glyph dimensions
	C1, C2          int // channels after conv1 / conv2
	Hidden, Classes int

	K1, B1   []float64 // conv1 kernels C1×1×3×3, biases C1
	K2, B2   []float64 // conv2 kernels C2×C1×3×3, biases C2
	FW1, FB1 []float64 // dense 1: Hidden×feat, Hidden
	FW2, FB2 []float64 // dense 2: Classes×Hidden, Classes

	// momentum buffers (not serialised; rebuilt per training run)
	vel *convGrads
}

// feat is the flattened feature length after the two pool layers.
func (c *ConvNet) feat() int { return c.C2 * (c.H / 4) * (c.W / 4) }

// NewConvNet builds a He-initialised network for h×w inputs.
func NewConvNet(h, w, c1, c2, hidden, classes int, rng *rand.Rand) *ConvNet {
	if h%4 != 0 || w%4 != 0 {
		panic("nn: conv input dims must be divisible by 4 (two 2×2 pools)")
	}
	c := &ConvNet{H: h, W: w, C1: c1, C2: c2, Hidden: hidden, Classes: classes}
	c.K1 = HeSlice(c1*1*9, 9, rng)
	c.B1 = make([]float64, c1)
	c.K2 = HeSlice(c2*c1*9, c1*9, rng)
	c.B2 = make([]float64, c2)
	c.FW1 = HeSlice(hidden*c.feat(), c.feat(), rng)
	c.FB1 = make([]float64, hidden)
	c.FW2 = HeSlice(classes*hidden, hidden, rng)
	c.FB2 = make([]float64, classes)
	return c
}

func HeSlice(n, fanIn int, rng *rand.Rand) []float64 {
	std := math.Sqrt(2.0 / float64(fanIn))
	out := make([]float64, n)
	for i := range out {
		out[i] = rng.NormFloat64() * std
	}
	return out
}

// --- primitive ops -----------------------------------------------------------

// conv3x3 computes a same-size 3×3 convolution with zero padding.
// in: cin×h×w, kernels: cout×cin×3×3, out: cout×h×w.
func Conv3x3(in []float64, cin, h, w int, k, b []float64, cout int, out []float64) {
	for o := 0; o < cout; o++ {
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				sum := b[o]
				for i := 0; i < cin; i++ {
					kbase := ((o*cin)+i)*9 + 4 // centre tap
					ibase := (i*h+y)*w + x
					for ky := -1; ky <= 1; ky++ {
						yy := y + ky
						if yy < 0 || yy >= h {
							continue
						}
						for kx := -1; kx <= 1; kx++ {
							xx := x + kx
							if xx < 0 || xx >= w {
								continue
							}
							sum += k[kbase+ky*3+kx] * in[ibase+ky*w+kx]
						}
					}
				}
				out[(o*h+y)*w+x] = sum
			}
		}
	}
}

// conv3x3Back accumulates kernel/bias gradients and computes the input
// gradient for a same-size 3×3 convolution.
func Conv3x3Back(in []float64, cin, h, w int, k []float64, cout int,
	dOut []float64, dK, dB, dIn []float64) {
	for o := 0; o < cout; o++ {
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				g := dOut[(o*h+y)*w+x]
				if g == 0 {
					continue
				}
				dB[o] += g
				for i := 0; i < cin; i++ {
					kbase := ((o*cin)+i)*9 + 4
					ibase := (i*h+y)*w + x
					for ky := -1; ky <= 1; ky++ {
						yy := y + ky
						if yy < 0 || yy >= h {
							continue
						}
						for kx := -1; kx <= 1; kx++ {
							xx := x + kx
							if xx < 0 || xx >= w {
								continue
							}
							dK[kbase+ky*3+kx] += g * in[ibase+ky*w+kx]
							if dIn != nil {
								dIn[ibase+ky*w+kx] += g * k[kbase+ky*3+kx]
							}
						}
					}
				}
			}
		}
	}
}

// maxPool2 halves each spatial dimension, recording the argmax for backprop.
func MaxPool2(in []float64, c, h, w int, out []float64, idx []int) {
	oh, ow := h/2, w/2
	for ch := 0; ch < c; ch++ {
		for y := 0; y < oh; y++ {
			for x := 0; x < ow; x++ {
				best, bi := math.Inf(-1), 0
				for dy := 0; dy < 2; dy++ {
					for dx := 0; dx < 2; dx++ {
						p := (ch*h+2*y+dy)*w + 2*x + dx
						if in[p] > best {
							best, bi = in[p], p
						}
					}
				}
				o := (ch*oh+y)*ow + x
				out[o] = best
				idx[o] = bi
			}
		}
	}
}

func ReluInPlace(v []float64) {
	for i, x := range v {
		if x < 0 {
			v[i] = 0
		}
	}
}

// --- forward / backward -------------------------------------------------------

// convCache holds one sample's intermediate activations for backprop.
type convCache struct {
	z1, p1 []float64 // conv1 pre-relu (relu applied in place), pooled
	i1     []int
	z2, p2 []float64
	i2     []int
	z3     []float64 // dense hidden pre-relu (relu in place)
	out    []float64
}

func (c *ConvNet) newCache() *convCache {
	h2, w2 := c.H/2, c.W/2
	h4, w4 := c.H/4, c.W/4
	return &convCache{
		z1:  make([]float64, c.C1*c.H*c.W),
		p1:  make([]float64, c.C1*h2*w2),
		i1:  make([]int, c.C1*h2*w2),
		z2:  make([]float64, c.C2*h2*w2),
		p2:  make([]float64, c.C2*h4*w4),
		i2:  make([]int, c.C2*h4*w4),
		z3:  make([]float64, c.Hidden),
		out: make([]float64, c.Classes),
	}
}

func (c *ConvNet) forward(x []float64, cc *convCache) []float64 {
	Conv3x3(x, 1, c.H, c.W, c.K1, c.B1, c.C1, cc.z1)
	ReluInPlace(cc.z1)
	MaxPool2(cc.z1, c.C1, c.H, c.W, cc.p1, cc.i1)

	h2, w2 := c.H/2, c.W/2
	Conv3x3(cc.p1, c.C1, h2, w2, c.K2, c.B2, c.C2, cc.z2)
	ReluInPlace(cc.z2)
	MaxPool2(cc.z2, c.C2, h2, w2, cc.p2, cc.i2)

	feat := cc.p2
	for j := 0; j < c.Hidden; j++ {
		s := c.FB1[j]
		row := c.FW1[j*len(feat):]
		for i, f := range feat {
			s += row[i] * f
		}
		cc.z3[j] = s
	}
	ReluInPlace(cc.z3)

	maxZ := math.Inf(-1)
	for k := 0; k < c.Classes; k++ {
		s := c.FB2[k]
		row := c.FW2[k*c.Hidden:]
		for j, h := range cc.z3 {
			s += row[j] * h
		}
		cc.out[k] = s
		if s > maxZ {
			maxZ = s
		}
	}
	var sum float64
	for k := range cc.out {
		cc.out[k] = math.Exp(cc.out[k] - maxZ)
		sum += cc.out[k]
	}
	for k := range cc.out {
		cc.out[k] /= sum
	}
	return cc.out
}

// convGrads mirrors the parameter slices.
type convGrads struct {
	k1, b1, k2, b2, fw1, fb1, fw2, fb2 []float64
}

func (c *ConvNet) newGrads() *convGrads {
	return &convGrads{
		k1: make([]float64, len(c.K1)), b1: make([]float64, len(c.B1)),
		k2: make([]float64, len(c.K2)), b2: make([]float64, len(c.B2)),
		fw1: make([]float64, len(c.FW1)), fb1: make([]float64, len(c.FB1)),
		fw2: make([]float64, len(c.FW2)), fb2: make([]float64, len(c.FB2)),
	}
}

// backward accumulates one sample's gradients into g and returns the loss.
func (c *ConvNet) backward(x, target []float64, cc *convCache, g *convGrads) float64 {
	out := c.forward(x, cc)
	var loss float64
	delta4 := make([]float64, c.Classes)
	for k := 0; k < c.Classes; k++ {
		if target[k] != 0 {
			loss -= target[k] * math.Log(out[k]+1e-12)
		}
		delta4[k] = out[k] - target[k]
	}

	// dense 2
	delta3 := make([]float64, c.Hidden)
	for k := 0; k < c.Classes; k++ {
		d := delta4[k]
		g.fb2[k] += d
		row := c.FW2[k*c.Hidden:]
		grow := g.fw2[k*c.Hidden:]
		for j := 0; j < c.Hidden; j++ {
			grow[j] += d * cc.z3[j]
			delta3[j] += d * row[j]
		}
	}
	for j := range delta3 {
		if cc.z3[j] <= 0 { // relu' (z3 holds post-relu values; 0 ⇒ blocked)
			delta3[j] = 0
		}
	}

	// dense 1
	feat := cc.p2
	dFeat := make([]float64, len(feat))
	for j := 0; j < c.Hidden; j++ {
		d := delta3[j]
		if d == 0 {
			continue
		}
		g.fb1[j] += d
		row := c.FW1[j*len(feat):]
		grow := g.fw1[j*len(feat):]
		for i := range feat {
			grow[i] += d * feat[i]
			dFeat[i] += d * row[i]
		}
	}

	// unpool 2 → relu' → conv2 backward
	h2, w2 := c.H/2, c.W/2
	dz2 := make([]float64, c.C2*h2*w2)
	for o, src := range cc.i2 {
		if cc.z2[src] > 0 {
			dz2[src] += dFeat[o]
		}
	}
	dp1 := make([]float64, c.C1*h2*w2)
	Conv3x3Back(cc.p1, c.C1, h2, w2, c.K2, c.C2, dz2, g.k2, g.b2, dp1)

	// unpool 1 → relu' → conv1 backward (input grad not needed)
	dz1 := make([]float64, c.C1*c.H*c.W)
	for o, src := range cc.i1 {
		if cc.z1[src] > 0 {
			dz1[src] += dp1[o]
		}
	}
	Conv3x3Back(x, 1, c.H, c.W, c.K1, c.C1, dz1, g.k1, g.b1, nil)

	return loss
}

// --- public API (mirrors Network) ---------------------------------------------

// Predict returns class probabilities for one glyph vector.
func (c *ConvNet) Predict(input []float64) []float64 {
	cc := c.newCache()
	out := c.forward(input, cc)
	return append([]float64(nil), out...)
}

// Classify returns the arg-max class and its probability.
func (c *ConvNet) Classify(input []float64) (int, float64) {
	p := c.Predict(input)
	class, prob := 0, 0.0
	for i, v := range p {
		if v > prob {
			prob, class = v, i
		}
	}
	return class, prob
}

// Evaluate returns top-1 accuracy over a labelled set.
func (c *ConvNet) Evaluate(inputs [][]float64, labels []int) float64 {
	if len(inputs) == 0 {
		return 0
	}
	correct := 0
	for i, in := range inputs {
		if cl, _ := c.Classify(in); cl == labels[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(inputs))
}

// Train runs mini-batch SGD with momentum and L2, parallelising the per-sample
// forward/backward passes across CPU cores within each batch.
func (c *ConvNet) Train(cfg Config, inputs, targets [][]float64, onEpoch func(int, float64)) error {
	if len(inputs) != len(targets) {
		return fmt.Errorf("nn: %d inputs but %d targets", len(inputs), len(targets))
	}
	if len(inputs) == 0 {
		return fmt.Errorf("nn: no training samples")
	}
	if cfg.BatchSize <= 0 {
		return fmt.Errorf("nn: batch size must be > 0 (got %d)", cfg.BatchSize)
	}
	in := c.H * c.W
	for i := range inputs {
		if len(inputs[i]) != in {
			return fmt.Errorf("nn: input[%d] has len %d, want %d", i, len(inputs[i]), in)
		}
		if len(targets[i]) != c.Classes {
			return fmt.Errorf("nn: target[%d] has len %d, want %d", i, len(targets[i]), c.Classes)
		}
	}
	rng := rand.New(rand.NewSource(cfg.Seed))
	c.vel = c.newGrads()

	workers := runtime.NumCPU()
	if workers > 8 {
		workers = 8
	}
	order := make([]int, len(inputs))
	for i := range order {
		order[i] = i
	}

	for epoch := 1; epoch <= cfg.Epochs; epoch++ {
		rng.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
		var epochLoss float64
		var batches int
		for start := 0; start < len(order); start += cfg.BatchSize {
			end := start + cfg.BatchSize
			if end > len(order) {
				end = len(order)
			}
			batch := order[start:end]

			partGrads := make([]*convGrads, workers)
			partLoss := make([]float64, workers)
			var wg sync.WaitGroup
			for wkr := 0; wkr < workers; wkr++ {
				wg.Add(1)
				go func(wkr int) {
					defer wg.Done()
					g := c.newGrads()
					cc := c.newCache()
					for bi := wkr; bi < len(batch); bi += workers {
						s := batch[bi]
						partLoss[wkr] += c.backward(inputs[s], targets[s], cc, g)
					}
					partGrads[wkr] = g
				}(wkr)
			}
			wg.Wait()

			total := c.newGrads()
			var loss float64
			for wkr := 0; wkr < workers; wkr++ {
				loss += partLoss[wkr]
				addInto(total.k1, partGrads[wkr].k1)
				addInto(total.b1, partGrads[wkr].b1)
				addInto(total.k2, partGrads[wkr].k2)
				addInto(total.b2, partGrads[wkr].b2)
				addInto(total.fw1, partGrads[wkr].fw1)
				addInto(total.fb1, partGrads[wkr].fb1)
				addInto(total.fw2, partGrads[wkr].fw2)
				addInto(total.fb2, partGrads[wkr].fb2)
			}
			c.step(cfg, total, float64(len(batch)))
			epochLoss += loss / float64(len(batch))
			batches++
		}
		if onEpoch != nil {
			onEpoch(epoch, epochLoss/float64(batches))
		}
	}
	return nil
}

func addInto(dst, src []float64) {
	for i := range src {
		dst[i] += src[i]
	}
}

// step applies one momentum + L2 update from summed batch gradients.
func (c *ConvNet) step(cfg Config, g *convGrads, batch float64) {
	upd := func(w, grad, vel []float64, l2 bool) {
		for i := range w {
			gv := grad[i] / batch
			if l2 {
				gv += cfg.L2 * w[i]
			}
			vel[i] = cfg.Momentum*vel[i] - cfg.LearningRate*gv
			w[i] += vel[i]
		}
	}
	upd(c.K1, g.k1, c.vel.k1, true)
	upd(c.B1, g.b1, c.vel.b1, false)
	upd(c.K2, g.k2, c.vel.k2, true)
	upd(c.B2, g.b2, c.vel.b2, false)
	upd(c.FW1, g.fw1, c.vel.fw1, true)
	upd(c.FB1, g.fb1, c.vel.fb1, false)
	upd(c.FW2, g.fw2, c.vel.fw2, true)
	upd(c.FB2, g.fb2, c.vel.fb2, false)
}
