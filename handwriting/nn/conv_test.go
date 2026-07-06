package nn

import (
	"math"
	"math/rand"
	"testing"
)

// TestConvNetGradientCheck verifies every analytic gradient against a central
// finite difference on a tiny network. This is the proof the hand-written
// conv/pool/dense backprop chain is correct.
func TestConvNetGradientCheck(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	c := NewConvNet(8, 8, 2, 3, 5, 4, rng)

	x := make([]float64, 8*8)
	for i := range x {
		x[i] = rng.Float64()
	}
	target := make([]float64, 4)
	target[2] = 1

	loss := func() float64 {
		cc := c.newCache()
		out := c.forward(x, cc)
		return -math.Log(out[2] + 1e-12)
	}

	g := c.newGrads()
	cc := c.newCache()
	c.backward(x, target, cc, g)

	const eps = 1e-5
	check := func(name string, w, grad []float64) {
		for i := range w {
			orig := w[i]
			w[i] = orig + eps
			up := loss()
			w[i] = orig - eps
			down := loss()
			w[i] = orig
			numeric := (up - down) / (2 * eps)
			if diff := math.Abs(numeric - grad[i]); diff > 1e-4*(1+math.Abs(numeric)) {
				t.Fatalf("%s[%d]: analytic %.6g vs numeric %.6g", name, i, grad[i], numeric)
			}
		}
	}
	check("K1", c.K1, g.k1)
	check("B1", c.B1, g.b1)
	check("K2", c.K2, g.k2)
	check("B2", c.B2, g.b2)
	check("FW1", c.FW1, g.fw1)
	check("FB1", c.FB1, g.fb1)
	check("FW2", c.FW2, g.fw2)
	check("FB2", c.FB2, g.fb2)
}

// TestConvNetLearnsPatterns trains on two clearly distinct synthetic glyph
// patterns and expects perfect separation — a convergence smoke test.
func TestConvNetLearnsPatterns(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	c := NewConvNet(8, 8, 2, 3, 8, 2, rng)

	mk := func(vertical bool, jitter float64) []float64 {
		v := make([]float64, 64)
		for i := 0; i < 8; i++ {
			if vertical {
				v[i*8+3] = 1 - jitter*rng.Float64()
			} else {
				v[3*8+i] = 1 - jitter*rng.Float64()
			}
		}
		return v
	}
	var inputs, targets [][]float64
	var labels []int
	for i := 0; i < 40; i++ {
		vert := i%2 == 0
		inputs = append(inputs, mk(vert, 0.3))
		y := make([]float64, 2)
		lbl := 0
		if !vert {
			lbl = 1
		}
		y[lbl] = 1
		targets = append(targets, y)
		labels = append(labels, lbl)
	}

	cfg := Config{Epochs: 15, BatchSize: 8, LearningRate: 0.05,
		Momentum: 0.9, L2: 1e-4, Seed: 1}
	if err := c.Train(cfg, inputs, targets, nil); err != nil {
		t.Fatal(err)
	}
	if acc := c.Evaluate(inputs, labels); acc < 1.0 {
		t.Fatalf("expected perfect separation of bar orientations, got %.2f", acc)
	}
}
