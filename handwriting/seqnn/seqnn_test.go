package seqnn

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

// TestCTCGradientCheck verifies the CTC gradient against finite differences.
func TestCTCGradientCheck(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	T, K := 7, 5
	logits := make([]float64, T*K)
	for i := range logits {
		logits[i] = rng.NormFloat64()
	}
	label := []int{2, 3, 2} // includes a repeat-after-other and distinct classes

	loss, grad, ok := ctcLoss(logits, T, K, label)
	if !ok {
		t.Fatal("label should be reachable")
	}
	if loss <= 0 {
		t.Fatalf("loss should be positive, got %v", loss)
	}
	const eps = 1e-6
	for i := range logits {
		orig := logits[i]
		logits[i] = orig + eps
		up, _, _ := ctcLoss(logits, T, K, label)
		logits[i] = orig - eps
		down, _, _ := ctcLoss(logits, T, K, label)
		logits[i] = orig
		numeric := (up - down) / (2 * eps)
		if diff := math.Abs(numeric - grad[i]); diff > 1e-5*(1+math.Abs(numeric)) {
			t.Fatalf("grad[%d]: analytic %.8g vs numeric %.8g", i, grad[i], numeric)
		}
	}
}

func TestCTCUnreachableLabel(t *testing.T) {
	// 2 timesteps cannot emit 3 characters.
	logits := make([]float64, 2*4)
	if _, _, ok := ctcLoss(logits, 2, 4, []int{1, 2, 3}); ok {
		t.Fatal("expected unreachable label to report ok=false")
	}
	// Repeated character needs a blank between: "11" needs >= 3 steps.
	if _, _, ok := ctcLoss(logits, 2, 4, []int{1, 1}); ok {
		t.Fatal("expected repeated label in 2 steps to be unreachable")
	}
}

func TestDecodeGreedyCollapse(t *testing.T) {
	// Timestep argmaxes: 1 1 0 1 2 2 -> "1", "1", "2" (repeat split by blank).
	K := 3
	rows := [][]int{{1}, {1}, {0}, {1}, {2}, {2}}
	logits := make([]float64, len(rows)*K)
	for t2, r := range rows {
		for k := 0; k < K; k++ {
			logits[t2*K+k] = -5
		}
		logits[t2*K+r[0]] = 5
	}
	classes, confs, spans := decodeGreedy(logits, len(rows), K)
	want := []int{1, 1, 2}
	if len(classes) != len(want) {
		t.Fatalf("decoded %v, want %v", classes, want)
	}
	for i := range want {
		if classes[i] != want[i] {
			t.Fatalf("decoded %v, want %v", classes, want)
		}
	}
	if len(confs) != 3 || len(spans) != 3 || spans[2] != [2]int{4, 5} {
		t.Fatalf("bad confs/spans: %v %v", confs, spans)
	}
}

// TestModelGradientCheck runs finite differences through the ENTIRE CRNN —
// conv, pooling, both RNN directions, output layer, and CTC — on a tiny model.
func TestModelGradientCheck(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	m := New(8, 2, 3, 4, []string{"A", "B"}, rng)
	w := 16
	pix := make([]float64, 8*w)
	for i := range pix {
		pix[i] = rng.Float64() * 0.9
	}
	label := []int{1, 2} // "AB"

	loss := func() float64 {
		cc := m.forward(pix, w)
		l, _, ok := ctcLoss(cc.logits, cc.T, m.numClasses(), label)
		if !ok {
			t.Fatal("unreachable label in gradient check")
		}
		return l
	}

	g := m.newGrads()
	if _, ok := m.backward(pix, w, label, g); !ok {
		t.Fatal("backward reported unreachable")
	}

	const eps = 1e-5
	check := func(name string, w []float64, grad []float64) {
		for i := range w {
			orig := w[i]
			w[i] = orig + eps
			up := loss()
			w[i] = orig - eps
			down := loss()
			w[i] = orig
			numeric := (up - down) / (2 * eps)
			if diff := math.Abs(numeric - grad[i]); diff > 2e-4*(1+math.Abs(numeric)) {
				t.Fatalf("%s[%d]: analytic %.6g vs numeric %.6g", name, i, grad[i], numeric)
			}
		}
	}
	check("K1", m.K1, g.k1)
	check("CB1", m.CB1, g.cb1)
	check("K2", m.K2, g.k2)
	check("CB2", m.CB2, g.cb2)
	check("Fwd.Wx", m.Fwd.Wx, g.fwd.wx)
	check("Fwd.Wh", m.Fwd.Wh, g.fwd.wh)
	check("Fwd.B", m.Fwd.B, g.fwd.b)
	check("Bwd.Wx", m.Bwd.Wx, g.bwd.wx)
	check("Bwd.Wh", m.Bwd.Wh, g.bwd.wh)
	check("Bwd.B", m.Bwd.B, g.bwd.b)
	check("Wo", m.Wo, g.wo)
	check("Bo", m.Bo, g.bo)
}

// synthLine draws a sequence of two synthetic "characters" — a vertical bar
// (V) and a horizontal bar (H) — into a height-16 line grid.
func synthLine(text string, rng *rand.Rand) ([]float64, int) {
	const h, cell = 16, 12
	w := cell * (len(text) + 1)
	pix := make([]float64, h*w)
	for i, ch := range text {
		ox := cell/2 + i*cell + rng.Intn(3)
		switch ch {
		case 'V':
			for y := 2; y < 14; y++ {
				pix[y*w+ox+3] = 1
				pix[y*w+ox+4] = 1
			}
		case 'H':
			for x := 0; x < 8; x++ {
				pix[7*w+ox+x] = 1
				pix[8*w+ox+x] = 1
			}
		}
	}
	return pix, w
}

// TestCRNNLearnsSequences is the end-to-end proof: the CRNN learns to read
// multi-character sequences with NO segmentation information at all.
func TestCRNNLearnsSequences(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	m := New(16, 4, 8, 24, []string{"V", "H"}, rng)

	texts := []string{"V", "H", "VH", "HV", "VV", "HH", "VHV", "HVH", "VVH", "HVV"}
	var samples []Sample
	for round := 0; round < 6; round++ {
		for _, txt := range texts {
			pix, w := synthLine(txt, rng)
			label := make([]int, len(txt))
			for i, ch := range txt {
				label[i] = m.ClassOf(string(ch))
			}
			samples = append(samples, Sample{Pixels: pix, W: w, Label: label})
		}
	}

	cfg := DefaultTrainConfig()
	cfg.Epochs = 60
	cfg.LearningRate = 0.03
	if err := m.Train(cfg, samples, nil); err != nil {
		t.Fatal(err)
	}

	correct := 0
	for _, txt := range texts {
		pix, w := synthLine(txt, rng)
		got, _ := m.Read(pix, w)
		if got == txt {
			correct++
		}
	}
	if correct < 9 {
		t.Fatalf("CRNN read only %d/10 held-out sequences correctly", correct)
	}
}

func TestModelSaveLoadRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	m := New(8, 2, 2, 3, []string{"A"}, rng)
	path := filepath.Join(t.TempDir(), "seq.gob")
	if err := m.Save(path); err != nil {
		t.Fatal(err)
	}
	m2, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if m2.Height != m.Height || len(m2.Wo) != len(m.Wo) || m2.Labels[0] != "A" {
		t.Fatal("round-trip mismatch")
	}
	_ = os.Remove(path)
}
