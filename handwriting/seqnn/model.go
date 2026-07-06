package seqnn

import (
	"encoding/gob"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/natehorst240-sketch/ocrdocumentverify/handwriting/nn"
)

// Model is the CRNN line recognizer:
//
//	line image (Height × W, ink in [0,1])
//	→ conv3×3(1→C1) · ReLU · pool2 → conv3×3(C1→C2) · ReLU · pool2
//	→ one feature column per 4 source columns (F = C2·Height/4)
//	→ bidirectional RNN (Hidden per direction)
//	→ dense → K = len(Labels)+1 logits per timestep (class 0 = CTC blank)
//
// Labels[i] is the character emitted by class i+1; a space can be an ordinary
// class, so the model learns word gaps directly from the training text.
type Model struct {
	Height int // input line height; width varies per line
	C1, C2 int
	Hidden int
	Labels []string

	K1, CB1  []float64 // conv1 kernels C1×1×3×3 and biases
	K2, CB2  []float64 // conv2 kernels C2×C1×3×3 and biases
	Fwd, Bwd RNNDir
	Wo, Bo   []float64 // K×(2·Hidden), K

	Dataset  string  // provenance
	Accuracy float64 // training-time sequence accuracy (for reporting)

	vel *seqGrads // momentum, not serialised
}

// New builds a He-initialised CRNN. height must be divisible by 4.
func New(height, c1, c2, hidden int, labels []string, rng *rand.Rand) *Model {
	if height%4 != 0 {
		panic("seqnn: height must be divisible by 4")
	}
	m := &Model{Height: height, C1: c1, C2: c2, Hidden: hidden,
		Labels: append([]string(nil), labels...)}
	feat := m.featSize()
	K := m.numClasses()
	m.K1 = nn.HeSlice(c1*9, 9, rng)
	m.CB1 = make([]float64, c1)
	m.K2 = nn.HeSlice(c2*c1*9, c1*9, rng)
	m.CB2 = make([]float64, c2)
	m.Fwd = RNNDir{F: feat, H: hidden,
		Wx: nn.HeSlice(hidden*feat, feat, rng),
		Wh: nn.HeSlice(hidden*hidden, hidden, rng),
		B:  make([]float64, hidden)}
	m.Bwd = RNNDir{F: feat, H: hidden,
		Wx: nn.HeSlice(hidden*feat, feat, rng),
		Wh: nn.HeSlice(hidden*hidden, hidden, rng),
		B:  make([]float64, hidden)}
	m.Wo = nn.HeSlice(K*2*hidden, 2*hidden, rng)
	m.Bo = make([]float64, K)
	return m
}

func (m *Model) featSize() int   { return m.C2 * (m.Height / 4) }
func (m *Model) numClasses() int { return len(m.Labels) + 1 }

// ClassOf maps a character to its CTC class, or -1 if not in the alphabet.
func (m *Model) ClassOf(ch string) int {
	for i, l := range m.Labels {
		if l == ch {
			return i + 1
		}
	}
	return -1
}

// seqCache holds one line's activations for backprop.
type seqCache struct {
	w      int // padded input width
	z1, p1 []float64
	i1     []int
	z2, p2 []float64
	i2     []int
	feats  [][]float64
	hf, hb [][]float64
	logits []float64
	T      int
}

// forward runs the whole CRNN on one line grid (Height×w, row-major).
func (m *Model) forward(pix []float64, w int) *seqCache {
	h := m.Height
	cc := &seqCache{w: w}
	cc.z1 = make([]float64, m.C1*h*w)
	nn.Conv3x3(pix, 1, h, w, m.K1, m.CB1, m.C1, cc.z1)
	nn.ReluInPlace(cc.z1)
	h2, w2 := h/2, w/2
	cc.p1 = make([]float64, m.C1*h2*w2)
	cc.i1 = make([]int, m.C1*h2*w2)
	nn.MaxPool2(cc.z1, m.C1, h, w, cc.p1, cc.i1)

	cc.z2 = make([]float64, m.C2*h2*w2)
	nn.Conv3x3(cc.p1, m.C1, h2, w2, m.K2, m.CB2, m.C2, cc.z2)
	nn.ReluInPlace(cc.z2)
	h4, w4 := h/4, w/4
	cc.p2 = make([]float64, m.C2*h4*w4)
	cc.i2 = make([]int, m.C2*h4*w4)
	nn.MaxPool2(cc.z2, m.C2, h2, w2, cc.p2, cc.i2)

	// One feature vector per remaining column.
	cc.T = w4
	feat := m.featSize()
	cc.feats = make([][]float64, cc.T)
	for t := 0; t < cc.T; t++ {
		v := make([]float64, feat)
		for ch := 0; ch < m.C2; ch++ {
			for y := 0; y < h4; y++ {
				v[ch*h4+y] = cc.p2[(ch*h4+y)*w4+t]
			}
		}
		cc.feats[t] = v
	}

	cc.hf = m.Fwd.forward(cc.feats)
	rev := make([][]float64, cc.T)
	for t := 0; t < cc.T; t++ {
		rev[t] = cc.feats[cc.T-1-t]
	}
	hbRev := m.Bwd.forward(rev)
	cc.hb = make([][]float64, cc.T)
	for t := 0; t < cc.T; t++ {
		cc.hb[t] = hbRev[cc.T-1-t]
	}

	K := m.numClasses()
	cc.logits = make([]float64, cc.T*K)
	for t := 0; t < cc.T; t++ {
		for k := 0; k < K; k++ {
			s := m.Bo[k]
			row := m.Wo[k*2*m.Hidden:]
			for j := 0; j < m.Hidden; j++ {
				s += row[j]*cc.hf[t][j] + row[m.Hidden+j]*cc.hb[t][j]
			}
			cc.logits[t*K+k] = s
		}
	}
	return cc
}

// seqGrads mirrors the trainable parameters.
type seqGrads struct {
	k1, cb1, k2, cb2 []float64
	fwd, bwd         *rnnGrads
	wo, bo           []float64
}

func (m *Model) newGrads() *seqGrads {
	return &seqGrads{
		k1: make([]float64, len(m.K1)), cb1: make([]float64, len(m.CB1)),
		k2: make([]float64, len(m.K2)), cb2: make([]float64, len(m.CB2)),
		fwd: m.Fwd.newGrads(), bwd: m.Bwd.newGrads(),
		wo: make([]float64, len(m.Wo)), bo: make([]float64, len(m.Bo)),
	}
}

// all returns every gradient slice, for norm computation.
func (g *seqGrads) all() [][]float64 {
	return [][]float64{g.k1, g.cb1, g.k2, g.cb2,
		g.fwd.wx, g.fwd.wh, g.fwd.b, g.bwd.wx, g.bwd.wh, g.bwd.b,
		g.wo, g.bo}
}

// backward accumulates one line's gradients into g; returns (loss, ok).
func (m *Model) backward(pix []float64, w int, label []int, g *seqGrads) (float64, bool) {
	cc := m.forward(pix, w)
	K := m.numClasses()
	loss, dLogits, ok := ctcLoss(cc.logits, cc.T, K, label)
	if !ok {
		return 0, false
	}

	// output dense
	dhf := make([][]float64, cc.T)
	dhb := make([][]float64, cc.T)
	for t := 0; t < cc.T; t++ {
		dhf[t] = make([]float64, m.Hidden)
		dhb[t] = make([]float64, m.Hidden)
		for k := 0; k < K; k++ {
			d := dLogits[t*K+k]
			if d == 0 {
				continue
			}
			g.bo[k] += d
			row := m.Wo[k*2*m.Hidden:]
			grow := g.wo[k*2*m.Hidden:]
			for j := 0; j < m.Hidden; j++ {
				grow[j] += d * cc.hf[t][j]
				grow[m.Hidden+j] += d * cc.hb[t][j]
				dhf[t][j] += d * row[j]
				dhb[t][j] += d * row[m.Hidden+j]
			}
		}
	}

	// BiRNN (backward direction sees time reversed)
	dFeat := m.Fwd.backward(cc.feats, cc.hf, dhf, g.fwd)
	rev := make([][]float64, cc.T)
	hbRev := make([][]float64, cc.T)
	dhbRev := make([][]float64, cc.T)
	for t := 0; t < cc.T; t++ {
		rev[t] = cc.feats[cc.T-1-t]
		hbRev[t] = cc.hb[cc.T-1-t]
		dhbRev[t] = dhb[cc.T-1-t]
	}
	dFeatRev := m.Bwd.backward(rev, hbRev, dhbRev, g.bwd)
	for t := 0; t < cc.T; t++ {
		dst := dFeat[t]
		src := dFeatRev[cc.T-1-t]
		for i := range dst {
			dst[i] += src[i]
		}
	}

	// scatter features back to the pooled conv2 map
	h4, w4 := m.Height/4, cc.w/4
	dp2 := make([]float64, len(cc.p2))
	for t := 0; t < cc.T; t++ {
		for ch := 0; ch < m.C2; ch++ {
			for y := 0; y < h4; y++ {
				dp2[(ch*h4+y)*w4+t] = dFeat[t][ch*h4+y]
			}
		}
	}

	// unpool → relu' → conv2 backward → unpool → relu' → conv1 backward
	h2, w2 := m.Height/2, cc.w/2
	dz2 := make([]float64, len(cc.z2))
	for o, src := range cc.i2 {
		if cc.z2[src] > 0 {
			dz2[src] += dp2[o]
		}
	}
	dp1 := make([]float64, len(cc.p1))
	nn.Conv3x3Back(cc.p1, m.C1, h2, w2, m.K2, m.C2, dz2, g.k2, g.cb2, dp1)

	dz1 := make([]float64, len(cc.z1))
	for o, src := range cc.i1 {
		if cc.z1[src] > 0 {
			dz1[src] += dp1[o]
		}
	}
	nn.Conv3x3Back(pix, 1, m.Height, cc.w, m.K1, m.C1, dz1, g.k1, g.cb1, nil)
	return loss, true
}

// --- training ------------------------------------------------------------------

// Sample is one training line: a Height×W ink grid and its transcription
// already mapped to CTC classes.
type Sample struct {
	Pixels []float64
	W      int
	Label  []int
}

// TrainConfig are the CRNN's hyper-parameters.
type TrainConfig struct {
	Epochs       int
	BatchSize    int
	LearningRate float64
	Momentum     float64
	L2           float64
	Clip         float64 // global gradient-norm ceiling (0 disables)
	Seed         int64
}

// DefaultTrainConfig suits a few hundred corrected logbook lines. Clip matters:
// BPTT through long lines produces occasional exploding gradients that would
// otherwise blow the weights apart mid-training.
func DefaultTrainConfig() TrainConfig {
	return TrainConfig{Epochs: 40, BatchSize: 8, LearningRate: 0.02,
		Momentum: 0.9, L2: 1e-4, Clip: 5, Seed: 1}
}

// Train runs mini-batch SGD with momentum. Lines whose text cannot fit their
// width (CTC-unreachable) are counted and skipped, not trained on.
func (m *Model) Train(cfg TrainConfig, samples []Sample, onEpoch func(epoch int, loss float64)) error {
	if len(samples) == 0 {
		return fmt.Errorf("seqnn: no training samples")
	}
	if cfg.BatchSize <= 0 {
		return fmt.Errorf("seqnn: batch size must be > 0")
	}
	rng := rand.New(rand.NewSource(cfg.Seed))
	m.vel = m.newGrads()

	order := make([]int, len(samples))
	for i := range order {
		order[i] = i
	}
	var everTrained bool
	for epoch := 1; epoch <= cfg.Epochs; epoch++ {
		rng.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
		var epochLoss float64
		var batches int
		for start := 0; start < len(order); start += cfg.BatchSize {
			end := start + cfg.BatchSize
			if end > len(order) {
				end = len(order)
			}
			g := m.newGrads()
			var loss float64
			var used int
			for _, si := range order[start:end] {
				s := samples[si]
				if l, ok := m.backward(s.Pixels, s.W, s.Label, g); ok {
					loss += l
					used++
				}
			}
			if used == 0 {
				continue
			}
			everTrained = true
			m.step(cfg, g, float64(used))
			epochLoss += loss / float64(used)
			batches++
		}
		// Skipping is deterministic per sample, so an epoch with zero usable
		// batches means NO sample can ever train: fail loudly rather than
		// let the caller save an untouched model as a "fine-tuned" one.
		if !everTrained {
			return fmt.Errorf("seqnn: every sample was skipped (text longer "+
				"than its line can emit under CTC) — nothing was trained "+
				"across %d sample(s)", len(samples))
		}
		if onEpoch != nil && batches > 0 {
			onEpoch(epoch, epochLoss/float64(batches))
		}
	}
	return nil
}

func (m *Model) step(cfg TrainConfig, g *seqGrads, batch float64) {
	// Global-norm gradient clipping: if the whole gradient vector is longer
	// than Clip, scale it down. Without this, one hard line can explode the
	// recurrent weights and undo all prior learning.
	scale := 1.0 / batch
	if cfg.Clip > 0 {
		var sq float64
		for _, sl := range g.all() {
			for _, v := range sl {
				sq += (v * scale) * (v * scale)
			}
		}
		if norm := math.Sqrt(sq); norm > cfg.Clip {
			scale *= cfg.Clip / norm
		}
	}
	upd := func(w, grad, vel []float64, l2 bool) {
		for i := range w {
			gv := grad[i] * scale
			if l2 {
				gv += cfg.L2 * w[i]
			}
			vel[i] = cfg.Momentum*vel[i] - cfg.LearningRate*gv
			w[i] += vel[i]
		}
	}
	upd(m.K1, g.k1, m.vel.k1, true)
	upd(m.CB1, g.cb1, m.vel.cb1, false)
	upd(m.K2, g.k2, m.vel.k2, true)
	upd(m.CB2, g.cb2, m.vel.cb2, false)
	upd(m.Fwd.Wx, g.fwd.wx, m.vel.fwd.wx, true)
	upd(m.Fwd.Wh, g.fwd.wh, m.vel.fwd.wh, true)
	upd(m.Fwd.B, g.fwd.b, m.vel.fwd.b, false)
	upd(m.Bwd.Wx, g.bwd.wx, m.vel.bwd.wx, true)
	upd(m.Bwd.Wh, g.bwd.wh, m.vel.bwd.wh, true)
	upd(m.Bwd.B, g.bwd.b, m.vel.bwd.b, false)
	upd(m.Wo, g.wo, m.vel.wo, true)
	upd(m.Bo, g.bo, m.vel.bo, false)
}

// --- inference -----------------------------------------------------------------

// Emission is one decoded character with confidence and the source-column
// span it was emitted over (in the line grid's coordinates).
type Emission struct {
	Char       string
	Confidence float64
	X0, X1     int
}

// Read decodes one line grid to text.
func (m *Model) Read(pix []float64, w int) (string, []Emission) {
	cc := m.forward(pix, w)
	classes, confs, spans := decodeGreedy(cc.logits, cc.T, m.numClasses())
	var text []byte
	ems := make([]Emission, 0, len(classes))
	for i, cl := range classes {
		ch := m.Labels[cl-1]
		text = append(text, ch...)
		ems = append(ems, Emission{
			Char:       ch,
			Confidence: confs[i],
			// each timestep covers 4 source columns (two 2× pools)
			X0: spans[i][0] * 4,
			X1: spans[i][1]*4 + 3,
		})
	}
	return string(text), ems
}

// --- persistence ----------------------------------------------------------------

const maxModelBytes = 128 << 20

// Save gob-encodes the model to path, atomically: the bytes go to a temp
// file in the same directory first and are renamed into place only after a
// successful encode+close, so a failed write can never corrupt the model the
// app is actively reading with.
func (m *Model) Save(path string) error {
	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp*")
	if err != nil {
		return err
	}
	tmp := f.Name()
	if err := gob.NewEncoder(f).Encode(m); err != nil {
		f.Close()
		os.Remove(tmp)
		return fmt.Errorf("seqnn: encode: %w", err)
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

// Load reads a model written by Save.
func Load(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var m Model
	if err := gob.NewDecoder(io.LimitReader(f, maxModelBytes)).Decode(&m); err != nil {
		return nil, fmt.Errorf("seqnn: %s: %w", path, err)
	}
	return &m, nil
}
