package seqnn

import "math"

// RNNDir is one direction of the bidirectional recurrent layer:
//
//	h_t = tanh(Wx·x_t + Wh·h_{t-1} + b)
//
// Exported fields gob-serialise with the model.
type RNNDir struct {
	F, H int       // input feature size, hidden size
	Wx   []float64 // H×F
	Wh   []float64 // H×H
	B    []float64 // H
}

type rnnGrads struct {
	wx, wh, b []float64
}

func (r *RNNDir) newGrads() *rnnGrads {
	return &rnnGrads{
		wx: make([]float64, len(r.Wx)),
		wh: make([]float64, len(r.Wh)),
		b:  make([]float64, len(r.B)),
	}
}

// forward runs the direction over feats (T rows of F values, already in the
// direction's time order) and returns the hidden states (T rows of H).
func (r *RNNDir) forward(feats [][]float64) [][]float64 {
	hs := make([][]float64, len(feats))
	prev := make([]float64, r.H)
	for t, x := range feats {
		h := make([]float64, r.H)
		for j := 0; j < r.H; j++ {
			s := r.B[j]
			wxRow := r.Wx[j*r.F:]
			for i, v := range x {
				s += wxRow[i] * v
			}
			whRow := r.Wh[j*r.H:]
			for i, v := range prev {
				s += whRow[i] * v
			}
			h[j] = math.Tanh(s)
		}
		hs[t] = h
		prev = h
	}
	return hs
}

// backward runs truncated-nowhere BPTT: given dHs (gradients w.r.t. each
// hidden state, in the same time order as forward), it accumulates parameter
// gradients into g and returns gradients w.r.t. the inputs.
func (r *RNNDir) backward(feats, hs [][]float64, dHs [][]float64, g *rnnGrads) [][]float64 {
	T := len(feats)
	dX := make([][]float64, T)
	carry := make([]float64, r.H) // Whᵀ·dpre from t+1
	for t := T - 1; t >= 0; t-- {
		dpre := make([]float64, r.H)
		for j := 0; j < r.H; j++ {
			dh := dHs[t][j] + carry[j]
			dpre[j] = dh * (1 - hs[t][j]*hs[t][j]) // tanh'
		}
		var prev []float64
		if t > 0 {
			prev = hs[t-1]
		}
		dX[t] = make([]float64, r.F)
		nextCarry := make([]float64, r.H)
		for j := 0; j < r.H; j++ {
			d := dpre[j]
			if d == 0 {
				continue
			}
			g.b[j] += d
			wxRow := r.Wx[j*r.F:]
			gwxRow := g.wx[j*r.F:]
			for i, v := range feats[t] {
				gwxRow[i] += d * v
				dX[t][i] += d * wxRow[i]
			}
			whRow := r.Wh[j*r.H:]
			gwhRow := g.wh[j*r.H:]
			for i := 0; i < r.H; i++ {
				if prev != nil {
					gwhRow[i] += d * prev[i]
				}
				nextCarry[i] += d * whRow[i]
			}
		}
		carry = nextCarry
	}
	return dX
}
