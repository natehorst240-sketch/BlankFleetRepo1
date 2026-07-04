// Package seqnn is a from-scratch CRNN + CTC sequence recognizer: it reads a
// whole handwritten line in one shot, with no per-character segmentation.
//
// This is the upgrade path the per-glyph engine can't reach: connected and
// cursive writing, where letters touch and a projection profile can't find
// the cuts. A convolutional front-end turns the line image into a sequence of
// column features, a bidirectional RNN reads them in context, and CTC
// (Connectionist Temporal Classification) lets the net emit "N-1-2-3-A-B"
// without ever being told where one character ends and the next begins.
//
// Pure standard library, hand-written forward and backward passes, in the
// same spirit as the nn package.
package seqnn

import "math"

const blank = 0 // CTC blank class; real characters are classes 1..K-1

// logSumExp2/3 combine log-domain probabilities without underflow.
func logSumExp2(a, b float64) float64 {
	if math.IsInf(a, -1) {
		return b
	}
	if math.IsInf(b, -1) {
		return a
	}
	if a < b {
		a, b = b, a
	}
	return a + math.Log1p(math.Exp(b-a))
}

func logSumExp3(a, b, c float64) float64 {
	return logSumExp2(logSumExp2(a, b), c)
}

// ctcLoss returns -log P(label | logits) and the gradient with respect to the
// logits, via the standard log-space forward-backward recursion over the
// blank-extended label sequence. logits is row-major T×K. ok is false when
// the label cannot be emitted in T timesteps (line too short for the text) —
// callers skip such samples rather than training on garbage.
func ctcLoss(logits []float64, T, K int, label []int) (loss float64, grad []float64, ok bool) {
	if T == 0 {
		return 0, nil, false
	}
	// log-softmax per timestep.
	lp := make([]float64, T*K)
	for t := 0; t < T; t++ {
		row := logits[t*K : (t+1)*K]
		maxV := math.Inf(-1)
		for _, v := range row {
			if v > maxV {
				maxV = v
			}
		}
		var sum float64
		for _, v := range row {
			sum += math.Exp(v - maxV)
		}
		logZ := maxV + math.Log(sum)
		for k := 0; k < K; k++ {
			lp[t*K+k] = row[k] - logZ
		}
	}

	// Blank-extended sequence l' = [·, l1, ·, l2, ·, ..., lN, ·].
	N := len(label)
	S := 2*N + 1
	ext := make([]int, S)
	for i := 0; i < N; i++ {
		ext[2*i+1] = label[i]
	}

	negInf := math.Inf(-1)
	alpha := make([]float64, T*S)
	beta := make([]float64, T*S)
	for i := range alpha {
		alpha[i], beta[i] = negInf, negInf
	}

	alpha[0] = lp[blank]
	if S > 1 {
		alpha[0*S+1] = lp[ext[1]]
	}
	for t := 1; t < T; t++ {
		for s := 0; s < S; s++ {
			a := alpha[(t-1)*S+s]
			if s > 0 {
				a = logSumExp2(a, alpha[(t-1)*S+s-1])
			}
			if s > 1 && ext[s] != blank && ext[s] != ext[s-2] {
				a = logSumExp2(a, alpha[(t-1)*S+s-2])
			}
			alpha[t*S+s] = a + lp[t*K+ext[s]]
		}
	}

	logZtot := alpha[(T-1)*S+S-1]
	if S > 1 {
		logZtot = logSumExp2(logZtot, alpha[(T-1)*S+S-2])
	}
	if math.IsInf(logZtot, -1) {
		return 0, nil, false // label unreachable in T steps
	}

	beta[(T-1)*S+S-1] = lp[(T-1)*K+ext[S-1]]
	if S > 1 {
		beta[(T-1)*S+S-2] = lp[(T-1)*K+ext[S-2]]
	}
	for t := T - 2; t >= 0; t-- {
		for s := S - 1; s >= 0; s-- {
			b := beta[(t+1)*S+s]
			if s < S-1 {
				b = logSumExp2(b, beta[(t+1)*S+s+1])
			}
			if s < S-2 && ext[s+2] != blank && ext[s+2] != ext[s] {
				b = logSumExp2(b, beta[(t+1)*S+s+2])
			}
			beta[t*S+s] = b + lp[t*K+ext[s]]
		}
	}

	// Gradient: dL/dlogit[t][k] = softmax[t][k] - P(path emits k at t | label).
	grad = make([]float64, T*K)
	for t := 0; t < T; t++ {
		gk := make([]float64, K)
		for k := range gk {
			gk[k] = negInf
		}
		for s := 0; s < S; s++ {
			// alpha and beta each include lp at t, so divide one out.
			v := alpha[t*S+s] + beta[t*S+s] - lp[t*K+ext[s]]
			gk[ext[s]] = logSumExp2(gk[ext[s]], v)
		}
		for k := 0; k < K; k++ {
			y := math.Exp(lp[t*K+k])
			post := 0.0
			if !math.IsInf(gk[k], -1) {
				post = math.Exp(gk[k] - logZtot)
			}
			grad[t*K+k] = y - post
		}
	}
	return -logZtot, grad, true
}

// decodeGreedy collapses the arg-max path: repeated symbols merge, blanks
// drop. Returns the emitted class sequence, a confidence per emission (the
// strongest softmax probability inside each symbol's run), and the [t0,t1]
// timestep span of each emission (for drawing overlays back on the source).
func decodeGreedy(logits []float64, T, K int) (classes []int, confs []float64, spans [][2]int) {
	prev := -1
	for t := 0; t < T; t++ {
		row := logits[t*K : (t+1)*K]
		maxV, arg := math.Inf(-1), 0
		var sum float64
		for k, v := range row {
			if v > maxV {
				maxV, arg = v, k
			}
		}
		for _, v := range row {
			sum += math.Exp(v - maxV)
		}
		prob := 1.0 / sum // softmax of the max logit
		if arg != blank {
			if arg == prev {
				last := len(classes) - 1
				if prob > confs[last] {
					confs[last] = prob
				}
				spans[last][1] = t
			} else {
				classes = append(classes, arg)
				confs = append(confs, prob)
				spans = append(spans, [2]int{t, t})
			}
		}
		prev = arg
	}
	return classes, confs, spans
}
