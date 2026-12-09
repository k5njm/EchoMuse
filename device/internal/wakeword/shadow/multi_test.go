package shadow

import (
	"sync"
	"testing"
	"time"

	"github.com/wilbowes/EchoMuse/internal/wakeword"
)

type fakeMultiInferer struct {
	mu     sync.Mutex
	names  []string
	scores []float32
	embedN int
}

func (f *fakeMultiInferer) Melspec(samples []float32) ([]float32, int, error) {
	return make([]float32, wakeword.MelStep*wakeword.MelBins), wakeword.MelStep, nil
}

func (f *fakeMultiInferer) Embed(window []float32) ([]float32, error) {
	f.mu.Lock()
	f.embedN++
	f.mu.Unlock()
	return make([]float32, wakeword.FeatDim), nil
}

func (f *fakeMultiInferer) Classify(feats []float32) (float32, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.scores) == 0 {
		return 0, nil
	}
	return f.scores[0], nil
}

func (f *fakeMultiInferer) ClassifyAll(feats []float32) ([]float32, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]float32, len(f.scores))
	copy(out, f.scores)
	return out, nil
}

func (f *fakeMultiInferer) ModelNames() []string { return f.names }

func (f *fakeMultiInferer) setScores(s ...float32) {
	f.mu.Lock()
	f.scores = append([]float32(nil), s...)
	f.mu.Unlock()
}

func (f *fakeMultiInferer) embeds() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.embedN
}

func TestMultiScorerSharesEmbeddingAndIdentifiesWinningModel(t *testing.T) {
	inf := &fakeMultiInferer{
		names:  []string{"hey_home", "hey_glados"},
		scores: []float32{0.01, 0.01},
	}
	type hit struct {
		model     string
		score     float32
		threshold float32
	}
	hits := make(chan hit, 4)
	sc := NewMultiScorer(inf, []string{"hey_home", "hey_glados"}, []float32{0.65, 0.60},
		func(model string, score, bar float32, _ time.Time) {
			hits <- hit{model, score, bar}
		})
	sc.refract = 10 * time.Millisecond
	defer sc.Close()

	chunk := make([]int16, wakeword.ChunkSamples)
	// Warm up 16 embeddings without overflowing the 8-frame channel.
	sc.Prime(make([]byte, wakeword.FeatWindow*wakeword.ChunkSamples*2))
	deadline := time.Now().Add(2 * time.Second)
	for !sc.Ready() && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if !sc.Ready() {
		t.Fatal("scorer did not warm up")
	}
	embedsBefore := inf.embeds()

	// Secondary model ("hey_glados") crosses its 0.60 threshold while primary stays below 0.65.
	inf.setScores(0.62, 0.72)
	sc.Push(chunk)
	select {
	case got := <-hits:
		if got.model != "hey_glados" {
			t.Fatalf("got model %q, want hey_glados", got.model)
		}
		if got.threshold != 0.60 {
			t.Fatalf("got threshold %.2f, want 0.60", got.threshold)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for secondary model crossing")
	}

	// Only ONE additional embedding should have run for both classifiers on that frame.
	if delta := inf.embeds() - embedsBefore; delta != 1 {
		t.Fatalf("expected 1 shared embedding call for 2 classifiers, got %d", delta)
	}

	// Simultaneous crossing tie-breaks by highest margin above each model's own threshold.
	time.Sleep(25 * time.Millisecond)
	inf.setScores(0.95, 0.70) // margins: +0.30 vs +0.10
	sc.Push(chunk)
	select {
	case got := <-hits:
		if got.model != "hey_home" {
			t.Fatalf("got model %q on simultaneous cross, want hey_home", got.model)
		}
		if got.threshold != 0.65 {
			t.Fatalf("got threshold %.2f, want 0.65", got.threshold)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for primary model crossing")
	}
}
