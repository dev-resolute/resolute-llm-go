package llm

import "testing"

func TestWithThinkingSent(t *testing.T) {
	// given an emit wrapped to stamp what a request carried
	var got []LLMEvent
	emit := WithThinkingSent(func(ev LLMEvent) error {
		got = append(got, ev)
		return nil
	}, "low")

	// when a delta and the message's end pass through it
	for _, ev := range []LLMEvent{TextDeltaEvent{Delta: "hi"}, MessageEndEvent{StopReason: StopReasonStop}} {
		if err := emit(ev); err != nil {
			t.Fatalf("emit: %v", err)
		}
	}

	// then only the end is stamped, and it keeps its stop reason
	if delta, ok := got[0].(TextDeltaEvent); !ok || delta.Delta != "hi" {
		t.Errorf("first event = %#v, want the delta unchanged", got[0])
	}
	want := MessageEndEvent{StopReason: StopReasonStop, ThinkingSent: "low"}
	if got[1] != LLMEvent(want) {
		t.Errorf("end = %#v, want %#v", got[1], want)
	}
}
