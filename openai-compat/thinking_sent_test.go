package openaicompat

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/dev-resolute/resolute-llm-go"
)

func TestMessageEndSaysWhatThinkingWasSent(t *testing.T) {
	tests := []struct {
		name     string
		compat   Compat
		thinking llm.ThinkingLevel
		want     string
	}{
		{name: "a reasoning effort", thinking: llm.ThinkingHigh, want: "high"},
		{name: "nothing when thinking is off", thinking: llm.ThinkingOff, want: ""},
		{name: "a switch that is on", compat: Compat{ThinkingFormat: ThinkingQwen}, thinking: llm.ThinkingLow, want: "on"},
		{name: "a switch that is off", compat: Compat{ThinkingFormat: ThinkingChatTemplate}, thinking: llm.ThinkingOff, want: "off"},
		{name: "a switch named by type", compat: Compat{ThinkingFormat: ThinkingDeepSeek}, thinking: llm.ThinkingOff, want: "off"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// given a provider that answers one message
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")
				fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
				fmt.Fprintln(w, "data: [DONE]")
			}))
			t.Cleanup(ts.Close)
			p, err := New(Config{Name: "openai-compat", BaseURL: ts.URL, Compat: tt.compat})
			if err != nil {
				t.Fatalf("New: %v", err)
			}

			// when
			stream := p.Stream(context.Background(), llm.LLMRequest{Model: "test-model", Thinking: tt.thinking})
			var end llm.MessageEndEvent
			for ev := range stream.Events {
				if e, ok := ev.(llm.MessageEndEvent); ok {
					end = e
				}
			}
			if result := <-stream.Done; result.Err != nil {
				t.Fatalf("unexpected error: %v", result.Err)
			}

			// then
			if end.ThinkingSent != tt.want {
				t.Errorf("ThinkingSent = %q, want %q", end.ThinkingSent, tt.want)
			}
		})
	}
}
