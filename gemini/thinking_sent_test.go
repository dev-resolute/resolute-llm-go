package gemini

import (
	"testing"

	"github.com/dev-resolute/resolute-llm-go"
)

func TestThinkingSent(t *testing.T) {
	tests := []struct {
		name     string
		model    string
		thinking llm.ThinkingLevel
		want     string
	}{
		{name: "a level the model accepts", model: "gemini-4-neon", thinking: llm.ThinkingMedium, want: "medium"},
		{name: "off, where the model cannot stop thinking", model: "gemini-4-neon", thinking: llm.ThinkingOff, want: "low"},
		{name: "minimal, raised to what the model accepts", model: "gemini-3.8-flash", thinking: llm.ThinkingMinimal, want: "low"},
		{name: "max, lowered to the highest level there is", model: "gemini-4-neon", thinking: llm.ThinkingMax, want: "high"},
		{name: "medium on a model with only low and high", model: "gemini-3-pro-preview", thinking: llm.ThinkingMedium, want: "high"},
		{name: "a budget in tokens", model: "gemini-2.5-flash", thinking: llm.ThinkingMedium, want: "4000 tokens"},
		{name: "off on a model that can stop thinking", model: "gemini-2.5-flash", thinking: llm.ThinkingOff, want: ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// given
			config, err := toGeminiConfig(llm.LLMRequest{Model: tt.model, Thinking: tt.thinking}, nil)
			if err != nil {
				t.Fatalf("toGeminiConfig: %v", err)
			}

			// when
			got := thinkingSent(config.ThinkingConfig)

			// then
			if got != tt.want {
				t.Errorf("thinkingSent(%s at %v) = %q, want %q", tt.model, tt.thinking, got, tt.want)
			}
		})
	}
}
