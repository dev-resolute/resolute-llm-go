package gemini

import (
	"testing"

	"github.com/dev-resolute/resolute-llm-go"
	"google.golang.org/genai"
)

func TestUsageEventPreservesTokenDimensions(t *testing.T) {
	tests := []struct {
		name string
		meta *genai.GenerateContentResponseUsageMetadata
		want llm.UsageEvent
	}{
		{
			name: "all provider dimensions",
			meta: &genai.GenerateContentResponseUsageMetadata{
				PromptTokenCount: 100, CachedContentTokenCount: 30,
				CandidatesTokenCount: 40, ThoughtsTokenCount: 60,
			},
			want: llm.UsageEvent{
				InputTokens: 70, CacheReadTokens: 30, OutputTokens: 40,
				ThinkingTokens: 60, PromptTokens: 100,
			},
		},
		{
			name: "absent optional dimensions remain zero",
			meta: &genai.GenerateContentResponseUsageMetadata{
				PromptTokenCount: 40, CandidatesTokenCount: 7,
			},
			want: llm.UsageEvent{InputTokens: 40, OutputTokens: 7, PromptTokens: 40},
		},
		{
			name: "derived input does not go negative",
			meta: &genai.GenerateContentResponseUsageMetadata{
				PromptTokenCount: 10, CachedContentTokenCount: 20,
			},
			want: llm.UsageEvent{CacheReadTokens: 20, PromptTokens: 10},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := usageEventFromMetadata(tt.meta); got != tt.want {
				t.Errorf("usageEventFromMetadata(%+v) = %+v, want %+v", tt.meta, got, tt.want)
			}
		})
	}
}
