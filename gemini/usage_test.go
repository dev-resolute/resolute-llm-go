package gemini

import (
	"testing"

	"github.com/dev-resolute/resolute-llm-go"
	"google.golang.org/genai"
)

// The portable totals preserve raw provider dimensions: input excludes cached
// content, visible output excludes thoughts, and PromptTokens is pre-subtraction.
func TestUsageEventFromMetadata(t *testing.T) {
	for _, tt := range []struct {
		name string
		meta *genai.GenerateContentResponseUsageMetadata
		want llm.UsageEvent
	}{
		{"plain", &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount: 100, CandidatesTokenCount: 40,
		}, llm.UsageEvent{InputTokens: 100, OutputTokens: 40, PromptTokens: 100}},
		{"cached subtracted", &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount: 100, CachedContentTokenCount: 30, CandidatesTokenCount: 40,
		}, llm.UsageEvent{InputTokens: 70, CacheReadTokens: 30, OutputTokens: 40, PromptTokens: 100}},
		{"thoughts preserved separately from visible output", &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount: 100, CandidatesTokenCount: 40, ThoughtsTokenCount: 60,
		}, llm.UsageEvent{InputTokens: 100, OutputTokens: 40, ThinkingTokens: 60, PromptTokens: 100}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := usageEventFromMetadata(tt.meta); got != tt.want {
				t.Errorf("usageEventFromMetadata(%+v) = %+v, want %+v", tt.meta, got, tt.want)
			}
		})
	}
}
