package llm

import (
	"errors"
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestCauseOf(t *testing.T) {
	t.Parallel()
	keyRejected := &ProviderError{Provider: "p", Cause: CauseKeyRejected, Status: 401}
	tests := []struct {
		name string
		err  error
		want FailureCause
	}{
		{name: "nil", err: nil, want: CauseUnknown},
		{name: "plain error", err: errors.New("boom"), want: CauseUnknown},
		{name: "provider error", err: keyRejected, want: CauseKeyRejected},
		{name: "fatal wrap", err: fmt.Errorf("%w: %w", ErrProviderFatal, keyRejected), want: CauseKeyRejected},
		{
			name: "transient wrap",
			err:  &TransientError{Err: &ProviderError{Provider: "p", Cause: CauseUnreachable, Err: errors.New("dial")}},
			want: CauseUnreachable,
		},
		{
			name: "caller wrap",
			err:  fmt.Errorf("llm stream: %w", &ProviderError{Provider: "p", Cause: CauseModelNotFound, Status: 404}),
			want: CauseModelNotFound,
		},
		{name: "status without a known cause", err: &ProviderError{Provider: "p", Status: 500}, want: CauseUnknown},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if got := CauseOf(tt.err); got != tt.want {
				t.Errorf("CauseOf(%v) = %q, want %q", tt.err, got, tt.want)
			}
		})
	}
}

func TestProviderErrorMessage(t *testing.T) {
	t.Parallel()
	dial := errors.New("dial tcp 127.0.0.1:1: connect: connection refused")
	tests := []struct {
		name string
		err  *ProviderError
		want string
	}{
		{
			name: "status and body",
			err:  &ProviderError{Provider: "openai-compat", Status: 401, Body: `{"error":"bad key"}`},
			want: `openai-compat: HTTP 401: {"error":"bad key"}`,
		},
		{
			name: "status without body",
			err:  &ProviderError{Provider: "openai-compat", Status: 404},
			want: "openai-compat: HTTP 404",
		},
		{
			name: "no response",
			err:  &ProviderError{Provider: "gemini", Cause: CauseUnreachable, Err: dial},
			want: "gemini: request failed: " + dial.Error(),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if got := tt.err.Error(); got != tt.want {
				t.Errorf("Error() = %q, want %q", got, tt.want)
			}
		})
	}
	if got := (&ProviderError{Provider: "gemini", Err: dial}); !errors.Is(got, dial) {
		t.Errorf("errors.Is(%v, underlying) = false, want true (Unwrap)", got)
	}
}

func TestExcerpt(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		text    string
		secrets []string
		want    string
	}{
		{name: "short text is kept", text: "model not found", want: "model not found"},
		{name: "whitespace collapses to one line", text: "{\n  \"error\": \"x\"\n}\n", want: `{ "error": "x" }`},
		{name: "secret is redacted", text: "Incorrect API key provided: sk-secret", secrets: []string{"sk-secret"}, want: "Incorrect API key provided: [redacted]"},
		{name: "empty secret is ignored", text: "abc", secrets: []string{""}, want: "abc"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if got := Excerpt(tt.text, tt.secrets...); got != tt.want {
				t.Errorf("Excerpt(%q) = %q, want %q", tt.text, got, tt.want)
			}
		})
	}

	t.Run("long text is cut to the limit on a rune boundary", func(t *testing.T) {
		t.Parallel()
		got := Excerpt(strings.Repeat("é", MaxExcerptBytes))
		if len(got) > MaxExcerptBytes || len(got) < MaxExcerptBytes-utf8.UTFMax {
			t.Errorf("len(Excerpt) = %d, want just under %d", len(got), MaxExcerptBytes)
		}
		if !utf8.ValidString(got) {
			t.Errorf("Excerpt cut a rune in half: %q", got[len(got)-4:])
		}
	})

	t.Run("a secret straddling the cut does not leak a prefix", func(t *testing.T) {
		t.Parallel()
		secret := "sk-0123456789"
		got := Excerpt(strings.Repeat("a", MaxExcerptBytes-4)+secret, secret)
		if strings.Contains(got, "sk-") {
			t.Errorf("Excerpt leaked part of the secret: %q", got[len(got)-16:])
		}
	})
}
