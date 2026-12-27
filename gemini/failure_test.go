package gemini

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/dev-resolute/resolute-llm-go"
	"google.golang.org/genai"
)

const testAPIKey = "test-secret-key"

// invalidKeyBody follows Google's documented error format (google.rpc.Status
// with an ErrorInfo detail) for a rejected API key. It was not captured from
// a live call.
const invalidKeyBody = `{
  "error": {
    "code": 400,
    "message": "API key not valid. Please pass a valid API key.",
    "status": "INVALID_ARGUMENT",
    "details": [
      {
        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
        "reason": "API_KEY_INVALID",
        "domain": "googleapis.com",
        "metadata": {"service": "generativelanguage.googleapis.com"}
      }
    ]
  }
}`

func googleError(code int, status, message string) string {
	return fmt.Sprintf(`{"error":{"code":%d,"message":%q,"status":%q}}`, code, message, status)
}

// streamFrom opens one stream against baseURL and returns its terminal error.
// It sets an environment variable, so callers must not run in parallel.
func streamFrom(t *testing.T, baseURL string) error {
	t.Helper()
	t.Setenv("GOOGLE_GEMINI_BASE_URL", baseURL)
	p, err := New(Config{APIKey: testAPIKey, Retry: llm.RetryPolicy{MaxRetries: -1}})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	stream := p.Stream(context.Background(), llm.LLMRequest{
		Model:    "gemini-2.5-flash",
		Messages: []llm.Message{{Role: "user", Content: llm.TextContent{Text: "hi"}}},
	})
	for range stream.Events {
	}
	return (<-stream.Done).Err
}

func TestProviderFailureCauses(t *testing.T) {
	tests := []struct {
		name          string
		status        int
		body          string
		wantCause     llm.FailureCause
		wantFatal     bool
		wantTransient bool
		wantInText    []string
	}{
		{
			name: "401 is a rejected key", status: 401, body: googleError(401, "UNAUTHENTICATED", "Request had invalid authentication credentials."),
			wantCause: llm.CauseKeyRejected, wantFatal: true,
			wantInText: []string{"HTTP 401", "UNAUTHENTICATED", "Request had invalid authentication credentials."},
		},
		{
			name: "403 from the provider is a rejected key", status: 403, body: googleError(403, "PERMISSION_DENIED", "The caller does not have permission"),
			wantCause: llm.CauseKeyRejected, wantFatal: true,
			wantInText: []string{"HTTP 403", "PERMISSION_DENIED", "The caller does not have permission"},
		},
		{
			name: "403 without the provider's error envelope has no known cause", status: 403, body: "egress denied",
			wantCause: llm.CauseUnknown, wantFatal: true,
			wantInText: []string{"HTTP 403", "egress denied"},
		},
		{
			name: "404 is model not found", status: 404, body: googleError(404, "NOT_FOUND", "models/nope is not found for API version v1beta"),
			wantCause: llm.CauseModelNotFound, wantFatal: true,
			wantInText: []string{"HTTP 404", "NOT_FOUND", "models/nope is not found"},
		},
		{
			name: "400 with reason API_KEY_INVALID is a rejected key", status: 400, body: invalidKeyBody,
			wantCause: llm.CauseKeyRejected, wantFatal: true,
			wantInText: []string{"HTTP 400", "INVALID_ARGUMENT", "API_KEY_INVALID", "API key not valid. Please pass a valid API key."},
		},
		{
			name: "400 for another reason has no known cause", status: 400, body: googleError(400, "INVALID_ARGUMENT", "Function call is missing a thought_signature"),
			wantCause: llm.CauseUnknown, wantFatal: true,
			wantInText: []string{"HTTP 400", "INVALID_ARGUMENT", "thought_signature"},
		},
		{
			name: "429 is unchanged", status: 429, body: googleError(429, "RESOURCE_EXHAUSTED", "quota exceeded"),
			wantCause: llm.CauseUnknown, wantTransient: true,
			wantInText: []string{"HTTP 429", "quota exceeded"},
		},
		{
			name: "500 is unchanged", status: 500, body: googleError(500, "INTERNAL", "internal error"),
			wantCause: llm.CauseUnknown, wantTransient: true,
			wantInText: []string{"HTTP 500", "internal error"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// given a server that refuses every request
			calls := &atomic.Int32{}
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				w.WriteHeader(tt.status)
				fmt.Fprint(w, tt.body)
			}))
			t.Cleanup(ts.Close)

			// when a stream is opened
			err := streamFrom(t, ts.URL)

			// then the error says why, in words a person can read
			if got := llm.CauseOf(err); got != tt.wantCause {
				t.Errorf("CauseOf = %q, want %q (err: %v)", got, tt.wantCause, err)
			}
			if got := errors.Is(err, llm.ErrProviderFatal); got != tt.wantFatal {
				t.Errorf("errors.Is(ErrProviderFatal) = %v, want %v (err: %v)", got, tt.wantFatal, err)
			}
			var terr *llm.TransientError
			if got := errors.As(err, &terr); got != tt.wantTransient {
				t.Errorf("errors.As(*TransientError) = %v, want %v (err: %v)", got, tt.wantTransient, err)
			}
			if got := calls.Load(); got != 1 {
				t.Errorf("server calls = %d, want 1", got)
			}
			var perr *llm.ProviderError
			if !errors.As(err, &perr) {
				t.Fatalf("err = %v (%T), want errors.As *llm.ProviderError", err, err)
			}
			if perr.Status != tt.status {
				t.Errorf("ProviderError.Status = %d, want %d", perr.Status, tt.status)
			}
			for _, want := range tt.wantInText {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error text %q does not contain %q", err.Error(), want)
				}
			}
			if strings.Contains(err.Error(), "map[") {
				t.Errorf("error text prints a Go map: %q", err.Error())
			}
			var apiErr genai.APIError
			if !errors.As(err, &apiErr) || apiErr.Code != tt.status {
				t.Errorf("err lost the underlying genai.APIError: %v", err)
			}
		})
	}
}

func TestProviderFailureCarriesNoCredentials(t *testing.T) {
	// given a server that echoes the request's API key in its answer
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		fmt.Fprint(w, googleError(401, "UNAUTHENTICATED", "bad key "+r.Header.Get("x-goog-api-key")+" "+strings.Repeat("x", 4*llm.MaxExcerptBytes)))
	}))
	t.Cleanup(ts.Close)

	// when a stream is opened
	err := streamFrom(t, ts.URL)

	// then the excerpt is capped and the key is gone from it
	var perr *llm.ProviderError
	if !errors.As(err, &perr) {
		t.Fatalf("err = %v (%T), want errors.As *llm.ProviderError", err, err)
	}
	if len(perr.Body) > llm.MaxExcerptBytes {
		t.Errorf("len(Body) = %d, want at most %d", len(perr.Body), llm.MaxExcerptBytes)
	}
	if strings.Contains(perr.Error(), testAPIKey) {
		t.Errorf("error text leaks the API key: %q", perr.Error())
	}
}

func TestProviderUnreachable(t *testing.T) {
	// given a provider address nothing listens on
	closed := httptest.NewServer(http.NotFoundHandler())
	closedURL := closed.URL
	closed.Close()

	// when a stream is opened
	err := streamFrom(t, closedURL)

	// then the failure is unreachable, and still transient
	if got := llm.CauseOf(err); got != llm.CauseUnreachable {
		t.Errorf("CauseOf = %q, want %q (err: %v)", got, llm.CauseUnreachable, err)
	}
	var terr *llm.TransientError
	if !errors.As(err, &terr) {
		t.Errorf("err = %v (%T), want errors.As *TransientError", err, err)
	}
}
