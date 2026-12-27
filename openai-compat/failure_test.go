package openaicompat

import (
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/dev-resolute/resolute-llm-go"
)

const testAPIKey = "sk-test-secret"

// failingServer answers every request with the given status and body, after
// the optional headers.
func failingServer(t *testing.T, status int, body string, headers map[string]string) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	calls := &atomic.Int32{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		for k, v := range headers {
			w.Header().Set(k, v)
		}
		w.WriteHeader(status)
		fmt.Fprint(w, strings.ReplaceAll(body, "{authorization}", r.Header.Get("Authorization")))
	}))
	t.Cleanup(ts.Close)
	return ts, calls
}

func TestProviderFailureCauses(t *testing.T) {
	const jsonError = `{"error":{"message":"Incorrect API key provided","type":"invalid_request_error","code":"invalid_api_key"}}`
	retryFast := map[string]string{"retry-after-ms": "1"}
	tests := []struct {
		name          string
		status        int
		body          string
		headers       map[string]string
		wantCause     llm.FailureCause
		wantFatal     bool
		wantTransient bool
		wantCalls     int32
	}{
		{name: "401 is a rejected key", status: 401, body: jsonError, wantCause: llm.CauseKeyRejected, wantFatal: true, wantCalls: 1},
		{name: "403 from the provider is a rejected key", status: 403, body: jsonError, wantCause: llm.CauseKeyRejected, wantFatal: true, wantCalls: 1},
		{name: "403 without the provider's error envelope has no known cause", status: 403, body: "egress denied", wantCause: llm.CauseUnknown, wantFatal: true, wantCalls: 1},
		{name: "404 is model not found", status: 404, body: `{"error":{"message":"The model does not exist"}}`, wantCause: llm.CauseModelNotFound, wantFatal: true, wantCalls: 1},
		{name: "401 the server asks to retry stays transient", status: 401, body: jsonError, headers: map[string]string{"x-should-retry": "true", "retry-after-ms": "1"}, wantCause: llm.CauseKeyRejected, wantTransient: true, wantCalls: 2},
		{name: "400 is unchanged", status: 400, body: `{"error":{"message":"bad request"}}`, wantCause: llm.CauseUnknown, wantCalls: 1},
		{name: "429 is unchanged", status: 429, body: `{"error":{"message":"slow down"}}`, headers: retryFast, wantCause: llm.CauseUnknown, wantTransient: true, wantCalls: 2},
		{name: "500 is unchanged", status: 500, body: "internal error", headers: retryFast, wantCause: llm.CauseUnknown, wantTransient: true, wantCalls: 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			// given a server that refuses every request
			ts, calls := failingServer(t, tt.status, tt.body, tt.headers)
			p, err := New(Config{Name: "openai-compat", BaseURL: ts.URL, APIKey: testAPIKey, Retry: llm.RetryPolicy{MaxRetries: 1}})
			if err != nil {
				t.Fatalf("New: %v", err)
			}

			// when a stream is opened
			_, result := streamAndCollect(t, p)

			// then the error says why, with the status and the provider's text
			if got := llm.CauseOf(result.Err); got != tt.wantCause {
				t.Errorf("CauseOf = %q, want %q (err: %v)", got, tt.wantCause, result.Err)
			}
			if got := errors.Is(result.Err, llm.ErrProviderFatal); got != tt.wantFatal {
				t.Errorf("errors.Is(ErrProviderFatal) = %v, want %v (err: %v)", got, tt.wantFatal, result.Err)
			}
			var terr *llm.TransientError
			if got := errors.As(result.Err, &terr); got != tt.wantTransient {
				t.Errorf("errors.As(*TransientError) = %v, want %v (err: %v)", got, tt.wantTransient, result.Err)
			}
			if got := calls.Load(); got != tt.wantCalls {
				t.Errorf("server calls = %d, want %d", got, tt.wantCalls)
			}
			var perr *llm.ProviderError
			if !errors.As(result.Err, &perr) {
				t.Fatalf("result.Err = %v (%T), want errors.As *llm.ProviderError", result.Err, result.Err)
			}
			if perr.Status != tt.status || perr.Body != tt.body {
				t.Errorf("ProviderError = {Status: %d, Body: %q}, want {%d, %q}", perr.Status, perr.Body, tt.status, tt.body)
			}
			if !strings.Contains(result.Err.Error(), tt.body) {
				t.Errorf("error text %q does not carry the provider's answer %q", result.Err.Error(), tt.body)
			}
		})
	}
}

func TestProviderFailureBodyIsBoundedAndCarriesNoCredentials(t *testing.T) {
	t.Parallel()
	// given a server that echoes the request's credentials in a long answer
	ts, _ := failingServer(t, 401, `{"error":{"message":"bad key {authorization} `+strings.Repeat("x", 4*llm.MaxExcerptBytes)+`"}}`, nil)
	p, err := New(Config{Name: "openai-compat", BaseURL: ts.URL, APIKey: testAPIKey})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	// when a stream is opened
	_, result := streamAndCollect(t, p)

	// then the excerpt is capped and the key is gone from it
	var perr *llm.ProviderError
	if !errors.As(result.Err, &perr) {
		t.Fatalf("result.Err = %v (%T), want errors.As *llm.ProviderError", result.Err, result.Err)
	}
	if len(perr.Body) > llm.MaxExcerptBytes {
		t.Errorf("len(Body) = %d, want at most %d", len(perr.Body), llm.MaxExcerptBytes)
	}
	if strings.Contains(result.Err.Error(), testAPIKey) {
		t.Errorf("error text leaks the API key: %q", result.Err.Error())
	}
	if llm.CauseOf(result.Err) != llm.CauseKeyRejected {
		t.Errorf("CauseOf = %q, want %q for an answer longer than the excerpt", llm.CauseOf(result.Err), llm.CauseKeyRejected)
	}
}

func TestProviderUnreachable(t *testing.T) {
	closed := httptest.NewServer(http.NotFoundHandler())
	closedURL := closed.URL
	closed.Close()

	tests := []struct {
		name    string
		baseURL string
		wantDNS bool
	}{
		{name: "nothing listens on the port", baseURL: closedURL},
		// .invalid never resolves (RFC 2606), so this needs no network.
		{name: "the host name does not resolve", baseURL: "http://provider.invalid", wantDNS: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			// given a provider address nothing answers on
			p, err := New(Config{Name: "openai-compat", BaseURL: tt.baseURL, APIKey: testAPIKey, Retry: llm.RetryPolicy{MaxRetries: -1}})
			if err != nil {
				t.Fatalf("New: %v", err)
			}

			// when a stream is opened
			_, result := streamAndCollect(t, p)

			// then the failure is unreachable, and still transient
			if got := llm.CauseOf(result.Err); got != llm.CauseUnreachable {
				t.Errorf("CauseOf = %q, want %q (err: %v)", got, llm.CauseUnreachable, result.Err)
			}
			var terr *llm.TransientError
			if !errors.As(result.Err, &terr) {
				t.Errorf("result.Err = %v (%T), want errors.As *TransientError", result.Err, result.Err)
			}
			var dnsErr *net.DNSError
			if got := errors.As(result.Err, &dnsErr); got != tt.wantDNS {
				t.Errorf("errors.As(*net.DNSError) = %v, want %v (err: %v)", got, tt.wantDNS, result.Err)
			}
		})
	}
}
