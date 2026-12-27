package llm

import (
	"errors"
	"fmt"
	"strings"
	"unicode/utf8"
)

// Sentinel errors for pi-llm-go.
var (
	ErrProviderFatal        = errors.New("provider fatal error")
	ErrInvalidModel         = errors.New("invalid model")
	ErrUnsupportedFeature   = errors.New("unsupported feature")
	ErrMalformedResponse    = errors.New("malformed provider response")
	ErrTransportUnsupported = errors.New("transport not supported by provider")
	// ErrProviderStop marks a provider-terminated message: the stream ended
	// with a terminal stop/finish reason that has no portable mapping (Gemini
	// SAFETY/RECITATION/..., OpenAI content_filter/network_error, or a
	// genuinely unknown reason). Fatal — the message did not complete.
	ErrProviderStop    = errors.New("provider stop")
	ErrContextOverflow = errors.New("context length exceeded")
)

// FailureCause says why a provider call failed, as far as the provider's
// answer (or the lack of one) lets the adapter tell. CauseOf reads it from
// any error a provider returns.
type FailureCause string

// Causes a provider adapter can tell apart. Everything else is CauseUnknown.
const (
	// CauseUnknown is the zero value: no more specific cause was recognized.
	CauseUnknown FailureCause = ""
	// CauseKeyRejected means the provider refused the API key or credentials.
	CauseKeyRejected FailureCause = "key_rejected"
	// CauseModelNotFound means the provider knows no such model or endpoint.
	CauseModelNotFound FailureCause = "model_not_found"
	// CauseUnreachable means no HTTP response arrived: name resolution,
	// connecting, TLS, or a timeout failed on the way to the provider.
	CauseUnreachable FailureCause = "unreachable"
)

// ProviderError is a failed provider call with what is known about why. It
// sits inside the existing classification, not beside it: adapters wrap it in
// ErrProviderFatal when retrying cannot help and in TransientError when it
// can, so errors.Is/As on those keep working and CauseOf adds the reason.
type ProviderError struct {
	// Provider names the adapter that made the call.
	Provider string
	// Cause is the recognized reason, or CauseUnknown.
	Cause FailureCause
	// Status is the HTTP status of the response, 0 when none arrived.
	Status int
	// Body is an Excerpt of what the provider answered. It is text supplied
	// by the provider (or by a proxy in front of it), not by this library:
	// treat it as untrusted when displaying it.
	Body string
	// Err is the underlying error, when there is one.
	Err error
}

func (e *ProviderError) Error() string {
	switch {
	case e.Status == 0:
		return fmt.Sprintf("%s: request failed: %v", e.Provider, e.Err)
	case e.Body == "":
		return fmt.Sprintf("%s: HTTP %d", e.Provider, e.Status)
	}
	return fmt.Sprintf("%s: HTTP %d: %s", e.Provider, e.Status, e.Body)
}

func (e *ProviderError) Unwrap() error { return e.Err }

// CauseOf returns why a provider call failed. It is CauseUnknown for nil, for
// errors that carry no ProviderError, and for failures no adapter recognized.
func CauseOf(err error) FailureCause {
	var perr *ProviderError
	if errors.As(err, &perr) {
		return perr.Cause
	}
	return CauseUnknown
}

// MaxExcerptBytes bounds an Excerpt.
const MaxExcerptBytes = 512

// Excerpt prepares provider-supplied text for ProviderError.Body: every
// occurrence of the given secrets (the request's own credentials) is
// replaced, whitespace runs collapse so it stays on one line, and the result
// is cut to MaxExcerptBytes without splitting a character.
func Excerpt(text string, secrets ...string) string {
	for _, secret := range secrets {
		if secret != "" {
			text = strings.ReplaceAll(text, secret, "[redacted]")
		}
	}
	text = strings.Join(strings.Fields(text), " ")
	if len(text) <= MaxExcerptBytes {
		return text
	}
	cut := MaxExcerptBytes
	for cut > 0 && !utf8.RuneStart(text[cut]) {
		cut--
	}
	return text[:cut]
}
