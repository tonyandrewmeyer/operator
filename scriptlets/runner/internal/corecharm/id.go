// Package corecharm is a minimal stand-in for
// github.com/juju/juju/core/charm, providing only the ID type the copied
// Juju files use. The runner never sets it.
package corecharm

// ID represents a charm unique identifier.
type ID string
