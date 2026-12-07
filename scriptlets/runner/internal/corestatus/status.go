// Package corestatus is a minimal stand-in for
// github.com/juju/juju/core/status, providing only the Status type, its
// String method, and the workload status values the copied Juju files use.
package corestatus

// Status is the status of an entity, such as an application's workload.
type Status string

// String returns a string representation of the Status.
func (s Status) String() string {
	return string(s)
}

// Workload status values that a scriptlet may set.
const (
	Maintenance Status = "maintenance"
	Waiting     Status = "waiting"
	Blocked     Status = "blocked"
	Active      Status = "active"
)
