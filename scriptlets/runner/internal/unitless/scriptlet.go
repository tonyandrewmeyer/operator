// Code copied from juju/juju internal/worker/unitless/scriptlet.go at commit e1fccb82cf01ae203f1b4bd43401c39902778ef8.
// Do not edit: only the import paths of Juju-internal packages are rewritten
// (see scripts/check-juju-copy.sh). Everything after this header is Juju's.

// Copyright 2026 Canonical Ltd.
// Licensed under the AGPLv3, see LICENCE file for details.

package unitless

import "time"

const (
	defaultMaxAllocs   = 10 * 1024 * 1024
	defaultMaxSteps    = 100_000
	defaultMaxDuration = 5 * time.Second
)
