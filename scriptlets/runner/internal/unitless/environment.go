// Code copied from juju/juju internal/worker/unitless/environment.go at commit e1fccb82cf01ae203f1b4bd43401c39902778ef8.
// Do not edit: only the import paths of Juju-internal packages are rewritten
// (see scripts/check-juju-copy.sh). Everything after this header is Juju's.

// Copyright 2026 Canonical Ltd.
// Licensed under the AGPLv3, see LICENCE file for details.

package unitless

import (
	"sync"

	"scriptlet-runner/internal/scriptlet"
)

var globalEnv = sync.OnceValue(func() *scriptlet.EnvRegistry {
	env := &scriptlet.EnvRegistry{}
	scriptlet.RegisterEnv(env)
	return env
})
