// Code copied from juju/juju domain/unitless/types.go at commit e1fccb82cf01ae203f1b4bd43401c39902778ef8.
// Do not edit: only the import paths of Juju-internal packages are rewritten
// (see scripts/check-juju-copy.sh). Everything after this header is Juju's.

// Copyright 2026 Canonical Ltd.
// Licensed under the AGPLv3, see LICENCE file for details.

package unitless

import (
	"context"

	coreapplication "scriptlet-runner/internal/coreapplication"
	corecharm "scriptlet-runner/internal/corecharm"
	coreerrors "scriptlet-runner/internal/coreerrors"
	corelife "scriptlet-runner/internal/corelife"
	"scriptlet-runner/internal/errors"
)

// ScriptletApplication contains an application's identity, lifecycle, and
// Starform sources.
type ScriptletApplication struct {
	UUID coreapplication.UUID
	Name string
	Life corelife.Value

	// CharmUUID identifies the charm whose sources are loaded, so consumers can
	// detect a refresh even when the sources are unchanged.
	CharmUUID corecharm.ID

	// Sources are the Starform sources to load.
	Sources []ScriptSource
}

// Validate checks that a scriptlet application can be loaded.
func (s ScriptletApplication) Validate() error {
	if len(s.Sources) == 0 {
		return errors.New("no scriptlet sources not valid").Add(coreerrors.NotValid)
	}
	for _, source := range s.Sources {
		if source.LoadPath == "" {
			return errors.New("empty scriptlet source path not valid").Add(coreerrors.NotValid)
		}
		if source.Source == "" {
			return errors.Errorf("empty scriptlet source %q not valid", source.LoadPath).Add(coreerrors.NotValid)
		}
	}
	return nil
}

// ScriptSource is one Starform source file.
type ScriptSource struct {
	// LoadPath is the stable logical Starlark source/load path.
	LoadPath string

	// Source is the Starlark source text.
	Source string
}

// Path implements starform.ScriptSource.
func (s ScriptSource) Path() string {
	return s.LoadPath
}

// Content implements starform.ScriptSource.
func (s ScriptSource) Content(context.Context) ([]byte, error) {
	return []byte(s.Source), nil
}

// EventType is the name of an event emitted to an application's scriptlet.
type EventType string

// String returns the name of the event type.
func (e EventType) String() string {
	return string(e)
}

const (
	// EventConfigChanged is the event emitted when an application's
	// configuration changes.
	EventConfigChanged EventType = "config_changed"
)

// Event is emitted to an application's staged scriptlet when something
// pertinent to the application changes.
type Event struct {
	// Name is the type of the event.
	Name EventType

	// Attrs are data associated with the event,
	// particular to the application receiving it.
	Attrs map[string]any
}
