// Package charm reads a unitless charm's scriptlet sources from a charm
// directory or a packed .charm archive, using the rules Juju applies when it
// reads a charm archive and validates it on add-charm.
//
// Juju references (juju/juju main at dd67e2c9103e):
//   - domain/deployment/charm/charmarchive.go, readScriptletSources: every
//     archive member under "scriptlets/" whose path.Ext is ".star" and that is
//     not a directory or a symlink, sorted by member name, with the
//     "scriptlets/" prefix stripped to give the load path.
//   - domain/application/service/charm.go, validateScriptletSources: no
//     scriptlets alongside hooks/ or dispatch; scriptlets iff the metadata
//     sets "unitless: true".
//   - domain/deployment/charm/meta.go, Meta.UnmarshalYAML: "unitless" must
//     be a YAML boolean (yaml.v2's, so yes/no/on/off count) and defaults to
//     false.
//   - core/assumes: Juju no longer provides a "unitless" feature (it was
//     replaced by "virtual-charm"), so a charm that still lists "unitless"
//     at the top level of assumes fails to deploy. That's checked at deploy
//     time rather than add-charm, but the runner reports it with the
//     add-charm checks, since it's what every charm written for the old
//     rules does.
//
// A source tree needs a metadata.yaml. Charmcraft doesn't accept a top-level
// unitless key in charmcraft.yaml (craft-application's project model forbids
// unknown keys), and the metadata.yaml it generates from charmcraft.yaml
// can't carry one, so a charm can only set unitless: true in a project
// metadata.yaml, which Charmcraft copies into the packed charm unchanged.
//
// starform then skips any source whose path doesn't end in ".star" and
// rejects invalid load paths when the sources are loaded; that happens in
// the runner, not here, so that the error is starform's own.
package charm

import (
	"archive/zip"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"
)

const scriptletsPrefix = "scriptlets/"

// Source is one scriptlet file: its load path (relative to scriptlets/,
// with "/" separators) and its content.
type Source struct {
	Path    string
	Content []byte
}

// Charm is what the runner needs from a charm.
type Charm struct {
	Root    string
	Sources []Source
}

// InvalidError is a charm that Juju would refuse at add-charm time.
type InvalidError struct{ Msg string }

func (e *InvalidError) Error() string { return e.Msg }

// Load reads a charm directory or a .charm (zip) file. If check is true, it
// applies Juju's add-charm scriptlet rules and returns an *InvalidError if
// they fail.
func Load(root string, check bool) (*Charm, error) {
	info, err := os.Stat(root)
	if err != nil {
		return nil, err
	}
	var (
		ch       *Charm
		hasHooks bool
		meta     []byte
		// charmcraft is charmcraft.yaml in a source tree without a
		// metadata.yaml. It's only read for the stale assumes hint.
		charmcraft []byte
	)
	if info.IsDir() {
		ch, err = loadDir(root)
		if err != nil {
			return nil, err
		}
		hasHooks = exists(filepath.Join(root, "hooks"), true) || exists(filepath.Join(root, "dispatch"), false)
		if b, err := os.ReadFile(filepath.Join(root, "metadata.yaml")); err == nil {
			meta = b
		} else if b, err := os.ReadFile(filepath.Join(root, "charmcraft.yaml")); err == nil {
			charmcraft = b
		}
	} else {
		ch, hasHooks, meta, err = loadArchive(root)
		if err != nil {
			return nil, err
		}
	}
	if !check {
		return ch, nil
	}

	hasScriptlets := len(ch.Sources) > 0
	if hasScriptlets && hasHooks {
		return nil, &InvalidError{"charm has scriptlets alongside hooks or a dispatch file"}
	}
	if meta == nil {
		return nil, &InvalidError{noMetadataMessage(info.IsDir(), charmcraft)}
	}
	unitless, assumesUnitless, err := readMeta(meta)
	if err != nil {
		return nil, &InvalidError{fmt.Sprintf("reading metadata.yaml: %v", err)}
	}
	if hasScriptlets && !unitless {
		msg := "charm has scriptlets but does not set unitless: true"
		if assumesUnitless {
			msg += " (Juju no longer reads assumes: [unitless]; set unitless: true in metadata.yaml)"
		}
		return nil, &InvalidError{msg}
	}
	if unitless && !hasScriptlets {
		return nil, &InvalidError{"charm sets unitless: true but has no scriptlets"}
	}
	if assumesUnitless {
		return nil, &InvalidError{`charm assumes unitless, which Juju no longer provides, so deploying it fails with "charm requires feature \"unitless\" but model does not support it" (remove it from assumes; unitless: true replaces it)`}
	}
	return ch, nil
}

// noMetadataMessage explains that a charm without a metadata.yaml can't set
// unitless: true. If the charm is a source tree whose charmcraft.yaml still
// has unitless in assumes, the message also says that Juju no longer reads
// that.
func noMetadataMessage(isDir bool, charmcraft []byte) string {
	if !isDir {
		return "charm archive has no metadata.yaml, so unitless can't be checked (use --skip-charm-checks to run anyway)"
	}
	msg := "charm has no metadata.yaml: unitless: true goes in a metadata.yaml next to charmcraft.yaml, " +
		"because Charmcraft doesn't accept a unitless key in charmcraft.yaml (use --skip-charm-checks to run anyway)"
	// Only assumes is read here. A charmcraft.yaml that isn't valid YAML
	// gets no hint, since Charmcraft reports that itself.
	if _, assumesUnitless, _ := readMeta(charmcraft); assumesUnitless {
		msg += "; charmcraft.yaml has unitless in assumes, which Juju no longer reads: remove it, since unitless: true replaces it"
	}
	return msg
}

func exists(p string, dir bool) bool {
	fi, err := os.Lstat(p)
	if err != nil {
		return false
	}
	if dir {
		return fi.IsDir()
	}
	return !fi.IsDir()
}

// loadDir applies readScriptletSources' selection to a directory tree:
// regular files only (symlinks, to files or directories, are skipped and not
// followed), path.Ext == ".star", sorted as the archive member names would be.
func loadDir(root string) (*Charm, error) {
	ch := &Charm{Root: root}
	base := filepath.Join(root, "scriptlets")
	if _, err := os.Lstat(base); errors.Is(err, fs.ErrNotExist) {
		return ch, nil
	}
	var names []string
	err := filepath.WalkDir(base, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !d.Type().IsRegular() {
			return nil // directories are walked; symlinks and other types skipped
		}
		rel, err := filepath.Rel(root, p)
		if err != nil {
			return err
		}
		name := filepath.ToSlash(rel)
		if strings.HasPrefix(name, scriptletsPrefix) && path.Ext(name) == ".star" {
			names = append(names, name)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Strings(names)
	for _, name := range names {
		b, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(name)))
		if err != nil {
			return nil, fmt.Errorf("reading scriptlet source %q: %w", name, err)
		}
		ch.Sources = append(ch.Sources, Source{Path: strings.TrimPrefix(name, scriptletsPrefix), Content: b})
	}
	return ch, nil
}

func loadArchive(file string) (*Charm, bool, []byte, error) {
	zr, err := zip.OpenReader(file)
	if err != nil {
		return nil, false, nil, err
	}
	defer zr.Close()
	ch := &Charm{Root: file}
	var files []*zip.File
	var meta []byte
	hasHooks := false
	for _, f := range zr.File {
		mode := f.FileInfo().Mode()
		if strings.HasPrefix(f.Name, scriptletsPrefix) && path.Ext(f.Name) == ".star" &&
			!mode.IsDir() && mode&fs.ModeSymlink == 0 {
			files = append(files, f)
		}
		// archiveHasDirectory(zipr, "hooks") || archiveHasFile(zipr, "dispatch")
		if (f.Name == "dispatch" && !mode.IsDir()) || (f.Name == "hooks" && mode.IsDir()) || strings.HasPrefix(f.Name, "hooks/") {
			hasHooks = true
		}
		if f.Name == "metadata.yaml" {
			if meta, err = readZip(f); err != nil {
				return nil, false, nil, err
			}
		}
	}
	sort.Slice(files, func(i, j int) bool { return files[i].Name < files[j].Name })
	for _, f := range files {
		b, err := readZip(f)
		if err != nil {
			return nil, false, nil, fmt.Errorf("reading scriptlet source %q: %w", f.Name, err)
		}
		ch.Sources = append(ch.Sources, Source{Path: strings.TrimPrefix(f.Name, scriptletsPrefix), Content: b})
	}
	return ch, hasHooks, meta, nil
}

func readZip(f *zip.File) ([]byte, error) {
	r, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer r.Close()
	return io.ReadAll(r)
}

// featureName matches the start of an assumes feature expression, such as
// "unitless" or "juju >= 4.2".
var featureName = regexp.MustCompile(`^\s*([a-z][a-z0-9-]*)`)

// yaml11Bools are the plain scalars yaml.v2 (which Juju reads metadata with)
// resolves to a boolean. yaml.v3 only resolves true and false.
var yaml11Bools = map[string]bool{
	"y": true, "Y": true, "yes": true, "Yes": true, "YES": true,
	"true": true, "True": true, "TRUE": true, "on": true, "On": true, "ON": true,
	"n": false, "N": false, "no": false, "No": false, "NO": false,
	"false": false, "False": false, "FALSE": false, "off": false, "Off": false, "OFF": false,
}

// readMeta returns the metadata's unitless value (false if absent) and
// whether a top-level assumes entry names the "unitless" feature.
func readMeta(meta []byte) (unitless, assumesUnitless bool, err error) {
	var doc struct {
		Unitless yaml.Node `yaml:"unitless"`
		Assumes  []any     `yaml:"assumes"`
	}
	if err := yaml.Unmarshal(meta, &doc); err != nil {
		return false, false, err
	}
	for _, a := range doc.Assumes {
		if v, ok := a.(string); ok {
			if m := featureName.FindStringSubmatch(v); m != nil && m[1] == "unitless" {
				assumesUnitless = true
			}
		}
	}
	if n := doc.Unitless; n.Kind != 0 {
		b, ok := false, false
		if n.Kind == yaml.ScalarNode && (n.Tag == "!!bool" || (n.Tag == "!!str" && n.Style == 0)) {
			b, ok = yaml11Bools[n.Value]
		}
		if !ok {
			return false, assumesUnitless, fmt.Errorf("metadata: unitless: expected bool, got %q", n.Value)
		}
		unitless = b
	}
	return unitless, assumesUnitless, nil
}
