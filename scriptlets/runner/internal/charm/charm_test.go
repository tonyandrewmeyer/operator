package charm

import (
	"archive/zip"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func write(t *testing.T, root string, files map[string]string) {
	t.Helper()
	for name, content := range files {
		p := filepath.Join(root, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func paths(ch *Charm) []string {
	out := []string{}
	for _, s := range ch.Sources {
		out = append(out, s.Path)
	}
	return out
}

const meta = "unitless: true\nassumes:\n  - virtual-charm >= 1.0\n"

// The selection rules of readScriptletSources: recursive under scriptlets/,
// path.Ext == ".star" exactly, regular files only (no symlinks), sorted by
// the full name, "scriptlets/" stripped. Load-path validity is starform's
// job and isn't checked here.
func TestSelectionRules(t *testing.T) {
	root := t.TempDir()
	write(t, root, map[string]string{
		"metadata.yaml":              meta,
		"scriptlets/zeta.star":       "z = 1\n",
		"scriptlets/alpha.star":      "a = 1\n",
		"scriptlets/lib/b_mod.star":  "b = 1\n",
		"scriptlets/lib_x.star":      "x = 1\n",
		"scriptlets/notes.txt":       "not a scriptlet",
		"scriptlets/upper.STAR":      "u = 1\n",
		"scriptlets/archive.star.gz": "x",
		"scriptlets/bad-name.star":   "y = 1\n", // selected; starform rejects it at load
		"scriptlets/.hidden.star":    "h = 1\n", // selected (path.Ext is .star)
		"top.star":                   "outside scriptlets/",
		"lib/other.star":             "outside scriptlets/",
	})
	if err := os.Symlink("alpha.star", filepath.Join(root, "scriptlets/link.star")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(root, "scriptlets/lib"), filepath.Join(root, "scriptlets/linkdir")); err != nil {
		t.Fatal(err)
	}
	ch, err := Load(root, true)
	if err != nil {
		t.Fatal(err)
	}
	// Byte order of "scriptlets/<path>": "." < "a" < "b" < "l" ("lib/" < "lib_",
	// since "/" < "_") < "z".
	want := []string{".hidden.star", "alpha.star", "bad-name.star", "lib/b_mod.star", "lib_x.star", "zeta.star"}
	if got := paths(ch); !reflect.DeepEqual(got, want) {
		t.Fatalf("sources = %q, want %q", got, want)
	}
	if string(ch.Sources[1].Content) != "a = 1\n" {
		t.Fatalf("content = %q", ch.Sources[1].Content)
	}
}

func TestSelectionFromArchiveMatchesDirectory(t *testing.T) {
	root := t.TempDir()
	files := map[string]string{
		"metadata.yaml":           "name: x\n" + meta,
		"scriptlets/b.star":       "b = 1\n",
		"scriptlets/a/inner.star": "i = 1\n",
		"scriptlets/a.star":       "a = 1\n",
		"scriptlets/readme.md":    "no",
	}
	write(t, root, files)
	zpath := filepath.Join(t.TempDir(), "x.charm")
	f, err := os.Create(zpath)
	if err != nil {
		t.Fatal(err)
	}
	zw := zip.NewWriter(f)
	for name, content := range files {
		w, _ := zw.Create(name)
		w.Write([]byte(content))
	}
	// A symlink member must be skipped, as Juju does.
	hdr := &zip.FileHeader{Name: "scriptlets/link.star"}
	hdr.SetMode(os.ModeSymlink | 0o777)
	w, _ := zw.CreateHeader(hdr)
	w.Write([]byte("a.star"))
	zw.Close()
	f.Close()

	fromDir, err := Load(root, true)
	if err != nil {
		t.Fatal(err)
	}
	fromZip, err := Load(zpath, true)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"a.star", "a/inner.star", "b.star"} // "." < "/"
	if got := paths(fromDir); !reflect.DeepEqual(got, want) {
		t.Fatalf("dir sources = %q, want %q", got, want)
	}
	if got := paths(fromZip); !reflect.DeepEqual(got, want) {
		t.Fatalf("zip sources = %q, want %q", got, want)
	}
}

func TestCharmChecks(t *testing.T) {
	for _, tc := range []struct {
		name  string
		files map[string]string
		err   string
	}{
		{"ok", map[string]string{"metadata.yaml": meta, "scriptlets/a.star": "a = 1\n"}, ""},
		{"metadata wins", map[string]string{"metadata.yaml": meta, "charmcraft.yaml": "type: charm\n", "scriptlets/a.star": "x = 1\n"}, ""},
		{"no assumes", map[string]string{"metadata.yaml": "unitless: true\n", "scriptlets/a.star": "x = 1\n"}, ""},
		{"YAML 1.1 bool", map[string]string{"metadata.yaml": "unitless: yes\n", "scriptlets/a.star": "x = 1\n"}, ""},
		{"unitless false", map[string]string{"metadata.yaml": "unitless: false\n", "scriptlets/a.star": "x = 1\n"}, "does not set unitless: true"},
		{"unitless absent", map[string]string{"metadata.yaml": "name: x\n", "scriptlets/a.star": "x = 1\n"}, "does not set unitless: true"},
		{"unitless quoted", map[string]string{"metadata.yaml": "unitless: \"true\"\n", "scriptlets/a.star": "x = 1\n"}, `unitless: expected bool, got "true"`},
		{"unitless list", map[string]string{"metadata.yaml": "unitless: [true]\n", "scriptlets/a.star": "x = 1\n"}, "unitless: expected bool"},
		{"old assumes only", map[string]string{"metadata.yaml": "assumes:\n  - unitless\n", "scriptlets/a.star": "x = 1\n"}, "no longer reads assumes: [unitless]"},
		{"old assumes kept", map[string]string{"metadata.yaml": "unitless: true\nassumes:\n  - unitless\n", "scriptlets/a.star": "x = 1\n"}, "Juju no longer provides"},
		{"unitless in any-of is not checked", map[string]string{"metadata.yaml": "unitless: true\nassumes:\n  - any-of:\n    - unitless\n    - virtual-charm\n", "scriptlets/a.star": "x = 1\n"}, ""},
		{"hooks", map[string]string{"metadata.yaml": meta, "scriptlets/a.star": "x = 1\n", "hooks/install": "#!/bin/sh\n"}, "alongside hooks"},
		{"dispatch", map[string]string{"metadata.yaml": meta, "scriptlets/a.star": "x = 1\n", "dispatch": "#!/bin/sh\n"}, "alongside hooks"},
		{"no scriptlets", map[string]string{"metadata.yaml": meta, "scriptlets/a.txt": "x"}, "sets unitless: true but has no scriptlets"},
		{"no metadata", map[string]string{"scriptlets/a.star": "x = 1\n"}, "no metadata.yaml"},
		// Charmcraft rejects unitless in charmcraft.yaml, so it isn't read from there.
		{"unitless in charmcraft.yaml", map[string]string{"charmcraft.yaml": meta, "scriptlets/a.star": "x = 1\n"}, "unitless: true goes in a metadata.yaml next to charmcraft.yaml"},
		{"no metadata, no scriptlets", map[string]string{"charmcraft.yaml": "type: charm\n", "scriptlets/a.txt": "x"}, "no metadata.yaml"},
		{"old assumes in charmcraft.yaml", map[string]string{"charmcraft.yaml": "assumes:\n  - unitless\n", "scriptlets/a.star": "x = 1\n"}, "charmcraft.yaml has unitless in assumes"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			write(t, root, tc.files)
			_, err := Load(root, true)
			if tc.err == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			var inv *InvalidError
			if err == nil || !strings.Contains(err.Error(), tc.err) {
				t.Fatalf("err = %v, want %q", err, tc.err)
			}
			if !asInvalid(err, &inv) {
				t.Fatalf("err %T is not *InvalidError", err)
			}
			if _, err := Load(root, false); err != nil {
				t.Fatalf("with checks skipped: %v", err)
			}
		})
	}
}

// The whole message for a source tree with only charmcraft.yaml, since it's
// what tells the author where unitless goes.
func TestNoMetadataMessage(t *testing.T) {
	root := t.TempDir()
	write(t, root, map[string]string{"charmcraft.yaml": "type: charm\n" + meta, "scriptlets/a.star": "x = 1\n"})
	_, err := Load(root, true)
	want := "charm has no metadata.yaml: unitless: true goes in a metadata.yaml next to charmcraft.yaml, " +
		"because Charmcraft doesn't accept a unitless key in charmcraft.yaml (use --skip-charm-checks to run anyway)"
	if err == nil || err.Error() != want {
		t.Fatalf("err = %v, want %q", err, want)
	}

	write(t, root, map[string]string{"charmcraft.yaml": "type: charm\nassumes:\n  - unitless\n"})
	_, err = Load(root, true)
	want += "; charmcraft.yaml has unitless in assumes, which Juju no longer reads: remove it, since unitless: true replaces it"
	if err == nil || err.Error() != want {
		t.Fatalf("err = %v, want %q", err, want)
	}
}

// A packed charm always has metadata.yaml, but an archive without one is
// still rejected rather than read as not unitless.
func TestArchiveWithoutMetadata(t *testing.T) {
	zpath := filepath.Join(t.TempDir(), "x.charm")
	f, err := os.Create(zpath)
	if err != nil {
		t.Fatal(err)
	}
	zw := zip.NewWriter(f)
	w, _ := zw.Create("scriptlets/a.star")
	w.Write([]byte("a = 1\n"))
	zw.Close()
	f.Close()
	_, err = Load(zpath, true)
	if err == nil || !strings.Contains(err.Error(), "charm archive has no metadata.yaml") {
		t.Fatalf("err = %v", err)
	}
	if _, err := Load(zpath, false); err != nil {
		t.Fatalf("with checks skipped: %v", err)
	}
}

func asInvalid(err error, target **InvalidError) bool {
	e, ok := err.(*InvalidError)
	*target = e
	return ok
}
