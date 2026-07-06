package data

import "testing"

func TestFolderLabelRoundTrip(t *testing.T) {
	cases := []struct{ label, folder string }{
		{"A", "A"},
		{"7", "7"},
		{"a", "a_lower"},
		{"z", "z_lower"},
		{"/", "u002F"},
		{" ", "u0020"},
		{"N1", "N1"}, // multi-char labels pass through untouched
	}
	for _, c := range cases {
		if got := FolderForLabel(c.label); got != c.folder {
			t.Errorf("FolderForLabel(%q) = %q, want %q", c.label, got, c.folder)
		}
		if got := LabelForFolder(c.folder); got != c.label {
			t.Errorf("LabelForFolder(%q) = %q, want %q", c.folder, got, c.label)
		}
	}
}

func TestLabelForFolderLeavesOrdinaryNamesAlone(t *testing.T) {
	for _, name := range []string{"B", "3", "unknown", "ab_lower"} {
		if got := LabelForFolder(name); got != name {
			t.Errorf("LabelForFolder(%q) = %q, want unchanged", name, got)
		}
	}
}
