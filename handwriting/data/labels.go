package data

import (
	"fmt"
	"strconv"
	"strings"
)

// Class labels are stored on disk as folder names (see LoadImageDir), which
// raises two portability problems the encode/decode pair below solves:
//
//   - case-insensitive filesystems (Windows, default macOS) cannot hold both
//     an "a" and an "A" folder, so single lowercase letters get a "_lower"
//     suffix: label "a" lives in folder "a_lower";
//   - a handful of characters are illegal or awkward in folder names (/ \ : etc.),
//     so those are written as "uXXXX" (uppercase hex of the code point).
//
// Digits, uppercase letters, and any multi-character name pass through
// unchanged, which keeps existing hand-labelled corpora working as-is.

const lowerSuffix = "_lower"

// unsafeFolderChars are characters that can't (or shouldn't) be a folder name.
const unsafeFolderChars = "/\\:*?\"<>|. "

// FolderForLabel returns the filesystem-safe folder name for a class label.
func FolderForLabel(label string) string {
	r := []rune(label)
	if len(r) != 1 {
		return label
	}
	c := r[0]
	switch {
	case c >= 'a' && c <= 'z':
		return label + lowerSuffix
	case c < 0x21 || strings.ContainsRune(unsafeFolderChars, c):
		return fmt.Sprintf("u%04X", c)
	default:
		return label
	}
}

// LabelForFolder inverts FolderForLabel: folder name -> class label.
func LabelForFolder(name string) string {
	if s := strings.TrimSuffix(name, lowerSuffix); s != name && len([]rune(s)) == 1 {
		return s
	}
	if len(name) == 5 && name[0] == 'u' {
		if code, err := strconv.ParseUint(name[1:], 16, 32); err == nil {
			return string(rune(code))
		}
	}
	return name
}
