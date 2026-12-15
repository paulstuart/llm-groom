//go:build unix

package executor

import (
	"os"
	"path/filepath"
	"syscall"
)

// AvailableBytes returns the unprivileged free bytes on the filesystem hosting dir.
func AvailableBytes(dir string) (uint64, error) {
	p := filepath.Clean(dir)
	for {
		if _, err := os.Stat(p); err == nil {
			break
		}
		parent := filepath.Dir(p)
		if parent == p {
			break
		}
		p = parent
	}
	var st syscall.Statfs_t
	if err := syscall.Statfs(p, &st); err != nil {
		return 0, err
	}
	return st.Bavail * uint64(st.Bsize), nil
}
