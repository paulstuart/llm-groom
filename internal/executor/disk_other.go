//go:build !unix

package executor

// AvailableBytes returns 0 on platforms without syscall.Statfs; callers treat 0 with nil error as unknown.
func AvailableBytes(string) (uint64, error) {
	return 0, nil
}
