#pragma once
#include <cuda_runtime.h>

// cuFFT's plan creation, size estimate and plan destruction each wait for all
// work queued on the device, on every stream, while holding a lock that every
// such call in the process takes: behind a long queue on one GPU they stall the
// same calls on every other GPU. Call this first, so the wait happens outside
// that lock and the cuFFT call holds it only for its own milliseconds. Work
// another thread queues on this device in between is still waited for under
// the lock; closing that would take a per-device lock on every launch.
inline void drain_before_planning() { cudaDeviceSynchronize(); }
