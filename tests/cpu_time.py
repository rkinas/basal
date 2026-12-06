"""Timing for the CPU tests that check how a cost grows, or that it stays small, on a machine other work loads (the
whole suite with -n 8 beside other jobs).

A wall-clock limit fails whenever the test is descheduled, and a ratio of two wall times whenever one of them is. These
helpers read the CPU time of the calling thread (time.thread_time: time spent descheduled does not count), take the
best of several runs, and run the two sizes of a growth check in turn, so that a slower core or a busy memory bus in
one stretch slows both sizes alike. The work measured must run in the calling thread."""
import time

FLOOR = 1e-4  # (seconds: a small size that takes less is counted as this much, so the ratio errs low)


def cpu_seconds(fn, reps=1):
    """The least CPU time of the calling thread over reps calls of fn()."""
    best = float("inf")
    for _ in range(reps):
        t = time.thread_time()
        fn()
        best = min(best, time.thread_time() - t)
    return best


def growth(small, large, below, reps=5):
    """CPU time of large() over that of small(): the best of up to reps runs of each, taken in turn, after one run of
    small() to warm up (compiled patterns, caches). It stops once the ratio is under `below` after two runs of each, so
    linear code costs a few runs and a quadratic one gets every run to show that its ratio is not noise."""
    small()
    s = big = float("inf")
    for i in range(reps):
        s = min(s, cpu_seconds(small))
        big = min(big, cpu_seconds(large))
        if i >= 1 and big / max(s, FLOOR) < below:
            break
    return big / max(s, FLOOR)
