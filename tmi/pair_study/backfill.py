"""Optional reverse traversal of disjoint late jobs with the original fit routine.

Run at most one helper per GPU. The forward workers validate each completed
signature. Leave two whole source sets between workers and train no final heads
here. The training and prediction routines are imported unchanged.
"""
import sys
import time
from . import train as s


def run(card):
    original = s.jobs
    forward = list(original())
    # Reversing 31 groups leaves the parity of each group intact.
    assert len(forward) == 31
    origin = s.fit

    def late():
        for task in reversed(forward):
            if task[0] == "common":
                return
            yield task

    def helper(task, seed, mode, *a, **kw):
        if s.name(*task, seed, mode).exists():
            return
        pos = forward.index(task)
        guard = forward[pos-2]
        # Different cards own complementary cells. A faster helper on
        # the other GPU must not be mistaken for the corresponding front.
        if any(s.name(*guard, sn, arm).exists()
               for i,sn in enumerate(s.seeds) for j,arm in enumerate(s.ARMS)
               if (pos-2+i+j)%2 == card):
            print(time.ctime(), "guard", pos, flush=True)
            sys.exit(0)
        if s.t.cuda.mem_get_info()[0] < 5 * 2**30:
            print(time.ctime(), "memory reserve", flush=True)
            sys.exit(0)
        origin(task, seed, mode, *a, **kw)

    s.fit = helper
    s.jobs = late
    s.run(card)


if __name__ == "__main__":
    run(int(sys.argv[1]))
