"""Optional mid-queue helper for the slower card, using unchanged training entries."""
from . import train as t


def run():
    tasks = list(t.jobs())
    origin = t.fit
    assert tasks[15] == ("common", "all", "external")
    # Only after card 1's reverse traversal exits. Use its free capacity
    # for a subset of card 0's middle jobs. Keep a whole group as buffer.
    def touched(j):
        return any(t.name(*tasks[j], seed, mode).exists()
                   for i,seed in enumerate(t.seeds) for k,mode in enumerate(t.ARMS)
                   if (j+i+k)%2 == 0)

    def help_fit(task, seed, mode, *args):
        j = tasks.index(task)
        assert (j+t.seeds.index(seed)+t.ARMS.index(mode))%2 == 0
        if t.name(*task,seed,mode).exists():
            return
        if touched(14) or touched(j+2):
            print('buffer reached',j,flush=True)
            return
        origin(task,seed,mode,*args)

    t.jobs = lambda: iter(tasks[15:18])
    t.fit = help_fit
    t.run(1)


if __name__=="__main__":
    run()
