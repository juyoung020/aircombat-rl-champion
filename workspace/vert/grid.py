import sys, json, itertools
sys.path.insert(0, r"C:\aircombat-ab\vert")
from multiprocessing import Pool
import dive
def f(a): return dive.run(*a)
if __name__ == "__main__":
    jobs = [(k, d, s, 1) for k, d, s in itertools.product((1, 2, 4, 8, 10000), (5, 10, 20, 40), (0, 1, 2))]
    with Pool(6) as p:
        for r in p.imap_unordered(f, jobs):
            print(json.dumps(r), flush=True)
