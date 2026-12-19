"""Tests of the asr service, on one CPU thread.

pytest imports this file before conftest.py imports torch, and torch reads the thread
count once, when it loads. The tiny model gains nothing from more threads, and on a
shared server a thread per core in every thread of ours ran the suite for hours. One
thread also gives the same sums on every machine.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
