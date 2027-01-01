"""A limit on how many people's runs of a page compute at once.

Streamlit gives every visitor's run its own thread, and they all share one Python process. Past a
handful, they slow each other down rather than share the work: with 250 people opening the volatility
surface at once, the median wait was 46 s. Two at a time, it's 14 s. So each page lets PAGE_RUNS runs
in, and the rest wait their turn.

The limit is per page, so a crowd on a slow page doesn't hold up the others: with 40 people running exotic
options, one in twenty changes on the Greeks tab took 5 s or more. Now it's 0.1 s.
"""

import threading
from contextlib import contextmanager

import streamlit as st

PAGE_RUNS = 2  # Community Cloud gives an app at most 2 cores
MAX_WAIT_S = 60.0  # then run anyway: runs that hang mustn't close the page for everyone


@st.cache_resource(show_spinner=False)
def _slots(page: str) -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(PAGE_RUNS)


@contextmanager
def turn(page: str):
    """Wait for a turn to run `page`, and hold it until the run ends, is stopped or is replaced by a newer one."""
    slots = _slots(page)
    got_slot = slots.acquire(timeout=MAX_WAIT_S)
    try:
        yield
    finally:
        if got_slot:
            slots.release()
