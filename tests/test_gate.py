"""The limit on how many runs of a page compute at once (ui/gate.py)."""

import threading

import pytest

from ui import gate


class Visitor:
    """One visitor's run of a page, in its own thread, as Streamlit does it."""

    def __init__(self, page: str):
        self.started, self.finish = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run, args=(page,), daemon=True)
        self.thread.start()

    def _run(self, page: str) -> None:
        with gate.turn(page):
            self.started.set()
            self.finish.wait(10)

    def leave(self) -> None:
        self.finish.set()
        self.thread.join(10)


@pytest.fixture(autouse=True)
def fresh_slots():
    gate._slots.clear()


def test_a_crowded_page_runs_two_at_a_time_and_other_pages_are_unaffected():
    first, second = Visitor("Slow"), Visitor("Slow")
    assert first.started.wait(5) and second.started.wait(5)
    third = Visitor("Slow")
    assert not third.started.wait(0.2)

    other = Visitor("Light")
    assert other.started.wait(5)

    first.leave()
    assert third.started.wait(5)
    for visitor in (second, third, other):
        visitor.leave()


def test_a_run_that_is_stopped_or_fails_gives_its_turn_back():
    class Stopped(BaseException):  # st.stop and st.rerun end a run with one of these
        pass

    for error in (Stopped, ValueError, Stopped, ValueError):
        with pytest.raises(error), gate.turn("Page"):
            raise error
    after = Visitor("Page")
    assert after.started.wait(5)
    after.leave()


def test_runs_that_hang_do_not_close_the_page(monkeypatch):
    monkeypatch.setattr(gate, "MAX_WAIT_S", 0.1)
    hung = [Visitor("Page"), Visitor("Page")]
    assert all(v.started.wait(5) for v in hung)
    late = Visitor("Page")
    assert late.started.wait(5)
    late.leave()
    extra = Visitor("Page")  # the late run took no slot, so it gives none back
    assert extra.started.wait(5)
    for visitor in (extra, *hung):
        visitor.leave()
    with gate.turn("Page"), gate.turn("Page"):
        assert not gate._slots("Page").acquire(blocking=False)
