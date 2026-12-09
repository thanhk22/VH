class Episode:
    """True starts the dwell timer, False starts recovery, None breaks both timers."""

    def __init__(self, store, kind, simulation):
        self.store, self.kind, self.sim = store, kind, simulation
        self.active = any(
            e["kind"] == kind and not e.get("is_test", False)
            for e in store.events(active=True)
        )
        self.since = self.recover = self.last = None

    def update(self, abnormal, now, delay, detail, max_gap=3, *, snapshot_factory=None):
        if self.last is not None and now - self.last > max_gap:
            self.since = self.recover = None
        self.last = now
        if abnormal is None:
            self.since = self.recover = None
        elif abnormal:
            self.recover = None
            self.since = now if self.since is None else self.since
            if not self.active and now - self.since >= delay:
                snapshot = snapshot_factory() if snapshot_factory and not self.sim else None
                self.store.start_event(self.kind, detail, self.sim, snapshot=snapshot)
                self.active = True
        else:
            self.since = None
            self.recover = now if self.recover is None else self.recover
            if self.active and now - self.recover >= 3:
                self.store.end_event(self.kind)
                self.active = False


def alarm_kind(events):
    pending = {e["kind"] for e in events if e["ack"] is None and e["ended"] is None}
    return "red" if "red" in pending else None
