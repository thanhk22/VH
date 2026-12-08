class ServoControl:
    def __init__(self, cfg):
        self.cfg = cfg
        self.target = None
        self.angle = 0.0

    def step(self, people, width, dt, pause):
        if self.target is None and people:
            self.target = people[0]["id"]
        person = next((p for p in people if p["id"] == self.target), None)
        if pause:
            return "paused"
        if person is None:
            return "lost" if self.target is not None else "waiting"
        error = (person["box"][0] + person["box"][2]) / width - 1
        if abs(error) > self.cfg.dead:
            velocity = (
                max(-1.0, min(1.0, error * 1.8)) * self.cfg.speed * self.cfg.direction
            )
            self.angle = max(
                self.cfg.servo_min,
                min(self.cfg.servo_max, self.angle + velocity * min(0.25, max(0, dt))),
            )
        return "tracking"
