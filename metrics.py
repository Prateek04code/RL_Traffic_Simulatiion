import spec


class MetricLogger:
    def __init__(self, env):
        if env.conn is None:
            raise RuntimeError("metrics require an initialized environment")

        self.conn = env.conn
        self._original_step = self.conn.simulationStep
        self._seen = set()
        self._wait_by_vehicle = {}
        self._queue_sum = 0
        self._queue_samples = 0
        self._arrived = set()
        self.conn.simulationStep = self._simulation_step

    def _simulation_step(self, *args, **kwargs):
        result = self._original_step(*args, **kwargs)
        self._collect()
        return result

    def _collect(self):
        vehicles = set()
        queue = 0
        for lane in spec.LANES:
            vehicles.update(self.conn.lane.getLastStepVehicleIDs(lane))
            queue += self.conn.lane.getLastStepHaltingNumber(lane)

        self._queue_sum += queue
        self._queue_samples += 1
        self._arrived.update(self.conn.simulation.getArrivedIDList())

        for vehicle in vehicles:
            self._seen.add(vehicle)
            if self.conn.vehicle.getSpeed(vehicle) < 0.1:
                self._wait_by_vehicle[vehicle] = (
                    self._wait_by_vehicle.get(vehicle, 0.0) + 1.0
                )

    def summary(self):
        total_wait = sum(self._wait_by_vehicle.values())
        return {
            "avg_wait": total_wait / len(self._seen) if self._seen else 0.0,
            "max_wait": max(self._wait_by_vehicle.values(), default=0.0),
            "avg_queue": (
                self._queue_sum / self._queue_samples
                if self._queue_samples
                else 0.0
            ),
            "throughput": len(self._arrived),
        }
