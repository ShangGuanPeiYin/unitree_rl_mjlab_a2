"""Timestamped transport for the P2 policy. All clocks use simulation milliseconds."""
import torch


class _PacketBuffer:
    """Deliver the newest captured packet that has arrived in each world."""

    def __init__(self, num_envs, device, shape, slots, period_ms):
        self.slots = slots
        self.period_ms = period_ms
        self.payload = torch.zeros((num_envs, slots, *shape), device=device)
        self.captured = torch.full((num_envs, slots), -1, device=device, dtype=torch.long)
        self.due = torch.zeros_like(self.captured)
        self.last_capture = torch.full((num_envs,), -1, device=device, dtype=torch.long)
        self.current = torch.zeros((num_envs, *shape), device=device)

    def clear(self, ids):
        self.captured[ids] = -1
        self.last_capture[ids] = -1
        self.current[ids] = 0

    def put(self, ids, time, delay, payload):
        slots = (time // self.period_ms) % self.slots
        self.payload[ids, slots] = payload
        self.captured[ids, slots] = time
        self.due[ids, slots] = time + delay

    def receive(self, ids, now):
        captured = self.captured[ids]
        arrived = self.due[ids] <= now[:, None]
        newest, slots = captured.masked_fill(~arrived, -1).max(dim=1)
        update = newest > self.last_capture[ids]
        changed = ids[update]
        self.current[changed] = self.payload[changed, slots[update]]
        self.last_capture[changed] = newest[update]


class P2Delay:
    """Three independent links. Seeds are per episode, independent of batch packing.

    At a reset the first proprio sample seeds the stationary pre-episode history.
    The map starts unknown until its first packet arrives. The actuator starts at
    the zero policy action (the environment's nominal joint targets).
    """
    CAPACITY_MS = (40, 60, 100)
    CONTROL_MS = 20
    PHYSICS_MS = 5

    def __init__(self, num_envs, device, capacity_ms=CAPACITY_MS):
        if len(capacity_ms) != 3 or any(type(v) is not int or v < 0 for v in capacity_ms):
            raise ValueError('P2 delay capacities must be three nonnegative millisecond limits')
        self.capacity_ms = tuple(capacity_ms)
        self.device = torch.device(device)
        self.ids = torch.arange(num_envs, device=device)
        self.now = torch.zeros_like(self.ids)
        self.seed = torch.zeros_like(self.ids)
        self.base = torch.zeros((num_envs, 3), device=device)
        self.maximum = torch.zeros_like(self.base)
        self.jitter = torch.zeros_like(self.base)
        # One spare slot protects the packet due on a later capture boundary.
        slots = [(maximum + period - 1) // period + 1
                 for maximum, period in zip(capacity_ms, (20, 20, 100))]
        self.actions = _PacketBuffer(num_envs, device, (12,), slots[0], 20)
        self.sensors = _PacketBuffer(num_envs, device, (45,), slots[1], 20)
        self.maps = _PacketBuffer(num_envs, device, (2, 40, 30), slots[2], 100)
        self.issued = torch.zeros((num_envs, 12), device=device)
        self.proprio = torch.zeros((num_envs, 45), device=device)
        self.heightmap = torch.zeros((num_envs, 3, 40, 30), device=device)
        self.heightmap[:, 2] = 1

    def _packet_delay(self, ids, link):
        # Stateless integer hash. Async resets and neighboring worlds' packet
        # schedules must not change the jitter for a given seed and capture time.
        key = (self.seed[ids] + self.now[ids] * 1009 + 100003 * (link + 1)) % 2147483647
        for _ in range(2):
            key = ((key ^ (key >> 16)) * 73244475) % 2147483647
        unit = (key.to(torch.float64) / 2147483647).to(self.base.dtype)
        delayed = self.base[ids, link] + (2 * unit - 1) * self.jitter[ids, link]
        return torch.minimum(delayed.clamp_min(0), self.maximum[ids, link]).ceil().long()

    def _receive_maps(self, ids):
        self.maps.receive(ids, self.now[ids])
        self.heightmap[ids, :2] = self.maps.current[ids]
        valid = self.maps.current[ids, 1].bool()
        age = ((self.now[ids] - self.maps.last_capture[ids]) / 500.).clamp(0, 1)
        self.heightmap[ids, 2] = torch.where(valid, age[:, None, None], 1.)

    def _capture(self, ids, captured_map, transform):
        if transform is None:
            self.maps.put(ids, self.now[ids], self._packet_delay(ids, 2), captured_map[ids, :2])
            return
        # Gather grids and warped packets in bounded chunks on the training GPU.
        for batch in ids.split(256):
            if batch.numel():
                selected, packet = transform(batch, captured_map[batch, :2])
                self.maps.put(selected, self.now[selected], self._packet_delay(selected, 2), packet)

    def reset(self, ids, raw_proprio, captured_map, base_ms, max_ms, jitter_ms, seeds, transform=None):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        base, maximum, jitter = [torch.as_tensor(v, dtype=self.base.dtype, device=self.device)
                                 .expand(len(ids), 3) for v in (base_ms, max_ms, jitter_ms)]
        if not (torch.isfinite(base).all() and torch.isfinite(maximum).all() and torch.isfinite(jitter).all()
                and (base >= 0).all() and (base <= maximum).all() and (jitter >= 0).all()
                and (maximum <= maximum.new_tensor(self.capacity_ms)).all()):
            raise ValueError('P2 link delay outside packet buffer capacity')
        self.base[ids], self.maximum[ids], self.jitter[ids] = base, maximum, jitter
        self.seed[ids] = torch.as_tensor(seeds, device=self.device, dtype=torch.long)
        self.now[ids] = 0
        self.issued[ids] = 0
        for link in (self.actions, self.sensors, self.maps):
            link.clear(ids)
        self.sensors.current[ids] = raw_proprio[ids]
        self.proprio[ids] = raw_proprio[ids]
        self.proprio[ids, 33:] = 0
        self._capture(ids, captured_map, transform)
        self._receive_maps(ids)

    def issue(self, actions):
        self.issued.copy_(actions)
        self.actions.put(self.ids, self.now, self._packet_delay(self.ids, 0), actions)

    def action_for_substep(self, substep):
        self.actions.receive(self.ids, self.now + substep * self.PHYSICS_MS)
        return self.actions.current

    def advance(self, raw_proprio, captured_map, refreshed, transform=None):
        self.now += self.CONTROL_MS
        self.sensors.put(self.ids, self.now, self._packet_delay(self.ids, 1), raw_proprio)
        self.sensors.receive(self.ids, self.now)
        self.proprio.copy_(self.sensors.current)
        self.proprio[:, 6:9] = raw_proprio[:, 6:9]  # current controller command
        self.proprio[:, 33:] = self.issued           # previous issued policy action
        ids = self.ids[refreshed]
        self._capture(ids, captured_map, transform)
        self._receive_maps(self.ids)
