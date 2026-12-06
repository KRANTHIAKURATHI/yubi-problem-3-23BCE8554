"""Rolling order-flow toxicity estimates from imbalance, VPIN, and markouts."""

from collections import deque
import math


class ToxicityEstimator:
    """Maintain bounded rolling flow and volume-bucket toxicity statistics."""

    def __init__(self, window: int = 32, bucket_volume: float = 20.0) -> None:
        if window <= 0 or bucket_volume <= 0:
            raise ValueError("window and bucket_volume must be positive")
        self._flows: deque[tuple[float, float]] = deque(maxlen=window)
        self._returns: deque[tuple[float, float]] = deque(maxlen=window)
        self._buckets: deque[tuple[float, float]] = deque(maxlen=window)
        self._bucket_volume = bucket_volume
        self._current_volume = 0.0
        self._current_signed = 0.0
        self._last_mid: float | None = None
        self._obi = 0.0

    def update(
        self,
        signed_volume: float,
        volume: float,
        mid_price: float,
        bid_depth: float = 0.0,
        ask_depth: float = 0.0,
    ) -> float:
        if not all(math.isfinite(value) for value in (signed_volume, volume, mid_price, bid_depth, ask_depth)):
            raise ValueError("toxicity inputs must be finite")
        if volume < 0 or mid_price <= 0 or bid_depth < 0 or ask_depth < 0 or abs(signed_volume) > volume + 1e-12:
            raise ValueError("invalid volume or price")

        if self._last_mid is not None:
            move = math.log(mid_price / self._last_mid)
            self._returns.append((move, signed_volume))
        self._last_mid = mid_price
        depth_total = bid_depth + ask_depth
        self._obi = (bid_depth - ask_depth) / depth_total if depth_total else 0.0
        self._flows.append((signed_volume, volume))
        remaining = volume
        signed_per_unit = signed_volume / volume if volume else 0.0
        while remaining > 0:
            amount = min(remaining, self._bucket_volume - self._current_volume)
            self._current_volume += amount
            self._current_signed += amount * signed_per_unit
            remaining -= amount
            if self._current_volume >= self._bucket_volume - 1e-12:
                self._buckets.append((self._current_signed, self._current_volume))
                self._current_volume = 0.0
                self._current_signed = 0.0
        return self.toxicity

    @property
    def imbalance(self) -> float:
        total = sum(volume for _, volume in self._flows)
        return max(-1.0, min(1.0, sum(signed for signed, _ in self._flows) / total)) if total else 0.0

    @property
    def vpin(self) -> float:
        total = sum(volume for _, volume in self._buckets)
        return min(1.0, sum(abs(signed) for signed, _ in self._buckets) / total) if total else 0.0

    @property
    def markout_pressure(self) -> float:
        denominator = sum(abs(move) for move, _ in self._returns)
        if denominator <= 1e-15:
            return 0.0
        signed_drift = sum(math.copysign(1.0, signed) * move for move, signed in self._returns if signed)
        return max(-1.0, min(1.0, signed_drift / denominator))

    @property
    def pressure(self) -> float:
        return max(-1.0, min(1.0, 0.55 * self.imbalance + 0.3 * self.markout_pressure + 0.15 * self.obi))

    @property
    def obi(self) -> float:
        return max(-1.0, min(1.0, self._obi))

    @property
    def toxicity(self) -> float:
        return max(
            0.0,
            min(1.0, 0.4 * self.vpin + 0.2 * abs(self.imbalance) + 0.2 * max(0.0, self.markout_pressure) + 0.2 * abs(self.obi)),
        )
