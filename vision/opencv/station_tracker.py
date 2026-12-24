"""Image-space extended Kalman filter for the front-plate marker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Point = tuple[float, float]


@dataclass(frozen=True)
class MarkerEstimate:
    center: Point
    tips: tuple[Point, ...]
    state: str


class MarkerTracker:
    """Track center and log-scale with constant velocity in source pixels."""

    _gate = 16.27   # Squared Mahalanobis distance, three measurement dimensions.
    _max_coast = .10

    def __init__(self, fps: float) -> None:
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("tracker needs a positive frame rate")
        self.dt = 1 / fps
        self.elapsed = 0.0
        self.state = None
        self.cov = None
        self.shape = None
        self.pending = None

    def _initialize(self, measurement: np.ndarray, shape: np.ndarray) -> MarkerEstimate:
        center_x, center_y, span = measurement
        self.state = np.array([center_x, center_y, np.log(span), 0., 0., 0.])
        self.cov = np.diag([16., 16., .0144, 230. ** 2, 230. ** 2, 1.8 ** 2])
        self.shape = shape
        self.elapsed = 0.
        self.pending = None
        return self._estimate("measured")

    def _estimate(self, status: str) -> MarkerEstimate:
        center = self.state[:2]
        tips = center + self.shape * np.exp(self.state[2])
        return MarkerEstimate(tuple(center), tuple(map(tuple, tips)), status)

    def _predict(self) -> None:
        transition = np.eye(6)
        transition[:3, 3:] = np.eye(3) * self.dt
        motion = np.vstack((np.eye(3) * (.5 * self.dt ** 2), np.eye(3) * self.dt))
        span = np.exp(self.state[2])
        accel = max(1700., 35. * span)
        noise = motion @ np.diag([accel ** 2, accel ** 2, 9. ** 2]) @ motion.T
        self.state = transition @ self.state
        self.cov = transition @ self.cov @ transition.T + noise

    def update(
        self, center: Point | None, tips: tuple[Point, ...], *, source: str | None = None,
    ) -> MarkerEstimate | None:
        measurement = None
        if center is not None and len(tips) == 3:
            offsets = np.asarray(tips, dtype=float) - center
            span = np.sqrt(np.mean(np.sum(offsets ** 2, axis=1)))
            if np.isfinite(span) and span > 1:
                measurement = np.array((*center, span))
                shape = offsets / span

        if self.state is None:
            return None if measurement is None else self._initialize(measurement, shape)

        self._predict()
        if measurement is not None:
            # h(x) = (x, y, exp(log_span)); the EKF Jacobian depends on span.
            predicted_span = np.exp(self.state[2])
            observation = np.array((*self.state[:2], predicted_span))
            jacobian = np.zeros((3, 6))
            jacobian[:, :3] = np.diag([1., 1., predicted_span])
            trust = {"rib_edges": .85, "face_holes": .9, "face_texture": .95, "face_edges": 1., "face_projection": 1.35}
            noise_multiplier = trust.get(source, 1.35)
            sd_pos = noise_multiplier * max(3., .125 * span)
            sd_span = noise_multiplier * max(3., .09 * span)
            noise = np.diag([sd_pos ** 2, sd_pos ** 2, sd_span ** 2])
            innovation = measurement - observation
            cov_innovation = jacobian @ self.cov @ jacobian.T + noise
            distance = innovation @ np.linalg.solve(cov_innovation, innovation)
            if distance <= self._gate:
                gain = np.linalg.solve(cov_innovation, jacobian @ self.cov).T
                self.state += gain @ innovation
                remainder = np.eye(6) - gain @ jacobian
                self.cov = remainder @ self.cov @ remainder.T + gain @ noise @ gain.T
                self.elapsed = 0.
                self.pending = None
                self.shape = .45 * self.shape + .55 * shape
                return self._estimate("measured")

            if self.pending is not None:
                position_gap = np.linalg.norm(measurement[:2] - self.pending[:2])
                scale_gap = abs(np.log(measurement[2] / self.pending[2]))
                if position_gap <= max(20., .85 * span) and scale_gap <= .30:
                    return self._initialize(measurement, shape)
            self.pending = measurement
        else:
            self.pending = None

        self.elapsed += self.dt
        if self.elapsed <= self._max_coast + 1e-9:
            return self._estimate("predicted")
        self.state = None
        self.pending = None
        return None
