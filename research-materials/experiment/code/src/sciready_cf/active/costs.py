"""Public, immutable models for evidence-dependent certificate cost."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CertificateCost:
    """Development-calibrated base plus cost of replaying acquired actions."""
    base: float = 0.0
    actions: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if not math.isfinite(self.base) or self.base < 0:
            raise ValueError('invalid_certificate_cost')
        if len({a for a, _ in self.actions}) != len(self.actions):
            raise ValueError('duplicate_certificate_action')
        if any(not isinstance(a, str) or not math.isfinite(c) or c < 0 for a, c in self.actions):
            raise ValueError('invalid_certificate_cost')

    @classmethod
    def from_dict(cls, value):
        return cls(float(value['base']), tuple(sorted((a, float(c)) for a, c in value['actions'].items())))

    def to_dict(self):
        return {'base': self.base, 'actions': dict(self.actions)}

    def estimate(self, done):
        known = {a for a, _ in self.actions}
        if not set(done) <= known:
            raise ValueError('uncalibrated_certificate_action')
        return self.base + sum(cost for action, cost in self.actions if action in done)


def validate_certificate_cost(value):
    if isinstance(value, CertificateCost):
        return
    if not math.isfinite(value) or value < 0:
        raise ValueError('invalid_terminal_cost')


def certificate_value(value, done):
    return value.estimate(done) if isinstance(value, CertificateCost) else value
