"""Deterministic slot-residency bookkeeping for real physical offload."""
from __future__ import annotations

from typing import Iterable, NamedTuple


class SlotAssignment(NamedTuple):
    expert: int
    slot: int
    evicted: int


class LayerSlotState:
    """Per-layer LRU mapping from model expert ids to a fixed slot pool."""

    def __init__(self, num_experts: int, capacity: int):
        self.E = int(num_experts)
        self.X = int(min(capacity, self.E))
        if self.E <= 0:
            raise ValueError("num_experts must be positive")
        if self.X <= 0:
            raise ValueError("capacity must be positive")
        self.expert_to_slot = [-1] * self.E
        self.slot_to_expert = [-1] * self.X
        self.free = list(range(self.X))
        self.clock = 0
        self.last_used = [0] * self.X

    def resident(self) -> set[int]:
        return {
            expert
            for expert, slot in enumerate(self.expert_to_slot)
            if slot >= 0
        }

    def ensure(self, need: Iterable[int]) -> list[SlotAssignment]:
        """Commit one wave and return the missing-expert transfer plan."""
        need = [int(expert) for expert in need]
        need_set = set(need)
        if len(need_set) != len(need):
            raise ValueError("need must contain unique expert ids")
        if len(need) > self.X:
            raise ValueError(
                f"need-set has {len(need)} experts but capacity is {self.X}"
            )
        if any(expert < 0 or expert >= self.E for expert in need):
            raise ValueError("need contains an out-of-range expert id")

        missing = [
            expert
            for expert in need
            if self.expert_to_slot[expert] < 0
        ]
        self.clock += 1
        assignments: list[SlotAssignment] = []
        for expert in missing:
            if self.free:
                slot = self.free.pop()
            else:
                slot = self._evict_lru(need_set)
            evicted = self.slot_to_expert[slot]
            if evicted >= 0:
                self.expert_to_slot[evicted] = -1
            self.slot_to_expert[slot] = expert
            self.expert_to_slot[expert] = slot
            assignments.append(SlotAssignment(expert, slot, evicted))

        for expert in need:
            self.last_used[self.expert_to_slot[expert]] = self.clock
        return assignments

    def _evict_lru(self, protect: set[int]) -> int:
        best_slot = -1
        best_time = None
        for slot in range(self.X):
            expert = self.slot_to_expert[slot]
            if expert >= 0 and expert in protect:
                continue
            last_used = self.last_used[slot]
            if best_time is None or last_used < best_time:
                best_slot = slot
                best_time = last_used
        if best_slot < 0:
            raise RuntimeError(
                "no evictable slot; the need-set may exceed capacity"
            )
        return best_slot


def iter_waves(per_token: list[set[int]], capacity: int):
    """Yield start, end, and the sorted expert union for each token wave."""
    capacity = int(capacity)
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    start = 0
    while start < len(per_token):
        wave_union: set[int] = set()
        end = start
        while end < len(per_token):
            candidate = wave_union | per_token[end]
            if len(candidate) > capacity and end > start:
                break
            if len(candidate) > capacity:
                raise RuntimeError(
                    f"single token needs {len(per_token[end])} experts "
                    f"> capacity={capacity}"
                )
            wave_union = candidate
            end += 1
        yield start, end, sorted(wave_union)
        start = end
