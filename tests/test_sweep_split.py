"""Sharing the remaining sweep work between GPUs and kernels. CPU only."""
from steer.sweep import assign_groups


def test_every_group_once_and_balanced():
    cost = {("p%02d" % i, s): c for i, (s, c) in enumerate([(0, 96)] * 6 + [(1, 60)] * 4 + [(0, 20), (1, 31)])}
    shards = assign_groups(cost, 4)
    flat = [g for sh in shards for g in sh]
    assert sorted(flat) == sorted(cost) and len(flat) == len(set(flat))
    loads = [sum(cost[g] for g in sh) for sh in shards]
    assert max(loads) - min(loads) <= max(cost.values())


def test_same_split_every_time():
    cost = {("p1", 0): 5, ("p2", 0): 5, ("p3", 1): 9}
    assert assign_groups(cost, 2) == assign_groups(dict(reversed(list(cost.items()))), 2)
