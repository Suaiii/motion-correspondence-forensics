"""Score-blind deterministic integral assignment to the original real slots."""

from collections import deque
from hashlib import sha256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def change_identity(exposure, counts, seed, source):
    require(set(exposure) == set(counts) and source in ('H', 'W'), 'Identity domain')
    require(all(type(row) is int and row >= 0 and type(visits) is int and visits in (48, 49)
                and type(counts[row]) is int and 0 <= counts[row] <= visits
                for row, visits in exposure.items()), 'Exposure strata')
    receivers = {}
    for visits in (48, 49):
        donors = sorted(row for row in exposure if exposure[row] == visits)
        tag = f'b11-v1|{seed}|{source}|{visits}|'
        order = sorted(donors, key=lambda row: (sha256((tag + str(row)).encode()).digest(), row))
        receivers.update(zip(donors, order))
    return receivers, {recipient: counts[donor] for donor, recipient in receivers.items()}


class Network:
    """Dinic with integer capacities, insertion-ordered adjacency and iterative DFS."""

    def __init__(self, size):
        self.edges = [[] for _ in range(size)]
        self.destination = []
        self.capacity = []

    def connect(self, start, end, capacity):
        edge = len(self.capacity)
        self.edges[start].append(edge)
        self.edges[end].append(edge + 1)
        self.destination.extend((end, start))
        self.capacity.extend((capacity, 0))
        return edge

    def levels(self, start):
        level = [-1] * len(self.edges)
        level[start] = 0
        pending = deque([start])
        while pending:
            node = pending.popleft()
            for edge in self.edges[node]:
                end = self.destination[edge]
                if self.capacity[edge] and level[end] == -1:
                    level[end] = level[node] + 1
                    pending.append(end)
        return level

    def solve(self, start, sink):
        total = 0
        while True:
            level = self.levels(start)
            if level[sink] == -1:
                return total, {node for node, depth in enumerate(level) if depth >= 0}
            cursor = [0] * len(self.edges)
            node, path = start, []
            while True:
                if node == sink:
                    amount = min(self.capacity[edge] for edge in path)
                    total += amount
                    for edge in path:
                        self.capacity[edge] -= amount
                        self.capacity[edge ^ 1] += amount
                    node, path = start, []
                adjacent = self.edges[node]
                while cursor[node] < len(adjacent):
                    edge = adjacent[cursor[node]]
                    end = self.destination[edge]
                    if self.capacity[edge] and level[end] == level[node] + 1:
                        path.append(edge)
                        node = end
                        break
                    cursor[node] += 1
                else:
                    if not path:
                        break
                    node = self.destination[path.pop() ^ 1]
                    cursor[node] += 1


def assign(batches, target):
    """Batches use global IDs; rows outside target are fake. Slots are zero-based."""
    require(len(batches) > 0 and sum(target.values()) == 2 * len(batches), 'Demand budget')
    require(all(type(row) is int and type(value) is int and row >= 0 and value >= 0
                for row, value in target.items()), 'Invalid demand')
    rows = {row: offset for offset, row in enumerate(sorted(target), 1)}
    slots = [(step, position, row) for step, batch in enumerate(batches, 1)
             for position, row in enumerate(batch) if row in rows]
    first_slot = len(rows) + 1
    first_step = first_slot + len(slots)
    sink = first_step + len(batches)
    graph = Network(sink + 1)
    for row, node in rows.items():
        graph.connect(0, node, target[row])
    arcs = []
    for node, (step, position, row) in enumerate(slots, first_slot):
        arcs.append(graph.connect(rows[row], node, 1))
        graph.connect(node, first_step + step - 1, 1)
    for node in range(first_step, sink):
        graph.connect(node, sink, 2)
    total, reachable = graph.solve(0, sink)
    table = [[] for _ in batches]
    for (step, position, row), arc in zip(slots, arcs):
        if graph.capacity[arc] == 0:
            table[step - 1].append(position)
    cut = None
    if total < 2 * len(batches):
        cut = dict(rows=[row for row, node in rows.items() if node in reachable],
                   slots=[[step, position] for node, (step, position, row)
                          in enumerate(slots, first_slot) if node in reachable],
                   steps=[step for step in range(1, len(batches) + 1) if first_step + step - 1 in reachable])
    return dict(flow=total, deficit=2 * len(batches) - total, slots=table, cut=cut)
