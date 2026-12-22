# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.


def allocate_weighted_budget(
    total: int, weights: dict[str, int], *, budget_name: str
) -> dict[str, int]:
    """Distribute an integer budget by weight, breaking remainder ties by name."""
    weight_total = sum(weights.values())
    if weight_total <= 0 or any(weight < 0 for weight in weights.values()):
        raise ValueError(
            f"Cannot split {budget_name}: Store groups have no positive "
            "estimated pool capacity. Check pool capacity_pages and layer_schemas."
        )
    capacities = {
        group: total * weight // weight_total for group, weight in weights.items()
    }
    leftover = total - sum(capacities.values())
    order = sorted(weights, key=lambda g: (-(total * weights[g] % weight_total), g))
    for group in order[:leftover]:
        capacities[group] += 1
    return capacities
