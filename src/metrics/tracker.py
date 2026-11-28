from typing import Union

import pandas as pd
import torch


class MetricTracker:
    """
    Class to aggregate metrics from many batches.
    """

    def __init__(self, *keys, writer=None):
        """
        Args:
            *keys (list[str]): list (as positional arguments) of metric
                names (may include the names of losses)
            writer (WandBWriter | CometMLWriter | None): experiment tracker.
                Not used in this code version. Can be used to log metrics
                from each batch.
        """
        self.writer = writer
        self._keys = tuple(keys)
        self._totals: dict[str, Union[float, torch.Tensor]] = {}
        self._counts: dict[str, int] = {}
        self._data = pd.DataFrame(index=keys, columns=["total", "counts", "average"])
        self.reset()

    def reset(self):
        """
        Reset all metrics after epoch end.
        """
        self._totals = {k: 0.0 for k in self._keys}
        self._counts = {k: 0 for k in self._keys}
        self._data.iloc[:, :] = 0

    def update(self, key, value, n=1):
        """
        Update metrics accumulator without forcing GPU-CPU sync on tensor inputs.

        Args:
            key (str): metric name.
            value (float | torch.Tensor): metric value on the batch.
            n (int): how many times to count this value.
        """
        val = value.detach() if isinstance(value, torch.Tensor) else float(value)
        prev = self._totals[key]
        self._totals[key] = val * n if self._counts[key] == 0 else prev + val * n
        self._counts[key] += n

    def _materialize_key(self, key: str) -> float:
        count = self._counts[key]
        if count == 0:
            return 0.0
        total = self._totals[key]
        if isinstance(total, torch.Tensor):
            total = float(total.item())
            self._totals[key] = total
        avg = total / count
        self._data.loc[key, "total"] = total
        self._data.loc[key, "counts"] = count
        self._data.loc[key, "average"] = avg
        return avg

    def avg(self, key):
        """
        Return average value for a given metric.

        Args:
            key (str): metric name.
        Returns:
            average_value (float): average value for the metric.
        """
        return self._materialize_key(key)

    def result(self):
        """
        Return average value of each metric.

        Returns:
            average_metrics (dict): dict, containing average metrics
                for each metric name.
        """
        return {key: self._materialize_key(key) for key in self._keys}

    def keys(self):
        """
        Return all metric names defined in the MetricTracker.

        Returns:
            metric_keys (Index): all metric names in the table.
        """
        return self._data.total.keys()
