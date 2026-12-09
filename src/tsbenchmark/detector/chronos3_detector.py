import pandas as pd
from typing import Optional
from src.tsbenchmark.detector.chronos2_detector import Chronos2Detector
from chronos import Chronos3Pipeline


class Chronos3Detector(Chronos2Detector):
    """
    Chronos-3 detector for anomaly detection.

    Same method as the Chronos-2 detector: expanding-window forecast, the first `context_frac` of the
    data is the initial context, each step forecasts the next `horizon`, then the context grows by that
    window (capped at the latest `max_context`). Observations outside the [lower, upper] quantile band
    are anomalies. Chronos-3 accepts a longer context (32,768 steps) and quantile levels from 0.001
    to 0.999. Model sizes: amazon/chronos-3-{tiny,mini,small,base,large}.
    """

    def __init__(
        self,
        model_name: Optional[str] = "amazon/chronos-3-base",
        quantile_levels: Optional[list] = (0.15, 0.5, 0.85),
        context_frac: Optional[float] = 0.15,
        max_context: Optional[pd.DateOffset] = None,
        horizon: Optional[pd.DateOffset] = pd.DateOffset(years=1),
        device: Optional[str] = None,
    ):
        super().__init__(
            model_name=model_name,
            quantile_levels=quantile_levels,
            context_frac=context_frac,
            max_context=max_context,
            horizon=horizon,
            device=device,
        )

    def init_detector(self):
        self._detector_name = "Chronos-3"
        self._model = Chronos3Pipeline.from_pretrained(self._model_name, device_map=self._device)
