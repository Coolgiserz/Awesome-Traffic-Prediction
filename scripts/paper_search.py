#!/usr/bin/env python3
"""Traffic-specific defaults for the portable discovery CLI."""
if __package__:
    from .paperkit.discovery import main
    from .paperkit.search import load_config
else:
    from paperkit.discovery import main
    from paperkit.search import load_config


if __name__ == "__main__":
    raise SystemExit(main(defaults={
        "must_keywords": "traffic,transport,road,mobility,flow",
        "pred_keywords": "forecast,prediction,predicting",
        "exclude_keywords": "air quality,dengue,maritime,shipping,anomaly,accident,risk,aqi,"
                            "airspace,air traffic,aviation,flight,uav,drone,vessel,power load,ev load,microgrid",
    }))
