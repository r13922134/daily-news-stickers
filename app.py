"""Daily News Stickers: lightweight HTTP startup; SDXL loads only for refreshes."""
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "2"

from news_service import RefreshService, Store
from web import create_web

service = RefreshService(Store(os.getenv("NEWS_DATA_DIR", str(Path(__file__).parent / "state"))))
application = create_web(service)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(application, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
