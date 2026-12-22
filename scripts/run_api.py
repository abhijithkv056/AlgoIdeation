"""CLI to start the FastAPI backtest backend server."""

from __future__ import annotations

import uvicorn


def main() -> None:
    uvicorn.run("api.server:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
