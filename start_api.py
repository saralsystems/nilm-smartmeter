#!/usr/bin/env python3
"""
Start the NILM API server without Docker.

Usage:
    python start_api.py

Or with uvicorn directly:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import sys
import os

# Ensure the project root is in the path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

if __name__ == "__main__":
    import uvicorn

    print("=" * 50)
    print("NILM Real-Time Simulator API")
    print("=" * 50)
    print()
    print("Starting server...")
    print("  API:  http://localhost:8000")
    print("  Docs: http://localhost:8000/docs")
    print()
    print("Press Ctrl+C to stop")
    print()

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
