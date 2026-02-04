#!/bin/bash

# NILM Real-Time Demo Launcher
# Starts both the FastAPI backend and Next.js frontend

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=============================================="
echo "  NILM Real-Time Demo"
echo "=============================================="
echo ""

# Check if dependencies are installed
check_deps() {
    echo "Checking dependencies..."

    # Check Python
    if ! command -v python3 &> /dev/null; then
        echo "Error: Python 3 not found"
        exit 1
    fi

    # Check Node
    if ! command -v node &> /dev/null; then
        echo "Error: Node.js not found"
        exit 1
    fi

    # Check npm
    if ! command -v npm &> /dev/null; then
        echo "Error: npm not found"
        exit 1
    fi

    echo "All dependencies found!"
}

# Install Python dependencies
install_python_deps() {
    echo ""
    echo "Installing Python dependencies..."
    pip install -q fastapi uvicorn websockets pydantic numpy
}

# Install Node dependencies
install_node_deps() {
    echo ""
    echo "Installing Node.js dependencies..."
    cd "$PROJECT_DIR/frontend"
    if [ ! -d "node_modules" ]; then
        npm install
    fi
    cd "$PROJECT_DIR"
}

# Start the backend
start_backend() {
    echo ""
    echo "Starting FastAPI backend on http://localhost:8000..."
    cd "$PROJECT_DIR"
    python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload &
    BACKEND_PID=$!
    echo "Backend PID: $BACKEND_PID"
}

# Start the frontend
start_frontend() {
    echo ""
    echo "Starting Next.js frontend on http://localhost:3000..."
    cd "$PROJECT_DIR/frontend"
    npm run dev &
    FRONTEND_PID=$!
    echo "Frontend PID: $FRONTEND_PID"
}

# Cleanup on exit
cleanup() {
    echo ""
    echo "Shutting down..."
    kill $BACKEND_PID 2>/dev/null || true
    kill $FRONTEND_PID 2>/dev/null || true
    exit 0
}

trap cleanup SIGINT SIGTERM

# Main
main() {
    check_deps
    install_python_deps
    install_node_deps

    echo ""
    echo "=============================================="
    echo "  Starting Services"
    echo "=============================================="

    start_backend
    sleep 2
    start_frontend

    echo ""
    echo "=============================================="
    echo "  Demo Running!"
    echo "=============================================="
    echo ""
    echo "  Backend:  http://localhost:8000"
    echo "  Frontend: http://localhost:3000"
    echo "  API Docs: http://localhost:8000/docs"
    echo ""
    echo "  Press Ctrl+C to stop"
    echo ""

    # Wait for processes
    wait
}

main "$@"
