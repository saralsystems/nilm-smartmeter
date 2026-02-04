"""
FastAPI backend for real-time NILM simulation and disaggregation.

Provides:
- WebSocket streaming for live power data
- Appliance control (turn on/off individual appliances)
- Real-time disaggregation updates
- Time acceleration for faster simulation

Speed options:
- 1x: Real-time (1 second = 1 second)
- 900x: 15 minutes per second (for quick 15-min interval viewing)
- 3600x: 1 hour per second (for rapid daily simulation)
"""

import asyncio
import json
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import our modules - add parent directory to path for local imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from appliance_sig_gen.simulator.engine import TYPICAL_POWER, APPLIANCE_CATEGORY
from appliance_sig_gen.disaggregation import (
    create_default_fhmm,
    Disaggregator,
    DisaggregationPipeline,
    PipelineConfig,
)

app = FastAPI(title="NILM Real-Time Simulator")

# CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Data Models
# ============================================================================

class SimulationState(str, Enum):
    STOPPED = "stopped"
    RUNNING = "running"
    PAUSED = "paused"


class ApplianceInfo(BaseModel):
    name: str
    category: str
    typical_power_w: float
    reactive_power_var: float
    standby_w: float
    is_on: bool = False
    current_power_w: float = 0.0


class SimulationConfig(BaseModel):
    speed_multiplier: float = 1.0  # 1x, 900x (15min/sec), or 3600x (1hr/sec)
    interval_ms: int = 100  # Update interval in milliseconds
    resolution_min: int = 1  # 1-minute internal resolution


class PowerDataPoint(BaseModel):
    timestamp: float  # Simulated time in minutes
    real_timestamp: float  # Actual wall clock time
    aggregate_power_w: float
    aggregate_reactive_var: float
    cumulative_energy_wh: float  # Cumulative energy in Wh
    appliance_power: dict[str, float]
    category_power: dict[str, float]
    detected_appliances: dict[str, dict]  # name -> {power, confidence, state}


# ============================================================================
# Simulation Engine
# ============================================================================

class RealTimeSimulator:
    """
    Real-time household power simulator with manual appliance control.
    """

    def __init__(self):
        self.state = SimulationState.STOPPED
        self.config = SimulationConfig()

        # Simulated time (in minutes from start)
        self.sim_time_min = 0.0
        self.last_step_time = 0.0

        # Cumulative energy tracking
        self.cumulative_energy_wh = 0.0

        # Appliance states
        self.appliances: dict[str, ApplianceInfo] = {}
        self._init_appliances()

        # Power history for disaggregation (rolling window)
        self.power_history: list[float] = []
        self.max_history_len = 96  # 24 hours at 15-min resolution

        # Disaggregator
        self.disaggregator: Optional[Disaggregator] = None
        self._init_disaggregator()

        # Random generator for power variation
        self.rng = np.random.default_rng(42)

        # Noise parameters
        self.meter_noise_std = 5.0  # W

    def _init_appliances(self):
        """Initialize available appliances from TYPICAL_POWER."""
        # Select a subset of interesting appliances for the demo
        demo_appliances = [
            "inverter_ac",
            "refrigerator",
            "storage_geyser_15l",
            "led_tv",
            "washing_machine",
            "ceiling_fan",
            "led_bulb",
            "microwave",
            "water_pump",
            "iron",
            "laptop_charger",
            "phone_charger",
            "mixer_grinder",
            "induction_cooktop_high",
        ]

        for name in demo_appliances:
            if name in TYPICAL_POWER:
                power_tuple = TYPICAL_POWER[name]
                real_power = power_tuple[0]
                reactive_power = power_tuple[1] if len(power_tuple) > 1 else 0.0
                standby = power_tuple[2] if len(power_tuple) > 2 else 0.0

                category = APPLIANCE_CATEGORY.get(name, "other")

                self.appliances[name] = ApplianceInfo(
                    name=name,
                    category=category,
                    typical_power_w=real_power,
                    reactive_power_var=reactive_power,
                    standby_w=standby,
                    is_on=False,
                    current_power_w=standby,
                )

    def _init_disaggregator(self):
        """Initialize the disaggregator with default model."""
        try:
            model = create_default_fhmm()
            self.disaggregator = Disaggregator(model)
        except Exception as e:
            print(f"Warning: Could not initialize disaggregator: {e}")
            self.disaggregator = None

    def start(self):
        """Start the simulation."""
        self.state = SimulationState.RUNNING
        self.last_step_time = time.time()
        self.sim_time_min = 0.0
        self.cumulative_energy_wh = 0.0
        self.power_history = []

    def pause(self):
        """Pause the simulation."""
        if self.state == SimulationState.RUNNING:
            self.state = SimulationState.PAUSED

    def resume(self):
        """Resume the simulation."""
        if self.state == SimulationState.PAUSED:
            self.state = SimulationState.RUNNING
            self.last_step_time = time.time()  # Reset to avoid time jump

    def reset(self):
        """Reset the simulation."""
        self.state = SimulationState.STOPPED
        self.sim_time_min = 0.0
        self.cumulative_energy_wh = 0.0
        self.power_history = []

        # Turn off all appliances
        for app in self.appliances.values():
            app.is_on = False
            app.current_power_w = app.standby_w

    def set_speed(self, multiplier: float):
        """Set simulation speed multiplier."""
        # Only allow specific speed values
        allowed_speeds = [1.0, 900.0, 3600.0]
        if multiplier in allowed_speeds:
            self.config.speed_multiplier = multiplier
        else:
            # Find closest allowed speed
            self.config.speed_multiplier = min(allowed_speeds, key=lambda x: abs(x - multiplier))

    def toggle_appliance(self, name: str) -> bool:
        """Toggle an appliance on/off."""
        if name in self.appliances:
            app = self.appliances[name]
            app.is_on = not app.is_on
            return app.is_on
        return False

    def set_appliance(self, name: str, is_on: bool):
        """Set appliance state."""
        if name in self.appliances:
            self.appliances[name].is_on = is_on

    def get_current_power(self) -> PowerDataPoint:
        """Calculate current aggregate power and per-appliance breakdown."""
        aggregate_power = 0.0
        aggregate_reactive = 0.0
        appliance_power = {}
        category_power = {}

        for name, app in self.appliances.items():
            if app.is_on:
                # Add realistic variation (±5%)
                variation = self.rng.normal(1.0, 0.03)
                power = app.typical_power_w * variation
                reactive = app.reactive_power_var * variation
            else:
                power = app.standby_w
                reactive = 0.0

            app.current_power_w = power
            appliance_power[name] = power
            aggregate_power += power
            aggregate_reactive += reactive

            # Aggregate by category
            cat = app.category
            category_power[cat] = category_power.get(cat, 0.0) + power

        # Add meter noise
        aggregate_power += self.rng.normal(0, self.meter_noise_std)
        aggregate_power = max(0, aggregate_power)

        # Run disaggregation on recent history
        detected = self._run_disaggregation(aggregate_power)

        return PowerDataPoint(
            timestamp=self.sim_time_min,
            real_timestamp=time.time(),
            aggregate_power_w=aggregate_power,
            aggregate_reactive_var=aggregate_reactive,
            cumulative_energy_wh=self.cumulative_energy_wh,
            appliance_power=appliance_power,
            category_power=category_power,
            detected_appliances=detected,
        )

    def _run_disaggregation(self, current_power: float) -> dict[str, dict]:
        """Run disaggregation on accumulated power history."""
        # Add to history
        self.power_history.append(current_power)
        if len(self.power_history) > self.max_history_len:
            self.power_history.pop(0)

        if self.disaggregator is None or len(self.power_history) < 4:
            return {}

        try:
            # Run disaggregation on recent window
            power_array = np.array(self.power_history)
            result = self.disaggregator.disaggregate(
                aggregate_power_w=power_array,
                resolution_min=15,  # Pretend each sample is 15-min for the model
            )

            # Extract latest estimates
            detected = {}
            for name, est in result.appliance_estimates.items():
                if len(est.power_w) > 0:
                    detected[name] = {
                        "power_w": float(est.power_w[-1]),
                        "confidence": float(est.confidence),
                        "state": int(est.state_sequence[-1]) if len(est.state_sequence) > 0 else 0,
                        "on_fraction": float(est.on_fraction),
                    }

            return detected

        except Exception as e:
            print(f"Disaggregation error: {e}")
            return {}

    def step(self) -> float:
        """
        Advance simulation based on wall clock time elapsed.
        Returns the simulated time delta in minutes.
        """
        if self.state != SimulationState.RUNNING:
            return 0.0

        now = time.time()
        wall_dt = now - self.last_step_time
        self.last_step_time = now

        # Convert wall time to simulated time
        # speed_multiplier: how many simulated seconds per real second
        sim_dt_seconds = wall_dt * self.config.speed_multiplier
        sim_dt_minutes = sim_dt_seconds / 60.0

        self.sim_time_min += sim_dt_minutes

        # Update cumulative energy (power * time)
        # Get current aggregate power
        aggregate_power = sum(
            app.current_power_w for app in self.appliances.values()
        )
        # Energy = Power (W) * Time (hours) = Wh
        energy_delta_wh = aggregate_power * (sim_dt_minutes / 60.0)
        self.cumulative_energy_wh += energy_delta_wh

        return sim_dt_minutes


# Global simulator instance
simulator = RealTimeSimulator()


# ============================================================================
# REST Endpoints
# ============================================================================

@app.get("/")
async def root():
    return {"message": "NILM Real-Time Simulator API", "status": "running"}


@app.get("/appliances")
async def get_appliances():
    """Get list of available appliances."""
    return {
        name: {
            "name": app.name,
            "category": app.category,
            "typical_power_w": app.typical_power_w,
            "is_on": app.is_on,
            "current_power_w": app.current_power_w,
        }
        for name, app in simulator.appliances.items()
    }


@app.post("/appliances/{name}/toggle")
async def toggle_appliance(name: str):
    """Toggle an appliance on/off."""
    is_on = simulator.toggle_appliance(name)
    if name in simulator.appliances:
        return {"name": name, "is_on": is_on}
    return {"error": "Appliance not found"}


@app.post("/appliances/{name}/set")
async def set_appliance(name: str, is_on: bool):
    """Set appliance state."""
    simulator.set_appliance(name, is_on)
    if name in simulator.appliances:
        return {"name": name, "is_on": simulator.appliances[name].is_on}
    return {"error": "Appliance not found"}


@app.post("/simulation/start")
async def start_simulation():
    """Start the simulation."""
    simulator.start()
    return {"state": simulator.state.value}


@app.post("/simulation/pause")
async def pause_simulation():
    """Pause the simulation."""
    simulator.pause()
    return {"state": simulator.state.value}


@app.post("/simulation/resume")
async def resume_simulation():
    """Resume the simulation."""
    simulator.resume()
    return {"state": simulator.state.value}


@app.post("/simulation/reset")
async def reset_simulation():
    """Reset the simulation."""
    simulator.reset()
    return {"state": simulator.state.value}


@app.post("/simulation/speed")
async def set_speed(multiplier: float):
    """Set simulation speed multiplier."""
    simulator.set_speed(multiplier)
    return {"speed_multiplier": simulator.config.speed_multiplier}


@app.get("/simulation/state")
async def get_simulation_state():
    """Get current simulation state."""
    return {
        "state": simulator.state.value,
        "sim_time_min": simulator.sim_time_min,
        "speed_multiplier": simulator.config.speed_multiplier,
        "cumulative_energy_wh": simulator.cumulative_energy_wh,
    }


# ============================================================================
# WebSocket for Real-Time Streaming
# ============================================================================

@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    WebSocket endpoint for streaming real-time power data.

    Sends JSON messages with current power readings and disaggregation results.
    """
    await websocket.accept()

    try:
        while True:
            # Check for incoming messages (control commands)
            try:
                data = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=0.05  # 50ms timeout for responsiveness
                )
                # Handle control messages
                msg = json.loads(data)
                await handle_ws_command(msg)
            except asyncio.TimeoutError:
                pass
            except json.JSONDecodeError:
                pass

            # Step simulation (advances time based on wall clock)
            simulator.step()

            # Get current power data
            power_data = simulator.get_current_power()

            # Send update
            await websocket.send_json({
                "type": "power_update",
                "data": power_data.model_dump(),
                "state": simulator.state.value,
                "speed": simulator.config.speed_multiplier,
                "sim_time_min": simulator.sim_time_min,
            })

            # Control update rate (100ms = 10 updates per second)
            await asyncio.sleep(simulator.config.interval_ms / 1000.0)

    except WebSocketDisconnect:
        print("WebSocket client disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")


async def handle_ws_command(msg: dict):
    """Handle WebSocket control commands."""
    cmd = msg.get("command")

    if cmd == "start":
        simulator.start()
    elif cmd == "pause":
        simulator.pause()
    elif cmd == "resume":
        simulator.resume()
    elif cmd == "reset":
        simulator.reset()
    elif cmd == "set_speed":
        simulator.set_speed(msg.get("value", 1.0))
    elif cmd == "toggle_appliance":
        simulator.toggle_appliance(msg.get("name", ""))
    elif cmd == "set_appliance":
        simulator.set_appliance(msg.get("name", ""), msg.get("is_on", False))


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
