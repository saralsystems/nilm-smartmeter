# NILM Smart Meter - India Appliance Disaggregation

A physics-based synthetic data generation and NILM (Non-Intrusive Load Monitoring) disaggregation system for Indian smart meters. India is deploying 250 million smart meters under the RDSS scheme reporting 15-minute interval energy data. This project converts those aggregate readings into appliance-level consumption insights.

## Features

- **40 Indian Appliance Models** - Physics-based signatures for inverter AC, geysers, desert coolers, induction cooktops, submersible pumps, and more
- **8 Household Archetypes** - From low-income to high-income metro households
- **FHMM Disaggregation** - Factorial Hidden Markov Model trained on synthetic data
- **Real-Time Dashboard** - Interactive Next.js frontend with live appliance control
- **FastAPI Backend** - WebSocket streaming for real-time simulation

## Quick Start

### Backend (API)

```bash
# Install dependencies
pip install fastapi uvicorn websockets pydantic numpy

# Start the API server
python start_api.py

# Or with uvicorn directly
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

API will be available at http://localhost:8000

### Frontend (Dashboard)

```bash
cd frontend
npm install
npm run dev
```

Dashboard will be available at http://localhost:3000

## Project Structure

```
nilm-smartmeter/
├── appliance_sig_gen/           # Main Python package
│   ├── models/                  # Physics-based appliance models
│   ├── simulator/               # Household simulation engine
│   └── disaggregation/          # FHMM disaggregation engine
├── api/                         # FastAPI backend
│   └── main.py                  # Real-time simulation API
├── frontend/                    # Next.js dashboard
│   ├── app/                     # App router pages
│   ├── components/              # React components
│   └── hooks/                   # Custom hooks
├── demo.py                      # Base appliance demo
├── demo_india.py                # India-specific appliances demo
└── demo_disaggregation.py       # Disaggregation pipeline demo
```

## Appliance Catalog (40 Entries)

### India-Specific Appliances
- Inverter AC (1200W) - Variable speed compressor
- Storage Geyser (2000W) - Thermostat cycling
- Desert Cooler (210W) - Blower + cycling pump
- Induction Cooktop (500-1500W) - Duty-cycling control
- Submersible Pump (400-800W) - High inrush current
- Triac Fan Regulator - Phase-angle speed control

### Generic Models

| Model | Class | Examples |
|-------|-------|----------|
| Resistive | `ResistiveLoad` | Kettle, iron, toaster, heater |
| Induction Motor | `InductionMotor` | Fan, pump, old AC, mixer |
| SMPS | `SwitchedModePSU` | Laptop charger, TV, LED bulb |
| Thermostat Cycling | `ThermostatCycling` | Fridge, water heater |
| Multi-State | `MultiStateAppliance` | Washing machine, dishwasher |
| Inverter-Driven | `InverterDriven` | Inverter AC, VFD fridge |

## Simulation Speeds

- **1x** - Real-time simulation
- **900x** - 15 minutes per second
- **3600x** - 1 hour per second

## API Endpoints

- `GET /appliances` - List available appliances
- `POST /appliances/{name}/toggle` - Toggle appliance on/off
- `POST /simulation/start` - Start simulation
- `POST /simulation/pause` - Pause simulation
- `POST /simulation/reset` - Reset simulation
- `POST /simulation/speed?multiplier=900` - Set simulation speed
- `WS /ws/stream` - WebSocket for real-time data streaming

## Usage Examples

### Signature Generation

```python
from appliance_sig_gen import SignatureGenerator

gen = SignatureGenerator(grid_voltage=230.0, grid_freq=50.0, sample_rate=4000.0, seed=42)

# Single signature
sig = gen.generate_one("triac_fan_speed1", duration=5.0)
print(sig.real_power.mean(), sig.harmonics)

# Monte Carlo: 100 varied borewell pumps
batch = gen.generate_batch("submersible_pump_1hp", n=100, duration=20.0)

# Full labeled dataset
dataset = gen.generate_dataset(n_per_type=50, duration=10.0)
gen.export_dataset(dataset, "./output_data", format="npz")
```

### Household Simulation

```python
from appliance_sig_gen.simulator import HouseholdSimulator

sim = HouseholdSimulator(seed=42)
result = sim.simulate("upper_middle_metro", season="summer", n_days=7)

print(f"Daily energy: {result.daily_energy_kwh().mean():.1f} kWh")
result.to_csv("household_data.csv")
```

### Disaggregation

```python
from appliance_sig_gen.disaggregation import DisaggregationPipeline, PipelineConfig

config = PipelineConfig(n_train_households=100, n_test_households=20)
pipeline = DisaggregationPipeline(config)
model, metrics = pipeline.run_full_pipeline()

# Run on new data
result = pipeline.disaggregate(meter_readings, season="summer")
print(result.summary())
```

## License

MIT

## Acknowledgments

Built for the Indian smart meter ecosystem under the RDSS (Revamped Distribution Sector Scheme) program.
