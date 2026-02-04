# CLAUDE.md — India NILM Appliance Signature Generator & Disaggregation Platform

## What This Project Is

A physics-based synthetic data generation and NILM (Non-Intrusive Load Monitoring) disaggregation system for Indian smart meters. India is deploying 250 million smart meters under the RDSS scheme reporting 15-minute interval energy data. This project converts those aggregate readings into appliance-level consumption insights.

The system has three layers, built bottom-up:
1. **Signature Library** (DONE) — Physics models for 40 Indian appliances generating synthetic V/I waveforms
2. **Household Simulator** (DONE) — Monte Carlo aggregate load generator with per-appliance ground truth
3. **Disaggregation Engine** (TODO) — Factorial HMM / ML model trained on synthetic data to decompose real meter readings
4. **API Service** (TODO) — FastAPI backend serving disaggregation as a service

## Project Structure

```
appliance_sig_gen/
├── CLAUDE.md                          # This file
├── README.md
├── demo.py                            # Demo: base 6 appliance types
├── demo_india.py                      # Demo: India-specific appliances
├── sample_household_15min.csv         # Example simulator output
├── sample_household_15min.npz
├── figures/                           # Generated visualization PNGs
│
├── appliance_sig_gen/                 # Main Python package
│   ├── __init__.py                    # Exports SignatureGenerator + all model classes
│   ├── generator.py                   # SignatureGenerator: Monte Carlo parameter sampling
│   │                                  #   APPLIANCE_CATALOG: 40 appliance presets
│   │                                  #   MODEL_MAP: model class registry
│   │
│   ├── models/                        # Physics-based appliance models
│   │   ├── base.py                    # BaseAppliance (ABC), SignatureOutput dataclass
│   │   ├── resistive.py               # Pure R loads (kettle, iron, heater, bulb)
│   │   ├── motor.py                   # Induction motor (fan, pump, compressor)
│   │   ├── smps.py                    # Switch-mode PSU (chargers, LED, TV)
│   │   ├── thermostat.py              # Thermostat-cycling (fridge, water heater)
│   │   ├── multistate.py              # Multi-state (washing machine, dishwasher)
│   │   ├── inverter_drive.py          # Inverter-driven (inverter AC, inverter fridge)
│   │   ├── triac_fan.py               # India: Triac phase-angle fan regulator
│   │   ├── desert_cooler.py           # India: Blower + cycling pump composite
│   │   ├── geyser.py                  # India: Storage water heater with thermal model
│   │   ├── induction_cooktop.py       # India: Duty-cycling at low power, PFC at high
│   │   ├── submersible_pump.py        # India: 7-10x inrush, capacitor-start motor
│   │   ├── voltage_stabilizer.py      # India: Relay-switched autotransformer
│   │   └── india_common.py            # India: ImmersionRod, ROPurifier, SetTopBox,
│   │                                  #        TubeLight, BLDCFan
│   │
│   └── simulator/                     # Household aggregate load simulator
│       ├── __init__.py
│       ├── household.py               # 8 Indian household archetypes
│       │                              #   HOUSEHOLD_ARCHETYPES dict
│       │                              #   instantiate_household() — MC sampling
│       ├── schedules.py               # Usage schedule templates per appliance
│       │                              #   USAGE_SCHEDULES dict
│       │                              #   generate_daily_events() — 1440-element ON/OFF
│       │                              #   generate_multi_day_schedule()
│       └── engine.py                  # HouseholdSimulator class
│                                      #   simulate() — single household from archetype
│                                      #   simulate_custom() — custom appliance list
│                                      #   simulate_batch() — N households same archetype
│                                      #   simulate_all_archetypes()
│                                      # SimulationResult dataclass
│                                      #   .aggregate_power_w, .appliance_power_w
│                                      #   .category_power_w, .daily_energy_kwh()
│                                      #   .to_csv(), .to_npz(), .summary()
```

## Key APIs

### SignatureGenerator (waveform-level)
```python
from appliance_sig_gen import SignatureGenerator

gen = SignatureGenerator(grid_voltage=230.0, grid_freq=50.0, sample_rate=1000.0, seed=42)
sig = gen.generate_one("inverter_ac", duration=30.0)
# sig.time, sig.voltage, sig.current, sig.real_power, sig.harmonics
# sig.appliance_type, sig.appliance_name, sig.params

dataset = gen.generate_dataset(n_per_type=50)  # 40 types x 50 = 2000 signatures
gen.export_dataset(dataset, "output_dir/", format="npz")
```

### HouseholdSimulator (15-min aggregate)
```python
from appliance_sig_gen.simulator import HouseholdSimulator

sim = HouseholdSimulator(seed=42)
result = sim.simulate("upper_middle_metro", season="summer", n_days=7, resolution="15min")
# result.aggregate_power_w      — shape (672,) for 7 days @ 15min
# result.appliance_power_w      — dict {name: ndarray} ground truth
# result.category_power_w       — dict {category: ndarray}
# result.daily_energy_kwh()     — array of daily kWh
result.to_csv("output.csv")
result.to_npz("output.npz")
```

### Household Archetypes (8 total)
```
low_income_north, low_income_south
lower_middle_north, lower_middle_south
upper_middle_metro, upper_middle_north
high_income_metro
rural_agricultural
```

### Appliance Catalog (40 entries)
Resistive: kettle, iron, toaster, incandescent_bulb, space_heater
Motor: ceiling_fan, water_pump, old_ac_compressor, mixer_grinder
SMPS: laptop_charger, phone_charger, led_tv, desktop_pc, led_bulb
Thermostat: refrigerator, water_heater
MultiState: washing_machine, dishwasher
Inverter: inverter_ac, inverter_fridge
India-specific: desert_cooler, triac_fan_speed{1,3,5}, resistive_regulator_fan,
  storage_geyser_{6l,15l,25l}, induction_cooktop_{low,high},
  submersible_pump_{0_5hp,1hp}, voltage_stabilizer_{ac,fridge},
  immersion_rod, ro_purifier, set_top_box, tube_light_{36w,28w}, bldc_fan

## Validated Energy Ranges (kWh/day)

| Archetype             | Summer   | Winter   |
|-----------------------|----------|----------|
| Low income            | 2-4      | 2-3      |
| Lower middle          | 5-8      | 3-6      |
| Upper middle metro    | 20-40    | 7-12     |
| High income metro     | 54-61    | 20       |
| Rural agricultural    | 3-6      | 2        |

These align with CEEW/Prayas/BEE survey data for Indian households.

## Technical Conventions

- **Python 3.10+**, no external deps beyond numpy and matplotlib
- **numpy random**: Always use `np.random.default_rng(seed)`, never legacy `np.random`
- **Grid defaults**: 230V RMS, 50Hz (India standard)
- **Resolution**: Internal 1-minute, output configurable (1min/5min/15min/1hr)
- **Data format**: CSV for human inspection, NPZ for ML pipelines
- **Dataclasses** for all structured output (SignatureOutput, SimulationResult, etc.)
- **ABC pattern** for models: inherit BaseAppliance, implement `generate()` and `get_param_distributions()`
- **No torch/sklearn dependency** in core package — ML deps only in disaggregation module
- All power values in Watts, reactive in VAR, energy in kWh
- Time in seconds (waveform) or minutes (simulator)

## Adding New Appliance Models

1. Create model class in `models/` inheriting `BaseAppliance`
2. Implement `generate(duration) -> SignatureOutput` with physics
3. Implement `get_param_distributions() -> dict`
4. Register in `generator.py`: add to `APPLIANCE_CATALOG` and `MODEL_MAP`
5. Add typical power to `simulator/engine.py` `TYPICAL_POWER` dict
6. Add usage schedule to `simulator/schedules.py` `USAGE_SCHEDULES` dict
7. Add category mapping to `simulator/engine.py` `APPLIANCE_CATEGORY` dict
8. Add to relevant household archetypes in `simulator/household.py`

## What Needs To Be Built Next

### Priority 1: Disaggregation Engine (`appliance_sig_gen/disaggregation/`)

Build a Factorial Hidden Markov Model (FHMM) disaggregation engine.

**Architecture:**
```
disaggregation/
├── __init__.py
├── fhmm.py              # Core FHMM implementation
├── features.py          # Feature extraction from 15-min data
├── training.py          # Train on synthetic data from simulator
├── inference.py         # Run disaggregation on real meter data
├── evaluation.py        # Accuracy metrics (F1, MAE, accuracy)
└── pipeline.py          # End-to-end: train → evaluate → export
```

**Design requirements:**
- Train exclusively on synthetic data from HouseholdSimulator
- Input: 15-min aggregate power time series (what RDSS meters produce)
- Output: per-appliance estimated power + ON/OFF state per interval
- Target appliance categories for 15-min resolution (feasible):
  - HIGH confidence: AC, geyser, submersible pump (high power, distinctive patterns)
  - MEDIUM confidence: refrigerator (cycling), desert cooler (pump cycling), washing machine
  - LOW confidence (group as category): lighting, electronics, fans
- Use contextual priors: time-of-day, season, archetype hints
- Pure numpy/scipy for FHMM core, optional sklearn for comparison models
- No deep learning in V1 — keep it interpretable and lightweight

**Key classes:**
- `ApplianceHMM`: single-appliance HMM with states {OFF, ON_low, ON_high}
- `FactorialHMM`: composed from per-appliance HMMs, Viterbi decoding on sum
- `DisaggregationResult`: per-appliance predictions with confidence scores
- `TrainingPipeline`: generate synthetic data → extract features → fit HMMs

**Evaluation metrics:**
- Per-appliance: accuracy, F1, normalized MAE, total energy estimation error
- Aggregate: proportion of energy correctly assigned
- Comparison: FHMM vs combinatorial optimization vs simple thresholding

**Feature extraction from 15-min data:**
- Power level (W), delta-power between intervals
- Time-of-day encoding (sin/cos for 24h cycle)
- Day-of-week one-hot
- Rolling statistics (mean, std, min, max over 4/8/24 intervals)
- Seasonal indicator
- Change-point detection (for event-based disaggregation)

### Priority 2: FastAPI Service (`api/`)

```
api/
├── main.py               # FastAPI app with CORS, health check
├── routers/
│   ├── disaggregate.py    # POST /disaggregate — main endpoint
│   ├── household.py       # GET /household/{id}/summary
│   ├── calibrate.py       # POST /calibrate — refine model with feedback
│   └── simulate.py        # POST /simulate — generate synthetic data
├── schemas.py             # Pydantic models for request/response
├── services/
│   ├── nilm_service.py    # Wraps disaggregation engine
│   └── cache.py           # Redis or in-memory result caching
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

**Endpoints:**
- `POST /api/v1/disaggregate` — Input: 15-min power array + metadata (region, season, dwelling_type). Output: per-appliance breakdown + confidence
- `GET /api/v1/household/{meter_id}/summary` — Daily/weekly/monthly appliance breakdown
- `POST /api/v1/calibrate` — Accept user feedback to fine-tune for specific household
- `POST /api/v1/simulate` — Generate synthetic household data (for testing/demo)
- `GET /api/v1/archetypes` — List available household archetypes
- `GET /api/v1/health` — Health check

**Stack:** FastAPI, uvicorn, pydantic v2, Docker. Run locally for dev, deploy on AWS (ECS Fargate or Lambda + API Gateway).

### Priority 3: Frontend Dashboard

Next.js + Tailwind + TypeScript dashboard for DISCOMs and consumers.

**Design:** Microsoft Fluent style, Inter font (Google Fonts default), primary color `#ea580b`.

**Color Palettes:**

Light mode:
```json
{
  "background": "#FFFFFF",
  "panel": "#F5F7FA",
  "grid": "#E5E7EB",
  "axis": "#D1D5DB",
  "textPrimary": "#111827",
  "textSecondary": "#4B5563",
  "series": ["#003A8F", "#1F4CEB", "#5B7FA6", "#2F7F9D", "#2E6F4E", "#C69214", "#7A2E2E", "#6B7280"]
}
```

Dark mode:
```json
{
  "background": "#0B1220",
  "panel": "#111827",
  "grid": "#1F2933",
  "axis": "#374151",
  "textPrimary": "#E5E7EB",
  "textSecondary": "#9CA3AF",
  "series": ["#4F83CC", "#1F4CEB", "#5B7FA6", "#2F7F9D", "#4CAF84", "#E0B84C", "#C26D6D", "#9CA3AF"]
}
```

Use series colors in order for chart lines, stacked areas, pie slices, etc. Primary brand color `#ea580b` is for CTAs, buttons, and accent highlights only — not for data visualization series.

**Key views:**
- Household dashboard: 24h load curve with appliance stacked areas
- Appliance breakdown: pie/donut chart by category
- Comparison: this household vs archetype average
- Time-of-Day tariff impact: show how ToD pricing affects bill by appliance
- DSM opportunities: which appliances to shift to off-peak

### Priority 4: Technical Brief / White Paper

2-3 page document for CERC, BEE, RDSS program managers, meter OEM CTOs.
Frame: "Smart meter rollout generates data but no insights — this converts 15-min kWh into appliance intelligence for DSM, ToD tariffs, consumer engagement."

## Domain Context for AI

**India Energy Stack**: Government smart meter program. 250M meters. 15-min interval data. Operated by DISCOMs (distribution companies) under state electricity regulatory commissions (SERCs). Central regulator is CERC. BEE handles energy efficiency. RDSS (Revamped Distribution Sector Scheme) is the central funding program.

**Why 15-min is hard**: Most academic NILM works on 1Hz-1kHz data. India's meters report 15-min averaged kWh. At this resolution, transient signatures (motor inrush, SMPS harmonics) are invisible. Disaggregation must rely on power levels, temporal patterns, and contextual priors.

**Why India-specific models matter**: Triac fan regulators (absent from REDD/UK-DALE/REFIT), desert coolers, voltage stabilizers, submersible pumps, immersion rods, induction cooktops with duty-cycling — these are the dominant loads in Indian households and have no representation in Western NILM datasets.

**What DISCOMs want**: Consumer engagement (app showing "your AC used X kWh"), DSM targeting (identify households with high cooling load for DR programs), ToD tariff impact modeling, theft detection (appliance sum vs meter reading mismatch), load forecasting improvement.

## Testing

Run the validation suite:
```bash
cd appliance_sig_gen
python demo.py                # Base 6 models
python demo_india.py           # India-specific 20 models
python -c "
from appliance_sig_gen.simulator import HouseholdSimulator
sim = HouseholdSimulator(seed=42)
for arch in sim.list_archetypes():
    r = sim.simulate(arch, season='summer', n_days=7)
    print(f'{arch}: {r.daily_energy_kwh().mean():.1f} kWh/day, {r.aggregate_power_w.max():.0f}W peak')
"
```

## Dependencies

Core (already satisfied):
- numpy
- matplotlib (for visualization only, not required at runtime)

For disaggregation engine (to be added):
- scipy (for HMM, signal processing)
- scikit-learn (optional, for comparison models)
- hmmlearn (optional, can use custom FHMM)

For API:
- fastapi, uvicorn, pydantic
- docker
- AWS deployment: ECR, ECS Fargate or Lambda, API Gateway

For frontend:
- Next.js, Tailwind, TypeScript, Inter font
- recharts or similar for charts (use series palette above, not arbitrary colors)

## Deployment

**Local dev:** Run FastAPI with uvicorn, Next.js dev server. Docker Compose for full stack.

**Production:** AWS.
- API: Docker image → ECR → ECS Fargate (or Lambda for low-traffic/pay-per-use)
- Frontend: Next.js → Vercel or S3 + CloudFront
- Data: S3 for model artifacts and training data, DynamoDB or RDS for household state
- CI/CD: GitHub Actions → ECR → ECS deploy

Docker images should be multi-stage, slim Python base. Keep container under 500MB.

## File Naming & Code Style

- snake_case for all Python files and variables
- Model files named after the physical appliance type (e.g., `triac_fan.py`, not `fan_model.py`)
- Dataclasses for structured data, not raw dicts
- Type hints everywhere
- Docstrings on all public classes and methods
- Keep individual model files under 200 lines
- No global mutable state — pass RNG instances explicitly
