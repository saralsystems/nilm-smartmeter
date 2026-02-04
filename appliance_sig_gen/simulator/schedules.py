"""
Appliance usage schedules for Indian households.

Each schedule defines probabilistic ON/OFF behavior across 24 hours at 1-minute
resolution. Schedules vary by season (summer/winter/monsoon) and day type
(weekday/weekend).

A schedule is a dict with:
  - usage_windows: list of (start_hour, end_hour, probability_per_minute)
  - typical_duration_min: (min, max) minutes per usage event
  - daily_events: (min, max) number of ON events per day
  - always_on: bool -- if True, appliance runs continuously when household is active
  - cycling: dict -- for thermostat-type appliances {on_min, off_min}
  - seasonal_factor: multiplier by season {"summer": 1.2, "winter": 0.3, ...}
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

MINUTES_PER_DAY = 1440


@dataclass
class UsageSchedule:
    """Probabilistic usage schedule for an appliance type."""
    usage_windows: list = field(default_factory=list)
    typical_duration_min: tuple = (30, 60)
    daily_events: tuple = (1, 3)
    always_on: bool = False
    cycling: Optional[dict] = None  # {on_min, off_min} for thermostat loads
    seasonal_factor: dict = field(default_factory=lambda: {
        "summer": 1.0, "winter": 1.0, "monsoon": 1.0
    })
    weekend_factor: float = 1.0  # multiplier for weekends


# ============================================================================
# Usage schedules by appliance type
# ============================================================================

USAGE_SCHEDULES = {

    # --- COOLING ---
    "inverter_ac": UsageSchedule(
        usage_windows=[
            (0, 7, 0.7),      # overnight sleeping (if summer)
            (12, 16, 0.5),    # afternoon peak
            (20, 24, 0.6),    # evening
        ],
        typical_duration_min=(60, 240),
        daily_events=(1, 4),
        seasonal_factor={"summer": 1.5, "winter": 0.0, "monsoon": 0.8},
        weekend_factor=1.3,
    ),

    "old_ac_compressor": UsageSchedule(
        usage_windows=[
            (0, 7, 0.6),
            (12, 16, 0.5),
            (20, 24, 0.5),
        ],
        typical_duration_min=(60, 180),
        daily_events=(1, 3),
        seasonal_factor={"summer": 1.5, "winter": 0.0, "monsoon": 0.7},
        weekend_factor=1.3,
    ),

    "desert_cooler": UsageSchedule(
        usage_windows=[
            (10, 18, 0.6),   # daytime
            (20, 24, 0.4),
            (0, 6, 0.3),     # overnight low
        ],
        typical_duration_min=(120, 480),
        daily_events=(1, 2),
        seasonal_factor={"summer": 1.5, "winter": 0.0, "monsoon": 0.2},
        weekend_factor=1.2,
    ),

    # --- FANS ---
    "triac_fan_speed1": UsageSchedule(
        usage_windows=[
            (6, 23, 0.4),    # active hours
            (23, 6, 0.2),    # sleep
        ],
        typical_duration_min=(60, 300),
        daily_events=(2, 5),
        seasonal_factor={"summer": 1.0, "winter": 0.3, "monsoon": 0.8},
    ),

    "triac_fan_speed3": UsageSchedule(
        usage_windows=[
            (6, 23, 0.5),
            (23, 6, 0.3),
        ],
        typical_duration_min=(60, 360),
        daily_events=(2, 5),
        seasonal_factor={"summer": 1.3, "winter": 0.2, "monsoon": 0.9},
    ),

    "triac_fan_speed5": UsageSchedule(
        usage_windows=[
            (10, 17, 0.6),   # peak heat
            (6, 10, 0.3),
            (17, 23, 0.4),
            (23, 6, 0.3),
        ],
        typical_duration_min=(60, 300),
        daily_events=(2, 4),
        seasonal_factor={"summer": 1.5, "winter": 0.0, "monsoon": 0.6},
    ),

    "resistive_regulator_fan": UsageSchedule(
        usage_windows=[(6, 23, 0.4), (23, 6, 0.2)],
        typical_duration_min=(60, 300),
        daily_events=(2, 4),
        seasonal_factor={"summer": 1.2, "winter": 0.3, "monsoon": 0.8},
    ),

    "bldc_fan": UsageSchedule(
        usage_windows=[(6, 23, 0.5), (23, 6, 0.3)],
        typical_duration_min=(60, 360),
        daily_events=(2, 5),
        seasonal_factor={"summer": 1.3, "winter": 0.3, "monsoon": 0.9},
    ),

    # --- HEATING (WATER) ---
    "storage_geyser_6l": UsageSchedule(
        usage_windows=[
            (5, 9, 0.7),     # morning bath
            (18, 21, 0.3),   # evening
        ],
        typical_duration_min=(10, 25),
        daily_events=(1, 3),
        seasonal_factor={"summer": 0.1, "winter": 1.5, "monsoon": 0.3},
    ),

    "storage_geyser_15l": UsageSchedule(
        usage_windows=[
            (5, 9, 0.7),
            (18, 21, 0.3),
        ],
        typical_duration_min=(15, 35),
        daily_events=(1, 3),
        seasonal_factor={"summer": 0.1, "winter": 1.5, "monsoon": 0.3},
    ),

    "storage_geyser_25l": UsageSchedule(
        usage_windows=[
            (5, 9, 0.7),
            (18, 21, 0.3),
        ],
        typical_duration_min=(20, 45),
        daily_events=(1, 4),
        seasonal_factor={"summer": 0.1, "winter": 1.5, "monsoon": 0.3},
    ),

    "immersion_rod": UsageSchedule(
        usage_windows=[
            (5, 8, 0.7),
            (18, 20, 0.3),
        ],
        typical_duration_min=(10, 20),
        daily_events=(1, 2),
        seasonal_factor={"summer": 0.0, "winter": 1.5, "monsoon": 0.2},
    ),

    # --- KITCHEN ---
    "mixer_grinder": UsageSchedule(
        usage_windows=[
            (7, 9, 0.5),      # breakfast prep
            (11, 13, 0.4),    # lunch
            (17, 20, 0.5),    # dinner prep
        ],
        typical_duration_min=(2, 8),
        daily_events=(1, 4),
        weekend_factor=1.3,
    ),

    "induction_cooktop_low": UsageSchedule(
        usage_windows=[
            (7, 9, 0.3),
            (11, 14, 0.4),
            (18, 21, 0.5),
        ],
        typical_duration_min=(10, 30),
        daily_events=(1, 3),
        weekend_factor=1.2,
    ),

    "induction_cooktop_high": UsageSchedule(
        usage_windows=[
            (7, 9, 0.3),
            (11, 14, 0.4),
            (18, 21, 0.5),
        ],
        typical_duration_min=(5, 20),
        daily_events=(1, 3),
        weekend_factor=1.2,
    ),

    "kettle": UsageSchedule(
        usage_windows=[
            (6, 8, 0.6),      # morning tea/coffee
            (15, 17, 0.3),    # afternoon tea
            (20, 22, 0.2),    # evening
        ],
        typical_duration_min=(3, 6),
        daily_events=(2, 5),
    ),

    "toaster": UsageSchedule(
        usage_windows=[(7, 9, 0.5)],
        typical_duration_min=(2, 5),
        daily_events=(0, 1),
        weekend_factor=1.5,
    ),

    "microwave": UsageSchedule(
        usage_windows=[
            (7, 9, 0.2),
            (12, 14, 0.3),
            (19, 21, 0.3),
        ],
        typical_duration_min=(1, 5),
        daily_events=(1, 4),
    ),

    # --- REFRIGERATION (always-on with cycling) ---
    "refrigerator": UsageSchedule(
        always_on=True,
        cycling={"on_min": (15, 30), "off_min": (25, 50)},
        seasonal_factor={"summer": 1.2, "winter": 0.8, "monsoon": 1.0},
    ),

    "inverter_fridge": UsageSchedule(
        always_on=True,
        cycling={"on_min": (20, 40), "off_min": (30, 60)},
        seasonal_factor={"summer": 1.2, "winter": 0.8, "monsoon": 1.0},
    ),

    # --- LAUNDRY ---
    "washing_machine": UsageSchedule(
        usage_windows=[
            (7, 10, 0.5),     # morning wash
            (16, 18, 0.2),    # evening
        ],
        typical_duration_min=(30, 60),
        daily_events=(0, 1),  # not every day
        weekend_factor=1.5,
    ),

    "iron": UsageSchedule(
        usage_windows=[
            (6, 8, 0.3),
            (19, 21, 0.3),
        ],
        typical_duration_min=(10, 25),
        daily_events=(0, 1),
        weekend_factor=0.7,
    ),

    # --- LIGHTING ---
    "led_bulb": UsageSchedule(
        usage_windows=[
            (5, 7, 0.4),      # early morning
            (18, 23, 0.8),    # evening primary
            (23, 5, 0.1),     # night (bathroom etc)
        ],
        typical_duration_min=(60, 240),
        daily_events=(2, 4),
    ),

    "tube_light_36w": UsageSchedule(
        usage_windows=[
            (5, 7, 0.3),
            (18, 23, 0.7),
            (23, 5, 0.05),
        ],
        typical_duration_min=(60, 240),
        daily_events=(1, 3),
    ),

    "tube_light_28w": UsageSchedule(
        usage_windows=[
            (5, 7, 0.3),
            (18, 23, 0.7),
        ],
        typical_duration_min=(60, 240),
        daily_events=(1, 3),
    ),

    "incandescent_bulb": UsageSchedule(
        usage_windows=[
            (18, 23, 0.6),
        ],
        typical_duration_min=(30, 120),
        daily_events=(1, 2),
    ),

    # --- ENTERTAINMENT ---
    "led_tv": UsageSchedule(
        usage_windows=[
            (6, 8, 0.2),      # morning news
            (12, 14, 0.2),    # lunch time
            (18, 23, 0.6),    # prime time
        ],
        typical_duration_min=(30, 180),
        daily_events=(1, 3),
        weekend_factor=1.4,
    ),

    "set_top_box": UsageSchedule(
        always_on=True,  # phantom load -- always drawing standby
    ),

    # --- ELECTRONICS ---
    "phone_charger": UsageSchedule(
        usage_windows=[
            (22, 7, 0.6),    # overnight charging
            (14, 17, 0.2),   # afternoon top-up
        ],
        typical_duration_min=(60, 180),
        daily_events=(1, 2),
    ),

    "laptop_charger": UsageSchedule(
        usage_windows=[
            (9, 18, 0.5),    # work hours
            (20, 23, 0.3),   # evening
        ],
        typical_duration_min=(60, 240),
        daily_events=(1, 2),
        weekend_factor=0.6,
    ),

    "desktop_pc": UsageSchedule(
        usage_windows=[
            (9, 18, 0.5),
            (20, 23, 0.3),
        ],
        typical_duration_min=(60, 300),
        daily_events=(1, 2),
        weekend_factor=0.5,
    ),

    # --- WATER ---
    "ro_purifier": UsageSchedule(
        usage_windows=[
            (6, 9, 0.5),
            (11, 14, 0.3),
            (17, 21, 0.4),
        ],
        typical_duration_min=(3, 10),
        daily_events=(3, 8),
    ),

    "water_pump": UsageSchedule(
        usage_windows=[
            (5, 7, 0.6),
            (17, 19, 0.3),
        ],
        typical_duration_min=(15, 45),
        daily_events=(1, 2),
    ),

    "submersible_pump_0_5hp": UsageSchedule(
        usage_windows=[
            (5, 7, 0.6),
            (17, 19, 0.3),
        ],
        typical_duration_min=(15, 45),
        daily_events=(1, 2),
    ),

    "submersible_pump_1hp": UsageSchedule(
        usage_windows=[
            (5, 7, 0.6),
            (17, 19, 0.3),
        ],
        typical_duration_min=(15, 45),
        daily_events=(1, 2),
    ),

    # --- MISC ---
    "space_heater": UsageSchedule(
        usage_windows=[
            (5, 9, 0.5),
            (19, 23, 0.4),
            (23, 5, 0.2),
        ],
        typical_duration_min=(60, 180),
        daily_events=(1, 3),
        seasonal_factor={"summer": 0.0, "winter": 1.5, "monsoon": 0.0},
    ),

    "voltage_stabilizer_ac": UsageSchedule(
        # runs whenever AC runs -- handled by engine linking
        always_on=False,
        usage_windows=[(0, 24, 0.0)],  # linked to AC schedule
    ),

    "voltage_stabilizer_fridge": UsageSchedule(
        always_on=True,  # runs whenever fridge runs
    ),

    "dishwasher": UsageSchedule(
        usage_windows=[
            (13, 15, 0.3),
            (21, 23, 0.4),
        ],
        typical_duration_min=(45, 90),
        daily_events=(0, 1),
        weekend_factor=1.3,
    ),

    # catch-all for anything not defined
    "water_heater": UsageSchedule(
        usage_windows=[(5, 9, 0.6), (18, 21, 0.3)],
        typical_duration_min=(20, 60),
        daily_events=(1, 2),
        seasonal_factor={"summer": 0.1, "winter": 1.5, "monsoon": 0.3},
    ),

    "ceiling_fan": UsageSchedule(
        usage_windows=[(6, 23, 0.5), (23, 6, 0.3)],
        typical_duration_min=(60, 300),
        daily_events=(2, 4),
        seasonal_factor={"summer": 1.3, "winter": 0.2, "monsoon": 0.9},
    ),
}


# default schedule for any appliance not explicitly listed
DEFAULT_SCHEDULE = UsageSchedule(
    usage_windows=[(8, 22, 0.3)],
    typical_duration_min=(15, 60),
    daily_events=(1, 2),
)


def get_schedule(appliance_name: str) -> UsageSchedule:
    """Get usage schedule for an appliance, falling back to default."""
    return USAGE_SCHEDULES.get(appliance_name, DEFAULT_SCHEDULE)


def generate_daily_events(
    schedule: UsageSchedule,
    season: str = "summer",
    is_weekend: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a 1440-element array (1 per minute) of ON/OFF state for one day.

    Returns:
        np.ndarray of shape (1440,) with 1.0 = ON, 0.0 = OFF
    """
    if rng is None:
        rng = np.random.default_rng()

    state = np.zeros(MINUTES_PER_DAY)

    # always-on appliances
    if schedule.always_on:
        if schedule.cycling:
            # thermostat cycling
            on_range = schedule.cycling["on_min"]
            off_range = schedule.cycling["off_min"]
            s_factor = schedule.seasonal_factor.get(season, 1.0)
            t = 0
            # random initial phase
            t += rng.integers(0, int(on_range[1] + off_range[1]))
            while t < MINUTES_PER_DAY:
                on_dur = int(rng.uniform(on_range[0], on_range[1]) * s_factor)
                on_dur = max(1, on_dur)
                off_dur = int(rng.uniform(off_range[0], off_range[1]) / max(s_factor, 0.3))
                off_dur = max(1, off_dur)
                end_on = min(t + on_dur, MINUTES_PER_DAY)
                state[t:end_on] = 1.0
                t = end_on + off_dur
        else:
            state[:] = 1.0  # always on, no cycling
        return state

    # seasonal scaling
    s_factor = schedule.seasonal_factor.get(season, 1.0)
    if s_factor <= 0.0:
        return state  # not used this season

    # weekend scaling
    w_factor = schedule.weekend_factor if is_weekend else 1.0

    # decide number of events
    n_events_base = rng.integers(schedule.daily_events[0], schedule.daily_events[1] + 1)
    n_events = max(0, int(round(n_events_base * s_factor * w_factor)))

    if n_events == 0:
        return state

    # build probability distribution across the day from usage windows
    prob = np.zeros(MINUTES_PER_DAY)
    for start_h, end_h, p in schedule.usage_windows:
        start_m = int(start_h * 60)
        end_m = int(end_h * 60)
        if start_m < end_m:
            prob[start_m:end_m] = p
        else:
            # wraps midnight
            prob[start_m:] = p
            prob[:end_m] = p

    # normalize to probability distribution
    prob_sum = prob.sum()
    if prob_sum <= 0:
        return state
    prob_dist = prob / prob_sum

    # sample event start times
    for _ in range(n_events):
        start_min = rng.choice(MINUTES_PER_DAY, p=prob_dist)
        dur = rng.integers(schedule.typical_duration_min[0],
                           schedule.typical_duration_min[1] + 1)
        # apply seasonal duration scaling (longer AC in peak summer, etc)
        dur = int(dur * min(s_factor, 1.5))
        dur = max(1, dur)
        end_min = min(start_min + dur, MINUTES_PER_DAY)
        state[start_min:end_min] = 1.0

    return state


def generate_multi_day_schedule(
    schedule: UsageSchedule,
    n_days: int = 7,
    season: str = "summer",
    weekend_days: tuple = (5, 6),  # Saturday=5, Sunday=6 (0=Monday)
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate schedule for multiple days.

    Returns:
        np.ndarray of shape (n_days * 1440,) -- 1-min resolution
    """
    if rng is None:
        rng = np.random.default_rng()

    days = []
    for day_idx in range(n_days):
        is_weekend = (day_idx % 7) in weekend_days
        day_state = generate_daily_events(schedule, season, is_weekend, rng)
        days.append(day_state)

    return np.concatenate(days)
