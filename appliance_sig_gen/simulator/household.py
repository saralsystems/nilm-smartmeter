"""
Indian household archetypes: appliance ownership patterns by type, income, climate zone.

Based on NSSO consumer expenditure data, CEEW appliance surveys, and BEE market data.
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class ApplianceEntry:
    """An appliance in a household with ownership probability and count."""
    catalog_name: str        # key in SignatureGenerator.APPLIANCE_CATALOG
    probability: float       # ownership probability (0-1)
    count_range: tuple = (1, 1)  # (min, max) units in household
    location: str = ""       # "bedroom", "kitchen", "bathroom", etc.


@dataclass
class HouseholdArchetype:
    """Defines a household type with its typical appliance mix."""
    name: str
    description: str
    region: str              # "north", "south", "east", "west", "central"
    income_tier: str         # "low", "lower_middle", "upper_middle", "high"
    dwelling_type: str       # "1bhk", "2bhk", "3bhk", "independent_house"
    occupants: tuple = (2, 4)  # (min, max) occupants
    appliances: list = field(default_factory=list)


# ============================================================================
# Indian household archetypes
# ============================================================================

HOUSEHOLD_ARCHETYPES = {

    # --- LOW INCOME ---
    "low_income_north": HouseholdArchetype(
        name="Low Income - North India",
        description="1-2 room dwelling, limited appliances, voltage issues common",
        region="north", income_tier="low", dwelling_type="1bhk",
        occupants=(3, 6),
        appliances=[
            ApplianceEntry("triac_fan_speed3", 1.0, (1, 2), "room"),
            ApplianceEntry("led_bulb", 1.0, (2, 4), "room"),
            ApplianceEntry("tube_light_36w", 0.6, (1, 2), "room"),
            ApplianceEntry("phone_charger", 1.0, (1, 3), "room"),
            ApplianceEntry("led_tv", 0.7, (1, 1), "room"),
            ApplianceEntry("set_top_box", 0.5, (1, 1), "room"),
            ApplianceEntry("immersion_rod", 0.6, (1, 1), "bathroom"),
            ApplianceEntry("iron", 0.4, (1, 1), "room"),
            ApplianceEntry("desert_cooler", 0.5, (1, 1), "room"),
            ApplianceEntry("mixer_grinder", 0.7, (1, 1), "kitchen"),
        ],
    ),

    "low_income_south": HouseholdArchetype(
        name="Low Income - South India",
        description="Warm climate, fans essential, limited cooling",
        region="south", income_tier="low", dwelling_type="1bhk",
        occupants=(3, 5),
        appliances=[
            ApplianceEntry("triac_fan_speed3", 1.0, (1, 3), "room"),
            ApplianceEntry("led_bulb", 1.0, (2, 5), "room"),
            ApplianceEntry("tube_light_36w", 0.5, (1, 2), "room"),
            ApplianceEntry("phone_charger", 1.0, (1, 3), "room"),
            ApplianceEntry("led_tv", 0.8, (1, 1), "room"),
            ApplianceEntry("set_top_box", 0.6, (1, 1), "room"),
            ApplianceEntry("mixer_grinder", 0.9, (1, 1), "kitchen"),
            ApplianceEntry("storage_geyser_6l", 0.3, (1, 1), "bathroom"),
            ApplianceEntry("iron", 0.5, (1, 1), "room"),
            ApplianceEntry("ro_purifier", 0.3, (1, 1), "kitchen"),
        ],
    ),

    # --- LOWER MIDDLE ---
    "lower_middle_north": HouseholdArchetype(
        name="Lower Middle - North India",
        description="2BHK flat, desert cooler, may have old AC",
        region="north", income_tier="lower_middle", dwelling_type="2bhk",
        occupants=(3, 5),
        appliances=[
            ApplianceEntry("triac_fan_speed3", 1.0, (2, 4), "room"),
            ApplianceEntry("led_bulb", 1.0, (3, 6), "room"),
            ApplianceEntry("tube_light_36w", 0.5, (1, 2), "room"),
            ApplianceEntry("led_tv", 0.95, (1, 1), "room"),
            ApplianceEntry("set_top_box", 0.8, (1, 1), "room"),
            ApplianceEntry("phone_charger", 1.0, (2, 4), "room"),
            ApplianceEntry("laptop_charger", 0.4, (1, 1), "room"),
            ApplianceEntry("refrigerator", 0.85, (1, 1), "kitchen"),
            ApplianceEntry("mixer_grinder", 0.9, (1, 1), "kitchen"),
            ApplianceEntry("iron", 0.7, (1, 1), "room"),
            ApplianceEntry("desert_cooler", 0.7, (1, 2), "room"),
            ApplianceEntry("old_ac_compressor", 0.2, (1, 1), "bedroom"),
            ApplianceEntry("storage_geyser_15l", 0.6, (1, 1), "bathroom"),
            ApplianceEntry("immersion_rod", 0.3, (1, 1), "bathroom"),
            ApplianceEntry("ro_purifier", 0.5, (1, 1), "kitchen"),
            ApplianceEntry("washing_machine", 0.3, (1, 1), "bathroom"),
            ApplianceEntry("water_pump", 0.3, (1, 1), "utility"),
            ApplianceEntry("voltage_stabilizer_fridge", 0.4, (1, 1), "kitchen"),
        ],
    ),

    "lower_middle_south": HouseholdArchetype(
        name="Lower Middle - South India",
        description="2BHK, fans + possible AC, mixer essential",
        region="south", income_tier="lower_middle", dwelling_type="2bhk",
        occupants=(3, 5),
        appliances=[
            ApplianceEntry("triac_fan_speed3", 1.0, (2, 4), "room"),
            ApplianceEntry("led_bulb", 1.0, (3, 6), "room"),
            ApplianceEntry("led_tv", 0.95, (1, 1), "room"),
            ApplianceEntry("set_top_box", 0.7, (1, 1), "room"),
            ApplianceEntry("phone_charger", 1.0, (2, 4), "room"),
            ApplianceEntry("laptop_charger", 0.5, (1, 1), "room"),
            ApplianceEntry("refrigerator", 0.90, (1, 1), "kitchen"),
            ApplianceEntry("mixer_grinder", 0.95, (1, 1), "kitchen"),
            ApplianceEntry("iron", 0.6, (1, 1), "room"),
            ApplianceEntry("old_ac_compressor", 0.3, (1, 1), "bedroom"),
            ApplianceEntry("inverter_ac", 0.15, (1, 1), "bedroom"),
            ApplianceEntry("storage_geyser_6l", 0.5, (1, 1), "bathroom"),
            ApplianceEntry("ro_purifier", 0.6, (1, 1), "kitchen"),
            ApplianceEntry("washing_machine", 0.4, (1, 1), "bathroom"),
            ApplianceEntry("induction_cooktop_high", 0.2, (1, 1), "kitchen"),
            ApplianceEntry("water_pump", 0.2, (1, 1), "utility"),
        ],
    ),

    # --- UPPER MIDDLE ---
    "upper_middle_metro": HouseholdArchetype(
        name="Upper Middle - Metro City",
        description="3BHK flat, inverter ACs, modern appliances, Bangalore/Mumbai/Delhi",
        region="south", income_tier="upper_middle", dwelling_type="3bhk",
        occupants=(3, 5),
        appliances=[
            ApplianceEntry("triac_fan_speed3", 0.5, (1, 2), "room"),
            ApplianceEntry("bldc_fan", 0.7, (2, 4), "room"),
            ApplianceEntry("led_bulb", 1.0, (6, 12), "room"),
            ApplianceEntry("led_tv", 1.0, (1, 2), "room"),
            ApplianceEntry("set_top_box", 0.6, (1, 1), "room"),
            ApplianceEntry("phone_charger", 1.0, (3, 5), "room"),
            ApplianceEntry("laptop_charger", 0.8, (1, 2), "room"),
            ApplianceEntry("desktop_pc", 0.3, (1, 1), "room"),
            ApplianceEntry("refrigerator", 1.0, (1, 1), "kitchen"),
            ApplianceEntry("inverter_fridge", 0.3, (1, 1), "kitchen"),
            ApplianceEntry("mixer_grinder", 1.0, (1, 1), "kitchen"),
            ApplianceEntry("iron", 0.8, (1, 1), "room"),
            ApplianceEntry("inverter_ac", 0.9, (1, 3), "bedroom"),
            ApplianceEntry("storage_geyser_15l", 0.8, (1, 2), "bathroom"),
            ApplianceEntry("storage_geyser_25l", 0.2, (1, 1), "bathroom"),
            ApplianceEntry("ro_purifier", 0.9, (1, 1), "kitchen"),
            ApplianceEntry("washing_machine", 0.85, (1, 1), "bathroom"),
            ApplianceEntry("induction_cooktop_high", 0.3, (1, 1), "kitchen"),
            ApplianceEntry("microwave", 0.5, (1, 1), "kitchen"),  # maps to smps
            ApplianceEntry("water_pump", 0.3, (1, 1), "utility"),
            ApplianceEntry("voltage_stabilizer_ac", 0.3, (1, 1), "bedroom"),
        ],
    ),

    "upper_middle_north": HouseholdArchetype(
        name="Upper Middle - North India",
        description="3BHK, extreme summers, ACs essential, geyser for winters",
        region="north", income_tier="upper_middle", dwelling_type="3bhk",
        occupants=(3, 6),
        appliances=[
            ApplianceEntry("triac_fan_speed3", 0.6, (2, 3), "room"),
            ApplianceEntry("bldc_fan", 0.5, (1, 3), "room"),
            ApplianceEntry("led_bulb", 1.0, (5, 10), "room"),
            ApplianceEntry("led_tv", 1.0, (1, 2), "room"),
            ApplianceEntry("set_top_box", 0.7, (1, 1), "room"),
            ApplianceEntry("phone_charger", 1.0, (3, 5), "room"),
            ApplianceEntry("laptop_charger", 0.7, (1, 2), "room"),
            ApplianceEntry("refrigerator", 1.0, (1, 1), "kitchen"),
            ApplianceEntry("mixer_grinder", 1.0, (1, 1), "kitchen"),
            ApplianceEntry("iron", 0.8, (1, 1), "room"),
            ApplianceEntry("inverter_ac", 0.85, (2, 3), "bedroom"),
            ApplianceEntry("desert_cooler", 0.3, (1, 1), "room"),
            ApplianceEntry("storage_geyser_15l", 0.7, (1, 1), "bathroom"),
            ApplianceEntry("storage_geyser_25l", 0.3, (1, 1), "bathroom"),
            ApplianceEntry("ro_purifier", 0.85, (1, 1), "kitchen"),
            ApplianceEntry("washing_machine", 0.8, (1, 1), "bathroom"),
            ApplianceEntry("induction_cooktop_high", 0.25, (1, 1), "kitchen"),
            ApplianceEntry("submersible_pump_1hp", 0.4, (1, 1), "utility"),
            ApplianceEntry("voltage_stabilizer_ac", 0.5, (1, 1), "bedroom"),
        ],
    ),

    # --- HIGH INCOME ---
    "high_income_metro": HouseholdArchetype(
        name="High Income - Metro",
        description="Large flat/villa, multiple ACs, full modern appliances",
        region="south", income_tier="high", dwelling_type="independent_house",
        occupants=(3, 6),
        appliances=[
            ApplianceEntry("bldc_fan", 1.0, (3, 6), "room"),
            ApplianceEntry("led_bulb", 1.0, (10, 20), "room"),
            ApplianceEntry("led_tv", 1.0, (2, 3), "room"),
            ApplianceEntry("set_top_box", 0.5, (1, 2), "room"),
            ApplianceEntry("phone_charger", 1.0, (4, 6), "room"),
            ApplianceEntry("laptop_charger", 1.0, (2, 3), "room"),
            ApplianceEntry("desktop_pc", 0.5, (1, 1), "room"),
            ApplianceEntry("inverter_fridge", 0.8, (1, 2), "kitchen"),
            ApplianceEntry("refrigerator", 0.5, (1, 1), "kitchen"),
            ApplianceEntry("mixer_grinder", 1.0, (1, 1), "kitchen"),
            ApplianceEntry("iron", 0.9, (1, 1), "room"),
            ApplianceEntry("inverter_ac", 1.0, (3, 5), "bedroom"),
            ApplianceEntry("storage_geyser_25l", 0.9, (2, 3), "bathroom"),
            ApplianceEntry("ro_purifier", 1.0, (1, 1), "kitchen"),
            ApplianceEntry("washing_machine", 1.0, (1, 1), "bathroom"),
            ApplianceEntry("dishwasher", 0.2, (1, 1), "kitchen"),
            ApplianceEntry("induction_cooktop_high", 0.4, (1, 1), "kitchen"),
            ApplianceEntry("submersible_pump_1hp", 0.6, (1, 1), "utility"),
            ApplianceEntry("water_pump", 0.4, (1, 1), "utility"),
        ],
    ),

    # --- RURAL ---
    "rural_agricultural": HouseholdArchetype(
        name="Rural Agricultural",
        description="Independent house, submersible pump, basic appliances",
        region="north", income_tier="lower_middle", dwelling_type="independent_house",
        occupants=(4, 8),
        appliances=[
            ApplianceEntry("triac_fan_speed3", 1.0, (1, 3), "room"),
            ApplianceEntry("led_bulb", 1.0, (2, 5), "room"),
            ApplianceEntry("tube_light_36w", 0.7, (1, 3), "room"),
            ApplianceEntry("incandescent_bulb", 0.3, (1, 2), "room"),
            ApplianceEntry("phone_charger", 1.0, (2, 4), "room"),
            ApplianceEntry("led_tv", 0.8, (1, 1), "room"),
            ApplianceEntry("set_top_box", 0.5, (1, 1), "room"),
            ApplianceEntry("refrigerator", 0.5, (1, 1), "kitchen"),
            ApplianceEntry("mixer_grinder", 0.7, (1, 1), "kitchen"),
            ApplianceEntry("iron", 0.5, (1, 1), "room"),
            ApplianceEntry("desert_cooler", 0.4, (1, 1), "room"),
            ApplianceEntry("immersion_rod", 0.5, (1, 1), "bathroom"),
            ApplianceEntry("submersible_pump_1hp", 0.7, (1, 1), "utility"),
            ApplianceEntry("submersible_pump_0_5hp", 0.2, (1, 1), "utility"),
            ApplianceEntry("voltage_stabilizer_fridge", 0.3, (1, 1), "kitchen"),
            ApplianceEntry("water_pump", 0.3, (1, 1), "utility"),
        ],
    ),
}


# fallback for "microwave" -- maps to a resistive load with SMPS control
APPLIANCE_FALLBACK = {
    "microwave": "kettle",  # similar power signature at 15-min resolution
}


def resolve_appliance_name(name: str) -> str:
    """Resolve appliance names that aren't in the catalog to fallbacks."""
    return APPLIANCE_FALLBACK.get(name, name)


def instantiate_household(
    archetype_key: str,
    rng: Optional[np.random.Generator] = None,
) -> list[dict]:
    """
    Sample a concrete household from an archetype.
    Returns list of {name, catalog_name, count, location}.
    """
    if rng is None:
        rng = np.random.default_rng()

    archetype = HOUSEHOLD_ARCHETYPES[archetype_key]
    household_appliances = []

    for entry in archetype.appliances:
        if rng.random() < entry.probability:
            count = rng.integers(entry.count_range[0], entry.count_range[1] + 1)
            catalog_name = resolve_appliance_name(entry.catalog_name)
            for i in range(count):
                household_appliances.append({
                    "name": f"{entry.catalog_name}_{i+1}" if count > 1 else entry.catalog_name,
                    "catalog_name": catalog_name,
                    "location": entry.location,
                })

    return household_appliances
