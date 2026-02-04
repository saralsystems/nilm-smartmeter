// Types for the NILM Dashboard

export interface ApplianceInfo {
  name: string;
  category: string;
  typical_power_w: number;
  is_on: boolean;
  current_power_w: number;
}

export interface DetectedAppliance {
  power_w: number;
  confidence: number;
  state: number;
  on_fraction: number;
}

export interface PowerDataPoint {
  timestamp: number;
  real_timestamp: number;
  aggregate_power_w: number;
  aggregate_reactive_var: number;
  cumulative_energy_wh: number;
  appliance_power: Record<string, number>;
  category_power: Record<string, number>;
  detected_appliances: Record<string, DetectedAppliance>;
}

export interface SimulationState {
  state: "stopped" | "running" | "paused";
  sim_time_min: number;
  speed_multiplier: number;
}

export interface WebSocketMessage {
  type: "power_update" | "state_update";
  data?: PowerDataPoint;
  state: string;
  speed?: number;
  sim_time_min?: number;
}

// Chart data types
export interface ChartDataPoint {
  time: number;
  timeLabel: string;
  aggregate: number;
  [key: string]: number | string;
}

// Category colors following the design spec
export const CATEGORY_COLORS: Record<string, string> = {
  cooling: "#003A8F",
  water_heating: "#1F4CEB",
  refrigeration: "#5B7FA6",
  kitchen: "#2F7F9D",
  lighting: "#2E6F4E",
  entertainment: "#C69214",
  electronics: "#7A2E2E",
  laundry: "#6B7280",
  water: "#4F83CC",
  other: "#9CA3AF",
};

// Appliance display names
export const APPLIANCE_DISPLAY_NAMES: Record<string, string> = {
  inverter_ac: "Inverter AC",
  refrigerator: "Refrigerator",
  storage_geyser_15l: "Geyser (15L)",
  led_tv: "LED TV",
  washing_machine: "Washing Machine",
  ceiling_fan: "Ceiling Fan",
  led_bulb: "LED Bulb",
  microwave: "Microwave",
  water_pump: "Water Pump",
  iron: "Iron",
  laptop_charger: "Laptop Charger",
  phone_charger: "Phone Charger",
  mixer_grinder: "Mixer Grinder",
  induction_cooktop_high: "Induction Cooktop",
};

// Category display names
export const CATEGORY_DISPLAY_NAMES: Record<string, string> = {
  cooling: "Cooling",
  water_heating: "Water Heating",
  refrigeration: "Refrigeration",
  kitchen: "Kitchen",
  lighting: "Lighting",
  entertainment: "Entertainment",
  electronics: "Electronics",
  laundry: "Laundry",
  water: "Water",
  other: "Other",
};
