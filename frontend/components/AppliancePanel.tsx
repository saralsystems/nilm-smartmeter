"use client";

import { Power, Zap } from "lucide-react";
import {
  ApplianceInfo,
  APPLIANCE_DISPLAY_NAMES,
  CATEGORY_COLORS,
} from "@/lib/types";

interface AppliancePanelProps {
  appliances: Record<string, ApplianceInfo>;
  onToggle: (name: string) => void;
}

export function AppliancePanel({ appliances, onToggle }: AppliancePanelProps) {
  // Group appliances by category
  const byCategory = Object.values(appliances).reduce((acc, app) => {
    if (!acc[app.category]) {
      acc[app.category] = [];
    }
    acc[app.category].push(app);
    return acc;
  }, {} as Record<string, ApplianceInfo[]>);

  // Sort categories by typical power (highest first)
  const sortedCategories = Object.entries(byCategory).sort(([, a], [, b]) => {
    const maxA = Math.max(...a.map((x) => x.typical_power_w));
    const maxB = Math.max(...b.map((x) => x.typical_power_w));
    return maxB - maxA;
  });

  const totalPower = Object.values(appliances)
    .filter((a) => a.is_on)
    .reduce((sum, a) => sum + a.current_power_w, 0);

  const onCount = Object.values(appliances).filter((a) => a.is_on).length;

  return (
    <div className="bg-panel rounded-xl p-4 shadow-sm border border-grid">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold text-text-primary">
          Appliances
        </h2>
        <div className="flex items-center gap-3">
          <span className="text-xs text-text-secondary">
            {onCount} on
          </span>
          <div className="flex items-center gap-1 text-brand">
            <Zap size={16} />
            <span className="font-bold text-sm">{totalPower.toFixed(0)}W</span>
          </div>
        </div>
      </div>

      <div className="space-y-3 max-h-[500px] overflow-y-auto pr-1">
        {sortedCategories.map(([category, apps]) => (
          <div key={category}>
            <div className="flex items-center gap-2 mb-2">
              <div
                className="w-2 h-2 rounded-full"
                style={{
                  backgroundColor: CATEGORY_COLORS[category] || "#6B7280",
                }}
              />
              <span className="text-xs font-medium text-text-secondary uppercase tracking-wide">
                {category.replace("_", " ")}
              </span>
            </div>

            <div className="grid grid-cols-1 gap-1.5">
              {apps
                .sort((a, b) => b.typical_power_w - a.typical_power_w)
                .map((app) => (
                  <ApplianceToggle
                    key={app.name}
                    appliance={app}
                    onToggle={() => onToggle(app.name)}
                  />
                ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

interface ApplianceToggleProps {
  appliance: ApplianceInfo;
  onToggle: () => void;
}

function ApplianceToggle({ appliance, onToggle }: ApplianceToggleProps) {
  const displayName =
    APPLIANCE_DISPLAY_NAMES[appliance.name] ||
    appliance.name.replace(/_/g, " ");

  return (
    <div
      className={`flex items-center justify-between p-2.5 rounded-lg transition-all ${
        appliance.is_on
          ? "bg-brand/10 border border-brand/30"
          : "bg-background border border-transparent hover:border-grid"
      }`}
    >
      <div className="flex items-center gap-2 min-w-0">
        <span
          className={`text-sm font-medium truncate ${
            appliance.is_on ? "text-brand" : "text-text-primary"
          }`}
        >
          {displayName}
        </span>
        <span className="text-xs text-text-secondary whitespace-nowrap">
          {appliance.typical_power_w.toFixed(0)}W
        </span>
      </div>

      <div className="flex items-center gap-2">
        {appliance.is_on && (
          <span className="text-xs font-medium text-brand">
            {appliance.current_power_w.toFixed(0)}W
          </span>
        )}

        {/* Toggle Switch */}
        <button
          onClick={onToggle}
          className={`relative w-11 h-6 rounded-full transition-colors duration-200 ease-in-out focus:outline-none focus:ring-2 focus:ring-brand/50 ${
            appliance.is_on ? "bg-brand" : "bg-gray-300"
          }`}
          role="switch"
          aria-checked={appliance.is_on}
        >
          <span
            className={`absolute top-0.5 left-0.5 w-5 h-5 bg-white rounded-full shadow transform transition-transform duration-200 ease-in-out ${
              appliance.is_on ? "translate-x-5" : "translate-x-0"
            }`}
          />
        </button>
      </div>
    </div>
  );
}
