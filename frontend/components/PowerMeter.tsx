"use client";

import { Zap, TrendingUp, TrendingDown } from "lucide-react";

interface PowerMeterProps {
  currentPower: number;
  previousPower: number;
  maxPower?: number;
}

export function PowerMeter({
  currentPower,
  previousPower,
  maxPower = 5000,
}: PowerMeterProps) {
  const percentage = Math.min(100, (currentPower / maxPower) * 100);
  const delta = currentPower - previousPower;
  const isIncreasing = delta > 10;
  const isDecreasing = delta < -10;

  // Color based on load level
  const getColor = () => {
    if (percentage < 30) return "from-green-400 to-green-500";
    if (percentage < 60) return "from-yellow-400 to-orange-500";
    return "from-orange-500 to-red-500";
  };

  return (
    <div className="bg-panel rounded-xl p-6 shadow-sm border border-grid">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold text-text-primary">
          Smart Meter Reading
        </h2>
        <div className="flex items-center gap-1">
          {isIncreasing && <TrendingUp size={16} className="text-red-500" />}
          {isDecreasing && <TrendingDown size={16} className="text-green-500" />}
          <span
            className={`text-sm font-medium ${
              isIncreasing
                ? "text-red-500"
                : isDecreasing
                ? "text-green-500"
                : "text-text-secondary"
            }`}
          >
            {delta > 0 ? "+" : ""}
            {delta.toFixed(0)}W
          </span>
        </div>
      </div>

      {/* Large Power Display */}
      <div className="text-center mb-6">
        <div className="flex items-center justify-center gap-2">
          <Zap
            size={32}
            className={`${currentPower > 0 ? "text-brand animate-pulse" : "text-gray-400"}`}
          />
          <span className="text-5xl font-bold text-text-primary">
            {currentPower.toFixed(0)}
          </span>
          <span className="text-2xl text-text-secondary">W</span>
        </div>
        <p className="text-sm text-text-secondary mt-2">
          Instantaneous Power Consumption
        </p>
      </div>

      {/* Power Bar */}
      <div className="relative">
        <div className="h-6 bg-grid rounded-full overflow-hidden">
          <div
            className={`h-full bg-gradient-to-r ${getColor()} transition-all duration-300 ease-out`}
            style={{ width: `${percentage}%` }}
          />
        </div>

        {/* Scale markers */}
        <div className="flex justify-between mt-1 text-xs text-text-secondary">
          <span>0</span>
          <span>1kW</span>
          <span>2kW</span>
          <span>3kW</span>
          <span>4kW</span>
          <span>5kW</span>
        </div>
      </div>

      {/* Power level indicator */}
      <div className="mt-4 flex justify-center">
        <span
          className={`px-3 py-1 rounded-full text-sm font-medium ${
            percentage < 30
              ? "bg-green-100 text-green-700"
              : percentage < 60
              ? "bg-yellow-100 text-yellow-700"
              : "bg-red-100 text-red-700"
          }`}
        >
          {percentage < 30
            ? "Low Load"
            : percentage < 60
            ? "Medium Load"
            : "High Load"}
        </span>
      </div>
    </div>
  );
}
