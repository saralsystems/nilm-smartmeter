"use client";

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Area,
  AreaChart,
} from "recharts";
import { Zap, TrendingUp, Battery } from "lucide-react";

interface EnergyDataPoint {
  time: number;
  timeLabel: string;
  energy_wh: number;
  power_w: number;
}

interface EnergyMeterProps {
  data: EnergyDataPoint[];
  currentPower: number;
  cumulativeEnergy: number;
}

export function EnergyMeter({
  data,
  currentPower,
  cumulativeEnergy,
}: EnergyMeterProps) {
  // Format energy for display
  const formatEnergy = (wh: number) => {
    if (wh >= 1000) {
      return `${(wh / 1000).toFixed(2)} kWh`;
    }
    return `${wh.toFixed(1)} Wh`;
  };

  // Calculate rate (Wh per simulated hour based on current power)
  const hourlyRate = currentPower; // W = Wh/h

  return (
    <div className="bg-panel rounded-xl p-4 shadow-sm border border-grid">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-lg font-semibold text-text-primary flex items-center gap-2">
          <Battery size={20} className="text-brand" />
          Energy Meter
        </h3>
        <div className="flex items-center gap-2 text-sm text-text-secondary">
          <Zap size={14} className={currentPower > 0 ? "text-brand" : ""} />
          <span className="font-medium">{currentPower.toFixed(0)}W</span>
        </div>
      </div>

      {/* Main Energy Display */}
      <div className="bg-gradient-to-br from-brand/5 to-orange-500/5 rounded-lg p-4 mb-4">
        <div className="text-center">
          <div className="text-xs text-text-secondary mb-1">
            Cumulative Energy Consumed
          </div>
          <div className="text-4xl font-bold text-brand font-mono">
            {formatEnergy(cumulativeEnergy)}
          </div>
          <div className="flex items-center justify-center gap-1 mt-2 text-xs text-text-secondary">
            <TrendingUp size={12} />
            <span>
              {hourlyRate > 0 ? `${hourlyRate.toFixed(0)} Wh/hour` : "Idle"}
            </span>
          </div>
        </div>
      </div>

      {/* Energy Chart */}
      <div className="h-[180px]">
        {data.length < 2 ? (
          <div className="h-full flex items-center justify-center text-text-secondary text-sm">
            Energy accumulation will appear here...
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart
              data={data}
              margin={{ top: 5, right: 5, left: 5, bottom: 5 }}
            >
              <defs>
                <linearGradient id="energyGradient" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#ea580c" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#ea580c" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
              <XAxis
                dataKey="timeLabel"
                stroke="var(--axis)"
                tick={{ fill: "var(--text-secondary)", fontSize: 10 }}
                interval="preserveStartEnd"
              />
              <YAxis
                stroke="var(--axis)"
                tick={{ fill: "var(--text-secondary)", fontSize: 10 }}
                tickFormatter={(value) =>
                  value >= 1000 ? `${(value / 1000).toFixed(1)}k` : value.toFixed(0)
                }
                width={40}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "var(--panel)",
                  border: "1px solid var(--grid)",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
                formatter={(value: number) => [formatEnergy(value), "Energy"]}
                labelStyle={{ color: "var(--text-primary)" }}
              />
              <Area
                type="monotone"
                dataKey="energy_wh"
                stroke="#ea580c"
                strokeWidth={2}
                fill="url(#energyGradient)"
              />
            </AreaChart>
          </ResponsiveContainer>
        )}
      </div>

      {/* Quick Stats */}
      <div className="grid grid-cols-3 gap-2 mt-4">
        <div className="text-center p-2 bg-background rounded-lg">
          <div className="text-xs text-text-secondary">Current</div>
          <div className="text-sm font-bold text-text-primary">
            {currentPower.toFixed(0)}W
          </div>
        </div>
        <div className="text-center p-2 bg-background rounded-lg">
          <div className="text-xs text-text-secondary">Total</div>
          <div className="text-sm font-bold text-text-primary">
            {formatEnergy(cumulativeEnergy)}
          </div>
        </div>
        <div className="text-center p-2 bg-background rounded-lg">
          <div className="text-xs text-text-secondary">Rate</div>
          <div className="text-sm font-bold text-text-primary">
            {hourlyRate > 0 ? `${(hourlyRate / 1000).toFixed(2)} kW` : "0"}
          </div>
        </div>
      </div>
    </div>
  );
}
