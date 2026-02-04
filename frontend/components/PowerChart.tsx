"use client";

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  Area,
  AreaChart,
} from "recharts";
import { ChartDataPoint, CATEGORY_COLORS } from "@/lib/types";

interface PowerChartProps {
  data: ChartDataPoint[];
  categories: string[];
  showStacked?: boolean;
}

export function PowerChart({
  data,
  categories,
  showStacked = false,
}: PowerChartProps) {
  if (data.length === 0) {
    return (
      <div className="h-[300px] flex items-center justify-center text-text-secondary">
        No data yet. Start the simulation to see power readings.
      </div>
    );
  }

  if (showStacked) {
    return (
      <ResponsiveContainer width="100%" height={300}>
        <AreaChart data={data} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
          <XAxis
            dataKey="timeLabel"
            stroke="var(--axis)"
            tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
          />
          <YAxis
            stroke="var(--axis)"
            tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
            label={{
              value: "Power (W)",
              angle: -90,
              position: "insideLeft",
              fill: "var(--text-secondary)",
            }}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: "var(--panel)",
              border: "1px solid var(--grid)",
              borderRadius: "8px",
            }}
            labelStyle={{ color: "var(--text-primary)" }}
          />
          <Legend />
          {categories.map((cat) => (
            <Area
              key={cat}
              type="monotone"
              dataKey={cat}
              stackId="1"
              stroke={CATEGORY_COLORS[cat] || "#6B7280"}
              fill={CATEGORY_COLORS[cat] || "#6B7280"}
              fillOpacity={0.6}
              name={cat.replace("_", " ")}
            />
          ))}
        </AreaChart>
      </ResponsiveContainer>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={data} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
        <XAxis
          dataKey="timeLabel"
          stroke="var(--axis)"
          tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
        />
        <YAxis
          stroke="var(--axis)"
          tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
          label={{
            value: "Power (W)",
            angle: -90,
            position: "insideLeft",
            fill: "var(--text-secondary)",
          }}
        />
        <Tooltip
          contentStyle={{
            backgroundColor: "var(--panel)",
            border: "1px solid var(--grid)",
            borderRadius: "8px",
          }}
          labelStyle={{ color: "var(--text-primary)" }}
        />
        <Legend />
        <Line
          type="monotone"
          dataKey="aggregate"
          stroke="var(--brand)"
          strokeWidth={2}
          dot={false}
          name="Total Power"
        />
      </LineChart>
    </ResponsiveContainer>
  );
}

interface DetectionChartProps {
  data: ChartDataPoint[];
  appliances: string[];
}

export function DetectionChart({ data, appliances }: DetectionChartProps) {
  const colors = [
    "#003A8F",
    "#1F4CEB",
    "#5B7FA6",
    "#2F7F9D",
    "#2E6F4E",
    "#C69214",
    "#7A2E2E",
    "#6B7280",
  ];

  if (data.length === 0) {
    return (
      <div className="h-[300px] flex items-center justify-center text-text-secondary">
        Waiting for disaggregation results...
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={300}>
      <AreaChart data={data} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
        <XAxis
          dataKey="timeLabel"
          stroke="var(--axis)"
          tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
        />
        <YAxis
          stroke="var(--axis)"
          tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
          label={{
            value: "Detected Power (W)",
            angle: -90,
            position: "insideLeft",
            fill: "var(--text-secondary)",
          }}
        />
        <Tooltip
          contentStyle={{
            backgroundColor: "var(--panel)",
            border: "1px solid var(--grid)",
            borderRadius: "8px",
          }}
          labelStyle={{ color: "var(--text-primary)" }}
        />
        <Legend />
        {appliances.map((app, i) => (
          <Area
            key={app}
            type="monotone"
            dataKey={`detected_${app}`}
            stackId="1"
            stroke={colors[i % colors.length]}
            fill={colors[i % colors.length]}
            fillOpacity={0.6}
            name={app.replace(/_/g, " ")}
          />
        ))}
      </AreaChart>
    </ResponsiveContainer>
  );
}
