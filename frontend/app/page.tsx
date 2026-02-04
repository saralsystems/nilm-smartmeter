"use client";

import { useState, useCallback, useEffect, useRef } from "react";
import { Wifi, WifiOff, Zap } from "lucide-react";
import { useWebSocket } from "@/hooks/useWebSocket";
import { SimulationControls } from "@/components/SimulationControls";
import { AppliancePanel } from "@/components/AppliancePanel";
import { PowerChart, DetectionChart } from "@/components/PowerChart";
import { DetectionPanel } from "@/components/DetectionPanel";
import { EnergyMeter } from "@/components/EnergyMeter";
import type {
  ApplianceInfo,
  WebSocketMessage,
  ChartDataPoint,
} from "@/lib/types";

const WS_URL = "ws://localhost:8000/ws/stream";
const API_URL = "http://localhost:8000";
const MAX_CHART_POINTS = 100;

interface EnergyDataPoint {
  time: number;
  timeLabel: string;
  energy_wh: number;
  power_w: number;
}

export default function Dashboard() {
  // Simulation state
  const [simState, setSimState] = useState<"stopped" | "running" | "paused">(
    "stopped"
  );
  const [simTime, setSimTime] = useState(0);
  const [speed, setSpeed] = useState(1);

  // Appliance data
  const [appliances, setAppliances] = useState<Record<string, ApplianceInfo>>(
    {}
  );

  // Power data
  const [currentPower, setCurrentPower] = useState(0);
  const [cumulativeEnergy, setCumulativeEnergy] = useState(0);
  const [appliancePower, setAppliancePower] = useState<Record<string, number>>(
    {}
  );
  const [categoryPower, setCategoryPower] = useState<Record<string, number>>(
    {}
  );
  const [detectedAppliances, setDetectedAppliances] = useState<
    Record<string, any>
  >({});

  // Chart data
  const [chartData, setChartData] = useState<ChartDataPoint[]>([]);
  const [detectionData, setDetectionData] = useState<ChartDataPoint[]>([]);
  const [energyData, setEnergyData] = useState<EnergyDataPoint[]>([]);

  // Categories and detected appliances for charts
  const [activeCategories, setActiveCategories] = useState<string[]>([]);
  const [detectedApplianceNames, setDetectedApplianceNames] = useState<
    string[]
  >([]);

  // Handle WebSocket messages
  const handleMessage = useCallback((msg: WebSocketMessage) => {
    // Update simulation state from every message
    if (msg.state) {
      setSimState(msg.state as "stopped" | "running" | "paused");
    }
    if (msg.speed !== undefined) {
      setSpeed(msg.speed);
    }
    if (msg.sim_time_min !== undefined) {
      setSimTime(msg.sim_time_min);
    }

    if (msg.type === "power_update" && msg.data) {
      const data = msg.data;

      // Update current readings
      setCurrentPower(data.aggregate_power_w);
      setCumulativeEnergy(data.cumulative_energy_wh || 0);
      setAppliancePower(data.appliance_power);
      setCategoryPower(data.category_power);
      setDetectedAppliances(data.detected_appliances);

      // Update appliance states based on power
      setAppliances((prev) => {
        const updated = { ...prev };
        Object.entries(data.appliance_power).forEach(([name, power]) => {
          if (updated[name]) {
            updated[name] = {
              ...updated[name],
              current_power_w: power as number,
              is_on: (power as number) > updated[name].typical_power_w * 0.1,
            };
          }
        });
        return updated;
      });

      // Format time label
      const hours = Math.floor(data.timestamp / 60);
      const mins = Math.floor(data.timestamp % 60);
      const timeLabel = `${hours.toString().padStart(2, "0")}:${mins
        .toString()
        .padStart(2, "0")}`;

      // Update energy data
      setEnergyData((prev) => {
        const newPoint: EnergyDataPoint = {
          time: data.timestamp,
          timeLabel,
          energy_wh: data.cumulative_energy_wh || 0,
          power_w: data.aggregate_power_w,
        };

        const updated = [...prev, newPoint];
        if (updated.length > MAX_CHART_POINTS) {
          return updated.slice(-MAX_CHART_POINTS);
        }
        return updated;
      });

      // Update chart data
      setChartData((prev) => {
        const newPoint: ChartDataPoint = {
          time: data.timestamp,
          timeLabel,
          aggregate: data.aggregate_power_w,
          ...data.category_power,
        };

        const updated = [...prev, newPoint];
        if (updated.length > MAX_CHART_POINTS) {
          return updated.slice(-MAX_CHART_POINTS);
        }
        return updated;
      });

      // Update detection chart data
      setDetectionData((prev) => {
        const detectedData: Record<string, number> = {};
        Object.entries(data.detected_appliances).forEach(([name, det]) => {
          detectedData[`detected_${name}`] = (det as any).power_w || 0;
        });

        const newPoint: ChartDataPoint = {
          time: data.timestamp,
          timeLabel,
          aggregate: data.aggregate_power_w,
          ...detectedData,
        };

        const updated = [...prev, newPoint];
        if (updated.length > MAX_CHART_POINTS) {
          return updated.slice(-MAX_CHART_POINTS);
        }
        return updated;
      });

      // Update active categories
      setActiveCategories(Object.keys(data.category_power));

      // Update detected appliance names
      setDetectedApplianceNames(
        Object.keys(data.detected_appliances).filter(
          (name) => (data.detected_appliances[name] as any).power_w > 5
        )
      );
    }
  }, []);

  const { isConnected, sendMessage } = useWebSocket({
    url: WS_URL,
    onMessage: handleMessage,
  });

  // Fetch initial appliance list
  useEffect(() => {
    fetch(`${API_URL}/appliances`)
      .then((res) => res.json())
      .then((data) => setAppliances(data))
      .catch((err) => console.error("Failed to fetch appliances:", err));
  }, []);

  // Control handlers
  const handleStart = () => sendMessage({ command: "start" });
  const handlePause = () => sendMessage({ command: "pause" });
  const handleResume = () => sendMessage({ command: "resume" });
  const handleReset = () => {
    sendMessage({ command: "reset" });
    setChartData([]);
    setDetectionData([]);
    setEnergyData([]);
    setCurrentPower(0);
    setCumulativeEnergy(0);
  };
  const handleSpeedChange = (s: number) =>
    sendMessage({ command: "set_speed", value: s });
  const handleToggleAppliance = (name: string) => {
    sendMessage({ command: "toggle_appliance", name });
    // Optimistic update
    setAppliances((prev) => ({
      ...prev,
      [name]: {
        ...prev[name],
        is_on: !prev[name]?.is_on,
      },
    }));
  };

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="bg-panel border-b border-grid px-6 py-3">
        <div className="max-w-7xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 bg-brand rounded-lg">
              <Zap size={20} className="text-white" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-text-primary">
                NILM Dashboard
              </h1>
              <p className="text-xs text-text-secondary">
                Real-Time Appliance Detection
              </p>
            </div>
          </div>

          <div className="flex items-center gap-4">
            <div
              className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-sm ${
                isConnected
                  ? "bg-green-100 text-green-700"
                  : "bg-red-100 text-red-700"
              }`}
            >
              {isConnected ? <Wifi size={14} /> : <WifiOff size={14} />}
              <span className="font-medium">
                {isConnected ? "Live" : "Offline"}
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-6 py-4">
        <div className="grid grid-cols-12 gap-4">
          {/* Left Column - Controls */}
          <div className="col-span-3 space-y-4">
            <SimulationControls
              state={simState}
              simTime={simTime}
              speed={speed}
              onStart={handleStart}
              onPause={handlePause}
              onResume={handleResume}
              onReset={handleReset}
              onSpeedChange={handleSpeedChange}
            />

            <AppliancePanel
              appliances={appliances}
              onToggle={handleToggleAppliance}
            />
          </div>

          {/* Center Column - Charts */}
          <div className="col-span-6 space-y-4">
            {/* Energy Meter */}
            <EnergyMeter
              data={energyData}
              currentPower={currentPower}
              cumulativeEnergy={cumulativeEnergy}
            />

            {/* Aggregate Power Chart */}
            <div className="bg-panel rounded-xl p-4 shadow-sm border border-grid">
              <h3 className="text-lg font-semibold text-text-primary mb-4">
                Power Consumption by Category
              </h3>
              <PowerChart
                data={chartData}
                categories={activeCategories}
                showStacked={true}
              />
            </div>

            {/* Detection Chart */}
            <div className="bg-panel rounded-xl p-4 shadow-sm border border-grid">
              <h3 className="text-lg font-semibold text-text-primary mb-4">
                Disaggregation Results
              </h3>
              <DetectionChart
                data={detectionData}
                appliances={detectedApplianceNames}
              />
            </div>
          </div>

          {/* Right Column - Detection */}
          <div className="col-span-3">
            <DetectionPanel
              detectedAppliances={detectedAppliances}
              groundTruth={appliancePower}
            />
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="bg-panel border-t border-grid px-6 py-3 mt-4">
        <div className="max-w-7xl mx-auto text-center text-xs text-text-secondary">
          India NILM - Smart Meter Disaggregation for 250M RDSS Meters
        </div>
      </footer>
    </div>
  );
}
