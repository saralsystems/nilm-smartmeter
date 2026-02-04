"use client";

import { Play, Pause, RotateCcw, Gauge, Clock } from "lucide-react";

interface SimulationControlsProps {
  state: "stopped" | "running" | "paused";
  simTime: number;
  speed: number;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onReset: () => void;
  onSpeedChange: (speed: number) => void;
}

// Speed options: 1x (real-time), 900x (15min/sec), 3600x (1hr/sec)
const SPEED_OPTIONS = [
  { value: 1, label: "1x", description: "Real-time" },
  { value: 900, label: "900x", description: "15 min/sec" },
  { value: 3600, label: "3600x", description: "1 hour/sec" },
];

export function SimulationControls({
  state,
  simTime,
  speed,
  onStart,
  onPause,
  onResume,
  onReset,
  onSpeedChange,
}: SimulationControlsProps) {
  const formatTime = (minutes: number) => {
    const days = Math.floor(minutes / 1440);
    const hours = Math.floor((minutes % 1440) / 60);
    const mins = Math.floor(minutes % 60);
    const secs = Math.floor((minutes % 1) * 60);

    if (days > 0) {
      return `Day ${days + 1}, ${hours.toString().padStart(2, "0")}:${mins
        .toString()
        .padStart(2, "0")}`;
    }
    return `${hours.toString().padStart(2, "0")}:${mins
      .toString()
      .padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
  };

  const getSpeedDescription = () => {
    const option = SPEED_OPTIONS.find(o => o.value === speed);
    return option?.description || `${speed}x`;
  };

  return (
    <div className="bg-panel rounded-xl p-4 shadow-sm border border-grid">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold text-text-primary">
          Simulation Control
        </h2>
        <div className="flex items-center gap-2">
          <span
            className={`w-2 h-2 rounded-full ${
              state === "running"
                ? "bg-green-500 animate-pulse"
                : state === "paused"
                ? "bg-yellow-500"
                : "bg-gray-400"
            }`}
          />
          <span className="text-sm text-text-secondary capitalize">{state}</span>
        </div>
      </div>

      {/* Time Display */}
      <div className="bg-background rounded-lg p-4 mb-4 text-center">
        <div className="flex items-center justify-center gap-2 text-xs text-text-secondary mb-1">
          <Clock size={14} />
          Simulated Time
        </div>
        <div className="text-3xl font-mono font-bold text-brand">
          {formatTime(simTime)}
        </div>
        <div className="text-xs text-text-secondary mt-1">
          {getSpeedDescription()}
        </div>
      </div>

      {/* Control Buttons */}
      <div className="flex gap-2 mb-4">
        {state === "stopped" ? (
          <button
            onClick={onStart}
            className="flex-1 flex items-center justify-center gap-2 bg-brand text-white py-3 px-4 rounded-lg hover:bg-orange-600 transition-colors font-medium"
          >
            <Play size={20} />
            Start
          </button>
        ) : state === "running" ? (
          <button
            onClick={onPause}
            className="flex-1 flex items-center justify-center gap-2 bg-yellow-500 text-white py-3 px-4 rounded-lg hover:bg-yellow-600 transition-colors font-medium"
          >
            <Pause size={20} />
            Pause
          </button>
        ) : (
          <button
            onClick={onResume}
            className="flex-1 flex items-center justify-center gap-2 bg-green-500 text-white py-3 px-4 rounded-lg hover:bg-green-600 transition-colors font-medium"
          >
            <Play size={20} />
            Resume
          </button>
        )}

        <button
          onClick={onReset}
          className="flex items-center justify-center gap-2 bg-gray-500 text-white py-3 px-4 rounded-lg hover:bg-gray-600 transition-colors"
          title="Reset simulation"
        >
          <RotateCcw size={20} />
        </button>
      </div>

      {/* Speed Control */}
      <div>
        <div className="flex items-center gap-2 mb-2">
          <Gauge size={16} className="text-text-secondary" />
          <span className="text-sm font-medium text-text-primary">
            Simulation Speed
          </span>
        </div>
        <div className="flex gap-2">
          {SPEED_OPTIONS.map((option) => (
            <button
              key={option.value}
              onClick={() => onSpeedChange(option.value)}
              className={`flex-1 py-2 px-3 rounded-lg text-sm font-medium transition-colors ${
                speed === option.value
                  ? "bg-brand text-white"
                  : "bg-background text-text-secondary hover:bg-grid"
              }`}
            >
              <div>{option.label}</div>
              <div className="text-xs opacity-75">{option.description}</div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
