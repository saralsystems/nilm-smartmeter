"use client";

import { Activity, CheckCircle, AlertCircle } from "lucide-react";
import { DetectedAppliance, APPLIANCE_DISPLAY_NAMES, CATEGORY_COLORS } from "@/lib/types";

interface DetectionPanelProps {
  detectedAppliances: Record<string, DetectedAppliance>;
  groundTruth: Record<string, number>; // Actual appliance power (for comparison)
}

export function DetectionPanel({
  detectedAppliances,
  groundTruth,
}: DetectionPanelProps) {
  const detections = Object.entries(detectedAppliances)
    .filter(([_, d]) => d.power_w > 5) // Only show if detecting meaningful power
    .sort((a, b) => b[1].power_w - a[1].power_w);

  const totalDetected = detections.reduce((sum, [_, d]) => sum + d.power_w, 0);
  const totalActual = Object.values(groundTruth).reduce((sum, p) => sum + p, 0);

  return (
    <div className="bg-panel rounded-xl p-4 shadow-sm border border-grid">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold text-text-primary flex items-center gap-2">
          <Activity size={20} className="text-brand" />
          Real-Time Detection
        </h2>
        <div className="text-sm text-text-secondary">
          {totalDetected.toFixed(0)}W / {totalActual.toFixed(0)}W
        </div>
      </div>

      {detections.length === 0 ? (
        <div className="text-center py-8 text-text-secondary">
          <Activity size={32} className="mx-auto mb-2 opacity-50" />
          <p>No significant load detected</p>
          <p className="text-xs mt-1">Turn on appliances to see detection</p>
        </div>
      ) : (
        <div className="space-y-2">
          {detections.map(([name, detection]) => {
            const actualPower = groundTruth[name] || 0;
            const isAccurate = Math.abs(detection.power_w - actualPower) < actualPower * 0.3;
            const displayName =
              APPLIANCE_DISPLAY_NAMES[name] || name.replace(/_/g, " ");

            return (
              <DetectionCard
                key={name}
                name={displayName}
                detection={detection}
                actualPower={actualPower}
                isAccurate={isAccurate}
              />
            );
          })}
        </div>
      )}

      {/* Accuracy Summary */}
      {totalActual > 0 && (
        <div className="mt-4 pt-4 border-t border-grid">
          <div className="flex items-center justify-between text-sm">
            <span className="text-text-secondary">Detection Accuracy</span>
            <span
              className={`font-bold ${
                Math.abs(totalDetected - totalActual) / totalActual < 0.2
                  ? "text-green-600"
                  : "text-yellow-600"
              }`}
            >
              {((1 - Math.abs(totalDetected - totalActual) / Math.max(totalActual, 1)) * 100).toFixed(0)}%
            </span>
          </div>
          <div className="mt-2 h-2 bg-grid rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-green-500 to-brand transition-all duration-300"
              style={{
                width: `${Math.min(100, (totalDetected / Math.max(totalActual, 1)) * 100)}%`,
              }}
            />
          </div>
        </div>
      )}
    </div>
  );
}

interface DetectionCardProps {
  name: string;
  detection: DetectedAppliance;
  actualPower: number;
  isAccurate: boolean;
}

function DetectionCard({
  name,
  detection,
  actualPower,
  isAccurate,
}: DetectionCardProps) {
  const confidenceColor =
    detection.confidence > 0.7
      ? "text-green-600"
      : detection.confidence > 0.4
      ? "text-yellow-600"
      : "text-red-500";

  const stateLabels = ["OFF", "LOW", "HIGH"];
  const stateLabel = stateLabels[detection.state] || "ON";

  return (
    <div
      className={`p-3 rounded-lg border transition-all ${
        isAccurate
          ? "bg-green-50 border-green-200"
          : "bg-yellow-50 border-yellow-200"
      }`}
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          {isAccurate ? (
            <CheckCircle size={16} className="text-green-600" />
          ) : (
            <AlertCircle size={16} className="text-yellow-600" />
          )}
          <span className="font-medium text-text-primary">{name}</span>
        </div>
        <span className="text-sm font-bold text-brand">
          {detection.power_w.toFixed(0)}W
        </span>
      </div>

      <div className="mt-2 flex items-center justify-between text-xs">
        <div className="flex items-center gap-3">
          <span className={confidenceColor}>
            {(detection.confidence * 100).toFixed(0)}% conf
          </span>
          <span className="text-text-secondary">
            State: {stateLabel}
          </span>
        </div>
        {actualPower > 0 && (
          <span className="text-text-secondary">
            Actual: {actualPower.toFixed(0)}W
          </span>
        )}
      </div>

      {/* Confidence bar */}
      <div className="mt-2 h-1 bg-gray-200 rounded-full overflow-hidden">
        <div
          className={`h-full transition-all duration-300 ${
            detection.confidence > 0.7
              ? "bg-green-500"
              : detection.confidence > 0.4
              ? "bg-yellow-500"
              : "bg-red-500"
          }`}
          style={{ width: `${detection.confidence * 100}%` }}
        />
      </div>
    </div>
  );
}
