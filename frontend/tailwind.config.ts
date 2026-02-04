import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        // Light mode colors
        background: "#FFFFFF",
        panel: "#F5F7FA",
        grid: "#E5E7EB",
        axis: "#D1D5DB",
        "text-primary": "#111827",
        "text-secondary": "#4B5563",
        // Brand
        brand: "#ea580c",
        // Chart series colors
        series: {
          1: "#003A8F",
          2: "#1F4CEB",
          3: "#5B7FA6",
          4: "#2F7F9D",
          5: "#2E6F4E",
          6: "#C69214",
          7: "#7A2E2E",
          8: "#6B7280",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};

export default config;
