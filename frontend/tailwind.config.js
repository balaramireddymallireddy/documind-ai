/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: { 50: "#f8fafb", 100: "#eef2f5", 200: "#dde5ea", 300: "#c3ced7", 400: "#8fa3b0", 500: "#64798a", 600: "#4a5f70", 700: "#3b4d5c", 800: "#2b3844", 900: "#1c262e" },
        brand: { 50: "#eff6ff", 100: "#dbeafe", 200: "#bfdcfe", 300: "#93c4fd", 400: "#60a5fa", 500: "#3b82f6", 600: "#2563eb", 700: "#1d4fd7", 800: "#1e40af", 900: "#1e3e8a" },
      },
      boxShadow: { card: "0 1px 2px rgba(16,24,40,.06), 0 1px 3px rgba(16,24,40,.1)" },
      fontFamily: { sans: ["Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"] },
    },
  },
  plugins: [],
};
