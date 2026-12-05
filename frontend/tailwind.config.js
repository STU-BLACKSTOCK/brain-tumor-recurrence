/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: { sans: ['Inter', 'ui-sans-serif', 'system-ui', 'Segoe UI', 'Roboto', 'sans-serif'] },
      colors: {
        paper: '#faf8f5',
        line: '#e6e2db',
        ink: { DEFAULT: '#1c2430', soft: '#4a5565', muted: '#7a8494' },
        navy: { 50: '#eef2f7', 100: '#dbe4ef', 600: '#27456b', 700: '#1d3556', 800: '#152844' },
        teal: { 50: '#edf5f5', 100: '#d5e8e9', 600: '#3b7a80', 700: '#2f6368' },
        amber: { 50: '#fdf6e7', 100: '#faecc6', 700: '#8a5a0a' },
        rose: { 50: '#fcf0ef', 100: '#f6d9d6', 700: '#a23a31' },
      },
      boxShadow: { card: '0 1px 2px rgba(28,36,48,0.04), 0 1px 3px rgba(28,36,48,0.04)' },
    },
  },
  plugins: [],
}
