/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        stage: {
          header: '#3b82f6',
          body: '#eff6ff',
        },
        flow: {
          header: '#ec4899',
          body: '#fdf2f8',
        },
        port: {
          red: '#ef4444',
          yellow: '#eab308',
          green: '#22c55e',
        },
      },
    },
  },
  plugins: [],
}
