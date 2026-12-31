/** @type {import('tailwindcss').Config} */
export default {
  content: [
    './index.html',
    './src/**/*.{js,jsx,ts,tsx}',
  ],
  safelist: [
    // Force-generate all custom colour utilities so JIT never purges them
    { pattern: /bg-navy-(500|600|700|800|900)/ },
    { pattern: /bg-surface(|-raised)/ },
    { pattern: /border-surface-border/ },
    { pattern: /text-accent/ },
    { pattern: /bg-accent/ },
  ],
  theme: {
    extend: {
      colors: {
        navy: {
          900: '#0a0f1e',
          800: '#0d1526',
          700: '#111d35',
          600: '#162244',
          500: '#1a2a52',
        },
        accent: {
          DEFAULT: '#38bdf8',
          dim:     '#0ea5e9',
          muted:   '#075985',
        },
        surface: {
          DEFAULT: '#131c2f',
          raised:  '#1a2540',
          border:  '#1e2d4a',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
    },
  },
  plugins: [],
}
