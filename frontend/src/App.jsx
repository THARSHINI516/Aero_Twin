import React from 'react'
import Header from './components/Header.jsx'
import Dashboard from './pages/Dashboard.jsx'

// Top-level application: header + dashboard layout.
export default function App() {
  return (
    <div className="app">
      <Header />
      <main className="app-main">
        <Dashboard />
      </main>
      <footer className="app-footer">
        Week 1 demonstration – 3D geometry and controls are standalone;
        the Python prediction backend is not connected yet.
      </footer>
    </div>
  )
}
