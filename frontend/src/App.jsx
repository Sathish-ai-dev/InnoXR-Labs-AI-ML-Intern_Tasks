import React, { useState } from "react";
import { Eye, Database, Activity, Cpu } from "lucide-react";
import Dashboard from "./pages/Dashboard";
import DatabaseExplorer from "./pages/DatabaseExplorer";

function App() {
  const [activeTab, setActiveTab] = useState("dashboard");

  return (
    <div className="dashboard-container">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-brand text-glow-cyan">
          <Eye size={28} />
          <span>RE-ID SYSTEM</span>
        </div>
        
        <nav style={{ flexGrow: 1 }}>
          <ul className="sidebar-menu">
            <li>
              <a
                className={`sidebar-item ${activeTab === "dashboard" ? "active" : ""}`}
                onClick={() => setActiveTab("dashboard")}
              >
                <Activity size={20} />
                <span>Live Feed</span>
              </a>
            </li>
            <li>
              <a
                className={`sidebar-item ${activeTab === "database" ? "active" : ""}`}
                onClick={() => setActiveTab("database")}
              >
                <Database size={20} />
                <span>Identity Database</span>
              </a>
            </li>
          </ul>
        </nav>
        
        {/* System Stats in Sidebar Bottom */}
        <div className="glass-panel" style={{ padding: "16px", fontSize: "0.85rem", marginTop: "auto" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "8px" }}>
            <Cpu size={16} className="text-glow-cyan" />
            <span style={{ fontWeight: 600 }}>System Status</span>
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", color: "var(--text-secondary)" }}>
            <span>Inference:</span>
            <span style={{ color: "var(--accent-cyan)", fontWeight: 500 }}>Active</span>
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", color: "var(--text-secondary)", marginTop: "4px" }}>
            <span>GPU Load:</span>
            <span>22%</span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="main-content">
        {activeTab === "dashboard" ? <Dashboard /> : <DatabaseExplorer />}
      </main>
    </div>
  );
}

export default App;
