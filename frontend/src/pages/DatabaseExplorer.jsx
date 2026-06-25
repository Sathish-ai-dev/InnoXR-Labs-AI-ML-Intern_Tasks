import React, { useState, useEffect } from "react";
import { Search, Calendar, MapPin, Eye, Clock, ArrowRight, User } from "lucide-react";

function DatabaseExplorer() {
  const [persons, setPersons] = useState([]);
  const [loading, setLoading] = useState(true);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedPerson, setSelectedPerson] = useState(null);
  const [personDetails, setPersonDetails] = useState(null);
  const [loadingDetails, setLoadingDetails] = useState(false);

  // Fetch all registered persons
  const fetchPersons = async () => {
    setLoading(true);
    try {
      const response = await fetch("http://localhost:8000/api/v1/persons");
      const data = await response.json();
      setPersons(data.persons || []);
    } catch (err) {
      console.error("Error fetching database persons:", err);
    } finally {
      setLoading(false);
    }
  };

  // Fetch details when a person is clicked
  const fetchDetails = async (personId) => {
    setLoadingDetails(true);
    setSelectedPerson(personId);
    try {
      const response = await fetch(`http://localhost:8000/api/v1/person/${personId}`);
      const data = await response.json();
      setPersonDetails(data);
    } catch (err) {
      console.error("Error fetching details for person:", personId, err);
      setPersonDetails(null);
    } finally {
      setLoadingDetails(false);
    }
  };

  useEffect(() => {
    fetchPersons();
  }, []);

  // Filter persons list based on search query
  const filteredPersons = persons.filter((p) => {
    const term = searchQuery.toLowerCase();
    return (
      p.person_id.toLowerCase().includes(term) ||
      (p.dress_color && p.dress_color.toLowerCase().includes(term)) ||
      (p.body_type && p.body_type.toLowerCase().includes(term)) ||
      (p.gender && p.gender.toLowerCase().includes(term))
    );
  });

  const formatDate = (isoString) => {
    if (!isoString) return "";
    const date = new Date(isoString);
    return `${date.toLocaleDateString()} ${date.toLocaleTimeString()}`;
  };

  return (
    <div>
      {/* Page Header */}
      <div className="header">
        <div>
          <h1 style={{ fontSize: "2rem", fontWeight: 800, letterSpacing: "-0.5px" }}>Identity Registry</h1>
          <p style={{ color: "var(--text-secondary)", marginTop: "4px" }}>
            Search, filter, and inspect registered identities and their re-identification history.
          </p>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 400px", gap: "24px" }}>
        
        {/* Left Side: Table & Search */}
        <div className="glass-panel" style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
          
          {/* Search bar */}
          <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
            <Search size={18} style={{ position: "absolute", left: "14px", color: "var(--text-muted)" }} />
            <input
              type="text"
              placeholder="Search by Person ID, dress color, body type..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{
                width: "100%",
                padding: "12px 12px 12px 42px",
                borderRadius: "8px",
                border: "1px solid var(--border-color)",
                backgroundColor: "rgba(255,255,255,0.02)",
                color: "var(--text-primary)",
                outline: "none"
              }}
            />
          </div>

          {/* Database Grid Table */}
          <div className="table-container" style={{ flexGrow: 1, minHeight: "400px" }}>
            {loading ? (
              <div style={{ padding: "40px", textAlign: "center", color: "var(--text-muted)" }}>
                Loading identity registry...
              </div>
            ) : filteredPersons.length > 0 ? (
              <table className="custom-table">
                <thead>
                  <tr>
                    <th>Person ID</th>
                    <th>Dress Color</th>
                    <th>Body Type</th>
                    <th>Gender</th>
                    <th>Height (Est)</th>
                    <th>First Seen</th>
                    <th>Last Seen</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredPersons.map((person) => (
                    <tr
                      key={person.person_id}
                      onClick={() => fetchDetails(person.person_id)}
                      style={{
                        cursor: "pointer",
                        backgroundColor: selectedPerson === person.person_id ? "rgba(0, 242, 254, 0.03)" : "transparent"
                      }}
                    >
                      <td style={{ fontWeight: 700, color: "var(--accent-cyan)" }}>{person.person_id}</td>
                      <td>{person.dress_color || "Unknown"}</td>
                      <td>{person.body_type || "Unknown"}</td>
                      <td style={{ color: person.gender === "Male" ? "#4fc3f7" : person.gender === "Female" ? "#f48fb1" : "var(--text-secondary)" }}>
                        {person.gender === "Male" ? "♂ Male" : person.gender === "Female" ? "♀ Female" : "Unknown"}
                      </td>
                      <td>{person.height ? `${person.height} cm` : "Unknown"}</td>
                      <td style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                        {formatDate(person.first_seen)}
                      </td>
                      <td style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                        {formatDate(person.last_seen)}
                      </td>
                      <td>
                        <button
                          style={{
                            background: "none",
                            border: "none",
                            color: "var(--accent-cyan)",
                            cursor: "pointer",
                            display: "flex",
                            alignItems: "center"
                          }}
                        >
                          <Eye size={16} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div style={{ padding: "40px", textAlign: "center", color: "var(--text-muted)" }}>
                No registered identities match your query.
              </div>
            )}
          </div>
        </div>

        {/* Right Side: Detailed Identity Inspector Panel */}
        <div className="glass-panel" style={{ display: "flex", flexDirection: "column", height: "calc(100vh - 120px)" }}>
          <h3 style={{ fontSize: "1.1rem", fontWeight: 700, marginBottom: "20px", display: "flex", alignItems: "center", gap: "8px" }}>
            <User size={18} className="text-glow-cyan" />
            <span>Identity Inspector</span>
          </h3>

          {!selectedPerson ? (
            <div style={{ flexGrow: 1, display: "flex", alignItems: "center", justifyContent: "center", color: "var(--text-muted)", textAlign: "center", padding: "20px" }}>
              <div>
                <User size={48} style={{ opacity: 0.15, marginBottom: "16px", margin: "0 auto" }} />
                <p>No identity selected</p>
                <p style={{ fontSize: "0.8rem", marginTop: "4px" }}>Select a person from the registry list to inspect their profiles and trace history.</p>
              </div>
            </div>
          ) : loadingDetails ? (
            <div style={{ flexGrow: 1, display: "flex", alignItems: "center", justifyContent: "center", color: "var(--text-muted)" }}>
              Retrieving profile details...
            </div>
          ) : personDetails ? (
            <div style={{ display: "flex", flexDirection: "column", gap: "24px", overflowY: "auto", flexGrow: 1 }}>
              
              {/* Header Profile Badge */}
              <div style={{ display: "flex", alignItems: "center", gap: "16px", background: "rgba(255,255,255,0.01)", padding: "16px", borderRadius: "12px", border: "1px solid var(--border-color)" }}>
                <div style={{ width: "48px", height: "48px", borderRadius: "50%", background: "linear-gradient(135deg, var(--accent-cyan) 0%, var(--accent-purple) 100%)", display: "flex", alignItems: "center", justifyContent: "center", color: "#020617", fontWeight: 800, fontSize: "1.2rem" }}>
                  {personDetails.person_id.substring(0, 2)}
                </div>
                <div>
                  <h4 style={{ fontSize: "1.2rem", fontWeight: 800 }}>{personDetails.person_id}</h4>
                  <span style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>Persistent Registry ID</span>
                </div>
              </div>

              {/* Attributes Profile Card */}
              <div>
                <h5 style={{ fontSize: "0.85rem", textTransform: "uppercase", color: "var(--text-muted)", letterSpacing: "0.5px", marginBottom: "10px" }}>Physical Attributes</h5>
                <div className="attributes-grid" style={{ gridTemplateColumns: "1fr 1fr" }}>
                  <div className="attribute-card">
                    <span className="attribute-title">Dress Color</span>
                    <span className="attribute-value">{personDetails.dress_color || "Unknown"}</span>
                  </div>
                  <div className="attribute-card">
                    <span className="attribute-title">Body Type</span>
                    <span className="attribute-value">{personDetails.body_type || "Unknown"}</span>
                  </div>
                  <div className="attribute-card">
                    <span className="attribute-title">Gender</span>
                    <span className="attribute-value" style={{
                      color: personDetails.gender === "Male" ? "#4fc3f7" : personDetails.gender === "Female" ? "#f48fb1" : "var(--text-secondary)"
                    }}>
                      {personDetails.gender === "Male" ? "♂ Male" : personDetails.gender === "Female" ? "♀ Female" : "Unknown"}
                    </span>
                  </div>
                  <div className="attribute-card">
                    <span className="attribute-title">Estimated Height</span>
                    <span className="attribute-value">{personDetails.height ? `${personDetails.height} cm` : "Unknown"}</span>
                  </div>
                  <div className="attribute-card">
                    <span className="attribute-title">ReID Model</span>
                    <span className="attribute-value" style={{ color: "var(--accent-neon-green)" }}>OSNet</span>
                  </div>
                </div>
              </div>

              {/* Time stats */}
              <div>
                <h5 style={{ fontSize: "0.85rem", textTransform: "uppercase", color: "var(--text-muted)", letterSpacing: "0.5px", marginBottom: "10px" }}>Observation Windows</h5>
                <div style={{ display: "flex", flexDirection: "column", gap: "8px", background: "rgba(255,255,255,0.01)", padding: "12px", borderRadius: "8px", border: "1px solid var(--border-color)", fontSize: "0.85rem" }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span style={{ color: "var(--text-secondary)" }}>First Registered:</span>
                    <span style={{ fontWeight: 600 }}>{formatDate(personDetails.first_seen)}</span>
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span style={{ color: "var(--text-secondary)" }}>Last Observed:</span>
                    <span style={{ fontWeight: 600 }}>{formatDate(personDetails.last_seen)}</span>
                  </div>
                </div>
              </div>

              {/* Historical Tracking Timeline */}
              <div style={{ flexGrow: 1, display: "flex", flexDirection: "column" }}>
                <h5 style={{ fontSize: "0.85rem", textTransform: "uppercase", color: "var(--text-muted)", letterSpacing: "0.5px", marginBottom: "12px" }}>Activity Timeline</h5>
                <div style={{ flexGrow: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: "12px" }}>
                  {personDetails.history && personDetails.history.length > 0 ? (
                    personDetails.history.map((event, idx) => (
                      <div
                        key={idx}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: "12px",
                          fontSize: "0.85rem",
                          borderLeft: "2px solid var(--accent-cyan)",
                          paddingLeft: "12px",
                          marginLeft: "6px"
                        }}
                      >
                        <Clock size={14} style={{ color: "var(--accent-cyan)" }} />
                        <div style={{ flexGrow: 1 }}>
                          <span style={{ fontWeight: 600 }}>Camera: {event.camera_id}</span>
                          <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>
                            {formatDate(event.timestamp)}
                          </div>
                        </div>
                      </div>
                    ))
                  ) : (
                    <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", textAlign: "center", marginTop: "20px" }}>
                      No activity events found in logs
                    </div>
                  )}
                </div>
              </div>

            </div>
          ) : (
            <div style={{ padding: "20px", textAlign: "center", color: "var(--text-muted)" }}>
              Failed to load profile details.
            </div>
          )}
        </div>

      </div>
    </div>
  );
}

export default DatabaseExplorer;
