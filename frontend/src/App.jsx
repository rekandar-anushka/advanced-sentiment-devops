
import { useState, useEffect } from "react";
import axios from "axios";
import {
  Activity, BrainCircuit, LayoutDashboard, MessageSquareText,
  History, Settings, Bell, Search, Sun, Moon, ArrowUpRight,
  Sparkles, Send, LoaderCircle, ThumbsUp, ThumbsDown,
  Minus, Zap, ShieldCheck, Clock3, ChevronRight, Trash2
} from "lucide-react";
import {
  ResponsiveContainer, PieChart, Pie, Cell, Tooltip,
  BarChart, Bar, XAxis, YAxis, CartesianGrid
} from "recharts";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const initialActivity = [
  { name: "Positive", value: 64, color: "#20c997" },
  { name: "Neutral", value: 21, color: "#f5b942" },
  { name: "Negative", value: 15, color: "#fa6680" }
];

const weeklyData = [
  { day: "Mon", positive: 42, neutral: 15, negative: 9 },
  { day: "Tue", positive: 55, neutral: 18, negative: 12 },
  { day: "Wed", positive: 48, neutral: 20, negative: 8 },
  { day: "Thu", positive: 68, neutral: 17, negative: 13 },
  { day: "Fri", positive: 58, neutral: 22, negative: 10 },
  { day: "Sat", positive: 76, neutral: 19, negative: 7 },
  { day: "Sun", positive: 64, neutral: 21, negative: 11 }
];

function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [review, setReview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [darkMode, setDarkMode] = useState(true);

  // Load saved prediction history from the MySQL-backed FastAPI endpoint.
  const fetchHistory = async () => {
    setHistoryLoading(true);
    setHistoryError("");

    try {
      const response = await axios.get(`${API_URL}/history`);

      if (response.data.error) {
        throw new Error(response.data.error);
      }

      setHistory(
        Array.isArray(response.data.history) ? response.data.history : []
      );
    } catch (err) {
      setHistoryError(
        err.response?.data?.detail ||
        err.message ||
        "Unable to load prediction history."
      );
    } finally {
      setHistoryLoading(false);
    }
  };

  // Fetch history when the dashboard first loads.
  useEffect(() => {
    fetchHistory();
  }, []);
  const deletePrediction = async (id) => {
  console.log("Deleting prediction:", id);

  const confirmed = window.confirm(
    "Are you sure you want to delete this prediction?"
  );

  if (!confirmed) return;

  try {
    const response = await axios.delete(
      `${API_URL}/history/${id}`
    );

    console.log("Delete response:", response.data);

    await fetchHistory();

    alert("Prediction deleted successfully!");
  } catch (error) {
    console.error("Delete error:", error);
    alert(
      error.response?.data?.detail ||
      error.message ||
      "Unable to delete prediction."
    );
  }
};

  const analyzeReview = async () => {
    if (!review.trim()) {
      setError("Please enter a customer review first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await axios.post(`${API_URL}/predict`, {
        text: review.trim()
      });

      if (response.data.error) {
        throw new Error(response.data.error);
      }

      setResult(response.data);
      await fetchHistory();
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        "Cannot connect to the API. Make sure your FastAPI backend is running."
      );
    } finally {
      setLoading(false);
    }
  };


  const sentimentIcon = (sentiment) => {
    if (sentiment === "Positive") return <ThumbsUp size={18} />;
    if (sentiment === "Negative") return <ThumbsDown size={18} />;
    return <Minus size={18} />;
  };

  const sentimentClass = (sentiment) =>
    sentiment?.toLowerCase() || "neutral";

  const navItems = [
    { name: "Overview", icon: LayoutDashboard },
    { name: "Analyze Review", icon: MessageSquareText },
    { name: "History", icon: History }
  ];

  return (
    <div className={darkMode ? "app dark" : "app light"}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><BrainCircuit size={25} /></div>
          <div>
            <h2>Sentiment<span>AI</span></h2>
            <small>INTELLIGENCE PLATFORM</small>
          </div>
        </div>

        <div className="workspace-label">WORKSPACE</div>

        <nav className="navigation">
          {navItems.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={`nav-item ${activePage === name ? "active" : ""}`}
              onClick={() => setActivePage(name)}
            >
              <Icon size={19} />
              <span>{name}</span>
              {activePage === name && <ChevronRight size={16} className="nav-arrow" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="model-card">
            <div className="model-top">
              <span className="online-dot" />
              <span>MODEL STATUS</span>
            </div>
            <h3>DistilBERT</h3>
            <p>3-class sentiment engine</p>
            <div className="model-footer">
              <ShieldCheck size={15} /> Model loaded
            </div>
          </div>

          <button className="nav-item settings-item"
            onClick={() => setDarkMode(!darkMode)}>
            <Settings size={18} />
            <span>Appearance</span>
          </button>

          <div className="profile">
            <div className="avatar">AI</div>
            <div className="profile-info">
              <strong>Admin Workspace</strong>
              <small>Local environment</small>
            </div>
            <Activity size={17} className="profile-status" />
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <ChevronRight size={15} />
            <strong>{activePage}</strong>
          </div>

          <div className="top-actions">
            <div className="system-status">
              <span className="online-dot" />
              API integration
            </div>
            <button className="icon-button" title="Toggle theme"
              onClick={() => setDarkMode(!darkMode)}>
              {darkMode ? <Sun size={19} /> : <Moon size={19} />}
            </button>
            <button className="icon-button" title="Notifications">
              <Bell size={19} />
            </button>
            <div className="top-avatar">A</div>
          </div>
        </header>

        <div className="page-container">
          {activePage === "Overview" && (
            <>
              <section className="welcome-section">
                <div>
                  <div className="eyebrow"><Sparkles size={15} /> AI-POWERED ANALYTICS</div>
                  <h1>Sentiment <span>Intelligence</span></h1>
                  <p>Understand customer emotions. Turn feedback into insights.</p>
                </div>
                <button className="primary-button"
                  onClick={() => setActivePage("Analyze Review")}>
                  <Sparkles size={17} /> Analyze a review
                  <ArrowUpRight size={17} />
                </button>
              </section>

              <section className="stats-grid">
                <StatCard icon={<MessageSquareText />} label="Reviews analyzed"
                  value={history.length.toString()} note="All saved predictions" color="purple" />
                <StatCard icon={<ThumbsUp />} label="Positive reviews"
                  value={history.filter(x => x.sentiment === "Positive").length.toString()}
                  note="All saved predictions" color="green" />
                <StatCard icon={<Activity />} label="Average confidence"
                  value={history.length
                    ? `${(history.reduce((sum, x) => sum + x.confidence, 0) / history.length).toFixed(1)}%`
                    : "—"}
                  note="Based on saved predictions" color="blue" />
                <StatCard icon={<Zap />} label="Model"
                  value="DistilBERT" note="3 sentiment classes" color="orange" />
              </section>

              <section className="dashboard-grid">
                <div className="panel chart-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Sentiment distribution</h3>
                      <p>Illustrative overview of sentiment categories</p>
                    </div>
                    <span className="tag">DEMO DATA</span>
                  </div>
                  <div className="distribution-content">
                    <div className="donut-wrap">
                      <ResponsiveContainer width="100%" height={230}>
                        <PieChart>
                          <Pie data={initialActivity} dataKey="value"
                            nameKey="name" innerRadius={68} outerRadius={91}
                            paddingAngle={5} stroke="none">
                            {initialActivity.map((entry) =>
                              <Cell key={entry.name} fill={entry.color} />
                            )}
                          </Pie>
                          <Tooltip />
                        </PieChart>
                      </ResponsiveContainer>
                      <div className="donut-center">
                        <strong>100%</strong>
                        <small>Sample</small>
                      </div>
                    </div>
                    <div className="legend-list">
                      {initialActivity.map((item) => (
                        <div className="legend-row" key={item.name}>
                          <span className="legend-dot" style={{ background: item.color }} />
                          <span>{item.name}</span>
                          <strong>{item.value}%</strong>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="panel chart-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Weekly sentiment activity</h3>
                      <p>Illustrative daily review distribution</p>
                    </div>
                    <span className="tag">DEMO DATA</span>
                  </div>
                  <div className="weekly-chart">
                    <ResponsiveContainer width="100%" height={260}>
                      <BarChart data={weeklyData} barGap={5}>
                        <CartesianGrid strokeDasharray="3 3" vertical={false}
                          stroke="var(--grid)" />
                        <XAxis dataKey="day" tickLine={false} axisLine={false}
                          tick={{ fill: "var(--muted)", fontSize: 12 }} />
                        <YAxis tickLine={false} axisLine={false}
                          tick={{ fill: "var(--muted)", fontSize: 12 }} />
                        <Tooltip />
                        <Bar dataKey="positive" stackId="a" fill="#20c997" radius={[0,0,0,0]} />
                        <Bar dataKey="neutral" stackId="a" fill="#f5b942" />
                        <Bar dataKey="negative" stackId="a" fill="#fa6680" radius={[4,4,0,0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </section>

              <section className="panel recent-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Recent predictions</h3>
                    <p>Your latest saved analysis results</p>
                  </div>
                  <button className="text-button" onClick={() => setActivePage("History")}>
                    View history <ArrowUpRight size={15} />
                  </button>
                </div>
                {history.length === 0 ? (
                  <EmptyState text="Your analyzed reviews will appear here." />
                ) : (
                  <HistoryTable history={history.slice(0, 4)}
                    sentimentClass={sentimentClass} sentimentIcon={sentimentIcon} />
                )}
              </section>
            </>
          )}

          {activePage === "Analyze Review" && (
            <>
              <section className="welcome-section">
                <div>
                  <div className="eyebrow"><BrainCircuit size={15} /> DISTILBERT ENGINE</div>
                  <h1>Review <span>Analyzer</span></h1>
                  <p>Enter customer feedback and let AI understand its sentiment.</p>
                </div>
              </section>

              <section className="analyzer-grid">
                <div className="panel analyzer-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Customer review</h3>
                      <p>Paste or type the review you want to analyze.</p>
                    </div>
                    <span className="tag">LIVE ANALYSIS</span>
                  </div>
                  <textarea
                    className="review-input"
                    placeholder="Example: The food was delicious, the staff were friendly and the overall experience was fantastic..."
                    value={review}
                    maxLength={5000}
                    onChange={(e) => setReview(e.target.value)}
                  />
                  <div className="input-footer">
                    <span>{review.length}/5000 characters</span>
                    <button className="clear-button" onClick={() => {
                      setReview(""); setResult(null); setError("");
                    }}>
                      <Trash2 size={14} /> Clear
                    </button>
                  </div>
                  {error && <div className="error-message">{error}</div>}
                  <button className="analyze-button" onClick={analyzeReview}
                    disabled={loading || !review.trim()}>
                    {loading
                      ? <><LoaderCircle className="spin" size={19} /> Analyzing review...</>
                      : <><Sparkles size={18} /> Analyze sentiment <Send size={17} /></>}
                  </button>
                  <div className="privacy-note">
                    <ShieldCheck size={15} /> Processed by your locally hosted AI model
                  </div>
                </div>

                <div className="panel result-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Analysis result</h3>
                      <p>AI prediction and confidence scores</p>
                    </div>
                    <span className="live-tag"><span /> LIVE</span>
                  </div>

                  {result ? (
                    <div className="result-content">
                      <div className={`sentiment-result ${sentimentClass(result.sentiment)}`}>
                        <div className="result-icon">{sentimentIcon(result.sentiment)}</div>
                        <div>
                          <small>PREDICTED SENTIMENT</small>
                          <h2>{result.sentiment}</h2>
                        </div>
                      </div>
                      <div className="confidence-block">
                        <div className="confidence-heading">
                          <span>Model confidence</span>
                          <strong>{result.confidence}%</strong>
                        </div>
                        <div className="confidence-track">
                          <div className={`confidence-fill ${sentimentClass(result.sentiment)}`}
                            style={{ width: `${result.confidence}%` }} />
                        </div>
                      </div>
                      <div className="probability-section">
                        <h4>Class probabilities</h4>
                        {["Positive", "Neutral", "Negative"].map((name) => (
                          <div className="probability-row" key={name}>
                            <div className="probability-label">
                              <span>{name}</span>
                              <strong>{result.probabilities[name]}%</strong>
                            </div>
                            <div className="probability-track">
                              <div className={`probability-fill ${name.toLowerCase()}`}
                                style={{ width: `${result.probabilities[name]}%` }} />
                            </div>
                          </div>
                        ))}
                      </div>
                      <div className="analyzed-review">
                        <small>ANALYZED TEXT</small>
                        <p>{result.review}</p>
                      </div>
                    </div>
                  ) : (
                    <div className="result-placeholder">
                      <div className="placeholder-icon"><BrainCircuit size={34} /></div>
                      <h3>Waiting for your review</h3>
                      <p>Your sentiment prediction, confidence score and class probabilities will appear here.</p>
                      <div className="placeholder-steps">
                        <span><span>1</span> Enter a review</span>
                        <span><span>2</span> Run AI analysis</span>
                        <span><span>3</span> Explore results</span>
                      </div>
                    </div>
                  )}
                </div>
              </section>
            </>
          )}

          {activePage === "History" && (
            <>
              <section className="welcome-section">
                <div>
                  <div className="eyebrow"><Clock3 size={15} /> YOUR ACTIVITY</div>
                  <h1>Prediction <span>History</span></h1>
                  <p>Review all sentiment predictions saved in your database.</p>
                </div>

              </section>
              <section className="panel recent-panel">
                {historyLoading ? (
                  <EmptyState text="Loading saved predictions..." />
                ) : historyError ? (
                  <div className="error-message">{historyError}</div>
                ) : history.length === 0 ? (
                  <EmptyState text="No saved predictions yet. Analyze a review to get started." />
                ) : (
                  <HistoryTable
                    history={history}
                    sentimentClass={sentimentClass}
                    sentimentIcon={sentimentIcon}
                    onDelete={deletePrediction}
                  />
                )}
              </section>
            </>
          )}

          <footer className="footer">
            <span>SentimentAI <span className="footer-dot">•</span> Powered by DistilBERT</span>
            <span>Local development environment</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

function StatCard({ icon, label, value, note, color }) {
  return (
    <div className="stat-card">
      <div className={`stat-icon ${color}`}>{icon}</div>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      <div className="stat-note">{note}</div>
    </div>
  );
}

function EmptyState({ text }) {
  return (
    <div className="empty-state">
      <div className="empty-icon"><Search size={23} /></div>
      <p>{text}</p>
    </div>
  );
}



function HistoryTable({ history, sentimentClass, sentimentIcon, onDelete }) {
  return (
    <div className="table-container">
      <table>
        <thead>
          <tr>
            <th>REVIEW</th>
            <th>SENTIMENT</th>
            <th>CONFIDENCE</th>
            <th>TIME</th>
            <th>ACTION</th>
          </tr>
        </thead>

        <tbody>
          {history.map((item) => (
            <tr key={item.id}>
              <td className="review-cell">{item.review}</td>

              <td>
                <span className={`sentiment-badge ${sentimentClass(item.sentiment)}`}>
                  {sentimentIcon(item.sentiment)}
                  {item.sentiment}
                </span>
              </td>

              <td>{Number(item.confidence).toFixed(2)}%</td>

              <td className="time-cell">
                {item.created_at
                  ? new Date(item.created_at.replace(" ", "T")).toLocaleString()
                  : item.time || "—"}
              </td>

              <td>
               <button
                  type="button"
                  className="delete-history-button"
                  onClick={() => {
                    console.log("Delete clicked, ID:", item.id);
                    onDelete(item.id);
                  }}
                  title="Delete prediction"
                >
                  <Trash2 size={16} />
              </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default App;
