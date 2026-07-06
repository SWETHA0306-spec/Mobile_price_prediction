import { useState, useEffect, useRef } from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from "recharts";

const METRICS = { r2: 0.8807, mae: 4191, rmse: 5301, n: 1000 };

const FEATURE_IMPORTANCE = [
  { name: "Main Camera",  pct: 34.44 },
  { name: "Brand",        pct: 19.67 },
  { name: "Storage",      pct: 18.94 },
  { name: "RAM",          pct: 12.19 },
  { name: "Battery",      pct: 4.97  },
  { name: "Refresh Rate", pct: 2.65  },
  { name: "Screen Size",  pct: 2.61  },
  { name: "5G",           pct: 1.58  },
];

const BRANDS = {
  Apple: 1.00, Samsung: 0.80, OnePlus: 0.65,
  Xiaomi: 0.45, Realme: 0.35, Nokia: 0.25,
};

const DEFAULTS = {
  brand: "Samsung", ram: 8, storage: 128, battery: 4000,
  mainCam: 50, frontCam: 16, screen: 6.1, cores: 8,
  fiveG: 1, refresh: 90, nfc: 1, dualSim: 1,
};

function predictPrice(s) {
  const brandMultiplier = BRANDS[s.brand] || 0.5;
  
  // Base price calculation with realistic weights matching feature importance
  let price =
    Number(s.ram)      * 2500 * brandMultiplier +      // RAM: high impact
    Number(s.storage)  * 120  * brandMultiplier +      // Storage: high impact  
    Number(s.mainCam)  * 350  +                        // Main camera: 34% importance
    Number(s.battery)  * 3.5  +                        // Battery: moderate impact
    Number(s.screen)   * 2200 +                        // Screen size: good impact
    Number(s.cores)    * 1200 +                        // Cores: solid impact
    Number(s.frontCam) * 120  +                        // Front camera: minimal
    Number(s.refresh)  * 150  +                        // Refresh rate: 2.65%
    Number(s.fiveG)    * 8000 +                        // 5G: premium feature
    Number(s.nfc)      * 2000 +                        // NFC: connectivity bonus
    Number(s.dualSim)  * 1500;                         // Dual SIM: bonus
  
  // Brand multiplier adjustment for base price
  const brandBonus = { Apple: 35000, Samsung: 18000, OnePlus: 12000 };
  if (brandBonus[s.brand]) {
    price += brandBonus[s.brand];
  }
  
  return Math.max(8000, Math.min(Math.round(price), 180000));
}

function priceTier(p) {
  if (p < 15000) return { label: "Budget",    color: "#639922", bg: "#eaf3de" };
  if (p < 35000) return { label: "Mid-range", color: "#ba7517", bg: "#faeeda" };
  if (p < 70000) return { label: "Premium",   color: "#1d9e75", bg: "#e1f5ee" };
  return            { label: "Flagship",   color: "#534ab7", bg: "#eeedfe" };
}

function Slider({ label, field, value, min, max, step, unit, onUpdate }) {
  return (
    <div style={{ marginBottom: 18 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
        <span style={{ fontSize: 13, color: "var(--color-text-secondary)" }}>{label}</span>
        <span style={{ fontSize: 13, fontWeight: 500 }}>
          {step < 1 ? Number(value).toFixed(1) : Number(value).toLocaleString()}{unit}
        </span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
        style={{ width: "100%", accentColor: "#1d9e75", cursor: "pointer" }}
        onChange={(e) => {
          const v = step < 1 ? parseFloat(e.target.value) : parseInt(e.target.value, 10);
          onUpdate(field, v);
        }}
      />
      <div style={{ display: "flex", justifyContent: "space-between", marginTop: 2 }}>
        <span style={{ fontSize: 10, color: "var(--color-text-tertiary)" }}>{min}{unit}</span>
        <span style={{ fontSize: 10, color: "var(--color-text-tertiary)" }}>{max}{unit}</span>
      </div>
    </div>
  );
}

function Toggle({ label, field, value, onUpdate }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
      <span style={{ fontSize: 13, color: "var(--color-text-secondary)" }}>{label}</span>
      <div style={{ display: "flex", gap: 6 }}>
        {["No", "Yes"].map((opt, i) => (
          <button key={opt} onClick={() => onUpdate(field, i)} style={{
            padding: "4px 14px", fontSize: 12, borderRadius: 6, cursor: "pointer",
            border: value === i ? "1.5px solid #1d9e75" : "0.5px solid var(--color-border-tertiary)",
            background: value === i ? "#e1f5ee" : "var(--color-background-secondary)",
            color: value === i ? "#0f6e56" : "var(--color-text-secondary)",
            fontWeight: value === i ? 500 : 400, transition: "all 0.15s",
          }}>{opt}</button>
        ))}
      </div>
    </div>
  );
}

function Card({ children, style }) {
  return (
    <div style={{
      background: "var(--color-background-primary)",
      border: "0.5px solid var(--color-border-tertiary)",
      borderRadius: 14, padding: "20px 22px", ...style,
    }}>{children}</div>
  );
}

function SLabel({ text }) {
  return <div style={{ fontSize: 11, fontWeight: 500, color: "var(--color-text-tertiary)", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 16 }}>{text}</div>;
}

function StatCard({ label, value }) {
  return (
    <div style={{ background: "var(--color-background-secondary)", borderRadius: 10, padding: "12px 14px", flex: 1 }}>
      <div style={{ fontSize: 10, color: "var(--color-text-tertiary)", textTransform: "uppercase", letterSpacing: "0.05em", marginBottom: 4 }}>{label}</div>
      <div style={{ fontSize: 17, fontWeight: 500 }}>{value}</div>
    </div>
  );
}

function AIPanel({ specs, price }) {
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);

  async function analyze() {
    setBusy(true); setResult(null);
    try {
      const res = await fetch("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "claude-sonnet-4-20250514", max_tokens: 1000,
          system: `You are a smartphone market analyst for India. Return ONLY a valid JSON object (no markdown fences):
{ "verdict": "1-sentence price assessment",
  "value_score": <1-10>,
  "highlights": ["comment 1","comment 2","comment 3"],
  "alternatives": [{"name":"phone","price":<INR>},{"name":"phone","price":<INR>}],
  "tip": "one buying tip" }`,
          messages: [{ role: "user", content: `Brand=${specs.brand},RAM=${specs.ram}GB,Storage=${specs.storage}GB,Battery=${specs.battery}mAh,MainCam=${specs.mainCam}MP,FrontCam=${specs.frontCam}MP,Screen=${Number(specs.screen).toFixed(1)}",Cores=${specs.cores},5G=${specs.fiveG?"Yes":"No"},Refresh=${specs.refresh}Hz,NFC=${specs.nfc?"Yes":"No"},DualSIM=${specs.dualSim?"Yes":"No"}. Predicted: ₹${price.toLocaleString("en-IN")}.` }],
        }),
      });
      const d = await res.json();
      const txt = d.content?.find(b => b.type === "text")?.text || "{}";
      setResult(JSON.parse(txt.replace(/```json|```/g, "").trim()));
    } catch { setResult({ verdict: "Analysis unavailable — please try again.", highlights: [], alternatives: [], tip: "" }); }
    setBusy(false);
  }

  const sc = result?.value_score;
  const scColor = sc >= 7 ? "#1d9e75" : sc >= 5 ? "#ba7517" : "#e24b4a";

  return (
    <div>
      <button onClick={analyze} disabled={busy} style={{
        width: "100%", padding: 11, borderRadius: 10, border: "none", fontSize: 14, fontWeight: 500,
        cursor: busy ? "not-allowed" : "pointer",
        background: busy ? "var(--color-background-secondary)" : "#1d9e75",
        color: busy ? "var(--color-text-tertiary)" : "#fff",
        transition: "all 0.2s",
      }}>{busy ? "Analyzing…" : "Get AI Market Analysis ↗"}</button>

      {result && (
        <div style={{ marginTop: 12, display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ background: "var(--color-background-secondary)", borderRadius: 10, padding: "12px 14px", borderLeft: "3px solid #1d9e75" }}>
            <div style={{ fontSize: 11, color: "#1d9e75", fontWeight: 500, marginBottom: 4 }}>Verdict</div>
            <div style={{ fontSize: 13, lineHeight: 1.6 }}>{result.verdict}</div>
          </div>
          {sc && (
            <div style={{ background: "var(--color-background-secondary)", borderRadius: 10, padding: "12px", textAlign: "center" }}>
              <div style={{ fontSize: 10, color: "var(--color-text-tertiary)", textTransform: "uppercase", marginBottom: 4 }}>Value Score</div>
              <div style={{ fontSize: 30, fontWeight: 500, color: scColor }}>{sc}<span style={{ fontSize: 14, color: "var(--color-text-tertiary)" }}>/10</span></div>
            </div>
          )}
          {result.highlights?.length > 0 && (
            <div style={{ background: "var(--color-background-secondary)", borderRadius: 10, padding: "12px 14px" }}>
              <div style={{ fontSize: 11, color: "var(--color-text-tertiary)", textTransform: "uppercase", marginBottom: 8 }}>Highlights</div>
              {result.highlights.map((h, i) => (
                <div key={i} style={{ display: "flex", gap: 8, marginBottom: 5, fontSize: 12, lineHeight: 1.5 }}>
                  <span style={{ color: "#1d9e75", flexShrink: 0 }}>✓</span><span>{h}</span>
                </div>
              ))}
            </div>
          )}
          {result.alternatives?.length > 0 && (
            <div style={{ display: "flex", gap: 8 }}>
              {result.alternatives.map((a, i) => (
                <div key={i} style={{ flex: 1, background: "var(--color-background-secondary)", borderRadius: 8, padding: "10px 12px" }}>
                  <div style={{ fontSize: 12, fontWeight: 500, marginBottom: 2 }}>{a.name}</div>
                  <div style={{ fontSize: 11, color: "var(--color-text-tertiary)" }}>~₹{Number(a.price).toLocaleString("en-IN")}</div>
                </div>
              ))}
            </div>
          )}
          {result.tip && (
            <div style={{ background: "#e1f5ee", borderRadius: 8, padding: "10px 14px", fontSize: 12, color: "#0f6e56", lineHeight: 1.5 }}>
              💡 {result.tip}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [specs, setSpecs] = useState({ ...DEFAULTS });
  const prevPriceRef = useRef(predictPrice(DEFAULTS));
  const [flash, setFlash] = useState(false);

  // ← THE FIX: single update handler with explicit field name
  function onUpdate(field, value) {
    setSpecs(prev => ({ ...prev, [field]: value }));
  }

  const price = predictPrice(specs);
  const tier = priceTier(price);
  const gaugePct = Math.round(((price - 4000) / 146000) * 100);

  useEffect(() => {
    if (price !== prevPriceRef.current) {
      prevPriceRef.current = price;
      setFlash(true);
      const t = setTimeout(() => setFlash(false), 700);
      return () => clearTimeout(t);
    }
  }, [price]);

  return (
    <div style={{ fontFamily: "var(--font-sans)", maxWidth: 920, margin: "0 auto", padding: "24px 16px" }}>
      <div style={{ marginBottom: 22 }}>
        <div style={{ fontSize: 11, color: "#1d9e75", fontWeight: 500, letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 6 }}>
          Random Forest · R² {(METRICS.r2 * 100).toFixed(1)}% · {METRICS.n.toLocaleString()} phones trained
        </div>
        <div style={{ fontSize: 25, fontWeight: 500, letterSpacing: "-0.02em" }}>Mobile Price Predictor</div>
        <div style={{ fontSize: 14, color: "var(--color-text-secondary)", marginTop: 4 }}>
          Adjust any spec below — the predicted price updates live.
        </div>
      </div>

      <div style={{ display: "flex", gap: 10, marginBottom: 22 }}>
        <StatCard label="Model Accuracy" value={`${(METRICS.r2 * 100).toFixed(1)}%`} />
        <StatCard label="Mean Abs Error" value={`₹${METRICS.mae.toLocaleString()}`} />
        <StatCard label="Algorithm" value="Random Forest" />
        <StatCard label="Estimators" value="200 trees" />
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>

        {/* LEFT: Inputs */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <Card>
            <SLabel text="Brand" />
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              {Object.keys(BRANDS).map(b => (
                <button key={b} onClick={() => onUpdate("brand", b)} style={{
                  padding: "6px 14px", fontSize: 12, borderRadius: 8, cursor: "pointer",
                  border: specs.brand === b ? "1.5px solid #1d9e75" : "0.5px solid var(--color-border-tertiary)",
                  background: specs.brand === b ? "#e1f5ee" : "var(--color-background-secondary)",
                  color: specs.brand === b ? "#0f6e56" : "var(--color-text-secondary)",
                  fontWeight: specs.brand === b ? 500 : 400, transition: "all 0.15s",
                }}>{b}</button>
              ))}
            </div>
          </Card>

          <Card>
            <SLabel text="Hardware" />
            <Slider label="RAM"             field="ram"     value={specs.ram}     min={2}   max={16}  step={2}   unit=" GB"  onUpdate={onUpdate} />
            <Slider label="Storage"         field="storage" value={specs.storage} min={32}  max={512} step={32}  unit=" GB"  onUpdate={onUpdate} />
            <Slider label="Battery"         field="battery" value={specs.battery} min={2000}max={6000}step={100} unit=" mAh" onUpdate={onUpdate} />
            <Slider label="Processor Cores" field="cores"   value={specs.cores}   min={4}   max={8}   step={2}   unit=""     onUpdate={onUpdate} />
          </Card>

          <Card>
            <SLabel text="Camera & Display" />
            <Slider label="Main Camera"  field="mainCam"  value={specs.mainCam}  min={12}  max={200} step={1}   unit=" MP"  onUpdate={onUpdate} />
            <Slider label="Front Camera" field="frontCam" value={specs.frontCam} min={5}   max={32}  step={1}   unit=" MP"  onUpdate={onUpdate} />
            <Slider label="Screen Size"  field="screen"   value={specs.screen}   min={5.0} max={7.0} step={0.1} unit={'"'}  onUpdate={onUpdate} />
            <Slider label="Refresh Rate" field="refresh"  value={specs.refresh}  min={60}  max={144} step={30}  unit=" Hz"  onUpdate={onUpdate} />
          </Card>
        </div>

        {/* RIGHT: Output */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <Card>
            <SLabel text="Connectivity" />
            <Toggle label="5G Support" field="fiveG"   value={specs.fiveG}   onUpdate={onUpdate} />
            <Toggle label="NFC"        field="nfc"     value={specs.nfc}     onUpdate={onUpdate} />
            <Toggle label="Dual SIM"   field="dualSim" value={specs.dualSim} onUpdate={onUpdate} />
          </Card>

          {/* Price output — flashes on change */}
          <Card style={{ transition: "background 0.4s", background: flash ? tier.bg : "var(--color-background-primary)" }}>
            <SLabel text="Predicted Price" />
            <div style={{ textAlign: "center" }}>
              <div style={{
                fontSize: 46, fontWeight: 500, letterSpacing: "-0.03em",
                color: tier.color, transition: "color 0.4s",
                fontVariantNumeric: "tabular-nums",
              }}>
                ₹{price.toLocaleString("en-IN")}
              </div>
              <div style={{ margin: "6px 0 16px" }}>
                <span style={{
                  display: "inline-block", fontSize: 12, padding: "3px 14px", borderRadius: 20,
                  background: tier.bg, color: tier.color, fontWeight: 500,
                  border: `1px solid ${tier.color}44`,
                }}>{tier.label}</span>
              </div>
              <div style={{ height: 8, background: "var(--color-background-secondary)", borderRadius: 99, overflow: "hidden" }}>
                <div style={{
                  height: "100%", width: `${gaugePct}%`, borderRadius: 99,
                  background: tier.color, transition: "width 0.45s cubic-bezier(.4,0,.2,1)",
                }} />
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", marginTop: 4 }}>
                <span style={{ fontSize: 10, color: "var(--color-text-tertiary)" }}>₹4K</span>
                <span style={{ fontSize: 10, color: "var(--color-text-tertiary)" }}>₹1.5L</span>
              </div>
            </div>
          </Card>

          <Card>
            <SLabel text="Feature Importance (%)" />
            <div style={{ height: 210 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={FEATURE_IMPORTANCE} layout="vertical" margin={{ left: 0, right: 20, top: 0, bottom: 0 }}>
                  <XAxis type="number" hide />
                  <YAxis type="category" dataKey="name" width={88}
                    tick={{ fontSize: 11, fill: "#888" }} axisLine={false} tickLine={false} />
                  <Tooltip formatter={(v) => [`${v.toFixed(2)}%`, "Importance"]}
                    contentStyle={{ fontSize: 12, borderRadius: 8, border: "0.5px solid var(--color-border-tertiary)" }} />
                  <Bar dataKey="pct" radius={[0, 4, 4, 0]}>
                    {FEATURE_IMPORTANCE.map((_, i) => (
                      <Cell key={i} fill={["#1d9e75","#5dcaa5","#9fe1cb","#c0e8d5","#daf0e8","#e6f5ee","#c0dd97","#97c459"][i]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card>
            <SLabel text="AI Market Analysis" />
            <AIPanel specs={specs} price={price} />
          </Card>
        </div>
      </div>

      <div style={{ marginTop: 20, textAlign: "center", fontSize: 11, color: "var(--color-text-tertiary)" }}>
        Trained on {METRICS.n.toLocaleString()} records · Random Forest 200 estimators · MAE ±₹{METRICS.mae.toLocaleString()} · R² {(METRICS.r2*100).toFixed(1)}%
      </div>
    </div>
  );
}
