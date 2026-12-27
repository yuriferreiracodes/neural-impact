import { useEffect, useRef, useState } from "react";
import type { HumanState, ModelName, ScenarioId } from "./messages";
import { ModelPicker } from "./ModelPicker";
import { useSimulation, type Connection } from "./useSimulation";
import { Viewer } from "./viewer";

const SCENARIOS: { id: ScenarioId; label: string }[] = [
  { id: "falling_box", label: "Falling Box" },
  { id: "human_collision", label: "Human Collision" },
  { id: "push", label: "Push" },
  { id: "stair_fall", label: "Stair Fall" },
  { id: "ball_impact", label: "Ball Impact" },
  { id: "wrecking_ball", label: "Wrecking Ball" },
  { id: "rolling_log", label: "Rolling Log" },
];

const CONNECTION_LABELS: Record<Connection, string> = {
  connecting: "Connecting…",
  open: "Live",
  closed: "Offline. Trying again…",
};

export function App() {
  const containerRef = useRef<HTMLDivElement>(null);
  const [viewer, setViewer] = useState<Viewer | null>(null);
  const [model, setModel] = useState<ModelName>("S-1");
  const [force, setForce] = useState(60);
  const [slowMotion, setSlowMotion] = useState(false);
  const { connection, scenario, humans, results, error, send } = useSimulation(viewer);
  const isOpen = connection === "open";

  const run = (nextModel: ModelName, nextScenario: ScenarioId) => {
    setModel(nextModel);
    send({ type: "run", model: nextModel, scenario: nextScenario, force: force / 100 });
  };

  useEffect(() => {
    if (!containerRef.current) return;
    const newViewer = new Viewer(containerRef.current);
    setViewer(newViewer);
    return () => newViewer.dispose();
  }, []);

  // Send it again after a new connection, because the server starts at normal speed.
  useEffect(() => {
    if (isOpen) send({ type: "slow_motion", enabled: slowMotion });
  }, [isOpen, slowMotion, send]);

  return (
    <main>
      <div className="viewport" ref={containerRef} />

      <header>
        <h1>Neural Impact</h1>
        <p className={`connection ${connection}`} role="status">
          {CONNECTION_LABELS[connection]}
        </p>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
      </header>

      <aside aria-label="Humans">
        {humans.map((human, index) => (
          <HumanCard key={index} index={index} human={human} />
        ))}
      </aside>

      <ModelPicker
        selected={model}
        results={results.filter(
          (result) => result.scenario === scenario && result.force === force / 100,
        )}
        disabled={!isOpen || !scenario}
        onSelect={(name) => scenario && run(name, scenario)}
      />

      <section className="panel" aria-label="Controls">
        <div className="scenarios">
          {SCENARIOS.map(({ id, label }) => (
            <button
              key={id}
              type="button"
              aria-pressed={scenario === id}
              disabled={!isOpen}
              onClick={() => run(model, id)}
            >
              {label}
            </button>
          ))}
        </div>
        <div className="settings">
          <label className="force">
            Impact force
            <input
              type="range"
              min={0}
              max={100}
              value={force}
              onChange={(event) => setForce(Number(event.target.value))}
            />
            <output>{force}%</output>
          </label>
          <label className="slow-motion">
            <input
              type="checkbox"
              checked={slowMotion}
              onChange={(event) => setSlowMotion(event.target.checked)}
            />
            Slow motion
          </label>
          <button
            type="button"
            disabled={!isOpen}
            onClick={() => send({ type: "reset", force: force / 100 })}
          >
            Reset
          </button>
        </div>
      </section>
    </main>
  );
}

function HumanCard({ index, human }: { index: number; human: HumanState }) {
  const strength = Math.round(human.strength * 100);
  return (
    <div className={`human human-${index}`}>
      <strong>{human.status}</strong>
      <label>
        Muscle strength
        <meter min={0} max={100} value={strength} />
      </label>
    </div>
  );
}
