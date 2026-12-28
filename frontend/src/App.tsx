import { RotateCcw } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { ForceStepper } from "./ForceStepper";
import type { HumanState, ModelName, ScenarioId, Test } from "./messages";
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
  const [forcePercent, setForcePercent] = useState(60);
  const [slowMotion, setSlowMotion] = useState(false);
  const { connection, scenario, humans, results, test, error, send } = useSimulation(viewer);
  const isOpen = connection === "open";
  const force = forcePercent / 100;
  const isShown = (item: Test) => item.scenario === scenario && item.force === force;

  const run = (nextModel: ModelName, nextScenario: ScenarioId) => {
    setModel(nextModel);
    send({ type: "run", model: nextModel, scenario: nextScenario, force });
  };

  const reset = useCallback(() => send({ type: "reset", force }), [send, force]);
  useShortcut("r", reset);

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
        results={results.filter(isShown)}
        testing={test?.isRunning && isShown(test) ? test.model : undefined}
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
          <div className="setting">
            Impact force
            <ForceStepper value={forcePercent} onChange={setForcePercent} />
          </div>
          <label className="setting">
            Slow motion
            <input
              type="checkbox"
              role="switch"
              checked={slowMotion}
              onChange={(event) => setSlowMotion(event.target.checked)}
            />
          </label>
          <button
            type="button"
            className="reset"
            title="Reset (R)"
            aria-label="Reset"
            aria-keyshortcuts="R"
            disabled={!isOpen}
            onClick={reset}
          >
            <RotateCcw />
            <kbd>R</kbd>
          </button>
        </div>
      </section>
    </main>
  );
}

/** Runs the action when the user presses the key alone, outside a text input. */
function useShortcut(key: string, action: () => void) {
  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      const { target } = event;
      const isTyping = target instanceof HTMLInputElement && target.type === "text";
      const hasModifier = event.ctrlKey || event.metaKey || event.altKey;
      if (event.key.toLowerCase() !== key || isTyping || hasModifier || event.repeat) return;
      action();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [key, action]);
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
