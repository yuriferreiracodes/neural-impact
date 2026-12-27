import type { ModelName, ResultMessage } from "./messages";

const MODELS: { name: ModelName; size: string }[] = [
  { name: "S-1", size: "25M parameters" },
  { name: "M-1", size: "288M parameters" },
];

interface Props {
  selected: ModelName;
  /** Results for the current scenario and force. */
  results: ResultMessage[];
  /** The model that runs this same scenario and force now. */
  testing: ModelName | undefined;
  disabled: boolean;
  onSelect: (name: ModelName) => void;
}

/** Choose the AI model and compare how each one did in the same test. */
export function ModelPicker({ selected, results, testing, disabled, onSelect }: Props) {
  return (
    <section className="models" aria-label="AI model">
      <h2>AI model</h2>
      {MODELS.map(({ name, size }) => (
        <button
          key={name}
          type="button"
          aria-pressed={selected === name}
          disabled={disabled}
          onClick={() => onSelect(name)}
        >
          <strong>{name}</strong>
          <small>{size}</small>
          {testing === name ? (
            <span className="result">Testing…</span>
          ) : (
            <ModelResult result={results.find((result) => result.model === name)} />
          )}
        </button>
      ))}
    </section>
  );
}

function ModelResult({ result }: { result: ResultMessage | undefined }) {
  if (!result) return <span className="result">Click to test</span>;
  return (
    <span className="result">
      <b>{describe(result)}</b>
      <span>Shake {result.shake.toFixed(0)}</span>
    </span>
  );
}

function describe({ fell, recovered, recovery_seconds }: ResultMessage): string {
  if (!recovered) return "Did not recover";
  if (fell) return `Fell, up in ${recovery_seconds.toFixed(1)} s`;
  return "Did not fall";
}
