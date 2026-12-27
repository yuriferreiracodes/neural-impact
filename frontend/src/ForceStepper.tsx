import { Minus, Plus } from "lucide-react";
import {
  useEffect,
  useRef,
  useState,
  type Dispatch,
  type KeyboardEvent,
  type ReactNode,
  type SetStateAction,
} from "react";

const STEP = 5;
const HOLD_DELAY_MS = 400;
const HOLD_REPEAT_MS = 80;

const clamp = (value: number) => Math.min(100, Math.max(0, value));

interface Props {
  /** From 0 to 100. */
  value: number;
  onChange: Dispatch<SetStateAction<number>>;
}

export function ForceStepper({ value, onChange }: Props) {
  // The text while the user types. It can be empty or too big.
  const [draft, setDraft] = useState<string | null>(null);

  const step = (change: number) => {
    setDraft(null);
    onChange((old) => clamp(old + change));
  };

  const type = (text: string) => {
    const digits = text.replace(/\D/g, "");
    setDraft(digits);
    if (digits) onChange(clamp(Number(digits)));
  };

  const handleKey = (event: KeyboardEvent) => {
    if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
    event.preventDefault();
    step(event.key === "ArrowUp" ? STEP : -STEP);
  };

  return (
    <div className="stepper" role="group" aria-label="Impact force" onKeyDown={handleKey}>
      <StepButton label="Less force" atLimit={value === 0} onStep={() => step(-STEP)}>
        <Minus />
      </StepButton>
      <label>
        <input
          inputMode="numeric"
          maxLength={3}
          role="spinbutton"
          aria-label="Impact force in percent"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={value}
          value={draft ?? value}
          onChange={(event) => type(event.target.value)}
          onFocus={(event) => event.target.select()}
          onBlur={() => setDraft(null)}
          onKeyDown={(event) => event.key === "Enter" && event.currentTarget.blur()}
        />
        %
      </label>
      <StepButton label="More force" atLimit={value === 100} onStep={() => step(STEP)}>
        <Plus />
      </StepButton>
    </div>
  );
}

interface StepButtonProps {
  label: string;
  atLimit: boolean;
  onStep: () => void;
  children: ReactNode;
}

/** One step for each click. It repeats while the user holds it. */
function StepButton({ label, atLimit, onStep, children }: StepButtonProps) {
  const timerRef = useRef<number | undefined>(undefined);
  const stop = () => window.clearTimeout(timerRef.current);
  const start = (delay: number) => {
    stop();
    onStep();
    timerRef.current = window.setTimeout(() => start(HOLD_REPEAT_MS), delay);
  };
  useEffect(() => stop, []);

  // Not "disabled" at the limit: a disabled button loses the focus and misses pointerup.
  return (
    <button
      type="button"
      aria-label={label}
      aria-disabled={atLimit}
      onPointerDown={(event) => event.button === 0 && start(HOLD_DELAY_MS)}
      onPointerUp={stop}
      onPointerLeave={stop}
      onPointerCancel={stop}
      onClick={(event) => event.detail === 0 && onStep()} // 0 means keyboard, not pointer.
    >
      {children}
    </button>
  );
}
