import type { SimilarMode } from "../types";

interface ModeOption {
  id: SimilarMode;
  name: string;
  description: string;
}

interface Props {
  modes: ModeOption[];
  value: SimilarMode;
  onChange: (mode: SimilarMode) => void;
  busy?: boolean;
}

export default function ModeToggle({ modes, value, onChange, busy = false }: Props) {
  const active = modes.find((mode) => mode.id === value);
  return (
    <div className="mode-block">
      <div className="mode-toggle" role="group" aria-label="Similarity mode">
        {modes.map((mode) => (
          <button
            type="button"
            key={mode.id}
            className={mode.id === value ? "is-active" : ""}
            onClick={() => onChange(mode.id)}
            aria-pressed={mode.id === value}
            disabled={busy}
          >
            {mode.name}
          </button>
        ))}
      </div>
      {active && <p className="mode-description">{active.description}</p>}
    </div>
  );
}
