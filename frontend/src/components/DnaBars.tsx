import type { DnaLabel } from "../types";

interface Props {
  labels: DnaLabel[];
  threshold: number;
  showThreshold?: boolean;
}

export default function DnaBars({ labels, threshold, showThreshold = true }: Props) {
  return (
    <div className="dna-bars">
      {labels.map((label) => {
        const percent = Math.round(label.probability * 100);
        return (
          <div className={`dna-row ${label.predicted ? "is-on" : ""}`} key={label.id}>
            <div className="dna-label">
              <span>{label.name}</span>
              <span className="dna-value">{percent}</span>
            </div>
            <div className="dna-track" aria-hidden="true">
              <div
                className={`dna-fill fill-${label.id}`}
                style={{ width: `${Math.max(2, label.probability * 100)}%` }}
              />
              {showThreshold && (
                <span className="dna-threshold" style={{ left: `${threshold * 100}%` }} />
              )}
            </div>
          </div>
        );
      })}
      {showThreshold && (
        <p className="dna-caption">
          Bar length = model confidence. Vertical mark = {(threshold * 100).toFixed(0)}% decision
          threshold. Filled names are predicted labels.
        </p>
      )}
    </div>
  );
}
