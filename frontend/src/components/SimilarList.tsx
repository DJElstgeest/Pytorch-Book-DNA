import { Link } from "react-router-dom";
import type { SimilarBook, SimilarMode } from "../types";
import ModeToggle from "./ModeToggle";

interface ModeOption {
  id: SimilarMode;
  name: string;
  description: string;
}

interface Props {
  items: SimilarBook[];
  modes: ModeOption[];
  mode: SimilarMode;
  onModeChange: (mode: SimilarMode) => void;
  loading?: boolean;
  error?: string | null;
  heading?: string;
  compact?: boolean;
  showModeToggle?: boolean;
}

function ScoreSplit({ item }: { item: SimilarBook }) {
  return (
    <div className="score-split" aria-hidden="true">
      <div className="score-line">
        <span>meaning</span>
        <div className="mini-track">
          <div className="mini-fill mini-semantic" style={{ width: `${item.semantic_score * 100}%` }} />
        </div>
        <span>{Math.round(item.semantic_score * 100)}</span>
      </div>
      <div className="score-line">
        <span>DNA</span>
        <div className="mini-track">
          <div className="mini-fill mini-dna" style={{ width: `${item.dna_score * 100}%` }} />
        </div>
        <span>{Math.round(item.dna_score * 100)}</span>
      </div>
    </div>
  );
}

export default function SimilarList({
  items,
  modes,
  mode,
  onModeChange,
  loading = false,
  error = null,
  heading = "Closest books",
  compact = false,
  showModeToggle = true,
}: Props) {
  return (
    <section className={`similar-section ${compact ? "similar-compact" : ""}`}>
      <div className="section-head similar-head">
        <div>
          <p className="eyebrow">Similarity search</p>
          <h2>{heading}</h2>
        </div>
        {showModeToggle && (
          <ModeToggle modes={modes} value={mode} onChange={onModeChange} busy={loading} />
        )}
      </div>

      {!showModeToggle && (
        <p className="mode-fixed">Hybrid similarity · 75% meaning + 25% learned DNA</p>
      )}

      {error && <div className="notice notice-error">{error}</div>}

      {loading ? (
        <div className="similar-list" aria-busy="true">
          {[0, 1, 2, 3, 4].map((index) => (
            <div className="similar-row skeleton-row" key={index}>
              <div className="skeleton skeleton-rank" />
              <div className="skeleton-copy">
                <div className="skeleton skeleton-title" />
                <div className="skeleton skeleton-line" />
              </div>
              <div className="skeleton skeleton-score" />
            </div>
          ))}
        </div>
      ) : items.length === 0 ? (
        <div className="notice">No similar books were returned.</div>
      ) : (
        <div className="similar-list">
          {items.map((item, index) => {
            const chips = [...new Set([...item.shared_labels, ...item.shared_predictions])];
            return (
              <article className="similar-row" key={item.book.id}>
                <span className="similar-rank">{String(index + 1).padStart(2, "0")}</span>
                <div className="similar-main">
                  <Link to={`/book/${item.book.id}`} className="similar-title">
                    {item.book.title}
                  </Link>
                  <p className="similar-byline">
                    {item.book.author || "Unknown author"}
                    {item.book.year ? ` · ${item.book.year}` : ""}
                  </p>
                  <p className="similar-explanation">{item.explanation}</p>
                  {chips.length > 0 && (
                    <div className="chip-row">
                      {chips.map((chip) => (
                        <span className="chip chip-ghost chip-sm" key={chip}>
                          <span className="chip-dot" aria-hidden="true" />
                          {chip}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
                <div className="similar-score">
                  <div className="score-number" title="Similarity score, not a probability">
                    {Math.round(item.score * 100)}
                    <small>%</small>
                  </div>
                  <span className="score-caption">similarity</span>
                  <ScoreSplit item={item} />
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
