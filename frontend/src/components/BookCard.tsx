import { Link } from "react-router-dom";
import type { BookSummary } from "../types";
import LabelChip from "./LabelChip";

export default function BookCard({ book }: { book: BookSummary }) {
  const primary = book.top_labels[0] ?? null;
  const tone = primary?.id ?? book.labels[0] ?? "neutral";
  const shown = book.top_labels.slice(0, 3);

  return (
    <article className="book-card">
      <Link to={`/book/${book.id}`} className="book-card-link" aria-label={`${book.title} by ${book.author}`}>
        <div className={`book-cover tone-${tone}`}>
          <div className="cover-row">
            <span className="cover-kicker">{primary?.name ?? "Unclassified"}</span>
            {book.featured && <span className="cover-star" title="Featured title">✦</span>}
          </div>
          <h3 className="cover-title">{book.title}</h3>
          <p className="cover-author">{book.author || "Unknown author"}</p>
          <div className="cover-rule" aria-hidden="true" />
        </div>
        <div className="book-card-body">
          <div className="book-byline">
            {book.year && <span>{book.year}</span>}
            {book.split === "test" && <span className="held-out">held-out test</span>}
            <span>
              {shown.length > 0
                ? `${shown.length} predicted`
                : book.labels.length > 0
                  ? "below threshold"
                  : "untagged"}
            </span>
          </div>
          <p className="book-blurb">{book.description}</p>
          <div className="chip-row">
            {shown.length > 0 ? (
              shown.map((label) => (
                <LabelChip key={label.id} id={label.id} name={label.name} small />
              ))
            ) : (
              <span className="muted-small">No label above threshold</span>
            )}
          </div>
        </div>
      </Link>
    </article>
  );
}
