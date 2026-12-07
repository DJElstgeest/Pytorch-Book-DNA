import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ApiError, fetchBook, fetchMeta, fetchSimilar } from "../api";
import DnaBars from "../components/DnaBars";
import { ErrorBlock, LoadingBlock } from "../components/Feedback";
import LabelChip from "../components/LabelChip";
import SimilarList from "../components/SimilarList";
import { FALLBACK_MODES } from "../constants";
import type {
  BookDetail as BookDetailType,
  Meta,
  SimilarMode,
  SimilarResponse,
} from "../types";

function messageFor(error: unknown): string {
  return error instanceof Error ? error.message : "This book could not be loaded.";
}

export default function BookDetail() {
  const { bookId = "" } = useParams();
  const [book, setBook] = useState<BookDetailType | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notFound, setNotFound] = useState(false);

  const [mode, setMode] = useState<SimilarMode>("hybrid");
  const [similar, setSimilar] = useState<SimilarResponse | null>(null);
  const [similarLoading, setSimilarLoading] = useState(true);
  const [similarError, setSimilarError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setBook(null);
    setError(null);
    setNotFound(false);

    Promise.all([fetchBook(bookId), fetchMeta()])
      .then(([bookData, metaData]) => {
        if (!active) return;
        setBook(bookData);
        setMeta(metaData);
      })
      .catch((reason: unknown) => {
        if (!active) return;
        if (reason instanceof ApiError && reason.status === 404) setNotFound(true);
        else setError(messageFor(reason));
      });

    return () => {
      active = false;
    };
  }, [bookId]);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    setSimilarLoading(true);
    setSimilarError(null);

    fetchSimilar(bookId, mode, 6, controller.signal)
      .then((response) => {
        if (active) setSimilar(response);
      })
      .catch((reason: unknown) => {
        if (!active) return;
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setSimilarError(messageFor(reason));
      })
      .finally(() => {
        if (active) setSimilarLoading(false);
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [bookId, mode]);

  if (notFound) {
    return (
      <div className="page">
        <div className="container">
          <div className="notfound-inline">
            <p className="eyebrow">Not in the catalogue</p>
            <h1>That book has no specimen here.</h1>
            <p>
              The identifier <code>{bookId}</code> does not match a record in this catalogue.
            </p>
            <Link to="/library" className="button button-primary">
              Back to the catalogue
            </Link>
          </div>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="page">
        <div className="container">
          <ErrorBlock message={error} onRetry={() => window.location.reload()} />
        </div>
      </div>
    );
  }

  if (!book) {
    return (
      <div className="page">
        <div className="container">
          <LoadingBlock label="Reading the specimen" />
        </div>
      </div>
    );
  }

  const primaryLabel = book.dna.top[0] ?? null;
  const tone = primaryLabel?.id ?? book.labels[0] ?? "neutral";
  const thresholdPercent = Math.round(book.dna.threshold * 100);
  const modes = meta?.modes ?? FALLBACK_MODES;
  const datasetTags = book.dataset_labels;

  return (
    <div className="page detail-page">
      <div className="container">
        <nav className="breadcrumb" aria-label="Breadcrumb">
          <Link to="/library">Catalogue</Link>
          <span aria-hidden="true">/</span>
          <span>{book.title}</span>
        </nav>

        <article className={`detail-hero tone-${tone}`}>
          <div className="detail-cover-wrap">
            <div className={`book-cover detail-cover tone-${tone}`}>
              <div className="cover-row">
                <span className="cover-kicker">
                  {primaryLabel?.name ?? "Unclassified"}
                </span>
                {book.featured && (
                  <span className="cover-star" title="Featured title">
                    ✦
                  </span>
                )}
              </div>
              <h2 className="cover-title">{book.title}</h2>
              <p className="cover-author">{book.author || "Unknown author"}</p>
              <div className="cover-rule" aria-hidden="true" />
            </div>
            <div className="detail-facts">
              <div className="fact">
                <span className="fact-label">Published</span>
                <span>{book.year || "Unknown"}</span>
              </div>
              <div className="fact">
                <span className="fact-label">Data split</span>
                <span className={`split-badge split-${book.split}`}>{book.split}</span>
              </div>
              <div className="fact">
                <span className="fact-label">Source</span>
                <a href={book.source_url} target="_blank" rel="noreferrer">
                  Wikipedia article &nearr;
                </a>
              </div>
            </div>
          </div>

          <div className="detail-main">
            <p className="eyebrow">Specimen {book.id.slice(0, 8)}</p>
            <h1 className="detail-title">{book.title}</h1>
            <p className="detail-author">{book.author || "Unknown author"}</p>

            {book.split === "test" && (
              <p className="split-note">
                This is a held-out test book. The model never saw its description during training,
                so its readout is an honest out-of-sample prediction.
              </p>
            )}

            <p className="detail-description">{book.description}</p>

            <div className="tag-columns">
              <div className="tag-block">
                <p className="tag-label">
                  Catalogue tags <span>ground truth from Freebase genres</span>
                </p>
                <div className="chip-row">
                  {datasetTags.length > 0 ? (
                    datasetTags.map((tag) => (
                      <LabelChip key={tag.id} id={tag.id} name={tag.name} small />
                    ))
                  ) : (
                    <span className="muted-small">No mapped genre tag in the source data</span>
                  )}
                </div>
              </div>

              <div className="tag-block">
                <p className="tag-label">
                  Model prediction <span>threshold {thresholdPercent}%</span>
                </p>
                <div className="chip-row">
                  {book.dna.top.length > 0 ? (
                    book.dna.top.map((tag) => (
                      <LabelChip key={tag.id} id={tag.id} name={tag.name} small />
                    ))
                  ) : (
                    <span className="muted-small">No characteristic above the threshold</span>
                  )}
                </div>
              </div>
            </div>
          </div>
        </article>

        <section className="detail-grid">
          <div className="readout-card">
            <div className="readout-head">
              <div>
                <p className="eyebrow">The full readout</p>
                <h2>Predicted book DNA</h2>
              </div>
              <span className="readout-threshold">threshold {thresholdPercent}%</span>
            </div>
            <DnaBars labels={book.dna.labels} threshold={book.dna.threshold} />
            <p className="readout-note">
              These are sigmoid scores from the classifier, not calibrated probabilities. The
              threshold was tuned on the validation split; scores below it are shown but not
              counted as predictions.
            </p>
          </div>

          <aside className="detail-aside">
            <div className="aside-card">
              <p className="eyebrow">Model at a glance</p>
              <dl className="spec-list">
                <div>
                  <dt>Encoder</dt>
                  <dd>MiniLM-L6-v2 · 384-d</dd>
                </div>
                <div>
                  <dt>Classifier</dt>
                  <dd>{meta?.model.architecture ?? "384 → 128 → 8"}</dd>
                </div>
                <div>
                  <dt>Parameters</dt>
                  <dd>{meta ? meta.model.parameters.toLocaleString() : "50,312"}</dd>
                </div>
                <div>
                  <dt>Decision threshold</dt>
                  <dd>{thresholdPercent}%</dd>
                </div>
              </dl>
            </div>
            <div className="aside-card aside-note">
              <p className="eyebrow">Reading the bars</p>
              <p>
                Each bar is one characteristic. Filled rows are above the threshold. The thin
                vertical mark shows where that decision boundary sits.
              </p>
            </div>
          </aside>
        </section>

        <SimilarList
          items={similar?.items ?? []}
          modes={modes}
          mode={mode}
          onModeChange={setMode}
          loading={similarLoading}
          error={similarError}
          heading={`Books closest to ${book.title}`}
        />

        <div className="detail-footer">
          <Link to="/library" className="link-arrow">
            &larr; Back to the catalogue
          </Link>
          <Link to="/analyze" className="link-arrow">
            Analyse your own description &rarr;
          </Link>
        </div>
      </div>
    </div>
  );
}
