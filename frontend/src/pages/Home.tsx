import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchBook, fetchBooks, fetchMeta } from "../api";
import BookCard from "../components/BookCard";
import DnaBars from "../components/DnaBars";
import type { BookDetail, BookSummary, Meta } from "../types";

function formatPercent(value: number | null | undefined): string {
  return typeof value === "number" ? value.toFixed(3) : "—";
}

export default function Home() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [featured, setFeatured] = useState<BookSummary[]>([]);
  const [specimen, setSpecimen] = useState<BookDetail | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;

    async function load() {
      try {
        const [metaData, list] = await Promise.all([
          fetchMeta(),
          fetchBooks({ featured: true, sort: "featured", limit: 8 }),
        ]);
        if (!active) return;
        setMeta(metaData);
        setFeatured(list.items);

        const first = list.items[0];
        if (first) {
          const detail = await fetchBook(first.id);
          if (active) setSpecimen(detail);
        }
      } catch {
        if (active) setFailed(true);
      }
    }

    void load();
    return () => {
      active = false;
    };
  }, []);

  const baseline = meta?.model.comparison.find((item) => item.name === "embedding_logreg");
  const modelF1 = formatPercent(meta?.model.test_macro_f1);
  const baselineF1 = formatPercent(baseline?.test_macro_f1);
  const parameters =
    typeof meta?.model.parameters === "number"
      ? `${(meta.model.parameters / 1000).toFixed(1)}k`
      : "—";

  return (
    <div className="home">
      <section className="hero">
        <div className="container hero-inner">
          <div className="hero-copy">
            <p className="eyebrow">Content-based discovery · trained in this repo</p>
            <h1 className="hero-title">
              Every book has a <em>DNA</em>.
              <br />
              Find the ones that share it.
            </h1>
            <p className="hero-lede">
              Book DNA reads a plot summary, predicts its genre-level characteristics, and ranks a
              catalogue by meaning and learned structure. No external LLM API. No collaborative
              filtering. Just a sentence encoder, a small PyTorch model and cosine similarity.
            </p>
            <div className="hero-actions">
              <Link to="/library" className="button button-primary">
                Explore the catalogue
              </Link>
              <Link to="/analyze" className="button button-ghost">
                Analyse a description
              </Link>
            </div>
            <p className="hero-footnote">
              A portfolio project with measured metrics, an honest baseline comparison and a
              reproducible training pipeline.
            </p>
          </div>

          <div className="hero-visual" aria-label="Live model readout">
            {specimen ? (
              <div className="specimen">
                <div className="specimen-top">
                  <span className="specimen-tag">Specimen 001</span>
                  <span className="specimen-live">
                    <span className="live-dot" aria-hidden="true" />
                    live model output
                  </span>
                </div>
                <div className="specimen-book">
                  <div className={`mini-cover tone-${specimen.dna.top[0]?.id ?? "neutral"}`}>
                    <span>{specimen.title}</span>
                  </div>
                  <div>
                    <p className="specimen-title">{specimen.title}</p>
                    <p className="specimen-author">
                      {specimen.author || "Unknown author"}
                      {specimen.year ? ` · ${specimen.year}` : ""}
                    </p>
                    <p className="specimen-split">
                      {specimen.split === "test"
                        ? "Held-out test book — never seen in training"
                        : "Catalogue example"}
                    </p>
                  </div>
                </div>
                <div className="specimen-readout">
                  <p className="specimen-readout-label">Learned DNA</p>
                  <DnaBars
                    labels={specimen.dna.labels.slice(0, 5)}
                    threshold={specimen.dna.threshold}
                    showThreshold={false}
                  />
                </div>
                <p className="specimen-caption">
                  Bar length is the model&rsquo;s sigmoid confidence. The full readout has{" "}
                  {meta?.labels.length ?? 8} characteristics; the decision threshold is{" "}
                  {Math.round(specimen.dna.threshold * 100)}%.
                </p>
              </div>
            ) : (
              <div className="specimen specimen-loading" aria-hidden="true">
                <div className="skeleton skeleton-line" />
                <div className="skeleton skeleton-title" />
                <div className="skeleton skeleton-line" />
                <div className="skeleton skeleton-line" />
                <div className="skeleton skeleton-line" />
              </div>
            )}
            <p className="hero-visual-note">
              Cosine(meaning, DNA) &mdash; a similarity score, not a probability.
            </p>
          </div>
        </div>
      </section>

      <section className="stat-strip">
        <div className="container stat-grid">
          <div className="stat">
            <span className="stat-value">{meta?.books ?? "—"}</span>
            <span className="stat-label">books in the catalogue</span>
          </div>
          <div className="stat">
            <span className="stat-value">{meta?.labels.length ?? "—"}</span>
            <span className="stat-label">genre-level characteristics</span>
          </div>
          <div className="stat">
            <span className="stat-value">{meta?.model.semantic_dim ?? "—"}-d</span>
            <span className="stat-label">frozen MiniLM embedding</span>
          </div>
          <div className="stat">
            <span className="stat-value">{parameters}</span>
            <span className="stat-label">parameters in the classifier</span>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <div className="section-head">
            <div>
              <p className="eyebrow">How it works</p>
              <h2 className="section-title">Three small models, one clear pipeline.</h2>
            </div>
            <p className="section-lede">
              The encoder is frozen. The classifier is tiny. The interesting part is what happens
              when you compare books in the space the classifier learned.
            </p>
          </div>

          <div className="steps">
            <article className="step">
              <span className="step-number">01</span>
              <h3>Encode the description</h3>
              <p>
                <code>all-MiniLM-L6-v2</code> turns up to 1,200 characters of plot summary into a
                normalised 384-dimensional sentence embedding.
              </p>
              <p className="step-detail">No fine-tuning. No text generation.</p>
            </article>
            <article className="step">
              <span className="step-number">02</span>
              <h3>Read the DNA</h3>
              <p>
                A 384 &rarr; 128 &rarr; 8 PyTorch MLP scores eight genre-level characteristics with
                sigmoid outputs and a validation-tuned threshold.
              </p>
              <p className="step-detail">Multi-label, not one genre per book.</p>
            </article>
            <article className="step">
              <span className="step-number">03</span>
              <h3>Rank by similarity</h3>
              <p>
                The hybrid mode blends 75% description meaning with 25% cosine similarity in the
                learned 128-d layer, then shows the closest catalogue books.
              </p>
              <p className="step-detail">Switch to semantic or DNA-only to see the difference.</p>
            </article>
          </div>
        </div>
      </section>

      <section className="section section-tinted">
        <div className="container">
          <div className="eval-band">
            <div className="eval-copy">
              <p className="eyebrow">Measured, not marketed</p>
              <h2 className="section-title">Honest numbers, including the inconvenient one.</h2>
              <p>
                Metrics come from a held-out test split that the model never trained on. Thresholds
                were selected on a separate validation split, so the test set stays untouched until
                the final report.
              </p>
              <div className="honest-note">
                <strong>The baseline wins on F1.</strong> An embedding + logistic regression scores{" "}
                {baselineF1} test macro-F1 against {modelF1} for the deployed MLP. The MLP ships
                because its 128-d penultimate layer powers the DNA similarity mode and tells a
                coherent representation-learning story. The comparison is documented rather than
                hidden.
              </div>
            </div>
            <div className="metric-grid">
              <div className="metric">
                <span className="metric-value">{modelF1}</span>
                <span className="metric-label">test macro-F1</span>
              </div>
              <div className="metric">
                <span className="metric-value">
                  {formatPercent(meta?.model.test_micro_f1)}
                </span>
                <span className="metric-label">test micro-F1</span>
              </div>
              <div className="metric">
                <span className="metric-value">{formatPercent(meta?.model.test_map)}</span>
                <span className="metric-label">mean avg. precision</span>
              </div>
              <div className="metric">
                <span className="metric-value">
                  {typeof meta?.model.test_exact_match === "number"
                    ? `${Math.round(meta.model.test_exact_match * 100)}%`
                    : "—"}
                </span>
                <span className="metric-label">exact label sets</span>
              </div>
            </div>
          </div>
          {failed && (
            <p className="inline-warning">
              Live catalogue data is unavailable right now. Start the API with{" "}
              <code>uvicorn backend.main:app</code> and reload this page.
            </p>
          )}
        </div>
      </section>

      <section className="section">
        <div className="container">
          <div className="section-head">
            <div>
              <p className="eyebrow">The taxonomy</p>
              <h2 className="section-title">Eight characteristics, grounded in the source data.</h2>
            </div>
            <p className="section-lede">
              Labels are derived from Freebase genres in the CMU Book Summary Dataset. They are
              genre-level signals, not fine-grained themes such as &ldquo;found family&rdquo;.
            </p>
          </div>
          <div className="taxonomy">
            {(meta?.labels ?? []).map((label) => (
              <Link
                key={label.id}
                to={`/library?label=${label.id}`}
                className={`chip label-${label.id} chip-link`}
              >
                <span className="chip-dot" aria-hidden="true" />
                {label.name}
                <span className="chip-count">{label.count}</span>
              </Link>
            ))}
            {!meta && !failed && (
              <span className="muted-small">Loading label taxonomy&hellip;</span>
            )}
          </div>
        </div>
      </section>

      <section className="section section-tinted">
        <div className="container">
          <div className="section-head">
            <div>
              <p className="eyebrow">Featured specimens</p>
              <h2 className="section-title">Recognisable books, model-predicted DNA.</h2>
            </div>
            <Link to="/library?featured=1" className="link-arrow">
              Browse featured titles &rarr;
            </Link>
          </div>
          {featured.length > 0 ? (
            <div className="book-grid">
              {featured.slice(0, 8).map((book) => (
                <BookCard key={book.id} book={book} />
              ))}
            </div>
          ) : (
            <div className="book-grid">
              {[0, 1, 2, 3, 4, 5, 6, 7].map((index) => (
                <div className="book-card skeleton-card" key={index} aria-hidden="true">
                  <div className="skeleton skeleton-cover" />
                  <div className="skeleton skeleton-line" />
                  <div className="skeleton skeleton-line" />
                </div>
              ))}
            </div>
          )}
        </div>
      </section>

      <section className="section">
        <div className="container">
          <div className="cta-band">
            <div>
              <p className="eyebrow">Try the free-text path</p>
              <h2>Paste a plot. See its DNA.</h2>
              <p>
                The analyser encodes your description on the server, predicts the eight
                characteristics, and returns the closest books in the catalogue.
              </p>
            </div>
            <Link to="/analyze" className="button button-primary">
              Open the analyser
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
