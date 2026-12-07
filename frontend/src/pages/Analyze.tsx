import { useState } from "react";
import type { FormEvent } from "react";
import { Link } from "react-router-dom";
import { analyzeDescription } from "../api";
import DnaBars from "../components/DnaBars";
import { EmptyBlock, ErrorBlock } from "../components/Feedback";
import LabelChip from "../components/LabelChip";
import SimilarList from "../components/SimilarList";
import { EXAMPLES, FALLBACK_MODES } from "../constants";
import type { AnalyzeResult, SimilarMode } from "../types";

const MIN_LENGTH = 20;
const FALLBACK_MODE = FALLBACK_MODES.filter((mode) => mode.id === "hybrid");

function messageFor(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "The description could not be analysed.";
}

export default function Analyze() {
  const [text, setText] = useState("");
  const [result, setResult] = useState<AnalyzeResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [elapsed, setElapsed] = useState<number | null>(null);

  const trimmed = text.trim();
  const canSubmit = trimmed.length >= MIN_LENGTH && !loading;

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canSubmit) return;
    setLoading(true);
    setError(null);
    setResult(null);
    setElapsed(null);
    const started = performance.now();
    try {
      const response = await analyzeDescription(trimmed);
      setResult(response);
      setElapsed((performance.now() - started) / 1000);
    } catch (reason) {
      setError(messageFor(reason));
    } finally {
      setLoading(false);
    }
  }

  function reset() {
    setText("");
    setResult(null);
    setError(null);
    setElapsed(null);
  }

  const mode: SimilarMode = "hybrid";
  const modes = FALLBACK_MODE;

  return (
    <div className="page analyze-page">
      <div className="container">
        <header className="page-head">
          <p className="eyebrow">Free-text analysis</p>
          <h1 className="page-title">Describe a book. Read its DNA.</h1>
          <p className="page-lede">
            Paste a plot summary, a back-cover blurb, or an idea for a story. The server encodes it,
            predicts the eight characteristics, and finds the closest books in the catalogue. No
            external API is involved.
          </p>
        </header>

        <div className="analyze-layout">
          <form className="analyze-form" onSubmit={(event) => void handleSubmit(event)}>
            <label htmlFor="description" className="tag-label">
              Book description
            </label>
            <div className="textarea-wrap">
              <textarea
                id="description"
                value={text}
                onChange={(event) => setText(event.target.value)}
                placeholder="A disgraced cartographer is hired to map a city that rearranges itself every night, and discovers that the streets are tracing a message meant for her…"
                rows={9}
                maxLength={5000}
              />
              <span className={`char-count ${trimmed.length > 0 && trimmed.length < MIN_LENGTH ? "is-low" : ""}`}>
                {trimmed.length.toLocaleString()} / 5,000
              </span>
            </div>

            <div className="form-foot">
              <p className="form-hint">
                At least {MIN_LENGTH} characters. The first analysis may take a few seconds while
                the sentence encoder loads.
              </p>
              <button type="submit" className="button button-primary" disabled={!canSubmit}>
                {loading ? "Reading the DNA…" : "Analyse description"}
              </button>
            </div>

            <div className="example-block">
              <p className="tag-label">Try an example</p>
              <div className="example-list">
                {EXAMPLES.map((example, index) => (
                  <button
                    key={example}
                    type="button"
                    className="example-button"
                    onClick={() => {
                      setText(example);
                      setResult(null);
                      setError(null);
                    }}
                  >
                    <span className="example-index">{String(index + 1).padStart(2, "0")}</span>
                    <span>{example}</span>
                  </button>
                ))}
              </div>
            </div>
          </form>

          <aside className="analyze-aside">
            <div className="aside-card">
              <p className="eyebrow">What happens on submit</p>
              <ol className="pipeline-list">
                <li>
                  <span>01</span>
                  <div>
                    <strong>Encode</strong>
                    <p>Your text becomes a normalised 384-d MiniLM embedding on this machine.</p>
                  </div>
                </li>
                <li>
                  <span>02</span>
                  <div>
                    <strong>Predict</strong>
                    <p>The 50k-parameter MLP scores eight genre-level characteristics.</p>
                  </div>
                </li>
                <li>
                  <span>03</span>
                  <div>
                    <strong>Retrieve</strong>
                    <p>
                      Hybrid cosine similarity ranks the catalogue: 75% meaning, 25% learned DNA.
                    </p>
                  </div>
                </li>
              </ol>
            </div>
            <div className="aside-card aside-note">
              <p className="eyebrow">Privacy &amp; scope</p>
              <p>
                Nothing is sent to a third-party model provider. This is a content-based
                experiment, not a recommendation system trained on user behaviour.
              </p>
            </div>
          </aside>
        </div>

        {error && <ErrorBlock message={error} />}

        {loading && (
          <div className="analyze-loading" role="status" aria-live="polite">
            <span className="spinner" aria-hidden="true" />
            <div>
              <strong>Encoding your description.</strong>
              <p>
                On the first request the server loads all-MiniLM-L6-v2, so this can take a few
                seconds. Later requests are much faster.
              </p>
            </div>
          </div>
        )}

        {result && !loading && (
          <section className="analyze-results">
            <div className="result-head">
              <div>
                <p className="eyebrow">Result</p>
                <h2>Your description&rsquo;s DNA</h2>
              </div>
              <button type="button" className="text-button" onClick={reset}>
                Analyse something else
              </button>
            </div>

            <div className="query-echo">
              <span className="query-echo-label">Input</span>
              <p>{result.query}</p>
            </div>

            <div className="result-grid">
              <div className="readout-card">
                <div className="readout-head">
                  <div>
                    <p className="eyebrow">Learned characteristics</p>
                    <h3>Predicted DNA</h3>
                  </div>
                  <span className="readout-threshold">
                    threshold {Math.round(result.threshold * 100)}%
                  </span>
                </div>
                <DnaBars labels={result.labels} threshold={result.threshold} />
                <p className="readout-note">
                  The bars are model confidence, not ground truth. The catalogue has no book with
                  your exact text, so treat this as a thematic read, not a classification verdict.
                </p>
              </div>

              <aside className="result-aside">
                <div className="aside-card">
                  <p className="eyebrow">Above threshold</p>
                  {result.top.length > 0 ? (
                    <div className="chip-row">
                      {result.top.map((label) => (
                        <LabelChip key={label.id} id={label.id} name={label.name} small />
                      ))}
                    </div>
                  ) : (
                    <EmptyBlock title="No characteristic cleared the threshold.">
                      <p>
                        Try a description with clearer genre signals: magic, space travel, a
                        murder investigation or a love story.
                      </p>
                    </EmptyBlock>
                  )}
                </div>
                <div className="aside-card spec-list-card">
                  <p className="eyebrow">Run details</p>
                  <dl className="spec-list">
                    <div>
                      <dt>Encoder</dt>
                      <dd>{result.encoder_loaded ? "loaded" : "cached"}</dd>
                    </div>
                    <div>
                      <dt>Model</dt>
                      <dd>{result.encoder.split("/").pop() ?? result.encoder}</dd>
                    </div>
                    <div>
                      <dt>Latency</dt>
                      <dd>{elapsed !== null ? `${elapsed.toFixed(2)}s` : "—"}</dd>
                    </div>
                    <div>
                      <dt>Mode</dt>
                      <dd>hybrid · 75 / 25</dd>
                    </div>
                  </dl>
                  <p className="aside-footnote">
                    Similarity scores are cosine values, not probabilities.
                  </p>
                </div>
              </aside>
            </div>

            {result.similar.length > 0 ? (
              <SimilarList
                items={result.similar}
                modes={modes}
                mode={mode}
                onModeChange={() => undefined}
                heading="Closest books in the catalogue"
                compact
                showModeToggle={false}
              />
            ) : (
              <EmptyBlock title="No similar books were returned.">
                <p>Try a longer description with more concrete plot details.</p>
              </EmptyBlock>
            )}

            <p className="analyze-footer-note">
              Want to see how the same book is read? Open a{" "}
              <Link to="/library?featured=1">featured title</Link> and switch between semantic,
              hybrid and learned-DNA similarity.
            </p>
          </section>
        )}
      </div>
    </div>
  );
}
