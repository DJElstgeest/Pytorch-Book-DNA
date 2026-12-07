import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { fetchBooks, fetchMeta } from "../api";
import BookCard from "../components/BookCard";
import { EmptyBlock, ErrorBlock, LoadingBlock } from "../components/Feedback";
import LabelChip from "../components/LabelChip";
import type { BookSummary, Meta } from "../types";

const PAGE_SIZE = 24;

type Sort = "title" | "featured" | "year";

function readSort(value: string | null): Sort {
  return value === "featured" || value === "year" ? value : "title";
}

function messageFor(error: unknown): string {
  return error instanceof Error ? error.message : "The catalogue could not be loaded.";
}

export default function Library() {
  const [searchParams, setSearchParams] = useSearchParams();

  const query = searchParams.get("q") ?? "";
  const label = searchParams.get("label") ?? "";
  const featured = searchParams.get("featured") === "1";
  const sort = readSort(searchParams.get("sort"));

  const [meta, setMeta] = useState<Meta | null>(null);
  const [searchInput, setSearchInput] = useState(query);
  const [items, setItems] = useState<BookSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let active = true;
    fetchMeta()
      .then((data) => {
        if (active) setMeta(data);
      })
      .catch(() => {
        // The catalogue request below will surface a useful error instead.
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    setSearchInput(query);
  }, [query]);

  useEffect(() => {
    if (searchInput === query) return;
    const handle = window.setTimeout(() => {
      setSearchParams(
        (previous) => {
          const next = new URLSearchParams(previous);
          const trimmed = searchInput.trim();
          if (trimmed) next.set("q", trimmed);
          else next.delete("q");
          return next;
        },
        { replace: true },
      );
    }, 350);
    return () => window.clearTimeout(handle);
  }, [searchInput, query, setSearchParams]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    setItems([]);
    setTotal(0);

    fetchBooks({
      query,
      label: label || undefined,
      featured: featured ? true : undefined,
      sort,
      limit: PAGE_SIZE,
      offset: 0,
    })
      .then((response) => {
        if (!active) return;
        setItems(response.items);
        setTotal(response.total);
      })
      .catch((reason: unknown) => {
        if (active) setError(messageFor(reason));
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [query, label, featured, sort, reloadKey]);

  function updateParam(key: string, value: string | null) {
    setSearchParams(
      (previous) => {
        const next = new URLSearchParams(previous);
        if (value) next.set(key, value);
        else next.delete(key);
        return next;
      },
      { replace: true },
    );
  }

  async function loadMore() {
    if (loadingMore) return;
    setLoadingMore(true);
    try {
      const response = await fetchBooks({
        query,
        label: label || undefined,
        featured: featured ? true : undefined,
        sort,
        limit: PAGE_SIZE,
        offset: items.length,
      });
      setItems((previous) => {
        const seen = new Set(previous.map((book) => book.id));
        return [...previous, ...response.items.filter((book) => !seen.has(book.id))];
      });
      setTotal(response.total);
    } catch (reason) {
      setError(messageFor(reason));
    } finally {
      setLoadingMore(false);
    }
  }

  const activeLabel = meta?.labels.find((item) => item.id === label) ?? null;
  const hasFilters = Boolean(query || label || featured);

  return (
    <div className="page">
      <div className="container">
        <header className="page-head">
          <p className="eyebrow">The catalogue</p>
          <h1 className="page-title">Browse by title, tag or prediction.</h1>
          <p className="page-lede">
            Every card shows the model&rsquo;s predicted DNA, not a hand-written genre. The
            catalogue tags come from the source dataset and are shown on each book&rsquo;s detail
            page.
          </p>
        </header>

        <div className="library-toolbar">
          <div className="search-field">
            <label htmlFor="catalogue-search" className="visually-hidden">
              Search by title or author
            </label>
            <input
              id="catalogue-search"
              type="search"
              value={searchInput}
              onChange={(event) => setSearchInput(event.target.value)}
              placeholder="Search title or author…"
              autoComplete="off"
            />
            {searchInput && (
              <button
                type="button"
                className="search-clear"
                onClick={() => setSearchInput("")}
                aria-label="Clear search"
              >
                ×
              </button>
            )}
          </div>

          <div className="toolbar-row">
            <label className="select-wrap">
              <span>Sort</span>
              <select
                value={sort}
                onChange={(event) => updateParam("sort", event.target.value === "title" ? null : event.target.value)}
              >
                <option value="title">Title A–Z</option>
                <option value="featured">Featured first</option>
                <option value="year">Year (earliest)</option>
              </select>
            </label>

            <label className="switch">
              <input
                type="checkbox"
                checked={featured}
                onChange={(event) => updateParam("featured", event.target.checked ? "1" : null)}
              />
              <span>Featured only</span>
            </label>

            {hasFilters && (
              <button
                type="button"
                className="text-button"
                onClick={() => setSearchParams({}, { replace: true })}
              >
                Clear filters
              </button>
            )}
          </div>

          <div className="filter-row" aria-label="Filter by characteristic">
            <span className="filter-label">Characteristic</span>
            <button
              type="button"
              className={`chip chip-filter ${label ? "" : "is-active"}`}
              onClick={() => updateParam("label", null)}
              aria-pressed={!label}
            >
              All
            </button>
            {(meta?.labels ?? []).map((item) => (
              <LabelChip
                key={item.id}
                id={item.id}
                name={item.name}
                count={item.count}
                active={label === item.id}
                small
                onClick={() => updateParam("label", label === item.id ? null : item.id)}
              />
            ))}
          </div>
        </div>

        <div className="results-meta">
          {loading ? (
            <span>Searching the catalogue…</span>
          ) : (
            <span>
              <strong>{total.toLocaleString()}</strong>{" "}
              {total === 1 ? "book" : "books"}
              {activeLabel ? ` tagged ${activeLabel.name}` : ""}
              {query ? ` matching “${query}”` : ""}
              {featured ? " · featured only" : ""}
            </span>
          )}
          <span className="results-hint">
            {meta ? `${meta.books.toLocaleString()} total · ${meta.labels.length} characteristics` : ""}
          </span>
        </div>

        {error ? (
          <ErrorBlock message={error} onRetry={() => setReloadKey((key) => key + 1)} />
        ) : loading ? (
          <LoadingBlock label="Loading books" />
        ) : items.length === 0 ? (
          <EmptyBlock title="No books match those filters.">
            <p>
              Try a shorter search, clear the characteristic filter, or turn off &ldquo;featured
              only&rdquo;.
            </p>
          </EmptyBlock>
        ) : (
          <>
            <div className="book-grid">
              {items.map((book) => (
                <BookCard key={book.id} book={book} />
              ))}
            </div>
            {items.length < total && (
              <div className="load-more">
                <button
                  type="button"
                  className="button button-ghost"
                  onClick={() => void loadMore()}
                  disabled={loadingMore}
                >
                  {loadingMore ? "Loading…" : `Load ${Math.min(PAGE_SIZE, total - items.length)} more`}
                </button>
                <span className="load-more-count">
                  Showing {items.length} of {total}
                </span>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
