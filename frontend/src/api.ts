import type {
  AnalyzeResult,
  BookDetail,
  BookListResponse,
  Meta,
  SimilarMode,
  SimilarResponse,
} from "./types";

const API_BASE = import.meta.env.VITE_API_URL ?? "";

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...init?.headers },
    ...init,
  });
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Ignore non-JSON error bodies.
    }
    throw new ApiError(detail, response.status);
  }
  return (await response.json()) as T;
}

let metaPromise: Promise<Meta> | null = null;

export function fetchMeta(): Promise<Meta> {
  metaPromise ??= request<Meta>("/api/meta").catch((error) => {
    metaPromise = null;
    throw error;
  });
  return metaPromise;
}

export function fetchBooks(params: {
  query?: string;
  label?: string;
  featured?: boolean;
  sort?: "title" | "featured" | "year";
  limit?: number;
  offset?: number;
}): Promise<BookListResponse> {
  const search = new URLSearchParams();
  if (params.query) search.set("query", params.query);
  if (params.label) search.set("label", params.label);
  if (params.featured !== undefined) search.set("featured", String(params.featured));
  if (params.sort) search.set("sort", params.sort);
  search.set("limit", String(params.limit ?? 24));
  search.set("offset", String(params.offset ?? 0));
  return request<BookListResponse>(`/api/books?${search.toString()}`);
}

export function fetchBook(id: string): Promise<BookDetail> {
  return request<BookDetail>(`/api/books/${encodeURIComponent(id)}`);
}

export function fetchSimilar(
  id: string,
  mode: SimilarMode,
  limit = 5,
  signal?: AbortSignal,
): Promise<SimilarResponse> {
  return request<SimilarResponse>(
    `/api/books/${encodeURIComponent(id)}/similar?mode=${mode}&limit=${limit}`,
    { signal },
  );
}

export function analyzeDescription(description: string): Promise<AnalyzeResult> {
  return request<AnalyzeResult>("/api/analyze", {
    method: "POST",
    body: JSON.stringify({ description, limit: 5 }),
  });
}
