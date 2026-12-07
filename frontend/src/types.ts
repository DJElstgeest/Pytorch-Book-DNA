export type LabelId =
  | "fantasy"
  | "science_fiction"
  | "romance"
  | "mystery_crime"
  | "horror"
  | "historical"
  | "dystopian"
  | "adventure";

export interface LabelMeta {
  id: LabelId;
  name: string;
  blurb: string;
  count: number;
}

export interface TopLabel {
  id: LabelId;
  name: string;
  probability: number;
}

export interface BookSummary {
  id: string;
  title: string;
  author: string;
  year: string;
  description: string;
  labels: LabelId[];
  featured: boolean;
  source_url: string;
  split: "train" | "val" | "test";
  top_labels: TopLabel[];
  predicted: LabelId[];
}

export interface DnaLabel extends TopLabel {
  blurb: string;
  predicted: boolean;
}

export interface DnaReadout {
  threshold: number;
  labels: DnaLabel[];
  top: DnaLabel[];
}

export interface DatasetLabel {
  id: LabelId;
  name: string;
}

export interface BookDetail extends BookSummary {
  dna: DnaReadout;
  dataset_labels: DatasetLabel[];
}

export interface SimilarBook {
  book: BookSummary;
  score: number;
  semantic_score: number;
  dna_score: number;
  shared_labels: string[];
  shared_predictions: string[];
  explanation: string;
}

export interface SimilarResponse {
  book_id: string;
  mode: SimilarMode;
  mode_description: string;
  threshold: number;
  items: SimilarBook[];
}

export interface BookListResponse {
  total: number;
  limit: number;
  offset: number;
  items: BookSummary[];
}

export type SimilarMode = "hybrid" | "semantic" | "dna";

export interface Meta {
  name: string;
  books: number;
  labels: LabelMeta[];
  label_order: LabelId[];
  modes: { id: SimilarMode; name: string; description: string }[];
  model: {
    name: string;
    architecture: string;
    parameters: number;
    encoder: string;
    threshold: number;
    semantic_dim: number;
    dna_dim: number;
    test_macro_f1: number | null;
    test_micro_f1: number | null;
    test_map: number | null;
    test_exact_match: number | null;
    comparison: {
      name: string;
      family: string;
      val_macro_f1: number;
      test_macro_f1: number;
      test_micro_f1: number;
    }[];
  };
  dataset: {
    name: string;
    license: string;
    featured_books: number;
    label_counts: Record<string, number>;
  };
}

export interface AnalyzeResult {
  query: string;
  encoder: string;
  threshold: number;
  labels: DnaLabel[];
  top: DnaLabel[];
  similar: SimilarBook[];
  encoder_loaded: boolean;
}
