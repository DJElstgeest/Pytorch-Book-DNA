import type { SimilarMode } from "./types";

export const FALLBACK_MODES: { id: SimilarMode; name: string; description: string }[] = [
  {
    id: "hybrid",
    name: "Hybrid",
    description: "75% description meaning + 25% learned book DNA. The default.",
  },
  {
    id: "semantic",
    name: "Semantic",
    description: "Cosine similarity between frozen MiniLM description embeddings.",
  },
  {
    id: "dna",
    name: "Learned DNA",
    description: "Cosine similarity in the representation learned by the classifier.",
  },
];

export const EXAMPLES = [
  "A locked-room mystery in a snowbound monastery, where a disgraced detective must solve a murder before the thaw arrives.",
  "A young woman inherits a house that remembers every person who has ever lived there, and the ghosts begin to rearrange the furniture.",
  "On a generation ship bound for a new world, a shipborn engineer discovers that the colonists' memories have been edited for their own good.",
  "A quiet novel about two sisters running a bookshop in a small coastal town, and the summer that changes their lives.",
];
