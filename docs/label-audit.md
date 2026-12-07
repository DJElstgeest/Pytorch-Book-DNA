# Label audit

The eight labels are derived mechanically from Freebase genres. This audit checks a
small stratified sample against the source genres and the plot summary, to
understand how noisy the targets are before interpreting model metrics.

## Method

- Source: `data/books.csv`, which contains the assigned labels and the original
  Freebase genre strings.
- Sample: **24 books**, three per label, selected with `random.Random(42)` by
  `ml/prepare_data.py` and written to
  [`data/label_audit_sample.csv`](../data/label_audit_sample.csv).
- Review: each row was compared with the assigned labels, the Freebase genres,
  and the 600-character description excerpt.
- No labels were changed. The goal is to document noise, not to hand-clean the
  dataset and then report inflated metrics.

This is a quick audit, not a formal annotation study: it has no second annotator,
no inter-annotator agreement, and no correction step. It is enough to show that
the labels are coarse and occasionally wrong.

## Results

**4 of 24 sampled books have at least one clearly disputable label (~17%).**
Several more are defensible but over-broad. The most common failure is a
source-genre mapping that is technically traceable but misleading to a reader.

| Book | Assigned labels | Verdict | Why |
|---|---|---|---|
| Alice Adams — Booth Tarkington | fantasy, romance | **Questionable** | Freebase lists "Fantasy", but the novel is a realist social portrait. The source tag is wrong. |
| Arabella — Georgette Heyer | historical, romance | Sound | Regency romance; both labels fit. |
| Catriona — Robert Louis Stevenson | adventure, historical, romance | Sound | Adventure sequel to *Kidnapped* with historical and romantic threads. |
| Champions of the Force — Kevin J. Anderson | science_fiction | Sound | Star Wars novel; source lists Science Fiction. |
| Coraline — Neil Gaiman | fantasy, horror | Sound-ish | Dark children's fantasy with horror elements; both labels are defensible. |
| Frankenstein — Mary Shelley | fantasy, horror, mystery_crime, science_fiction | Over-broad but traceable | Source lists all four; the book is genuinely cross-genre, but "mystery" is a stretch. |
| Lady Susan — Jane Austen | romance | Sound | Epistolary romance; source lists Romance novel. |
| Lord Tony's Wife — Baroness Orczy | adventure, historical | Sound | Historical adventure; both source genres are explicit. |
| Rebecca — Daphne du Maurier | horror, mystery_crime, romance | Sound-ish | Gothic mystery with a romance; "horror" comes from Gothic fiction and is broad. |
| Richter 10 — Arthur C. Clarke | science_fiction | Sound | Explicit Science Fiction source genre. |
| Solitary Man — Jeff Mariotte | fantasy, horror, science_fiction | Sound-ish | Media tie-in with supernatural/sci-fi elements; source supports all three. |
| The Amazon Temple Quest — Katherine Roberts | fantasy | Sound | Source lists Fantasy. |
| The Begum's Millions — Jules Verne | dystopian, science_fiction | Sound | Source lists Utopian and dystopian fiction plus Science Fiction. |
| The Canary Trainer — Nicholas Meyer | mystery_crime | Sound | Sherlock Holmes pastiche; source lists Mystery/Detective fiction. |
| The City of Ember — Jeanne DuPrau | dystopian, fantasy, science_fiction | Sound-ish | Post-apocalyptic children's novel; fantasy is the broadest of the three. |
| The Emperor's Candlesticks — Baroness Orczy | adventure, historical | Sound | Historical adventure; explicit source genres. |
| The Female American — author missing | adventure | Sound-ish | Robinsonade; label fits. The missing author is a source metadata gap, not a labelling issue. |
| The Girl Who Owned a City — O. T. Nelson | dystopian, science_fiction | Sound | Apocalyptic/post-apocalyptic source genres. |
| The Great War: Breakthroughs — Harry Turtledove | historical, science_fiction | **Questionable** | "Alternate history" is mapped to historical. The novel is alternate history, not historical fiction. |
| The Hunger Games — Suzanne Collins | adventure, dystopian, historical, science_fiction | **Questionable** | Same "Alternate history" mapping produces `historical`, which most readers would reject. |
| The Stone Key — Isobelle Carmody | dystopian, fantasy, science_fiction | Sound-ish | Post-holocaust fantasy/sci-fi; source supports the mix. |
| The Tommyknockers — Stephen King | horror, science_fiction | Sound | Explicit Horror and Science Fiction source genres. |
| The Unknown Ajax — Georgette Heyer | historical, mystery_crime, romance | **Questionable** | Source lists "Mystery" and "Suspense", producing a crime label for a Regency romance. |
| Time and Again — Jack Finney | fantasy, science_fiction | Sound | Time-travel novel; both source genres fit. |

## Findings

### 1. Source metadata errors exist

*Alice Adams* is the clearest case: the Freebase record includes "Fantasy", so the
pipeline assigns `fantasy`. The novel is realist. No model trained on these
targets can learn to reject that label without better supervision.

### 2. Some mappings are technically traceable but misleading

Two rules create most of the surprise:

- **Gothic fiction → horror.** *Jane Eyre* and *Wuthering Heights* receive
  `horror` through their Gothic source genre. The mapping is consistent, but a
  reader looking for horror novels may not expect either book.
- **Alternate history → historical.** *The Hunger Games* and *The Great War:
  Breakthroughs* receive `historical`. Alternate history is a speculative mode,
  not a story anchored in the real past. This is the most consequential mapping
  choice in the taxonomy.

### 3. Broad labels produce over-broad targets

*Frankenstein* receives four labels because the source record lists science
fiction, horror, mystery, and fantasy. Each is traceable, but the resulting
target is less precise than a human annotator's judgement. The model is learning
a genre cloud, not a clean single genre.

### 4. Source metadata is incomplete

*The Female American* has no author in the source row. This does not affect its
label but illustrates that the catalogue inherits gaps from Freebase/Wikipedia.

## Implications for the model

- Test metrics are an upper bound on label quality, not a measure of literary
  truth. A "wrong" prediction can match a noisy target or disagree with a
  reader's judgement.
- The 0.529 test macro-F1 should be read alongside the audit: some of the
  remaining error is irreducible label noise.
- The model can learn the alternate-history → historical shortcut because the
  description often mentions a real war or period. This is a data problem, not
  a reasoning failure that more capacity would fix.
- The UI therefore labels the output **model DNA**, not "the book's genre", and
  shows catalogue tags separately on detail pages.

## If this were a real product

1. Define the taxonomy with domain experts and write explicit inclusion/exclusion
   rules (especially for alternate history and Gothic fiction).
2. Have at least two annotators label a few hundred books and report agreement.
3. Separate "source metadata" from "editorial labels" so users can see both.
4. Re-evaluate with cleaned labels and report how much of the measured
   performance was label noise.
5. Add a feedback path for users to flag obviously wrong tags, while keeping
   evaluation labels frozen.
