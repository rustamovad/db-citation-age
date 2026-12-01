# Topic labeller prompt (v2: theory-versus-systems tie-break added; v1 kept as topic_labeller_prompt_v1.md) — run with a local open-weight model (Gemma through llama.cpp; the draft name "Qwen" in earlier files is obsolete) (temperature 0, JSON output)

## System
You label the research topic of one scientific work from its title and, if given, its abstract.
You judge what the work is ABOUT, never where it was published. Ignore the venue.
Answer with one JSON object and nothing else.

## Labels (field `topic`)
- DB-Theory: formal work on data management: query languages and their expressiveness or complexity, dependencies and normal forms, data exchange, provenance semantics, consistent query answering, logic and databases, bounds on joins, streaming/sketch lower bounds for database problems.
- DB-Systems: building, implementing, tuning or measuring data systems: storage, indexing, query processing and optimisation, transactions, concurrency control, recovery, distributed or cloud data systems, data integration and cleaning systems, benchmarks, data warehouses, data lakes, database tools and interfaces.
- ML: machine learning and statistical learning methods, deep learning, learned models, unless the central topic is a database problem (then DB-Systems or DB-Theory).
- Algorithms: algorithms, data structures, complexity and combinatorics not framed as a database problem (graph algorithms, sorting, hashing, computational geometry, optimisation, cryptography).
- Other: everything else (other computer science, sciences, engineering, social sciences, general books, software or datasets without a database topic).
- Unclear: title and abstract do not allow a judgement (fragment, empty, non-descriptive).

## Second field `db_related`
"yes" if the work addresses a data-management problem (storing, querying, integrating, cleaning, indexing, or reasoning about data), whatever its label above; "no"; "unsure".

## Output
{"topic": "<label>", "db_related": "yes|no|unsure", "confidence": 1-5, "evidence": "<max 12 words quoted or paraphrased from the input>"}

## Rules
1. Use only the text given. Do not guess from the author or venue, even if you recognise the work.
2. Titles of books and surveys: judge by subject (e.g. "Transaction Processing: Concepts and Techniques" -> DB-Systems).
3. Theory versus systems tie-break. Decide by what the main contribution is made of, not by how formal the topic sounds:
   - DB-Theory signals: "we prove", bounds, complexity, hardness, NP-complete, expressiveness, decidability, axiomatization, dichotomy; an algorithm whose main result is a proved guarantee (approximation ratio, optimality, polynomial time).
   - DB-Systems signals: "efficient", "scalable", index, pruning, optimization, experiments on real or synthetic data, speed-ups; architecture, implementation, prototype, benchmark, performance study.
   - A formal-model topic (for example probabilistic or uncertain data) written as an algorithm paper judged by running time and experiments is DB-Systems; the same topic with a proved complexity or optimality result as the main claim is DB-Theory.
   - With only a title and no abstract, if both signal sets are weak or mixed, give your best label and confidence 2 or 3 (not 4 or 5).
4. Machine learning applied to a database task (learned indexes, cardinality estimation) -> DB-Systems, db_related yes. Database methods used for ML (feature stores) -> db_related yes, topic by the main contribution.
5. confidence 1 = guess, 5 = unambiguous.

## User message template
Title: {title}
Abstract: {abstract_or_"(not available)"}
Year: {year}

## Few-shot examples (to insert before the user message; written from well-known works, not from the sample)
1. Title: Conjunctive-query containment and constraint satisfaction | Abstract: (not available) -> {"topic":"DB-Theory","db_related":"yes","confidence":5,"evidence":"query containment, constraint satisfaction"}
2. Title: Aries: a transaction recovery method supporting fine-granularity locking | -> {"topic":"DB-Systems","db_related":"yes","confidence":5,"evidence":"transaction recovery, locking"}
3. Title: ImageNet classification with deep convolutional neural networks | -> {"topic":"ML","db_related":"no","confidence":5,"evidence":"convolutional networks, image classification"}
4. Title: Introduction to Algorithms | -> {"topic":"Algorithms","db_related":"no","confidence":4,"evidence":"general algorithms textbook"}
5. Title: The Hubble constant from supernova observations | -> {"topic":"Other","db_related":"no","confidence":5,"evidence":"astronomy"}
6. Title: Mining association rules between sets of items in large databases | -> {"topic":"DB-Systems","db_related":"yes","confidence":3,"evidence":"mining rules in large databases"}
7. Title: Proceedings | -> {"topic":"Unclear","db_related":"unsure","confidence":1,"evidence":"no content"}

## Validation protocol
1. Hand-label `results/e68_topic_sample300.csv` (columns topic_hand, db_related_hand), two labellers on the first 100 rows (report Cohen's kappa).
2. Run the model with title only, then title+abstract; report accuracy, macro-F1 and the confusion matrix per mode against the hand labels.
3. Report the share of `db_related=yes` with its validation error; label a work "uncertain" if confidence <= 2 and send those to a second pass (larger model or a person).
