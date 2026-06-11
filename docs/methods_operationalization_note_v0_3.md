# Methods note: operationalization of transcript-content variables

The preregistered variables `temporal_orientation` and `modality` are retained as the main transcript-content variables.

However, they should be described as operationalized rule-based linguistic-content markers rather than as unrestricted psychological interpretations of segment meaning.

## Recommended Methods wording

The preregistered transcript-content variables were operationalized using predefined rule-based linguistic markers extracted from time-aligned transcript segments. For each segment, the classifier searched for lexical, grammatical, and constructional markers associated with temporal orientation and modality. The final categorical labels were derived from category-specific rule scores and confidence criteria.

The classifier exported both derived categorical labels and transparent diagnostic features, including category-specific scores, matched-rule counts, matched rule identifiers, confidence values, and review flags. Segments classified as `mixed_unclear` or low-confidence were retained in the dataset for descriptive reporting but excluded from confirmatory comparisons involving the corresponding content variable.

This procedure does not assume that the full psychological meaning of each segment can be determined automatically. Instead, the categories represent predefined operational markers of transcript content.

## Recommended short wording

`temporal_orientation` and `modality` were operationalized as rule-based linguistic-content categories derived from predefined transcript markers.

## Recommended limitation wording

The transcript-content categories should not be interpreted as exhaustive psychological descriptions of segment meaning. They represent rule-based operationalizations based on predefined linguistic markers. Segments without sufficiently clear marker evidence were classified as `mixed_unclear` or flagged for review.
