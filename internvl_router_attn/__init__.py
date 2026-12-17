"""Layer-17 last-query attention for the 34,138 labelled router rows, measured with the pipeline of the official-test export.

New package. It reuses the measurement code of `internvl_analysis`, the model/cache code of `internvl_benchmark` and the label reader of
`internvl_router`, and changes nothing there. It only measures: nothing is trained and no label is read except to find the rows."""
