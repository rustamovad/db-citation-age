# Human audit of reference lists (72 papers)
For each row of human_audit_sheet.csv open the PDF (column pdf_where) and our list (our_list_file; one row per reference we kept, with cited year).
1. true_n_refs: number of DISTINCT entries in the PDF's reference list (count each once; ignore footnotes that are not references).
2. n_missing: entries of the PDF that have no counterpart in our list. missing_years_semicolon_list: their years, e.g. `1999;2004;2004;2017` (year printed in the entry; leave blank if none).
3. n_spurious: entries of OUR list that are not references of this paper (text fragments, duplicates, wrong paper).
4. wrong_year_n_of_15_checked: take 15 of our entries spread evenly through the list that you can find in the PDF; count those whose year differs from the PDF.
5. notes: scanned/garbled PDF, truncated list, appendix references, etc. Do not use outside knowledge to decide whether a reference exists.
Two people should do at least 12 papers independently (columns reviewer, true_n_refs) so that agreement can be reported.
Then run: python code/s04d_human_audit_sheet.py --score outputs/validation/human_audit_sheet_filled.csv
