# Sample documents

Twenty-two made-up files for trying the app before you upload your own. The companies, people and amounts do not exist.
With the API running, load them with:

```bash
python scripts/load_samples.py
```

Running it again adds a second copy of each file.

| Files | Content |
|---|---|
| `INV-2025-1001.pdf` to `INV-2025-1010.pdf` | One-page invoices with line items, dates and totals |
| `hr_2024_001.pdf` to `hr_2024_010.pdf` | HR policies of one or two pages: paid time off, remote work and others |
| `case_study_nextgen_mfg.txt`, `eng_specs_nextgen_robotics.txt` | A longer case study and a technical specification |

## Questions to try

| Question | What the document says | File |
|---|---|---|
| How many PTO days do new employees get at TechFlow Solutions? | 15 days a year | `hr_2024_001.pdf` |
| What is the remote work policy at Cascade Manufacturing? | Three days in the office and two remote for most positions | `hr_2024_002.pdf` |
| What payload can the NGR-5000 carry? | 50 kg | `eng_specs_nextgen_robotics.txt` |
| Which supplier is based in New York? | Meridian Consulting Group | `INV-2025-1002.pdf` |

The first three find their file even when the search model is missing. The last one asks for a supplier, a word the
invoice does not contain, so it needs the model.

Without [Ollama](../DEPLOYMENT.md#ollama) you get the passages with their pages, but no written answer.

## The invoices contain HTML tags

The text of the invoice PDFs has tags in it, such as `<b>TOTAL DUE: $8385.00</b>`. The app removes six formatting tags
(`b`, `i`, `u`, `em`, `strong`, `br`) from extracted text and keeps all others, because a document can be about HTML.
