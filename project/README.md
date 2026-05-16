# Product Description Generator

This submission includes both the original script and the refactored version of the product description generator.

## What I Refactored

- Broke the workflow into smaller functions for loading JSON, validating products, building prompts, parsing responses, processing products, and saving results.
- Added an `OpenAIWrapper` class to keep API calls organized and add retry handling.
- Improved error handling so failures clearly show where they happened and why.
- Kept the original messy script intact for before/after comparison.

## Included Files

- `product_generator_original.py`
- `product_generator_refactored.py`
- `before_after_comparison.md`
- `lab_summary.md`
- `notebooks/openai_setup.ipynb`
- `outputs/results.json`
- `data/products.json`
- `data/invalid_products.json`
- `data/malformed.json`
- `evidence/`
- timestamped `.log` files for API, validation, malformed JSON, and missing-file errors

## Notes

- The API key is not included in the submission.
- Use a local `.env` file for `OPENAI_API_KEY` when running the code.
- The evidence files and logs show the required success and failure cases.
